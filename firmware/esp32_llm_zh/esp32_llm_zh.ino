// PLE TinyLM inference on the ESP32-S3 (Chinese "红楼梦风格" zh build).
// SIBLING SKETCH of ../esp32_llm/esp32_llm.ino. The model architecture, int8
// head staging, dual-core plumbing, and generation loop are IDENTICAL to the
// English build -- only the vocabulary, prompt, and line-buffer size differ.
//
// Differences vs the English build (all in this file):
//   * #include "zh/vocab.h" / "zh/vocab_encode.h"  (Chinese BPE tables)
//   * PROMPT_IDS[] is "黛玉道：" -- EDIT after running gen_assets.py --zh
//   * LINE_BUF_CHARS 512 (CJK UTF-8 is ~3 bytes/char; 256 truncates too early)
//   * Welcome banner mentions Chinese / 红楼梦
//   * setup() warns if flash model vocab != VOCAB_N (common pitfall when
//     the wrong model.bin is flashed to 0x110000)
//
// The model binary still lives at offset 0x110000 on the single 'model'
// partition. To switch between en and zh you re-flash that partition:
//     en: esptool write_flash 0x110000 firmware/model/model.bin
//     zh: esptool write_flash 0x110000 firmware/model/zh/model.bin

#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#define LLM_PROFILE 1
#define LLM_PROFILE_NOW() esp_timer_get_time()
#include "../common/llm.h"
#include "../common/wifi_server.h"   // WiFi HTTP server (capture drain lives here)
#include "zh/vocab.h"
#include "zh/vocab_encode.h"       // encode_text() / greedy-longest-match tables

// Keep this at 1 — display_begin() now auto-detects whether a panel is physically
// connected at boot. If nothing is wired, display_*() calls silently become no-ops
// and the firmware runs normally over serial. Set to 0 only if you want to strip the
// display drivers from the binary entirely (saves ~50KB of flash).
#define USE_DISPLAY 1
#if USE_DISPLAY
#include "display.h"
// Optional: let the user know detection result so missing panel is obvious.
static void display_report() {
  Serial.print(display_ok ? "display: panel detected (" : "display: no panel found (");
#if DISPLAY_KIND == DISPLAY_OLED_I2C
  Serial.print("I2C OLED");
#else
  Serial.print("SPI ST7789 TFT");
#endif
  Serial.println(")");
}
#endif

// ---------------------------------------------------------------------------
// >>> EDIT THIS after running `uv run python src/gen_assets.py --zh --vocab 4096`
//     Copy the "Paste into the zh sketch PROMPT_IDS[]" line from that script's
//     output. Placeholder {0} below means "no demo prompt" (boot skips straight
//     to interactive mode).
// ---------------------------------------------------------------------------
static const int PROMPT_IDS[] = {4831, 768, 362, 172, 121, 249};
// ---------------------------------------------------------------------------
static const int N_GENERATE = 200;

// ---- Sampling configuration ------------------------------------------------
// The original code used pure greedy decoding (argmax), which causes severe
// repetition degeneration on small models: the model gets stuck in loops
// like "我我我相信相信..." because argmax always picks the single highest-
// frequency token. These three knobs add controlled randomness to break
// out of loops while keeping output coherent:
//
//   SAMPLING_TEMP   0.0 = greedy (off), 0.7-0.9 = good for Chinese, 1.0 = raw
//   SAMPLING_TOP_K  only sample from the k most likely tokens each step
//   REP_PENALTY     1.0 = off, 1.2-1.5 = mild, >1.5 = aggressive
//   REP_HISTORY_SZ  how many recent tokens to penalize (64 ≈ 2-3 sentences)
//
// If output is too random → lower TEMP. If still repetitive → raise REP_PENALTY.
static const float SAMPLING_TEMP   = 0.8f;
static const int   SAMPLING_TOP_K  = 40;
static const float REP_PENALTY     = 1.3f;
static const int   REP_HISTORY_SZ  = 64;

// CJK UTF-8 is ~3 bytes/char; 512 bytes gives ~170 chars of prompt headroom
// (the English build uses 256 which is too tight for Chinese).
#define LINE_BUF_CHARS 512
// Upper bound on tokens we will accept for a typed prompt.
#define PROMPT_MAX_TOKS 128

// ---- PSRAM budget cap on seq_len -------------------------------------------
// The D=512 transferred MiniMind build needs far more PSRAM than the original
// D=128 English build.  The int8 head alone is V*D = 8192*512 = 4 MB, and the
// KV cache is 2*L*S*D*4 = 24*S KB.  With 8 MB PSRAM minus system/WiFi overhead
// (~1 MB), the budget for user allocations is ~7 MB.  At S=128 the KV cache
// alone is 3 MB, pushing total past 7 MB and causing ps() to hang.  Capping S
// to 96 keeps KV cache at 2.25 MB and total at ~6.4 MB — fits with headroom.
// The model was trained with S=128, so positions 0..95 are within the trained
// RoPE range; generation just uses a shorter context window.
#define MAX_SEQ_LEN 96

// Emit one token to every active output (serial always; TFT when enabled).
static void emit(int tok) {
  if (tok >= VOCAB_N) return;
  const unsigned char *bytes = VOCAB_BLOB + VOCAB_OFF[tok];
  int len = VOCAB_OFF[tok + 1] - VOCAB_OFF[tok];
  // HTTP response capture: when a web request is in flight, drain the decoded
  // bytes here so they become the response body. Unconditional (unlike Serial
  // below) so a request never loses output to a full USB-CDC buffer.
  if (wifi_capturing) wifi_capture_buf.concat(bytes, len);
  // Non-blocking: when no host is draining the USB-CDC buffer (running as a
  // standalone gadget on the display), skip the write instead of stalling the
  // whole generation once the TX buffer fills.
  if ((int)Serial.availableForWrite() >= len) Serial.write(bytes, len);
#if USE_DISPLAY
  display_puts(bytes, len);
#endif
}

Model model;
Scratch s;

// ---- int8 output head (SIMD-friendly) --------------------------------------
// The head is scanned in full every token and dominates runtime. We stage it as
// int8 in PSRAM at boot (int4 nibbles unpacked ONCE), so per token there is no
// nibble unpacking and no float conversion of weights -- just int8 x int8 ->
// int32 dot per row. The dot is group-wise (one fp16 scale per quant group of
// 128 cols), so any D works: D=96/128 => 1 group/row (the original English
// build), D=512 => 4 groups/row (the transferred MiniMind zh build).
// int8-activation quality was validated on host (val perplexity delta ~0,
// see firmware/host_verify/ppl.c). Output rows split across both LX7 cores.
static int8_t *head_w8 = NULL;      // [rows * cols] unpacked int8 weights (-8..7)
static float  *head_scale8 = NULL;  // [rows * n_groups] per-GROUP dequant scale
static int head_rows, head_cols, head_ng, head_group;

// Sized for D up to 1024 (was 128, which overflowed once d_model grew past 128 —
// the transferred MiniMind build is D=512, so the head input is 512 wide). It is
// written once by quantize_act() before the dual-core dispatch and only read
// during the dot products, so sharing across both cores is safe.
static int8_t head_actq[1024];
static float  head_acts;            // its scale

// int8 dot -> int32. Tight and branch-free so the S3 int SIMD / -O3 unrolls it.
static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int n) {
  int32_t acc = 0;
  for (int i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
  return acc;
}

static void head_rows_range(float *y, int r0, int r1) {
  // Group-wise int8 dot: sum over quant groups of (int8_dot * group_scale), then
  // scale by the activation scale. Numerically identical to matvec_q8 for the
  // head; the only change vs the old single-group form is that cols>group (true
  // once D=512 => n_groups=4) is handled instead of silently dropping groups 1..3.
  for (int r = r0; r < r1; r++) {
    const int8_t *wr = head_w8 + (size_t)r * head_cols;
    const float *sc = head_scale8 + (size_t)r * head_ng;
    float acc = 0.f;
    for (int gi = 0; gi < head_ng; gi++) {
      int begin = gi * head_group;
      int end = begin + head_group;
      if (end > head_cols) end = head_cols;
      acc += (float)dot_i8(head_actq + begin, wr + begin, end - begin) * sc[gi];
    }
    y[r] = acc * head_acts;
  }
}

// dual-core plumbing (worker does the first half of the rows on core 0)
static TaskHandle_t head_worker;
static TaskHandle_t inference_task;
static float *volatile head_job_y;
static volatile int head_job_split;

static void head_worker_main(void *) {
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    head_rows_range(head_job_y, 0, head_job_split);
    xTaskNotifyGive(inference_task);
  }
}

// Matches Model.head_matvec (QT*, float*, float*); QT unused (weights staged).
static void head_matvec_int8(const QT *t, const float *x, float *y) {
  (void)t;
  quantize_act(x, head_cols, head_actq, &head_acts);  // once; both cores read it
  head_job_y = y;
  head_job_split = head_rows / 2;
  xTaskNotifyGive(head_worker);
  head_rows_range(y, head_job_split, head_rows);
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

static void *ps(size_t n) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  if (!p) { Serial.printf("PSRAM alloc failed (%u bytes)\n", (unsigned)n); while (1) delay(1000); }
  return p;
}

// Unpack the (row-capped) head from int4 to int8 in PSRAM, once at boot.
static void stage_head_int8(QT *t) {
  head_rows = t->rows; head_cols = t->cols;
  head_group = t->group; head_ng = t->n_groups;   // n_groups = ceil(cols/group)
  head_w8 = (int8_t *)ps((size_t)head_rows * head_cols);
  head_scale8 = (float *)ps((size_t)head_rows * head_ng * sizeof(float));
  for (int r = 0; r < head_rows; r++) {
    const uint8_t *row = t->codes + (size_t)r * t->row_bytes;
    int8_t *dst = head_w8 + (size_t)r * head_cols;
    for (int j = 0; j < head_cols; j++) {
      uint8_t byte = row[j >> 1];
      int code = (j & 1) ? (byte >> 4) : (byte & 0xF);
      dst[j] = (int8_t)(code - 8);
    }
    const uint16_t *sr = t->scales + (size_t)r * head_ng;
    for (int gi = 0; gi < head_ng; gi++)
      head_scale8[(size_t)r * head_ng + gi] = half2float(sr[gi]);
  }
  Serial.printf("head staged int8: %.2f MB (ng=%d, group=%d)\n",
                ((size_t)head_rows * head_cols + (size_t)head_rows * head_ng * 4) / 1e6,
                head_ng, head_group);
}

static void blink(uint8_t g) {
#ifdef RGB_BUILTIN
  rgbLedWrite(RGB_BUILTIN, 0, g, g / 3);
#endif
}

// ---- Repetition penalty history (ring buffer of recent tokens) -------------
static int rep_hist[REP_HISTORY_SZ];
static int rep_n = 0;

static void rep_reset() { rep_n = 0; }

static void rep_push(int tok) {
  if (rep_n >= REP_HISTORY_SZ) {
    memmove(rep_hist, rep_hist + 1, (REP_HISTORY_SZ - 1) * sizeof(int));
    rep_hist[REP_HISTORY_SZ - 1] = tok;
  } else {
    rep_hist[rep_n++] = tok;
  }
}

// ---- Stochastic sampling: temperature + top-k + repetition penalty ---------
// Replaces the old greedy argmax.  Pure greedy on a small under-trained model
// inevitably spirals into "我我我相信相信..." because the single highest-
// logit token is always "我" (or whichever high-frequency token the model
// over-fits to).  Sampling from the top-k with a repetition penalty breaks
// the loop while staying close to the model's intended distribution.
//
// Modifies `logits` in-place (safe: llm_forward overwrites them next step).
static int sample_token(float *logits, int vocab_n) {
  // Greedy fallback when temperature is disabled.
  if (SAMPLING_TEMP <= 0.0f) {
    int best = 0; float bv = -1e30f;
    for (int v = 0; v < vocab_n; v++)
      if (logits[v] > bv) { bv = logits[v]; best = v; }
    return best;
  }

  // 1. Repetition penalty: lower logits of recently seen tokens.
  //    logit > 0 → divide (shrink toward 0); logit < 0 → multiply (push more
  //    negative).  This is the standard CTRL / HF Transformers formula.
  for (int i = 0; i < rep_n; i++) {
    int t = rep_hist[i];
    if (t < 0 || t >= vocab_n) continue;
    if (logits[t] > 0.0f) logits[t] /= REP_PENALTY;
    else                   logits[t] *= REP_PENALTY;
  }

  // 2. Temperature scaling — sharpen or flatten the distribution.
  float inv_temp = 1.0f / SAMPLING_TEMP;
  for (int v = 0; v < vocab_n; v++)
    logits[v] *= inv_temp;

  // 3. Find top-k candidates via linear scan with running minimum.
  //    O(vocab_n * k) but k=40, vocab_n=8192 → ~0.5 ms on S3 @ 240 MHz.
  int k = SAMPLING_TOP_K < vocab_n ? SAMPLING_TOP_K : vocab_n;
  int   top_idx[SAMPLING_TOP_K];
  float top_val[SAMPLING_TOP_K];
  for (int i = 0; i < k; i++) { top_idx[i] = i; top_val[i] = logits[i]; }
  int min_pos = 0;
  for (int i = 1; i < k; i++)
    if (top_val[i] < top_val[min_pos]) min_pos = i;
  for (int v = k; v < vocab_n; v++) {
    if (logits[v] > top_val[min_pos]) {
      top_val[min_pos] = logits[v];
      top_idx[min_pos] = v;
      min_pos = 0;
      for (int i = 1; i < k; i++)
        if (top_val[i] < top_val[min_pos]) min_pos = i;
    }
  }

  // 4. Softmax over the k candidates (numerically stable).
  float mx = top_val[0];
  for (int i = 1; i < k; i++)
    if (top_val[i] > mx) mx = top_val[i];
  float sum = 0.0f;
  for (int i = 0; i < k; i++) {
    top_val[i] = expf(top_val[i] - mx);
    sum += top_val[i];
  }

  // 5. Sample from the k candidates via inverse CDF.
  float r = (float)random(1000000) / 1000000.0f * sum;
  float cum = 0.0f;
  for (int i = 0; i < k; i++) {
    cum += top_val[i];
    if (r <= cum) return top_idx[i];
  }
  return top_idx[k - 1];  // fallback (float rounding)
}

// ---- One generation pass (callable any number of times) --------------------
// prompt_ids are encoded token IDs of length n_prompt. After priming them into
// the KV cache we generate up to N_GENERATE more tokens via top-k sampling
// with repetition penalty (see sample_token above).
static void run_generation(const int *prompt_ids, int n_prompt) {
  // Fresh screen for every run (no-op if display_ok == false)
#if USE_DISPLAY
  display_home();
#endif

  Serial.print("\n>>> ");
  // Echo the prompt as readable text before generation starts, so typed prompts
  // show up both at input-time and in the generation transcript.
  for (int i = 0; i < n_prompt; i++) emit(prompt_ids[i]);

  // Seed the repetition-penalty history with the prompt tokens so the model
  // doesn't immediately echo them back.
  rep_reset();
  for (int i = 0; i < n_prompt; i++) rep_push(prompt_ids[i]);

  int pos = 0, tok = 0;
  for (int i = 0; i < n_prompt; i++) {  // prime with the prompt
    tok = prompt_ids[i];
    llm_forward(&model, tok, pos++, &s);
  }

  llm_profile_reset(&s);

  int64_t t_start = 0;
  int64_t decode_us = 0;
  int decoded = 0;
  t_start = esp_timer_get_time();
  Cfg *c = &model.c;
  (void)c;
  for (int step = 0; step < N_GENERATE && pos < model.c.seq_len; step++) {
    // Stochastic sampling: temperature + top-k + repetition penalty.
    // See sample_token() above for details.
    tok = sample_token(s.logits, VOCAB_N);
    rep_push(tok);
    emit(tok);
    blink((step & 1) ? 40 : 8);

    int64_t d0 = esp_timer_get_time();
    llm_forward(&model, tok, pos++, &s);
    decode_us += esp_timer_get_time() - d0;
    decoded++;
    if ((step & 7) == 0) delay(0);  // feed the task WDT ~every 8 tokens (~1.1s), near-free
  }
  int64_t total_us = esp_timer_get_time() - t_start;

  blink(0);
  Serial.printf("\n\n--- %d tokens in %.2f s ---\n", decoded, total_us / 1e6);
  Serial.printf("throughput: %.2f tok/s   (%.1f ms/token)\n",
                decoded * (double)1e6 / (double)total_us, decode_us / 1000.0 / decoded);
  if (s.profile.calls) {
    float n = (float)s.profile.calls * 1000.f;
    Serial.printf("profile ms/token: input %.1f | attn %.1f | ffn %.1f | ple %.1f | head %.1f\n",
                  s.profile.input_us / n, s.profile.attn_us / n,
                  s.profile.ffn_us / n, s.profile.ple_us / n,
                  s.profile.head_us / n);
  }
#if USE_DISPLAY
  // Closing card: compute-only tok/s (the model's own speed) + ms/token.
  display_stats(decoded * 1e6f / decode_us, decode_us / 1000.0f / decoded);
#endif
  Serial.flush();
}

// ---- Serial line accumulator for interactive prompt input ------------------
static char line_buf[LINE_BUF_CHARS + 1];
static int  line_len = 0;
static int  ids_buf[PROMPT_MAX_TOKS];

static void prompt_interactive_reset() {
  line_len = 0;
  line_buf[0] = 0;
  Serial.print("\n\n? ");   // prompt marker for the next typed line
  Serial.flush();
}

static void serial_consume_line() {
  while (Serial.available()) {
    int ch = Serial.read();
    if (ch < 0) return;

    if (ch == '\r' || ch == '\n') {
      // Enter: end the current line, run generation if non-empty
      if (ch == '\r') {
        // swallow a following \n if present (CRLF hosts)
        int nxt = Serial.peek();
        if (nxt == '\n') Serial.read();
      }
      if (line_len == 0) {
        // empty line -- just re-prompt
        prompt_interactive_reset();
        continue;
      }
      line_buf[line_len] = 0;
      Serial.write('\n');

      // encode and run
      int n_ids = encode_text(line_buf, line_len, ids_buf, PROMPT_MAX_TOKS);
      if (n_ids < 0) {
        Serial.println("encode: unmatched byte (shouldn't happen with bytefallback BPE)");
      } else if (n_ids == 0) {
        Serial.println("prompt encoded to empty -- skipping");
      } else {
        run_generation(ids_buf, n_ids);
      }
      prompt_interactive_reset();
      return;
    }

    if (ch == '\b' || ch == 0x7F) {
      // backspace -- rub one char out on the host terminal too
      if (line_len > 0) {
        line_len--;
        Serial.write("\b \b", 3);
      }
      continue;
    }

    // ignore other non-printable control chars; UTF-8 continuation bytes
    // (0x80-0xFF) pass through so Chinese input works.
    if (ch < 0x20) continue;

    if (line_len >= LINE_BUF_CHARS) {
      // silently drop; user has been typing way too long
      continue;
    }
    line_buf[line_len++] = (char)ch;
    Serial.write((uint8_t)ch);  // local echo
  }
}

// ---- HTTP prompt handler (WiFi server callback) ----------------------------
// Tokenize the prompt, run on-device generation while capturing emit() output
// to wifi_capture_buf, and return it as the HTTP response body. The response is
// the prompt echo followed by the greedy continuation -- exactly what the
// serial path would print between ">>> " and the stats line.
static String handle_http_prompt(const String &prompt) {
  int n_ids = encode_text(prompt.c_str(), prompt.length(), ids_buf, PROMPT_MAX_TOKS);
  if (n_ids <= 0) return String("(could not encode prompt)\n");
  wifi_capture_buf = "";
  wifi_capturing = true;
  run_generation(ids_buf, n_ids);
  wifi_capturing = false;
  String out = wifi_capture_buf;
  wifi_capture_buf = "";
  return out;
}

// ---- setup / loop ----------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== ESP32-S3 PLE TinyLM (zh / 红楼梦风格, interactive) ===");
  Serial.println("type a Chinese story prompt and press Enter to generate.");

  // Map the model partition.
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { Serial.println("model partition not found"); return; }
  const void *base;
  esp_partition_mmap_handle_t h;
  esp_err_t err = esp_partition_mmap(part, 0, part->size,
                                     ESP_PARTITION_MMAP_DATA, &base, &h);
  if (err != ESP_OK) { Serial.printf("mmap failed: %d\n", err); return; }

  if (llm_load((const uint8_t *)base, &model)) { Serial.println("bad model magic"); return; }
  Cfg *c = &model.c;
  Serial.printf("model: V=%d D=%d L=%d H=%d F=%d P=%d  (mapped %.1f MB)\n",
                c->vocab, c->dim, c->n_layers, c->n_heads, c->ffn, c->ple_dim,
                part->size / 1e6);
  if (c->vocab != VOCAB_N) {
    Serial.printf("WARNING: flash model vocab V=%d != vocab.h VOCAB_N=%d!\n", c->vocab, VOCAB_N);
    Serial.println("  -> flash the zh model.bin to 0x110000, or check gen_assets.py --vocab matches");
  }

  // Cap seq_len to fit PSRAM budget (see MAX_SEQ_LEN comment above).  The model
  // was trained with a longer context, but using a shorter window at inference
  // is safe — RoPE positions 0..MAX_SEQ_LEN-1 are all within the trained range.
  if (c->seq_len > MAX_SEQ_LEN) {
    Serial.printf("seq_len capped: %d -> %d (PSRAM budget for D=%d)\n",
                  c->seq_len, MAX_SEQ_LEN, c->dim);
    c->seq_len = MAX_SEQ_LEN;
  }

  Serial.printf("PSRAM free before alloc: %u KB\n",
                heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);

#if USE_DISPLAY
  display_begin();
  display_report();
#endif

  // Cap head rows to the trained vocab BEFORE staging: the tokenizer learned
  // fewer entries than the padded rows; the padded rows can never be emitted
  // (and have no decode entry), so we neither stage nor score them.
  model.tok_emb.rows = VOCAB_N;
  stage_head_int8(&model.tok_emb);  // int8-staged head; input embedding still uses mmap
  Serial.printf("PSRAM free after head staging: %u KB\n",
                heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);
  inference_task = xTaskGetCurrentTaskHandle();
  if (xTaskCreatePinnedToCore(head_worker_main, "head", 4096, NULL, 2,
                             &head_worker, 0) != pdPASS) {
    Serial.println("head worker creation failed");
    return;
  }
  model.head_matvec = head_matvec_int8;

  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, V = c->vocab, S = c->seq_len;
  Serial.printf("allocating scratch: L=%d S=%d D=%d V=%d  (KV cache = %.2f MB)\n",
                L, S, D, V, (double)2 * L * S * D * 4 / 1e6);
  s.x = (float *)ps(D * 4);
  s.h = (float *)ps((F > D ? F : D) * 4);
  s.qkv = (float *)ps(3 * D * 4);
  s.att = (float *)ps(D * 4);
  s.g1 = (float *)ps(F * 4);
  s.g2 = (float *)ps((P > F ? P : F) * 4);
  s.ple = (float *)ps(L * P * 4);
  s.tmpP = (float *)ps(L * P * 4);
  s.trow = (float *)ps(L * P * 4);
  s.logits = (float *)ps(V * 4);
  s.scores = (float *)ps(S * 4);
  s.kcache = (float *)ps((size_t)L * S * D * 4);
  s.vcache = (float *)ps((size_t)L * S * D * 4);
  Serial.printf("PSRAM free after alloc: %u KB\n\n",
                heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024);

  // Boot demo: "黛玉道：" prompt (once, then go interactive).
  // PROMPT_IDS[0]==0 means "no demo prompt yet" -- skips straight to interactive.
  if (PROMPT_IDS[0] != 0)
    run_generation(PROMPT_IDS, sizeof(PROMPT_IDS) / sizeof(PROMPT_IDS[0]));

  // After the first run, wait for the user to type lines on Serial.
  prompt_interactive_reset();

  // Bring up the WiFi HTTP server (STA if secrets.h is configured, else AP).
  wifi_server_begin(handle_http_prompt);
}

void loop() {
  serial_consume_line();
  wifi_server_loop();
  delay(5);  // soft yield; USB CDC / task WDTs are fine at this cadence
}
