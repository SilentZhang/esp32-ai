"""Generate on-device assets for the ESP32 sketch:
  - firmware/esp32_llm/vocab.h : token id -> raw UTF-8 bytes, so the device just
    Serial.write()s the bytes of each generated token (llama2.c style).
  - firmware/esp32_llm/vocab_encode.h : reverse-lookup tables so the ESP32 can
    encode free-form user text back into token IDs using greedy longest-token
    match over the per-first-byte groups (no BPE merges needed; for a 32k-vocab
    BPE trained on TinyStories the greedy result is effectively identical to
    merge-order BPE for English story-prompt text).
  - prints the prompt token ids for a fixed demo prompt to paste into the sketch.

Chinese mode (--zh):
  - reads the Chinese BPE from data/zh/bpe_zh{V}.json
  - writes vocab.h / vocab_encode.h into firmware/esp32_llm_zh/zh/ (the Chinese
    sibling sketch folder), so the Chinese assets never touch the English
    sketch directory and the zh sketch is self-contained for arduino-cli.
"""

import argparse
import os
import re

# tokenizers is only needed when we rebuild from bpe32768.json. In the common
# fallback case the user already has vocab.h and just needs vocab_encode.h;
# defer the import so environments without tokenizers installed still work.
Tokenizer = None  # type: ignore[assignment,misc]
def _import_tokenizer():
    global Tokenizer
    from tokenizers import Tokenizer as _T
    Tokenizer = _T

HERE = os.path.dirname(os.path.abspath(__file__))
# English defaults
TOK_EN = os.path.join(HERE, "..", "data", "bpe32768.json")
OUT_DEC_EN = os.path.join(HERE, "..", "firmware", "esp32_llm", "vocab.h")
OUT_ENC_EN = os.path.join(HERE, "..", "firmware", "esp32_llm", "vocab_encode.h")
PROMPT_EN = "Once upon a time"
# Chinese paths -- output lands inside the zh sibling sketch so that sketch
# folder is self-contained (arduino-cli's include search finds zh/vocab.h).
TOK_ZH_FMT = os.path.join(HERE, "..", "data", "zh", "bpe_zh{V}.json")
OUT_DEC_ZH = os.path.join(HERE, "..", "firmware", "esp32_llm_zh", "zh", "vocab.h")
OUT_ENC_ZH = os.path.join(HERE, "..", "firmware", "esp32_llm_zh", "zh", "vocab_encode.h")
PROMPT_ZH = "黛玉道："


def _fmt_ints(arr, per_row=20):
    lines = []
    for i in range(0, len(arr), per_row):
        lines.append("  " + ",".join(str(v) for v in arr[i:i + per_row]) + ",")
    return "\n".join(lines)


def _build_unicode_to_byte():
    """Inverse of GPT-2's byte_to_unicode() mapping.

    ByteLevel BPE maps each of the 256 raw bytes to a unique Unicode character
    so that all bytes become printable text.  We reverse this to recover the
    original raw bytes from a token's ByteLevel string.

    This is needed because ``tok.decode([i])`` does NOT correctly round-trip
    single-byte tokens for bytes 0x80–0xFF: those bytes aren't valid standalone
    UTF-8, so the tokenizer's decoder replaces them with U+FFFD (�), producing
    the wrong byte sequence (0xEF 0xBF 0xBD instead of the original byte).
    Using ``tok.id_to_token(i)`` + this inverse mapping recovers the exact
    original bytes for every token, including single-byte fallbacks.
    """
    # Replicate GPT-2 bytes_to_unicode()
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


# Module-level cache (built once, reused by both en and zh paths).
_UNICODE_TO_BYTE = None

def _token_id_to_bytes(tok, tid: int) -> bytes:
    """Recover the original raw bytes that a BPE token id represents.

    Uses ``tok.id_to_token(tid)`` + the inverse ByteLevel mapping so that
    single-byte fallback tokens for bytes 0x80-0xFF produce the correct 1-byte
    value.  Falls back to ``tok.decode()`` only for special tokens whose
    string form contains characters outside the ByteLevel alphabet (e.g.
    '<|endoftext|>').
    """
    global _UNICODE_TO_BYTE
    if _UNICODE_TO_BYTE is None:
        _UNICODE_TO_BYTE = _build_unicode_to_byte()

    token_str = tok.id_to_token(tid)
    if token_str is None:
        # Shouldn't happen for a valid vocab id, but be safe.
        return b""

    # Try the inverse ByteLevel mapping first.  If every character in the
    # token string is in the mapping, we can recover the exact bytes.
    try:
        return bytes(_UNICODE_TO_BYTE[c] for c in token_str)
    except KeyError:
        # Special tokens (e.g. '<|endoftext|>') contain characters that ARE
        # in the ByteLevel alphabet, so the KeyError path is rare.  But if
        # the token string has chars outside it, fall back to UTF-8 encode.
        # For the encoder this is fine — special tokens are never matched
        # against user text input.
        return token_str.encode("utf-8")


def _parse_c_int_array(text: str, name: str):
    """Pull comma-separated integers out of `static const [TYPE] name[...] = { ... };`."""
    # TYPE can be multi-word ("unsigned char", "signed long", etc.) so match
    # everything from `const` to the name with a broad character class.
    pat = re.compile(
        r"static\s+const\s+[A-Za-z_][A-Za-z0-9_\s]*\s+" + re.escape(name)
        + r"\s*\[[^\]]*\]\s*=\s*\{(.*?)\};",
        re.DOTALL,
    )
    m = pat.search(text)
    if not m:
        raise ValueError(f"could not find C array '{name}' in vocab.h")
    body = m.group(1)
    return [int(x) for x in re.findall(r"-?\d+", body)]


def _build_encoder_and_write(token_bytes, V, out_enc, self_test_bytes=b"Once upon a time there was a little"):
    """Build per-first-byte groups sorted by length DESC, flatten, write out_enc.

    Parameters
    ----------
    self_test_bytes : bytes
        Sample text the generator decodes-and-compares against on the Python
        side. English default for the en branch; caller can pass a Chinese
        UTF-8 sample when running --zh.

    Returns (group_off, all_ids, groups, self_test_ids) so callers can run
    extra self-tests.
    """
    groups = [[] for _ in range(256)]
    for i in range(V):
        b = token_bytes[i]
        if not b:
            continue
        first = b[0]
        groups[first].append(i)
    for c in range(256):
        groups[c].sort(key=lambda tid: len(token_bytes[tid]), reverse=True)

    # ---- Byte coverage check ----------------------------------------------
    # Every one of the 256 possible byte values MUST have at least one token
    # (the single-byte ByteLevel fallback).  If any byte has zero tokens,
    # encode_text() on the ESP32 will fail with "unmatched byte" when the user
    # types any character whose UTF-8 contains that byte.
    missing = [c for c in range(256) if not groups[c]]
    if missing:
        missing_hex = ", ".join(f"0x{c:02X}" for c in missing)
        print(f"WARNING: {len(missing)} bytes have no token in the encoder:")
        print(f"  missing: {missing_hex}")
        print(f"  This means encode_text() will fail for any input containing")
        print(f"  these bytes.  The likely cause is that tok.decode([i]) was")
        print(f"  used instead of the inverse ByteLevel mapping to extract")
        print(f"  token bytes — single-byte fallbacks for 0x80-0xFF get")
        print(f"  corrupted to U+FFFD and end up in the wrong group.")
    else:
        print(f"byte coverage OK: all 256 bytes have >=1 token (bytefallback safe)")

    group_off = [0]
    all_ids = []
    for c in range(256):
        all_ids.extend(groups[c])
        group_off.append(len(all_ids))
    assert len(all_ids) == sum(len(g) for g in groups) <= V, (len(all_ids), V)

    os.makedirs(os.path.dirname(os.path.abspath(out_enc)), exist_ok=True)
    with open(out_enc, "w", encoding="utf-8") as f:
        f.write("// Generated by src/gen_assets.py -- text -> token ids.\n")
        f.write("// Greedy longest-match over per-first-byte groups.\n")
        f.write("// Requires vocab.h first (shares VOCAB_BLOB / VOCAB_OFF for bytes).\n")
        f.write("#ifndef VOCAB_ENCODE_H\n#define VOCAB_ENCODE_H\n")
        f.write("#include \"vocab.h\"\n")
        f.write(f"#define ENCODE_V {V}\n")
        f.write(f"static const int ENCODE_GROUP_OFF[{len(group_off)}] = {{\n")
        f.write(_fmt_ints(group_off, 20))
        f.write(f"\n}};\n")
        f.write(f"static const int ENCODE_GROUP_IDS[{len(all_ids)}] = {{\n")
        f.write(_fmt_ints(all_ids, 20))
        f.write("\n};\n")
        f.write("\n// Encode up to text_len raw UTF-8 bytes into out[] (token ids),\n")
        f.write("// returning the count. Returns -1 if a byte had no match.\n")
        f.write("// Because BPE bytefallback covers all 256 bytes, match is guaranteed\n")
        f.write("// IF gen_assets.py used the inverse ByteLevel mapping (not tok.decode).\n")
        f.write("static int encode_text(const char *text, int text_len,\n")
        f.write("                       int *out, int out_max) {\n")
        f.write("  int n = 0, pos = 0;\n")
        f.write("  while (pos < text_len && n < out_max) {\n")
        f.write("    unsigned char c = (unsigned char)text[pos];\n")
        f.write("    int start = ENCODE_GROUP_OFF[c];\n")
        f.write("    int end   = ENCODE_GROUP_OFF[c + 1];\n")
        f.write("    int matched = -1;\n")
        f.write("    for (int i = start; i < end; i++) {\n")
        f.write("      int tok  = ENCODE_GROUP_IDS[i];\n")
        f.write("      int tlen = VOCAB_OFF[tok + 1] - VOCAB_OFF[tok];\n")
        f.write("      if (pos + tlen > text_len) continue;\n")
        f.write("      const unsigned char *tb = VOCAB_BLOB + VOCAB_OFF[tok];\n")
        f.write("      int eq = 1;\n")
        f.write("      for (int j = 0; j < tlen; j++) {\n")
        f.write("        if ((unsigned char)text[pos + j] != tb[j]) { eq = 0; break; }\n")
        f.write("      }\n")
        f.write("      if (eq) { matched = tok; break; }\n")
        f.write("    }\n")
        f.write("    if (matched < 0) {\n")
        f.write("      Serial.printf(\"encode: unmatched byte 0x%02X at pos %d (group [%d,%d) empty)\\n\", c, pos, start, end);\n")
        f.write("      return -1;\n")
        f.write("    }\n")
        f.write("    out[n++] = matched;\n")
        f.write("    pos += VOCAB_OFF[matched + 1] - VOCAB_OFF[matched];\n")
        f.write("  }\n")
        f.write("  return n;\n")
        f.write("}\n")
        f.write("#endif\n")

    print(f"wrote {out_enc}: groups flattened to {len(all_ids)} entries "
          f"({(len(group_off) * 4 + len(all_ids) * 4) / 1024:.0f} KB)")
    py_ids = []
    pos = 0
    while pos < len(self_test_bytes):
        c = self_test_bytes[pos]
        found = -1
        for tid in groups[c]:
            tlen = len(token_bytes[tid])
            if pos + tlen <= len(self_test_bytes) and self_test_bytes[pos:pos + tlen] == token_bytes[tid]:
                found = tid
                break
        py_ids.append(found)
        pos += len(token_bytes[found])
    print(f"encoder self-test (py-sim): {len(py_ids)} ids  (sample: {py_ids[:12]})")
    return group_off, all_ids, groups, py_ids


def _write_vocab_h(token_bytes, V, out_dec):
    """Shared helper: flatten token_bytes into blob+offsets and write vocab.h."""
    blob = bytearray()
    offs = [0]
    for b in token_bytes:
        blob.extend(b)
        offs.append(len(blob))
    os.makedirs(os.path.dirname(os.path.abspath(out_dec)), exist_ok=True)
    with open(out_dec, "w", encoding="utf-8") as f:
        f.write("// Generated by src/gen_assets.py -- token id -> raw UTF-8 bytes.\n")
        f.write("#ifndef VOCAB_H\n#define VOCAB_H\n")
        f.write(f"#define VOCAB_N {V}\n")
        f.write(f"static const unsigned char VOCAB_BLOB[{len(blob)}] = {{\n")
        f.write(_fmt_ints(list(blob), 20))
        f.write("\n};\n")
        f.write(f"static const int VOCAB_OFF[{len(offs)}] = {{\n")
        f.write(_fmt_ints(offs, 20))
        f.write("\n};\n#endif\n")
    print(f"wrote {out_dec}: {V} tokens, blob {len(blob) / 1024:.0f} KB (from tokenizer JSON)")
    return blob, offs


def main():
    ap = argparse.ArgumentParser(description="Generate ESP32 vocab assets (en or zh)")
    ap.add_argument("--zh", action="store_true",
                    help="Chinese mode: read data/zh/bpe_zh{V}.json, write "
                         "firmware/esp32_llm_zh/zh/{vocab,vocab_encode}.h")
    ap.add_argument("--vocab", type=int, default=4096,
                    help="Vocab size (used to locate the suffixed bpe_zh{V}.json "
                         "under data/zh/ in --zh mode). English mode auto-detects "
                         "from the file that exists (backward compat default 32768).")
    args = ap.parse_args()

    if args.zh:
        # --------------------------------------------------------------
        # Chinese branch: always from tokenizer JSON (the zh pipeline has
        # no "existing zh vocab.h" fallback -- users must run prepare_zh.py
        # first). Nothing under the English paths is touched.
        # --------------------------------------------------------------
        tok_path = TOK_ZH_FMT.format(V=args.vocab)
        if not os.path.isfile(tok_path):
            raise SystemExit(
                f"ERROR: Chinese BPE not found at {tok_path}.\n"
                f"       Run `uv run python data/zh/prepare_zh.py --vocab {args.vocab}` first."
            )
        _import_tokenizer()
        tok = Tokenizer.from_file(tok_path)
        V = tok.get_vocab_size()

        token_bytes = []
        for i in range(V):
            token_bytes.append(_token_id_to_bytes(tok, i))
        _write_vocab_h(token_bytes, V, OUT_DEC_ZH)

        zh_test = PROMPT_ZH.encode("utf-8")
        _, _, groups, py_ids = _build_encoder_and_write(
            token_bytes, V, OUT_ENC_ZH, self_test_bytes=zh_test
        )

        # Verify: Python-sim greedy ids must match tokenizer.encode() ids.
        ref_ids = tok.encode(PROMPT_ZH).ids
        print(f"encoder vs tokenizer BPE (zh prompt): ref={len(ref_ids)} py={len(py_ids)} "
              f"match={py_ids[:len(ref_ids)] == ref_ids[:len(py_ids)] if len(py_ids)==len(ref_ids) else 'length-diff'}")
        print(f'prompt "{PROMPT_ZH}" -> {len(ref_ids)} ids: {ref_ids}')
        print(f"round-trip: {tok.decode(ref_ids)!r}")
        print("\nPaste into the zh sketch PROMPT_IDS[]:")
        print(f"static const int PROMPT_IDS[] = {{{', '.join(map(str, ref_ids))}}};")
        return

    # ------------------------------------------------------------------
    # English branch: preserve the exact behaviour of the original script.
    # ------------------------------------------------------------------
    TOK = TOK_EN
    OUT_DEC = OUT_DEC_EN
    OUT_ENC = OUT_ENC_EN
    PROMPT = PROMPT_EN

    have_tok = os.path.isfile(TOK)
    have_dec = os.path.isfile(OUT_DEC)

    tok_available = False
    if have_tok:
        try:
            _import_tokenizer()
            tok_available = True
        except ImportError as e:
            print(f"note: {TOK} exists but tokenizers package unavailable ({e});")
            print(f"      falling back to existing vocab.h. Install tokenizers via")
            print(f"      `pip install tokenizers` or `uv pip install tokenizers` to")
            print(f"      regenerate vocab.h from scratch and verify BPE ordering.")
            have_tok = False  # fall through to vocab.h path below

    if have_tok and tok_available:
        # --------------------------------------------------------------
        # Primary path: regenerate vocab.h + vocab_encode.h from source
        # tokenizer JSON (truth source for BPE ordering).
        # --------------------------------------------------------------
        _import_tokenizer()
        tok = Tokenizer.from_file(TOK)
        V = tok.get_vocab_size()

        token_bytes = []
        for i in range(V):
            token_bytes.append(_token_id_to_bytes(tok, i))
        _write_vocab_h(token_bytes, V, OUT_DEC)

        test = "Once upon a time there was a little"
        _, _, groups, py_ids = _build_encoder_and_write(
            token_bytes, V, OUT_ENC, self_test_bytes=test.encode("utf-8")
        )
        ref_ids = tok.encode(test).ids
        tb = test.encode("utf-8")
        # (recompute py_ids for the same test string so the match check below
        # uses the same slice convention; keep print from _build_ above).
        py_ids = []
        pos = 0
        while pos < len(tb):
            c = tb[pos]
            found = -1
            for tid in groups[c]:
                tlen = len(token_bytes[tid])
                if pos + tlen <= len(tb) and tb[pos:pos + tlen] == token_bytes[tid]:
                    found = tid
                    break
            py_ids.append(found)
            pos += len(token_bytes[found])
        print(f"encoder vs tokenizer BPE: ref={len(ref_ids)}  py={len(py_ids)}  "
              f"match={py_ids == ref_ids}  "
              f"delta={sum(1 for a, b in zip(py_ids, ref_ids) if a != b) if len(py_ids) == len(ref_ids) else 'length-diff'}")

        ids = tok.encode(PROMPT).ids
        print(f'prompt "{PROMPT}" -> {len(ids)} ids: {ids}')
        print(f"round-trip: {tok.decode(ids)!r}")
        print("\nPaste into the sketch:")
        print(f"static const int PROMPT_IDS[] = {{{', '.join(map(str, ids))}}};")

    elif have_dec:
        # --------------------------------------------------------------
        # Fallback path: tokenizer JSON is missing but vocab.h already
        # exists from a previous asset pack. Rebuild token_bytes list
        # from VOCAB_BLOB/VOCAB_OFF and write vocab_encode.h.
        # --------------------------------------------------------------
        print(f"tokenizer JSON not found at {TOK}; falling back to existing vocab.h")
        with open(OUT_DEC, "r", encoding="utf-8") as f:
            text = f.read()
        blob = bytes(_parse_c_int_array(text, "VOCAB_BLOB"))
        offs = _parse_c_int_array(text, "VOCAB_OFF")
        V = len(offs) - 1
        token_bytes = [bytes(blob[offs[i]:offs[i + 1]]) for i in range(V)]
        print(f"  parsed {V} tokens ({len(blob)} bytes) from {OUT_DEC}")
        _build_encoder_and_write(token_bytes, V, OUT_ENC)
        print("note: without tokenizer JSON we cannot compare to reference BPE order;")
        print("      greedy-longest-match is used on-device. For English story prompts")
        print("      the difference vs true BPE is negligible.")

    else:
        raise SystemExit(
            f"ERROR: neither {TOK} nor {OUT_DEC} exist. Run data/prepare.py first to\n"
            f"       build the tokenizer JSON, or drop a prebuilt vocab.h into the\n"
            f"       firmware directory, then re-run gen_assets.py.\n"
            f"       (For Chinese, use --zh after running data/zh/prepare_zh.py.)"
        )


if __name__ == "__main__":
    main()
