"""Qualitative generation check for the transferred MiniMind PLE model.

Loads runs/zh/ple-minimind-s0.pt, encodes a Chinese prompt with the zh BPE
tokenizer, and generates tokens using the SAME sampling the firmware uses
(temp 0.8, top-k 40, repetition penalty 1.3) so what you see here is what the
ESP32 will produce. Decodes to text for a human-readable quality check.

This file is READ-ONLY VALIDATION — it never writes anything.  Hack it freely.
"""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Config, TinyLM
from tokenizers import Tokenizer

RUNS = os.path.join(HERE, "..", "runs", "zh")
TOK = os.path.join(HERE, "..", "data", "zh", "bpe_zh8192.json")

tag = sys.argv[1] if len(sys.argv) > 1 else "ple-minimind-s0"
prompt_text = sys.argv[2] if len(sys.argv) > 2 else "黛玉道："
N = int(sys.argv[3]) if len(sys.argv) > 3 else 120   # 生成多少 token

# ---- device selection: prefer CUDA if available, else CPU -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    # 留 1 GB 显存余量，避免 OOM（D=512 小模型实际占用 < 500 MB）
    try:
        torch.cuda.set_per_process_memory_fraction(0.9)
    except Exception:
        pass

ck = torch.load(os.path.join(RUNS, f"{tag}.pt"), map_location=device, weights_only=False)
cfg = Config(**ck["cfg"])
model = TinyLM(cfg).to(device); model.load_state_dict(ck["state"]); model.eval()
del ck   # 释放加载时的临时张量副本
if device.type == "cuda":
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    print(f"loaded {tag}: V={cfg.vocab_size} D={cfg.d_model} L={cfg.n_layers} "
          f"rope_theta={cfg.rope_theta} | device={device.type} "
          f"(VRAM {(total-free)/1e6:.0f}/{total/1e6:.0f} MB used)")
else:
    print(f"loaded {tag}: V={cfg.vocab_size} D={cfg.d_model} L={cfg.n_layers} "
          f"rope_theta={cfg.rope_theta} | device={device.type} (no GPU)")

TEMP, TOPK, REP, REPHIST = 0.8, 40, 1.3, 64
tok = Tokenizer.from_file(TOK)
ids = tok.encode(prompt_text).ids
print(f"prompt: {prompt_text!r} -> {ids}")
print(f"sampling: temp={TEMP}, top-k={TOPK}, rep_penalty={REP} (last {REPHIST} toks)")
print(f"generating {N} tokens, ctx window = {cfg.seq_len}")
print("-" * 60)

gen = list(ids)
hist = []
with torch.no_grad():
    for step in range(N):
        ctx = gen[-cfg.seq_len:]
        x = torch.tensor([ctx], device=device)
        logits, _ = model(x)
        lg = logits[0, -1].clone() / TEMP
        # repetition penalty — 搬到 CPU 做索引（小张量，开销可忽略）
        lg_cpu = lg.cpu()
        for t in hist[-REPHIST:]:
            if 0 <= t < lg_cpu.numel():
                lg_cpu[t] = lg_cpu[t] / REP if lg_cpu[t] > 0 else lg_cpu[t] * REP
        # top-k
        if TOPK and TOPK < lg_cpu.numel():
            v, _ = torch.topk(lg_cpu, TOPK)
            lg_cpu[lg_cpu < v[-1]] = -1e9
        p = torch.softmax(lg_cpu, dim=-1)
        nxt = torch.multinomial(p, 1).item()
        gen.append(nxt); hist.append(nxt)

out = tok.decode(gen)
print(out)
print("-" * 60)
print(f"(prompt + {N} generated tokens)")
