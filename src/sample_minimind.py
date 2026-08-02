"""Qualitative generation check for the transferred MiniMind PLE model.

Loads runs/zh/ple-minimind-s0.pt, encodes a Chinese prompt with the zh BPE
tokenizer, and generates ~120 tokens using the SAME sampling the firmware uses
(temp 0.8, top-k 40, repetition penalty 1.3) so what you see here is what the
ESP32 will produce. Decodes to text for a human-readable quality check.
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

ck = torch.load(os.path.join(RUNS, f"{tag}.pt"), map_location="cpu", weights_only=False)
cfg = Config(**ck["cfg"])
model = TinyLM(cfg); model.load_state_dict(ck["state"]); model.eval()
print(f"loaded {tag}: V={cfg.vocab_size} D={cfg.d_model} L={cfg.n_layers} "
      f"rope_theta={cfg.rope_theta}")

tok = Tokenizer.from_file(TOK)
ids = tok.encode(prompt_text).ids
print(f"prompt: {prompt_text!r} -> {ids}")
print("-" * 60)

TEMP, TOPK, REP, REPHIST = 0.8, 40, 1.3, 64
gen = list(ids)
hist = []
N = 120
with torch.no_grad():
    for _ in range(N):
        ctx = gen[-cfg.seq_len:]
        x = torch.tensor([ctx])
        logits, _ = model(x)
        lg = logits[0, -1].clone() / TEMP
        # repetition penalty
        for t in hist[-REPHIST:]:
            if 0 <= t < lg.numel():
                lg[t] = lg[t] / REP if lg[t] > 0 else lg[t] * REP
        # top-k
        if TOPK and TOPK < lg.numel():
            v, _ = torch.topk(lg, TOPK)
            lg[lg < v[-1]] = -1e9
        p = torch.softmax(lg, dim=-1)
        nxt = torch.multinomial(p, 1).item()
        gen.append(nxt); hist.append(nxt)

out = tok.decode(gen)
print(out)
print("-" * 60)
print(f"(prompt + {N} generated tokens)")
