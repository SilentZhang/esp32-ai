"""Train the 红楼梦-style toy model on the Chinese corpus from data/zh/.

This is a sibling of src/train.py -- it reuses model.py / make_model unchanged
but points at the Chinese token bins (data/zh/train_zh{V}.bin) and writes
checkpoints to runs/zh/ so nothing mixes with the English TinyStories runs.

Default hyperparameters are tuned for the small Chinese corpus (~100万字)
recommended in the "小而美" plan:
  --seq-len 128     (shorter context; 红楼梦 prose is locally coherent)
  --batch-size 16
  --steps 3000      (2000 pretrain-equivalent + 1000 style-finetune-equivalent
                     on the merged honglou+lindaiyu corpus)

HARD BUDGET (the model.bin after export must fit the 14 MB cap):
  export_zh.py will REFUSE to write if model.bin exceeds 14 MB. train_zh.py
  pre-computes the same size estimate here and aborts with a clear error if
  the user's (V, d_model, n_layers, ple_dim, ffn_hidden) config overshoots.
  The default super-tiny config (V=4096, D=128, L=6, PLE=64, H=4) sits well
  under the cap.

Usage:
  uv run python src/train_zh.py --arm ple --vocab 4096 --tag honglou --steps 3000
  uv run python src/train_zh.py --arm ple --vocab 4096 --tag honglou --steps 1000 \
      --resume ple-honglou-s0   # two-phase: continue from a checkpoint
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import Config, TinyLM, make_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "zh")   # <-- Chinese corpus
RUNS = os.path.join(HERE, "..", "runs", "zh")   # <-- Chinese checkpoints

# Matches GROUP=128 in src/export_zh.py / src/export.py. Any change here must
# stay in sync with the exporter's group-wise int4 packing constant.
QUANT_GROUP = 128
# Must match `partitions.csv` model partition size minus a safety margin.
# partitions.csv allocates 0xEE0000 bytes = 15630336 bytes (14.91 MB). We
# require < 14 MB so we keep room for future firmware features without
# rebuilding the partition layout.
MAX_MODEL_BIN_BYTES = 14 * 1024 * 1024  # 14,680,064  (14.00 MB)


# ==========================================================================
# Exported model.bin size estimator.
# ==========================================================================
# The PLE1 file format (see export_zh.py) is, in order:
#   HEADER          10 * int32 + 1 float32         = 44 bytes
#   per QUANT tensor: 1 int32 GROUP marker
#                     + R*ceil(C/2)   int4 codes   (packed 2-per-byte, ragged)
#                     + R*ceil(C/G)*2 fp16 scales
#   per FP32 tensor:  R*C*4 bytes (raw fp32)
# The tensors and their shapes come from export.py / export_zh.py's fixed
# plan:
#   tok_emb          (V, D)         quant
#   ple_model_proj   (D, L*P)       quant
#   ple_proj_norm    (L*P,)         fp32
#   ple_table        (V, L*P)       quant
#   per layer: attn_norm (D) fp32
#                attn_qkv (D, 3D)   quant
#                attn_proj (D, D)   quant
#                ffn_norm (D) fp32
#                ffn_gate (D, F)    quant
#                ffn_up   (D, F)    quant
#                ffn_down (F, D)    quant
#                ple_gate (D, P)    quant
#                ple_proj (P, D)    quant
#                ple_norm (D)       fp32
#   out_norm (D) fp32

def _i4(R, C, G=QUANT_GROUP):
    """Bytes for a single quant (R, C) tensor: GROUP int32 marker + codes + scales."""
    codes = R * ((C + 1) // 2)
    ng = (C + G - 1) // G
    scales = R * ng * 2
    return 4 + codes + scales

def _f32(R, C=1):
    return R * C * 4


def model_bin_bytes(cfg: Config) -> int:
    """Exact upper-bound size estimate for the PLE1-exported model.bin.
    Raises ValueError for arm != ple because export_zh.py only supports ple."""
    V, D, L, P, F = cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.ple_dim, cfg.ffn_hidden
    # Header + rope_theta float
    hdr = 10 * 4 + 4
    total = hdr
    LP = L * P
    total += _i4(V, D)                      # tok_emb
    total += _i4(D, LP)                     # ple_model_proj
    total += _f32(LP)                       # ple_proj_norm
    total += _i4(V, LP)                     # ple_table
    for _ in range(L):
        total += _f32(D)                    # attn_norm
        total += _i4(D, 3 * D)              # attn_qkv
        total += _i4(D, D)                  # attn_proj
        total += _f32(D)                    # ffn_norm
        total += _i4(D, F)                  # ffn_gate
        total += _i4(D, F)                  # ffn_up
        total += _i4(F, D)                  # ffn_down
        total += _i4(D, P)                  # ple_gate
        total += _i4(P, D)                  # ple_proj
        total += _f32(D)                    # ple_norm
    total += _f32(D)                        # out_norm
    return total


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Batcher:
    """Same as train.py's Batcher but reads from data/zh/ with the _zh{V} suffix."""

    def __init__(self, split, batch_size, seq_len, device, vocab):
        self.path = os.path.join(DATA, f"{split}_zh{vocab}.bin")
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"{self.path} not found. Run `uv run python data/zh/prepare_zh.py "
                f"--vocab {vocab}` first."
            )
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.bs, self.sl, self.device = batch_size, seq_len, device
        self.rng = np.random.default_rng(1234 if split == "val" else None)

    def __call__(self):
        ix = self.rng.integers(0, len(self.data) - self.sl - 1, self.bs)
        x = np.stack([self.data[i: i + self.sl] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1: i + 1 + self.sl] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)


@torch.no_grad()
def evaluate(model, batcher, iters):
    model.eval()
    batcher.rng = np.random.default_rng(1234)
    losses = [model(*batcher())[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser(description="Train 红楼梦-style model")
    ap.add_argument("--arm", required=True,
                    choices=["baseline", "ple", "ple_notable", "fatembed", "bigcore"])
    ap.add_argument("--target-core", type=int, default=1_500_000)
    ap.add_argument("--steps", type=int, default=3000)        # <-- 3000, not 4000
    ap.add_argument("--batch-size", type=int, default=16)     # <-- 16, not 32
    ap.add_argument("--seq-len", type=int, default=128)       # <-- 128, not 512
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--ple-dim", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--rope-theta", type=float, default=10000.0,
                    help="RoPE base frequency. Set 1e6 to match MiniMind when "
                         "resuming from a transferred MiniMind init (keeps q/k "
                         "rotations bit-identical to the source pretraining).")
    ap.add_argument("--fixed-ffn", type=int, default=None)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="honglou")
    ap.add_argument("--resume", default=None,
                    help="checkpoint name (without .pt) to resume from, e.g. "
                         "ple-honglou-s0 -- enables two-phase training")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    os.makedirs(RUNS, exist_ok=True)

    base = Config(seq_len=args.seq_len, ple_dim=args.ple_dim, vocab_size=args.vocab,
                  d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
                  rope_theta=args.rope_theta)
    model = make_model(args.arm, args.target_core, base, fixed_ffn=args.fixed_ffn).to(device)
    budget = model.param_budget()
    cfg = model.cfg

    # ---- 14 MB model.bin HARD CAP CHECK (export_zh.py will refuse) ----
    if args.arm == "ple":
        est = model_bin_bytes(cfg)
        head_mb = cfg.vocab_size * cfg.d_model / 1e6  # rough sanity
        print(f"[size-check] arm=ple V={cfg.vocab_size} D={cfg.d_model} "
              f"L={cfg.n_layers} PLE={cfg.ple_dim} FFN={cfg.ffn_hidden} "
              f"-> est. model.bin = {est / 1024 / 1024:.2f} MB "
              f"(hard cap {MAX_MODEL_BIN_BYTES / 1024 / 1024:.0f} MB)")
        if est > MAX_MODEL_BIN_BYTES:
            raise SystemExit(
                f"\n  ERROR: estimated model.bin = {est/1024/1024:.2f} MB > "
                f"the 14 MB hard cap. export_zh.py will REFUSE to write.\n"
                f"  Reduce --vocab (currently {cfg.vocab_size}) or --d-model "
                f"or --n-layers or --ple-dim.\n"
                f"  Suggestion: use --vocab <= 16384 with D=128 L=6, or "
                f"--vocab <= 8192 if you push D=192 L=8 etc."
            )
    else:
        print(f"[size-check] arm={args.arm!r} -- size-check skipped (only ple "
              f"is exportable via export_zh.py).")

    # ---- Optionally resume from a previous checkpoint --------------------
    start_step = 0
    if args.resume:
        ck_path = os.path.join(RUNS, f"{args.resume}.pt")
        if not os.path.exists(ck_path):
            # 也允许从英文 TinyStories checkpoint 迁移（只加载不冲突的层，
            # tok_emb 因 vocab 不同会被跳过 -- 这正好让模型重新学中文词嵌入）
            ck_path = os.path.join(HERE, "..", "runs", f"{args.resume}.pt")
        if os.path.exists(ck_path):
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            sd = ck["state"]
            # 只加载形状完全匹配的参数（vocab 不同时 tok_emb/head 会被跳过）
            own = model.state_dict()
            loaded = {k: v for k, v in sd.items()
                      if k in own and own[k].shape == v.shape}
            model.load_state_dict(own, strict=False)
            # 手动覆盖能匹配的
            own.update(loaded)
            model.load_state_dict(own, strict=False)
            n_loaded = len(loaded)
            n_total = len(own)
            print(f"resumed from {args.resume}: loaded {n_loaded}/{n_total} tensors "
                  f"(vocab-dependent layers reinit)")
            start_step = ck.get("step", 0) if isinstance(ck.get("step"), int) else 0
        else:
            print(f"WARNING: resume target {args.resume}.pt not found; training from scratch")

    # No weight decay on 1-D params (norms) or on lookup tables.
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "table" in n or "tok_emb" in n else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    train_b = Batcher("train", args.batch_size, args.seq_len, device, args.vocab)
    val_b = Batcher("val", args.batch_size, args.seq_len, device, args.vocab)

    name = f"{args.arm}{'-' + args.tag if args.tag else ''}-s{args.seed}"
    history, best = [], float("inf")
    t0 = time.time()

    total_steps = args.steps + start_step
    for step in range(start_step, total_steps):
        lr = lr_at(step - start_step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = train_b()
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == total_steps - 1:
            vl = evaluate(model, val_b, args.eval_iters)
            best = min(best, vl)
            tok = (step + 1) * args.batch_size * args.seq_len
            history.append({"step": step, "tokens": tok, "train": loss.item(),
                            "val": vl})
            print(
                f"{name} step {step:5d} | tok {tok / 1e6:6.1f}M | "
                f"train {loss.item():.4f} | val {vl:.4f} | "
                f"ppl {math.exp(vl):7.2f} | {time.time() - t0:5.0f}s",
                flush=True,
            )

    result = {
        "arm": args.arm,
        "seed": args.seed,
        "tag": args.tag,
        "config": {k: v for k, v in cfg.__dict__.items()},
        "params": budget,
        "final_val": history[-1]["val"],
        "best_val": best,
        "final_ppl": math.exp(history[-1]["val"]),
        "tokens_seen": (total_steps) * args.batch_size * args.seq_len,
        "steps": total_steps,
        "wall_seconds": time.time() - t0,
        "history": history,
        "corpus": "zh",
    }
    with open(os.path.join(RUNS, f"{name}.json"), "w") as f:
        json.dump(result, f, indent=2)
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "step": total_steps},
               os.path.join(RUNS, f"{name}.pt"))
    print(f"\n{name} DONE  core={budget['core']:,}  table={budget['table']:,}  "
          f"val={result['final_val']:.4f}  ppl={result['final_ppl']:.2f}")
    print(f"  checkpoint -> {os.path.join(RUNS, name + '.pt')}")
    print(f"  export with:  uv run python src/export_zh.py {name}")


if __name__ == "__main__":
    main()
