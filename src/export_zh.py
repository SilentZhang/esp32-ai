"""Export the Chinese "红楼梦-style" trained PLE model to a flat binary that
the C inference (firmware/common/llm.h) can mmap, plus a golden logits reference.

Sibling of src/export.py. Differences:
  - checkpoint directory: runs/zh/ (not runs/)
  - output directory:    firmware/model/zh/ (not firmware/model/)
  - golden prompt is "黛玉道：" (Chinese, matches the trained style) so the
    prompt ids are valid under the Chinese BPE vocabulary.

Binary format (int4 group-wise quant + fp32 norms) is identical to export.py,
so the C loader in firmware/common/llm.h works unchanged.

Run:  uv run python src/export_zh.py ple-honglou-s0
"""

import os
import struct
import sys

import numpy as np
import torch

from model import Config, TinyLM
from quantize import quantize_groupwise

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs", "zh")
OUT = os.path.join(HERE, "..", "firmware", "model", "zh")
MAGIC = 0x504C4531  # "PLE1"  -- same as export.py; C loader already checks this
GROUP = 128

# HARD 14 MB budget on the final flat binary. Matches train_zh.py's
# MAX_MODEL_BIN_BYTES so the upfront check there stays in sync with the
# exporter's actual gate. partitions.csv allocates 0xEE0000 bytes (14.91 MB)
# to the 'model' partition, but the user asked for 14 MB max as headroom for
# firmware-side features. We FAIL (not just warn) so users who misconfigure
# training don't end up with a binary they can't flash.
MAX_MODEL_BIN_BYTES = 14 * 1024 * 1024

# Tokenizer path (used only to translate the Chinese golden prompt into ids).
TOK_PATH = os.path.join(HERE, "..", "data", "zh", "bpe_zh{V}.json")


def quant_pack(w, group=GROUP):
    """Identical to export.py.quant_pack (kept local so file is self-contained
    and nothing in export.py needs to be touched for Chinese runs)."""
    w = w.float()
    out_shape = w.shape
    x = w.reshape(-1, out_shape[-1])
    rows, cols = x.shape
    n_groups = (cols + group - 1) // group
    q = torch.zeros(rows, cols)
    dq = torch.zeros(rows, cols)
    scales = torch.zeros(rows, n_groups)
    for gi in range(n_groups):
        a, b = gi * group, min((gi + 1) * group, cols)
        seg = x[:, a:b]
        sc = (seg.abs().amax(dim=1, keepdim=True) / 7).clamp_min(1e-8)
        sc = sc.half().float()
        scales[:, gi] = sc.squeeze(1)
        qi = torch.clamp(torch.round(seg / sc), -7, 7)
        q[:, a:b] = qi
        dq[:, a:b] = qi * sc
    dq = dq.reshape(out_shape)

    codes = (q.to(torch.int16) + 8).to(torch.uint8).numpy()
    row_bytes = (cols + 1) // 2
    packed = np.zeros((rows, row_bytes), dtype=np.uint8)
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed[:, : lo.shape[1]] = lo
    packed[:, : hi.shape[1]] |= (hi << 4)
    scales16 = scales.numpy().astype(np.float16)
    return packed.reshape(-1), scales16.reshape(-1), dq


def _load_tokenizer(vocab_size):
    """Lazy tokenizer import; we only need it for the golden-prompt encode."""
    from tokenizers import Tokenizer
    path = TOK_PATH.format(V=vocab_size)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `uv run python data/zh/prepare_zh.py "
            f"--vocab {vocab_size}` first."
        )
    return Tokenizer.from_file(path)


def _encode_golden_prompt(tokenizer, text, min_len=8):
    """Encode the Chinese golden prompt; pad with deterministic trailing ids
    if it's shorter than 8 tokens (golden convention kept from export.py)."""
    ids = tokenizer.encode(text).ids
    if len(ids) < min_len:
        # pad with eot then 0..N pattern (same arbitrary fixed ids).
        eot = tokenizer.token_to_id("<|endoftext|>") or 1
        filler = [eot] + list(range(min_len - len(ids) - 1))
        ids = ids + filler[: min_len - len(ids)]
    return ids[:min_len]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "ple-honglou-s0"
    os.makedirs(OUT, exist_ok=True)

    ck_path = os.path.join(RUNS, f"{tag}.pt")
    if not os.path.exists(ck_path):
        raise SystemExit(
            f"ERROR: checkpoint not found at {ck_path}. "
            f"Run `uv run python src/train_zh.py ...` first."
        )
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    model = TinyLM(cfg)
    model.load_state_dict(ck["state"])
    model.eval()
    print(f"loaded {ck_path}  (vocab={cfg.vocab_size} D={cfg.d_model} "
          f"L={cfg.n_layers} PLE={cfg.ple_dim})")

    # Ordered list: (name, tensor, is_quant). Same order as export.py so the
    # C loader's hard-coded read sequence matches.
    plan = []
    sd = model.state_dict()

    def add(name, quant):
        plan.append((name, sd[name], quant))

    add("tok_emb.weight", True)
    add("ple_model_proj.weight", True)
    add("ple_proj_norm.weight", False)
    add("ple_table.weight", True)
    for i in range(cfg.n_layers):
        p = f"blocks.{i}."
        add(p + "attn_norm.weight", False)
        add(p + "attn.qkv.weight", True)
        add(p + "attn.proj.weight", True)
        add(p + "ffn_norm.weight", False)
        add(p + "ffn.gate.weight", True)
        add(p + "ffn.up.weight", True)
        add(p + "ffn.down.weight", True)
        add(p + "ple_gate.weight", True)
        add(p + "ple_proj.weight", True)
        add(p + "ple_norm.weight", False)
    add("out_norm.weight", False)

    # Reconstruct dequantized state dict to drive the golden forward.
    dq_sd = {k: v.clone() for k, v in sd.items()}
    blobs = []
    for name, t, quant in plan:
        if quant:
            packed, scales, dq = quant_pack(t)
            dq_sd[name] = dq
            blobs.append(("Q", name, t.shape, packed, scales))
        else:
            blobs.append(("F", name, t.shape,
                          t.contiguous().numpy().astype(np.float32), None))

    # ---- Write binary -----------------------------------------------------
    bin_path = os.path.join(OUT, "model.bin")
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<I", MAGIC))
        for v in [cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads,
                  cfg.ffn_hidden, cfg.ple_dim, cfg.seq_len, GROUP]:
            f.write(struct.pack("<i", v))
        f.write(struct.pack("<f", cfg.rope_theta))
        for entry in blobs:
            kind = entry[0]
            if kind == "Q":
                _, _, _, packed, scales = entry
                f.write(struct.pack("<i", GROUP))
                f.write(packed.tobytes())
                f.write(scales.tobytes())
            else:
                _, _, _, arr, _ = entry
                f.write(arr.tobytes())
    actual = os.path.getsize(bin_path)
    size_mb = actual / 1e6
    limit_mb = MAX_MODEL_BIN_BYTES / 1e6
    print(f"\nwrote {bin_path}  ({size_mb:.2f} / {limit_mb:.2f} MB)  {len(plan)} tensors")
    if actual > MAX_MODEL_BIN_BYTES:
        # Delete the oversized file so the user doesn't accidentally flash it.
        try:
            os.remove(bin_path)
        except OSError:
            pass
        raise SystemExit(
            f"\n  ERROR: model.bin = {size_mb:.2f} MB exceeds the 14.00 MB "
            f"HARD CAP (firmware partition reserves 14.91 MB, but user "
            f"requires <= 14 MB for other firmware features).\n"
            f"  You must RE-TRAIN with smaller params:\n"
            f"    V  = {cfg.vocab_size}  (reduce with --vocab, e.g. 8192)\n"
            f"    D  = {cfg.d_model}\n"
            f"    L  = {cfg.n_layers}\n"
            f"    PLE= {cfg.ple_dim}\n"
            f"    FFN= {cfg.ffn_hidden}\n"
            f"  See train_zh.py [size-check] printout for exact MB estimate."
        )
    if actual > 0.98 * MAX_MODEL_BIN_BYTES:
        print(f"WARNING: binary is within 2% of the 14.00 MB cap.")

    # Tie head (same dequantized tok_emb) before running golden.
    if "head.weight" in dq_sd:
        dq_sd["head.weight"] = dq_sd["tok_emb.weight"]

    # ---- Golden: run forward on a Chinese prompt -------------------------
    tok = _load_tokenizer(cfg.vocab_size)
    golden_text = "黛玉道："
    prompt = _encode_golden_prompt(tok, golden_text, 8)
    print(f"golden prompt text:  {golden_text!r}")
    print(f"golden prompt ids:   {prompt}")
    print(f"golden round-trip:   {tok.decode(prompt)!r}")

    gold = TinyLM(cfg)
    gold.load_state_dict(dq_sd)
    gold.eval()
    ids = torch.tensor([prompt])
    with torch.no_grad():
        logits, _ = gold(ids)
    last = logits[0, -1].numpy().astype(np.float32)
    np.savez(os.path.join(OUT, "golden.npz"),
             prompt=np.array(prompt, dtype=np.int32), logits=last)
    with open(os.path.join(OUT, "golden.txt"), "w") as gf:
        gf.write(f"{len(prompt)}\n")
        gf.write(" ".join(str(t) for t in prompt) + "\n")
        gf.write("\n".join(f"{v:.6f}" for v in last) + "\n")
    top5 = last.argsort()[-5:][::-1]
    top5_decoded = []
    for tid in top5:
        decoded = tok.decode([int(tid)]) if 0 <= tid < cfg.vocab_size else "<out-of-vocab>"
        top5_decoded.append(f"{int(tid)}={decoded!r}")
    print(f"golden: last-pos top5 ids = {top5.tolist()}")
    print(f"golden: top5 decoded   = [{', '.join(top5_decoded)}]")
    print(f"golden: logit range [{last.min():.3f}, {last.max():.3f}]")
    print(f"\nassets are ready:")
    print(f"  model.bin   -> {bin_path}")
    print(f"  golden.npz  -> {os.path.join(OUT, 'golden.npz')}")
    print(f"  golden.txt  -> {os.path.join(OUT, 'golden.txt')}")


if __name__ == "__main__":
    main()
