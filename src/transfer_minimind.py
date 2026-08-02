"""Transfer MiniMind2-Small pretrained weights into the PLE TinyLM architecture.

方案 A: 把 MiniMind2-Small (d=512, L=8, GQA kv=2, no qk-norm) 的预训练权重迁移
进 PLE 架构做初始化，再在中文语料上继续训练。ESP32 的 14 MB 闪存上限装不下完整
8 层 + V=8192 词表，所以取 MiniMind 的前 6 层（注意力/FFN/范数全部精确匹配，
无需任何维度截断），PLE 模块与词嵌入保留 PLE 自身的初始化（词表不同无法迁移）。

为什么这是一次"干净"迁移:
  * MiniMind2-Small 与 PLE 都是 RMSNorm + RoPE + SwiGLU + MHA 风格注意力，且
    MiniMind2-Small (历史版本) **没有 q/k RMSNorm**，与 PLE 完全一致 —— 不存在
    架构组件缺失需要折叠的问题。
  * head_dim=64 双方一致 (512/8)。RoPE 频率公式相同 (theta^(-2i/head_dim))；
    MiniMind 的 rotate-half 与 PLE 的 split-half 旋转效果完全相同 (都是把第 i 维
    与第 i+head_dim/2 维配对)。设 rope_theta=1e6 即可让 RoPE 逐位一致。
  * 唯一差异是 GQA(2 kv头) vs MHA(8 头)：把每个 kv 头重复 n_rep=4 次展开成 8 头，
    数学上等价于 GQA 的 repeat_kv，注意力模式不变。

不能迁移的张量 (保留 PLE 初始化):
  * tok_emb / head (tied): 词表不同 (MiniMind 6400 vs 我们的 zh BPE 8192)，
    token id 不对应 —— 重新学习中文词嵌入正是继续训练要做的。
  * ple_table / ple_model_proj / ple_proj_norm / 每层 ple_gate,ple_proj,ple_norm:
    PLE 专属模块，MiniMind 无对应。ple_norm.weight 被 PLE 初始化为 0，使 PLE 分支
    在 step 0 是精确 no-op —— 模型从"纯 MiniMind 身体"出发，PLE 分支逐步学到东西。

Usage:
  conda run -n stm32 python src/transfer_minimind.py
  # 然后:
  conda run -n stm32 python src/train_zh.py --arm ple --vocab 8192 --tag minimind \
      --d-model 512 --n-layers 6 --n-heads 8 --ple-dim 32 --fixed-ffn 1408 \
      --rope-theta 1000000 --seq-len 128 --batch-size 16 --steps 5000 \
      --resume ple-minimind-init-s0
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Config, make_model          # noqa: E402
from train_zh import model_bin_bytes, MAX_MODEL_BIN_BYTES, RUNS  # noqa: E402

# ---- MiniMind2-Small geometry (confirmed by inspecting pretrain_512.pth) ----
MM_HIDDEN = 512
MM_N_LAYERS = 8            # source has 8; we transfer the first N_TRANSFER
MM_N_HEADS = 8
MM_KV_HEADS = 2            # GQA
MM_HEAD_DIM = 64           # = MM_HIDDEN // MM_N_HEADS
MM_INTER = 1408
MM_VOCAB = 6400

# ---- PLE target geometry (chosen to fit the 14 MB cap with V=8192) -----------
PLE_VOCAB = 8192           # matches bpe_zh8192.json + train_zh8192.bin
PLE_DIM_MODEL = 512        # == MM_HIDDEN  (exact match -> clean transfer)
PLE_N_LAYERS = 6           # take MiniMind layers 0..5 (8 layers won't fit 14 MB)
PLE_N_HEADS = 8            # == MM_N_HEADS
PLE_PLE_DIM = 32
PLE_FFN = 1408             # == MM_INTER   (exact match -> clean transfer)
PLE_SEQ_LEN = 128
PLE_ROPE_THETA = 1e6       # == MiniMind   (RoPE bit-identical)


def expand_gqa_kv(w: torch.Tensor, kv_heads: int, n_heads: int, head_dim: int) -> torch.Tensor:
    """Expand a GQA k/v projection weight to full MHA by repeating each kv head.

    w: (kv_heads*head_dim, hidden)  ->  (n_heads*head_dim, hidden)
    Repetition order [h0,h0,...,h1,h1,...] matches torch's repeat_kv, so q head i
    still attends to the same kv head as in the original GQA model.
    """
    assert w.shape[0] == kv_heads * head_dim, (w.shape, kv_heads, head_dim)
    hidden = w.shape[1]
    n_rep = n_heads // kv_heads
    assert n_heads == kv_heads * n_rep
    # (kv_heads, head_dim, hidden) -> repeat kv_heads dim -> (n_heads, head_dim, hidden)
    w = w.view(kv_heads, head_dim, hidden).repeat(n_rep, 1, 1)
    return w.reshape(n_heads * head_dim, hidden).contiguous()


def main():
    ap = argparse.ArgumentParser(description="Transfer MiniMind2-Small -> PLE TinyLM")
    ap.add_argument("--src", default=r"D:\DEV\repo\minimind\checkpoints\pretrain_512.pth",
                    help="MiniMind2-Small checkpoint (pretrain_512.pth)")
    ap.add_argument("--n-transfer", type=int, default=PLE_N_LAYERS,
                    help="how many of MiniMind's 8 layers to transfer (default 6)")
    ap.add_argument("--tag", default="ple-minimind-init-s0")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        sys.exit(f"source checkpoint not found: {args.src}")

    # ---- build the PLE target model (fixed_ffn so ffn isn't re-solved) -------
    cfg = Config(arm="ple", vocab_size=PLE_VOCAB, d_model=PLE_DIM_MODEL,
                 n_layers=args.n_transfer, n_heads=PLE_N_HEADS,
                 ffn_hidden=PLE_FFN, ple_dim=PLE_PLE_DIM,
                 seq_len=PLE_SEQ_LEN, rope_theta=PLE_ROPE_THETA)
    model = make_model("ple", target_core=0, base=cfg, fixed_ffn=PLE_FFN, verbose=True)
    cfg = model.cfg  # make_model may have copied fields

    # ---- 14 MB cap check (export_zh.py will refuse otherwise) ----------------
    est = model_bin_bytes(cfg)
    print(f"[size-check] V={cfg.vocab_size} D={cfg.d_model} L={cfg.n_layers} "
          f"P={cfg.ple_dim} F={cfg.ffn_hidden} H={cfg.n_heads} "
          f"-> est. model.bin = {est/1024/1024:.2f} MB "
          f"(cap {MAX_MODEL_BIN_BYTES/1024/1024:.0f} MB)")
    if est > MAX_MODEL_BIN_BYTES:
        sys.exit(f"ERROR: estimated {est/1024/1024:.2f} MB > 14 MB cap. "
                 f"Reduce --n-transfer or ple_dim.")

    # ---- load MiniMind source ------------------------------------------------
    print(f"\nloading MiniMind2-Small: {args.src}")
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    mm = ck["state"] if isinstance(ck, dict) and "state" in ck else ck
    if hasattr(mm, "state_dict"):
        mm = mm.state_dict()
    print(f"  source: {len(mm)} tensors, "
          f"embed={tuple(mm['model.embed_tokens.weight'].shape)}, "
          f"dtype={mm['model.embed_tokens.weight'].dtype}")

    # sanity: confirm source geometry matches expectations
    q0 = mm["model.layers.0.self_attn.q_proj.weight"]
    k0 = mm["model.layers.0.self_attn.k_proj.weight"]
    g0 = mm["model.layers.0.mlp.gate_proj.weight"]
    assert q0.shape == (MM_N_HEADS * MM_HEAD_DIM, MM_HIDDEN), q0.shape
    assert k0.shape == (MM_KV_HEADS * MM_HEAD_DIM, MM_HIDDEN), k0.shape
    assert g0.shape == (MM_INTER, MM_HIDDEN), g0.shape
    if args.n_transfer > MM_N_LAYERS:
        sys.exit(f"--n-transfer {args.n_transfer} > source layers {MM_N_LAYERS}")

    # ---- transfer layer-by-layer --------------------------------------------
    own = model.state_dict()
    transferred, skipped = [], []
    for l in range(args.n_transfer):
        p = f"model.layers.{l}"
        # qkv: concat q, expand(k), expand(v) along output (row) dim.
        q = mm[f"{p}.self_attn.q_proj.weight"].float()
        k = expand_gqa_kv(mm[f"{p}.self_attn.k_proj.weight"].float(),
                          MM_KV_HEADS, MM_N_HEADS, MM_HEAD_DIM)
        v = expand_gqa_kv(mm[f"{p}.self_attn.v_proj.weight"].float(),
                          MM_KV_HEADS, MM_N_HEADS, MM_HEAD_DIM)
        qkv = torch.cat([q, k, v], dim=0)        # (3*D, D) == (1536, 512)
        dst = f"blocks.{l}.attn.qkv.weight"
        assert own[dst].shape == qkv.shape, (dst, own[dst].shape, qkv.shape)
        own[dst] = qkv; transferred.append(dst)

        for src_name, dst_name in [
            (f"{p}.self_attn.o_proj.weight",      f"blocks.{l}.attn.proj.weight"),
            (f"{p}.mlp.gate_proj.weight",         f"blocks.{l}.ffn.gate.weight"),
            (f"{p}.mlp.up_proj.weight",           f"blocks.{l}.ffn.up.weight"),
            (f"{p}.mlp.down_proj.weight",         f"blocks.{l}.ffn.down.weight"),
            (f"{p}.input_layernorm.weight",       f"blocks.{l}.attn_norm.weight"),
            (f"{p}.post_attention_layernorm.weight", f"blocks.{l}.ffn_norm.weight"),
        ]:
            t = mm[src_name].float()
            assert own[dst_name].shape == t.shape, (dst_name, own[dst_name].shape, t.shape)
            own[dst_name] = t; transferred.append(dst_name)

    # final norm
    t = mm["model.norm.weight"].float()
    assert own["out_norm.weight"].shape == t.shape
    own["out_norm.weight"] = t; transferred.append("out_norm.weight")

    # vocab-dependent + PLE-specific: keep PLE init (don't touch own[...]).
    for k in own:
        if k not in transferred:
            skipped.append(k)

    # load the assembled state (strict=True: every target tensor accounted for)
    model.load_state_dict(own, strict=True)

    print(f"\ntransferred {len(transferred)} tensors from MiniMind:")
    for t in transferred[:12]:
        print("  +", t)
    if len(transferred) > 12:
        print(f"  ... (+{len(transferred)-12} more)")
    print(f"\nkept PLE init ({len(skipped)} tensors, vocab/PLE-specific):")
    for k in skipped:
        print("  -", k)

    # ---- quick forward sanity (does it run without NaN?) ---------------------
    model.eval()
    with torch.no_grad():
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        logits, loss = model(x, x)
    print(f"\n[forward sanity] logits={tuple(logits.shape)} loss={loss.item():.3f} "
          f"(nan={torch.isnan(logits).any().item()})")

    # ---- save checkpoint consumable by `train_zh.py --resume` ---------------
    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, f"{args.tag}.pt")
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict(), "step": 0}, out)
    print(f"\nsaved -> {out}")
    print(f"\nNext: continue-train with")
    print(f"  conda run -n stm32 python src/train_zh.py --arm ple --vocab {cfg.vocab_size} "
          f"--tag minimind --d-model {cfg.d_model} --n-layers {cfg.n_layers} "
          f"--n-heads {cfg.n_heads} --ple-dim {cfg.ple_dim} --fixed-ffn {cfg.ffn_hidden} "
          f"--rope-theta {int(cfg.rope_theta)} --seq-len {cfg.seq_len} "
          f"--batch-size 16 --steps 5000 --resume {args.tag}")


if __name__ == "__main__":
    main()
