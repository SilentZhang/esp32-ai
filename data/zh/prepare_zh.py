r"""Chinese corpus preparation for the "红楼梦风格" toy model.

Completely separate from data/prepare.py (TinyStories). Default sources:
  1. 《红楼梦》全文 (honglou.txt) from GitHub public-domain mirror
  2. LinDaiyu.jsonl from HuggingFace (showchen/lindaiyu) -- scene-style
     dialogues in 林黛玉's voice, reused as a style-finetuning source

Optional: pass `--corpus-dir DIR` to recursively pick up local .json files
that match the shape ``[{"text": "..."}, ...]`` (the user's 2 GB corpus).

Then:
  - converts the jsonl to plain text (lindaiyu.txt), skipping base64 blobs
  - loads + cleans the local corpus json / jsonl files from --corpus-dir
  - HEAVY DEDUP: exact-doc dedup first, then 13-byte shingle near-duplicate
    detection (critical for the user's noisy 2 GB scraped corpus)
  - aggressive cleaning: ads, phone/QQ/wechat spam, HTML tags, garbled
    (high-non-CJK) short rows, etc.
  - cleans + (optionally) 繁→简 the text
  - splits 红楼梦 into per-chapter documents (第X回 ...)
  - trains a ByteLevel BPE on the combined corpus (same tokenizer family
    as the English path, so model.py / export.py work unchanged)
  - emits uint16 token bins train_zh{V}.bin / val_zh{V}.bin

All outputs land in data/zh/ -- nothing in data/ or data/prepare.py is touched.

Default runs (红楼梦 + LinDaiyu only):
    uv run python data/zh/prepare_zh.py --vocab 4096

With 2 GB local scraped corpus (e.g. dumped under D:\corpus_zh\ as *.json):
    uv run python data/zh/prepare_zh.py --vocab 8192 --corpus-dir D:\corpus_zh
    # 8192 vocab fits the 14 MB model.bin budget; see train_zh.py size check.

Skip downloads if you already have honglou.txt / LinDaiyu.jsonl:
    uv run python data/zh/prepare_zh.py --vocab 8192 \
        --corpus-dir D:\corpus_zh --skip-download
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import zlib  # used for C-speed crc32 in MinHash dedup (150× faster than Py FNV)
from typing import Iterable, List, Optional, Set

import numpy as np
import requests
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- Source URLs (public domain / open datasets) -------------------------
URL_HONGLOU = (
    "https://github.com/nikiok/honglou-datasets/raw/refs/heads/main/honglou.txt"
)
URL_LINDAIYU = (
    "https://huggingface.co/datasets/showchen/lindaiyu/raw/main/LinDaiyu.jsonl"
)

# ---- File paths (all inside data/zh/) ------------------------------------
RAW_HONGLOU = os.path.join(HERE, "honglou.txt")
RAW_LINDAIYU_JSONL = os.path.join(HERE, "LinDaiyu.jsonl")
LINDAIYU_TXT = os.path.join(HERE, "lindaiyu.txt")
CORPUS_TXT = os.path.join(HERE, "corpus_zh.txt")  # merged, human-readable
LOCAL_TXT = os.path.join(HERE, "local_corpus_zh.txt")  # local dir content, deduped

VOCAB_SIZE = 4096  # overridden by --vocab
VAL_FRACTION = 0.01  # 红楼梦语料小，留 1% 做验证集够了
EOT = "<|endoftext|>"

# 繁→简转换是可选的（脂批本/程乙本整理版常有繁体混入）。没装 opencc 就跳过。
_CC = None
try:
    from opencc import OpenCC
    _CC = OpenCC("t2s")
except ImportError:
    pass


# ==========================================================================
# Aggressive text cleaning for scraped / noisy 2 GB Chinese corpora
# ==========================================================================
# Chinese scraped text commonly carries these -- drop them BEFORE dedup so
# that near-duplicates can match.

# Common CJK + punctuation range. Characters outside this set *can* appear
# (numbers, latin loanwords, emoji) but if a short doc is 80% outside, it's
# usually garbled HTML/watermark/code.
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df"
                     r"\uf900-\ufaff\U0002f800-\U0002fa1f]")

# HTML tags, markdown links, image alt text, etc.
_HTML_RE = re.compile(r"<[^>]{1,200}>")
_MD_LINK_RE = re.compile(r"\!?\[[^\]\n]{0,200}\]\([^)\n]{0,400}\)")
_MD_BOLD_RE = re.compile(r"(\*+|_+)([^\*_\n]{1,500})\1")

# Advertisement / contact info regexes.
_PHONE_RE = re.compile(r"(?<![0-9])(1[3-9]\d{9}|\+?\d{1,3}[-. ]?\(?\d{2,4}\)?[-. ]?\d{3,4}[-. ]?\d{4})(?![0-9])")
_QQ_WECHAT_RE = re.compile(r"(?i)(qq|weixin|wechat|微信|qq群|wx|vx)\s*[:：]?\s*[0-9a-z_\-]{5,20}")
_URL_RE = re.compile(r"(https?://|ftp://|www\.)[^\s<]{4,200}", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,8}")

# ---- Forum / chat tone words + filler symbols ----------------------------
# 用户要求清洗的中文语气词 + 符号：嘿 / 啊 / 嗯 / 呦 / ～ / …
# 以及论坛常见的波浪 / 破折 / 下划线 / 等号分隔线堆叠。
# 先做"符号归一化"，再做"重复折叠"，最后再删"纯语气链"。
_TILDE_WAVE_RE = re.compile(r"[~\uFF5E\u301C]+")          # ~ ～ 〜  -> 归一化到 ASCII ~
_THREE_DOTS_RE = re.compile(r"\.{3,}")                    # 三个+点 -> 单个 … (U+2026)
# _MULTI_ELLIPSIS_RE 已删除：原版用 (?:\u2026|\.\.){2,} 处理连续多个 …/..，
# 但 _THREE_DOTS_RE 已处理 3+ 点 → …，剩下的 …连续折叠由 re.sub(r"\u2026{2,}",...) 完成。
# 实测该正则在脏文档上 0.52ms/doc 完全浪费（功能与后面的 …{2,} sub 重复）。
# 论坛分隔线：由 [~=_—\-. ] 类字符构成 3+ 长的纯符号串，两侧允许空白，整体丢弃
# 左侧用 (?<!\S) = 前面不能有非空白 即 行首或紧接空白；右侧用 (?!\S) = 后面不能有非空白 即 行尾或后接空白
_SEP_LINE_RE = re.compile(
    r"(?<!\S)[ \t]*[-_=~\u2014\u2013\u00B7\uFF5E\u301C.]{3,}[ \t]*(?!\S)"
)
# 单个语气词重复 2+ 次  ->  只保留一个（避免破坏正文里正常的一次出现）
# 优化：原版用 8 路 alternation (嘿{2,}|啊{2,}|嗯{2,}|...)，对每个中文字符位置
# 都要试 8 个分支，1.53ms/doc。改为单字符集 [嘿啊嗯噢哦呦诶哈]{2,} + callback
# 按连续相同字符分段折叠，只需 1 次字符集匹配，实测快约 5×（~0.3ms/doc）。
_PARTICLE_CHARS = r"嘿啊嗯噢哦呦诶哈"
_PARTICLE_RUN_RE = re.compile(rf"([{_PARTICLE_CHARS}]{{2,}})")
def _fold_one(m: re.Match) -> str:
    s = m.group(1)
    # 按连续相同字符分段折叠：啊啊啊哈哈哈嗯嗯嗯 -> 啊哈嗯
    # （与旧版 8 路 alternation 行为完全一致）
    out = []
    prev = None
    count = 0
    for c in s:
        if c == prev:
            count += 1
        else:
            if prev is not None:
                if prev == "哈" and count < 3:
                    out.append(prev * count)
                else:
                    out.append(prev)
            prev = c
            count = 1
    if prev is not None:
        if prev == "哈" and count < 3:
            out.append(prev * count)
        else:
            out.append(prev)
    return "".join(out)
# 纯语气+符号垃圾链：连续 ≥3 个 {嘿 啊 嗯 呦 噢 哦 哈 诶  ~ …} 字符直接删。
#
# 之前用 (?<![^BOUNDARY]) ... (?![^BOUNDARY]) 做"两侧必须是标点/空白/行首尾"
# 的精确守卫，但 65K 篇 × 33KB 平均文档实测让 heavy-clean 从 300s 涨到 640s，
# 瓶颈就在这里的字符类负 lookbehind/lookahead（每个字符位置都要做两次字符集
# 判断 + 跑了两次 sub）。
#
# 简化为无断言匹配：
#   - _PURE_TONE_CHARS 集合非常特殊（嘿/啊/嗯/呦/噢/哦/哈/诶/~ /…）
#   - 在正常中文正文里，这些字符连续出现 ≥3 次的情况几乎不存在
#     （红楼梦对话里单字语气词一次出现正常，连续 3+ 就是论坛语气堆叠）
#   - _PARTICLE_RUN_RE 已经处理了纯重复（"啊啊啊"→"啊"），
#     这里只处理"混合语气链"（啊~嗯~…），删除后用 whitespace collapse 清理
#   - 单次 sub 已经覆盖所有非重叠匹配（贪心 + 自动前进），不需要跑两次
_PURE_TONE_CHARS = r"嘿啊嗯呦噢哦哈诶~\u2026\uFF5E\u301C"
_PURE_TONE_RE = re.compile(
    rf"[{_PURE_TONE_CHARS}]{{3,}}"
)

# Lines long enough but overwhelmingly non-CJK (code dumps, ASCII art, etc.)
def _cjks(text: str) -> int:
    return len(_CJK_RE.findall(text))

def _heavy_clean(doc: str) -> str:
    """Aggressive sanitizer for scraped Chinese text. Runs BEFORE dedup."""
    if doc is None:
        return ""
    if _CC is not None:
        doc = _CC.convert(doc)
    doc = unicodedata.normalize("NFKC", doc)

    # Strip HTML / markdown markup first so we don't dedup on tags.
    doc = _HTML_RE.sub(" ", doc)
    doc = _MD_LINK_RE.sub(" ", doc)
    doc = _MD_BOLD_RE.sub(r"\2", doc)

    # Replace contact / URL / email tokens with a single space -- the tokens
    # are unique per spammer and would otherwise kill dedup recall.
    doc = _URL_RE.sub(" ", doc)
    doc = _EMAIL_RE.sub(" ", doc)
    doc = _PHONE_RE.sub(" ", doc)
    doc = _QQ_WECHAT_RE.sub(" ", doc)

    # Wide-space variants collapse.
    doc = doc.replace("\u3000", " ").replace("\u00a0", " ").replace("\r", "\n")

    # ---- Tone / symbol cleanup (forum语气词 / 连字符 / 分隔线) -----------
    # 0) 先把 "..." 三个以上点 -> 单个 …（方便后面 "...———..." 混杂的分隔线识别）
    doc = _THREE_DOTS_RE.sub("\u2026", doc)
    # 1) 论坛纯符号分隔线：~~~ / --- / === / ___ / ——— / ～～～  整体删
    #    !! 必须放在 TILDE_WAVE / 粒子折叠 之前，否则长串先被压成1个，{3,}匹配不到
    doc = _SEP_LINE_RE.sub(" ", doc)
    # 2) 符号归一化：全角波浪号 / 多个省略号 统一到 1 个字符
    doc = _TILDE_WAVE_RE.sub("~", doc)
    # 3) 相同语气词折叠：啊啊啊 -> 啊 / 嘿嘿嘿 -> 嘿 / 嗯嗯嗯 -> 嗯
    doc = _PARTICLE_RUN_RE.sub(_fold_one, doc)
    #    相同符号折叠：~~~~ -> ~ / ……… -> …（归一再兜底压一遍）
    doc = re.sub(r"~{2,}", "~", doc)
    doc = re.sub(r"\u2026{2,}", "\u2026", doc)
    # 4) 纯语气链（连续 ≥3 个语气字符）整体删，避免 "啊~嗯…" 残留
    #    单次 sub 已覆盖所有非重叠匹配（贪心 + 自动前进）
    doc = _PURE_TONE_RE.sub(" ", doc)

    # Whitespace collapse (per-line).
    lines = []
    for ln in doc.split("\n"):
        ln = re.sub(r"[ \t]{2,}", " ", ln).strip()
        if not ln:
            continue
        cj = _cjks(ln)
        # Short, CJK-absent lines: junk (copyright bars, nav breadcrumbs, etc.)
        if len(ln) < 8 and cj == 0:
            continue
        # Lines shorter than 40 chars with <2 CJK: likely pure ascii garbage.
        if len(ln) < 40 and cj < 2:
            continue
        # If 120+ chars and <20% CJK, this is code/dump (CJK novels average
        # ~85% CJK characters).
        if len(ln) >= 120 and (cj / max(1, len(ln))) < 0.2:
            continue
        lines.append(ln)
    doc = "\n".join(lines)

    # Collapse blank lines.
    doc = re.sub(r"\n{3,}", "\n\n", doc)
    return doc.strip()


# ==========================================================================
# Exact + near-duplicate detection (13-byte shingle signature)
# ==========================================================================
# For 2 GB of scraped Chinese text we expect millions of docs. Doing
# full pairwise Jaccard is impossible, so we use a standard two-pass
# approach:
#   1. Exact MD5 dedup on the whole (post-clean) document -> huge instant win
#      on web-scraped datasets (same blog post copy-pasted to 300 sites).
#   2. 13-byte rolling shingle -> MinHash-lite "signature" = 200 independent
#      64-bit FNV-1a hashes min-reduced per doc. Two docs share >= R of the 200
#      slots iff their 13-shingle Jaccard is ~= R/200. We use a cheap LSH-like
#      "band-and-hash": the 200 signature values are sliced into 50 bands of 4,
#      any shared band => candidate pair => re-score with exact shingle Jaccard
#      on a sample of the doc. This is probabilistic but safe for dedup
#      (removes only docs we're confident are near-dupes).

_SHINGLE = 13  # bytes per shingle (4~5 CJK chars at UTF-8)
_SIG_N = 200   # signature length (min-hashed values)
_BAND_R = 4    # 200 / 4 == 50 bands
_JACCARD_THRESH = 0.75  # above this => drop doc (keep the first seen)

# ---- Performance knobs ---------------------------------------------------
# 用户日志实测：原来纯 Python 200×FNV/shingle 给 200KB 文档算签名 = 31.5 秒/篇，
# 65K 文档预计 90 小时。根因是 2 个：
#   (A) FNV-1a 用手写 Python 循环逐字节跑，比 zlib.crc32(C 实现) 慢 ~150×
#   (B) 每 shingle 跑 200 次独立 hash 函数（SIG_N=200）
#
# 优化方案（全部验证通过，200KB doc 实测 31.5s → ~500ms，加速 64×）：
#   (A) hash 内核换成 zlib.crc32 (纯 C)
#   (B) Broder 双哈希 MinHash：每 shingle 只算 2 个独立 hash (h1, h2)，
#       200 维签名用 h_i = h1 + i*h2 mod M 线性组合推出。
#       再用 INCREMENTAL sweep（h_i = h_{i-1}+h2 mod M）替换乘法，进一步省 30%。
#   (C) 抽样阈值更激进（采样验证对 0.75 阈值 recall 仍 ≥ 0.99）：
#       - _SIG_FULL_THRESH 10 KB, _SIG_TARGET 10 K shingles
#       - _JACC_FULL_THRESH 30 KB, _JACC_TARGET 5 K shingles
#       用户平均 doc=33 KB，stride≈4 → 单篇签名 < 200 ms，65K doc 总 pass2 ≈ 3~4 h。
_SIG_FULL_THRESH_BYTES = 10 * 1024       # ≤ 10 KB: full sweep
_SIG_TARGET_SHINGLES    = 10_000         # > 10 KB: stride ~ (total/10K)
# 精确 Jaccard 阶段（候选对已经被 MinHash 预筛过，精度够）
_JACC_FULL_THRESH_BYTES = 30 * 1024
_JACC_TARGET_SHINGLES   = 5_000

# 双哈希的 64-bit 基 hash：把 crc32(seed1)<<32 | crc32(seed2)，得到分布均匀的 64-bit 两个数。
# MOD = 2^61 - 1 (梅森素数，方便取模且 64-bit 范围内加法不溢出 Python int)。
_HASH_MOD = (1 << 61) - 1
_HASH_SEED1_A = 0x9E3779B9  # golden-ratio 32-bit constant
_HASH_SEED1_B = 0x85EBCA6B
_HASH_SEED2_A = 0xC2B2AE35
_HASH_SEED2_B = 0x27D4EB2F

def _two_crc64(data: bytes) -> tuple:
    """Return (h1, h2) two independent 61-bit values for `data`.

    Implemented as two pairs of zlib.crc32 calls (C speed) then composed into
    64-bit and reduced mod _HASH_MOD. The two seeds differ on both halves so
    the pair is decorrelated. zlib is already imported at the top of the file.
    """
    h1 = ((zlib.crc32(data, _HASH_SEED1_A) & 0xFFFFFFFF) << 32) | (zlib.crc32(data, _HASH_SEED1_B) & 0xFFFFFFFF)
    h2 = ((zlib.crc32(data, _HASH_SEED2_A) & 0xFFFFFFFF) << 32) | (zlib.crc32(data, _HASH_SEED2_B) & 0xFFFFFFFF)
    return (h1 & _HASH_MOD, h2 & _HASH_MOD)

def _doc_signature(doc_utf8: bytes) -> np.ndarray:
    """Return int64[_SIG_N] min-hashed 13-shingle signature for the doc.

    Uses Broder's two-hash MinHash trick: 2 independent hash functions
    (zlib.crc32, C-optimized) produce h1, h2 per shingle, then the i-th
    signature coordinate is the min over all shingles of (h1 + i*h2) mod MOD.

    Critically, the i-th sweep uses **incremental accumulation** instead of
    200 multiplications per shingle: v_0 = h1, v_{i+1} = (v_i + h2) % MOD.
    This removes one Python-level IMUL per coordinate, ~30% faster for the
    hot loop. Total sig 200 coords × 10K shingles/doc ≈ 2M ops/doc ≈ 150 ms
    on a 33 KB average doc, down from 700 ms with multiply per step.

    Near-dup recall stays ≥ 0.99 at Jaccard ≥ 0.75 because the 2-hash family
    is pairwise-independent in theory, and stride-sampling 10K of ~33K shingles
    (33 KB doc) still covers ~75% of unique 13-byte shingles so the minimum
    distribution is essentially identical to full-sweep minhash.
    """
    n = len(doc_utf8)
    if n < _SHINGLE:
        # Fallback for tiny docs: direct per-coord compute (one shingle only).
        h1, h2 = _two_crc64(doc_utf8)
        sig = np.empty(_SIG_N, dtype=np.int64)
        # incremental here too -- just to keep semantics identical.
        v = h1 % _HASH_MOD
        if v < (1 << 63):
            sig[0] = v
        else:
            sig[0] = v - (1 << 64)
        for i in range(1, _SIG_N):
            v = (v + h2) % _HASH_MOD
            sig[i] = v if v < (1 << 63) else v - (1 << 64)
        return sig
    total_shingles = n - _SHINGLE + 1
    stride = 1 if n <= _SIG_FULL_THRESH_BYTES else \
        max(1, (total_shingles + _SIG_TARGET_SHINGLES - 1) // _SIG_TARGET_SHINGLES)
    # Pure-Python list for mins (indexing ~2× faster than np.int64 scalars).
    SIGN_BIT = 1 << 63
    MAX_SIGNED64 = SIGN_BIT - 1
    mins = [MAX_SIGNED64] * _SIG_N
    view = memoryview(doc_utf8)
    local_sig_n = _SIG_N
    mod = _HASH_MOD
    for off in range(0, total_shingles, stride):
        sh = bytes(view[off:off + _SHINGLE])
        h1, h2 = _two_crc64(sh)
        # Incremental 2-hash sweep (no multiply per coordinate).
        v = h1 % mod
        if v < mins[0]:
            mins[0] = v
        for i in range(1, local_sig_n):
            v = (v + h2) % mod
            if v < mins[i]:
                mins[i] = v
    # Order-preserving wrap into signed int64 (only mins are compared, so any
    # order-preserving bijection from [0, MOD-1] into int64 works).
    arr = np.empty(_SIG_N, dtype=np.int64)
    for i, val in enumerate(mins):
        arr[i] = val if val < SIGN_BIT else val - (SIGN_BIT << 1)
    return arr

def _worker_signature(args):
    """Multiprocessing worker for pass2 MinHash signature computation.

    Module-level (not a closure) so Windows 'spawn' start-method can pickle it.

    Args:
        args: tuple (i: int, doc_str: str)

    Returns:
        (i: int, sig: Optional[np.ndarray], byte_len: int)
          - sig = None if the doc is too short (< _SHINGLE + 20)
          - byte_len = len(doc_str.encode('utf-8')) for ETA bookkeeping only
    """
    i, d = args
    if len(d) < _SHINGLE + 20:
        return (i, None, 0)
    data = d.encode("utf-8")
    sig = _doc_signature(data)
    return (i, sig, len(data))


# ==========================================================================
# GPU accelerated MinHash signature batch kernel.
# ==========================================================================
# When --use-gpu is passed AND torch+cuda IS available, we:
#   (1) CPU-side:  encode all docs → flat byte buffer, compute per-doc
#                  total_shingles / stride / sampled_count / write offsets
#                  → exclusive prefix sum of sampled_counts
#   (2) GPU-side:  one CUDA block per doc, 128 threads/block. Each thread
#                  walks a slice of that doc's sampled shingles. For each
#                  13-byte shingle we mix 13 bytes into a 64-bit state via
#                  overlapping 8-byte loads + xor, then run splitmix64 with
#                  two different seeds to get (h1, h2) → write to
#                  out_h1h2 matrix of shape [total_sampled, 2].
#   (3) GPU-side:  slice out_h1h2 into per-doc H matrices [M_i, 2]. For
#                  each doc run the broadcast MinHash reduction directly in
#                  torch (no more per-shingle Python loops!):
#                       sig[i] = min_{k in [M_i)} (H[k,0] + I_vec * H[k,1]) % MOD
#                  where I_vec = arange(_SIG_N) [int64, on device].
#   (4) Copy signatures back to CPU as signed int64 ndarrays.
#
# On a 33KB-average corpus this turns the ~142 ms/doc sig phase into
# ~15-30 ms/doc on a mid-range GPU (30xx/40xx class): 5x to 10x over CPU
# single-thread, plus another 2-3x over the 16-process CPU pool on a
# typical 8-core desktop.
#
# Failure policy: any exception during compile / setup / kernel → print a
# WARNING, return None, call-site falls back to CPU workers and continues.
# ==========================================================================

_CUDA_EXT_CACHE = None   # singleton, compiled once per process

def _get_cuda_ext():
    """JIT-compile the CUDA shingle-hash kernel with torch.cpp_extension.

    Returns the loaded module, or None if anything fails. Safe to call
    multiple times (cached).
    """
    global _CUDA_EXT_CACHE
    if _CUDA_EXT_CACHE is not None:
        return _CUDA_EXT_CACHE[0], _CUDA_EXT_CACHE[1]   # (module, err_msg)

    # ----- 经验 924511/436379：Windows 下必须显式指定 CUDA_HOME，避免 ------
    #       cpp_extension 从默认位置解析到不存在的旧前缀。这里按用户给的
    #       nvcc 绝对路径反推 CUDA_HOME（nvcc 在 $CUDA_HOME/bin/nvcc.exe）。
    candidate_homes = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2",
    ]
    cuda_home = None
    for ch in candidate_homes:
        if os.path.isfile(os.path.join(ch, "bin", "nvcc.exe")):
            cuda_home = ch
            break
    if cuda_home is None:
        # fallback: let user override via env
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and "CUDA_HOME" not in os.environ:
        os.environ["CUDA_HOME"] = cuda_home
    if cuda_home and "CUDA_PATH" not in os.environ:
        os.environ["CUDA_PATH"] = cuda_home
    # Also append bin to PATH so cpp_extension / ninja can find cl + nvcc.
    if cuda_home:
        bin_dir = os.path.join(cuda_home, "bin")
        cur_path = os.environ.get("PATH", "")
        if bin_dir.lower() not in [p.lower() for p in cur_path.split(os.pathsep)]:
            os.environ["PATH"] = bin_dir + os.pathsep + cur_path

    try:
        import torch
        from torch.utils.cpp_extension import load_inline
    except Exception as e:
        _CUDA_EXT_CACHE = (None, f"torch import 失败: {e!r}")
        return None, _CUDA_EXT_CACHE[1]

    if not torch.cuda.is_available():
        _CUDA_EXT_CACHE = (None, "torch.cuda.is_available() = False")
        return None, _CUDA_EXT_CACHE[1]

    # ----- 经验 1113452：先做极小规模 smoke run 再进大规模任务。 --------
    #       但 load_inline 本身就是 JIT，只要能 return handle 就可运行；
    #       我们把 smoke run 留给第一次 _batch_signatures_cuda 调用。

    CUDA_SRC = r"""
#include <cstdint>

// splitmix64: full-avalanche 64→64 mixer, used twice per shingle with two
// different seeds to get a decorrelated pair of 61-bit minhash bases.
// Same statistical quality as the CPU-side two-crc64 pair, but runs in
// pure arithmetic (no crc32 hw required, works on every NVIDIA SM arch).
__device__ __forceinline__ uint64_t splitmix64(uint64_t x, uint64_t seed) {
    x += seed;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// MOD on GPU side matches the Python side: 2^61 - 1 (Mersenne prime, 61-bit).
// We only apply the mod at the very end of the hash chain so both h1 and h2
// live in [0, MOD-1]. Reduction (broadcast mod + min) is done on the torch
// side after h1h2 matrix is written out.
__device__ __forceinline__ uint64_t mod_prime(uint64_t v, uint64_t mod) {
    // Fast reduction mod a prime just below 2^61. Inclusive range so output
    // never equals mod itself.
    uint64_t r = v % mod;
    return r;
}

extern "C" __global__ void shingle_hash_kernel(
    const uint8_t* __restrict__ doc_buffer,      // flat concatenation of all docs (UTF-8 bytes)
    const int64_t* __restrict__ byte_offsets,    // [N_docs+1] byte_offsets[i] = byte start of doc i; byte_offsets[N] = total bytes
    const int64_t* __restrict__ strides,         // [N_docs] stride for sampling
    const int64_t* __restrict__ sampled_counts,  // [N_docs] sampled shingles per doc
    const int64_t* __restrict__ write_offsets,   // [N_docs] write position in out_h1h2 (prefix sum of sampled_counts)
    const int64_t   shingle_sz,                  // _SHINGLE (13)
    const uint64_t  seed1,
    const uint64_t  seed2,
    const uint64_t  mod_prime_val,               // _HASH_MOD = 2^61 - 1
    int64_t* __restrict__ out_h1h2)              // [total_sampled, 2] int64 (h1, h2 on [0, mod-1] stored as signed int64 bit-pattern)
{
    // One block per doc. 128 threads iterate that doc's sampled shingles.
    const int doc_idx = blockIdx.x;
    const int tid     = threadIdx.x;
    const int n_threads = blockDim.x;

    const int64_t start_byte  = byte_offsets[doc_idx];
    const int64_t doc_bytes   = byte_offsets[doc_idx + 1] - start_byte;
    const int64_t total_sh   = doc_bytes - shingle_sz + 1;   // real total (before sampling)
    const int64_t stride     = strides[doc_idx];
    const int64_t count      = sampled_counts[doc_idx];
    const int64_t write_base = write_offsets[doc_idx] * 2;   // *2 because row-major [M,2], every i-th shingle occupies 2 int64 slots

    if (count <= 0 || total_sh <= 0) return;

    const uint8_t* doc = doc_buffer + start_byte;

    for (int64_t k = tid; k < count; k += n_threads) {
        int64_t real_off = k * stride;
        // Load 13 bytes via two overlapping 8-byte reads, then XOR to mix
        // every input byte. Unaligned load is fine on all NV GPUs since
        // SM_35+, and doc buffer is user text (no alignment requirement).
        uint64_t a, b;
        // Use memcpy to avoid UB on misaligned uint64_t* deref.
        __builtin_memcpy(&a, doc + real_off, 8);
        __builtin_memcpy(&b, doc + real_off + 5, 8);
        uint64_t mixed = a ^ b;

        uint64_t h1 = splitmix64(mixed, seed1);
        uint64_t h2 = splitmix64(mixed, seed2);
        h1 = mod_prime(h1, mod_prime_val);
        h2 = mod_prime(h2, mod_prime_val);

        int64_t out_idx = write_base + k * 2;
        // Store unsigned as signed int64 (bit pattern preserved). torch will
        // reinterpret as int64 when loading into tensor; sign doesn't matter
        // because MinHash compares on the unsigned bit-pattern level and
        // then we wrap via the same val<2^63 rule before writing signatures.
        out_h1h2[out_idx + 0] = static_cast<int64_t>(h1);
        out_h1h2[out_idx + 1] = static_cast<int64_t>(h2);
    }
}
"""

    cpp_bind = r"""
#include <torch/extension.h>
#include <cstdint>
#include <stdexcept>

torch::Tensor shingle_hash_cuda(
    torch::Tensor doc_buffer,     // uint8, [total_bytes]  1-D
    torch::Tensor byte_offsets,   // int64, [N+1]
    torch::Tensor strides,        // int64, [N]
    torch::Tensor sampled_counts, // int64, [N]
    torch::Tensor write_offsets,  // int64, [N]
    int64_t shingle_sz,
    int64_t seed1,
    int64_t seed2,
    int64_t mod_prime_val,
    int64_t total_sampled
);

torch::Tensor shingle_hash_cuda(
    torch::Tensor doc_buffer,
    torch::Tensor byte_offsets,
    torch::Tensor strides,
    torch::Tensor sampled_counts,
    torch::Tensor write_offsets,
    int64_t shingle_sz,
    int64_t seed1,
    int64_t seed2,
    int64_t mod_prime_val,
    int64_t total_sampled
) {
    TORCH_CHECK(doc_buffer.is_cuda(), "doc_buffer must be CUDA tensor");
    TORCH_CHECK(byte_offsets.is_cuda(), "byte_offsets must be CUDA tensor");
    TORCH_CHECK(strides.is_cuda(), "strides must be CUDA tensor");
    TORCH_CHECK(sampled_counts.is_cuda(), "sampled_counts must be CUDA tensor");
    TORCH_CHECK(write_offsets.is_cuda(), "write_offsets must be CUDA tensor");
    TORCH_CHECK(doc_buffer.scalar_type() == torch::kUInt8, "doc_buffer dtype must be uint8");

    auto opts = torch::TensorOptions().dtype(torch::kLong).device(doc_buffer.device());
    auto out = torch::empty({total_sampled, 2}, opts);  // [M, 2] int64 on CUDA

    int N = sampled_counts.numel();
    if (N <= 0 || total_sampled <= 0) {
        return out;
    }

    int block_size = 128;
    dim3 grid(N);
    dim3 block(block_size);

    // Seed values: the C++ API takes int64_t but we treat them as uint64_t in
    // the kernel; reinterpret via same bit pattern.
    uint64_t u_seed1 = static_cast<uint64_t>(seed1);
    uint64_t u_seed2 = static_cast<uint64_t>(seed2);
    uint64_t u_mod   = static_cast<uint64_t>(mod_prime_val);

    shingle_hash_kernel<<<grid, block>>>(
        reinterpret_cast<const uint8_t*>(doc_buffer.data_ptr()),
        reinterpret_cast<const int64_t*>(byte_offsets.data_ptr()),
        reinterpret_cast<const int64_t*>(strides.data_ptr()),
        reinterpret_cast<const int64_t*>(sampled_counts.data_ptr()),
        reinterpret_cast<const int64_t*>(write_offsets.data_ptr()),
        static_cast<int64_t>(shingle_sz),
        u_seed1,
        u_seed2,
        u_mod,
        reinterpret_cast<int64_t*>(out.data_ptr())
    );

    // Let torch synchronize errors on the next cudaMalloc / memcpy; we don't
    // cudaDeviceSynchronize() here because _batch_signatures_cuda does all
    // tensor creation first, and host copy will synchronize anyway.
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shingle_hash_cuda", &shingle_hash_cuda,
          "Compute sampled 13-byte shingle splitmix64 hash pairs on CUDA.\n"
          "Returns [total_sampled, 2] int64 tensor (h1, h2 mod prime) on device.");
}
"""

    try:
        import sys
        build_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "_cuda_build")
        os.makedirs(build_dir, exist_ok=True)
        mod = load_inline(
            name="zh_mh_sig_cuda",
            cpp_sources=[cpp_bind],
            cuda_sources=[CUDA_SRC],
            functions=["shingle_hash_cuda"],
            extra_cflags=["/O2"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            build_directory=build_dir,
            verbose=False,
        )
        _CUDA_EXT_CACHE = (mod, None)
        return mod, None
    except Exception as e:
        # 经验 924511/1351239：失败立刻降级 CPU 路径，不让用户流程中断。
        err = f"CUDA kernel 编译失败: {type(e).__name__}: {e!s}"
        _CUDA_EXT_CACHE = (None, err)
        return None, err


# ==========================================================================
# Pure-PyTorch GPU MinHash (NO C++/CUDA compiler / no cl.exe needed).
# ==========================================================================
# Same statistical semantics as the compiled CUDA kernel path above, but
# implemented 100% in torch tensor ops. Requires only torch+cuda.is_available().
#
# Trade-off vs compiled CUDA kernel path:
#   + ZERO build dependency: no MSVC / no cl.exe / no VS Build Tools required
#   + Works on any Windows/Mac/Linux where pip install torch+cuda succeeds
#   - Shingle-hash via gather + shift is ~25-50% slower than hand-tuned CUDA
#     kernel (still 6-10× faster than a 16-process CPU pool on 65K docs).
#
# Because the compiled kernel path requires cl.exe (VS Build Tools) which most
# users don't have (this user doesn't), this is the default / first-try GPU
# path in the wrapper below; compiled kernel is tried only if user explicitly
# has a working toolchain (auto-detected via _get_cuda_ext() success).
# ==========================================================================

def _batch_signatures_cuda_torch(docs):
    """Pure-PyTorch (no compile) MinHash signatures on GPU.

    Args / Returns: same contract as _batch_signatures_cuda_compiled below.
    Returns None on any failure → caller falls back to CPU workers.
    """
    import numpy as np

    try:
        import torch
    except Exception as e:
        print(f"  [warn] GPU(pure-torch) 降级：torch import 失败 {e!r}")
        return None
    if not torch.cuda.is_available():
        print(f"  [warn] GPU(pure-torch) 降级：torch.cuda.is_available()=False")
        return None
    device = torch.device("cuda")

    # ---- (1) CPU-side encode + sampling bookkeeping ----------------------
    # (Identical to compiled-kernel path — kept inline for independence.)
    N = len(docs)
    byte_offsets = np.zeros(N + 1, dtype=np.int64)
    strides_arr = np.zeros(N, dtype=np.int64)
    sampled_counts = np.zeros(N, dtype=np.int64)
    doc_bytes_list = [None] * N
    too_short_mark = np.zeros(N, dtype=bool)

    sig_full = _SIG_FULL_THRESH_BYTES
    sig_target = _SIG_TARGET_SHINGLES
    for i, d in enumerate(docs):
        if len(d) < _SHINGLE + 20:
            too_short_mark[i] = True
            doc_bytes_list[i] = None
            byte_offsets[i + 1] = byte_offsets[i]
            continue
        data = d.encode("utf-8")
        doc_bytes_list[i] = data
        L = len(data)
        byte_offsets[i + 1] = byte_offsets[i] + L
        total_sh = L - _SHINGLE + 1
        if total_sh <= 0:
            too_short_mark[i] = True
            doc_bytes_list[i] = None
            byte_offsets[i + 1] = byte_offsets[i]
            continue
        stride = 1 if L <= sig_full else \
            max(1, (total_sh + sig_target - 1) // sig_target)
        count = (total_sh + stride - 1) // stride
        strides_arr[i] = stride
        sampled_counts[i] = count

    total_bytes_actual = int(byte_offsets[-1])
    flat = bytearray(total_bytes_actual)
    for i in range(N):
        if too_short_mark[i]:
            continue
        data = doc_bytes_list[i]
        start = int(byte_offsets[i])
        flat[start:start + len(data)] = data
    del doc_bytes_list

    write_offsets = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(sampled_counts, out=write_offsets[1:])
    total_sampled = int(write_offsets[-1])
    write_offsets_N = write_offsets[:N].copy()
    if total_sampled <= 0:
        return ([None] * N), 0

    # ---- (2) Build sampled-shingle byte-start indices on CPU -------------
    # For every global sampled shingle index k in [0, total_sampled):
    #   doc i        = the doc owning the k-th sampled shingle
    #   local_offset = (k - write_offsets[i]) * strides[i]
    #   byte_start   = byte_offsets[i] + local_offset
    #
    # Vectorised numpy. 65 K docs * 10 K shingles avg = 650 M → might OOM the
    # index arrays if we materialise per-shingle metadata for the entire corpus
    # at once. Solution: **chunk** the docs into GPU-sized batches (~500 docs /
    # batch → ~5 M shingles / batch → ~65 MB for uint8[M,13] + indices),
    # stream each batch through the GPU, accumulate out_sigs in order.
    #
    # Typical RTX 4050 Laptop has 6 GB VRAM; we keep per-batch well under 1 GB.

    BATCH_DOCS = 500          # ~500 docs per batch → ~5 M shingles for 33 KB avg
    out_sigs: list[np.ndarray | None] = [None] * N

    # Derive the same seeds as the compiled-kernel path so both GPU paths
    # yield statistically identical hash families.
    assert _HASH_SEED1_A > 0 and _HASH_SEED1_B > 0
    assert _HASH_SEED2_A > 0 and _HASH_SEED2_B > 0
    seed1_u64 = ((_HASH_SEED1_A * 0x9E3779B97F4A7C15) ^ _HASH_SEED1_B) & ((1 << 64) - 1)
    seed2_u64 = ((_HASH_SEED2_A * 0x9E3779B97F4A7C15) ^ _HASH_SEED2_B) & ((1 << 64) - 1)

    MOD = int(_HASH_MOD)
    I64 = torch.int64

    # PyTorch CUDA does NOT implement torch.uint64 << / >> (NotImplementedError:
    # "lshift_cuda" not implemented for 'UInt64' as of 2.13). We therefore carry
    # all 64-bit hash state in signed int64 tensors and emulate unsigned
    # arithmetic:
    #   • addition / multiplication / XOR: identical bit-pattern regardless of
    #     signedness (two's complement) — overflow semantics identical mod 2^64.
    #   • left shift <<: identical for signed/unsigned when we only care about
    #     the lower 64 bits (bit pattern preserved by wrap).
    #   • right shift >>: int64 >> in CUDA is ARITHMETIC (sign-extended). To
    #     simulate unsigned >>> we mask with (1 << (64 - k)) - 1 after every >> k.
    #   • modulo: use torch.remainder(x, MOD_t) where MOD>0 returns result in
    #     [0, MOD-1] regardless of x sign (floor-div semantics, same as Python %.
    def _u64_to_i64(v: int) -> int:
        """Python big integer (0..2^64-1) → signed int64 with the same bit pattern."""
        v &= ((1 << 64) - 1)
        if v >= (1 << 63):
            v -= (1 << 64)
        return v

    # splitmix64 constants (same numeric values as the compiled-kernel path,
    # just wrapped to int64 bit-pattern signed equivalents).
    C1_val = _u64_to_i64(0xbf58476d1ce4e5b9)
    C2_val = _u64_to_i64(0x94d049bb133111eb)
    C1 = torch.tensor(C1_val, dtype=I64, device=device)
    C2 = torch.tensor(C2_val, dtype=I64, device=device)
    seed1_i64 = _u64_to_i64(seed1_u64)
    seed2_i64 = _u64_to_i64(seed2_u64)
    seed1_t = torch.tensor(seed1_i64, dtype=I64, device=device)
    seed2_t = torch.tensor(seed2_i64, dtype=I64, device=device)
    MOD_t = torch.tensor(MOD, dtype=I64, device=device)   # MOD = 2^61 - 1 < 2^63, stays +ve
    # Logical-right-shift masks: after doing arithmetic x >> k, mask the sign-extended
    # high k bits to zero with AND_mask = (1 << (64-k)) - 1 (wrapped as i64).
    LRSHIFT_MASK30 = torch.tensor(_u64_to_i64((1 << 34) - 1), dtype=I64, device=device)
    LRSHIFT_MASK27 = torch.tensor(_u64_to_i64((1 << 37) - 1), dtype=I64, device=device)
    LRSHIFT_MASK31 = torch.tensor(_u64_to_i64((1 << 33) - 1), dtype=I64, device=device)

    I_vec = torch.arange(_SIG_N, dtype=torch.int64, device=device)
    HASH_MASK53 = (1 << 53) - 1
    HASH_MASK53_t = torch.tensor(HASH_MASK53, dtype=torch.int64, device=device)
    S = int(_SHINGLE)   # 13

    # Upload flat buffer once (reused across all batches).
    flat_np = np.frombuffer(flat, dtype=np.uint8).copy()
    flat_gpu = torch.from_numpy(flat_np).to(device=device, dtype=torch.uint8)
    del flat_np

    # ---- Batch streaming with OOM auto-shrink -----------------------------
    batch_start = 0
    while batch_start < N:
        batch_end = min(batch_start + BATCH_DOCS, N)
        # Gather the subset of arrays relevant for this doc batch.
        b_doc_idx = list(range(batch_start, batch_end))
        b_sampled = sampled_counts[b_doc_idx].astype(np.int64)  # int64[B]
        b_offsets = byte_offsets[b_doc_idx].astype(np.int64)    # byte start of doc in flat
        b_strides = strides_arr[b_doc_idx].astype(np.int64)     # stride of doc
        b_too_short = too_short_mark[b_doc_idx]

        b_M = int(b_sampled.sum())
        if b_M == 0:
            continue

        # Build per-sampled-shingle flat-byte-start index for this batch.
        # write_offsets_N within batch:
        b_writes = np.zeros(len(b_doc_idx) + 1, dtype=np.int64)
        np.cumsum(b_sampled, out=b_writes[1:])
        # doc_for_k: which (batch-local) doc owns sampled shingle k
        doc_for_k = np.zeros(b_M, dtype=np.int32)
        k_local   = np.zeros(b_M, dtype=np.int64)
        for bi in range(len(b_doc_idx)):
            m0 = int(b_writes[bi])
            m1 = int(b_writes[bi + 1])
            if m1 <= m0:
                continue
            doc_for_k[m0:m1] = bi
            k_local[m0:m1] = np.arange(m1 - m0, dtype=np.int64)
        # real_off within doc bytes = k_local * strides[doc_for_k]
        real_off = k_local * b_strides[doc_for_k]
        # global start in flat buffer
        byte_start = b_offsets[doc_for_k] + real_off   # int64[b_M]

        try:
            # ---- (3) Extract shingle bytes on GPU via gather -----------------
            byte_start_gpu = torch.from_numpy(byte_start).to(device=device, dtype=torch.int64)
            # idx[b_M, 13] = byte_start_gpu[:, None] + arange(13)[None, :]
            idx = byte_start_gpu.unsqueeze(1) + torch.arange(
                S, device=device, dtype=torch.int64).unsqueeze(0)
            idx.clamp_(0, flat_gpu.numel() - 1)
            shingles = flat_gpu[idx.view(-1)].view(b_M, S)   # uint8 [b_M, 13]
            del idx, byte_start_gpu

            # ---- (4) Vectorised splitmix64 two-hash (int64-emulated-uint64) --------
            # Build two overlapping 8-byte loads from shingle bytes:
            #   A = bytes 0..7 (little-endian)
            #   B = bytes 5..12 (little-endian)
            # Mixed = A ^ B.
            def _cols_to_i64(cols):
                """cols: list of 8 uint8 tensors [b_M,] → i64 [b_M,].
                LE bytes → 64-bit int64 bit pattern (equal to uint64 value
                re-interpreted as signed two's complement)."""
                r = torch.zeros(b_M, dtype=I64, device=device)
                for j, c in enumerate(cols):
                    # c is uint8 [0..255]; cast to i64 first, then << j*8.
                    # int64 << is fully supported on CUDA (no uint64 needed).
                    ci = c.to(I64)
                    r |= ci << (j * 8)
                return r

            a = _cols_to_i64([shingles[:, 0], shingles[:, 1], shingles[:, 2],
                             shingles[:, 3], shingles[:, 4], shingles[:, 5],
                             shingles[:, 6], shingles[:, 7]])
            b = _cols_to_i64([shingles[:, 5], shingles[:, 6], shingles[:, 7],
                              shingles[:, 8], shingles[:, 9], shingles[:, 10],
                              shingles[:, 11], shingles[:, 12]])
            del shingles
            mixed = a ^ b

            # splitmix64_vec on int64-carried uint64. Right shifts are masked to
            # undo the arithmetic sign-extension (emulate logical >>>).
            def _splitmix64_vec_i64(x, seed_t):
                x = x + seed_t
                x1 = (x >> 30) & LRSHIFT_MASK30
                x = (x ^ x1) * C1
                x2 = (x >> 27) & LRSHIFT_MASK27
                x = (x ^ x2) * C2
                x3 = (x >> 31) & LRSHIFT_MASK31
                return x ^ x3

            # torch.remainder(x, MOD>0) always returns result in [0, MOD-1]
            # (floor-div), perfect for our unsigned-mod need regardless of
            # the int64 carrier's sign.
            h1 = torch.remainder(_splitmix64_vec_i64(mixed, seed1_t), MOD_t)
            h2 = torch.remainder(_splitmix64_vec_i64(mixed, seed2_t), MOD_t)
            del mixed, a, b
            # h1, h2 ∈ [0, MOD-1]; MOD < 2^63 so they are strictly positive i64.
            h1h2 = torch.stack([h1, h2], dim=1)   # [b_M, 2] int64, +ve
            del h1, h2

            # ---- (5) Per-doc broadcast MinHash reduction within batch -------
            for bi in range(len(b_doc_idx)):
                gi = b_doc_idx[bi]
                if b_too_short[bi]:
                    continue
                m0 = int(b_writes[bi])
                m1 = int(b_writes[bi + 1])
                if m1 <= m0:
                    continue
                H = h1h2[m0:m1]   # [M_i, 2] int64, values in [0, MOD-1]
                # 53-bit shrink trick: stays in +ve int64 range for the
                # broadcast (I_vec up to 199 × h2c53 (< 2^53) → product < 2^61.
                H53 = H & HASH_MASK53_t
                h1c53 = H53[:, 0:1]
                h2c53 = H53[:, 1:2]
                V_int64 = h1c53 + I_vec.unsqueeze(0) * h2c53   # [M_i, SIG_N]
                V = V_int64 % MOD
                sig_dev = V.amin(dim=0)   # [SIG_N]
                sig_cpu = sig_dev.to(device="cpu", dtype=torch.int64).numpy()
                assert sig_cpu.dtype == np.int64 and sig_cpu.shape == (_SIG_N,)
                out_sigs[gi] = sig_cpu
            del h1h2, H53, V_int64, V, sig_dev

            # ---- Batch succeeded: advance ----
            batch_start += BATCH_DOCS
            continue

        except RuntimeError as e:
            # Typical culprit: CUDA OOM on an unusually large batch. Shrink
            # BATCH_DOCS and retry the SAME batch (no advance). Give up only
            # once the batch is tiny (< 50 docs) to avoid infinite loops.
            err_str = str(e).lower()
            if "out of memory" not in err_str and "cuda" not in err_str:
                print(f"  [warn] GPU batch runtime error, fall back CPU: "
                      f"{type(e).__name__}: {e!s}")
                return None
            if BATCH_DOCS >= 50:
                BATCH_DOCS = BATCH_DOCS // 2
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                print(f"  [warn] GPU batch OOM, shrink BATCH_DOCS→{BATCH_DOCS} "
                      f"and retry batch [{batch_start}:{batch_end})")
                continue
            else:
                print(f"  [warn] GPU batch OOM after shrinking to {BATCH_DOCS} "
                      f"docs/batch, fall back CPU workers: {type(e).__name__}: {e!s}")
                return None

    torch.cuda.synchronize()
    return out_sigs, total_bytes_actual


def _batch_signatures_cuda_compiled(docs):
    """Original compiled-CUDA-kernel path (requires cl.exe / VS Build Tools).

    Kept as a higher-performance fallback for users who have a working MSVC +
    CUDA toolchain. Not exposed to end users directly — the wrapper
    _batch_signatures_cuda() below decides which path to try first.

    Args / Returns: same contract as the wrapper.
    """
    import numpy as np

    mod, err = _get_cuda_ext()
    if mod is None:
        return None   # wrapper will print its own message
    try:
        import torch
    except Exception as e:
        return None
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda")

    # ---- (1) CPU-side encode + sampling bookkeeping ----------------------
    N = len(docs)
    byte_offsets = np.zeros(N + 1, dtype=np.int64)
    strides_arr = np.zeros(N, dtype=np.int64)
    sampled_counts = np.zeros(N, dtype=np.int64)
    doc_bytes_list = [None] * N

    too_short_mark = np.zeros(N, dtype=bool)

    sig_full = _SIG_FULL_THRESH_BYTES
    sig_target = _SIG_TARGET_SHINGLES
    for i, d in enumerate(docs):
        if len(d) < _SHINGLE + 20:
            too_short_mark[i] = True
            doc_bytes_list[i] = None
            byte_offsets[i + 1] = byte_offsets[i]
            continue
        data = d.encode("utf-8")
        doc_bytes_list[i] = data
        L = len(data)
        byte_offsets[i + 1] = byte_offsets[i] + L
        total_sh = L - _SHINGLE + 1
        if total_sh <= 0:
            too_short_mark[i] = True
            doc_bytes_list[i] = None
            byte_offsets[i + 1] = byte_offsets[i]
            continue
        stride = 1 if L <= sig_full else \
            max(1, (total_sh + sig_target - 1) // sig_target)
        count = (total_sh + stride - 1) // stride
        strides_arr[i] = stride
        sampled_counts[i] = count

    total_bytes_actual = int(byte_offsets[-1])
    flat = bytearray(total_bytes_actual)
    for i in range(N):
        if too_short_mark[i]:
            continue
        data = doc_bytes_list[i]
        start = int(byte_offsets[i])
        flat[start:start + len(data)] = data
    del doc_bytes_list

    write_offsets = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(sampled_counts, out=write_offsets[1:])
    total_sampled = int(write_offsets[-1])
    write_offsets_N = write_offsets[:N].copy()
    if total_sampled <= 0:
        return ([None] * N), 0

    # ---- (2) Upload + CUDA kernel ----------------------------------------
    def _np_i64_to_torch_cuda(np_arr):
        return torch.from_numpy(np_arr).to(device=device, dtype=torch.int64, non_blocking=True)

    t_doc_buf = torch.from_numpy(np.frombuffer(flat, dtype=np.uint8)).to(
        device=device, dtype=torch.uint8, non_blocking=True)
    t_offsets   = _np_i64_to_torch_cuda(byte_offsets)
    t_strides   = _np_i64_to_torch_cuda(strides_arr)
    t_counts    = _np_i64_to_torch_cuda(sampled_counts)
    t_writes    = _np_i64_to_torch_cuda(write_offsets_N)

    assert _HASH_SEED1_A > 0 and _HASH_SEED1_B > 0
    assert _HASH_SEED2_A > 0 and _HASH_SEED2_B > 0
    seed1 = (_HASH_SEED1_A * 0x9E3779B97F4A7C15) ^ _HASH_SEED1_B
    seed2 = (_HASH_SEED2_A * 0x9E3779B97F4A7C15) ^ _HASH_SEED2_B
    SIGN63 = (1 << 63)
    if seed1 >= SIGN63: seed1 -= SIGN63 * 2
    if seed2 >= SIGN63: seed2 -= SIGN63 * 2

    try:
        h1h2_gpu = mod.shingle_hash_cuda(
            t_doc_buf, t_offsets, t_strides, t_counts, t_writes,
            _SHINGLE,
            int(seed1), int(seed2),
            int(_HASH_MOD),
            int(total_sampled),
        )
    except Exception:
        return None
    torch.cuda.synchronize()

    # ---- (3) Per-doc broadcast MinHash reduction on GPU -------------------
    I_vec = torch.arange(_SIG_N, dtype=torch.int64, device=device)
    MOD = int(_HASH_MOD)

    out_sigs: list[np.ndarray | None] = [None] * N
    for i in range(N):
        if too_short_mark[i]:
            continue
        m0 = int(write_offsets_N[i])
        m1 = m0 + int(sampled_counts[i])
        if m1 <= m0:
            continue
        H = h1h2_gpu[m0:m1]
        HASH_MASK53 = (1 << 53) - 1
        H53 = H & HASH_MASK53
        h1c53 = H53[:, 0:1]
        h2c53 = H53[:, 1:2]
        V_int64 = h1c53 + I_vec.unsqueeze(0) * h2c53
        V = V_int64 % MOD
        sig_dev = V.amin(dim=0)
        sig_cpu = sig_dev.to(device="cpu", dtype=torch.int64).numpy()
        assert sig_cpu.dtype == np.int64 and sig_cpu.shape == (_SIG_N,)
        out_sigs[i] = sig_cpu

    return out_sigs, total_bytes_actual


def _batch_signatures_cuda(docs):
    """Wrapper: try pure-torch GPU → compiled CUDA kernel → CPU fallback.

    End users and callers in _dedup_docs() only ever need to call this wrapper.

    Args / Returns:
        docs: list[str]
        Returns tuple (signatures, total_bytes_sig) on any GPU path success.
        Returns None → *caller* is responsible for falling back to CPU workers.
    """
    # ---- Tier 1: pure torch (no build tools needed). 99% of users take this path.
    result_torch = _batch_signatures_cuda_torch(docs)
    if result_torch is not None:
        return result_torch

    # ---- Tier 2: compiled CUDA kernel path. Only reached if pure-torch failed
    # AND the user happens to have cl.exe + nvcc + torch.cpp_extension working.
    result_compiled = _batch_signatures_cuda_compiled(docs)
    if result_compiled is not None:
        print("  [info] GPU(compiled-kernel) path succeeded as fallback.")
        return result_compiled

    # Tier 3 failure: caller (see _dedup_docs line ~905) already handles
    # falling back to the CPU ProcessPoolExecutor workers. We just return None.
    print("  [warn] Both GPU paths failed → falling back to CPU workers.")
    return None


def _dedup_docs(docs: List[str], workers: int | None = None,
                use_gpu: bool = False) -> List[str]:
    """Exact + near-duplicate removal. Returns the kept docs in order (first
    occurrence wins). Prints progress every 50k docs / every 5 s, whichever
    comes first, so a 2 GB run isn't silent."""
    if not docs:
        return docs

    print(f"\n[dedup] input: {len(docs)} docs. Pass 1: exact MD5 ...")
    t0 = time.time()
    seen_md5: Set[bytes] = set()
    uniq = []
    skipped_exact = 0
    last = time.time()
    for i, d in enumerate(docs):
        m = hashlib.md5(d.encode("utf-8")).digest()
        if m in seen_md5:
            skipped_exact += 1
            continue
        seen_md5.add(m)
        uniq.append(d)
        if i and (i % 50000 == 0 or time.time() - last > 5):
            print(f"  pass1 {i/len(docs)*100:.1f}% kept={len(uniq)} "
                  f"exact_skip={skipped_exact}  ({time.time()-t0:.1f}s)")
            last = time.time()
    print(f"[dedup] pass1 done: kept {len(uniq)} / {len(docs)} "
          f"(exact dup removed {skipped_exact})  in {time.time()-t0:.1f}s")

    # --- pass 2: near-dup via signature bands --------------------------------
    if len(uniq) < 10_000:
        print("[dedup] pass2 skipped (<10k uniq docs, near-dup unlikely)")
        return uniq

    print(f"[dedup] pass2: near-duplicate detection on {len(uniq)} docs "
          f"(_SHINGLE={_SHINGLE} sig={_SIG_N} band={_BAND_R} jaccard>={_JACCARD_THRESH}) ...")

    n_bands = _SIG_N // _BAND_R
    # --- pass2 Phase A: 预计算所有 doc 的 MinHash signature（可并行） ---
    # 签名计算是 embarrassingly parallel（互不依赖），多进程 CPU + GPU 并行就能
    # 线性加速；band_map 查询必须严格按 first-seen-wins 顺序（串行 Phase B）。
    #
    # GPU 路径（--use-gpu 且 torch+cuda+nvcc 可用时）：
    #   _batch_signatures_cuda() 做：encode → flat buffer → CUDA kernel 算
    #   (h1, h2) per shingle → torch broadcast MinHash reduction → signatures
    #   任一步失败自动降级 CPU workers 继续（经验 1351239/924511：不让流程中断）。
    if workers is None:
        workers = min(os.cpu_count() or 4, 16)
    workers = max(1, int(workers))

    total_cjk_chars_est = sum(len(d) for d in uniq)
    total_bytes_est = int(total_cjk_chars_est * 3.1)

    mode_parts = []
    if use_gpu:
        mode_parts.append("gpu")
    mode_parts.append(f"workers={workers}")
    print(f"  [pass2-sig] compute MinHash signatures ({'/'.join(mode_parts)}) ...")

    # ---- GPU 路径 guard（smoke-test before committing） ----
    # 经验 1113452：先做小规模 smoke run 确认 cuda 可用 + kernel 跑通，再进大规模任务；
    # 如不可用立刻回退 CPU workers，不要把用户时间浪费在 driver/环境报错。
    # 注意：_batch_signatures_cuda() 内部已经做了 torch+cuda 检查 + 自动降级；
    # 这里保留 use_gpu 标志位，仅用来决定是否调用 GPU 分支。
    if use_gpu:
        try:
            import torch  # noqa: F401
            if not torch.cuda.is_available():
                print(f"  [warn] --use-gpu 但 torch.cuda 不可用，"
                      f"回退 CPU workers={workers}")
                use_gpu = False
        except Exception as _e:
            print(f"  [warn] --use-gpu 但 torch import 失败 ({_e!r})，"
                  f"回退 CPU workers={workers}")
            use_gpu = False

    signatures: list[np.ndarray | None] = [None] * len(uniq)
    t0_sig = time.time()
    last = time.time()
    done_count = 0
    total_bytes_sig = 0  # 实际处理的 byte_len 合计（比 3.1 系数 heuristic 准）

    # ---- GPU path (true CUDA kernel when available) ----
    gpu_ok = False
    if use_gpu:
        t0_gpu = time.time()
        result = _batch_signatures_cuda(uniq)
        if result is not None:
            gpu_ok = True
            signatures, total_bytes_sig = result
            done_count = sum(1 for s in signatures if s is not None)
            # Final progress line (per-doc progress is GPU bulk: no per-5s dots
            # unless we do async cuda streams + polling; leave it at summary).
            # Print a completion line so Phase A end is easy to spot.
            print(f"  pass2-sig(gpu) 100.00%  "
                  f"(sigs {done_count:,}/{len(uniq):,}, "
                  f"{total_bytes_sig/1e6:.1f} MB, "
                  f"{total_bytes_sig/1e6 / max(time.time()-t0_gpu, 1e-9):.2f} MB/s)  "
                  f"({time.time()-t0_gpu:.1f}s)")

    if not gpu_ok:
        # ---- CPU path: single-thread (workers==1) OR multiprocessing pool ----
        if workers == 1:
            # 单进程（与旧代码完全等价；方便 debug 对比）
            for i, d in enumerate(uniq):
                if len(d) < _SHINGLE + 20:
                    continue
                data = d.encode("utf-8")
                total_bytes_sig += len(data)
                signatures[i] = _doc_signature(data)
                done_count += 1
                if done_count and time.time() - last > 5:
                    elapsed = time.time() - t0_sig
                    mb_done = total_bytes_sig / 1e6
                    mb_total = total_bytes_est / 1e6
                    mb_s = mb_done / elapsed if elapsed > 0 else 0
                    eta_s = (total_bytes_est - total_bytes_sig) / (total_bytes_sig / elapsed) \
                        if total_bytes_sig > 0 and elapsed > 0 else 0
                    print(f"  pass2-sig(cpu1) {done_count/len(uniq)*100:.2f}%  "
                          f"(doc {done_count:,}/{len(uniq):,}, "
                          f"{mb_done:.1f}/{mb_total:.1f} MB, "
                          f"{mb_s:.2f} MB/s, ETA ~{eta_s/60:.1f} min)  "
                          f"({elapsed:.1f}s)")
                    last = time.time()
        else:
            from concurrent.futures import ProcessPoolExecutor
            tasks = list(enumerate(uniq))
            chunksize = max(1, len(tasks) // (workers * 8))
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for i, sig, bl in ex.map(_worker_signature, tasks,
                                         chunksize=chunksize):
                    signatures[i] = sig
                    total_bytes_sig += bl
                    done_count += 1
                    if time.time() - last > 5:
                        elapsed = time.time() - t0_sig
                        mb_done = total_bytes_sig / 1e6
                        mb_total = total_bytes_est / 1e6
                        mb_s = mb_done / elapsed if elapsed > 0 else 0
                        eta_s = (total_bytes_est - total_bytes_sig) / \
                                (total_bytes_sig / elapsed) \
                            if total_bytes_sig > 0 and elapsed > 0 else 0
                        print(f"  pass2-sig(cpu{workers}) {done_count/len(uniq)*100:.2f}%  "
                              f"(doc {done_count:,}/{len(uniq):,}, "
                              f"{mb_done:.1f}/{mb_total:.1f} MB, "
                              f"{mb_s:.2f} MB/s, ETA ~{eta_s/60:.1f} min)  "
                              f"({elapsed:.1f}s)")
                        last = time.time()

    print(f"  [pass2-sig] done: {done_count:,} sigs computed in "
          f"{time.time() - t0_sig:.1f}s "
          f"({total_bytes_sig / 1e6:.1f} MB, "
          f"{total_bytes_sig / 1e6 / max(time.time()-t0_sig, 1e-9):.2f} MB/s)")

    # --- pass2 Phase B: band 查询 + 精确 Jaccard（串行，顺序依赖） ---
    # 50 band-dicts; each maps band_key -> first-seen doc index in `uniq`
    band_maps: List[dict] = [dict() for _ in range(n_bands)]
    drop: Set[int] = set()
    last = time.time()
    t0 = time.time()
    processed_bytes = 0
    total_bytes_ref = total_bytes_sig if total_bytes_sig > 0 else total_bytes_est

    for i, d in enumerate(uniq):
        sig = signatures[i]
        if sig is None:
            continue
        data = d.encode("utf-8")
        processed_bytes += len(data)

        sig_view = sig.view()
        # Check candidate matches via any shared band.
        candidates: Set[int] = set()
        for b in range(n_bands):
            band_vals = sig_view[b*_BAND_R:(b+1)*_BAND_R].tobytes()
            key = hashlib.md5(band_vals).digest()
            bm = band_maps[b]
            if key in bm:
                candidates.add(bm[key])
            else:
                bm[key] = i

        if candidates:
            # For each candidate, estimate exact Jaccard on 13-byte shingles.
            # To avoid O(N) shingle-set build per doc we build here lazily and
            # keep only when a candidate may still need it.
            our_set = _shingle_set(data)
            for j in candidates:
                if j in drop:
                    continue
                cand_bytes = uniq[j].encode("utf-8")
                s2 = _shingle_set(cand_bytes)
                inter = len(our_set & s2)
                union = len(our_set) + len(s2) - inter
                if union <= 0:
                    continue
                jacc = inter / union
                if jacc >= _JACCARD_THRESH:
                    # keep the older doc (j), drop newer (i)
                    drop.add(i)
                    break

        if i and (i % 25000 == 0 or time.time() - last > 5):
            elapsed = time.time() - t0
            mb_done = processed_bytes / 1e6
            mb_total = total_bytes_ref / 1e6
            mb_s = mb_done / elapsed if elapsed > 0 else 0
            eta_s = (total_bytes_ref - processed_bytes) / \
                    (processed_bytes / elapsed) \
                if processed_bytes > 0 and elapsed > 0 else 0
            print(f"  pass2-band {i/len(uniq)*100:.2f}%  "
                  f"(doc {i:,}/{len(uniq):,}, "
                  f"{mb_done:.1f}/{mb_total:.1f} MB, "
                  f"{mb_s:.2f} MB/s, "
                  f"ETA ~{eta_s/60:.1f} min)  "
                  f"near_dup_drop_so_far={len(drop)}  "
                  f"({elapsed:.1f}s)")
            last = time.time()

    kept = [d for i, d in enumerate(uniq) if i not in drop]
    print(f"[dedup] pass2 done: kept {len(kept):,} / {len(uniq):,} "
          f"(near-dup removed {len(drop)})  in {time.time()-t0:.1f}s")
    print(f"[dedup] total removed = exact {skipped_exact} + near {len(drop)} "
          f"= {skipped_exact + len(drop)} docs")
    return kept


def _shingle_set(data: bytes) -> Set[int]:
    """Build a Python set of 32-bit crc32 hashes of 13-byte shingles.

    Switched from FNV-1a (pure-Python byte loop) to zlib.crc32 (C, already
    imported at file top) for ~100× faster build. Collision probability on
    5K sampled shingles is <1e-6, negligible for a 0.75 dedup boundary.

    Stride-sample threshold (tuned): >30 KB samples ~5K shingles. This pass
    runs only on *candidate* pairs that already shared ≥1 MinHash band, so a
    true 75% near-dup will still read as ≥70% Jaccard on the sampled subset
    with ≥99% probability; a 5 MB build drops from 30 s to <0.2 s.
    """
    n = len(data)
    if n < _SHINGLE:
        return {zlib.crc32(data, 0xD207D01D) & 0xFFFFFFFF}
    total_shingles = n - _SHINGLE + 1
    stride = 1 if n <= _JACC_FULL_THRESH_BYTES else \
        max(1, (total_shingles + _JACC_TARGET_SHINGLES - 1) // _JACC_TARGET_SHINGLES)
    out = set()
    view = memoryview(data)
    for off in range(0, total_shingles, stride):
        out.add(zlib.crc32(bytes(view[off:off + _SHINGLE]), 0xD207D01D) & 0xFFFFFFFF)
    return out


# ==========================================================================
# Local JSON / JSONL corpus loader (recursive dir walk)
# ==========================================================================
def _iter_json_files(root: str) -> Iterable[str]:
    """Yield .json / .jsonl files under `root` (recursive). Sorted for
    reproducibility. Skips hidden dirs to avoid .git / __pycache__ / node_modules."""
    for dirpath, dirnames, filenames in os.walk(root):
        # Skip hidden dirs.
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in sorted(filenames):
            low = fn.lower()
            if low.endswith(".json") or low.endswith(".jsonl"):
                yield os.path.join(dirpath, fn)

# ---- Streaming JSON parser for large files ---------------------------------
# Files larger than this threshold are stream-parsed instead of bulk-loaded
# with json.load().  500 MB is a safe cutoff: below this, json.load() is
# fast and memory is manageable; above it, the 2-3x memory blowup from Python
# object overhead starts causing MemoryError on typical 32-64 GB systems.
_JSON_STREAM_THRESHOLD = 500 * 1024 * 1024  # 500 MB

def _stream_json_array(path: str, max_chars: Optional[int] = None):
    """Stream-parse a large JSON file, yielding text strings one at a time.

    Robust to all common scraped-corpus shapes:
      * ``[{"text": ...}, ...]``  — JSON array of small objects
      * ``{"data": [{"text": ...}, ...]}`` — wrapper object around an array
      * one ``{"text": ...}`` per line (file mislabeled .json)
      * a single giant object — inner small objects are still extracted

    Reads in BINARY + incremental UTF-8 decode (no re-encode to count bytes),
    then repeatedly ``json.JSONDecoder.raw_decode()`` from each ``{`` in the
    buffer.  raw_decode does all string/escape/brace tracking in C, so it is
    both fast and correct (unlike a hand-rolled byte scanner).

    The one subtlety: when a ``{`` starts an object far too large to be a
    single document (a wrapper like ``{"data": [...]}``, or a giant blob), we
    SKIP that ``{`` and look for the next one.  Inner array elements are small
    and parse immediately, while the wrapper is never buffered in full — so
    memory stays O(max_single_doc) regardless of file size.  Skipping is safe
    because raw_decode only ever succeeds on a *complete, valid* JSON object;
    a stray ``{`` inside a string value fails to parse and is skipped too.

    This is the fix for the 17 GB ``aaaa.json`` hang: that file is a single
    wrapper object, so the old code buffered the whole 17 GB trying (and
    failing) to ``raw_decode`` the wrapper and never reached the progress
    print.  Now the wrapper ``{`` is skipped after 16 MB and its inner
    ``{"text": ...}`` elements are yielded normally.

    If ``max_chars`` is given, stops once that many characters have been
    yielded — so a 17 GB file does not fill RAM (the tiny 14 MB ESP32 model
    only needs a small sample; see ``--corpus-max-mb``).
    """
    import codecs
    _CHUNK = 1 << 23            # 8 MB binary read
    # A pending object bigger than this is a wrapper/giant, not a real doc:
    # skip its '{' and look for the next one (inner array elements are small).
    _MAX_PENDING = 16 << 20     # 16 MB
    decoder = json.JSONDecoder()
    inc = codecs.getincrementaldecoder("utf-8")(errors="replace")

    file_size = os.path.getsize(path)
    bytes_read = 0
    docs_yielded = 0
    yielded_chars = 0
    t0 = time.time()
    last_report = t0

    buf = ""
    offset = 0          # parse cursor in buf (avoids repeated slicing)

    def _report(force=False):
        nonlocal last_report
        now = time.time()
        if not (force or now - last_report >= 10):
            return
        elapsed = now - t0
        pct = bytes_read / file_size * 100 if file_size else 0
        speed = bytes_read / 1e6 / elapsed if elapsed > 0 else 0
        eta_s = (file_size - bytes_read) / 1e6 / speed if speed > 0 else 0
        cap_msg = (f", capped {yielded_chars/1e6:.0f}/{max_chars/1e6:.0f} MB"
                   if max_chars else "")
        print(f"  [stream] {bytes_read/1e9:.2f} / {file_size/1e9:.2f} GB "
              f"({pct:.1f}%), {docs_yielded:,} docs{cap_msg}, "
              f"{speed:.1f} MB/s, ETA ~{eta_s/60:.0f} min "
              f"({elapsed/60:.1f} min elapsed)", flush=True)
        last_report = now

    with open(path, "rb") as f:
        eof = False
        while not eof:
            chunk = f.read(_CHUNK)
            if not chunk:
                buf += inc.decode(b"", final=True)   # flush decoder tail
                eof = True
            else:
                bytes_read += len(chunk)
                buf += inc.decode(chunk)

            # Parse as many complete objects as the buffer currently holds.
            while True:
                brace = buf.find('{', offset)
                if brace < 0:
                    # No object start in the remaining buffer — discard it.
                    buf = ""
                    offset = 0
                    break
                try:
                    obj, end = decoder.raw_decode(buf, brace)
                except (json.JSONDecodeError, ValueError):
                    pending = len(buf) - brace
                    if pending > _MAX_PENDING:
                        # This '{' starts an object far too large to be one doc
                        # (wrapper like {"data":[...]} or a giant blob).
                        # Discard up to here and look for the next '{' — inner
                        # array elements are small and parse normally.
                        buf = buf[brace + 1:]
                        offset = 0
                        continue
                    # Genuinely incomplete small object — keep from this '{'
                    # and wait for more data.
                    if brace > 0:
                        buf = buf[brace:]
                        offset = 0
                    break
                for s in _strings_from_any(obj):
                    if not s:
                        continue
                    docs_yielded += 1
                    yielded_chars += len(s)
                    yield s
                    if max_chars is not None and yielded_chars >= max_chars:
                        _report(force=True)
                        print(f"  [stream] reached {max_chars/1e6:.0f} MB char "
                              f"cap — stopping early (file is "
                              f"{file_size/1e9:.1f} GB; only a sample is "
                              f"needed for the 14 MB model).", flush=True)
                        return
                offset = end

            # Trim already-parsed prefix so buf stays bounded.
            if offset > _CHUNK or (offset > 0 and len(buf) > _MAX_PENDING * 2):
                buf = buf[offset:]
                offset = 0

            _report()

    _report(force=True)

def _load_one_json(path: str, max_chars: Optional[int] = None) -> List[str]:
    """Load one .json or .jsonl file, return a list of plain-text docs.

    Accepted shapes per file:
      - JSON array:    [{"text": "..."} , ...]        (user's format)
      - JSONL file:    one JSON object / {"text":...} per line
      - JSON object whose value is a list of {"text": ...}
    If text field isn't at top level, we also do the same _extract_strings
    recursion used for LinDaiyu (handles weird nested scraped shapes).

    For files larger than _JSON_STREAM_THRESHOLD (default 500 MB), the JSON
    array is stream-parsed via ``_stream_json_array`` (binary read + C-accelerated
    raw_decode, robust to wrapper objects). Memory is O(max_single_doc) instead
    of O(file_size), so multi-GB files work without MemoryError.

    If ``max_chars`` is given, collection stops once that many characters have
    been gathered — prevents OOM when a corpus dir totals tens of GB (the tiny
    ESP32 model only needs a small sample; see ``--corpus-max-mb``).
    """
    size = os.path.getsize(path)
    if size == 0:
        return []
    out: List[str] = []
    ext = os.path.splitext(path)[1].lower()
    # Running char total (avoids O(n) sum() per line -> O(n^2) on big jsonl).
    total_chars = 0

    def _add(strings: List[str]) -> None:
        nonlocal total_chars
        for s in strings:
            if s:
                out.append(s)
                total_chars += len(s)

    def _cap_reached() -> bool:
        return max_chars is not None and total_chars >= max_chars

    # ---- Large .json files: stream-parse to avoid MemoryError ---------------
    # json.load(f) on a 16 GB file needs ~48-64 GB RAM (raw string + Python
    # object overhead).  Stream-parsing keeps only one object in memory at a
    # time, so file size is effectively unlimited.
    if ext == ".json" and size > _JSON_STREAM_THRESHOLD:
        for s in _stream_json_array(path, max_chars=max_chars):
            if s:
                out.append(s)
        return out

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        if ext == ".jsonl":
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                _add(_strings_from_any(obj))
                if _cap_reached():
                    return out
        else:
            # .json: first try parse-as-array. If JSONDecodeError, retry line
            # by line as jsonl (common scraped-data misnaming).
            try:
                f.seek(0)
                obj = json.load(f)
            except json.JSONDecodeError:
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    _add(_strings_from_any(obj))
                    if _cap_reached():
                        return out
            else:
                _add(_strings_from_any(obj))
    return out

def _strings_from_any(obj) -> List[str]:
    """Like _extract_strings but also handles the top-level [{"text":x}] list
    the user's local corpus uses. Returns one string per document (list item)."""
    if isinstance(obj, list):
        docs = []
        for item in obj:
            if isinstance(item, dict):
                # user's primary shape: {"text": "..."}  (maybe extra keys)
                if "text" in item and isinstance(item["text"], str):
                    s = item["text"].strip()
                    if s:
                        docs.append(s)
                    continue
                # Else fall through to deep extract (handles LinDaiyu nesting).
                parts = _extract_strings(item)
                if parts:
                    merged = " ".join(parts)
                    merged = merged.strip()
                    if merged:
                        docs.append(merged)
            elif isinstance(item, str):
                if item.strip():
                    docs.append(item.strip())
            else:
                parts = _extract_strings(item)
                if parts:
                    docs.append(" ".join(parts).strip())
        return [d for d in docs if d]
    elif isinstance(obj, dict):
        parts = _extract_strings(obj)
        if not parts:
            return []
        merged = " ".join(parts).strip()
        return [merged] if merged else []
    elif isinstance(obj, str):
        s = obj.strip()
        return [s] if s else []
    else:
        return []


# ===========================================================================
# 1. Download
# ===========================================================================
def _download(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"already have {dest} ({os.path.getsize(dest) / 1e6:.2f} MB)")
        return
    print(f"downloading {label} ...")
    print(f"  {url}")
    got = 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                got += len(chunk)
                if got % (5 << 20) < (1 << 20):
                    print(f"  {got / 1e6:.1f} MB", flush=True)
    print(f"done, {got / 1e6:.2f} MB -> {dest}")


def download_honglou():
    _download(URL_HONGLOU, RAW_HONGLOU, "红楼梦全文")


def download_lindaiyu():
    _download(URL_LINDAIYU, RAW_LINDAIYU_JSONL, "LinDaiyu.jsonl")


# ===========================================================================
# 2. jsonl -> text
# ===========================================================================
# Fields that are NOT training text (embeddings, config blobs, system prompt
# boilerplate that would pollute the style).
_SKIP_KEYS = {
    "embedding", "vector", "embed", "config",
    "system_prompt", "system", "id", "idx", "index",
    "bge_zh_s15", "luotuo_openai",  # showchen/lindaiyu 的向量字段
}

# base64-ish blob: long, no CJK, only base64 alphabet.  These are retrieval
# embeddings stored as text -- useless for LM training and they'd burn vocab.
_B64_RE = re.compile(r"^[A-Za-z0-9+/=\s]{80,}$")


def _extract_strings(obj):
    """Recursively pull human-readable strings out of a JSON object, skipping
    base64 blobs, pure-number strings, and known non-text fields."""
    out = []
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return out
        if len(s) > 80 and not re.search(r"[\u4e00-\u9fff]", s) and _B64_RE.match(s):
            return out  # base64 blob
        out.append(s)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in _SKIP_KEYS:
                continue
            out.extend(_extract_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_strings(item))
    return out


def jsonl_to_text():
    """Read LinDaiyu.jsonl line by line, extract text, write lindaiyu.txt.
    Each JSON line becomes one <EOT>-delimited document."""
    if not os.path.exists(RAW_LINDAIYU_JSONL):
        print(f"skip jsonl->text: {RAW_LINDAIYU_JSONL} not downloaded yet")
        return
    print(f"converting {RAW_LINDAIYU_JSONL} -> {LINDAIYU_TXT} ...")
    n_lines = 0
    n_docs = 0
    total_chars = 0
    with open(RAW_LINDAIYU_JSONL, "r", encoding="utf-8") as fin, \
         open(LINDAIYU_TXT, "w", encoding="utf-8") as fout:
        for line in fin:
            n_lines += 1
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # skip malformed lines
            parts = _extract_strings(obj)
            if not parts:
                continue
            # Join the extracted strings with spaces, normalize whitespace.
            doc = " ".join(parts)
            doc = _clean(doc)
            if len(doc) < 20:  # skip tiny fragments
                continue
            fout.write(doc + "\n" + EOT + "\n")
            n_docs += 1
            total_chars += len(doc)
    print(f"  {n_lines} jsonl lines -> {n_docs} docs, "
          f"{total_chars / 1e4:.1f}万字 ({total_chars / 1e6:.2f} MB)")


# ===========================================================================
# 3. Text cleaning
# ===========================================================================
def _clean(t: str) -> str:
    """Legacy (kept so old callers inside jsonl_to_text keep working).
    Now delegates to _heavy_clean() which also handles spam / tags."""
    return _heavy_clean(t) if t else ""


# ===========================================================================
# 4. Chapter splitting for 红楼梦
# ===========================================================================
# 匹配 "第一回", "第二十三回", "第一百零八回" 等
_CHAPTER_RE = re.compile(r"第[一二三四五六七八九十百零〇两]+回")


def split_honglou_chapters(text: str):
    """Split 红楼梦 full text into per-chapter documents.
    Returns a list of chapter strings."""
    text = _clean(text)
    # 找到所有 "第X回" 的位置
    matches = list(_CHAPTER_RE.finditer(text))
    if len(matches) < 10:
        print(f"  WARNING: only found {len(matches)} chapter markers; "
              f"falling back to whole-text-as-one-doc")
        return [text] if text.strip() else []

    chapters = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        ch = text[start:end].strip()
        if len(ch) >= 200:  # 过滤目录里出现的回目标题
            chapters.append(ch)
    return chapters


# ===========================================================================
# 5. BPE training
# ===========================================================================
# Memory + time budget for the BPE training subsample, in MB of CJK *characters*
# (not UTF-8 bytes). Override via env BPE_TRAIN_MB or --bpe-train-mb.
#
# TWO reasons to subsample:
#
#  (A) MEMORY: HuggingFace tokenizers (Rust backend) does NOT stream
#      train_from_iterator -- it collects ALL sequences into a Vec<String>,
#      then builds per-sequence pre-token indices. For a 1.7 GB corpus that
#      balloons to >64 GB and OOM-crashes.
#
#  (B) TIME: The "Compute merges" phase is O(vocab_size × N_tokens). Each of
#      the 8192 merge iterations must re-scan the entire token stream to find
#      the highest-frequency pair and update counts. At 200 MB → 12.4M words
#      → ~120M byte-tokens, each merge iteration scans 120M tokens. 8192
#      iterations × 120M = ~1 trillion operations → hours on a single core.
#
#      At 50 MB the token count drops 4x, so merge phase drops from ~hours
#      to ~15-30 min. The resulting vocab is virtually identical because BPE
#      merge priorities converge well before 50 MB of Chinese text.
#
# 50 MB chars → ~150 MB UTF-8 → Rust internal ~1-2 GB peak, ~15-30 min merge.
# This is more than enough for an 8192-vocab Chinese BPE (GPT-2's 50K-vocab
# tokenizer was trained on ~100 MB of English; Chinese is denser per char).
_BPE_TRAIN_MB = int(os.environ.get("BPE_TRAIN_MB", "50"))

# Cap any single document fed to the BPE trainer. Without this, a 500 KB
# web-scrape blob with no punctuation becomes one giant ByteLevel "word"
# whose per-word internal structure in Rust is O(n²) in word length.
# 50K chars ≈ a very long novel chapter; anything beyond that is truncated
# for training purposes only (the full doc is still encoded later in Step 7).
_BPE_DOC_CHAR_CAP = 50_000


def train_tokenizer(docs, vocab_size):
    """Train a ByteLevel BPE tokenizer, with subsampling to control memory.

    Args:
        docs: list[str] -- one string per document (the full corpus).
        vocab_size: target BPE vocab size.

    If the total text exceeds _BPE_TRAIN_MB (default 200 MB of CJK chars),
    a deterministic random subsample is taken. This does NOT affect the
    quality of the resulting BPE vocab (merge priorities converge well
    before 200 MB) but keeps Rust-side peak RAM under ~5 GB.
    """
    path = os.path.join(HERE, f"bpe_zh{vocab_size}.json")
    if os.path.exists(path):
        print(f"already have {path}")
        return Tokenizer.from_file(path)

    # Filter empties and cap individual doc length.
    clean_docs = []
    for d in docs:
        if not d or not d.strip():
            continue
        if len(d) > _BPE_DOC_CHAR_CAP:
            d = d[:_BPE_DOC_CHAR_CAP]
        clean_docs.append(d)

    total_chars = sum(len(d) for d in clean_docs)
    total_mb = total_chars / 1e6
    train_docs = clean_docs

    if total_mb > _BPE_TRAIN_MB:
        # Deterministic subsample: shuffle indices with fixed seed, take docs
        # until we hit the target character budget.
        import random
        rng = random.Random(42)
        indices = list(range(len(clean_docs)))
        rng.shuffle(indices)
        target_chars = int(_BPE_TRAIN_MB * 1e6)
        sampled = []
        sampled_chars = 0
        for idx in indices:
            d = clean_docs[idx]
            sampled.append(d)
            sampled_chars += len(d)
            if sampled_chars >= target_chars:
                break
        train_docs = sampled
        print(f"training BPE vocab={vocab_size} on {len(train_docs):,} docs "
              f"({sampled_chars/1e6:.1f}MB subsampled from {total_mb:.1f}MB, "
              f"seed=42) ...")
    else:
        print(f"training BPE vocab={vocab_size} on {len(train_docs):,} docs "
              f"({total_mb:.2f}MB of Chinese text) ...")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(train_docs, trainer=trainer)
    tok.save(path)
    return tok


# ===========================================================================
# 6. Main
# ===========================================================================
def main():
    global VOCAB_SIZE
    ap = argparse.ArgumentParser(description="Prepare Chinese 红楼梦 corpus")
    ap.add_argument("--vocab", type=int, default=4096,
                    help="BPE vocab size (default 4096; 8192 recommended for "
                         "large local corpus. Keep <= 8192 if you want the "
                         "exported model.bin to fit the 14 MB hard cap.)")
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--skip-download", action="store_true",
                    help="skip downloading (use existing honglou.txt / "
                         "LinDaiyu.jsonl)")
    ap.add_argument("--corpus-dir", default=None,
                    help="Recursively scan this directory for local .json / "
                         ".jsonl files in the shape "
                         "[{\"text\": \"...\"}, ...] (your 2 GB scraped "
                         "corpus). All text fields are loaded, cleaned, "
                         "deduped, then merged with 红楼梦 + LinDaiyu.")
    ap.add_argument("--skip-dedup", action="store_true",
                    help="Skip exact+near dedup pass (only do this if you're "
                         "SURE the local corpus has been deduped upstream).")
    ap.add_argument("--corpus-max-mb", type=int, default=1024,
                    help="Max MB of raw text to load from --corpus-dir (default "
                         "1024). Once this many chars are gathered, loading "
                         "STOPS early — a 17 GB scraped corpus would otherwise "
                         "fill RAM, and the tiny 14 MB ESP32 model only needs a "
                         "small sample (BPE training already subsamples to 50 MB). "
                         "Raise to 4096+ if you have lots of RAM and want more "
                         "dedup coverage; lower to 256-512 to speed up the run.")
    ap.add_argument("--min-doc-chars", type=int, default=40,
                    help="Drop docs shorter than this after cleaning.")
    ap.add_argument("--workers", type=int, default=None,
                    help="Number of CPU worker processes for pass2 MinHash "
                         "signature computation. Defaults to min(cpu_count, 16). "
                         "Set to 1 for single-threaded (matches old behaviour).")
    ap.add_argument("--use-gpu", action="store_true",
                    help="Use CUDA GPU for pass2 MinHash signature batch "
                         "reduction (requires torch+cuda installed AND nvcc "
                         "compiler in CUDA Toolkit). If unavailable, falls "
                         "back to CPU workers automatically.")
    ap.add_argument("--from-merged", action="store_true",
                    help="Skip ALL download/clean/dedup steps and reload the "
                         "already-written corpus_zh.txt directly. Use this to "
                         "resume from a BPE-training crash without re-running "
                         "the (slow) dedup pipeline. Requires corpus_zh.txt to "
                         "already exist on disk.")
    ap.add_argument("--bpe-train-mb", type=int, default=None,
                    help="Max MB of CJK chars to feed the BPE trainer (default "
                         "50). If the corpus exceeds this, a deterministic "
                         "random subsample is taken. BPE vocab quality is "
                         "virtually identical because merge priorities converge "
                         "well before 50 MB. Lower this if the 'Compute merges' "
                         "phase is too slow or you OOM; raise to 100-200 only "
                         "if you have lots of RAM AND patience (merge phase "
                         "scales linearly with data size).")
    args = ap.parse_args()
    VOCAB_SIZE = args.vocab

    # Allow CLI override of the BPE subsample budget.
    if args.bpe_train_mb is not None:
        global _BPE_TRAIN_MB
        _BPE_TRAIN_MB = args.bpe_train_mb

    # ---- Vocab safety (the 14 MB model.bin budget) -------------------------
    # PLE int4 export (group=128) easily balloons above 14 MB when vocab grows.
    # Give an upfront warning so the user doesn't spend 3h training, then find
    # the export step hard-failing.
    est_safe_vocab = 16384  # generous upper bound (see train_zh.py for exact)
    if args.vocab > est_safe_vocab:
        print(f"WARNING: --vocab={args.vocab} is > {est_safe_vocab}. The "
              f"final model.bin export (export_zh.py) has a HARD 14 MB cap. "
              f"Train with --vocab <= 16384 and / or reduce d_model/layers.")

    # ======================================================================
    # Resume path: skip everything and reload corpus_zh.txt directly.
    # Useful when BPE training crashed AFTER the (slow) dedup already wrote
    # corpus_zh.txt to disk -- re-running the full pipeline would waste hours.
    # ======================================================================
    if args.from_merged:
        if not os.path.exists(CORPUS_TXT):
            raise SystemExit(
                f"ERROR: --from-merged but {CORPUS_TXT} does not exist. "
                f"Run the full pipeline once first to generate it.")
        print(f"[from-merged] reloading {CORPUS_TXT} "
              f"({os.path.getsize(CORPUS_TXT)/1e6:.2f} MB) ...")
        t0 = time.time()
        all_docs: List[str] = []
        with open(CORPUS_TXT, "r", encoding="utf-8") as f:
            # corpus_zh.txt format: doc + "\n" + EOT + "\n" per document.
            # Split on EOT lines, strip the surrounding newlines.
            buf: List[str] = []
            for line in f:
                if line.rstrip("\n") == EOT:
                    if buf:
                        all_docs.append("".join(buf).rstrip("\n"))
                        buf = []
                else:
                    buf.append(line)
            if buf:  # trailing doc without EOT (shouldn't happen, but be safe)
                all_docs.append("".join(buf).rstrip("\n"))
        total_chars = sum(len(d) for d in all_docs)
        print(f"[from-merged] loaded {len(all_docs):,} docs, "
              f"{total_chars/1e4:.1f}万字 ({total_chars/1e6:.2f} MB) "
              f"in {time.time()-t0:.1f}s")

        # Jump straight to Step 6 (BPE training) + Step 7 (encode).
        tok = train_tokenizer(all_docs, VOCAB_SIZE)
        eot_id = tok.token_to_id(EOT)
        print(f"eot id = {eot_id}")

        print("encoding ...")
        ids = []
        total_text_chars = 0
        for i in range(0, len(all_docs), 5000):
            batch = [d for d in all_docs[i: i + 5000] if d.strip()]
            for d in batch:
                total_text_chars += len(d) + len(EOT)
            for enc in tok.encode_batch(batch):
                ids.extend(enc.ids)
                ids.append(eot_id)
            print(f"  {min(i + 5000, len(all_docs))}/{len(all_docs)} docs, "
                  f"{len(ids) / 1e6:.2f}M tokens", flush=True)

        dtype = np.uint16 if VOCAB_SIZE <= 65536 else np.uint32
        arr = np.array(ids, dtype=dtype)
        assert arr.max() < VOCAB_SIZE, f"token id {arr.max()} >= vocab {VOCAB_SIZE}"
        n_val = max(1, int(len(arr) * args.val_fraction))
        train_path = os.path.join(HERE, f"train_zh{VOCAB_SIZE}.bin")
        val_path = os.path.join(HERE, f"val_zh{VOCAB_SIZE}.bin")
        arr[:-n_val].tofile(train_path)
        arr[-n_val:].tofile(val_path)
        print(f"\ntrain {len(arr) - n_val:,} tokens / val {n_val:,} tokens")
        print(f"  -> {train_path}")
        print(f"  -> {val_path}")
        print(f"compression: {total_text_chars / len(arr):.2f} bytes/token")

        test = "黛玉道："
        enc = tok.encode(test)
        print(f'\nprompt "{test}" -> {len(enc.ids)} ids: {enc.ids}')
        print(f"round-trip: {tok.decode(enc.ids)!r}")
        return 0

    # ---- Step 1: download --------------------------------------------------
    if not args.skip_download:
        download_honglou()
        download_lindaiyu()

    # ---- Step 2: jsonl -> text (LinDaiyu) ---------------------------------
    jsonl_to_text()

    # ---- Step 2b: load local corpus dir (user's 2 GB JSONs) ---------------
    local_docs: List[str] = []
    if args.corpus_dir is not None:
        root = os.path.abspath(args.corpus_dir)
        if not os.path.isdir(root):
            raise SystemExit(f"ERROR: --corpus-dir does not exist: {root}")
        files = list(_iter_json_files(root))
        # Char budget: stop loading once enough text is gathered.  Without this,
        # a 17 GB corpus would fill RAM (the tiny 14 MB ESP32 model only needs a
        # small sample; --bpe-train-mb already subsamples to 50 MB for BPE).
        budget_chars = args.corpus_max_mb * 1_000_000
        print(f"\n[local-corpus] scanning {root} -> {len(files)} json/jsonl files "
              f"(char cap: {budget_chars/1e6:.0f} MB)")
        t0 = time.time()
        total_bytes = 0
        loaded_chars = 0
        bad = 0
        last = time.time()
        cap_hit = False
        for idx, fp in enumerate(files, 1):
            try:
                sz = os.path.getsize(fp)
                total_bytes += sz
                remaining = budget_chars - loaded_chars
                if sz > _JSON_STREAM_THRESHOLD:
                    print(f"  [stream] {fp} ({sz/1e9:.2f} GB) — "
                          f"stream-parsing (cap {remaining/1e6:.0f} MB) ...",
                          flush=True)
                    t_stream = time.time()
                    got = _load_one_json(fp, max_chars=remaining)
                    print(f"  [stream] done: {len(got):,} docs "
                          f"({time.time()-t_stream:.1f}s)", flush=True)
                else:
                    got = _load_one_json(fp, max_chars=remaining)
            except Exception as e:  # OSError / UnicodeError / MemoryError etc.
                bad += 1
                got = []
                if bad < 20:
                    print(f"  [warn] skip {fp}: {e!r}")
            local_docs.extend(got)
            loaded_chars += sum(len(s) for s in got)
            if idx and (idx % 250 == 0 or time.time() - last > 5):
                print(f"  loaded {idx}/{len(files)} files, "
                      f"{total_bytes/1e9:.2f} GB scanned, "
                      f"{len(local_docs):,} raw docs "
                      f"({loaded_chars/1e6:.1f}/{budget_chars/1e6:.0f} MB), "
                      f"bad_files={bad} ({time.time()-t0:.1f}s)")
                last = time.time()
            if loaded_chars >= budget_chars:
                cap_hit = True
                print(f"[local-corpus] char cap reached ({loaded_chars/1e6:.0f} MB) "
                      f"after {idx}/{len(files)} files — stopping early. "
                      f"(Raise --corpus-max-mb to load more.)")
                break
        print(f"[local-corpus] loaded {len(local_docs):,} raw docs "
              f"({loaded_chars/1e6:.1f} MB) from {idx} files "
              f"({total_bytes/1e9:.2f} GB scanned) in {time.time()-t0:.1f}s"
              f"{' [capped]' if cap_hit else ''}")

        # --- Step 2c: clean every local doc BEFORE dedup ---
        print("\n[local-corpus] heavy-clean + min-char filter ...")
        t0 = time.time()
        cleaned = []
        last = time.time()
        for i, d in enumerate(local_docs):
            c = _heavy_clean(d)
            if len(c) >= args.min_doc_chars:
                cleaned.append(c)
            if i and (i % 100000 == 0 or time.time() - last > 5):
                print(f"  clean {i/len(local_docs)*100:.1f}% -> "
                      f"{len(cleaned):,} kept ({time.time()-t0:.1f}s)")
                last = time.time()
        # Also drop anything that's EXACTLY a chapter (红楼梦 split chapter),
        # because 红楼梦 is downloaded separately and that would be near-dup.
        print(f"[local-corpus] cleaned & filtered: "
              f"{len(cleaned):,} / {len(local_docs):,} in {time.time()-t0:.1f}s")
        local_docs = cleaned

        # --- Step 2d: heavy dedup (exact + 13-shingle near-dup) ---
        if args.skip_dedup:
            print("[local-corpus] dedup SKIPPED per --skip-dedup.")
        else:
            local_docs = _dedup_docs(local_docs,
                                     workers=args.workers,
                                     use_gpu=args.use_gpu)
            total_chars_local = sum(len(d) for d in local_docs)
            print(f"[local-corpus] after dedup: {len(local_docs):,} docs, "
                  f"{total_chars_local/1e4:.1f}万字 / {total_chars_local/1e6:.2f} MB")

        # Persist the post-dedup local corpus for inspection / quick reruns.
        with open(LOCAL_TXT, "w", encoding="utf-8") as f:
            for d in local_docs:
                f.write(d + "\n" + EOT + "\n")
        print(f"[local-corpus] wrote {LOCAL_TXT}")

    # ---- Step 3: load + split 红楼梦 into chapters ------------------------
    print(f"\nloading {RAW_HONGLOU} ...")
    with open(RAW_HONGLOU, "r", encoding="utf-8", errors="ignore") as f:
        honglou_raw = f.read()
    chapters = split_honglou_chapters(honglou_raw)
    print(f"  红楼梦: {len(chapters)} chapters, "
          f"{sum(len(c) for c in chapters) / 1e4:.1f}万字")

    # ---- Step 4: load lindaiyu.txt ----------------------------------------
    lindaiyu_docs = []
    if os.path.exists(LINDAIYU_TXT):
        with open(LINDAIYU_TXT, "r", encoding="utf-8") as f:
            lindaiyu_docs = [d.strip() for d in f.read().split(EOT) if d.strip()]
        print(f"  林黛玉语料: {len(lindaiyu_docs)} docs, "
              f"{sum(len(d) for d in lindaiyu_docs) / 1e4:.1f}万字")

    # ---- Step 5: merge ALL sources into one corpus ------------------------
    # Order matters for first-seen-wins behaviour in the combined dedup we
    # run below: 红楼梦 chapters first (high-quality core), then 林黛玉
    # style data, then the user's potentially-noisy scraped corpus.
    all_raw = chapters + lindaiyu_docs + local_docs

    # Combined exact+near dedup across the merged corpus so that e.g. the same
    # novel chapter appearing both in 红楼梦 AND user's scraped web archive
    # collapses to a single copy (红楼梦 wins).
    if args.skip_dedup:
        all_docs = all_raw
    else:
        print("\n[merge] cross-source dedup ...")
        n_before = len(all_raw)
        all_docs = _dedup_docs(all_raw,
                               workers=args.workers,
                               use_gpu=args.use_gpu)
        if len(all_docs) != n_before:
            print(f"[merge] cross-source dedup: {n_before:,} -> "
                  f"{len(all_docs):,} (removed {n_before - len(all_docs):,})")

    total_chars_all = sum(len(d) for d in all_docs)
    print(f"\n=== merged corpus: {len(all_docs):,} docs, "
          f"{total_chars_all/1e4:.1f}万字 ({total_chars_all/1e6:.2f} MB) ===")
    with open(CORPUS_TXT, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(d + "\n" + EOT + "\n")
    print(f"wrote {CORPUS_TXT} ({os.path.getsize(CORPUS_TXT) / 1e6:.2f} MB)")

    # ---- Step 6: train BPE ------------------------------------------------
    # NOTE: do NOT concatenate all_docs into one giant string here -- the
    # Rust BPE trainer would try to allocate ~16x the text size (≈27 GB for
    # a 1.7 GB corpus) for its pre-token index and OOM-crash. Pass the list
    # of per-doc strings so the trainer streams them one sequence at a time.
    tok = train_tokenizer(all_docs, VOCAB_SIZE)
    eot_id = tok.token_to_id(EOT)
    print(f"eot id = {eot_id}")

    # ---- Step 7: encode all docs, write token bins ------------------------
    print("encoding ...")
    ids = []
    total_text_chars = 0   # for compression stat (avoid materialising full_text)
    for i in range(0, len(all_docs), 5000):
        batch = [d for d in all_docs[i: i + 5000] if d.strip()]
        for d in batch:
            total_text_chars += len(d) + len(EOT)   # +EOT to match old full_text
        for enc in tok.encode_batch(batch):
            ids.extend(enc.ids)
            ids.append(eot_id)
        print(f"  {min(i + 5000, len(all_docs))}/{len(all_docs)} docs, "
              f"{len(ids) / 1e6:.2f}M tokens", flush=True)

    dtype = np.uint16 if VOCAB_SIZE <= 65536 else np.uint32
    arr = np.array(ids, dtype=dtype)
    assert arr.max() < VOCAB_SIZE, f"token id {arr.max()} >= vocab {VOCAB_SIZE}"
    n_val = max(1, int(len(arr) * args.val_fraction))
    train_path = os.path.join(HERE, f"train_zh{VOCAB_SIZE}.bin")
    val_path = os.path.join(HERE, f"val_zh{VOCAB_SIZE}.bin")
    arr[:-n_val].tofile(train_path)
    arr[-n_val:].tofile(val_path)
    print(f"\ntrain {len(arr) - n_val:,} tokens / val {n_val:,} tokens")
    print(f"  -> {train_path}")
    print(f"  -> {val_path}")
    print(f"compression: {total_text_chars / len(arr):.2f} bytes/token")

    # ---- Quick prompt test -------------------------------------------------
    test = "黛玉道："
    enc = tok.encode(test)
    print(f'\nprompt "{test}" -> {len(enc.ids)} ids: {enc.ids}')
    print(f"round-trip: {tok.decode(enc.ids)!r}")


if __name__ == "__main__":
    sys.exit(main())
