"""Chinese corpus preparation for the "红楼梦风格" toy model.

Completely separate from data/prepare.py (TinyStories). Downloads:
  1. 《红楼梦》全文 (honglou.txt) from GitHub public-domain mirror
  2. LinDaiyu.jsonl from HuggingFace (showchen/lindaiyu) -- scene-style
     dialogues in 林黛玉's voice, reused as a style-finetuning source

Then:
  - converts the jsonl to plain text (lindaiyu.txt), skipping base64 blobs
  - cleans + (optionally) 繁→简 the text
  - splits 红楼梦 into per-chapter documents (第X回 ...)
  - trains a ByteLevel BPE on the combined corpus (same tokenizer family
    as the English path, so model.py / export.py work unchanged)
  - emits uint16 token bins train_zh{V}.bin / val_zh{V}.bin

All outputs land in data/zh/ -- nothing in data/ or data/prepare.py is touched.
Run:  uv run python data/zh/prepare_zh.py --vocab 4096
"""

import argparse
import json
import os
import re
import sys
import unicodedata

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
    """NFKC normalize, 繁→简 (if opencc available), collapse whitespace."""
    if _CC is not None:
        t = _CC.convert(t)
    t = unicodedata.normalize("NFKC", t)
    # 全角空格、不间断空格 -> 普通空格
    t = t.replace("\u3000", " ").replace("\u00a0", " ")
    # 合并连续空白（但保留换行）
    t = re.sub(r"[ \t]+", " ", t)
    # 连续空行 -> 单空行
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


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
def train_tokenizer(text, vocab_size):
    path = os.path.join(HERE, f"bpe_zh{vocab_size}.json")
    if os.path.exists(path):
        print(f"already have {path}")
        return Tokenizer.from_file(path)
    print(f"training BPE vocab={vocab_size} on {len(text) / 1e6:.2f}MB of Chinese text ...")
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator([text], trainer=trainer)
    tok.save(path)
    return tok


# ===========================================================================
# 6. Main
# ===========================================================================
def main():
    global VOCAB_SIZE
    ap = argparse.ArgumentParser(description="Prepare Chinese 红楼梦 corpus")
    ap.add_argument("--vocab", type=int, default=4096,
                    help="BPE vocab size (default 4096; 8192 better for Chinese)")
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    ap.add_argument("--skip-download", action="store_true",
                    help="skip downloading (use existing honglou.txt / LinDaiyu.jsonl)")
    args = ap.parse_args()
    VOCAB_SIZE = args.vocab

    # ---- Step 1: download --------------------------------------------------
    if not args.skip_download:
        download_honglou()
        download_lindaiyu()

    # ---- Step 2: jsonl -> text --------------------------------------------
    jsonl_to_text()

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

    # ---- Step 5: merge into one corpus, write corpus_zh.txt ---------------
    all_docs = chapters + lindaiyu_docs
    print(f"\nmerged corpus: {len(all_docs)} docs, "
          f"{sum(len(d) for d in all_docs) / 1e4:.1f}万字")
    with open(CORPUS_TXT, "w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(d + "\n" + EOT + "\n")
    print(f"wrote {CORPUS_TXT} ({os.path.getsize(CORPUS_TXT) / 1e6:.2f} MB)")

    # ---- Step 6: train BPE ------------------------------------------------
    full_text = EOT.join(all_docs) + EOT
    tok = train_tokenizer(full_text, VOCAB_SIZE)
    eot_id = tok.token_to_id(EOT)
    print(f"eot id = {eot_id}")

    # ---- Step 7: encode all docs, write token bins ------------------------
    print("encoding ...")
    ids = []
    for i in range(0, len(all_docs), 5000):
        batch = [d for d in all_docs[i: i + 5000] if d.strip()]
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
    print(f"compression: {len(full_text) / len(arr):.2f} bytes/token")

    # ---- Quick prompt test -------------------------------------------------
    test = "黛玉道："
    enc = tok.encode(test)
    print(f'\nprompt "{test}" -> {len(enc.ids)} ids: {enc.ids}')
    print(f"round-trip: {tok.decode(enc.ids)!r}")


if __name__ == "__main__":
    sys.exit(main())
