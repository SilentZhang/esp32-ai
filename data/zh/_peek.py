r"""Diagnostic for the streaming JSON parser fix.

Two modes:

  1. PEEK a real file's structure (safe — reads only ~4 MB head + 2 KB tail):

        uv run python data/zh/_peek.py "E:\train\aaaa\aaaa.json"

     Reports size, newline density (JSONL vs single-line), head/tail repr, and
     whether the first ``{`` parses as a small object or is a wrapper/giant.
     This confirms which shape _stream_json_array is dealing with.

  2. SELF-TEST on synthetic files (validates the wrapper-skip fix):

        uv run python data/zh/_peek.py --selftest

     Builds four shapes — flat array, wrapper object, JSONL, and a giant
     wrapper with a huge leading string — and confirms _stream_json_array
     extracts the right docs from each. Run this after editing prepare_zh.py.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_zh import _stream_json_array  # noqa: E402


def peek(path: str) -> None:
    sz = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(4 * 1024 * 1024)      # 4 MB
        f.seek(max(0, sz - 2048))
        tail = f.read(2048)
    print(f"SIZE: {sz/1e9:.2f} GB ({sz:,} bytes)")
    print(f"newlines in first 4 MB: {head.count(b'\\n')}")
    print(f"HEAD (first 400 bytes): {head[:400]!r}")
    print(f"TAIL (last 400 bytes): {tail[-400:]!r}")

    # Detect first object shape.
    i = head.find(b"{")
    if i < 0:
        print("no '{' in first 4 MB — not a JSON-object stream?")
        return
    try:
        obj, end = json.JSONDecoder().raw_decode(head[i:].decode("utf-8", "replace"))
        keys = list(obj.keys()) if isinstance(obj, dict) else f"<{type(obj).__name__}>"
        print(f"first object: starts at byte {i}, length {end} bytes, keys={keys}")
        if isinstance(obj, dict) and "text" in obj and isinstance(obj["text"], str):
            print(f"  text len: {len(obj['text'])}, preview: {obj['text'][:120]!r}")
    except (json.JSONDecodeError, ValueError) as e:
        pending = len(head) - i
        if pending > 16 * 1024 * 1024:
            print(f"first '{{' at byte {i}: object is incomplete after 4 MB "
                  f"-> WRAPPER / GIANT object (the hang case). "
                  f"_stream_json_array will skip it and extract inner docs.")
        else:
            print(f"first '{{' at byte {i}: parse failed ({e!r}) — "
                  f"object may be incomplete (pending {pending} bytes).")


def _write(path: str, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def selftest() -> None:
    docs = [f"第{i}回 文本内容宝玉黛玉说了一些话" * 3 for i in range(2000)]
    tmp = tempfile.mkdtemp(prefix="stream_test_")

    cases = []

    # Case A: flat array [{"text": ...}, ...]
    pa = os.path.join(tmp, "array.json")
    _write(pa, json.dumps([{"text": d} for d in docs], ensure_ascii=False).encode("utf-8"))
    cases.append(("flat array", pa, docs))

    # Case B: SMALL wrapper object {"data": [{"text": ...}, ...], "meta": {...}}
    # The whole wrapper fits in the buffer (< 16 MB) so raw_decode parses it as
    # ONE object and _strings_from_any merges all nested strings into a single
    # doc.  This is pre-existing behaviour for small wrappers and does NOT
    # affect the 17 GB case (which is too big to buffer -> skip path).  We just
    # verify it returns 1 merged doc that contains the text.
    pw = os.path.join(tmp, "wrapper.json")
    _write(pw, json.dumps(
        {"version": "1.0", "source": "scrape", "meta": {"count": len(docs)},
         "data": [{"text": d} for d in docs]},
        ensure_ascii=False).encode("utf-8"))

    # Case C: JSONL (one {"text": ...} per line, .json extension)
    pj = os.path.join(tmp, "jsonl.json")
    _write(pj, ("\n".join(json.dumps({"text": d}, ensure_ascii=False) for d in docs)
                + "\n").encode("utf-8"))
    cases.append(("jsonl (.json ext)", pj, docs))

    # Case D: GIANT wrapper — the real 17 GB aaaa.json shape.  The leading
    # "junk" string is 32 MB, far bigger than _MAX_PENDING (16 MB), and the
    # total file (~33 MB) cannot fit in the buffer before the skip triggers.
    # The parser MUST skip the outer '{' and extract the inner {"text":...}
    # objects one by one.  This is the case that used to hang for 30 min.
    pg = os.path.join(tmp, "giant.json")
    big_junk = "x" * (32 * 1024 * 1024)
    with open(pg, "wb") as f:
        f.write(b'{"junk":"' + big_junk.encode("utf-8") + b'",')
        f.write(b'"data":[')
        for k, d in enumerate(docs):
            if k:
                f.write(b",")
            f.write(json.dumps({"text": d}, ensure_ascii=False).encode("utf-8"))
        f.write(b"]}")
    cases.append(("giant wrapper (32 MB junk) [the 17 GB fix]", pg, docs))

    all_ok = True
    for name, path, expected in cases:
        got = [s for s in _stream_json_array(path)]
        ok = got == expected
        all_ok = all_ok and ok
        print(f"[{name}] {len(got)} vs {len(expected)} docs, "
              f"match={ok} ({os.path.getsize(path)/1e6:.1f} MB file)")

    # Small wrapper: 1 merged doc containing the text (pre-existing behaviour).
    got_w = [s for s in _stream_json_array(pw)]
    ok_w = len(got_w) == 1 and docs[0] in got_w[0]
    all_ok = all_ok and ok_w
    print(f"[small wrapper (merges to 1 doc)] {len(got_w)} doc, "
          f"contains text={ok_w} ({os.path.getsize(pw)/1e6:.1f} MB file)")

    # Case E: max_chars cap
    pc = os.path.join(tmp, "cap.json")
    _write(pc, json.dumps([{"text": d} for d in docs], ensure_ascii=False).encode("utf-8"))
    capped = list(_stream_json_array(pc, max_chars=5000))
    total = sum(len(s) for s in capped)
    ok_cap = total >= 5000 and len(capped) < len(docs)
    all_ok = all_ok and ok_cap
    print(f"[max_chars cap] {len(capped)} docs, {total} chars "
          f"(>= 5000 and stopped early: {ok_cap})")

    print(f"\n{'All tests passed!' if all_ok else 'TESTS FAILED!'}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) >= 2:
        peek(sys.argv[1])
    else:
        print(__doc__)
