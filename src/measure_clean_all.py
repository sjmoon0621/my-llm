"""Measure all 8 clean pretraining datasets with bpe_v6_32k."""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE

TOK_PATH = "data/tokenizer/bpe_v6_32k.json"
_tok = None


def init_worker():
    global _tok
    _tok = BPE.load(TOK_PATH)


def count_doc(line):
    item = json.loads(line)
    text = item["text"]
    ids = _tok.encode(text)
    return len(text), len(ids)


def line_generator(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line


def measure_file(path):
    total_docs = 0
    chars = 0
    tokens = 0
    t0 = time.time()
    
    with Pool(processes=8, initializer=init_worker) as pool:
        for doc_chars, doc_tokens in pool.imap_unordered(count_doc, line_generator(path), chunksize=1000):
            total_docs += 1
            chars += doc_chars
            tokens += doc_tokens
            
    elapsed = time.time() - t0
    return {
        "file": os.path.basename(path),
        "docs": total_docs,
        "chars": chars,
        "tokens": tokens,
        "compression": chars / tokens if tokens > 0 else 0,
        "elapsed": elapsed
    }


def main():
    cleaned_dir = "data/agy-korean/cleaned"
    files = sorted(glob.glob(os.path.join(cleaned_dir, "*.jsonl")))
    
    print("=" * 80)
    print(f"{'순수 고품질 코퍼스 (Clean 8대 원천) BPE v6 실측':^80}")
    print("=" * 80)
    
    total_all_docs = 0
    total_all_chars = 0
    total_all_tokens = 0
    
    results = []
    for f in files:
        print(f"측정 중: {os.path.basename(f)} ...", flush=True)
        res = measure_file(f)
        results.append(res)
        total_all_docs += res["docs"]
        total_all_chars += res["chars"]
        total_all_tokens += res["tokens"]
        print(f"  -> {res['docs']:,}편 | {res['chars']:,}자 | {res['tokens']:,} 토큰 ({res['compression']:.2f} 자/토큰, {res['elapsed']:.1f}s)")

    print("\n" + "=" * 80)
    print(f"{'원천 파일':<28} | {'문서 수':>10} | {'글자 수':>12} | {'토큰 수':>14} | {'압축비':>7}")
    print("-" * 80)
    for r in results:
        print(f"{r['file']:<28} | {r['docs']:>10,} | {r['chars']:>12,} | {r['tokens']:>14,} | {r['compression']:>6.2f}")
    print("-" * 80)
    total_comp = total_all_chars / total_all_tokens if total_all_tokens > 0 else 0
    print(f"{'총계 (TOTAL)':<28} | {total_all_docs:>10,} | {total_all_chars:>12,} | {total_all_tokens:>14,} | {total_comp:>6.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
