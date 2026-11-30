"""Measure assembly_clean.jsonl tokens and inspect sample texts."""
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


def main():
    path = "data/agy-korean/cleaned/assembly_clean.jsonl"
    print(f"Measuring {path}...")
    t0 = time.time()
    total_docs = 0
    chars = 0
    tokens = 0
    
    with Pool(processes=8, initializer=init_worker) as pool:
        for doc_chars, doc_tokens in pool.imap_unordered(count_doc, line_generator(path), chunksize=500):
            total_docs += 1
            chars += doc_chars
            tokens += doc_tokens
            if total_docs % 10000 == 0:
                print(f"  {total_docs:,} docs... ({tokens:,} tokens)")
                
    elapsed = time.time() - t0
    print("=" * 60)
    print(f"Docs: {total_docs:,}")
    print(f"Chars: {chars:,}")
    print(f"Tokens: {tokens:,}")
    print(f"Chars/Token (compression): {chars/tokens:.2f}")
    print(f"Tokens/Char: {tokens/chars:.4f}")
    print(f"Elapsed: {elapsed:.1f}s")
    print("=" * 60)
    
    # Sample inspection
    sample_indices = [0, 1000, 10000, 25000, 38000]
    print("\n[SAMPLE TEXT INSPECTION]")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in sample_indices:
                item = json.loads(line)
                print(f"\n--- SAMPLE #{i} | {item['title']} | {item.get('agenda', '')} ---")
                text = item["text"]
                # Print first 600 chars
                print(text[:600])
                print("..." if len(text) > 600 else "")


if __name__ == "__main__":
    main()
