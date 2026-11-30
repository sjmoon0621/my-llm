"""신규 추가 3종 코퍼스(자연과학 논문 전문, 헌법재판소 결정례, 국회 회의록)의 토큰 실측."""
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


def measure_file(path, name):
    t0 = time.time()
    total_docs = 0
    chars = 0
    tokens = 0
    
    with Pool(processes=8, initializer=init_worker) as pool:
        for doc_chars, doc_tokens in pool.imap_unordered(count_doc, line_generator(path), chunksize=1000):
            total_docs += 1
            chars += doc_chars
            tokens += doc_tokens

    elapsed = time.time() - t0
    cpt = chars / max(1, tokens)
    print(f"| {name:<26} | {total_docs:>9,}편 | {chars:>13,}자 | {tokens:>13,} 토큰 ({tokens / 1e6:>7.2f}M) | {cpt:>5.2f} 자/토큰 | {elapsed:>5.1f}s |")
    return total_docs, chars, tokens


def main():
    print("BPE Tokenizer (bpe_v6_32k) 로딩 및 측정 시작...")
    tok_info = BPE.load(TOK_PATH)
    print(f"어휘 크기: {len(tok_info.vocab):,}개\n")

    print("| 말뭉치 구분                  |    문서 수  |       글자 수  |            토큰 수 (M)  | 압축 효율 |  시간  |")
    print("|:-----------------------------|------------:|---------------:|-------------------------:|----------:|-------:|")

    targets = [
        ("data/agy-korean/cleaned/science_papers_full.jsonl",  "자연과학 학술논문 전문 (Full)"),
        ("data/agy-korean/cleaned/constitutional_court.jsonl", "대한민국 헌법재판소 결정례 전문"),
        ("data/agy-korean/cleaned/assembly_minutes.jsonl",      "대한민국 국회 회의록 아카이브"),
    ]

    total_d = total_c = total_t = 0
    for path, name in targets:
        if os.path.exists(path):
            d, c, t = measure_file(path, name)
            total_d += d
            total_c += c
            total_t += t

    print("|" + "-" * 32 + "|" + "-" * 13 + "|" + "-" * 16 + "|" + "-" * 26 + "|" + "-" * 11 + "|" + "-" * 8 + "|")
    total_cpt = total_c / max(1, total_t)
    print(f"| {'★ 합계 (Total)':<26} | {total_d:>9,}편 | {total_c:>13,}자 | {total_t:>13,} 토큰 ({total_t / 1e6:>7.2f}M) | {total_cpt:>5.2f} 자/토큰 |        |")


if __name__ == "__main__":
    main()
