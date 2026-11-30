"""data/agy-korean/cleaned/novels.jsonl 의 corpus v6 (bpe_v6_32k) 기준 토큰 수 측정 스크립트."""
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE

TOK_PATH = "data/tokenizer/bpe_v6_32k.json"
DATA_PATH = "data/agy-korean/cleaned/novels.jsonl"

_tok = None


def init_worker():
    global _tok
    _tok = BPE.load(TOK_PATH)


def count_doc(line):
    item = json.loads(line)
    text = item["text"]
    ids = _tok.encode(text)
    # EOT 토큰 1개 포함 (문서 경계)
    return len(text), len(ids) + 1


def main():
    t0 = time.time()
    tok_info = BPE.load(TOK_PATH)
    vocab_size = len(tok_info.vocab)
    print(f"BPE Tokenizer: {TOK_PATH} (Vocab size: {vocab_size:,})")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"총 {len(lines):,}편 문서 로드 완료. 멀티프로세스 병렬 토크나이징 시작...")

    with Pool(processes=6, initializer=init_worker) as pool:
        results = pool.map(count_doc, lines, chunksize=20)

    total_chars = sum(r[0] for r in results)
    total_tokens = sum(r[1] for r in results)
    raw_tokens_without_eot = total_tokens - len(lines)
    cpt = total_chars / raw_tokens_without_eot
    tpc = raw_tokens_without_eot / total_chars

    elapsed = time.time() - t0
    print("\n" + "=" * 55)
    print(f" 말뭉치: data/agy-korean/cleaned/novels.jsonl")
    print(f" 토크나이저: bpe_v6_32k (어휘 크기: {vocab_size:,})")
    print("=" * 55)
    print(f"총 작품 수:               {len(lines):,}편")
    print(f"총 글자 수:               {total_chars:,}자")
    print(f"순수 본문 토큰 수:         {raw_tokens_without_eot:,} 토큰 ({raw_tokens_without_eot / 1e6:.3f}M 토큰)")
    print(f"문서 경계(EOT) 포함 토큰: {total_tokens:,} 토큰 ({total_tokens / 1e6:.3f}M 토큰)")
    print(f"자/토큰 (chars/token):    {cpt:.3f} 자/토큰")
    print(f"토큰/자 (tokens/char):    {tpc:.3f} 토큰/자")
    print(f"측정 소요 시간:            {elapsed:.2f}초")
    print("=" * 55)


if __name__ == "__main__":
    main()
