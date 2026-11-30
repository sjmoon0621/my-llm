"""수집된 agy-korean 코퍼스 전체(수능 비문학, 정부 보고서, 소설)의 bpe_v6_32k 기준 토큰 실측."""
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
    print(f"| {name:<26} | {total_docs:>9,}편 | {chars:>13,}자 | {tokens:>13,} 토큰 ({tokens / 1e6:>6.2f}M) | {cpt:>5.2f} 자/토큰 | {elapsed:>5.1f}s |")
    return total_docs, chars, tokens


def main():
    print("BPE Tokenizer (bpe_v6_32k) 로딩 및 측정 시작...")
    tok_info = BPE.load(TOK_PATH)
    print(f"어휘 크기: {len(tok_info.vocab):,}개\n")

    print("| 말뭉치 구분                  |    문서 수  |       글자 수  |            토큰 수 (M) | 압축 효율 |  시간  |")
    print("|:-----------------------------|------------:|---------------:|------------------------:|----------:|-------:|")

    datasets = [
        ("data/agy-korean/cleaned/csat_reading.jsonl",           "1. 수능·학력평가 비문학"),
        ("data/agy-korean/cleaned/novels.jsonl",                 "2. 한국 근현대 소설"),
        ("data/agy-korean/cleaned/gov_reports.jsonl",             "3. 정부·과학기술 연구보고서"),
        ("data/agy-korean/cleaned/policy_reports.jsonl",          "4. 정책·입법 심층 보고서"),
        ("data/agy-korean/cleaned/sillok_history.jsonl",          "5. 조선왕조실록 현대어 완역"),
        ("data/agy-korean/cleaned/academic_textbooks.jsonl",      "6. 학술·교과서 심층 지식"),
        ("data/agy-korean/cleaned/law_precedents.jsonl",          "7. 대한민국 법원 공식 판례"),
        ("data/agy-korean/cleaned/haerae_synthetic.jsonl",        "8. HAERAE 학술·교육 종합"),
        ("data/agy-korean/cleaned/kci_all_papers.jsonl",          "9. KCI 전 분야 학술 논문"),
        ("data/agy-korean/cleaned/kci_humanities_papers.jsonl",   "10. KCI 인문사회 학술 논문"),
        ("data/agy-korean/cleaned/patent_tech_papers.jsonl",      "11. 국가 특허·기술 명세서 전문"),
    ]

    total_d = total_c = total_t = 0
    for path, name in datasets:
        if os.path.exists(path):
            d, c, t = measure_file(path, name)
            total_d += d
            total_c += c
            total_t += t

    print("|" + "-" * 32 + "|" + "-" * 13 + "|" + "-" * 16 + "|" + "-" * 25 + "|" + "-" * 11 + "|" + "-" * 8 + "|")
    total_cpt = total_c / max(1, total_t)
    print(f"| {'★ 합계 (Total)':<26} | {total_d:>9,}편 | {total_c:>13,}자 | {total_t:>13,} 토큰 ({total_t / 1e6:>6.2f}M) | {total_cpt:>5.2f} 자/토큰 |        |")


if __name__ == "__main__":
    main()
