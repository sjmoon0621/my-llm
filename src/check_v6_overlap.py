"""기존 corpus v6 데이터와 신규 11종 코퍼스(agy-korean) 간의 전수 중복 검사 스크립트.

검사 항목:
1. Exact Match (본문 완전 일치): 공백 정규화 후 64-bit 해시 비교
2. Title Match (제목 완전 일치): 제목 필드 정규화 비교
3. Prefix Match (본문 서두 80자 일치): 본문 첫 문단 80자 해시 비교
"""
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

# 1. 대상 경로 정의
V6_SOURCES = [
    ("data/cleaned/books_v6/books.jsonl", "books_v6 (구매도서)"),
    ("data/cleaned/fineweb_edu_ko/fineweb_edu_ko.jsonl", "fineweb_edu_ko (웹텍스트)"),
    ("data/cleaned/namu_v6/namu.jsonl", "namu_v6 (나무위키)"),
    ("data/cleaned/wiki_v5/wiki_ko.jsonl", "wiki_v5 (위키백과 한국어)"),
    ("data/cleaned/aihub121/encyclopedia.jsonl", "aihub121 (백과사전)"),
    ("data/cleaned/papers/papers.jsonl", "papers (018 논문 요약)"),
    ("data/cleaned/youtube/youtube.jsonl", "youtube (유튜브 자막)"),
    ("data/cleaned/korean_qa/korean_qa.jsonl", "korean_qa (문답/국립국어원)"),
    ("data/cleaned/webtext_edu/webtext_edu.jsonl", "webtext_edu (교육 웹)"),
    ("data/cleaned/aihub121/gov_news.jsonl", "aihub121 (정부/지자체 소식)"),
]

AGY_CORPORA = [
    ("data/agy-korean/cleaned/csat_reading.jsonl", "1. 수능·학력평가 비문학"),
    ("data/agy-korean/cleaned/novels.jsonl", "2. 한국 근현대 소설"),
    ("data/agy-korean/cleaned/gov_reports.jsonl", "3. 정부·과학기술 연구보고서"),
    ("data/agy-korean/cleaned/policy_reports.jsonl", "4. 정책·입법 심층 보고서"),
    ("data/agy-korean/cleaned/sillok_history.jsonl", "5. 조선왕조실록 현대어 완역"),
    ("data/agy-korean/cleaned/academic_textbooks.jsonl", "6. 학술·교과서 심층 지식"),
    ("data/agy-korean/cleaned/law_precedents.jsonl", "7. 대한민국 법원 공식 판례"),
    ("data/agy-korean/cleaned/haerae_synthetic.jsonl", "8. HAERAE 학술·교육 종합"),
    ("data/agy-korean/cleaned/kci_all_papers.jsonl", "9. KCI 전 분야 학술 논문"),
    ("data/agy-korean/cleaned/kci_humanities_papers.jsonl", "10. KCI 인문사회 학술 논문"),
    ("data/agy-korean/cleaned/patent_tech_papers.jsonl", "11. 국가 특허·기술 명세서 전문"),
]

PAT_WS = re.compile(r"\s+")
PAT_HEADER = re.compile(r"^\[[^\]]+\][^\n]+\n(?:저자:[^\n]+\n)?(?:\n【[^】]+】\n)?")


def hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def norm_text(t: str) -> str:
    return PAT_WS.sub("", t)


def norm_title(t: str) -> str:
    if not t:
        return ""
    # 괄호, 특수기호, 공백 제거
    t = re.sub(r"[\s\(\)\[\]\{\}\<\>\"\'·\-_~]", "", t)
    return t.lower()


def extract_content_prefix(t: str) -> str:
    # 헤더([학술논문] ... 등)를 건너뛰고 순수 본문 서두 80자 추출
    t_clean = PAT_HEADER.sub("", t).strip()
    return norm_text(t_clean[:120])[:80]


def build_v6_index():
    print("=" * 70)
    print("1단계: 기존 corpus v6 색인(Index) 구축 시작...")
    print("=" * 70)
    
    t0 = time.time()
    exact_set = {}      # hash -> (src_tag, snippet)
    prefix_set = {}     # prefix_hash -> (src_tag, snippet)
    title_set = {}      # norm_title -> (src_tag, orig_title)
    
    total_docs = 0
    total_chars = 0
    
    for path, tag in V6_SOURCES:
        if not os.path.exists(path):
            print(f"  [경고] {path} 누락됨, 건너뜁니다.")
            continue
            
        t_src = time.time()
        docs = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                docs += 1
                total_docs += 1
                item = json.loads(line)
                t = item.get("text", "")
                title = item.get("title", "")
                total_chars += len(t)
                
                # 1. 완전 일치 해시 (최소 50자 이상인 경우)
                if len(t) >= 50:
                    h = hash64(norm_text(t))
                    if h not in exact_set:
                        exact_set[h] = (tag, t[:60].replace("\n", " "))
                        
                # 2. 서두 80자 해시 (최소 80자 이상)
                p = extract_content_prefix(t)
                if len(p) >= 60:
                    ph = hash64(p)
                    if ph not in prefix_set:
                        prefix_set[ph] = (tag, t[:60].replace("\n", " "))
                        
                # 3. 제목 (최소 4자 이상)
                nt = norm_title(title)
                if len(nt) >= 4 and nt not in title_set:
                    title_set[nt] = (tag, title)
                    
        print(f"  - {tag:<28}: {docs:>9,}편 색인 완료 ({time.time() - t_src:.1f}s)")
        
    elapsed = time.time() - t0
    print(f"\n[색인 완료] 총 {total_docs:,}편 ({total_chars:,}자 | {elapsed:.1f}초 소요)")
    print(f"  - 완전 일치 해시 맵: {len(exact_set):,}개")
    print(f"  - 본문 서두 80자 맵: {len(prefix_set):,}개")
    print(f"  - 제목 색인 맵     : {len(title_set):,}개")
    return exact_set, prefix_set, title_set


def check_corpus_overlap(exact_set, prefix_set, title_set):
    print("\n" + "=" * 70)
    print("2단계: 신규 11종 코퍼스 vs 기존 v6 전수 중복 검사 시작")
    print("=" * 70)
    
    results = []
    
    for path, tag in AGY_CORPORA:
        if not os.path.exists(path):
            print(f"  [경고] {path} 파일이 없습니다.")
            continue
            
        print(f"\n>>> [{tag}] 중복 스캔 중...")
        t0 = time.time()
        
        docs = 0
        exact_hits = 0
        prefix_hits = 0
        title_hits = 0
        
        exact_by_src = Counter()
        prefix_by_src = Counter()
        title_by_src = Counter()
        
        sample_exact = []
        sample_prefix = []
        sample_title = []
        
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                docs += 1
                item = json.loads(line)
                t = item.get("text", "")
                title = item.get("title", "")
                
                # 1. 완전 일치 검사
                if len(t) >= 50:
                    h = hash64(norm_text(t))
                    if h in exact_set:
                        exact_hits += 1
                        v6_tag, snip = exact_set[h]
                        exact_by_src[v6_tag] += 1
                        if len(sample_exact) < 2:
                            sample_exact.append((idx, v6_tag, title, snip))
                            
                # 2. 본문 서두 80자 일치 검사
                p = extract_content_prefix(t)
                if len(p) >= 60:
                    ph = hash64(p)
                    if ph in prefix_set:
                        prefix_hits += 1
                        v6_tag, snip = prefix_set[ph]
                        prefix_by_src[v6_tag] += 1
                        if len(sample_prefix) < 2:
                            sample_prefix.append((idx, v6_tag, title, snip))
                            
                # 3. 제목 일치 검사
                nt = norm_title(title)
                if len(nt) >= 4 and nt in title_set:
                    title_hits += 1
                    v6_tag, orig_title = title_set[nt]
                    title_by_src[v6_tag] += 1
                    if len(sample_title) < 2:
                        sample_title.append((idx, v6_tag, title, orig_title))
                        
                if docs % 500000 == 0:
                    print(f"    {docs:,}편 대조 완료... ({time.time() - t0:.1f}s)")
                    
        elapsed = time.time() - t0
        exact_pct = (exact_hits / max(1, docs)) * 100
        prefix_pct = (prefix_hits / max(1, docs)) * 100
        title_pct = (title_hits / max(1, docs)) * 100
        
        print(f"  검사 완료 ({docs:,}편 | {elapsed:.1f}초)")
        print(f"  - 완전 일치(Exact Match)   : {exact_hits:>6,}건 ({exact_pct:>5.2f}%)")
        if exact_hits > 0:
            for s_tag, cnt in exact_by_src.most_common():
                print(f"      ㄴ vs {s_tag}: {cnt:,}건")
        print(f"  - 서두 80자(Prefix Match)  : {prefix_hits:>6,}건 ({prefix_pct:>5.2f}%)")
        if prefix_hits > 0:
            for s_tag, cnt in prefix_by_src.most_common():
                print(f"      ㄴ vs {s_tag}: {cnt:,}건")
        print(f"  - 제목 일치(Title Match)   : {title_hits:>6,}건 ({title_pct:>5.2f}%)")
        if title_hits > 0:
            for s_tag, cnt in title_by_src.most_common():
                print(f"      ㄴ vs {s_tag}: {cnt:,}건")
                
        results.append({
            "tag": tag,
            "docs": docs,
            "exact_hits": exact_hits,
            "exact_pct": exact_pct,
            "exact_by_src": exact_by_src,
            "prefix_hits": prefix_hits,
            "prefix_pct": prefix_pct,
            "prefix_by_src": prefix_by_src,
            "title_hits": title_hits,
            "title_pct": title_pct,
            "title_by_src": title_by_src,
            "samples": {
                "exact": sample_exact,
                "prefix": sample_prefix,
                "title": sample_title,
            }
        })
        
    return results


def print_summary(results):
    print("\n" + "=" * 80)
    print("★ [종합 요약] 신규 11종 코퍼스 vs 기존 corpus v6 중복 검사 결과")
    print("=" * 80)
    print(f"| {'말뭉치 구분':<26} | {'문서 수':>9} | {'완전 일치 (Exact)':>16} | {'서두 80자 (Prefix)':>17} | {'제목 일치 (Title)':>17} |")
    print(f"|:{'-'*26}-|-{'-'*9}:|-{'-'*16}:|-{'-'*17}:|-{'-'*17}:|")
    
    total_docs = 0
    total_exact = 0
    total_prefix = 0
    total_title = 0
    
    for r in results:
        total_docs += r["docs"]
        total_exact += r["exact_hits"]
        total_prefix += r["prefix_hits"]
        total_title += r["title_hits"]
        print(f"| {r['tag']:<26} | {r['docs']:>9,}편 | {r['exact_hits']:>7,}건 ({r['exact_pct']:>5.2f}%) | {r['prefix_hits']:>8,}건 ({r['prefix_pct']:>5.2f}%) | {r['title_hits']:>8,}건 ({r['title_pct']:>5.2f}%) |")
        
    print(f"|{'-'*28}|{'-'*11}|{'-'*18}|{'-'*19}|{'-'*19}|")
    tot_exact_pct = (total_exact / max(1, total_docs)) * 100
    tot_prefix_pct = (total_prefix / max(1, total_docs)) * 100
    tot_title_pct = (total_title / max(1, total_docs)) * 100
    print(f"| {'★ 합계 (Total)':<26} | {total_docs:>9,}편 | {total_exact:>7,}건 ({tot_exact_pct:>5.2f}%) | {total_prefix:>8,}건 ({tot_prefix_pct:>5.2f}%) | {total_title:>8,}건 ({tot_title_pct:>5.2f}%) |")
    print("=" * 80)


def main():
    exact_set, prefix_set, title_set = build_v6_index()
    results = check_corpus_overlap(exact_set, prefix_set, title_set)
    print_summary(results)


if __name__ == "__main__":
    main()
