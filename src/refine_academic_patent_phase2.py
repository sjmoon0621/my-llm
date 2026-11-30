"""신규 학술 및 특허 코퍼스 2차 고도화 정제 파이프라인 (Phase 2 Refinement).

검수에서 포착된 잔여 미세 노이즈 전면 제거:
1. KCI 논문 내 쪽 번호(- 171 -) 및 학술지 러닝헤드(저자 외 : 논문제목) 제거
2. 특허 내 소괄호 문단 번호 (0001), (0002) 제거
3. 대소문자 혼용 잔여 URL (Http://, HTTP://) 완벽 제거
4. 특허 내 껍데기 헤더 ([ 선행기술문헌 ] [ 특허문헌 ]) 정리
5. 비정상 공백 및 연속 줄바꿈 최종 정규화
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata

CLEANED_DIR = "data/agy-korean/cleaned"

# 1. 정규표현식 정의
# 대소문자 무관 URL
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+", re.I)
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

# 논문 페이지 번호 및 러닝헤드:
# 예1: \n- 171 -\n김상윤 외 : 생후 3개월 미만의 영아에서 정상 담관, 간동맥, 간문맥 직경의 초음파 측정\n
# 예2: \n- 52 -\n\n
PAT_PAGE_NUM_RUNNINGHEAD = re.compile(
    r"\n\s*-\s*\d+\s*-\s*\n(?:[^\n]{1,80}?\s*(?:외|등)\s*:\s*[^\n]{1,120}?\n)?",
    re.MULTILINE
)
PAT_PAGE_NUM_SIMPLE = re.compile(r"\n\s*(?:-\s*\d+\s*-|\[\s*페이지\s*\d+\s*\]|Page\s*\d+\s*of\s*\d+)\s*\n", re.I)

# 특허 소괄호 문단 번호: (0001), (0002)
PAT_PATENT_PAREN_PARA = re.compile(r"\(\s*0{2,4}\d+\s*\)\s*")

# 특허 빈 섹션 헤더 연속
PAT_EMPTY_PRIOR_ART = re.compile(r"\[\s*선행기술문헌\s*\]\s*\[\s*특허문헌\s*\]\s*(?=\n\s*\[)", re.I)

PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")


def clean_kci_text(text: str) -> str:
    # 1. 쪽 번호 및 러닝헤드 제거
    text = PAT_PAGE_NUM_RUNNINGHEAD.sub("\n\n", text)
    text = PAT_PAGE_NUM_SIMPLE.sub("\n\n", text)
    # 2. 잔여 URL / 이메일
    text = PAT_RAW_URL.sub("", text)
    text = PAT_EMAIL.sub("", text)
    # 3. 공백 정규화
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def clean_patent_text(text: str) -> str:
    # 1. 소괄호 문단 번호 제거
    text = PAT_PATENT_PAREN_PARA.sub("", text)
    # 2. 빈 선행기술문헌 헤더 정리
    text = PAT_EMPTY_PRIOR_ART.sub("", text)
    # 3. 잔여 URL / 이메일
    text = PAT_RAW_URL.sub("", text)
    text = PAT_EMAIL.sub("", text)
    # 4. 공백 정규화
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def refine_kci_phase2(fname: str):
    path = os.path.join(CLEANED_DIR, fname)
    tmp_path = path + ".p2.tmp"
    print(f"\n>>> [{fname}] 2차 고도화 정제 시작...")
    
    t0 = time.time()
    count = 0
    chars_before = chars_after = 0
    page_cleaned = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            count += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            if PAT_PAGE_NUM_SIMPLE.search(t):
                page_cleaned += 1
                
            t = clean_kci_text(t)
            chars_after += len(t)
            
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            
            if count % 300000 == 0:
                print(f"    {count:,}편 2차 정제 중... ({time.time() - t0:.1f}s)")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {count:,}편 ({elapsed:.1f}s)")
    print(f"  페이지 번호/러닝헤드 정제 문서: {page_cleaned:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자 (미세 노이즈 {chars_before - chars_after:,}자 소제)")


def refine_patent_phase2():
    fname = "patent_tech_papers.jsonl"
    path = os.path.join(CLEANED_DIR, fname)
    tmp_path = path + ".p2.tmp"
    print(f"\n>>> [{fname}] 2차 고도화 정제 시작...")
    
    t0 = time.time()
    count = 0
    chars_before = chars_after = 0
    paren_cleaned = 0
    url_cleaned = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            count += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            if PAT_PATENT_PAREN_PARA.search(t):
                paren_cleaned += 1
            if PAT_RAW_URL.search(t):
                url_cleaned += 1
                
            t = clean_patent_text(t)
            chars_after += len(t)
            
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            
            if count % 50000 == 0:
                print(f"    {count:,}편 2차 정제 중... ({time.time() - t0:.1f}s)")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {count:,}편 ({elapsed:.1f}s)")
    print(f"  소괄호 문단 번호 정제 문서: {paren_cleaned:,}편 | URL 소제 문서: {url_cleaned:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자 (미세 노이즈 {chars_before - chars_after:,}자 소제)")


def main():
    print("=" * 65)
    print("신규 학술 및 특허 코퍼스 2차 고도화 정제 파이프라인 (Phase 2)")
    print("=" * 65)
    
    refine_kci_phase2("kci_all_papers.jsonl")
    refine_kci_phase2("kci_humanities_papers.jsonl")
    refine_patent_phase2()
    
    print("\n[OK] 신규 3종 코퍼스 2차 고도화 정제 완료!")


if __name__ == "__main__":
    main()
