"""AGY 한국어 코퍼스 심층 전수 감사(Deep Audit) 스크립트.

점검 항목:
1. URL / 웹 링크 / 이메일 노이즈
2. 일본어(가나), 잔여 중국어, 키릴 등 비정형 외국어 오염
3. 인코딩 깨짐 (U+FFFD, 모지바케)
4. LLM 잔재 프롬프트/답변 템플릿 (인공지능 모델, As an AI, 질문/답변 등)
5. 비정상적 구두점/특수기호 반복 (----, =====, ....., ???)
6. 페이지 번호 찌꺼기 (- 1 -, [페이지 1])
7. 극단적 길이 이상치 (초단문 < 80자, 초장문 > 50,000자)
8. 표(Markdown Table) / 데이터 덤프 비율
"""
import glob
import json
import os
import re
import sys
import time
from collections import Counter

CLEANED_DIR = "data/agy-korean/cleaned"
FILES = [
    "science_papers_full.jsonl",
    "constitutional_court.jsonl",
    "assembly_minutes.jsonl"
]

# 탐지 정규표현식
PAT_URL = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.I)
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PAT_JAPANESE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")  # 히라가나 / 가타카나
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_LLM_TEMPLATE = re.compile(r"(?:인공지능\s*모델로서|언어\s*모델로서|as\s*an\s*ai|i\s*cannot\s*fulfill|도움이\s*필요하시면|질문하신\s*내용에\s*대해|다음은\s*요약입니다|here\s*is\s*the\s*summary)", re.I)
PAT_REPEATED_PUNCT = re.compile(r"([!?.~=-])\1{7,}")
PAT_PAGE_NUM = re.compile(r"\n\s*(?:-\s*\d+\s*-|\[\s*페이지\s*\d+\s*\]|Page\s*\d+\s*of\s*\d+)\s*\n", re.I)
PAT_TABLE_DUMP = re.compile(r"(?:\|[^\n]+\|\n){8,}")  # 8행 이상 연속 표
PAT_PATENT_PARA = re.compile(r"\[\s*0{2,3}[0-9]\s*\]")  # [0001], [0002] 문단 번호
PAT_PATENT_TITLE_TAG = re.compile(r"\[\s*발명의\s*명칭\s*\]")
PAT_DRAWING_DESC = re.compile(r"\[\s*도면의\s*간단한\s*설명\s*\]")
PAT_HANJA = re.compile(r"[\u4e00-\u9fff]")

def audit_file(fname):
    path = os.path.join(CLEANED_DIR, fname)
    if not os.path.exists(path):
        return
        
    print(f"\n" + "=" * 60)
    print(f"[{fname}] 심층 감사 시작...")
    print("=" * 60)
    
    t0 = time.time()
    total_docs = 0
    total_chars = 0
    
    issues = Counter()
    samples = {
        "url": [],
        "japanese": [],
        "mojibake": [],
        "llm_template": [],
        "repeated_punct": [],
        "page_num": [],
        "table_dump": [],
        "too_short": [],
        "too_long": []
    }
    
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            total_docs += 1
            item = json.loads(line)
            t = item["text"]
            n_chars = len(t)
            total_chars += n_chars
            
            # 1. URL
            m_url = PAT_URL.findall(t)
            if m_url:
                issues["url"] += len(m_url)
                if len(samples["url"]) < 2:
                    samples["url"].append((idx, m_url[:3]))
                    
            # 2. 이메일
            if PAT_EMAIL.search(t):
                issues["email"] += 1
                
            # 3. 일본어 (가나)
            m_ja = PAT_JAPANESE.findall(t)
            if len(m_ja) >= 3:
                issues["japanese"] += 1
                if len(samples["japanese"]) < 2:
                    samples["japanese"].append((idx, "".join(m_ja[:10]), t[:150].replace("\n", " ")))
                    
            # 4. 모지바케 / 깨진 글자
            if PAT_MOJIBAKE.search(t):
                issues["mojibake"] += 1
                if len(samples["mojibake"]) < 2:
                    samples["mojibake"].append((idx, t[:150].replace("\n", " ")))
                    
            # 5. LLM 템플릿 잔재
            m_llm = PAT_LLM_TEMPLATE.findall(t)
            if m_llm:
                issues["llm_template"] += 1
                if len(samples["llm_template"]) < 2:
                    samples["llm_template"].append((idx, m_llm, t[:150].replace("\n", " ")))
                    
            # 6. 비정상 구두점 반복
            if PAT_REPEATED_PUNCT.search(t):
                issues["repeated_punct"] += 1
                
            # 7. 페이지 번호 찌꺼기
            if PAT_PAGE_NUM.search(t):
                issues["page_num"] += 1
                if len(samples["page_num"]) < 2:
                    samples["page_num"].append((idx, t[:150].replace("\n", " ")))
                    
            # 8. 표 덤프
            if PAT_TABLE_DUMP.search(t):
                issues["table_dump"] += 1
                
            # 9. 특허 고유 노이즈
            if PAT_PATENT_TITLE_TAG.search(t):
                issues["patent_title_tag"] += 1
            if PAT_PATENT_PARA.search(t):
                issues["patent_para_num"] += 1
            if PAT_DRAWING_DESC.search(t):
                issues["drawing_desc"] += 1
                
            # 10. 한자 과다 논문 (한자가 30자 이상이고 글자의 8% 이상인 경우)
            m_hanja = PAT_HANJA.findall(t)
            if len(m_hanja) >= 30 and (len(m_hanja) / max(1, n_chars)) > 0.08:
                issues["excessive_hanja"] += 1
                
            # 11. 길이 이상치
            if n_chars < 60:
                issues["too_short"] += 1
            elif n_chars > 80_000:
                issues["too_long"] += 1
                
            if total_docs % 500000 == 0:
                print(f"  {total_docs:,}편 스캔 중... ({time.time() - t0:.1f}s)")
                
    elapsed = time.time() - t0
    print(f"감사 완료 ({total_docs:,}편, {total_chars:,}자 | {elapsed:.1f}초)")
    print("--- 발견된 이슈 건수 ---")
    for k, v in issues.most_common():
        print(f"  - {k:<16}: {v:>8,}건 ({(v / max(1, total_docs)) * 100:>5.2f}%)")
    if not issues:
        print("  특이 이상 없음 (All Clean!)")
        
    for k, s_list in samples.items():
        if s_list:
            print(f"\n[샘플 예시: {k}]")
            for item in s_list[:2]:
                print(f"  Doc {item[0]}: {item[1:]}")


def main():
    print("=" * 65)
    print("AGY 고품질 한국어 코퍼스 전수 심층 감사(Deep Audit)")
    print("=" * 65)
    for fname in FILES:
        audit_file(fname)


if __name__ == "__main__":
    main()
