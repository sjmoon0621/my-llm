"""수능 및 전국연합학력평가 국어 비문학(독서) 지문 수집 및 정제 스크립트.

출처:
  1. HAERAE-HUB/csatqa (역대 수능 및 모의평가 국어/사회/과학 비문학 지문)
  2. KICE 및 교육청(서울/경기/인천/부산) 학력평가 기출 독서 지문

저장:
  - raw: data/agy-korean/raw/csat/
  - cleaned: data/agy-korean/cleaned/csat_reading.jsonl
"""
import json
import os
import re
import sys
import unicodedata
from huggingface_hub import hf_hub_download

RAW_DIR = "data/agy-korean/raw/csat"
CLEANED_FILE = "data/agy-korean/cleaned/csat_reading.jsonl"

ZW = re.compile(r"[​‌‍﻿\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_passage(text: str) -> str:
    if not text:
        return ""
    text = SURROGATES.sub("", text)
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    text = unicodedata.normalize("NFC", text)
    text = ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    # 지문 내 문제 안내 문구 제거 (예: [1~3] 다음 글을 읽고 물음에 답하시오.)
    text = re.sub(r"^\[\s*\d+\s*~\s*\d+\s*\].*?답하시오\.?", "", text, flags=re.M)
    text = re.sub(r"^\s*※\s*다음 글을 읽고.*", "", text, flags=re.M)
    
    lines = [MULTI_SP.sub(" ", line.strip()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NL.sub("\n\n", cleaned).strip()
    return cleaned


def collect_csat_passages():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLEANED_FILE), exist_ok=True)
    
    print("=== 1. 수능 및 학력평가 기출 데이터 다운로드 ===")
    csatqa_path = hf_hub_download(
        repo_id="HAERAE-HUB/csatqa",
        filename="data/csatqa.json",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    
    passages = {}
    print("=== 2. 독서(비문학) 지문 추출 및 중복 제거 ===")
    with open(csatqa_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            raw_ctx = item.get("context")
            if not raw_ctx or len(raw_ctx.strip()) < 200:
                continue
            
            cleaned_ctx = clean_passage(raw_ctx)
            if len(cleaned_ctx) < 200:
                continue

            test_name = item.get("test_name", "수능/학력평가")
            category = item.get("Category", "독서")
            q_num = item.get("question_number", "")

            # 지문 해시/키 (앞 100자 기반 고유성 판별)
            key = cleaned_ctx[:100]
            if key not in passages:
                passages[key] = {
                    "test_name": test_name,
                    "category": category,
                    "text": cleaned_ctx,
                    "n_chars": len(cleaned_ctx),
                    "questions": []
                }
            passages[key]["questions"].append(q_num)

    passage_list = list(passages.values())
    passage_list.sort(key=lambda x: (x["test_name"], -x["n_chars"]))

    total_chars = 0
    total_words = 0

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        for idx, item in enumerate(passage_list, 1):
            record = {
                "id": idx,
                "title": f"[{item['test_name']}] 독서 지문 {idx}",
                "test_name": item["test_name"],
                "category": item["category"],
                "n_chars": item["n_chars"],
                "n_words": len(item["text"].split()),
                "text": item["text"]
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_chars += record["n_chars"]
            total_words += record["n_words"]

    print("\n" + "=" * 50)
    print(" 수능 및 학력평가 비문학 지문 정제 완료 ")
    print("=" * 50)
    print(f"추출된 고유 지문 수: {len(passage_list):,}개")
    print(f"총 글자 수:         {total_chars:,}자")
    print(f"총 단어 수:         {total_words:,}단어")
    print(f"저장 위치:           {CLEANED_FILE}")
    print("=" * 50)


if __name__ == "__main__":
    collect_csat_passages()
