"""수능 및 전국연합학력평가(고1·고2·고3) 국어 비문학(독서) 지문 수집 및 정제 스크립트.

출처:
  1. HAERAE-HUB/csatqa: 역대 수능 및 모의평가 국어/사회/과학 비문학 지문
  2. Poppo/KoGEM: 전국연합학력평가(NUAT HS1, HS2, HS3 - 고1·고2·고3) 및 수능 기출 지문

저장:
  - raw: data/agy-korean/raw/csat/
  - cleaned: data/agy-korean/cleaned/csat_reading.jsonl
"""
import json
import os
import re
import unicodedata
import pandas as pd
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
    
    # 문제 안내 문구 제거 (예: [1~3] 다음 글을 읽고 물음에 답하시오.)
    text = re.sub(r"^\[\s*\d+\s*~\s*\d+\s*\].*?답하시오\.?", "", text, flags=re.M)
    text = re.sub(r"^\s*※\s*다음 글을 읽고.*", "", text, flags=re.M)
    text = re.sub(r"^\s*<보기>\s*$", "", text, flags=re.M)
    
    lines = [MULTI_SP.sub(" ", line.strip()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NL.sub("\n\n", cleaned).strip()
    return cleaned


def normalize_snippet(text: str) -> str:
    """중복 감지용 핵심 문장 정규화."""
    clean = re.sub(r"[^\w가-힣0-9]", "", text[:120])
    return clean


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLEANED_FILE), exist_ok=True)
    passages = {}

    print("=== 1. HAERAE-HUB/csatqa (수능/모평) 수집 중 ===")
    p_csatqa = hf_hub_download(
        repo_id="HAERAE-HUB/csatqa",
        filename="data/csatqa.json",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    with open(p_csatqa, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            raw_ctx = item.get("context")
            if not raw_ctx or len(raw_ctx.strip()) < 180:
                continue
            cleaned = clean_passage(raw_ctx)
            if len(cleaned) < 180:
                continue
            key = normalize_snippet(cleaned)
            if key not in passages:
                passages[key] = {
                    "source": "CSAT_QA",
                    "test_name": item.get("test_name", "수능/모의평가"),
                    "category": item.get("Category") or "독서",
                    "text": cleaned,
                    "n_chars": len(cleaned)
                }

    print(f"  -> csatqa 수집 완료: 고유 {len(passages)}개 지문")

    print("\n=== 2. Poppo/KoGEM (고1·고2·고3 전국연합학력평가 및 수능) 수집 중 ===")
    p_kogem = hf_hub_download(
        repo_id="Poppo/KoGEM",
        filename="dataset/KoGEM_benchmark.parquet",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    df_kogem = pd.read_parquet(p_kogem)
    
    src_map = {
        "NUAT(HS1)": "고1 전국연합학력평가",
        "NUAT(HS2)": "고2 전국연합학력평가",
        "NUAT(HS3)": "고3 전국연합학력평가",
        "CSAT": "대학수학능력시험",
        "LCSE(G7)": "지방직 7급 국어",
        "NCSE(G7)": "국가직 7급 국어",
        "LCSE(G9)": "지방직 9급 국어",
        "NCSE(G9)": "국가직 9급 국어",
        "HSQE": "고졸 검정고시 국어"
    }

    added_kogem = 0
    for _, row in df_kogem.iterrows():
        raw_p = str(row.get("passage") or "")
        if len(raw_p.strip()) < 150:
            continue
        cleaned = clean_passage(raw_p)
        if len(cleaned) < 150:
            continue
        key = normalize_snippet(cleaned)
        if key not in passages:
            src_tag = row.get("data_src", "학력평가")
            passages[key] = {
                "source": "KoGEM",
                "test_name": src_map.get(src_tag, src_tag),
                "category": row.get("level_1", "독서/문법"),
                "text": cleaned,
                "n_chars": len(cleaned)
            }
            added_kogem += 1

    print(f"  -> KoGEM 신규 지문 {added_kogem}개 추가 완료")

    # 결과 정렬 및 저장
    passage_list = list(passages.values())
    passage_list.sort(key=lambda x: (x["test_name"], -x["n_chars"]))

    total_chars = 0
    total_words = 0
    test_counts = {}

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        for idx, item in enumerate(passage_list, 1):
            record = {
                "id": idx,
                "title": f"[{item['test_name']}] 비문학 독서 지문 {idx}",
                "test_name": item["test_name"],
                "category": item["category"],
                "source": item["source"],
                "n_chars": item["n_chars"],
                "n_words": len(item["text"].split()),
                "text": item["text"]
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_chars += record["n_chars"]
            total_words += record["n_words"]
            test_counts[item["test_name"]] = test_counts.get(item["test_name"], 0) + 1

    print("\n" + "=" * 55)
    print(" [Part A] 수능 및 전국연합학력평가 비문학 지문 정제 완료 ")
    print("=" * 55)
    print(f"총 고유 독서 지문 수: {len(passage_list):,}개")
    print(f"총 글자 수:          {total_chars:,}자")
    print(f"총 단어 수:          {total_words:,}단어")
    print("시험별 분포:")
    for tname, cnt in sorted(test_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  - {tname}: {cnt}개 지문")
    print(f"산출물:              {CLEANED_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
