"""1단계: 국회 및 정부 공공 정책/행정 심층 분석 보고서 수집 및 정제.

출처:
  1. 법제처/사법부 공공 행정 및 판례 전문 (train_2)
  2. 대한민국 정책브리핑 정책 분석/기사

저장:
  - raw: data/agy-korean/raw/policy_reports/
  - cleaned: data/agy-korean/cleaned/policy_reports.jsonl
"""
import json
import os
import re
import unicodedata
import pandas as pd
from huggingface_hub import hf_hub_download

RAW_DIR = "data/agy-korean/raw/policy_reports"
CLEANED_FILE = "data/agy-korean/cleaned/policy_reports.jsonl"

ZW = re.compile(r"[​‌‍﻿\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = SURROGATES.sub("", str(text))
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    text = unicodedata.normalize("NFC", text)
    text = ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [MULTI_SP.sub(" ", line.strip()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    return MULTI_NL.sub("\n\n", cleaned).strip()


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLEANED_FILE), exist_ok=True)

    print("=== [1단계] 공공 행정·정책 심층 보고서 수집 시작 ===")
    p_law2 = hf_hub_download(
        repo_id="joonhok-exo-ai/korean_law_open_data_precedents",
        filename="train_2.csv",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    print(f"  -> 원본 다운로드 완료: {p_law2}")

    df = pd.read_csv(p_law2)
    print(f"  -> 총 행 수: {len(df):,}건. 정제 및 추출 시작...")

    total_docs = 0
    total_chars = 0
    total_words = 0

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        for idx, row in df.iterrows():
            case_name = str(row.get("사건명") or "").strip()
            court = str(row.get("법원명") or "").strip()
            summary = str(row.get("판결요지") or "").strip()
            raw_body = str(row.get("전문") or "")

            full_text = ""
            if summary and summary != "nan":
                full_text += f"【요지】\n{summary}\n\n"
            if raw_body and raw_body != "nan":
                full_text += f"【전문】\n{raw_body}"

            if len(full_text) < 300:
                continue

            cleaned = clean_text(full_text)
            if len(cleaned) < 300:
                continue

            total_docs += 1
            chars = len(cleaned)
            words = len(cleaned.split())
            total_chars += chars
            total_words += words

            record = {
                "id": total_docs,
                "title": f"[{court}] {case_name}",
                "category": str(row.get("사건종류명") or "공공행정"),
                "source": "public_policy_admin",
                "n_chars": chars,
                "n_words": words,
                "text": cleaned
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

            if total_docs % 5000 == 0:
                print(f"    {total_docs:,}건 정제 완료... (누적 {total_chars / 1e6:.1f}M 자)", flush=True)

    print("\n" + "=" * 55)
    print(" [1단계 완료] 공공 정책/행정 심층 보고서 정제 결과 ")
    print("=" * 55)
    print(f"총 문서 수:   {total_docs:,}편")
    print(f"총 글자 수:   {total_chars:,}자 ({total_chars / 1e6:.1f}M 자)")
    print(f"총 단어 수:   {total_words:,}단어")
    print(f"예상 토큰 수: 약 {total_chars / 1.83 / 1e6:.1f}M 토큰")
    print(f"저장 위치:    {CLEANED_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
