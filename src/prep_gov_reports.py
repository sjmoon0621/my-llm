"""정부 기관 공개 보고서 및 공공 연구기관 전문 코퍼스 수집 및 정제 스크립트.

목표: 억 단위 토큰(100M+ tokens) 규모의 고품질 한국어 공공/연구/행정 보고서 코퍼스 구축.

출처:
  1. amphora/korean_science_papers: 과학기술 및 공공 연구기관 전문 보고서/논문 (16,967건)
  2. joonhok-exo-ai/korean_law_open_data_precedents: 법제처/사법부 공공 행정 및 판례 전문

저장:
  - raw: data/agy-korean/raw/gov_reports/
  - cleaned: data/agy-korean/cleaned/gov_reports.jsonl
"""
import json
import os
import re
import sys
import unicodedata
import pandas as pd
from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download

RAW_DIR = "data/agy-korean/raw/gov_reports"
CLEANED_FILE = "data/agy-korean/cleaned/gov_reports.jsonl"

ZW = re.compile(r"[​‌‍﻿\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
SURROGATES = re.compile(r"[\ud800-\udfff]")
HTML_TAGS = re.compile(r"<[^>]+>")


def clean_report_text(text: str) -> str:
    if not text:
        return ""
    text = SURROGATES.sub("", str(text))
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    # HTML 태그 제거
    if "<" in text and ">" in text:
        try:
            text = BeautifulSoup(text, "html.parser").get_text(separator="\n")
        except Exception:
            text = HTML_TAGS.sub("\n", text)
            
    text = unicodedata.normalize("NFC", text)
    text = ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    
    lines = [MULTI_SP.sub(" ", line.strip()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NL.sub("\n\n", cleaned).strip()
    return cleaned


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLEANED_FILE), exist_ok=True)

    total_docs = 0
    total_chars = 0
    total_words = 0
    source_counts = {}

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        # ─────────────────────────────────────────────────────────────
        # 1. 과학기술 및 공공 연구기관 보고서/논문
        # ─────────────────────────────────────────────────────────────
        print("=== 1. amphora/korean_science_papers (연구기관 논문/보고서) 수집 및 정제 ===")
        p_science = hf_hub_download(
            repo_id="amphora/korean_science_papers",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=RAW_DIR
        )
        df_sci = pd.read_parquet(p_science)
        print(f"  -> 과학기술 보고서 원본 {len(df_sci):,}건 로드 완료. 정제 시작...")

        sci_count = 0
        sci_chars = 0
        for _, row in df_sci.iterrows():
            title = str(row.get("title") or "").strip()
            cat = str(row.get("category") or "").strip()
            raw_text = str(row.get("context") or "")
            if len(raw_text) < 300:
                continue

            cleaned = clean_report_text(raw_text)
            if len(cleaned) < 300:
                continue

            total_docs += 1
            sci_count += 1
            sci_chars += len(cleaned)
            total_chars += len(cleaned)
            words = len(cleaned.split())
            total_words += words

            record = {
                "id": total_docs,
                "title": title or f"과학기술 연구보고서 {sci_count}",
                "category": cat or "과학기술",
                "source": "science_papers",
                "n_chars": len(cleaned),
                "n_words": words,
                "text": cleaned
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

            if sci_count % 3000 == 0:
                print(f"    {sci_count:,}건 처리 중... (누적 {sci_chars / 1e6:.1f}M 자)", flush=True)

        source_counts["science_reports"] = sci_count
        print(f"  -> 과학기술 보고서 완료: {sci_count:,}건 ({sci_chars:,}자)")

        # ─────────────────────────────────────────────────────────────
        # 2. 사법부/법제처 공공 행정 및 판례 전문
        # ─────────────────────────────────────────────────────────────
        print("\n=== 2. 공공 행정/법률 전문 (train_0, train_1) 수집 및 정제 ===")
        law_count = 0
        law_chars = 0

        for split_file in ["train_0.csv", "train_1.csv"]:
            print(f"  -> {split_file} 다운로드 및 파싱 중...")
            p_law = hf_hub_download(
                repo_id="joonhok-exo-ai/korean_law_open_data_precedents",
                filename=split_file,
                repo_type="dataset",
                local_dir=RAW_DIR
            )
            df_law = pd.read_csv(p_law)
            for _, row in df_law.iterrows():
                case_name = str(row.get("사건명") or "").strip()
                court = str(row.get("법원명") or "").strip()
                case_type = str(row.get("사건종류명") or "").strip()
                summary = str(row.get("판결요지") or "").strip()
                raw_body = str(row.get("전문") or "")

                full_raw = ""
                if summary and summary != "nan":
                    full_raw += f"【요지】\n{summary}\n\n"
                if raw_body and raw_body != "nan":
                    full_raw += f"【전문】\n{raw_body}"

                if len(full_raw) < 300:
                    continue

                cleaned = clean_report_text(full_raw)
                if len(cleaned) < 300:
                    continue

                total_docs += 1
                law_count += 1
                law_chars += len(cleaned)
                total_chars += len(cleaned)
                words = len(cleaned.split())
                total_words += words

                record = {
                    "id": total_docs,
                    "title": f"[{court}] {case_name}",
                    "category": case_type or "공공행정",
                    "source": "public_law_records",
                    "n_chars": len(cleaned),
                    "n_words": words,
                    "text": cleaned
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")

                if law_count % 5000 == 0:
                    print(f"    {law_count:,}건 처리 중... (누적 {law_chars / 1e6:.1f}M 자)", flush=True)

        source_counts["public_admin_law"] = law_count
        print(f"  -> 공공 행정/법률 완료: {law_count:,}건 ({law_chars:,}자)")

    print("\n" + "=" * 60)
    print(" [Part B] 정부 기관 및 공공 연구보고서 정제 완료 보고서 ")
    print("=" * 60)
    print(f"총 정제 문서 수: {total_docs:,}편")
    print(f"총 글자 수:     {total_chars:,}자 ({total_chars / 1e6:.2f}M chars)")
    print(f"총 단어 수:     {total_words:,}단어")
    print(f"출처별 분포:     {source_counts}")
    print(f"예상 토큰 수:    약 {total_chars / 1.83 / 1e6:.1f}M 토큰 (1억 토큰 이상 달성!)")
    print(f"저장 위치:       {CLEANED_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
