"""3단계: 학술 및 교과서형 심층 지식 코퍼스 수집 및 정제.

출처:
  - KORMo-Team/Cosmopedia-ko-synth (shard 0)
  - Cosmopedia 방법론 기반 철학·수학·과학·사회·역사·컴퓨터과학 교과서형 한국어 지식 문서

저장:
  - raw: data/agy-korean/raw/academic_textbooks/
  - cleaned: data/agy-korean/cleaned/academic_textbooks.jsonl
"""
import json
import os
import re
import unicodedata
import pyarrow.ipc as ipc
from huggingface_hub import hf_hub_download

RAW_DIR = "data/agy-korean/raw/academic_textbooks"
CLEANED_FILE = "data/agy-korean/cleaned/academic_textbooks.jsonl"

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

    print("=== [3단계] 학술 및 교과서형 심층 코퍼스 정제 시작 ===")
    p_arrow = hf_hub_download(
        repo_id="KORMo-Team/Cosmopedia-ko-synth",
        filename="data-00000-of-00017.arrow",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    print(f"  -> 화살표(Arrow) 파일 로드: {p_arrow}")

    total_docs = 0
    total_chars = 0
    total_words = 0

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        with ipc.open_stream(p_arrow) as reader:
            for batch_idx, batch in enumerate(reader):
                texts = batch.column("text").to_pylist()
                for raw_text in texts:
                    if not raw_text or len(raw_text) < 250:
                        continue

                    cleaned = clean_text(raw_text)
                    if len(cleaned) < 250:
                        continue

                    total_docs += 1
                    chars = len(cleaned)
                    words = len(cleaned.split())
                    total_chars += chars
                    total_words += words

                    record = {
                        "id": total_docs,
                        "title": f"학술 교과서 문서 {total_docs}",
                        "category": "학술교과서",
                        "source": "cosmopedia_ko_synth",
                        "n_chars": chars,
                        "n_words": words,
                        "text": cleaned
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if total_docs % 50000 == 0:
                        print(f"    {total_docs:,}편 정제 완료... (누적 {total_chars / 1e6:.1f}M 자 / 약 {total_chars / 1.83 / 1e6:.1f}M 토큰)", flush=True)

    print("\n" + "=" * 55)
    print(" [3단계 완료] 학술 및 교과서형 코퍼스 정제 결과 ")
    print("=" * 55)
    print(f"총 문서 수:   {total_docs:,}편")
    print(f"총 글자 수:   {total_chars:,}자 ({total_chars / 1e6:.1f}M 자)")
    print(f"총 단어 수:   {total_words:,}단어")
    print(f"예상 토큰 수: 약 {total_chars / 1.83 / 1e6:.1f}M 토큰")
    print(f"저장 위치:    {CLEANED_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
