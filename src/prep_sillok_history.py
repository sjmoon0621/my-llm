"""2단계: 국사편찬위원회 조선왕조실록 공식 현대어 번역본 수집 및 정제.

출처:
  - blubarrybagel/FRAG_sillok_dataset (sillok_korean.txt)
  - 조선왕조 500년 실록 기사별 공식 현대어 완역 텍스트

저장:
  - raw: data/agy-korean/raw/sillok/
  - cleaned: data/agy-korean/cleaned/sillok_history.jsonl
"""
import json
import os
import re
import unicodedata
from huggingface_hub import hf_hub_download

RAW_DIR = "data/agy-korean/raw/sillok"
CLEANED_FILE = "data/agy-korean/cleaned/sillok_history.jsonl"

ZW = re.compile(r"[​‌‍﻿\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
SURROGATES = re.compile(r"[\ud800-\udfff]")
ARTICLE_HEADER = re.compile(r"^\*\*(.+실록\s+\d+권.+기사)\*\*", re.M)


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

    print("=== [2단계] 조선왕조실록 현대어 번역본 정제 시작 ===")
    p_sillok = hf_hub_download(
        repo_id="blubarrybagel/FRAG_sillok_dataset",
        filename="dataset/sillok/sillok_korean.txt",
        repo_type="dataset",
        local_dir=RAW_DIR
    )
    print(f"  -> 실록 한글 파일 로드: {p_sillok}")

    with open(p_sillok, "r", encoding="utf-8") as f:
        content = f.read()

    print(f"  -> 전체 텍스트 길이: {len(content):,}자. 기사 단위 분할 시작...")

    # 기사 헤더 기준으로 분할
    splits = ARTICLE_HEADER.split(content)
    
    total_docs = 0
    total_chars = 0
    total_words = 0

    with open(CLEANED_FILE, "w", encoding="utf-8") as out:
        # splits[0]은 첫 헤더 전 텍스트 (서문 등)
        if len(splits) > 0 and len(splits[0].strip()) > 100:
            cleaned = clean_text(splits[0])
            if len(cleaned) >= 100:
                total_docs += 1
                total_chars += len(cleaned)
                total_words += len(cleaned.split())
                out.write(json.dumps({
                    "id": total_docs,
                    "title": "조선왕조실록 서문",
                    "category": "역사기록물",
                    "source": "sillok_history",
                    "n_chars": len(cleaned),
                    "n_words": len(cleaned.split()),
                    "text": cleaned
                }, ensure_ascii=False) + "\n")

        # splits는 [pre, header1, body1, header2, body2, ...]
        for i in range(1, len(splits), 2):
            header = splits[i].strip()
            body = splits[i+1].strip() if i+1 < len(splits) else ""
            if len(body) < 100:
                continue

            cleaned = clean_text(body)
            if len(cleaned) < 100:
                continue

            total_docs += 1
            chars = len(cleaned)
            words = len(cleaned.split())
            total_chars += chars
            total_words += words

            record = {
                "id": total_docs,
                "title": header,
                "category": "역사기록물",
                "source": "sillok_history",
                "n_chars": chars,
                "n_words": words,
                "text": cleaned
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

            if total_docs % 10000 == 0:
                print(f"    {total_docs:,}개 기사 처리 중... (누적 {total_chars / 1e6:.1f}M 자)", flush=True)

    print("\n" + "=" * 55)
    print(" [2단계 완료] 조선왕조실록 현대어 번역본 정제 결과 ")
    print("=" * 55)
    print(f"총 기사 수:   {total_docs:,}편")
    print(f"총 글자 수:   {total_chars:,}자 ({total_chars / 1e6:.1f}M 자)")
    print(f"총 단어 수:   {total_words:,}단어")
    print(f"예상 토큰 수: 약 {total_chars / 1.83 / 1e6:.1f}M 토큰")
    print(f"저장 위치:    {CLEANED_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
