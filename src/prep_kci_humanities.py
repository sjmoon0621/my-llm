"""KCI 20년치 인문사회통합 학술 논문 데이터셋 정제 파이프라인 (중복 배제).

출처: ddokbaro/PublicData (KCI_인문사회통합_2004-2024.csv, 3.28 GB)
출력: data/agy-korean/cleaned/kci_humanities_papers.jsonl
중복 제거: kci_all_papers.jsonl에 이미 수집된 논문ID는 자동 스킵
"""
import csv
import glob
import json
import os
import re
import sys
import time
import unicodedata
from huggingface_hub import hf_hub_download

REPO_ID = "ddokbaro/PublicData"
FILENAME = "KCI_인문사회통합_2004-2024.csv"
OUT_PATH = "data/agy-korean/cleaned/kci_humanities_papers.jsonl"
KCI_ALL_PATH = "data/agy-korean/cleaned/kci_all_papers.jsonl"
TEMP_DIR = "data/agy-korean/raw/kci_hum_temp"

HANGUL = re.compile(r"[가-힣]")
HANJA_PAREN = re.compile(r"([가-힣]+)\((?:[\u4e00-\u9fff·\s,]+)\)")
PAT_JAPANESE_DOT = re.compile(r"\u30fb")
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+")
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = PAT_JAPANESE_DOT.sub("·", text)
    text = PAT_MOJIBAKE.sub("", text)
    text = HANJA_PAREN.sub(r"\1", text)
    text = PAT_RAW_URL.sub("", text)
    text = PAT_EMAIL.sub("", text)
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def load_seen_ids():
    seen = set()
    if os.path.exists(KCI_ALL_PATH):
        print(f"기존 KCI 수집본에서 기등록 논문 ID 로딩 중...")
        with open(KCI_ALL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                orig_id = item.get("id", "").replace("kci_all_", "")
                if orig_id:
                    seen.add(orig_id)
        print(f"  기존 논문 ID {len(seen):,}개 확인 (중복 자동 배제)")
    return seen


def main():
    t0 = time.time()
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    
    seen_ids = load_seen_ids()
    
    print(f"\n=== KCI 인문사회통합 20년치 논문 정제 시작 ===")
    print(f"다운로드 중: {FILENAME} ({REPO_ID})...")
    
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        local_dir=TEMP_DIR
    )
    raw_size_mb = os.path.getsize(local_path) / (1024 * 1024)
    print(f"다운로드 완료 ({raw_size_mb:.1f} MB, {time.time() - t0:.1f}s). CSV 파싱 및 정제 시작...")
    
    t_parse = time.time()
    total_in = 0
    total_out = 0
    skipped_dup = 0
    total_chars = 0
    
    # CSV 파싱 (대용량 필드 처리)
    csv.field_size_limit(sys.maxsize)
    
    with open(local_path, "r", encoding="utf-8-sig", errors="ignore") as fin, open(OUT_PATH, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        for row in reader:
            total_in += 1
            paper_id = row.get("논문ID", "").strip()
            
            # 기존 KCI 데이터와 중복 배제
            if paper_id and paper_id in seen_ids:
                skipped_dup += 1
                continue
                
            title = clean_text(row.get("논문제목", "") or row.get("논문영어제목", ""))
            abstract = clean_text(row.get("초록", ""))
            
            if len(HANGUL.findall(abstract)) < 60:
                continue
                
            journal = clean_text(row.get("학술지명", ""))
            publisher = clean_text(row.get("발행기관명", ""))
            pub_year = clean_text(row.get("발행년도", ""))
            category = clean_text(row.get("주제분야", "") or row.get("분류", ""))
            author = clean_text(row.get("주저자명", ""))
            keywords = clean_text(row.get("키워드", ""))
            
            # 구조화
            sections = []
            header_parts = [f"[인문사회 학술논문] {title}"]
            sub_header = []
            if journal: sub_header.append(journal)
            if pub_year: sub_header.append(f"{pub_year}년")
            if publisher: sub_header.append(publisher)
            if category: sub_header.append(category)
            if sub_header:
                header_parts.append(f"({', '.join(sub_header)})")
            sections.append(" ".join(header_parts))
            
            meta_parts = []
            if author: meta_parts.append(f"저자: {author}")
            if keywords: meta_parts.append(f"주제어: {keywords}")
            if meta_parts:
                sections.append("\n".join(meta_parts))
                
            sections.append(f"【연구 초록 및 본문 요약】\n{abstract}")
            full_text = "\n\n".join(sections).strip()
            
            doc = {
                "id": f"kci_hum_{paper_id}" if paper_id else f"kci_hum_{total_out:08d}",
                "title": title[:100],
                "category": f"academic_{category}" if category else "academic_humanities",
                "source": "kci_humanities_2004_2024",
                "journal": journal,
                "year": pub_year,
                "n_chars": len(full_text),
                "n_words": len(full_text.split()),
                "text": full_text
            }
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            total_out += 1
            total_chars += len(full_text)
            seen_ids.add(paper_id)
            
            if total_in % 200000 == 0:
                print(f"  {total_in:,}행 검토 중... (선별: {total_out:,}편, 중복제외: {skipped_dup:,}편, {total_chars / 1e8:.2f}억 자 | {time.time() - t_parse:.1f}s)")
                
    # 원본 파일 정리
    if os.path.exists(local_path):
        os.remove(local_path)
    if os.path.exists(TEMP_DIR):
        try:
            os.rmdir(TEMP_DIR)
        except OSError:
            pass
            
    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print(f"KCI 인문사회통합 논문 정제 완료!")
    print(f"출력 파일: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024*1024):.1f} MB)")
    print(f"총 검토: {total_in:,}행 -> 신규 선별: {total_out:,}편 (중복제외: {skipped_dup:,}편, {total_chars / 1e8:.2f}억 자)")
    print(f"총 소요 시간: {elapsed / 60:.1f}분")


if __name__ == "__main__":
    main()
