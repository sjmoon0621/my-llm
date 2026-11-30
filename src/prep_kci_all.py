"""KCI 전 분야 학술 논문 데이터셋 정제 파이프라인.

출처: ddokbaro/KCI_data (kci_articles_20260124.jsonl, 4.33 GB)
출력: data/agy-korean/cleaned/kci_all_papers.jsonl
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata
from huggingface_hub import hf_hub_download

REPO_ID = "ddokbaro/KCI_data"
FILENAME = "kci_articles_20260124.jsonl"
OUT_PATH = "data/agy-korean/cleaned/kci_all_papers.jsonl"
TEMP_DIR = "data/agy-korean/raw/kci_temp"

# 정제용 정규표현식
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


def format_doc(obj, idx):
    title = clean_text(obj.get("title_ko") or obj.get("title_en") or "")
    abstract = clean_text(obj.get("abstract_ko") or "")
    
    # 한국어 초록 글자 수가 80자 미만이면 제외
    if len(HANGUL.findall(abstract)) < 60:
        return None
        
    journal_info = obj.get("journal") or {}
    journal_name = journal_info.get("journal_name", "")
    pub_year = journal_info.get("pub_year", "")
    publisher = journal_info.get("publisher", "")
    
    authors = obj.get("authors") or []
    if isinstance(authors, list):
        authors_str = ", ".join(str(a) for a in authors[:5])
    else:
        authors_str = str(authors)
    authors_str = clean_text(authors_str)
    
    keywords = obj.get("keywords") or []
    if isinstance(keywords, list):
        keywords_str = ", ".join(str(k) for k in keywords[:10])
    else:
        keywords_str = str(keywords)
    keywords_str = clean_text(keywords_str)
    
    # 구조화된 학술 논문 본문 생성
    sections = []
    header_parts = [f"[학술논문] {title}"]
    sub_header = []
    if journal_name: sub_header.append(journal_name)
    if pub_year: sub_header.append(f"{pub_year}년")
    if publisher: sub_header.append(publisher)
    if sub_header:
        header_parts.append(f"({', '.join(sub_header)})")
    sections.append(" ".join(header_parts))
    
    meta_parts = []
    if authors_str and authors_str != "None":
        meta_parts.append(f"저자: {authors_str}")
    if keywords_str and keywords_str != "None":
        meta_parts.append(f"주제어: {keywords_str}")
    if meta_parts:
        sections.append("\n".join(meta_parts))
        
    sections.append(f"【연구 초록 및 본문 요약】\n{abstract}")
    full_text = "\n\n".join(sections).strip()
    
    return {
        "id": f"kci_all_{obj.get('id', idx):08d}" if isinstance(obj.get('id'), int) else f"kci_all_{idx:08d}",
        "title": title[:100],
        "category": "academic_paper",
        "source": "kci_all",
        "journal": journal_name,
        "year": pub_year,
        "n_chars": len(full_text),
        "n_words": len(full_text.split()),
        "text": full_text
    }


def main():
    t0 = time.time()
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    
    print(f"=== KCI 전 분야 학술 논문 데이터셋 정제 시작 ===")
    print(f"다운로드 중: {FILENAME} ({REPO_ID})...")
    
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        local_dir=TEMP_DIR
    )
    raw_size_mb = os.path.getsize(local_path) / (1024 * 1024)
    print(f"다운로드 완료 ({raw_size_mb:.1f} MB, {time.time() - t0:.1f}s). 파싱 및 정제 시작...")
    
    t_parse = time.time()
    total_in = 0
    total_out = 0
    total_chars = 0
    
    with open(local_path, "r", encoding="utf-8") as fin, open(OUT_PATH, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            total_in += 1
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
                
            doc = format_doc(obj, total_out)
            if doc is None:
                continue
                
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            total_out += 1
            total_chars += doc["n_chars"]
            
            if total_in % 200000 == 0:
                print(f"  {total_in:,}편 검토 중... (선별: {total_out:,}편, {total_chars / 1e8:.2f}억 자 | {time.time() - t_parse:.1f}s)")
                
    # 디스크 절약을 위해 4.33GB 원본 즉시 삭제
    if os.path.exists(local_path):
        os.remove(local_path)
    if os.path.exists(TEMP_DIR):
        try:
            os.rmdir(TEMP_DIR)
        except OSError:
            pass
            
    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print(f"KCI 전 분야 논문 정제 완료!")
    print(f"출력 파일: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024*1024):.1f} MB)")
    print(f"총 검토: {total_in:,}편 -> 선별: {total_out:,}편 ({total_chars:,}자, {total_chars / 1e8:.2f}억 자)")
    print(f"총 소요 시간: {elapsed / 60:.1f}분")


if __name__ == "__main__":
    main()
