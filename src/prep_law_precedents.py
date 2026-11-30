"""대한민국 사법부 공식 법률 판례(대법원·각급 법원) 전량 정제 파이프라인.

출처: joonhok-exo-ai/korean_law_open_data_precedents (공공누리 제1유형)
출력: data/agy-korean/cleaned/law_precedents.jsonl
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata
import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "joonhok-exo-ai/korean_law_open_data_precedents"
OUT_PATH = "data/agy-korean/cleaned/law_precedents.jsonl"
TEMP_DIR = "data/agy-korean/raw/law_temp"

CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
SURROGATE = re.compile(r"[\ud800-\udfff]")


def clean_text(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = SURROGATE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = CTRL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [MULTI_SP.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = MULTI_NL.sub("\n\n", text).strip()
    return text


def build_doc(row):
    case_id = str(row.get("판례정보일련번호", "")).strip()
    case_name = str(row.get("사건명", "")).strip()
    if case_name == "nan":
        case_name = ""
    case_no = str(row.get("사건번호", "")).strip()
    court = str(row.get("법원명", "")).strip()
    date = str(row.get("선고일자", "")).strip()
    
    sections = []
    
    # 1. 헤더 (법원, 일자, 사건번호, 사건명)
    header_parts = [p for p in [court, date, case_no, case_name] if p and p != "nan"]
    if header_parts:
        sections.append(" ".join(header_parts))
        
    # 2. 판시사항
    pansi = clean_text(str(row.get("판시사항", "")))
    if pansi and pansi != "nan":
        sections.append(f"【판시사항】\n{pansi}")
        
    # 3. 판결요지
    yoji = clean_text(str(row.get("판결요지", "")))
    if yoji and yoji != "nan":
        sections.append(f"【판결요지】\n{yoji}")
        
    # 4. 참조조문
    jomun = clean_text(str(row.get("참조조문", "")))
    if jomun and jomun != "nan":
        sections.append(f"【참조조문】\n{jomun}")
        
    # 5. 판례 전문
    jeonmun = clean_text(str(row.get("전문", "")))
    if jeonmun and jeonmun != "nan":
        sections.append(f"【판례전문】\n{jeonmun}")
        
    full_text = "\n\n".join(sections).strip()
    title = f"{court} {case_no} {case_name}".strip()
    return case_id, title, full_text


def main():
    t0 = time.time()
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    
    csv_files = [f"train_{i}.csv" for i in range(6)]
    print(f"=== 대한민국 법원 판례 데이터셋 정제 시작 ===")
    print(f"대상 파일: {csv_files}")
    
    total_docs = 0
    total_chars = 0
    
    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for idx, filename in enumerate(csv_files):
            t_file = time.time()
            print(f"\n[{idx+1}/{len(csv_files)}] 다운로드 중: {filename}...")
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                repo_type="dataset",
                local_dir=TEMP_DIR
            )
            print(f"  다운로드 완료 ({os.path.getsize(local_path) / (1024*1024):.1f} MB). 파싱 및 정제 시작...")
            
            df = pd.read_csv(local_path, low_memory=False)
            file_docs = 0
            file_chars = 0
            
            for _, row in df.iterrows():
                case_id, title, full_text = build_doc(row)
                if len(full_text) < 100:  # 너무 짧거나 빈 문서는 스킵
                    continue
                
                doc = {
                    "id": f"law_{case_id}" if case_id and case_id != "nan" else f"law_{total_docs:07d}",
                    "title": title,
                    "category": "law_precedent",
                    "source": "korean_law_open_data",
                    "court": str(row.get("법원명", "")),
                    "case_no": str(row.get("사건번호", "")),
                    "n_chars": len(full_text),
                    "n_words": len(full_text.split()),
                    "text": full_text
                }
                out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                file_docs += 1
                file_chars += len(full_text)
                total_docs += 1
                total_chars += len(full_text)
                
            # 디스크 절약을 위해 처리 완료된 raw 파일 즉시 삭제
            if os.path.exists(local_path):
                os.remove(local_path)
                
            print(f"  {filename} 완료: +{file_docs:,}편 (+{file_chars / 1e6:.1f}M자) | 소요 {time.time() - t_file:.1f}s")
            print(f"  누적: {total_docs:,}편 ({total_chars / 1e8:.2f}억 자)")
            
    # 임시 디렉토리 정리
    if os.path.exists(TEMP_DIR):
        try:
            os.rmdir(TEMP_DIR)
        except OSError:
            pass
            
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"법률 판례 정제 완료!")
    print(f"출력 파일: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024*1024):.1f} MB)")
    print(f"총 문서: {total_docs:,}편 | 총 글자: {total_chars:,}자 ({total_chars / 1e8:.2f}억 자)")
    print(f"총 소요 시간: {elapsed / 60:.1f}분")


if __name__ == "__main__":
    main()
