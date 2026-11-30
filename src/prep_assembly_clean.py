"""국회 회의록 정상 전산 원문 기반 고품질 코퍼스 구축 스크립트.

특징:
- 2단 PDF 조판 오류가 전혀 없는 전산 추출 원문(엑셀/DB 기반)
- 어순 및 문맥이 100% 정상적으로 보존된 국회 본회의 및 위원회 발언록
- train(35,233편) + test(4,400편) = 총 39,633편 (약 9,768만 자, 약 4,800만 토큰)
"""
import json
import os
import re
import sys
import time
import unicodedata
import pandas as pd
from huggingface_hub import hf_hub_download

OUTPUT_FILE = "data/agy-korean/cleaned/assembly_clean.jsonl"
TMP_FILE = OUTPUT_FILE + ".tmp"
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+", re.I)
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")


def clean_text(t: str) -> str:
    if not t:
        return ""
    t = unicodedata.normalize("NFC", str(t))
    t = PAT_MOJIBAKE.sub("", t)
    t = PAT_RAW_URL.sub("", t)
    t = PAT_EMAIL.sub("", t)
    t = PAT_MULTI_SP.sub(" ", t)
    t = PAT_MULTI_NL.sub("\n\n", t).strip()
    return t


def process_df(df, split_name, fout, start_id=1):
    docs = 0
    chars = 0
    t0 = time.time()
    
    for idx, row in df.iterrows():
        context = str(row.get("context", "")).strip()
        if len(context) < 150:
            continue
            
        gen_no = str(row.get("generation_number", "")).strip()
        meet_no = str(row.get("meeting_number", "")).strip()
        sess_no = str(row.get("session_number", "")).strip()
        comm_name = str(row.get("committee_name", "")).strip()
        agenda = str(row.get("agenda", "")).strip()
        date = str(row.get("date", "")).strip()
        
        q_name = str(row.get("questioner_name", "")).strip()
        q_pos = str(row.get("questioner_position", "")).strip()
        a_name = str(row.get("answerer_name", "")).strip()
        a_pos = str(row.get("answerer_position", "")).strip()
        
        # 헤더 조립
        title_parts = []
        if gen_no:
            title_parts.append(f"제{gen_no}대")
        if meet_no:
            title_parts.append(meet_no)
        if sess_no:
            title_parts.append(sess_no)
        if comm_name:
            title_parts.append(comm_name)
        meeting_title = " ".join(title_parts) if title_parts else "국회 회의록"
        
        header = f"[대한민국 국회 회의록] {meeting_title}"
        meta_items = []
        if date:
            meta_items.append(date)
        if agenda:
            meta_items.append(f"안건: {agenda}")
        if meta_items:
            header += f" ({', '.join(meta_items)})"
            
        speaker_info = []
        if q_name:
            speaker_info.append(f"질의: {q_name} {q_pos}".strip())
        if a_name:
            speaker_info.append(f"답변: {a_name} {a_pos}".strip())
        if speaker_info:
            header += f"\n발언자: {' | '.join(speaker_info)}"
            
        body = clean_text(context)
        full_text = f"{header}\n\n【발언 및 회의 원문】\n{body}"
        
        doc_id = f"assembly_clean_{start_id + docs:08d}"
        item = {
            "id": doc_id,
            "title": meeting_title,
            "date": date,
            "agenda": agenda,
            "category": "parliament_minutes_clean",
            "source": "psh3333/korean-parliament-qna",
            "n_chars": len(full_text),
            "n_words": len(full_text.split()),
            "text": full_text
        }
        fout.write(json.dumps(item, ensure_ascii=False) + "\n")
        docs += 1
        chars += len(full_text)
        
    print(f"  [{split_name}] {docs:,}편 추출 완료 ({chars:,}자 | {time.time()-t0:.1f}s)")
    return docs, chars


def main():
    print("=" * 65)
    print("국회 회의록 정상 전산 원문 기반 고품질 코퍼스 구축 (재추출)")
    print("=" * 65)
    
    t0 = time.time()
    
    # 1. train parquet 로드
    print("train split 로드 중...")
    train_path = hf_hub_download(
        repo_id="psh3333/korean-parliament-qna",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset"
    )
    df_train = pd.read_parquet(train_path)
    
    # 2. test parquet 로드
    print("test split 로드 중...")
    test_path = hf_hub_download(
        repo_id="psh3333/korean-parliament-qna",
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset"
    )
    df_test = pd.read_parquet(test_path)
    
    total_docs = 0
    total_chars = 0
    
    with open(TMP_FILE, "w", encoding="utf-8") as fout:
        d1, c1 = process_df(df_train, "train", fout, start_id=1)
        d2, c2 = process_df(df_test, "test", fout, start_id=d1+1)
        total_docs = d1 + d2
        total_chars = c1 + c2
        
    os.replace(TMP_FILE, OUTPUT_FILE)
    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print(f"[완료] 총 {total_docs:,}편 저장 완료 ({total_chars:,}자 | {elapsed:.1f}초)")
    print(f"저장 위치: {OUTPUT_FILE}")
    print("=" * 65)


if __name__ == "__main__":
    main()
