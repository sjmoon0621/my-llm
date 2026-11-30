"""HAE-RAE 한국어 종합 학술·교육 심층 합성 코퍼스 전량(13개 샤드) 정제 파이프라인.

출처: HAERAE-HUB/KOREAN-SyntheticText-1.5B
출력: data/agy-korean/cleaned/haerae_synthetic.jsonl
디스크 관리: 샤드별 1개씩 순차 다운로드 -> 파싱/기록 -> 로컬 raw parquet 즉시 삭제
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ID = "HAERAE-HUB/KOREAN-SyntheticText-1.5B"
OUT_PATH = "data/agy-korean/cleaned/haerae_synthetic.jsonl"
TEMP_DIR = "data/agy-korean/raw/haerae_temp"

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


def main():
    t0 = time.time()
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    shard_files = [f"data/train-{i:05d}-of-00013.parquet" for i in range(13)]
    print(f"=== HAERAE 한국어 학술·교육 심층 합성 코퍼스 정제 시작 ===")
    print(f"총 {len(shard_files)}개 샤드 순차 처리 (디스크 최소 점유 모드)")

    total_docs = 0
    total_chars = 0

    with open(OUT_PATH, "w", encoding="utf-8") as out_f:
        for idx, rfilename in enumerate(shard_files):
            t_shard = time.time()
            print(f"\n[{idx+1}/{len(shard_files)}] 다운로드 중: {rfilename}...")
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=rfilename,
                repo_type="dataset",
                local_dir=TEMP_DIR
            )
            raw_size_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f"  다운로드 완료 ({raw_size_mb:.1f} MB). 파싱 및 정제 시작...")

            pf = pq.ParquetFile(local_path)
            shard_docs = 0
            shard_chars = 0

            for batch in pf.iter_batches(batch_size=5000, columns=["text"]):
                texts = batch.column("text").to_pylist()
                for raw_t in texts:
                    t = clean_text(raw_t)
                    if len(t) < 80:  # 너무 짧은 텍스트 제외
                        continue

                    # 첫 번째 의미 있는 줄을 제목으로 사용
                    first_line = ""
                    for line in t.split("\n"):
                        s = line.strip("# \t-*")
                        if len(s) >= 4:
                            first_line = s[:60]
                            break

                    doc = {
                        "id": f"haerae_synth_{total_docs:08d}",
                        "title": first_line or f"학술교육_{total_docs:08d}",
                        "category": "academic_synthetic",
                        "source": "haerae_synthetic_1.5b",
                        "shard": idx,
                        "n_chars": len(t),
                        "n_words": len(t.split()),
                        "text": t
                    }
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    shard_docs += 1
                    shard_chars += len(t)
                    total_docs += 1
                    total_chars += len(t)

            # 디스크 절약을 위해 처리 완료된 raw parquet 파일 즉시 삭제
            if os.path.exists(local_path):
                os.remove(local_path)

            elapsed_shard = time.time() - t_shard
            print(f"  샤드 {idx} 완료: +{shard_docs:,}편 (+{shard_chars / 1e6:.1f}M자) | {elapsed_shard:.1f}s")
            print(f"  누적: {total_docs:,}편 ({total_chars / 1e8:.2f}억 자)")

    # 임시 디렉토리 정리
    if os.path.exists(TEMP_DIR):
        try:
            # 혹시 남은 파일이 있으면 정리
            for f in glob.glob(os.path.join(TEMP_DIR, "**/*"), recursive=True):
                if os.path.isfile(f):
                    os.remove(f)
            os.rmdir(TEMP_DIR)
        except OSError:
            pass

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"HAERAE 합성 코퍼스 정제 완료!")
    print(f"출력 파일: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024*1024):.1f} MB)")
    print(f"총 문서: {total_docs:,}편 | 총 글자: {total_chars:,}자 ({total_chars / 1e8:.2f}억 자)")
    print(f"총 소요 시간: {elapsed / 60:.1f}분")


if __name__ == "__main__":
    main()
