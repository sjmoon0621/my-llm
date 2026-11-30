"""국가 특허·과학기술 명세서 전문 정제 파이프라인.

출처: 로컬 data/ai hub/018.논문자료 요약 데이터/.../training_특허전체.zip (1.2 GB 압축, 47개 JSON, 16.4만 건)
출력: data/agy-korean/cleaned/patent_tech_papers.jsonl
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata
import zipfile

ZIP_PATH = "data/ai hub/018.논문자료 요약 데이터/01.데이터/1. Training/1. 라벨링데이터_231101_add/training_특허전체.zip"
OUT_PATH = "data/agy-korean/cleaned/patent_tech_papers.jsonl"

HANGUL = re.compile(r"[가-힣]")
HANJA_PAREN = re.compile(r"([가-힣]+)\((?:[\u4e00-\u9fff·\s,]+)\)")
PAT_JAPANESE_DOT = re.compile(r"\u30fb")
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+")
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
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def main():
    t0 = time.time()
    if not os.path.exists(ZIP_PATH):
        print(f"Error: {ZIP_PATH} 파일을 찾을 수 없습니다.")
        return
        
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print(f"=== 국가 특허·과학기술 명세서 전문 정제 시작 ===")
    print(f"원천 ZIP: {ZIP_PATH}")
    
    total_docs = 0
    total_chars = 0
    
    with zipfile.ZipFile(ZIP_PATH, "r") as z, open(OUT_PATH, "w", encoding="utf-8") as fout:
        json_names = sorted([n for n in z.namelist() if n.endswith(".json")])
        print(f"처리 대상 JSON 파일: {len(json_names)}개")
        
        for idx, jname in enumerate(json_names):
            t_file = time.time()
            raw = z.read(jname).decode("utf-8-sig")
            data_dict = json.loads(raw)
            items = data_dict.get("data", [])
            file_chars = 0
            file_docs = 0
            
            for item in items:
                title = clean_text(item.get("title", ""))
                ipc = clean_text(item.get("ipc", ""))
                date = clean_text(item.get("date", ""))
                doc_id = item.get("doc_id", "")
                
                # 전체 요약 본문 + 섹션별 기술 상세 본문 결합
                text_blocks = []
                for s in item.get("summary_entire", []):
                    t = clean_text(s.get("orginal_text", ""))
                    if len(t) >= 50:
                        text_blocks.append(f"【발명의 요약】\n{t}")
                        
                for s in item.get("summary_section", []):
                    t = clean_text(s.get("orginal_text", ""))
                    if len(t) >= 50:
                        text_blocks.append(f"【기술 과제 및 실시 수단】\n{t}")
                        
                if not text_blocks:
                    continue
                    
                body = "\n\n".join(text_blocks)
                if len(HANGUL.findall(body)) < 80:
                    continue
                    
                header = f"[특허 기술 명세서] {title} ({ipc}, {date}년)"
                full_text = f"{header}\n\n{body}".strip()
                
                doc = {
                    "id": f"patent_{doc_id}" if doc_id else f"patent_{total_docs:08d}",
                    "title": title[:100],
                    "category": f"patent_{ipc}" if ipc else "patent_tech",
                    "source": "kipo_patent_full",
                    "year": date,
                    "n_chars": len(full_text),
                    "n_words": len(full_text.split()),
                    "text": full_text
                }
                fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
                file_docs += 1
                file_chars += len(full_text)
                total_docs += 1
                total_chars += len(full_text)
                
            print(f"  [{idx+1}/{len(json_names)}] {os.path.basename(jname)} 완료: +{file_docs:,}건 (+{file_chars / 1e6:.1f}M자, {time.time() - t_file:.1f}s)")
            if (idx + 1) % 10 == 0:
                print(f"    누적: {total_docs:,}건 ({total_chars / 1e8:.2f}억 자 | {(time.time() - t0)/60:.1f}분)")
                
    elapsed = time.time() - t0
    print("\n" + "=" * 65)
    print(f"특허 기술 명세서 정제 완료!")
    print(f"출력 파일: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024*1024):.1f} MB)")
    print(f"총 문서: {total_docs:,}편 | 총 글자: {total_chars:,}자 ({total_chars / 1e8:.2f}억 자)")
    print(f"총 소요 시간: {elapsed / 60:.1f}분")


if __name__ == "__main__":
    main()
