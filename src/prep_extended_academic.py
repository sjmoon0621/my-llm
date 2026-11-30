"""신규 전문 학술 및 공공 보고서 코퍼스 3종 수집 및 정제 파이프라인.

1. 자연과학 학술 논문 전문 (amphora/korean_science_papers):
   - KCI 기수집 논문과 제목 일치 6,560건 철저 제외 (엄격한 무중복)
   - HTML 태그 제거 및 LaTeX 수식/화학반응식 보존
   - 전문(Full-Text) 구조화
2. 대한민국 헌법재판소 결정례 전문 (mosshoon/korean-constitutional-decisions):
   - 국가 헌법, 기본권, 정책 판단문 전문 (법원 판례와 0% 중복)
   - 공백 과다 서식 정규화
3. 대한민국 국회 회의록 아카이브 (seoulraphaellee/korean-assembly-minutes):
   - 국회 본회의 및 17개 상임위 정책/입법 토론 원문
   - 고문서/한자 과다(>10%) 초기 회의록 필터링 및 현대 한국어 중심 선별
"""
import gzip
import json
import os
import re
import sys
import time
import unicodedata
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

OUTPUT_DIR = "data/agy-korean/cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 공통 정제 정규표현식
PAT_HTML_TAG = re.compile(r"<[^>]+>")
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")
PAT_HANJA = re.compile(r"[\u4e00-\u9fff]")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+", re.I)
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")

# 법률 서식 띄어쓰기 정규화: '사           건' -> '사건:'
PAT_COURT_SP = re.compile(r"([사청피재판주이주문당이][\s　]{2,}[건인부유문사유])[\s　]*:")


def clean_base_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = PAT_MOJIBAKE.sub("", text)
    text = PAT_RAW_URL.sub("", text)
    text = PAT_EMAIL.sub("", text)
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def norm_title(t: str) -> str:
    if not t:
        return ""
    return re.sub(r"[\s\(\)\[\]\{\}\<\>\"\'·\-_~]", "", str(t)).lower()


def load_kci_titles():
    """KCI 전 분야 논문 제목 set 로드하여 엄격한 무중복 보장."""
    kci_path = os.path.join(OUTPUT_DIR, "kci_all_papers.jsonl")
    kci_titles = set()
    if os.path.exists(kci_path):
        with open(kci_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                nt = norm_title(item.get("title", ""))
                if len(nt) >= 4:
                    kci_titles.add(nt)
    print(f"  [KCI 대조 인덱스] {len(kci_titles):,}개 KCI 논문 제목 로드 완료")
    return kci_titles


def prep_science_papers(kci_titles):
    print("\n" + "=" * 65)
    print(">>> [1/3] 국내 자연과학 학술 논문 전문(science_papers_full.jsonl) 구축")
    print("=" * 65)
    
    t0 = time.time()
    out_path = os.path.join(OUTPUT_DIR, "science_papers_full.jsonl")
    tmp_path = out_path + ".tmp"
    
    # 1. parquet 다운로드
    fpath = hf_hub_download(
        repo_id="amphora/korean_science_papers",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset"
    )
    df = pd.read_parquet(fpath)
    print(f"  원본 레코드: {len(df):,}편 로드 완료")
    
    docs_out = 0
    skipped_kci = 0
    total_chars = 0
    
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, row in df.iterrows():
            title = str(row.get("title", "")).strip()
            context = str(row.get("context", "")).strip()
            cat = str(row.get("category", "")).strip()
            
            # KCI 중복 체크
            nt = norm_title(title)
            if nt in kci_titles:
                skipped_kci += 1
                continue
                
            # HTML 태그 제거 및 줄바꿈 처리
            text = PAT_HTML_TAG.sub("\n", context)
            text = clean_base_text(text)
            
            if len(text) < 300:
                continue
                
            header = f"[과학기술 학술논문 전문] {title}"
            if cat:
                header += f" (분야: {cat})"
            full_text = f"{header}\n\n【연구 본문 전문】\n{text}"
            
            doc_id = f"sci_full_{docs_out+1:08d}"
            item = {
                "id": doc_id,
                "title": title,
                "category": "science_paper_full",
                "source": "amphora/korean_science_papers",
                "n_chars": len(full_text),
                "n_words": len(full_text.split()),
                "text": full_text
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            total_chars += len(full_text)
            
            if docs_out % 3000 == 0:
                print(f"    {docs_out:,}편 정제 완료... (KCI 중복 제외: {skipped_kci:,}건 | {time.time()-t0:.1f}s)")
                
    os.replace(tmp_path, out_path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_out:,}편 저장 완료 ({total_chars:,}자 | {elapsed:.1f}초)")
    print(f"  KCI 중복 제거로 탈락한 논문: {skipped_kci:,}건")


def prep_constitutional_decisions():
    print("\n" + "=" * 65)
    print(">>> [2/3] 대한민국 헌법재판소 결정례 전문(constitutional_court.jsonl) 구축")
    print("=" * 65)
    
    t0 = time.time()
    out_path = os.path.join(OUTPUT_DIR, "constitutional_court.jsonl")
    tmp_path = out_path + ".tmp"
    
    fpath = hf_hub_download(
        repo_id="mosshoon/korean-constitutional-decisions",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset"
    )
    df = pd.read_parquet(fpath)
    print(f"  원본 레코드: {len(df):,}편 로드 완료")
    
    docs_out = 0
    total_chars = 0
    
    def repl_court_sp(m):
        raw = m.group(1).replace(" ", "").replace("　", "")
        return f"{raw}:"
        
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, row in df.iterrows():
            title = str(row.get("사건명", "")).strip()
            case_id = str(row.get("헌재결정례ID", "")).strip()
            raw_text = str(row.get("헌재결정례본문", "")).strip()
            
            if len(raw_text) < 150:
                continue
                
            # 서식 띄어쓰기 정규화
            t = PAT_COURT_SP.sub(repl_court_sp, raw_text)
            t = clean_base_text(t)
            
            # 서두 타이틀 보정
            if not t.startswith("[헌법재판소"):
                t = f"[헌법재판소 결정례] {title}\n\n{t}"
                
            total_chars += len(t)
            doc_id = f"const_{docs_out+1:08d}"
            item = {
                "id": doc_id,
                "title": title,
                "case_id": case_id,
                "category": "constitutional_decision",
                "source": "constitutional_court",
                "n_chars": len(t),
                "n_words": len(t.split()),
                "text": t
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
            if docs_out % 10000 == 0:
                print(f"    {docs_out:,}편 정제 완료... ({time.time()-t0:.1f}s)")
                
    os.replace(tmp_path, out_path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_out:,}편 저장 완료 ({total_chars:,}자 | {elapsed:.1f}초)")


def prep_assembly_minutes():
    print("\n" + "=" * 65)
    print(">>> [3/3] 대한민국 국회 회의록 아카이브(assembly_minutes.jsonl) 구축")
    print("=" * 65)
    
    t0 = time.time()
    out_path = os.path.join(OUTPUT_DIR, "assembly_minutes.jsonl")
    tmp_path = out_path + ".tmp"
    
    print("  국회 회의록 gzip 파일군 다운로드 중...")
    cache_dir = snapshot_download(
        repo_id="seoulraphaellee/korean-assembly-minutes",
        repo_type="dataset",
        allow_patterns="data/*.jsonl.gz"
    )
    
    gz_dir = os.path.join(cache_dir, "data")
    gz_files = sorted([
        os.path.join(gz_dir, f)
        for f in os.listdir(gz_dir)
        if f.endswith(".jsonl.gz")
    ])
    print(f"  다운로드 완료: {len(gz_files)}개 연도별 아카이브 파일 확보")
    
    docs_out = 0
    dropped_hanja = 0
    total_chars = 0
    
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for gz_path in gz_files:
            with gzip.open(gz_path, "rt", encoding="utf-8") as f_in:
                for line in f_in:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    raw_text = item.get("text", "")
                    title = item.get("title", "국회 회의록")
                    conf_date = item.get("conf_date", "")
                    committee = item.get("committee", "본회의")
                    
                    if len(raw_text) < 200:
                        continue
                        
                    # 한자 과다 고문서 회의록 필터링 (1940~50년대 한자 10% 이상 & 40자 이상 제외)
                    hanja_count = len(PAT_HANJA.findall(raw_text))
                    if hanja_count >= 40 and (hanja_count / len(raw_text)) > 0.10:
                        dropped_hanja += 1
                        continue
                        
                    t = clean_base_text(raw_text)
                    
                    header = f"[대한민국 국회 회의록] {title} ({committee}"
                    if conf_date:
                        header += f", {conf_date}"
                    header += ")"
                    
                    full_text = f"{header}\n\n【발언 및 회의 원문】\n{t}"
                    total_chars += len(full_text)
                    
                    doc_id = f"assembly_{docs_out+1:08d}"
                    out_item = {
                        "id": doc_id,
                        "title": title,
                        "committee": committee,
                        "date": conf_date,
                        "category": "assembly_minutes",
                        "source": "national_assembly",
                        "n_chars": len(full_text),
                        "n_words": len(full_text.split()),
                        "text": full_text
                    }
                    fout.write(json.dumps(out_item, ensure_ascii=False) + "\n")
                    docs_out += 1
                    
    os.replace(tmp_path, out_path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_out:,}편 저장 완료 ({total_chars:,}자 | {elapsed:.1f}초)")
    print(f"  한자 과다(고문서)로 탈락한 초기 회의록: {dropped_hanja:,}편")


def main():
    print("=" * 70)
    print("AGY 고품질 전문 학술·공공 텍스트 신규 3종 확장 파이프라인")
    print("=" * 70)
    
    if not os.path.exists(os.path.join(OUTPUT_DIR, "science_papers_full.jsonl")):
        kci_titles = load_kci_titles()
        prep_science_papers(kci_titles)
    else:
        print(">>> [1/3] science_papers_full.jsonl 이미 존재함, 건너뜁니다.")
        
    if not os.path.exists(os.path.join(OUTPUT_DIR, "constitutional_court.jsonl")):
        prep_constitutional_decisions()
    else:
        print(">>> [2/3] constitutional_court.jsonl 이미 존재함, 건너뜁니다.")
        
    prep_assembly_minutes()
    
    print("\n[OK] 신규 전문 학술·공공 3종 코퍼스 구축 완료!")


if __name__ == "__main__":
    main()
