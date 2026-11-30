"""신규 추가 학술·특허 코퍼스(KCI 전 분야, KCI 인문사회, 국가 특허) 고도화 정제 파이프라인.

정제 내용:
1. patent_tech_papers.jsonl:
   - [ 발명의 명칭 ] 중복 제목 및 영문 대문자 블록 전면 제거
   - [ 도면의 간단한 설명 ] 도면 나열 섹션 제거 (순수 기술 과제/원리 밀도 극대화)
   - 특허 문단 번호 [0001], [0002] 제거
   - IPC 코드 날짜 반복 (2006.01.01) 정제
   - raw URL, 이메일, 모지바케, 연속 공백/줄바꿈 정규화
2. kci_all_papers.jsonl & kci_humanities_papers.jsonl:
   - 미번역 일본어 논문 (가나 8자 이상) 전면 탈락
   - 과도한 한문/고문 논문 (한자 10% 이상 & 40자 이상) 탈락
   - 초록 서식 머리말 (목 적 :, 방 법 : 등) 정규화
   - 잔여 한자 괄호 병기 해제
   - raw URL, 이메일, 모지바케, 연속 구두점 정규화
"""
import glob
import json
import os
import re
import sys
import time
import unicodedata

CLEANED_DIR = "data/agy-korean/cleaned"

# 공통 정규표현식
HANGUL = re.compile(r"[가-힣]")
HANJA = re.compile(r"[\u4e00-\u9fff]")
GANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
HANJA_PAREN = re.compile(r"([가-힣]+)\((?:[\u4e00-\u9fff·\s,]+)\)")
PAT_JAPANESE_DOT = re.compile(r"\u30fb")
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_MD_LINK = re.compile(r"\[([^\]]+)\]\(https?://[^\)]+\)")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+")
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PAT_REPEATED_PUNCT = re.compile(r"([!?.~=-])\1{4,}")
PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")

# 특허 정제 정규표현식
PAT_PATENT_TITLE_SEC = re.compile(r"\[\s*발명의\s*명칭\s*\]\s*[^\n]+\n*", re.I)
PAT_DRAWING_SEC = re.compile(r"\[\s*도면의\s*간단한\s*설명\s*\][\s\S]*?(?=\n\s*\[|\Z)", re.I)
PAT_PATENT_PARA = re.compile(r"\[\s*0{2,4}\d+\s*\]\s*")
PAT_IPC_DATE = re.compile(r"\(\d{4}\.\d{2}\.\d{2}\)")

# KCI 서식 정규표현식
PAT_KCI_PREFIX = re.compile(r"([목방결][\s　]*[적법과론])[\s　]*:")


def clean_base(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = PAT_JAPANESE_DOT.sub("·", text)
    text = PAT_MOJIBAKE.sub("", text)
    text = PAT_MD_LINK.sub(r"\1", text)
    text = PAT_RAW_URL.sub("", text)
    text = PAT_EMAIL.sub("", text)
    text = HANJA_PAREN.sub(r"\1", text)
    text = PAT_REPEATED_PUNCT.sub(r"\1\1", text)
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def refine_patents():
    path = os.path.join(CLEANED_DIR, "patent_tech_papers.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [1/3] 국가 특허·기술 명세서 전문(patent_tech_papers.jsonl) 고도화 정제 시작...")
    
    t0 = time.time()
    docs_in = docs_out = 0
    chars_before = chars_after = 0
    title_sec_removed = 0
    drawing_sec_removed = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # [ 발명의 명칭 ] 중복 제거
            if PAT_PATENT_TITLE_SEC.search(t):
                title_sec_removed += 1
                t = PAT_PATENT_TITLE_SEC.sub("", t)
                
            # [ 도면의 간단한 설명 ] 도면 나열 섹션 제거
            if PAT_DRAWING_SEC.search(t):
                drawing_sec_removed += 1
                t = PAT_DRAWING_SEC.sub("", t)
                
            # 문단 번호 제거
            t = PAT_PATENT_PARA.sub("", t)
            # IPC 날짜 제거
            t = PAT_IPC_DATE.sub("", t)
            
            # 기본 정제
            t = clean_base(t)
            
            if len(t) < 100:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
            if docs_in % 40000 == 0:
                print(f"    {docs_in:,}건 처리 중... (생존: {docs_out:,}건 | {time.time() - t0:.1f}s)")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_in:,}건 -> {docs_out:,}건 ({elapsed:.1f}s)")
    print(f"  중복 명칭 제거: {title_sec_removed:,}건 | 도면 설명 제거: {drawing_sec_removed:,}건")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자 (노이즈 {chars_before - chars_after:,}자 절감)")


def refine_kci_file(fname, step_name):
    path = os.path.join(CLEANED_DIR, fname)
    tmp_path = path + ".tmp"
    print(f"\n>>> [{step_name}] {fname} 한자·외국어 필터링 및 서식 정제 시작...")
    
    t0 = time.time()
    docs_in = docs_out = 0
    dropped_hanja = dropped_ja = 0
    chars_before = chars_after = 0
    
    def repl_prefix(m):
        raw = m.group(1).replace(" ", "").replace("　", "")
        return f"{raw}:"
        
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            n_chars = len(t)
            chars_before += n_chars
            
            # 1. 과도한 한문 논문 필터링 (한자 10% 이상 & 40자 이상)
            m_h = HANJA.findall(t)
            if len(m_h) >= 40 and (len(m_h) / max(1, n_chars)) > 0.10:
                dropped_hanja += 1
                continue
                
            # 2. 일본어 가나 8자 이상 미번역 논문 필터링
            m_j = GANA.findall(t)
            if len(m_j) >= 8:
                dropped_ja += 1
                continue
                
            # 잔여 가나 1~7자 제거
            if m_j:
                t = GANA.sub("", t)
                
            # 3. 서식 머리말 정규화 (목 적 : -> 목적:)
            t = PAT_KCI_PREFIX.sub(repl_prefix, t)
            
            # 4. 기본 정제
            t = clean_base(t)
            
            if len(t) < 60:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
            if docs_in % 300000 == 0:
                print(f"    {docs_in:,}편 처리 중... (생존: {docs_out:,}편, 탈락_한자과다: {dropped_hanja:,}, 탈락_일본어: {dropped_ja:,})")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편 ({elapsed:.1f}s)")
    print(f"  탈락: 한문 과다 논문 {dropped_hanja:,}편 | 일본어 논문 {dropped_ja:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def main():
    t_start = time.time()
    print("=" * 65)
    print("신규 학술·특허 코퍼스(KCI 2종 + 국가 특허) 고도화 정제 가동")
    print("=" * 65)
    
    refine_patents()
    refine_kci_file("kci_all_papers.jsonl", "2/3 KCI 전 분야")
    refine_kci_file("kci_humanities_papers.jsonl", "3/3 KCI 인문사회")
    
    total_time = time.time() - t_start
    print("\n" + "=" * 65)
    print(f"신규 학술 코퍼스 고도화 정제 완료! (총 소요 시간: {total_time / 60:.1f}분)")
    print("=" * 65)


if __name__ == "__main__":
    main()
