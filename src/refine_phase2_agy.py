"""AGY 한국어 코퍼스 2차 고도화 품질 정제(Phase 2 Refinement) 파이프라인.

정제 내용:
1. haerae_synthetic.jsonl:
   - 일본어 가나(히라가나/가타카나) 오번역 문서 필터링 (가나 4자 이상 탈락)
   - 한글+가타카나 결합 오타(리ャ -> 랴 등) 복원
   - 일본식 가운뎃점(\u30fb) -> 표준 한국어 가운뎃점(·) 변환
   - 깨진 문자(모지바케 \ufffd, \ufeff) 완전 제거
   - 마크다운 링크 [텍스트](url) -> 텍스트 보존 및 raw URL/이메일 제거
   - LLM 대화형 템플릿 말투(도움이 필요하시면... 등) 제거
   - 반복 구두점(----, ===== 등) 정규화
2. academic_textbooks.jsonl:
   - 가타카나 결합 복원, 일본식 가운뎃점 치환, 마크다운 링크/URL 정리
3. gov_reports.jsonl & policy_reports.jsonl:
   - 일본식 가운뎃점(・) 치환, raw URL/이메일 정리
4. novels.jsonl, csat_reading.jsonl, law_precedents.jsonl:
   - 본문 내 불필요한 raw URL/이메일 정리
"""
import glob
import json
import os
import re
import sys
import time

CLEANED_DIR = "data/agy-korean/cleaned"

# 정규식 패턴
PAT_JAPANESE_DOT = re.compile(r"\u30fb")
PAT_MOJIBAKE = re.compile(r"[\ufffd\ufeff]")
PAT_MD_LINK = re.compile(r"\[([^\]]+)\]\(https?://[^\)]+\)")
PAT_RAW_URL = re.compile(r"https?://[^\s)\]>\"\'\,]+|www\.[^\s)\]>\"\'\,]+")
PAT_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PAT_REPEATED_PUNCT = re.compile(r"([!?.~=-])\1{4,}")
PAT_MULTI_SP = re.compile(r"[ \t]{2,}")
PAT_MULTI_NL = re.compile(r"\n{3,}")

PAT_LLM_TEMPLATE = re.compile(
    r"^(?:도움이\s*필요하시면[\s\S]*?(?:바랍니다|됩니다|드립니다|주세요)\.?\s*|질문하신\s*내용에\s*대해[\s\S]*?(?:설명해\s*드리겠습니다|알아보겠습니다)\.?\s*|다음은\s*요약입니다[\s\S]*?\n)",
    re.MULTILINE | re.I
)

# 일본어 가나 탐지
PAT_GANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")

# 한글 음절 + 가타카나 요음 결합 사전
KATAKANA_COMBINE = {
    "리ャ": "랴", "시ャ": "샤", "지ャ": "쟈", "치ャ": "챠", "니ャ": "냐", "히ャ": "햐", "미ャ": "먀", "키ャ": "캬", "기ャ": "갸",
    "리ュ": "류", "시ュ": "슈", "지ュ": "쥬", "치ュ": "츄", "니ュ": "뉴", "히ュ": "휴", "미ュ": "뮤", "키ュ": "큐", "기ュ": "규",
    "리ョ": "료", "시ョ": "쇼", "지ョ": "죠", "치ョ": "쵸", "니ョ": "뇨", "히ョ": "효", "미ョ": "묘", "키ョ": "쿄", "기ョ": "교",
    "스파ー": "스파", "파ー": "파", "마ー": "마", "바ー": "바", "라ー": "라",
}


def clean_common_text(text: str, remove_urls=True) -> str:
    # 1. 일본식 가운뎃점 -> 표준 가운뎃점
    text = PAT_JAPANESE_DOT.sub("·", text)
    # 2. 깨진 유니코드 제거
    text = PAT_MOJIBAKE.sub("", text)
    # 3. 마크다운 링크 파싱
    text = PAT_MD_LINK.sub(r"\1", text)
    # 4. raw URL 및 이메일
    if remove_urls:
        text = PAT_RAW_URL.sub("", text)
        text = PAT_EMAIL.sub("", text)
    # 5. 반복 구두점 정규화
    text = PAT_REPEATED_PUNCT.sub(r"\1\1", text)
    # 6. 공백/줄바꿈
    text = PAT_MULTI_SP.sub(" ", text)
    text = PAT_MULTI_NL.sub("\n\n", text).strip()
    return text


def refine_haerae_phase2():
    path = os.path.join(CLEANED_DIR, "haerae_synthetic.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [1/5] HAERAE 학술·교육 종합(haerae_synthetic.jsonl) 2차 정제 시작...")
    
    t0 = time.time()
    docs_in = docs_out = 0
    dropped_japanese = 0
    chars_before = chars_after = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 1. 일본식 가운뎃점 치환
            t = PAT_JAPANESE_DOT.sub("·", t)
            
            # 2. 가타카나 결합 치환
            for k, v in KATAKANA_COMBINE.items():
                if k in t:
                    t = t.replace(k, v)
                    
            # 3. 일본어 가나 잔재 검사 (가나 4자 이상이면 오번역 문서 탈락)
            m_gana = PAT_GANA.findall(t)
            if len(m_gana) >= 4:
                dropped_japanese += 1
                continue
                
            # 잔여 가나(1~3자) 제거
            if m_gana:
                t = PAT_GANA.sub("", t)
                
            # 4. LLM 대화형 템플릿 제거
            t = PAT_LLM_TEMPLATE.sub("", t)
            
            # 5. 공통 정제 (URL, 이메일, 모지바케, 구두점)
            t = clean_common_text(t, remove_urls=True)
            
            if len(t) < 80:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
            if docs_in % 300000 == 0:
                print(f"    {docs_in:,}편 처리 중... (생존: {docs_out:,}편, 탈락_일본어오번역: {dropped_japanese:,})")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편 ({elapsed:.1f}s)")
    print(f"  탈락: 일본어 오번역 문서 {dropped_japanese:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def refine_academic_phase2():
    path = os.path.join(CLEANED_DIR, "academic_textbooks.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [2/5] 학술·교과서(academic_textbooks.jsonl) 2차 정제 시작...")
    
    t0 = time.time()
    docs_in = docs_out = 0
    chars_before = chars_after = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 가타카나 결합 치환
            for k, v in KATAKANA_COMBINE.items():
                if k in t:
                    t = t.replace(k, v)
                    
            # 잔여 가나 문자 제거
            t = PAT_GANA.sub("", t)
            # 공통 정제
            t = clean_common_text(t, remove_urls=True)
            
            if len(t) < 80:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편 ({elapsed:.1f}s)")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def refine_reports_phase2():
    print("\n>>> [3/5] 정부 및 정책 보고서 2차 정제 시작...")
    for fname in ["gov_reports.jsonl", "policy_reports.jsonl"]:
        path = os.path.join(CLEANED_DIR, fname)
        tmp_path = path + ".tmp"
        docs_in = docs_out = 0
        chars_before = chars_after = 0
        
        with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
            for line in fin:
                docs_in += 1
                item = json.loads(line)
                t = item["text"]
                chars_before += len(t)
                
                t = clean_common_text(t, remove_urls=True)
                if len(t) < 80:
                    continue
                    
                chars_after += len(t)
                item["text"] = t
                item["n_chars"] = len(t)
                item["n_words"] = len(t.split())
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                docs_out += 1
                
        os.replace(tmp_path, path)
        print(f"  [{fname}] 완료: {docs_in:,}편 -> {docs_out:,}편 | {chars_before:,}자 -> {chars_after:,}자")


def refine_simple_phase2():
    print("\n>>> [4/5] 소설, 수능 비문학, 법원 판례 URL 정제 시작...")
    for fname in ["novels.jsonl", "csat_reading.jsonl", "law_precedents.jsonl"]:
        path = os.path.join(CLEANED_DIR, fname)
        tmp_path = path + ".tmp"
        docs_in = docs_out = 0
        chars_before = chars_after = 0
        
        with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
            for line in fin:
                docs_in += 1
                item = json.loads(line)
                t = item["text"]
                chars_before += len(t)
                
                # 소설의 일본어 대사는 보존하므로 URL/이메일/모지바케만 정리
                t = clean_common_text(t, remove_urls=True)
                if len(t) < 50:
                    continue
                    
                chars_after += len(t)
                item["text"] = t
                item["n_chars"] = len(t)
                item["n_words"] = len(t.split())
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                docs_out += 1
                
        os.replace(tmp_path, path)
        print(f"  [{fname}] 완료: {docs_in:,}편 -> {docs_out:,}편 | {chars_before:,}자 -> {chars_after:,}자")


def main():
    t_start = time.time()
    print("=" * 65)
    print("AGY 한국어 코퍼스 2차 고도화 정제(Phase 2 Refinement) 가동")
    print("=" * 65)
    
    refine_haerae_phase2()
    refine_academic_phase2()
    refine_reports_phase2()
    refine_simple_phase2()
    
    total_time = time.time() - t_start
    print("\n" + "=" * 65)
    print(f"2차 고도화 정제 완료! (총 소요 시간: {total_time / 60:.1f}분)")
    print("=" * 65)


if __name__ == "__main__":
    main()
