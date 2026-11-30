"""수집된 AGY 한국어 코퍼스의 고도화 품질 정제 파이프라인.

정제 대상 및 내역:
1. novels.jsonl: 위키문헌 저작권/라이선스 템플릿(73%) 및 복합 한자 대괄호 표기 제거
2. csat_reading.jsonl: 수능 시험 안내 문구, <word>/<par> 태그, (a)/(ㄱ) 밑줄 기호 제거
3. sillok_history.jsonl: 과도한 한자 괄호 병기(6.06%) 정제 -> 자연스러운 현대 한국어화
4. haerae_synthetic.jsonl: HTML 태그, 중국어 간체 오염 문서, 도박/스팸 광고, LLM 메타프롬프트 제거
5. law_precedents.jsonl: 선고일자 날짜 포맷팅, 빈 메타 태그, 한자 괄호 병기 정제
"""
import glob
import json
import os
import re
import sys
import time

CLEANED_DIR = "data/agy-korean/cleaned"

# 공통 정규표현식
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
HANJA_PAREN = re.compile(r"([가-힣]+)\((?:[\u4e00-\u9fff·\s,]+)\)")

# 1. 소설 정제 정규식
PAT_NOVEL_LICENSE = re.compile(
    r"\n+(?:라이선스|이 저작물은 저자가 사망한 지|이 저작물이 미국에서도|Public domain|저작권이 소멸|위키문헌)[\s\S]*$",
    re.I
)
PAT_BRACKET_HANJA1 = re.compile(r"\[([\u4e00-\u9fff\s]+)\[([가-힣\s]+)\]\]")
PAT_BRACKET_HANJA2 = re.compile(r"\[([가-힣\s]+)\[([\u4e00-\u9fff\s]+)\]\]")

# 2. 수능 비문학 정제 정규식
PAT_CSAT_INSTRUCT = re.compile(
    r"^(?:\[[^\]]+\]\s*)?(?:(?:다음\s*글을\s*읽고\s*물음에\s*답하시오|물음에\s*답하시오|【지문】|\[지문\])\.?\s*)+",
    re.MULTILINE
)
PAT_CSAT_WORD_TAG = re.compile(r"<word>(?:\([a-zㄱ-ㅎ0-9]+\)\s*)?([^<]+)<word\/>")
PAT_CSAT_ALL_TAGS = re.compile(r"<\/?(?:par|sent|box|etc|word|A|B|C|D|E|a|b|c|d|e|f|ㄱ|ㄴ|ㄷ|ㄹ|ㅁ|자료|보기|그림|대화\s*[0-9]+|묻고\s*답하기|u)[^>]*>")
PAT_CSAT_SYMBOLS = re.compile(r"\([a-zㄱ-ㅎ]\)\s*")

# 3. 실록 정제 정규식
PAT_SILLOK_CIRCLE = re.compile(r"^[○\s]+", re.MULTILINE)
PAT_SILLOK_NOTE = re.compile(r"【([^】]+)】")

# 4. HAERAE 합성 정제 정규식
SIMPLIFIED_CHINESE = re.compile(
    r"[\u4eec\u8fd9\u6837\u4e3a\u70b9\u7ecf\u6ca1\u73b0\u4ea7\u5bf9\u53d1\u4e2a\u65f6\u4f1a\u5b66\u5f00\u5e74\u540e\u4e5f\u5f97\u91cc\u7740\u6765\u8fc7\u9053\u53bb\u751f\u5c0f\u591a\u7136\u4e8e\u5fc3\u4e48\u4e4b\u90fd\u597d\u770b\u8d77\u5f53\u53ea\u5982\u4e8b\u628a\u8fd8\u7528\u7b2c\u60f3\u4f5c\u79cd\u7f8e\u603b]"
)
PAT_SPAM_KEYWORDS = re.compile(r"(?:网赌|博彩|카지노|바카라|사설토토|SKU:\s*[0-9A-Z]+|아이템\s*#[0-9A-Z]+)")
PAT_HAERAE_PROMPT = re.compile(
    r"^본문은\s*[\s\S]*?(?:교과서에\s*포함될\s*수\s*있는\s*단원의\s*내용으로\s*변환되어야\s*합니다|변환되어야\s*합니다|생성된\s*텍스트입니다)\.?\s*",
    re.MULTILINE
)
PAT_HTML_TAGS = re.compile(r"<\/?(?:html|head|body|div|p|span|table|tr|td|br|h[1-6]|ul|li|ol|strong|em)[^>]*>", re.I)
PAT_FOOTNOTE_NUMS = re.compile(r"\[[0-9]+\]")

# 5. 법원 판례 정제 정규식
PAT_DATE_COMPACT = re.compile(r"(\d{4})(\d{2})(\d{2})")
PAT_EMPTY_CASE_BLOCK = re.compile(r"【(?:피고인|원고|피고|상고인|피상고인|항소인|원심판결|변호인)】\s*(?=【)")


def refine_novels():
    path = os.path.join(CLEANED_DIR, "novels.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [1/5] 한국 근현대 소설(novels.jsonl) 고도화 정제 시작...")
    
    docs_in = docs_out = 0
    license_removed = 0
    chars_before = chars_after = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 라이선스 문구 절단
            if PAT_NOVEL_LICENSE.search(t):
                license_removed += 1
                t = PAT_NOVEL_LICENSE.sub("", t)
                
            # 복합 대괄호 한자/음독 치환
            t = PAT_BRACKET_HANJA1.sub(r"(\2)", t)
            t = PAT_BRACKET_HANJA2.sub(r"\1", t)
            
            # 한글(漢字) 병기 정제
            t = HANJA_PAREN.sub(r"\1", t)
            
            # 공백 정규화
            t = MULTI_SP.sub(" ", t)
            t = MULTI_NL.sub("\n\n", t).strip()
            
            if len(t) < 50:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
    os.replace(tmp_path, path)
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편 | 라이선스 절단 {license_removed:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자 (차이: {chars_before - chars_after:,}자 절감)")


def refine_csat():
    path = os.path.join(CLEANED_DIR, "csat_reading.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [2/5] 수능·학력평가 비문학(csat_reading.jsonl) 고도화 정제 시작...")
    
    docs_in = docs_out = 0
    chars_before = chars_after = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 문제 안내문구 제거
            t = PAT_CSAT_INSTRUCT.sub("", t)
            # 단어 태그 파싱
            t = PAT_CSAT_WORD_TAG.sub(r"\1", t)
            # 수능 태그 제거
            t = PAT_CSAT_ALL_TAGS.sub("", t)
            # (a), (ㄱ) 기호 제거
            t = PAT_CSAT_SYMBOLS.sub("", t)
            # 한자 괄호 정제
            t = HANJA_PAREN.sub(r"\1", t)
            
            t = MULTI_SP.sub(" ", t)
            t = MULTI_NL.sub("\n\n", t).strip()
            
            if len(t) < 50:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
    os.replace(tmp_path, path)
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def refine_sillok():
    path = os.path.join(CLEANED_DIR, "sillok_history.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [3/5] 조선왕조실록 완역본(sillok_history.jsonl) 한자 정제 시작...")
    
    docs_in = docs_out = 0
    chars_before = chars_after = 0
    
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 한자 괄호 병기 전면 정제 (태조(太祖) -> 태조)
            t = HANJA_PAREN.sub(r"\1", t)
            # 기사 동그라미 기호 제거
            t = PAT_SILLOK_CIRCLE.sub("", t)
            
            # 사관 주석 정제
            def clean_note(m):
                note = m.group(1)
                note = HANJA_PAREN.sub(r"\1", note)
                return f"({note})"
            t = PAT_SILLOK_NOTE.sub(clean_note, t)
            
            t = MULTI_SP.sub(" ", t)
            t = MULTI_NL.sub("\n\n", t).strip()
            
            if len(t) < 50:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
    os.replace(tmp_path, path)
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자 (한자 노이즈 {chars_before - chars_after:,}자 순수 정제)")


def refine_law():
    path = os.path.join(CLEANED_DIR, "law_precedents.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [4/5] 법원 판례 전문(law_precedents.jsonl) 고도화 정제 시작...")
    
    docs_in = docs_out = 0
    chars_before = chars_after = 0
    
    def format_date(m):
        y, mm, d = m.group(1), int(m.group(2)), int(m.group(3))
        return f"{y}년 {mm}월 {d}일"
        
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 날짜 정규화 (19470323 -> 1947년 3월 23일)
            t = PAT_DATE_COMPACT.sub(format_date, t)
            # 빈 메타데이터 블록 정리
            t = PAT_EMPTY_CASE_BLOCK.sub("", t)
            # 한자 괄호 병기 정제
            t = HANJA_PAREN.sub(r"\1", t)
            
            t = MULTI_SP.sub(" ", t)
            t = MULTI_NL.sub("\n\n", t).strip()
            
            if len(t) < 80:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
    os.replace(tmp_path, path)
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def refine_haerae():
    path = os.path.join(CLEANED_DIR, "haerae_synthetic.jsonl")
    tmp_path = path + ".tmp"
    print("\n>>> [5/5] HAERAE 학술·교육 종합(haerae_synthetic.jsonl) 스팸/오염 필터링 시작...")
    
    docs_in = docs_out = 0
    dropped_cn = dropped_spam = 0
    chars_before = chars_after = 0
    
    t0 = time.time()
    with open(path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for idx, line in enumerate(fin):
            docs_in += 1
            item = json.loads(line)
            t = item["text"]
            chars_before += len(t)
            
            # 필터 1: 중국어 간체자 3자 이상 탈락
            if len(SIMPLIFIED_CHINESE.findall(t)) >= 3:
                dropped_cn += 1
                continue
                
            # 필터 2: 도박/스팸 키워드 탈락
            if PAT_SPAM_KEYWORDS.search(t):
                dropped_spam += 1
                continue
                
            # HTML 태그 제거
            t = PAT_HTML_TAGS.sub("", t)
            # 메타 프롬프트 제거
            t = PAT_HAERAE_PROMPT.sub("", t)
            # 각주 번호 정리
            t = PAT_FOOTNOTE_NUMS.sub("", t)
            # 한자 괄호 정제
            t = HANJA_PAREN.sub(r"\1", t)
            
            t = MULTI_SP.sub(" ", t)
            t = MULTI_NL.sub("\n\n", t).strip()
            
            if len(t) < 80:
                continue
                
            chars_after += len(t)
            item["text"] = t
            item["n_chars"] = len(t)
            item["n_words"] = len(t.split())
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            docs_out += 1
            
            if docs_in % 200000 == 0:
                print(f"    {docs_in:,}편 처리 중... (현재 생존: {docs_out:,}편, 탈락_중국어: {dropped_cn:,}, 탈락_스팸: {dropped_spam:,})")
                
    os.replace(tmp_path, path)
    elapsed = time.time() - t0
    print(f"  완료: {docs_in:,}편 -> {docs_out:,}편 ({elapsed:.1f}s)")
    print(f"  탈락: 중국어 간체 오염 {dropped_cn:,}편, 도박/스팸 {dropped_spam:,}편")
    print(f"  글자 수: {chars_before:,}자 -> {chars_after:,}자")


def main():
    t_start = time.time()
    print("=" * 65)
    print("AGY 한국어 코퍼스 고도화 정제(품질 개선) 파이프라인 가동")
    print("=" * 65)
    
    refine_novels()
    refine_csat()
    refine_sillok()
    refine_law()
    refine_haerae()
    
    total_time = time.time() - t_start
    print("\n" + "=" * 65)
    print(f"전체 코퍼스 고도화 정제 완료! (총 소요 시간: {total_time / 60:.1f}분)")
    print("=" * 65)


if __name__ == "__main__":
    main()
