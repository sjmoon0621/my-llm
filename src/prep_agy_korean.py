"""data/agy-korean/raw/ 내 한국 문학/소설 텍스트 정제 파이프라인.

수집된 다양한 소스(위키문헌, KNoTE XML, HWP 1·2, PDF)를 파싱하고
모델 사전학습(Pretraining) 및 토크나이저 학습에 적합한 형태로 정제합니다.

출력:
  - data/agy-korean/cleaned/novels.jsonl   (작품 단위 JSONL)
  - data/agy-korean/cleaned/corpus.txt    (<|endoftext|>로 구분된 순수 텍스트)
  - data/agy-korean/cleaned/summary.json   (정제 통계 메타데이터)
"""
import glob
import json
import os
import re
import struct
import subprocess
import unicodedata
import zlib
import xml.etree.ElementTree as ET
import olefile

RAW_DIR = "data/agy-korean/raw"
CLEANED_DIR = "data/agy-korean/cleaned"
JSONL_OUT = os.path.join(CLEANED_DIR, "novels.jsonl")
CORPUS_OUT = os.path.join(CLEANED_DIR, "corpus.txt")
SUMMARY_OUT = os.path.join(CLEANED_DIR, "summary.json")

# 정규화 및 노이즈 정규식
ZW = re.compile(r"[​‌‍﻿\ufeff]")
MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
PAGE_NUM = re.compile(r"^\s*-\s*\d+\s*-\s*$", re.M)
WIKI_REF = re.compile(r"\[\d+\]")
HWP_ARTIFACTS = re.compile(r"[磀窈澘脤牔觌箼蕸泈簌艬聠縘暘烈褈牨潼櫴秄壴蒴婬異桴瞸而焜皤䍐猰楬滔偌揔縠瓠曰瘴暤玨繄杠洼嬼檀昬歈徐]")


SURROGATES = re.compile(r"[\ud800-\udfff]")


def clean_text(text: str) -> str:
    """텍스트 정제: NFC 정규화, 제어문자 및 불필요한 공백/개행 정리."""
    if not text:
        return ""
    # 유니코드 대행 문자(surrogate) 제거
    text = SURROGATES.sub("", text)
    text = text.encode("utf-8", "ignore").decode("utf-8", "ignore")
    # 유니코드 정규화
    text = unicodedata.normalize("NFC", text)
    # 제로위드 공백 및 특수 제어문자 제거
    text = ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    # HWP 잔여 특수문자 제거
    text = HWP_ARTIFACTS.sub("", text)
    # 위키문헌 각주 번호 [1], [2] 제거
    text = WIKI_REF.sub("", text)
    # 페이지 번호 (- 123 -) 제거
    text = PAGE_NUM.sub("", text)
    
    # 줄 단위 공백 정리
    lines = [MULTI_SP.sub(" ", line.strip()) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # 3개 이상의 빈 줄 -> 2개로 축소
    cleaned = MULTI_NL.sub("\n\n", cleaned).strip()
    return cleaned


def normalize_title(title: str) -> str:
    """중복 검출용 제목 정규화 (괄호 한자, 공백 등 제거)."""
    # 괄호 및 괄호 내용 제거 (예: 등신불(等身佛) -> 등신불, 감자 (소설) -> 감자)
    t = re.sub(r"\(.*?\)|\[.*?\]", "", title)
    # 공백 및 특수문자 제거
    t = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", t).strip()
    return t


def normalize_author(author: str) -> str:
    """중복 검출용 작가명 정규화."""
    a = re.sub(r"\(.*?\)|\[.*?\]", "", author)
    a = re.sub(r"[^\w가-힣a-zA-Z0-9]", "", a).strip()
    return a


# ─────────────────────────────────────────────────────────────
# 1. HWP 5.x 파서
# ─────────────────────────────────────────────────────────────
def extract_hwp_text(path: str) -> str:
    """HWP 5.x Section 스트림 파싱하여 텍스트 추출."""
    ole = olefile.OleFileIO(path)
    sections = [s for s in ole.listdir() if s[0] == "BodyText" and s[1].startswith("Section")]
    extracted_texts = []
    
    for s in sections:
        data = ole.openstream(s).read()
        try:
            data = zlib.decompress(data, -15)
        except Exception:
            try:
                data = zlib.decompress(data)
            except Exception:
                pass
        
        offset = 0
        while offset < len(data):
            if offset + 4 > len(data):
                break
            header = struct.unpack_from("<I", data, offset)[0]
            tag = header & 0x3ff
            size = (header >> 20) & 0xfff
            offset += 4
            if size == 0xfff:
                if offset + 4 > len(data):
                    break
                size = struct.unpack_from("<I", data, offset)[0]
                offset += 4
            
            payload = data[offset:offset+size]
            offset += size
            
            if tag == 67:  # HWPTAG_PARA_TEXT
                chars = []
                p_offset = 0
                while p_offset < len(payload):
                    if p_offset + 2 > len(payload):
                        break
                    code = struct.unpack_from("<H", payload, p_offset)[0]
                    p_offset += 2
                    if code in (1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23):
                        p_offset += 14
                    elif code in (4, 5, 6, 7, 8, 9, 19, 20):
                        pass
                    elif code in (10, 13):
                        chars.append("\n")
                    elif code in (30, 31):
                        chars.append(" ")
                    elif code < 32:
                        pass
                    else:
                        chars.append(chr(code))
                line = "".join(chars).strip()
                if line:
                    extracted_texts.append(line)
    return "\n".join(extracted_texts)


def parse_hwp_novels(path: str, source_tag: str):
    """HWP 텍스트에서 목차 및 작품 경계를 인식하여 개별 소설 추출."""
    print(f"[{source_tag}] HWP 파싱 중: {path}")
    raw_text = extract_hwp_text(path)
    lines = raw_text.splitlines()

    # 1. 목차 파싱 (상위 150줄 내에서 N. 제목 / 작가 탐색)
    toc_items = []
    body_start_line = 0
    for i, l in enumerate(lines[:150]):
        m = re.match(r"^(\d+)\.\s*(.*?)\s*/\s*([^\t\n\r]+)", l)
        if m:
            num = int(m.group(1))
            t = m.group(2).strip()
            a = re.sub(r"[^\w\s가-힣a-zA-Z]", "", m.group(3)).strip()
            toc_items.append((num, t, a))
            body_start_line = i + 1

    print(f"  -> 목차 발견: {len(toc_items)}편")

    # 2. 본문에서 각 소설 헤더 위치 찾기
    # 본문 헤더 패턴: '제목 / 작가'
    header_indices = []
    for num, title, author in toc_items:
        clean_t = re.sub(r"\(.*?\)", "", title).strip()
        found_idx = None
        for idx in range(body_start_line, len(lines)):
            line = lines[idx]
            if ("/" in line or "·" in line) and (clean_t in line) and (author[:2] in line):
                found_idx = idx
                break
        if found_idx is not None:
            header_indices.append((found_idx, title, author))

    # 정렬
    header_indices.sort(key=lambda x: x[0])
    
    novels = []
    for i, (start_idx, title, author) in enumerate(header_indices):
        end_idx = header_indices[i+1][0] if i+1 < len(header_indices) else len(lines)
        novel_lines = lines[start_idx+1:end_idx]
        text = "\n".join(novel_lines).strip()
        cleaned = clean_text(text)
        if len(cleaned) >= 500:
            novels.append({
                "title": re.sub(r"\(.*?\)", "", title).strip(),
                "original_title": title,
                "author": author,
                "source": source_tag,
                "text": cleaned,
                "n_chars": len(cleaned)
            })

    print(f"  -> 추출 완료: {len(novels)}편")
    return novels


# ─────────────────────────────────────────────────────────────
# 2. PDF 파서
# ─────────────────────────────────────────────────────────────
def parse_pdf_novels(pdf_path: str):
    """PDF 파일(짬 날 때 읽기 좋은 현대 소설 단편 모음.pdf)에서 9편 추출."""
    print(f"[pdf] PDF 파싱 중: {pdf_path}")
    res = subprocess.run(["pdftotext", pdf_path, "-"], capture_output=True, text=True)
    raw_text = res.stdout
    lines = raw_text.splitlines()

    pdf_works = [
        ("우상의 눈물", "전상국"),
        ("사하촌",     "김정한"),
        ("복덕방",     "이태준"),
        ("역마",       "김동리"),
        ("두 파산",   "염상섭"),
        ("유예",       "이호철"),
        ("큰 산",     "이호철"),
        ("꺼삐딴 리", "전광용"),
        ("오발탄",     "이범선"),
    ]

    # 각 작품 헤더 라인 찾기
    found_sections = []
    for title, author in pdf_works:
        clean_t = title.replace(" ", "")
        for idx, line in enumerate(lines):
            l = line.strip().replace(" ", "")
            # 목차(앞부분) 제외하고 단독 제목 라인
            if idx > 15 and (l == clean_t or l.startswith(clean_t + "(")):
                # 다음 몇 줄 내에 작가명이 있거나 본문 시작인지 확인
                next_few = " ".join(lines[idx+1:idx+4])
                if author in next_few or len(line.strip()) < 25:
                    found_sections.append((idx, title, author))
                    break

    found_sections.sort(key=lambda x: x[0])
    novels = []
    for i, (start_idx, title, author) in enumerate(found_sections):
        end_idx = found_sections[i+1][0] if i+1 < len(found_sections) else len(lines)
        # 시작 줄 다음 1~2줄(작가명 라인) 건너뛰기
        chunk_lines = lines[start_idx+1:end_idx]
        if chunk_lines and author in chunk_lines[0]:
            chunk_lines = chunk_lines[1:]
        text = "\n".join(chunk_lines).strip()
        cleaned = clean_text(text)
        if len(cleaned) >= 500:
            novels.append({
                "title": title,
                "original_title": title,
                "author": author,
                "source": "pdf_collection",
                "text": cleaned,
                "n_chars": len(cleaned)
            })

    print(f"  -> PDF 추출 완료: {len(novels)}편")
    return novels


# ─────────────────────────────────────────────────────────────
# 3. KNoTE XML 파서
# ─────────────────────────────────────────────────────────────
def parse_knote_novels(knote_dir: str):
    """KNoTE TEI/XML 파일들에서 본문 추출."""
    print(f"[knote] KNoTE XML 파싱 중: {knote_dir}")
    novels = []
    xml_files = sorted(glob.glob(os.path.join(knote_dir, "*.xml")))
    
    # 챕터로 나뉜 소설(예: 마인27장.xml, 청춘극장2권23장.xml) 묶기 위한 사전
    chapter_groups = {}

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # 메타데이터 추출
            title_elem = root.find(".//title")
            raw_title = title_elem.text.strip() if (title_elem is not None and title_elem.text) else os.path.splitext(os.path.basename(xml_path))[0]
            
            # 작가 추출
            author = "미상"
            author_elem = root.find(".//author")
            if author_elem is not None and author_elem.text:
                author = author_elem.text.strip()
            else:
                author_elem = root.find(".//authors/author")
                if author_elem is not None and author_elem.text:
                    author = author_elem.text.strip()

            # 본문 텍스트 추출: paragraph 태그 또는 p 태그
            p_elems = root.findall(".//paragraph")
            if not p_elems:
                p_elems = root.findall(".//p")
            
            if p_elems:
                paras = [p.text.strip() for p in p_elems if p.text and p.text.strip()]
                text = "\n\n".join(paras)
            else:
                text = "".join(root.itertext())

            cleaned = clean_text(text)
            if len(cleaned) < 200:
                continue

            # 챕터/권 분할 감지 (예: 마인27장, 청춘극장2권23장, 운현궁의_봄제17장 등)
            base_name = os.path.splitext(os.path.basename(xml_path))[0]
            m = re.match(r"^(.*?)(?:제)?(\d+장|\d+권.*|\d+)$", base_name)
            if m:
                base_title = m.group(1).rstrip("_").replace("_", " ")
                if base_title not in chapter_groups:
                    chapter_groups[base_title] = {"author": author, "parts": []}
                chapter_groups[base_title]["parts"].append((base_name, cleaned))
            else:
                novels.append({
                    "title": raw_title.replace("_", " "),
                    "original_title": raw_title,
                    "author": author,
                    "source": "knote",
                    "text": cleaned,
                    "n_chars": len(cleaned)
                })
        except Exception as e:
            print(f"  [warn] parse XML {xml_path} failed: {e}")

    # 묶인 챕터형 작품 추가 (파일명 정렬로 순서 보장)
    for base_title, data in chapter_groups.items():
        data["parts"].sort(key=lambda x: x[0])
        combined_text = "\n\n".join(p[1] for p in data["parts"])
        novels.append({
            "title": base_title,
            "original_title": base_title,
            "author": data["author"],
            "source": "knote",
            "text": combined_text,
            "n_chars": len(combined_text)
        })

    print(f"  -> KNoTE 추출 완료: {len(novels)}편")
    return novels


# ─────────────────────────────────────────────────────────────
# 4. 위키문헌 파서
# ─────────────────────────────────────────────────────────────
def parse_wikisource_novels(wiki_dir: str):
    """data/agy-korean/raw/wikisource/ 디렉토리 내 텍스트 파싱."""
    print(f"[wikisource] 위키문헌 텍스트 파싱 중: {wiki_dir}")
    novels = []
    
    # 챕터별로 분리된 작품을 묶기 위한 그룹 (예: 상록수/01 -> 상록수)
    chapter_groups = {}

    for root_dir, dirs, files in os.walk(wiki_dir):
        author = os.path.basename(root_dir)
        if author in ("wikisource", "raw"):
            continue
        for f in files:
            if not f.endswith(".txt"):
                continue
            path = os.path.join(root_dir, f)
            title = os.path.splitext(f)[0]
            with open(path, "r", encoding="utf-8", errors="ignore") as fp:
                content = fp.read()
            
            cleaned = clean_text(content)
            if len(cleaned) < 300:
                continue

            # 챕터 분할 감지 (예: 상록수_01 또는 만세전_1)
            m = re.match(r"^(.*?)[\/_](\d+)$", title)
            if m:
                base_title = m.group(1)
                part_num = int(m.group(2))
                key = (author, base_title)
                if key not in chapter_groups:
                    chapter_groups[key] = []
                chapter_groups[key].append((part_num, cleaned))
            else:
                novels.append({
                    "title": title.replace("_", " "),
                    "original_title": title,
                    "author": author,
                    "source": "wikisource",
                    "text": cleaned,
                    "n_chars": len(cleaned)
                })

    # 챕터형 작품들을 순서대로 결합
    for (author, base_title), parts in chapter_groups.items():
        parts.sort(key=lambda x: x[0])
        combined = "\n\n".join(p[1] for p in parts)
        novels.append({
            "title": base_title.replace("_", " "),
            "original_title": base_title,
            "author": author,
            "source": "wikisource",
            "text": combined,
            "n_chars": len(combined)
        })

    print(f"  -> 위키문헌 추출 완료: {len(novels)}편")
    return novels


# ─────────────────────────────────────────────────────────────
# 5. 통합 및 중복 제거
# ─────────────────────────────────────────────────────────────
def deduplicate_and_merge(all_novels):
    """작품 중복 감지 및 고품질 버전 채택."""
    print("\n=== 데이터 통합 및 중복 제거 시작 ===")
    print(f"통합 대상 원시 작품 수: {len(all_novels)}편")

    # 우선순위: knote > wikisource > hwp1 > hwp2 > pdf
    PRIORITY = {
        "knote": 5,
        "wikisource": 4,
        "hwp1": 3,
        "hwp2": 2,
        "pdf_collection": 1
    }

    by_key = {}
    dedup_count = 0

    for item in all_novels:
        c_title = normalize_title(item["title"])
        c_author = normalize_author(item["author"])
        
        # 키 생성: (저자, 제목)
        key = (c_author, c_title)
        
        if key not in by_key:
            item["other_sources"] = []
            by_key[key] = item
        else:
            dedup_count += 1
            existing = by_key[key]
            existing["other_sources"].append(item["source"])
            
            # 교체 여부 판단:
            # 1. 길이가 현저히 더 길면(1.3배 이상) 긴 쪽 채택 (더 완전한 판본)
            # 2. 길이가 비슷하면 우선순위 높은 출처 채택
            ratio = item["n_chars"] / max(existing["n_chars"], 1)
            if ratio > 1.3:
                item["other_sources"] = existing.get("other_sources", []) + [existing["source"]]
                by_key[key] = item
            elif ratio > 0.7:
                if PRIORITY.get(item["source"], 0) > PRIORITY.get(existing["source"], 0):
                    item["other_sources"] = existing.get("other_sources", []) + [existing["source"]]
                    by_key[key] = item

    merged_list = list(by_key.values())
    # 정렬: 작가명순 -> 제목순
    merged_list.sort(key=lambda x: (x["author"], x["title"]))
    
    # ID 부여
    for idx, item in enumerate(merged_list, 1):
        item["id"] = idx
        item["n_words"] = len(item["text"].split())

    print(f"중복 제거: {dedup_count}편 통합됨 -> 최종 고유 작품: {len(merged_list)}편")
    return merged_list


def main():
    os.makedirs(CLEANED_DIR, exist_ok=True)
    all_novels = []

    # 1. HWP 파일들
    hwp1_path = os.path.join(RAW_DIR, "현대소설 텍스트 1.hwp")
    if os.path.exists(hwp1_path):
        all_novels.extend(parse_hwp_novels(hwp1_path, "hwp1"))

    hwp2_path = os.path.join(RAW_DIR, "현대소설 텍스트 2.hwp")
    if os.path.exists(hwp2_path):
        all_novels.extend(parse_hwp_novels(hwp2_path, "hwp2"))

    # 2. PDF 파일
    pdf_path = os.path.join(RAW_DIR, "짬 날 때 읽기 좋은 현대 소설 단편 모음.pdf")
    if os.path.exists(pdf_path):
        all_novels.extend(parse_pdf_novels(pdf_path))

    # 3. KNoTE XML 파일들
    knote_dir = os.path.join(RAW_DIR, "knote")
    if os.path.exists(knote_dir):
        all_novels.extend(parse_knote_novels(knote_dir))

    # 4. 위키문헌 텍스트 파일들
    wiki_dir = os.path.join(RAW_DIR, "wikisource")
    if os.path.exists(wiki_dir):
        all_novels.extend(parse_wikisource_novels(wiki_dir))

    # 5. 중복 제거 및 최종 정제
    final_novels = deduplicate_and_merge(all_novels)

    # 6. JSONL 출력
    total_chars = 0
    total_words = 0
    author_counts = {}
    source_counts = {}

    with open(JSONL_OUT, "w", encoding="utf-8", errors="ignore") as f_jsonl, \
         open(CORPUS_OUT, "w", encoding="utf-8", errors="ignore") as f_corpus:
        for novel in final_novels:
            # 모든 문자열 필드에서 surrogate 안전 정제
            for k in ["title", "original_title", "author", "source", "text"]:
                if k in novel and isinstance(novel[k], str):
                    novel[k] = SURROGATES.sub("", novel[k]).encode("utf-8", "ignore").decode("utf-8")
            if "other_sources" in novel:
                novel["other_sources"] = [SURROGATES.sub("", s) for s in novel["other_sources"]]

            # JSONL 저장
            f_jsonl.write(json.dumps(novel, ensure_ascii=False) + "\n")
            
            # 단일 코퍼스 텍스트 저장 (<|endoftext|> 구분자)
            header = f"# {novel['title']} - {novel['author']}\n\n"
            f_corpus.write(header + novel["text"] + "\n\n<|endoftext|>\n\n")

            total_chars += novel["n_chars"]
            total_words += novel["n_words"]
            author_counts[novel["author"]] = author_counts.get(novel["author"], 0) + 1
            source_counts[novel["source"]] = source_counts.get(novel["source"], 0) + 1

    # 7. 통계 메타데이터 저장
    summary = {
        "total_works": len(final_novels),
        "total_characters": total_chars,
        "total_words": total_words,
        "characters_per_work_mean": round(total_chars / max(len(final_novels), 1), 1),
        "source_distribution": source_counts,
        "top_authors": sorted(author_counts.items(), key=lambda x: x[1], reverse=True)[:20],
        "output_files": {
            "jsonl": JSONL_OUT,
            "corpus_txt": CORPUS_OUT
        }
    }

    with open(SUMMARY_OUT, "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, ensure_ascii=False, indent=2)

    print("\n" + "=" * 50)
    print(" 정제 완료 요약 보고서 ")
    print("=" * 50)
    print(f"총 정제 작품 수: {len(final_novels):,}편")
    print(f"총 글자 수:     {total_chars:,}자 ({total_chars / 1e6:.2f}M chars)")
    print(f"총 단어 수:     {total_words:,}단어")
    print(f"출처별 분포:     {source_counts}")
    print("상위 작가별 작품 수:")
    for auth, cnt in summary["top_authors"][:10]:
        print(f"  - {auth}: {cnt}편")
    print(f"\n산출물:")
    print(f"  1. JSONL:      {JSONL_OUT}")
    print(f"  2. 학습용 코퍼스: {CORPUS_OUT}")
    print(f"  3. 요약 통계:   {SUMMARY_OUT}")
    print("=" * 50)


if __name__ == "__main__":
    main()
