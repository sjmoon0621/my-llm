"""저작권 만료 한국 근현대 소설 및 문학 텍스트 수집 스크립트.

출처:
  1. 위키문헌(Wikisource 한국어: ko.wikisource.org)
     - 저작권 보호기간(사후 50년/70년)이 만료된 한국 근현대 문학 작품
  2. KNoTE (한국학중앙연구원 AKS-DHLAB)
     - 한국 근대소설 33편 TEI XML

저장 위치:
  data/agy-korean/raw/wikisource/
  data/agy-korean/raw/knote/
"""
import json
import os
import re
import sys
import time
import requests
from bs4 import BeautifulSoup

RAW_DIR = "data/agy-korean/raw"
WIKI_DIR = os.path.join(RAW_DIR, "wikisource")
KNOTE_DIR = os.path.join(RAW_DIR, "knote")

HEADERS = {
    "User-Agent": "MyLLMKoreanLiteratureScraper/1.0 (https://github.com/my-llm; bot@example.com)"
}
WIKI_API = "https://ko.wikisource.org/w/api.php"

# 사후 50년/70년 경과하여 저작권이 확실히 만료된 대표 한국 근현대 작가 목록
EXPIRED_AUTHORS = [
    ("김유정", "1908-1937"),
    ("현진건", "1900-1943"),
    ("이상",   "1910-1937"),
    ("나도향", "1902-1926"),
    ("이효석", "1907-1942"),
    ("김동인", "1900-1951"),
    ("채만식", "1902-1950"),
    ("이광수", "1892-1950"),
    ("심훈",   "1901-1936"),
    ("강경애", "1906-1944"),
    ("방정환", "1899-1931"),
    ("계용묵", "1904-1961"),
    ("최서해", "1901-1932"),
    ("김소월", "1902-1934"),
    ("한용운", "1879-1944"),
    ("윤동주", "1917-1945"),
    ("나혜석", "1896-1948"),
    ("김사량", "1914-1950"),
    ("백신애", "1908-1939"),
    ("이인직", "1862-1916"),
    ("이해조", "1869-1927"),
    ("최찬식", "1881-1951"),
    ("안국선", "1878-1926"),
    ("조명희", "1894-1938"),
    ("김남천", "1911-1953"),
    ("지하련", "1912-1960"),
    ("주요섭", "1902-1972"), # 1972년이나 위키문헌에 만료/자유이용 저작물 수록
]


def fetch_author_work_titles(author_name):
    """저자 페이지 또는 저자 분류에서 작품 제목 목록을 추출."""
    titles = set()
    
    # 1. 저자 페이지의 링크 조회
    params = {
        "action": "parse",
        "page": f"저자:{author_name}",
        "prop": "links",
        "format": "json"
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15).json()
        for link in r.get("parse", {}).get("links", []):
            if link.get("ns") == 0:  # 본문 네임스페이스
                title = link.get("*", "")
                if title and not title.startswith("저자:") and not title.startswith("분류:"):
                    titles.add(title)
    except Exception as e:
        print(f"  [warn] parse 저자:{author_name} failed: {e}")

    # 2. 분류:{author_name}의 작품 카테고리 조회
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"분류:{author_name}의 작품",
        "cmlimit": "500",
        "format": "json"
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15).json()
        for item in r.get("query", {}).get("categorymembers", []):
            if item.get("ns") == 0:
                titles.add(item["title"])
    except Exception as e:
        print(f"  [warn] query 분류:{author_name}의 작품 failed: {e}")

    return sorted(titles)


def fetch_category_works(category_name):
    """카테고리 내 작품 제목 목록 조회."""
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category_name,
        "cmlimit": "500",
        "format": "json"
    }
    titles = []
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15).json()
        for item in r.get("query", {}).get("categorymembers", []):
            if item.get("ns") == 0:
                titles.append(item["title"])
    except Exception as e:
        print(f"  [warn] query {category_name} failed: {e}")
    return titles


def fetch_wikisource_page_content(title):
    """위키문헌 페이지에서 순수 본문 텍스트 추출."""
    params = {
        "action": "parse",
        "page": title,
        "prop": "text",
        "format": "json"
    }
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15).json()
        if "parse" not in r:
            return None
        html = r["parse"]["text"]["*"]
        soup = BeautifulSoup(html, "html.parser")

        # 네비게이션, 라이선스 배너, 머리말/꼬리말 등 불필요한 메타 태그 제거
        for sel in [
            ".ws-noexport", ".headerContainer", ".navigation", ".sister-projects",
            ".license-container", ".mw-editsection", "table", "style", "script"
        ]:
            for tag in soup.select(sel):
                tag.decompose()

        # 본문 문단 추출
        paragraphs = []
        for elem in soup.find_all(["p", "div", "h2", "h3", "h4"]):
            # 불필요한 레이아웃 컨테이너 div 스킵
            if elem.name == "div" and not elem.get("class"):
                # 직계 텍스트가 없고 하위 자식만 있는 경우 스킵
                if not any(isinstance(c, str) and c.strip() for c in elem.children):
                    continue
            txt = elem.get_text().strip()
            if txt:
                paragraphs.append(txt)

        text = "\n\n".join(paragraphs).strip()
        return text
    except Exception as e:
        print(f"  [error] fetch page '{title}' failed: {e}")
        return None


def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>| ]', "_", name)


def download_wikisource_corpus():
    """위키문헌에서 저작권 만료 한국 문학 수집."""
    os.makedirs(WIKI_DIR, exist_ok=True)
    total_downloaded = 0
    total_chars = 0
    metadata_records = []

    print("=== 1. 위키문헌 작가별 작품 수집 시작 ===")
    for author, era in EXPIRED_AUTHORS:
        author_dir = os.path.join(WIKI_DIR, sanitize_filename(author))
        os.makedirs(author_dir, exist_ok=True)
        
        work_titles = fetch_author_work_titles(author)
        print(f"[{author} ({era})] 발견된 작품: {len(work_titles)}편")
        
        author_count = 0
        for title in work_titles:
            # 하위 챕터 (예: 상록수/01 등)의 경우 슬래시 처리
            safe_title = sanitize_filename(title)
            file_path = os.path.join(author_dir, f"{safe_title}.txt")
            
            # 이미 다운로드되어 있고 크기가 충분하면 스킵
            if os.path.exists(file_path) and os.path.getsize(file_path) > 100:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                total_downloaded += 1
                total_chars += len(content)
                metadata_records.append({
                    "title": title,
                    "author": author,
                    "file_path": file_path,
                    "n_chars": len(content),
                    "source": "wikisource"
                })
                continue

            content = fetch_wikisource_page_content(title)
            if not content or len(content) < 150:
                continue  # 목차 페이지만 있거나 빈 페이지 스킵

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            
            author_count += 1
            total_downloaded += 1
            total_chars += len(content)
            metadata_records.append({
                "title": title,
                "author": author,
                "file_path": file_path,
                "n_chars": len(content),
                "source": "wikisource"
            })
            time.sleep(0.1)  # 서버 부하 방지
            
        print(f"  -> {author}: {author_count}편 신규 다운로드 완료")

    # 추가 카테고리 (신소설 및 한국의 소설)
    print("\n=== 2. 위키문헌 소설/신소설 카테고리 수집 ===")
    misc_dir = os.path.join(WIKI_DIR, "기타_소설")
    os.makedirs(misc_dir, exist_ok=True)
    category_titles = set(fetch_category_works("분류:한국의 소설") + fetch_category_works("분류:신소설"))
    
    # 이미 다운로드된 제목 제외
    existing_titles = {m["title"] for m in metadata_records}
    for title in category_titles:
        if title in existing_titles or "/" in title:
            continue
        safe_title = sanitize_filename(title)
        file_path = os.path.join(misc_dir, f"{safe_title}.txt")
        
        if os.path.exists(file_path) and os.path.getsize(file_path) > 100:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            total_downloaded += 1
            total_chars += len(content)
            metadata_records.append({
                "title": title,
                "author": "미상/기타",
                "file_path": file_path,
                "n_chars": len(content),
                "source": "wikisource"
            })
            continue

        content = fetch_wikisource_page_content(title)
        if not content or len(content) < 200:
            continue

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        total_downloaded += 1
        total_chars += len(content)
        metadata_records.append({
            "title": title,
            "author": "미상/기타",
            "file_path": file_path,
            "n_chars": len(content),
            "source": "wikisource"
        })
        time.sleep(0.1)

    # 메타데이터 인덱스 저장
    meta_path = os.path.join(WIKI_DIR, "index.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, ensure_ascii=False, indent=2)

    print(f"\n[위키문헌 수집 완료] 총 {total_downloaded}편, {total_chars:,}자 (index.json 저장)")


def download_knote_corpus():
    """한국학중앙연구원 KNoTE 한국 근대소설 33편 XML 수집."""
    os.makedirs(KNOTE_DIR, exist_ok=True)
    print("\n=== 3. KNoTE (한국학중앙연구원 근대소설 33편) 수집 시작 ===")
    api_url = "https://api.github.com/repos/AKS-DHLAB/KNoTE/contents/rawdata"
    try:
        r = requests.get(api_url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            print(f"  [warn] KNoTE GitHub API failed: {r.status_code}")
            return
        files = r.json()
        count = 0
        total_chars = 0
        for f in files:
            name = f["name"]
            if not name.endswith(".xml"):
                continue
            download_url = f.get("download_url")
            if not download_url:
                continue
            dest_path = os.path.join(KNOTE_DIR, name)
            if not os.path.exists(dest_path) or os.path.getsize(dest_path) == 0:
                resp = requests.get(download_url, headers=HEADERS, timeout=15)
                with open(dest_path, "wb") as out:
                    out.write(resp.content)
                time.sleep(0.05)
            count += 1
            total_chars += os.path.getsize(dest_path)
        print(f"[KNoTE 수집 완료] 총 {count}개 XML 파일 ({total_chars:,} bytes)")
    except Exception as e:
        print(f"  [error] KNoTE 수집 중 오류: {e}")


def main():
    print(f"저작권 만료 한국 문학 다운로더 시작 -> {RAW_DIR}")
    download_wikisource_corpus()
    download_knote_corpus()
    print("\n모든 다운로드 작업 완료!")


if __name__ == "__main__":
    main()
