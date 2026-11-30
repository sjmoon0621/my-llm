"""한국어 위키 공식 덤프(XML 위키텍스트) -> 문서 JSONL — 하네스 RAG 색인용 (2026-10-16)

    .venv/bin/python -u src/prep_kowiki_dump.py --limit 3000          # 1~2분 점검
    .venv/bin/python -u src/prep_kowiki_dump.py                       # 전체

입력: data/raw/kowiki_20261001/kowiki-20261001-pages-articles-multistream.xml.bz2
출력: data/cleaned/kowiki_20261001/wiki_ko.jsonl   (한 줄 = 문서 한 편, harness/src/index.py --wiki 로 색인)
      같은 폴더 wiki_ko_lists.jsonl  (목록·표로 뺀 문서 — 판정을 바꾸면 재파싱 없이 되살린다)
      같은 폴더 report.json  (거른 이유별 문서 수)

prep_wiki.py(사전학습용)와 다른 점 — 운영자 결정 2026-10-16
| | prep_wiki.py (사전학습) | 이 파일 (RAG) |
|---|---|---|
| 원천 | HF wikimedia/wikipedia 20231101 (이미 텍스트) | 공식 덤프 20261001 (위키텍스트) |
| 짧은 문서 | 1,500자 미만 제외 — 원본의 88% | **전부 포함.** 개체 질문("칼슘 원소기호")의 답이 토막글에 있다 |
| 목록·표 위주 | 제외 | 제외 (제목이 '…목록'이거나, 1,500자 이상에서 is_prose가 거름) |
| 동음이의 문서 | (원천에서 이미 빠짐) | 제외. 링크 나열이라 검색 잡음 |
본문 정리는 prep_wiki.clean을 그대로 쓴다 (꼬리 절·절 제목 줄·목록 줄 제거).

위키텍스트 -> 텍스트는 mwparserfromhell (HF wikimedia/wikipedia를 만든 도구와 같다).
틀 {{...}} 은 통째로 버리므로 **인포박스 수치(높이·인구 등)는 빠진다.** 본문 문장에 없는 값은 검색되지 않는다.
각주 <ref>, 표 {| |}, 파일·분류 링크도 버린다 — 남기면 출처 서지와 표 셀 조각이 문단으로 섞인다.
틀을 지운 자리에 남는 빈 괄호 `대한민국()`, `(歌手, )`는 정리한다 (HF 데이터셋에도 있던 흔적).

점검(앞 3,000편, 2026-10-16): is_prose는 날짜·연도 문서(`1월 1일`, `2002년`)를 맞게 거르지만
`문소리`(출연작 목록), `거리 공간`(수식이 빠져 줄이 짧아짐) 같은 산문 문서도 걸린다 — 그래서 버리지 않고 따로 둔다.

XML 해석과 bz2 풀기는 한 프로세스, 위키텍스트 변환은 --workers개 프로세스가 나눠 한다 (변환이 병목).
"""
import argparse
import bz2
import collections
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_wiki import clean, is_prose                      # noqa: E402

DUMP = 'data/raw/kowiki_20261001/kowiki-20261001-pages-articles-multistream.xml.bz2'
OUT = 'data/cleaned/kowiki_20261001/wiki_ko.jsonl'

DISAMB = re.compile(r'\{\{\s*(동음이의|disambig|Disambig|동명이인)', re.I)
REF = re.compile(r'<ref[^>/]*/>|<ref[^>]*>.*?</ref>', re.S | re.I)
COMMENT = re.compile(r'<!--.*?-->', re.S)
EMPTY_PAREN = re.compile(r'\(\s*[,;·]?\s*\)')
PAREN_TAIL = re.compile(r'\s*[,;]\s*\)')
PAREN_HEAD = re.compile(r'\(\s*[,;]\s*')
DROP_LINK = ('파일:', '그림:', '이미지:', 'file:', 'image:', '분류:', 'category:')
DROP_TAG = {'table', 'ref', 'references', 'gallery', 'math', 'chem', 'score', 'timeline',
            'syntaxhighlight', 'source', 'pre', 'templatedata', 'mapframe', 'graph'}


def to_text(wikitext):
    import mwparserfromhell as mw
    code = mw.parse(COMMENT.sub('', REF.sub('', wikitext)))
    for node in code.filter_wikilinks():
        if str(node.title).strip().lower().startswith(DROP_LINK):
            try:
                code.remove(node)
            except ValueError:                           # 이미 지운 링크 안에 있던 링크
                pass
    for node in code.filter_tags():
        if str(node.tag).strip().lower() in DROP_TAG:
            try:
                code.remove(node)
            except ValueError:
                pass
    return code.strip_code(normalize=True, collapse=True)


def convert(page):
    """(id, title, wikitext) -> (판정, 문서 dict 또는 None)."""
    pid, title, wt = page
    if DISAMB.search(wt):
        return '동음이의', None
    raw = to_text(wt)
    raw = PAREN_HEAD.sub('(', PAREN_TAIL.sub(')', EMPTY_PAREN.sub('', raw)))
    text = clean(raw, 'ko')
    if not text:
        return '본문 없음', None
    doc = dict(lang='ko', id=pid, title=title, text=text, n_chars=len(text))
    if title.endswith('목록') or (len(text) >= 1500 and not is_prose(text)):
        return '목록·표 위주', doc
    return '통과', doc


def pages(path, stat, limit):
    """덤프에서 본문 이름공간(ns 0)·넘겨주기 아닌 문서만 (id, title, wikitext)로."""
    ns_uri = None
    n = 0
    ctx = ET.iterparse(bz2.open(path, 'rb'), events=('start', 'end'))
    _, root = next(ctx)
    ns_uri = root.tag[:root.tag.index('}') + 1] if root.tag.startswith('{') else ''
    for ev, el in ctx:
        if ev != 'end' or el.tag != ns_uri + 'page':
            continue
        stat['전체 페이지'] += 1
        ns = el.findtext(ns_uri + 'ns')
        if ns != '0':
            stat['본문 아님(ns≠0)'] += 1
        elif el.find(ns_uri + 'redirect') is not None:
            stat['넘겨주기'] += 1
        else:
            rev = el.find(ns_uri + 'revision')
            yield (int(el.findtext(ns_uri + 'id')), el.findtext(ns_uri + 'title'),
                   rev.findtext(ns_uri + 'text') or '')
            n += 1
            if limit and n >= limit:
                break
        root.clear()                                     # 읽은 페이지를 메모리에서 비운다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dump', default=DUMP)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--limit', type=int, default=0, help='본문 문서 수 제한 (점검용)')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    stat = collections.Counter()
    chars = 0
    t0 = time.time()
    lists_path = os.path.join(os.path.dirname(a.out), 'wiki_ko_lists.jsonl')
    with open(a.out, 'w', encoding='utf-8') as f, open(lists_path, 'w', encoding='utf-8') as fl, \
            Pool(a.workers) as pool:
        for i, (verdict, doc) in enumerate(pool.imap(convert, pages(a.dump, stat, a.limit), chunksize=64)):
            stat[verdict] += 1
            if verdict == '통과':
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')
                chars += doc['n_chars']
            elif doc:
                fl.write(json.dumps(doc, ensure_ascii=False) + '\n')
            if (i + 1) % 50000 == 0:
                print('  {:,}편 · 통과 {:,} · {:.1f}억 자 · {:.1f}분'.format(
                    i + 1, stat['통과'], chars / 1e8, (time.time() - t0) / 60), flush=True)
    report = dict(dump=os.path.basename(a.dump), stat=dict(stat), chars=chars, minutes=(time.time() - t0) / 60)
    json.dump(report, open(os.path.join(os.path.dirname(a.out), 'report.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print('->', a.out, '({:.0f} MB)'.format(os.path.getsize(a.out) / 1e6))


if __name__ == '__main__':
    main()
