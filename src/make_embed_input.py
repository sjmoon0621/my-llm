"""위키 문서 임베딩 입력 — 문서 하나에 벡터로 만들 글 하나 (notes/27 결정 6).

    .venv/bin/python src/make_embed_input.py
    → data/wikisum/embed_input.jsonl  {id, title, n_chars, kind, text}

| kind        | 대상                                   | text                          |
|-------------|----------------------------------------|-------------------------------|
| summary     | 1,500자 이상, Haiku 요약 통과            | 요약                          |
| low_support | 1,500자 이상, 근거 0.55~0.70로 채택      | 요약 (`low_support.jsonl`)    |
| raw_short   | 1,500자 미만 (토막글)                    | 본문 그대로                   |
| raw_nosum   | 1,500자 이상인데 요약 실패               | 본문 앞부분 (요약 상한 1,000자, 문장 끝에서 자름) |

제목은 text에 붙이지 않는다 — 요약 첫 문장과 토막글 첫 문장이 이미 "X는 …이다"로 제목을 담는다.
제목을 앞에 붙일지는 임베딩 단계에서 비교한다 (kind별로 편향을 잴 수 있게 kind를 남긴다).
"""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIKI = os.path.join(ROOT, 'data/cleaned/kowiki_20261001/wiki_ko.jsonl')
SUM = os.path.join(ROOT, 'data/wikisum/haiku')
OUT = os.path.join(ROOT, 'data/wikisum/embed_input.jsonl')
MIN_CHARS = 1500
CAP = 1000


def head(text, cap=CAP):
    if len(text) <= cap:
        return text
    cut = text[:cap]
    ends = [m.end() for m in re.finditer(r'[.다][)"」』]?\s', cut)]
    return cut[:ends[-1]].rstrip() if ends and ends[-1] > cap // 2 else cut


def main():
    summ = {}
    for f in sorted(glob.glob(os.path.join(SUM, 'part_*/sum.jsonl'))):
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            summ[r['id']] = ('summary', r['summary'])
    for line in open(os.path.join(SUM, 'low_support.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        assert r['id'] not in summ
        summ[r['id']] = ('low_support', r['summary'])
    n = {}
    used = set()
    with open(WIKI, encoding='utf-8') as fi, open(OUT, 'w', encoding='utf-8') as fo:
        for line in fi:
            d = json.loads(line)
            if d['n_chars'] < MIN_CHARS:
                kind, text = 'raw_short', d['text']
            elif d['id'] in summ:
                kind, text = summ[d['id']]
                used.add(d['id'])
            else:
                kind, text = 'raw_nosum', head(d['text'])
            n[kind] = n.get(kind, 0) + 1
            fo.write(json.dumps(dict(id=d['id'], title=d['title'], n_chars=d['n_chars'], kind=kind, text=text),
                                ensure_ascii=False) + '\n')
    print('문서', sum(n.values()), n, '· 쓰이지 않은 요약', len(set(summ) - used))


if __name__ == '__main__':
    main()
