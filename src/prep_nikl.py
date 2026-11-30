"""국립국어원 문어 말뭉치 2025 → 정제 jsonl   (감쇠 구간 고품질 데이터·긴 문서 후보)

    .venv/bin/python -I -u src/prep_nikl.py ~/Downloads/NIKL_WRITTEN_2025_v1.0.zip
    .venv/bin/python -I -u src/prep_nikl.py <zip> --limit 20 --no-dedupe --out /tmp/x.jsonl    # 빠른 확인

왜 압축을 풀지 않나: 파일 10,293개를 풀 필요 없이 zip에서 바로 읽으면 디스크를 안 쓴다.

책 한 권 = 한 줄. 문단 순서를 유지해 '\n'으로 잇는다 — AI Hub 도서와 달리 문단이 섞이지 않은 자료라
긴 문맥 학습에 쓸 수 있다.

v6 도서와 겹치는 문단은 뺀다 (표본 측정: 문단의 3.4%, 책 5권 중 1권이 일부 겹침). 비교는 공백을 지운
문단 앞 60자. 60자가 안 되는 짧은 문단은 비교할 수 없어 그대로 둔다. 도서 원본(5GB+)을 메모리에 올리지
않도록, NIKL 쪽 문단 키의 해시만 집합으로 들고 도서를 한 줄씩 훑어 겹친 키를 찾는다.
"""
import argparse
import json
import os
import zipfile

BOOKS = 'data/cleaned/books_v6/books.jsonl'
OUT = 'data/cleaned/nikl_2025/nikl.jsonl'


def key(s):
    return ''.join(s[:150].split())[:60]


def paragraphs(doc):
    return [p for d in doc['document'] for p in (x.get('form', '').strip() for x in d.get('paragraph', [])) if p]


def overlap_keys(z, names, books):
    want = set()
    for i, n in enumerate(names):
        for p in paragraphs(json.loads(z.read(n))):
            k = key(p)
            if len(k) == 60:
                want.add(hash(k))
        if (i + 1) % 2000 == 0:
            print('  키 수집 {}/{} · {:,}개'.format(i + 1, len(names), len(want)), flush=True)
    print('NIKL 문단 키 {:,}개'.format(len(want)), flush=True)
    hit = set()
    with open(books, encoding='utf-8') as f:
        for i, line in enumerate(f):
            for para in json.loads(line)['text'].split('\n'):
                h = hash(key(para))
                if h in want:
                    hit.add(h)
            if (i + 1) % 2000 == 0:
                print('  도서 대조 {:,}권 · 겹침 {:,}개'.format(i + 1, len(hit)), flush=True)
    print('겹친 문단 키 {:,}개 ({:.2f}%)'.format(len(hit), 100 * len(hit) / max(1, len(want))), flush=True)
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zip')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--books', default=BOOKS)
    ap.add_argument('--limit', type=int, default=0, help='앞 N권만 (빠른 확인)')
    ap.add_argument('--no-dedupe', action='store_true')
    a = ap.parse_args()

    z = zipfile.ZipFile(os.path.expanduser(a.zip))
    names = sorted(n for n in z.namelist() if n.endswith('.json'))
    if a.limit:
        names = names[:a.limit]
    hit = set() if a.no_dedupe else overlap_keys(z, names, a.books)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    kept = dropped = chars = docs = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        for n in names:
            d = json.loads(z.read(n))
            ps = []
            for p in paragraphs(d):
                k = key(p)
                if len(k) == 60 and hash(k) in hit:
                    dropped += 1
                else:
                    ps.append(p)
            kept += len(ps)
            if not ps:
                continue
            text = '\n'.join(ps)
            chars += len(text)
            docs += 1
            f.write(json.dumps({'id': d['id'], 'category': d['metadata'].get('category'), 'text': text},
                               ensure_ascii=False) + '\n')
    print('책 {:,}권 · 문단 {:,}개 유지 · {:,}개 제거 · {:,}자 → {}'.format(docs, kept, dropped, chars, a.out), flush=True)


if __name__ == '__main__':
    main()
