"""토크나이저별 한국어 어절당 토큰 수 (11-13) — 코퍼스 v6 val 문서 표본

    .venv/bin/python -u src/measure_eojeol_tokens.py              # 원천당 200편
    .venv/bin/python -u src/measure_eojeol_tokens.py --docs 400

표본: build_corpus_v6.py와 같은 규칙으로 val 문서를 고른다 (원천 파일을 256MB 조각으로 나누고,
      조각마다 빈 줄을 뺀 k번째 문서 중 k % 40 == 0). 한국어 원천 10개에서 조각을 고르게 최대 3개
      훑어 val 문서를 모으고, 원천마다 무작위 --docs편, 문서당 앞 3,000자.
어절: str.split() — 공백·개행으로 나눈 덩어리. 한글이 한 글자라도 든 어절만 "한국어 어절"로 센다.
토큰: 어절을 문장 가운데처럼 " "+어절로 인코딩한 토큰 수 (pretokenize가 앞 공백을 단어에 붙이므로).
      문서 단위 비율(문서 전체 토큰 ÷ 어절 수, 공백·개행 토큰 포함)도 같이 낸다.
출력: notes/_work/eojeol_tokens.json + 화면 표
"""
import argparse
import json
import os
import random
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from bpe import BPE  # noqa: E402

C = os.path.join(ROOT, 'data/cleaned')
SOURCES = {'위키': 'wiki_v5/wiki_ko.jsonl', '나무위키': 'namu_v6/namu.jsonl', '도서': 'books_v6/books.jsonl',
           '웹(FineWeb 한)': 'fineweb_edu_ko/fineweb_edu_ko.jsonl', '웹텍스트 edu': 'webtext_edu/webtext_edu.jsonl',
           '백과(국어원)': 'aihub121/encyclopedia.jsonl', '보도자료(국어원)': 'aihub121/gov_news.jsonl',
           '논문': 'papers/papers.jsonl', '유튜브 자막': 'youtube/youtube.jsonl', '한국어 QA': 'korean_qa/korean_qa.jsonl'}
TOKS = {'v5 (21.6k)': 'bpe_v5.json', 'v6_32k (현행)': 'bpe_v6_32k.json', 'v6_48k': 'bpe_v6_48k.json'}
CHUNK, VAL_EVERY = 256 << 20, 40
HANGUL = re.compile(r'[가-힣ㄱ-ㅎㅏ-ㅣ]')


def val_docs(path, want, rng):
    size = os.path.getsize(path)
    starts = list(range(0, size, CHUNK))
    pick = starts if len(starts) <= 3 else [starts[i * (len(starts) - 1) // 2] for i in range(3)]
    docs = []
    with open(path, 'rb') as f:
        for s in pick:
            f.seek(s)
            if s:
                f.readline()                                    # build_corpus_v6.chunks와 같은 줄 경계
            e, k = min(s + CHUNK, size), 0
            while f.tell() < e:
                line = f.readline()
                if not line.strip():
                    continue
                if k % VAL_EVERY == 0:
                    docs.append(json.loads(line)['text'])
                k += 1
                if len(docs) >= want * 20:
                    break
    return rng.sample(docs, min(want, len(docs))), len(docs)


def cut(text, n=3000):
    return text if len(text) <= n else text[:text.rfind(' ', 0, n) or n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docs', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261113)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    toks = {k: BPE.load(os.path.join(ROOT, 'data/tokenizer', v)) for k, v in TOKS.items()}
    res = {'방법': __doc__.split('\n\n')[1].strip(), '원천': {}}
    allw = {k: [] for k in toks}
    for name, rel in SOURCES.items():
        docs, pool = val_docs(os.path.join(C, rel), a.docs, rng)
        docs = [cut(d) for d in docs]
        words = [w for d in docs for w in d.split() if HANGUL.search(w)]
        n_all = sum(len(d.split()) for d in docs)
        row = {'문서': len(docs), 'val 후보': pool, '글자': sum(map(len, docs)), '어절(전체)': n_all, '한국어 어절': len(words)}
        for k, t in toks.items():
            per = [len(t.encode(' ' + w)) for w in words]
            allw[k] += per
            doc_tok = sum(len(t.encode(d)) for d in docs)
            row[k] = {'평균': round(statistics.mean(per), 3), '중앙값': statistics.median(per),
                      '문서 단위(토큰/어절)': round(doc_tok / max(1, n_all), 3), '글자/토큰': round(row['글자'] / doc_tok, 3)}
        res['원천'][name] = row
        print(name, {k: row[k]['평균'] for k in toks}, '어절', len(words), flush=True)
    res['전체'] = {}
    for k, per in allw.items():
        hist = {str(i): round(sum(p == i for p in per) / len(per) * 100, 1) for i in range(1, 6)}
        hist['6+'] = round(sum(p >= 6 for p in per) / len(per) * 100, 1)
        res['전체'][k] = {'어절': len(per), '평균': round(statistics.mean(per), 3), '중앙값': statistics.median(per),
                        'p90': sorted(per)[int(len(per) * 0.9)], '분포(%)': hist}
    out = os.path.join(ROOT, 'notes/_work/eojeol_tokens.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res['전체'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
