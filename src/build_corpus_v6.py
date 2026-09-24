"""코퍼스 v6 조립 — 이미 학습한 bpe_v6_32k로 정제본 전부를 병렬 인코딩   (400M, notes/25 §4)

    .venv/bin/python -u src/build_corpus_v6.py                  # 전부 (8코어 6워커, 수 시간)
    .venv/bin/python -u src/build_corpus_v6.py --limit-mb 20    # 원천마다 앞 20MB만 — 빠른 확인

출력: data/cleaned/corpus_v6/tokens_train.bin, tokens_val.bin (uint16, 헤더 없음), split.json
      train_gpt.load_npy()가 .npy가 없으면 .bin을 np.memmap으로 연다.

bpe_corpus.py와 다른 점
  ① 토크나이저를 새로 학습하지 않는다 (train_tokenizer_v6.py가 32k/48k를 비교해 32k로 확정).
  ② **병렬.** 파이썬 BPE 인코딩은 한 프로세스로 77억 토큰이면 수십 시간이다. 원천 파일을 ~256MB 바이트 조각으로
     잘라(줄 경계에 맞춤) 워커가 조각 하나씩 인코딩해 자기 부분 파일에 쓴다. 학습은 창을 섞어 순회하므로
     파일 안 순서는 의미가 없다 — 부분 파일을 그냥 이어 붙인다.
  ③ **.npy로 바꾸지 않는다.** bin → npy 변환은 두 파일이 잠깐 같이 있어 32GB가 든다. 헤더 없는 .bin을 memmap으로 읽는다.
     이어 붙일 때도 부분 파일을 하나 붙이고 바로 지워 추가 디스크는 조각 하나 분량.
  ④ val은 원천 조각마다 40편에 1편 — 원천별 층화가 자동으로 된다.
  ⑤ 워커의 BPE 단어 캐시는 50만 개를 넘으면 비운다 — 77억 토큰이면 고유 단어가 수천만이라 캐시가 메모리를 다 먹는다.

반복(경로:반복수)은 train 쪽에만 반복 수만큼 쓴다. 위키·백과 묶음 ×3, 산술 ×2, 나머지 ×1 (2026-09-24 결정 —
정제본 전부 사용). 몇 epoch 돌릴지는 학습 때 --epochs로.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402

TOK = 'data/tokenizer/bpe_v6_32k.json'
OUT = 'data/cleaned/corpus_v6'
C = 'data/cleaned/'
SRC = [
    (C + 'books_v6/books.jsonl', 1),
    (C + 'fineweb_edu_ko/fineweb_edu_ko.jsonl', 1),
    (C + 'namu_v6/namu.jsonl', 1),
    (C + 'wiki_v5/wiki_ko.jsonl', 3),
    (C + 'aihub121/encyclopedia.jsonl', 3),
    (C + 'papers/papers.jsonl', 3),
    (C + 'youtube/youtube.jsonl', 3),
    (C + 'korean_qa/korean_qa.jsonl', 3),
    (C + 'webtext_edu/webtext_edu.jsonl', 1),
    (C + 'aihub121/gov_news.jsonl', 1),
    (C + 'fineweb_edu_en/fineweb_edu_en.jsonl', 1),
    (C + 'code_python/code_python.jsonl', 1),
    (C + 'arith_v5/arith.jsonl', 2),
]
VAL_EVERY = 40
CHUNK = 256 << 20
CACHE_MAX = 500_000

_tok = None


def _init():
    global _tok
    _tok = BPE.load(TOK)


def chunks(path, limit=None):
    """(시작 바이트, 끝 바이트) — 줄 경계에 맞춘 조각들."""
    size = os.path.getsize(path)
    if limit:
        size = min(size, limit)
    out, s = [], 0
    with open(path, 'rb') as f:
        while s < size:
            e = min(s + CHUNK, size)
            if e < os.path.getsize(path):
                f.seek(e); f.readline(); e = f.tell()          # 다음 줄 끝까지
            out.append((s, e)); s = e
    return out


def work(job):
    jid, path, rep, s, e = job
    tr_p = os.path.join(OUT, 'parts', '{:05d}_train.bin'.format(jid))
    va_p = os.path.join(OUT, 'parts', '{:05d}_val.bin'.format(jid))
    n_tr = n_va = n_docs = n_val = chars = 0
    eot = np.uint16(_tok.eot_id)
    with open(path, 'rb') as f, open(tr_p, 'wb') as ftr, open(va_p, 'wb') as fva:
        f.seek(s)
        k = 0
        while f.tell() < e:
            line = f.readline()
            if not line.strip():
                continue
            text = json.loads(line)['text']
            ids = np.fromiter(_tok.encode(text), dtype=np.uint16)
            ids = np.append(ids, eot)
            chars += len(text); n_docs += 1
            if k % VAL_EVERY == 0:
                ids.tofile(fva); n_va += len(ids); n_val += 1
            else:
                for _ in range(rep):
                    ids.tofile(ftr)
                n_tr += len(ids) * rep
            k += 1
            if len(_tok._cache) > CACHE_MAX:
                _tok._cache.clear()
    return dict(jid=jid, path=path, rep=rep, n_tr=n_tr, n_va=n_va, docs=n_docs, val=n_val, chars=chars,
                uniq=(n_tr // rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit-mb', type=int, default=0, help='원천마다 앞 N MB만 (빠른 확인)')
    a = ap.parse_args()
    tok = BPE.load(TOK)
    assert len(tok.vocab) < 65536
    os.makedirs(os.path.join(OUT, 'parts'), exist_ok=True)
    jobs = []
    for path, rep in SRC:
        for s, e in chunks(path, a.limit_mb << 20 if a.limit_mb else None):
            jobs.append((len(jobs), path, rep, s, e))
    print('조각 {}개 · 워커 {} · 토크나이저 {} (vocab {:,})'.format(len(jobs), a.workers, TOK, len(tok.vocab)), flush=True)
    # 큰 조각부터 — 마지막에 큰 것 하나가 혼자 도는 꼬리를 줄인다
    order = sorted(jobs, key=lambda j: -(j[4] - j[3]))
    t0 = time.time()
    res = []
    with Pool(a.workers, initializer=_init) as pool:
        for r in pool.imap_unordered(work, order):
            res.append(r)
            done = sum(x['chars'] for x in res)
            print('  {:>4}/{} · {:<34} · train {:>13,} · {:.1f}분'.format(
                len(res), len(jobs), os.path.basename(r['path'])[:34], sum(x['n_tr'] for x in res),
                (time.time() - t0) / 60), flush=True)

    # 이어 붙이기 — 조각 번호 순서로, 붙이고 바로 지운다
    res.sort(key=lambda r: r['jid'])
    for kind in ('train', 'val'):
        dst = os.path.join(OUT, 'tokens_{}.bin'.format(kind))
        with open(dst, 'wb') as out:
            for r in res:
                p = os.path.join(OUT, 'parts', '{:05d}_{}.bin'.format(r['jid'], kind))
                with open(p, 'rb') as f:
                    while True:
                        b = f.read(64 << 20)
                        if not b:
                            break
                        out.write(b)
                os.remove(p)
    os.rmdir(os.path.join(OUT, 'parts'))

    n_tr = sum(r['n_tr'] for r in res); n_va = sum(r['n_va'] for r in res)
    uniq = sum(r['uniq'] for r in res); chars = sum(r['chars'] for r in res)
    assert os.path.getsize(os.path.join(OUT, 'tokens_train.bin')) == n_tr * 2
    per = {}
    for r in res:
        p = per.setdefault(r['path'], dict(rep=r['rep'], docs=0, chars=0, train=0, val=0))
        p['docs'] += r['docs']; p['chars'] += r['chars']; p['train'] += r['n_tr']; p['val'] += r['n_va']
    json.dump({'tokenizer': TOK, 'vocab_size': len(tok.vocab), 'format': 'bin-uint16',
               'chars_per_token': chars / (uniq + n_va), 'n_train_tokens': n_tr, 'n_train_tokens_unique': uniq,
               'n_val_tokens': n_va, 'val_every': VAL_EVERY, 'n_docs': sum(r['docs'] for r in res),
               'n_val_docs': sum(r['val'] for r in res), 'sources': [p for p, _ in SRC],
               'repeats': {p: r for p, r in SRC}, 'per_source': per, 'byte_fallback': True, 'no_digit_merge': True,
               'special': {t: tok.stoi[t] for t in tok.vocab[-7:]}},
              open(os.path.join(OUT, 'split.json'), 'w'), ensure_ascii=False, indent=2)

    print('\n' + '=' * 78)
    print('{:<40} {:>4} {:>9} {:>14} {:>7}'.format('원천', '반복', '자/토큰', 'train 토큰', '비중'))
    for path, p in per.items():
        print('{:<40} {:>4} {:>9.3f} {:>14,} {:>6.1f}%'.format(
            os.path.relpath(path, C)[:40], p['rep'], p['chars'] / max(1, (p['train'] // p['rep'] + p['val'])),
            p['train'], p['train'] / n_tr * 100))
    print('-' * 78)
    print('train {:,} (고유 {:,}) · val {:,} · {:.3f}자/토큰 · {:.1f}분'.format(
        n_tr, uniq, n_va, chars / (uniq + n_va), (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
