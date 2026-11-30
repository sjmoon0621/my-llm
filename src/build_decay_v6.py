"""run28 감쇠 구간 데이터 조립 (v6, notes/35)   — 고품질 50% + 마지막 5%를 4096 문맥으로 (2026-11-09 결정)

    .venv/bin/python -u src/build_decay_v6.py --verify-only          # val 제외 규칙이 코퍼스와 맞는지만 확인
    .venv/bin/python -u src/build_decay_v6.py                        # jsonl 두 개 조립
    # 이어서 토큰화 (encode_decay_data.py):
    .venv/bin/python -u src/encode_decay_data.py --src data/cleaned/decay_v6/p1.jsonl \\
        --tok data/tokenizer/bpe_v6_32k.json --out data/cleaned/decay_v6/p1_tok
    .venv/bin/python -u src/encode_decay_data.py --src data/cleaned/decay_v6/p2.jsonl \\
        --tok data/tokenizer/bpe_v6_32k.json --out data/cleaned/decay_v6/p2_tok

출력 (data/cleaned/decay_v6/)
  p1.jsonl  감쇠 앞부분(23,400~27,790, 문맥 2048)에 섞을 고품질 — NIKL 일부 + v6 도서 일부 + 위키·백과·논문 전부(각 1회)
  p2.jsonl  감쇠 끝 5%(27,790~29,250, 문맥 4096)에 섞을 긴 글 — p1에 안 들어간 NIKL 책만
  manifest.json  고른 문서 수·글자 수·NIKL 책 id 목록

왜 이렇게 했나
  ① **run28 val 문서를 빼야 한다.** 도서·위키는 코퍼스 v6 원천이라, 그냥 뽑으면 run28 val 문서가 학습에 들어가
     val이 거짓으로 내려간다. build_corpus_v6.py는 원천 파일을 256MB 조각(줄 경계)으로 자르고, 조각마다 빈 줄을
     뺀 k번째 문서가 k % 40 == 0이면 val로 보냈다. 같은 chunks()로 같은 규칙을 다시 돌린다. 원천 파일이
     split.json보다 먼저 수정됐는지 확인하고, --verify-only로 val 문서 몇 개를 다시 인코딩해 tokens_val.bin의
     해당 위치와 토큰 단위로 맞춰 본다.
  ② **위키·백과·논문은 고유 문서를 한 번씩만.** 코퍼스에 ×3으로 들어가 감쇠 시작까지 이미 약 4.8회 봤다.
  ③ **NIKL은 책 단위로 나눈다.** p2 책은 감쇠 앞부분에서 한 번도 안 본 상태로 4096 확장을 맞는다.
     4096 창을 실제로 이어지는 글로 채울 수 있는 건 NIKL뿐이다(AI Hub 도서는 문단이 섞여 있다).
  ④ 크기는 v6 자/토큰으로 글자 예산을 잡는다(NIKL 2.123 실측, 도서 2.185 = split.json).
  ⑤ **앞 200자(공백 제거)가 같은 문서도 뱰다.** 1차 조립 검사에서 run28 val 문서 6,401개 중 4개가 ①의
     다른 문서와 앞부분이 같았고(백과·논문은 거의 같은 글의 다른 판본), NIKL에는 같은 책의 다른 판이 있어 ①·②가
     33권을 공유했다. ①에서는 val과 앞부분이 같은 문서를, ②에서는 val이나 ①과 앞부분이 같은 책을 뱰다.
"""
import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from build_corpus_v6 import SRC, VAL_EVERY, chunks             # noqa: E402

C = 'data/cleaned/'
CORPUS = C + 'corpus_v6/'
OUT = C + 'decay_v6/'
NIKL = C + 'nikl_2025/nikl.jsonl'
BOOKS = C + 'books_v6/books.jsonl'
ONCE = [C + 'wiki_v5/wiki_ko.jsonl', C + 'aihub121/encyclopedia.jsonl', C + 'papers/papers.jsonl']
CPT_NIKL, CPT_BOOKS = 2.123, 2.185


def split_offsets(path):
    """원천 파일의 (train 문서 시작 바이트 목록, val 문서 시작 바이트 목록) — build_corpus_v6.work()와 같은 규칙."""
    tr, va = [], []
    for s, e in chunks(path):
        with open(path, 'rb') as f:
            f.seek(s)
            k = 0
            while f.tell() < e:
                pos = f.tell()
                line = f.readline()
                if not line.strip():
                    continue
                (va if k % VAL_EVERY == 0 else tr).append(pos)
                k += 1
    return tr, va


def head(t):
    return ''.join(t[:300].split())[:200]


def text_at(path, pos):
    with open(path, 'rb') as f:
        f.seek(pos)
        return json.loads(f.readline())['text']


def verify(n_check=3):
    """원천별 val 문서 앞 n개를 다시 인코딩해 tokens_val.bin의 그 원천 구간 맨 앞과 맞춰 본다."""
    meta = json.load(open(CORPUS + 'split.json'))
    tok = BPE.load(meta['tokenizer'])
    val = np.memmap(CORPUS + 'tokens_val.bin', dtype=np.uint16, mode='r')
    off, ok = 0, True
    for path, _ in SRC:
        n_va = meta['per_source'][path]['val']
        if path in [BOOKS] + ONCE:
            tr, va = split_offsets(path)
            cur = off
            for pos in va[:n_check]:
                ids = np.array(tok.encode(text_at(path, pos)) + [tok.eot_id], dtype=np.uint16)
                same = np.array_equal(val[cur:cur + len(ids)], ids)
                ok &= same
                cur += len(ids)
            print('{:<40} val 문서 {:>6,} · train {:>9,} · 앞 {}개 토큰 일치 {}'.format(
                os.path.relpath(path, C), len(va), len(tr), n_check, same), flush=True)
        off += n_va
    assert off == len(val), (off, len(val))
    print('val 구간 합 = tokens_val.bin 길이 {:,} · 전부 일치 {}'.format(len(val), ok), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify-only', action='store_true')
    ap.add_argument('--nikl-p1-tokens', type=float, default=3.4e8)
    ap.add_argument('--books-tokens', type=float, default=6.0e8)
    ap.add_argument('--seed', type=int, default=20261109)
    a = ap.parse_args()
    for p in [BOOKS] + ONCE:
        assert os.path.getmtime(p) < os.path.getmtime(CORPUS + 'split.json'), p + ' 가 코퍼스 생성 뒤에 바뀌었다'
    if not verify():
        raise SystemExit('val 규칙 재현 실패 — 조립하지 않는다')
    if a.verify_only:
        return
    rng = random.Random(a.seed)
    os.makedirs(OUT, exist_ok=True)
    man = {'seed': a.seed}

    nikl = [json.loads(l) for l in open(NIKL, encoding='utf-8')]
    rng.shuffle(nikl)
    budget, used, cut = a.nikl_p1_tokens * CPT_NIKL, 0, 0
    while cut < len(nikl) and used < budget:
        used += len(nikl[cut]['text']); cut += 1
    p1_nikl, p2_nikl = nikl[:cut], nikl[cut:]
    man['nikl_p1'] = dict(books=len(p1_nikl), chars=sum(len(d['text']) for d in p1_nikl), ids=[d['id'] for d in p1_nikl])
    man['nikl_p2'] = dict(books=len(p2_nikl), chars=sum(len(d['text']) for d in p2_nikl), ids=[d['id'] for d in p2_nikl])

    offs = {p: split_offsets(p) for p in [BOOKS] + ONCE}
    val_heads = {head(text_at(p, pos)) for p, (_, va) in offs.items() for pos in va}
    p1_heads, skipped = set(), {}

    def put(f, rec, bad):
        h = head(rec['text'])
        if h in bad:
            skipped[rec['src']] = skipped.get(rec['src'], 0) + 1
            return False
        if f.name.endswith('p1.jsonl'):
            p1_heads.add(h)
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return True

    with open(OUT + 'p1.jsonl', 'w', encoding='utf-8') as f:
        for d in p1_nikl:
            put(f, {'src': 'nikl', 'id': d['id'], 'text': d['text']}, val_heads)
        tr = list(offs[BOOKS][0])
        rng.shuffle(tr)
        budget, used, n = a.books_tokens * CPT_BOOKS, 0, 0
        for pos in tr:
            if used >= budget:
                break
            t = text_at(BOOKS, pos)
            if put(f, {'src': 'books_v6', 'text': t}, val_heads):
                used += len(t); n += 1
        man['books'] = dict(docs=n, chars=used, of_train_docs=len(tr))
        for p in ONCE:
            tr, va = offs[p]
            chars = n = 0
            for pos in tr:
                t = text_at(p, pos)
                if put(f, {'src': os.path.relpath(p, C), 'text': t}, val_heads):
                    chars += len(t); n += 1
            man[os.path.relpath(p, C)] = dict(docs=n, chars=chars, val_docs_excluded=len(va))

    with open(OUT + 'p2.jsonl', 'w', encoding='utf-8') as f:
        kept = [d for d in p2_nikl if put(f, {'src': 'nikl_p2', 'id': d['id'], 'text': d['text']}, val_heads | p1_heads)]
    man['nikl_p2'].update(books_kept=len(kept), chars_kept=sum(len(d['text']) for d in kept), ids=[d['id'] for d in kept])
    man['skipped_same_head'] = skipped
    json.dump(man, open(OUT + 'manifest.json', 'w'), ensure_ascii=False, indent=1)
    print({k: ({kk: vv for kk, vv in v.items() if kk != 'ids'} if isinstance(v, dict) else v) for k, v in man.items()})


if __name__ == '__main__':
    main()
