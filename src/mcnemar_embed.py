"""임베딩 평가 두 개를 문항 단위로 비교한다 — 정확 McNemar (notes/30 §12).

    .venv/bin/python src/mcnemar_embed.py runs/embed_75M_mix3/eval_idx5k_raw_rows.jsonl runs/embed_75M_stubC/eval_idx5k_raw_rows.jsonl

입력은 eval_embed75.py --tag가 남긴 *_rows.jsonl 두 개 (같은 색인·같은 질문). 75M 순위로 R@1·R@5를 묶음별로 비교해
(앞 → 뒤 맞힌 수, 뒤만 맞힘, 앞만 맞힘, 양측 p)를 찍는다. 평가가 결정적(재실행해도 같은 순위)이라 반복 실행 대신 이 검정을 쓴다.
"""
import json
import sys
from math import comb


def load(path):
    return [json.loads(line) for line in open(path, encoding='utf-8')]


def hits(rows, k, kind):
    return [r['rank']['75M'] is not None and r['rank']['75M'] <= k for r in rows if kind == '전체' or r['gold_kind'] == kind]


def mcnemar(a, b):
    up = sum(1 for x, y in zip(a, b) if y and not x)
    down = sum(1 for x, y in zip(a, b) if x and not y)
    n = up + down
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(up, down) + 1)) / 2 ** n) if n else 1.0
    return up, down, p


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    assert [r['q'] for r in a] == [r['q'] for r in b], '같은 평가 질문이어야 한다'
    for k in (1, 5):
        for kind in ('전체', '긴 문서', '토막글'):
            x, y = hits(a, k, kind), hits(b, k, kind)
            up, down, p = mcnemar(x, y)
            print('R@{} {:<5} {:>3} → {:>3} / {:>3}문항 · 뒤만 {:>2} · 앞만 {:>2} · p={:.4f}'.format(k, kind, sum(x), sum(y), len(x), up, down, p))


if __name__ == '__main__':
    main()
