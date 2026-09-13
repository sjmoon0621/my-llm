"""SFT 모델 행동 평가 — 여러 체크포인트를 같은 문제·같은 시드로 나란히

    .venv/bin/python src/eval_sft.py \
        --ckpt runs/20_260907_sft-full_11M/best.pt runs/23_260913_sft-full_22M/best.pt

세 가지를 잰다. 전부 **그리디**다 — 샘플링을 섞으면 못 맞힌 건지 운이 나쁜 건지 모른다.

  사실   facts_eval.jsonl의 held-out 질문 표현. 정답의 핵심어(질문에 없는 2글자+ 어절)가
         **전부** 나와야 인정. 완전일치는 공백·문장부호를 뺀 뒤 같은지.
  산술   3·4자리 덧셈. 300토큰까지 허용 — test_arith.py의 120은 4자리 풀이(중앙값
         123토큰)를 잘라서 35%로 과소평가한다(run20 실측: 300이면 88%).
  정성   정체성·사실·다중 턴 몇 개를 그대로 찍는다. 숫자로 안 잡히는 결함
         (사실 간 혼선, 다중 턴 내용 붕괴)을 보기 위해서다.
"""
import argparse
import json
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load(ckpt):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    tok = BPE([tuple(x) for x in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    m = GPTv2(ck['cfg'], drop=0.0).to(DEV)
    m.load_state_dict(ck['model']); m.eval()
    return m, tok, ck['special'], ck['cfg']['block_size']


@torch.no_grad()
def chat(m, tok, sp, T, turns, lim=160):
    """turns: [(q, a), ..., q_last]. 마지막 질문에 그리디로 답한다."""
    ids = []
    for q, a in turns[:-1]:
        ids += [sp['user']] + tok.encode(q) + [sp['assistant']] + tok.encode(a) + [sp['eot']]
    ids += [sp['user']] + tok.encode(turns[-1]) + [sp['assistant']]
    idx = torch.tensor([ids], device=DEV); out = []
    for _ in range(lim):
        nx = m(idx[:, -T:])[0][:, -1, :].argmax(-1, keepdim=True)
        if nx.item() == sp['eot']:
            break
        out.append(nx.item()); idx = torch.cat([idx, nx], 1)
    return tok.decode(out)


def norm(s):
    return re.sub(r'[\s\.,!?~"\']', '', s)


def eval_facts(m, tok, sp, T, n=200):
    rows = [json.loads(l) for l in open('data/sft/facts_eval.jsonl', encoding='utf-8')]
    seen, ev = set(), []
    for r in rows:                              # fact_id마다 1개 (첫 표현)
        if r['fact_id'] not in seen:
            seen.add(r['fact_id']); ev.append(r)
    ev = ev[:n]
    key = exact = 0
    for r in ev:
        got = chat(m, tok, sp, T, [r['question']], lim=120)
        exact += norm(got) == norm(r['answer'])
        q = norm(r['question'])
        keys = [w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', r['answer']) if w not in q]
        key += bool(keys) and all(w in got for w in keys)
    return key / len(ev) * 100, exact / len(ev) * 100, len(ev)


def eval_arith(m, tok, sp, T, n=25, seed=20260904):
    r = random.Random(seed); out = {}
    for lo, hi, tag in ((100, 999, '3자리'), (1000, 9999, '4자리')):
        ok = 0
        for _ in range(n):
            a, b = r.randint(lo, hi), r.randint(lo, hi)
            got = chat(m, tok, sp, T, ["{} + {}는 얼마야?".format(a, b)], lim=300)
            nums = re.findall(r'\d+', got)
            ok += bool(nums) and nums[-1] == str(a + b)
        out[tag] = (ok, n)
    return out


QUAL = [
    ("정체성", [["너를 만든 사람은?"], ["네 이름이 뭐야?"]]),
    ("사실",   [["한반도에서 제일 높은 산은 뭐야?"], ["제주도에서 가장 높은 산은?"],
               ["물의 화학식은?"]]),
    ("다중 턴", [[("한국의 수도는 어디야?", "한국의 수도는 서울입니다."), "거기 인구는 얼마나 돼?"],
                [("532와 197을 더하면?", "532 + 197 = 729이다."), "그럼 거기서 100을 빼면?"]]),
    ("서술",   [["블랙홀이 무엇인가요?"], ["물리학이 다른 학문과 어떻게 다른가요?"]]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--n-facts', type=int, default=200)
    ap.add_argument('--n-arith', type=int, default=25)
    ap.add_argument('--no-qual', action='store_true')
    a = ap.parse_args()

    names = [os.path.basename(os.path.dirname(c)).split('_')[0] for c in a.ckpt]
    res = {}
    for c, nm in zip(a.ckpt, names):
        m, tok, sp, T = load(c)
        print("[{}] {} · vocab {:,} · block {}".format(nm, c, len(tok.vocab), T), flush=True)
        k, e, n = eval_facts(m, tok, sp, T, a.n_facts)
        ar = eval_arith(m, tok, sp, T, a.n_arith)
        res[nm] = dict(key=k, exact=e, n=n, arith=ar)
        if not a.no_qual:
            print("\n  ── 정성 ({})".format(nm))
            for grp, items in QUAL:
                print("  [{}]".format(grp))
                for turns in items:
                    q = turns[-1]
                    print("    Q: {}\n    A: {}".format(q, chat(m, tok, sp, T, turns)[:200]))
            print()
        del m; torch.mps.empty_cache() if DEV == 'mps' else None

    print("=" * 60)
    print("{:<10}".format("") + "".join("{:>14}".format(n) for n in names))
    print("-" * 60)
    print("{:<10}".format("사실 핵심어") + "".join("{:>13.1f}%".format(res[n]['key']) for n in names))
    print("{:<10}".format("사실 완전일치") + "".join("{:>13.1f}%".format(res[n]['exact']) for n in names))
    for tag in ('3자리', '4자리'):
        print("{:<10}".format("산술 " + tag) + "".join(
            "{:>11}/{:<2}".format(*res[n]['arith'][tag]) for n in names))
    print("=" * 60)


if __name__ == '__main__':
    main()
