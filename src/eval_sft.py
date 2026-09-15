"""SFT 모델 고정 평가 — 런마다 같은 문제·같은 시드로

    .venv/bin/python src/eval_sft.py \
        --ckpt runs/23_260913_sft-full_22M/best.pt runs/24_260913_sft-rag_22M/best.pt

다섯 가지를 잰다. 사실·산술·RAG는 **그리디** — 샘플링을 섞으면 못 맞힌 건지 운이
나쁜 건지 모른다. 행동 지표만 temperature 1.0 샘플링(반복이 샘플링에서 드러나므로).

  사실   facts_eval.jsonl의 held-out 질문 표현 200개. 정답의 핵심어(질문에 없는
         2글자+ 어절)가 전부 나와야 인정. 완전일치는 공백·문장부호 제거 후 동일.
  산술   3·4자리 덧셈 각 50. 300토큰 허용 — test_arith.py의 120은 4자리 풀이
         (중앙값 123토큰)를 잘라 35%로 과소평가한다.
  RAG    rag_eval.jsonl 200개 — 훈련에 없는 위키 문단 + 그 문단으로만 답할 수 있는
         질문. "핵심어 전부"와 "절반+" 두 잣대. 후자가 실전에 가깝다(답이 복합적).
  행동   반복률(8글자 구절 6회+)·EOT 종료율·답변 길이·<unk> 포함. sft_pairs 질문
         200개, 고정 시드, temperature 1.0, 페널티 없음.
  정성   정체성·사실·다중 턴·서술 몇 개를 그대로 찍는다.

n=20짜리 테스트는 4/20과 1/20을 못 가른다(Fable 지적, 2026-09-14). 200으로 고정한다.
--json으로 결과를 남겨 modellog에 옮긴다.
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


def eval_rag(m, tok, sp, T, n=200):
    rows = [json.loads(l) for l in open('data/sft/rag_eval.jsonl', encoding='utf-8')][:n]
    full = half = 0
    for r in rows:
        got = chat(m, tok, sp, T, [r['question']], lim=120)
        q = norm(r['q'])
        keys = [w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', r['a']) if w not in q]
        hit = [w in got for w in keys]
        full += bool(keys) and all(hit)
        half += bool(keys) and sum(hit) >= len(keys) / 2
    return full / len(rows) * 100, half / len(rows) * 100, len(rows)


def repeats(s, n=8):
    return max((s.count(s[i:i + n]) for i in range(0, max(1, len(s) - n))), default=1)


@torch.no_grad()
def eval_behavior(m, tok, sp, T, n=200, seed=20260908, npred=400):
    qs = [json.loads(l)['question'] for l in open('data/sft/sft_pairs.jsonl', encoding='utf-8')]
    random.Random(seed).shuffle(qs); qs = qs[:n]
    g = torch.Generator(device='cpu').manual_seed(seed)
    R, L, E, U = [], [], 0, 0
    for q in qs:
        ids = [sp['user']] + tok.encode(q) + [sp['assistant']]
        idx = torch.tensor([ids], device=DEV); out = []; done = False
        for _ in range(npred):
            lg = m(idx[:, -T:])[0][:, -1, :]
            v, _ = torch.topk(lg, 50); lg[lg < v[:, [-1]]] = -float('inf')
            nx = torch.multinomial(torch.softmax(lg, -1).cpu(), 1, generator=g).to(DEV)
            if nx.item() == sp['eot']:
                done = True; break
            out.append(nx.item()); idx = torch.cat([idx, nx], 1)
        t = tok.decode(out)
        R.append(repeats(t)); L.append(len(t)); E += done; U += '<unk>' in t
    import statistics as st
    return dict(rep=sum(1 for x in R if x >= 6) / n * 100, length=st.mean(L),
                eot=E / n * 100, unk=U / n * 100)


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
    ap.add_argument('--n-arith', type=int, default=50)
    ap.add_argument('--n-rag', type=int, default=200)
    ap.add_argument('--n-behavior', type=int, default=200)
    ap.add_argument('--no-qual', action='store_true')
    ap.add_argument('--no-behavior', action='store_true', help='행동 지표는 200 x 400토큰 샘플링이라 제일 오래 걸린다')
    ap.add_argument('--json', default=None, help='결과를 JSON으로 저장')
    a = ap.parse_args()

    names = [os.path.basename(os.path.dirname(c)).split('_')[0] for c in a.ckpt]
    res = {}
    for c, nm in zip(a.ckpt, names):
        m, tok, sp, T = load(c)
        print("[{}] {} · vocab {:,} · block {}".format(nm, c, len(tok.vocab), T), flush=True)
        k, e, n = eval_facts(m, tok, sp, T, a.n_facts)
        ar = eval_arith(m, tok, sp, T, a.n_arith)
        rf, rh, rn = eval_rag(m, tok, sp, T, a.n_rag)
        bh = None if a.no_behavior else eval_behavior(m, tok, sp, T, a.n_behavior)
        res[nm] = dict(key=k, exact=e, n=n, arith=ar, rag_full=rf, rag_half=rh, rag_n=rn, behavior=bh)
        print("  사실 {:.1f}/{:.1f}% · 산술 {} · RAG {:.1f}/{:.1f}%{}".format(
            k, e, {t: "{}/{}".format(*v) for t, v in ar.items()}, rf, rh,
            "" if bh is None else " · 반복 {:.1f}% EOT {:.1f}% 길이 {:.0f}자 unk {:.1f}%".format(
                bh['rep'], bh['eot'], bh['length'], bh['unk'])), flush=True)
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
    print("{:<10}".format("RAG 전부") + "".join("{:>13.1f}%".format(res[n]['rag_full']) for n in names))
    print("{:<10}".format("RAG 절반+") + "".join("{:>13.1f}%".format(res[n]['rag_half']) for n in names))
    if all(res[n]['behavior'] for n in names):
        print("{:<10}".format("반복률") + "".join("{:>13.1f}%".format(res[n]['behavior']['rep']) for n in names))
        print("{:<10}".format("EOT 종료") + "".join("{:>13.1f}%".format(res[n]['behavior']['eot']) for n in names))
        print("{:<10}".format("답변 길이") + "".join("{:>12.0f}자".format(res[n]['behavior']['length']) for n in names))
        print("{:<10}".format("unk 포함") + "".join("{:>13.1f}%".format(res[n]['behavior']['unk']) for n in names))
    print("=" * 60)
    if a.json:
        json.dump(res, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print("-> {}".format(a.json))


if __name__ == '__main__':
    main()
