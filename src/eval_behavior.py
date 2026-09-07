"""행동 지표 — DPO 전후 비교용

    .venv/bin/python src/eval_behavior.py --ckpt runs/15_.../best.pt --tag before

DPO는 분포를 의도적으로 비틀기 때문에 **val CE가 오르는 것이 정상**이다.
loss로 판정하면 실패로 오독한다. 행동을 직접 잰다.

  반복률   8글자 구절이 6회 이상 (심판 대조 결과 정밀도 100%)
  길이     ⚠️ 가장 중요한 경고 지표. 반복이 줄어도 답변이 통째로 짧아졌다면
           결함을 고친 게 아니라 회피한 것이다
  EOT 종료율  퇴화 감지
  <unk> 비율  퇴화 감지

평가 질문은 고정 시드로 뽑아 전후가 같은 문제를 풀게 한다.
"""
import argparse
import json
import os
import random
import statistics as st
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from train_gpt import GPT                                      # noqa: E402


def repeats(s, n=8):
    return max((s.count(s[i:i + n]) for i in range(0, max(1, len(s) - n))), default=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True, help='before / after 등 이름표')
    ap.add_argument('--data', nargs='+',
                    default=['data/sft/sft_pairs.jsonl', 'data/sft/arith_sft.jsonl'])
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--npred', type=int, default=520)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20260908,
                    help='전후 비교는 **같은 질문**으로 해야 한다. 바꾸지 말 것')
    ap.add_argument('--out-dir', default='data/sft/behavior')
    a = ap.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    sp = ck['special']
    Model = GPTv2 if ck['cfg'].get('arch') == 'v2' else GPT
    model = Model(ck['cfg'], drop=0.0).to(dev)
    model.load_state_dict(ck['model'])
    model.eval()
    T = ck['cfg']['block_size']

    pairs = []
    for f in a.data:
        pairs += [json.loads(l) for l in open(f, encoding='utf-8')]
    qs = random.Random(a.seed).sample(pairs, a.n)

    @torch.no_grad()
    def gen(batch):
        seqs = [[sp['user']] + tok.encode(p['question'])[:200] + [sp['assistant']]
                for p in batch]
        L = max(len(s) for s in seqs)
        idx = torch.tensor([[sp['eot']] * (L - len(s)) + s for s in seqs], device=dev)
        done = torch.zeros(len(batch), dtype=torch.bool, device=dev)
        outs = [[] for _ in batch]
        caches, cur, pos = model.empty_cache(), idx, 0
        for _ in range(a.npred):
            if pos + cur.shape[1] > T:
                caches, cur, pos = model.empty_cache(), idx[:, -T + 1:], 0
            lg, caches = model(cur, caches=caches, pos=pos)
            pos += cur.shape[1]
            lg = lg[:, -1, :] / a.temp
            v, _ = lg.topk(50, dim=-1)
            lg = lg.masked_fill(lg < v[:, [-1]], -float('inf'))
            nx = torch.multinomial(F.softmax(lg, -1), 1)
            for i, t in enumerate(nx[:, 0].tolist()):
                if not done[i]:
                    if t == sp['eot']:
                        done[i] = True
                    else:
                        outs[i].append(t)
            idx = torch.cat([idx, nx], 1)
            cur = nx
            if bool(done.all()):
                break
        return [(tok.decode(o), bool(d)) for o, d in zip(outs, done.tolist())]

    recs = []
    for i in range(0, len(qs), a.batch):
        for p, (text, stopped) in zip(qs[i:i + a.batch], gen(qs[i:i + a.batch])):
            recs.append({"question": p['question'], "answer": text, "stopped": stopped})
        print("  {:,}/{:,}".format(len(recs), len(qs)), flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, '{}.jsonl'.format(a.tag))
    with open(path, 'w', encoding='utf-8') as f:
        for d in recs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    L = [len(d['answer']) for d in recs]
    R = [repeats(d['answer']) for d in recs]
    print("\n=== {} ({}) ===".format(a.tag, os.path.basename(os.path.dirname(a.ckpt))))
    print("  반복률(>=6)   {:>6.1f}%".format(sum(1 for x in R if x >= 6) / len(R) * 100))
    print("  반복 중앙값   {:>6.0f}".format(st.median(R)))
    print("  답변 길이     {:>6.0f}자 (중앙값 {:.0f})".format(st.mean(L), st.median(L)))
    print("  EOT 종료율    {:>6.1f}%".format(
        sum(1 for d in recs if d['stopped']) / len(recs) * 100))
    print("  <unk> 포함    {:>6.1f}%".format(
        sum(1 for d in recs if '<unk>' in d['answer']) / len(recs) * 100))
    print("-> {}".format(path))


if __name__ == '__main__':
    main()
