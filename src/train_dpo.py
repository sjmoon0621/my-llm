"""DPO — 모델이 실제로 저지르는 실수를 벌한다

    .venv/bin/python -u src/train_dpo.py \
        --init runs/15_260905_sft-multiturn-arith_11M/best.pt \
        --run 16_dpo --data data/sft/dpo_onpolicy.jsonl --progress bar

────────────────────────────────────────────────────────────────
왜 SFT로는 안 되는가
────────────────────────────────────────────────────────────────
SFT는 "이렇게 답하라"만 가르친다. **"이렇게는 하지 마라"를 말할 수단이 없다.**
그래서 반복 생성이 안 고쳐진다 — 반복은 통계적으로 예측하기 쉬워 loss가 오히려
낮고, cross-entropy가 그것을 벌하지 않기 때문이다.

DPO는 좋은 답과 나쁜 답의 **차이**를 최대화한다:

    L = −log σ( β · [ (logπ(c) − logπ_ref(c)) − (logπ(r) − logπ_ref(r)) ] )

참조 모델(π_ref, SFT 결과를 얼린 것)이 기준점 역할을 해서, 정책이 너무 멀리
가는 것을 막는다. β가 클수록 참조에 가깝게 묶인다.

────────────────────────────────────────────────────────────────
⚠️ val loss로 판정하면 안 된다
────────────────────────────────────────────────────────────────
DPO는 분포를 **의도적으로 비튼다.** cross-entropy는 올라가는 것이 정상이다.
판정은 행동 지표로 한다 — 반복률, 반향률, 산술 정답률, EOT 종료율.
그래서 이 스크립트는 val CE 대신 **선호 정확도**(chosen이 rejected보다
높은 보상을 받는 비율)와 보상 마진을 찍는다.

────────────────────────────────────────────────────────────────
데이터
────────────────────────────────────────────────────────────────
rejected는 **정책 모델 자신이 생성한 결함 출력**이어야 한다(on-policy).
AI Hub RM 쌍(dpo_pairs.jsonl)은 우리 결함과 무관하고, chosen에 질문 복사가
1,388개나 있어 오히려 해롭다. src/sft/make_dpo_onpolicy.py 주석 참조.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from progress import Progress                                  # noqa: E402
from train_gpt import GPT                                      # noqa: E402

IGNORE = -100


def build(rows, tok, uid, aid, eot, block):
    """(x, y) 두 벌 — chosen용과 rejected용. y는 답변 토큰에만 값이 있다."""
    out = {}
    keep = []
    for k in ('chosen', 'rejected'):
        X, Y = [], []
        for d in rows:
            q = tok.encode(d['question'])
            a = tok.encode(d[k])
            ids = [uid] + q + [aid] + a + [eot]
            tgt = [IGNORE] * (1 + len(q) + 1) + a + [eot]
            if len(ids) > block + 1 or not a:
                if k == 'chosen':
                    keep.append(False)
                continue
            if k == 'chosen':
                keep.append(True)
            x, y = ids[:-1], tgt[1:]
            pad = block - len(x)
            X.append(np.array(x + [eot] * pad, dtype=np.int32))
            Y.append(np.array(y + [IGNORE] * pad, dtype=np.int32))
        out[k] = (np.stack(X), np.stack(Y))
    # chosen/rejected 중 하나라도 넘치면 그 쌍은 통째로 버려야 짝이 맞는다
    n = min(len(out['chosen'][0]), len(out['rejected'][0]))
    return {k: (v[0][:n], v[1][:n]) for k, v in out.items()}


def logp(model, x, y, T):
    """답변 토큰들의 로그확률 합. 마스크된 자리는 제외."""
    logits, _ = model(x[:, -T:])
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = (y != IGNORE)
    safe = y.masked_fill(~mask, 0)
    tok_lp = lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * mask).sum(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--init', required=True, help='SFT 체크포인트 (정책·참조 공통 출발점)')
    p.add_argument('--run', required=True)
    p.add_argument('--data', nargs='+', default=['data/sft/dpo_onpolicy.jsonl'])
    p.add_argument('--block-size', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=4,
                   help='순전파가 4배(모델2 x 답변2)라 SFT보다 작게 잡는다')
    p.add_argument('--epochs', type=float, default=1.0,
                   help='DPO는 1 epoch을 넘기면 과최적화가 빠르다')
    p.add_argument('--beta', type=float, default=0.1,
                   help='참조 모델에 묶는 세기. 클수록 덜 움직인다')
    p.add_argument('--lr', type=float, default=5e-6, help='SFT의 1/6. DPO는 작게')
    p.add_argument('--min-lr', type=float, default=5e-7)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--eval-interval', type=int, default=50)
    p.add_argument('--n-val', type=int, default=200)
    p.add_argument('--progress', default='auto', choices=['auto', 'bar', 'plain', 'off'])
    a = p.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT = 'runs/{}'.format(a.run)
    os.makedirs(OUT, exist_ok=True)

    ck = torch.load(a.init, map_location=dev, weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    sp = ck['special']
    Model = GPTv2 if ck['cfg'].get('arch') == 'v2' else GPT

    policy = Model(ck['cfg'], drop=0.0).to(dev)
    policy.load_state_dict(ck['model'])
    ref = Model(ck['cfg'], drop=0.0).to(dev)          # 얼린 기준점
    ref.load_state_dict(ck['model'])
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    T = ck['cfg']['block_size']

    rows = []
    for f in a.data:
        rows += [json.loads(l) for l in open(f, encoding='utf-8')]
    import random
    random.Random(1337).shuffle(rows)
    va, tr = rows[:a.n_val], rows[a.n_val:]
    D_tr = build(tr, tok, sp['user'], sp['assistant'], sp['eot'], a.block_size)
    D_va = build(va, tok, sp['user'], sp['assistant'], sp['eot'], a.block_size)
    n_tr = len(D_tr['chosen'][0])
    max_iters = max(1, int(a.epochs * n_tr / a.batch_size))

    print("{} · {} · {:.2f}M".format(a.init, dev,
                                     sum(q.numel() for q in policy.parameters()) / 1e6))
    print("쌍 {:,} (train {:,} / val {:,}) · {:,}스텝 · β={} · lr={}".format(
        len(rows), n_tr, len(D_va['chosen'][0]), max_iters, a.beta, a.lr))
    print("=" * 72)

    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)

    def batch(D, ix):
        out = []
        for k in ('chosen', 'rejected'):
            X, Y = D[k]
            out.append((torch.from_numpy(X[ix].astype(np.int64)).to(dev),
                        torch.from_numpy(Y[ix].astype(np.int64)).to(dev)))
        return out

    def dpo_loss(pair):
        (xc, yc), (xr, yr) = pair
        pc, pr = logp(policy, xc, yc, T), logp(policy, xr, yr, T)
        with torch.no_grad():
            rc, rr = logp(ref, xc, yc, T), logp(ref, xr, yr, T)
        # 보상 = 정책이 참조보다 이 답변을 얼마나 더 좋아하는가
        margin = (pc - rc) - (pr - rr)
        loss = -F.logsigmoid(a.beta * margin).mean()
        return loss, margin

    @torch.no_grad()
    def evaluate():
        policy.eval()
        n = len(D_va['chosen'][0])
        acc = mar = cnt = 0.0
        for i in range(0, n, a.batch_size):
            ix = np.arange(i, min(i + a.batch_size, n))
            _, margin = dpo_loss(batch(D_va, ix))
            acc += (margin > 0).sum().item()
            mar += margin.sum().item()
            cnt += len(ix)
        policy.train()
        return acc / cnt, mar / cnt

    def lr_at(i):
        if i < a.warmup:
            return a.lr * i / a.warmup
        r = (i - a.warmup) / max(1, max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    bar = Progress(max_iters, mode=a.progress)
    logf = open('{}/train.log'.format(OUT), 'a', encoding='utf-8')

    def say(t):
        bar.write(t)
        logf.write(t + "\n")
        logf.flush()

    say("# {} · {} · DPO · β={} · lr={} · {:,}쌍 {:,}스텝".format(
        time.strftime("%Y-%m-%d %H:%M"), a.run, a.beta, a.lr, n_tr, max_iters))
    base = dict(cfg=ck['cfg'], tokenizer=m, special=sp,
                chars_per_token=ck.get('chars_per_token', 1.0))
    best, t0, ema = -1e9, time.time(), None
    policy.train()

    for it in range(max_iters + 1):
        if it % a.eval_interval == 0:
            acc, mar = evaluate()
            say("step {:>5}  선호정확도 {:.1%}  마진 {:+.3f}  {:.1f}분".format(
                it, acc, mar, (time.time() - t0) / 60))
            if acc > best:
                best = acc
                torch.save({**base, 'model': policy.state_dict(),
                            'pref_acc': acc, 'margin': mar, 'iter': it},
                           '{}/best.pt'.format(OUT))
            torch.save({**base, 'model': policy.state_dict(),
                        'optimizer': opt.state_dict(), 'iter': it, 'best_acc': best},
                       '{}/last.pt'.format(OUT))
        if it >= max_iters:
            break

        for g in opt.param_groups:
            g['lr'] = lr_at(it)
        ix = np.random.randint(n_tr, size=a.batch_size)
        loss, margin = dpo_loss(batch(D_tr, ix))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        v = loss.item()
        ema = v if ema is None else 0.98 * ema + 0.02 * v
        bar.update(it + 1, loss="{:.4f}".format(ema),
                   margin="{:+.2f}".format(margin.mean().item()))

    bar.close()
    say("=" * 72)
    say("완료 · 최고 선호정확도 {:.1%} · {:.1f}분".format(best, (time.time() - t0) / 60))
    say("\n⚠️ val CE로 판정하지 말 것. 반복률·반향률·산술 정답률로 전후를 비교한다.")
    logf.close()


if __name__ == '__main__':
    main()
