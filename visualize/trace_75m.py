"""75M 모델 한 번의 forward를 실제 값으로 기록해 연산 과정 시각화 페이지를 만든다.

    .venv/bin/python visualize/trace_75m.py
    .venv/bin/python visualize/trace_75m.py --ckpt runs/26_sft-tool-forced_75M/best.pt -p "태양계에서 가장 큰 행성은?"

출력: visualize/out/forward_75m.html (색으로 표시), forward_75m_num.html ([ ] 안 실제 숫자로 표시)
페이지 틀: visualize/forward_template.html — 이 스크립트가 trace JSON을 끼워 넣는다.

────────────────────────────────────────────────────────────────
무엇을 기록하나
────────────────────────────────────────────────────────────────
다음 토큰을 예측하는 것은 **마지막 위치**의 벡터다. 그래서 층마다 마지막 위치가
거치는 중간값(정규화, Q·K·V, 헤드별 점수와 softmax, 가중합, Wo, 잔차, SwiGLU)을
모두 남기고, 어텐션이 참고하는 **앞 위치들의 K·V**도 함께 남긴다.
1·2층과 마지막 층은 화면에서 천천히 보여 주므로 가중치 일부(썸네일)와
"내적 한 칸" 데모에 쓸 실제 열도 남긴다.

기록값은 모델 forward를 다시 부르지 않고 **같은 식을 손으로 따라 계산**한다.
그래서 끝에서 model(idx)의 logits와 비교해 손 계산이 실제 모델과 같은지 확인한다
(차이가 1e-3을 넘으면 중단).
"""
import argparse
import base64
import json
import math
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))
from gen import LM                                             # noqa: E402
from model_v2 import apply_rope                                # noqa: E402

DETAIL_LAYERS = (0, 1)        # 천천히(틱) 보여 줄 앞쪽 층. 마지막 층은 자동으로 추가
THUMB = 48                    # 가중치 썸네일 한 변
DEMO_OUT = 4                  # 내적 데모로 보여 줄 출력 칸 수


def enc(a):
    """float 배열 → {n: 모양, b: float32 base64}. 숫자판이 실제 값을 그대로 쓰도록 반올림하지 않는다."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    return {'n': list(a.shape), 'b': base64.b64encode(a.tobytes()).decode()}


def corner(M):
    """행렬의 앞 4행·5열 + 마지막 행·열의 실제 값. 숫자판에서 [[…], ⋮, […]] 로 쓴다."""
    M = M.detach().float().numpy() if hasattr(M, 'detach') else M
    ri = [0, 1, 2, 3, M.shape[0] - 1]
    ci = [0, 1, 2, 3, 4, M.shape[1] - 1]
    return {'shape': list(M.shape), 'v': [[round(float(M[i, j]), 4) for j in ci] for i in ri]}


def r4(a):
    return [round(float(v), 4) for v in np.asarray(a).ravel()]


def thumb(W):
    """(out, in) 가중치에서 THUMB×THUMB 칸을 등간격으로 뽑는다 (평균을 내면 패턴이 뭉개진다)."""
    W = W.detach().float().numpy()
    ri = np.linspace(0, W.shape[0] - 1, THUMB).astype(int)
    ci = np.linspace(0, W.shape[1] - 1, THUMB).astype(int)
    return enc(W[np.ix_(ri, ci)])


def demo(W, x):
    """y = W x 의 앞 DEMO_OUT칸을 '입력 × 가중치 열'로 풀어 쓸 재료. W: (out, in)."""
    W = W.detach().float()
    rows = []
    for j in range(DEMO_OUT):
        w = W[j]
        rows.append({'w': r4(w), 'y': round(float(w @ x), 4)})
    return rows


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/26_sft-tool-forced_75M/best.pt')
    ap.add_argument('-p', '--prompt', default='태양계에서 가장 큰 행성은?')
    ap.add_argument('--temp', type=float, default=0.7)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--more', type=int, default=24, help='첫 토큰 뒤에 빠르게 보여 줄 토큰 수')
    ap.add_argument('--template', default=os.path.join(HERE, 'forward_template.html'))
    ap.add_argument('--out', default=os.path.join(HERE, 'out', 'forward_75m.html'))
    a = ap.parse_args()

    lm = LM(os.path.join(ROOT, a.ckpt) if not os.path.isabs(a.ckpt) else a.ckpt)
    m, cfg, tok, sp = lm.model, lm.cfg, lm.tok, lm.special
    C, H, L = cfg['n_embd'], cfg['n_head'], cfg['n_layer']
    KV = cfg.get('n_kv_head', H)
    hd = C // H
    ids = lm.encode_chat([('user', a.prompt)])
    T = len(ids)
    names = {sp['user']: '<|user|>', sp['assistant']: '<|assistant|>', sp['eot']: '<|endoftext|>'}
    piece = lambda t: names.get(t, tok.decode([t]))
    detail = set(DETAIL_LAYERS) | {L - 1}

    idx = torch.tensor([ids])
    x = m.tok_emb(idx)[0]                                        # (T, C)
    f = m.freqs_cis[:T]
    trace = {
        'meta': {
            'model': os.path.basename(os.path.dirname(a.ckpt)), 'params': lm.n_params,
            'n_layer': L, 'd': C, 'n_head': H, 'n_kv': KV, 'hd': hd,
            'hidden': m.blocks[0].ffn.hidden, 'vocab': cfg['vocab_size'],
            'prompt': a.prompt, 'temp': a.temp, 'top_k': a.top_k, 'seed': a.seed,
            'tied': m.head.weight.data_ptr() == m.tok_emb.weight.data_ptr(),
            'detail': sorted(detail),
        },
        'tokens': [{'id': t, 'p': piece(t)} for t in ids],
        'emb': enc(x),
        'E': thumb(m.tok_emb.weight),
        'Ec': corner(m.tok_emb.weight),
        'emb_demo': r4(x[-1][:12]),
        'layers': [],
    }

    for li, blk in enumerate(m.blocks):
        at = blk.attn
        rec = {'x_in': enc(x[-1])}
        h1 = blk.n1(x)                                           # (T, C)
        rec['n1'] = enc(h1[-1])
        q = at.wq(h1).view(T, H, hd).transpose(0, 1)             # (H, T, hd)
        k = at.wk(h1).view(T, KV, hd).transpose(0, 1)
        v = at.wv(h1).view(T, KV, hd).transpose(0, 1)
        rec['q_raw'], rec['k_raw'] = enc(q[:, -1]), enc(k[:, -1])
        if at.qk_norm:
            q, k = at.q_norm(q), at.k_norm(k)
        rec['q_norm'] = enc(q[:, -1])
        q = apply_rope(q.unsqueeze(0), f).squeeze(0)
        k = apply_rope(k.unsqueeze(0), f).squeeze(0)
        rec['q'], rec['k'], rec['v'] = enc(q[:, -1]), enc(k), enc(v)   # k, v: (KV, T, hd) 전 위치
        rep = H // KV
        kk, vv = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        sc = (q[:, -1:] @ kk.transpose(1, 2))[:, 0] / math.sqrt(hd)  # (H, T) 마지막 위치 질의
        pr = F.softmax(sc, dim=-1)
        y = (pr.unsqueeze(1) @ vv)[:, 0]                         # (H, hd)
        rec['score'] = [r4(s) for s in sc]
        rec['prob'] = [r4(p) for p in pr]
        rec['head_out'] = enc(y)
        # 다른 위치들도 같은 방식으로 계산해야 다음 층 입력이 된다 (화면에는 마지막 위치만)
        full = F.scaled_dot_product_attention(q.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0),
                                              is_causal=True)[0]  # (H, T, hd)
        cat = full.transpose(0, 1).reshape(T, C)
        o = at.wo(cat)
        rec['o'] = enc(o[-1])
        x = x + o
        rec['x_mid'] = enc(x[-1])
        h2 = blk.n2(x)
        rec['n2'] = enc(h2[-1])
        g, u = blk.ffn.w_gate(h2), blk.ffn.w_up(h2)
        act = F.silu(g) * u
        dn = blk.ffn.w_down(act)
        rec['gate'], rec['up'], rec['act'], rec['down'] = enc(g[-1]), enc(u[-1]), enc(act[-1]), enc(dn[-1])
        x = x + dn
        rec['x_out'] = enc(x[-1])
        rec['norm'] = round(float(x[-1].norm()), 3)
        if li in detail:
            rec['W'] = {n: thumb(w) for n, w in (('wq', at.wq.weight), ('wk', at.wk.weight),
                                                 ('wv', at.wv.weight), ('wo', at.wo.weight),
                                                 ('gate', blk.ffn.w_gate.weight), ('up', blk.ffn.w_up.weight),
                                                 ('down', blk.ffn.w_down.weight))}
            rec['Wc'] = {n: corner(w.t()) for n, w in (('wq', at.wq.weight), ('wk', at.wk.weight),
                                                        ('wv', at.wv.weight), ('wo', at.wo.weight),
                                                        ('gate', blk.ffn.w_gate.weight), ('up', blk.ffn.w_up.weight),
                                                        ('down', blk.ffn.w_down.weight))}
            rec['demo'] = {'wq_in': r4(h1[-1]), 'wq': demo(at.wq.weight, h1[-1]),
                           'gate_in': r4(h2[-1]), 'gate': demo(blk.ffn.w_gate.weight, h2[-1])}
        trace['layers'].append(rec)

    xf = m.norm_f(x)[-1]
    logits = m.head(xf)
    ref = m(idx)[0][0, -1]
    diff = float((logits - ref).abs().max())
    print(f'logits 재구성 오차 max|diff| = {diff:.2e}')
    if diff > 1e-3:
        raise SystemExit('손 계산이 모델과 다르다 — 중단')

    lg = logits.clone()
    if lm.ban:
        lg[list(lm.ban)] = float('-inf')
    top = torch.topk(lg, a.top_k)
    scaled = top.values / a.temp
    probs = F.softmax(scaled, dim=-1)
    g = torch.Generator().manual_seed(a.seed)
    u = float(torch.rand(1, generator=g))
    cum = torch.cumsum(probs, 0)
    pick = int((cum < u).sum().clamp(max=a.top_k - 1))
    first = int(top.indices[pick])
    full_p = F.softmax(logits, dim=-1)
    hw = m.head.weight
    trace['final'] = {
        'xf': enc(xf), 'xf_demo': r4(xf),
        'head_demo': [{'id': int(t), 'p': piece(int(t)), 'w': r4(hw[int(t)]), 'y': round(float(logits[int(t)]), 4)}
                      for t in top.indices[:3]],
        'logit_hist': np.histogram(logits.numpy(), bins=60)[0].tolist(),
        'logit_range': [round(float(logits.min()), 3), round(float(logits.max()), 3)],
        'top': [{'id': int(t), 'p': piece(int(t)), 'logit': round(float(top.values[i]), 4),
                 'scaled': round(float(scaled[i]), 4), 'prob': round(float(probs[i]), 5),
                 'raw_prob': round(float(full_p[int(t)]), 5)} for i, t in enumerate(top.indices)],
        'u': round(u, 5), 'pick': pick, 'token': {'id': first, 'p': piece(first)},
        'diff': diff,
    }

    torch.manual_seed(a.seed)
    rest = []
    stop = {sp['eot'], sp['user']}
    seq = ids + [first]
    for t in lm.generate(seq, n=a.more, temp=a.temp, top_k=a.top_k, rep=1.0, stop=stop):
        rest.append({'id': int(t), 'p': piece(int(t))})
    trace['rest'] = rest

    data = json.dumps(trace, ensure_ascii=False, separators=(',', ':'))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(os.path.splitext(a.out)[0] + '.json', 'w', encoding='utf-8').write(data)
    tpl = open(a.template, encoding='utf-8').read().replace('/*__TRACE__*/null', data)
    num_out = os.path.splitext(a.out)[0] + '_num.html'
    for path, style in ((a.out, 'color'), (num_out, 'num')):
        page = tpl.replace("/*__STYLE__*/'color'", repr(style))
        open(path, 'w', encoding='utf-8').write(page)
    print(f'첫 토큰 {first} {piece(first)!r} (top-{a.top_k} 중 {pick}번째, p={float(probs[pick]):.3f}, u={u:.3f})')
    print('이어서:', ''.join(r['p'] for r in rest))
    print(f'{a.out}, {num_out}  (각 {len(page) / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
