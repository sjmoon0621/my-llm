"""모델 내부 시각화 — HTML로 출력

    .venv/bin/python visualize/viz.py lens   --ckpt runs/10_.../best.pt -p "빛의 속도는 초속 30만"
    .venv/bin/python visualize/viz.py cand   --ckpt runs/11_.../best.pt -p "너 누구야?"
    .venv/bin/python visualize/viz.py embed  --ckpt runs/10_.../best.pt

출력: visualize/out/*.html  (브라우저로 열면 됨)

────────────────────────────────────────────────────────────────
왜 matplotlib이 아니라 HTML인가
────────────────────────────────────────────────────────────────
우리 토큰이 전부 한글이다. matplotlib은 한글 폰트를 따로 잡아주지 않으면
전부 네모(□)로 나온다. HTML은 브라우저가 알아서 렌더링한다.
의존성도 안 늘어나고, 나중에 VM에 올려 브라우저로 볼 수도 있다.

────────────────────────────────────────────────────────────────
세 가지가 보여주는 것
────────────────────────────────────────────────────────────────
  lens   층마다 무엇을 예측하려 했나  <- "사고 과정"에 가장 가깝다
  cand   생성 시점에 무엇과 고민했나
  embed  단어들을 벡터 공간에 어떻게 배치했나
"""
import argparse
import html
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from bpe import BPE                                            # noqa: E402
from train_gpt import GPT, CharTok                             # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')

CSS = """<style>
:root{--bg:#0f1115;--fg:#e6e6e6;--dim:#8b93a7;--card:#171a21;--line:#2a2f3a;--acc:#6ea8fe}
@media(prefers-color-scheme:light){:root{--bg:#fafafa;--fg:#1a1a1a;--dim:#666;--card:#fff;--line:#ddd}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:14px/1.6 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:19px;margin:0 0 4px} h2{font-size:15px;margin:28px 0 8px;color:var(--acc)}
.sub{color:var(--dim);font-size:12px;margin-bottom:20px}
.note{background:var(--card);border-left:3px solid var(--acc);padding:10px 14px;
 border-radius:0 6px 6px 0;margin:12px 0;font-size:13px;color:var(--dim)}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--card)}
.tok{display:inline-block;padding:1px 5px;border-radius:4px;margin:1px;font-family:ui-monospace,monospace}
.lay{color:var(--dim);font-variant-numeric:tabular-nums}
.bar{display:inline-block;height:9px;border-radius:2px;background:var(--acc);vertical-align:middle}
</style>"""


def load(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    meta = ck.get('tokenizer')
    if meta is None:
        itos = ck['itos']
        tok = CharTok([itos[i] for i in range(1, len(itos))])
    elif meta['kind'] == 'bpe':
        tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    else:
        tok = CharTok(meta['vocab'][1:])
    arch = ck['cfg'].get('arch', 'v1')
    model = (GPTv2 if arch == 'v2' else GPT)(ck['cfg'], drop=0.0).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, tok, ck, arch


@torch.no_grad()
def layer_states(model, idx, arch):
    """각 층을 지난 뒤의 은닉 벡터를 전부 모은다. [층0 입력, 층1 출력, ..., 층L 출력]"""
    if arch == 'v2':
        x = model.tok_emb(idx)
        f = model.freqs_cis[:idx.shape[1]]
        states = [x]
        for blk in model.blocks:
            x = blk(x, f)
            states.append(x)
        return states, model.norm_f
    T = idx.shape[1]
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(T, device=idx.device))
    states = [x]
    for blk in model.blocks:
        x = blk(x)
        states.append(x)
    return states, model.ln_f


def heat(p, lo=0.0, hi=1.0):
    """확률 -> 배경색. 낮으면 투명, 높으면 파랑."""
    a = max(0.0, min(1.0, (p - lo) / max(1e-9, hi - lo)))
    return "background:rgba(110,168,254,{:.3f})".format(a * 0.55)


def esc(s):
    return html.escape(s).replace(' ', '␣').replace('\n', '⏎')


# ─────────────────────────────────────────────── ② Logit Lens
def cmd_lens(a):
    model, tok, ck, arch = load(a.ckpt)
    ids = tok.encode(a.prompt)
    idx = torch.tensor([ids])
    states, norm_f = layer_states(model, idx, arch)

    rows = []
    for li, h in enumerate(states):
        logits = model.head(norm_f(h))[0, -1]        # 마지막 위치의 예측
        p = F.softmax(logits, -1)
        v, i = p.topk(a.topk)
        rows.append((li, [(tok.vocab[j], s) for s, j in zip(v.tolist(), i.tolist())]))

    body = ["<h1>Logit Lens — 층마다 무엇을 예측하려 했나</h1>",
            "<div class=sub>{} · {} · {}층</div>".format(
                esc(os.path.basename(os.path.dirname(a.ckpt))), arch, ck['cfg']['n_layer']),
            "<div class=note>모델 내부 벡터를 <b>각 층에서 출력층에 통과</b>시켜, "
            "그 시점의 예측을 본다. 층을 지나며 예측이 어떻게 구체화되는지 보인다."
            "<br>층 0 = 임베딩만 (아직 아무 계산도 안 함)</div>",
            "<h2>입력</h2><div>{}</div>".format(
                "".join('<span class=tok style="background:var(--card)">{}</span>'.format(
                    esc(tok.vocab[t])) for t in ids)),
            "<h2>층별 예측 (상위 {})</h2><div class=scroll><table><tr><th>층</th>".format(a.topk)]
    body += ["<th>{}위</th>".format(k + 1) for k in range(a.topk)]
    body.append("</tr>")
    for li, top in rows:
        tag = "임베딩" if li == 0 else "층 {}".format(li)
        body.append("<tr><td class=lay>{}</td>".format(tag))
        for t, s in top:
            body.append('<td style="{}"><b>{}</b> <span class=lay>{:.3f}</span></td>'.format(
                heat(s, 0, max(0.3, rows[-1][1][0][1])), esc(t), s))
        body.append("</tr>")
    body.append("</table></div>")

    # 1위가 언제 확정되는가
    finals = rows[-1][1][0][0]
    first = next((li for li, top in rows if top[0][0] == finals), None)
    body.append("<div class=note>최종 예측 <b>{}</b> 이(가) 1위가 된 시점: "
                "<b>층 {}</b> / 전체 {}층</div>".format(esc(finals), first, ck['cfg']['n_layer']))
    write("lens", body, a.prompt)


# ─────────────────────────────────────────────── ③ 생성 후보
def cmd_cand(a):
    model, tok, ck, arch = load(a.ckpt)
    sp = ck.get('special')
    T = ck['cfg']['block_size']
    ids = ([sp['user']] + tok.encode(a.prompt) + [sp['assistant']]) if sp \
        else (tok.encode(a.prompt) or [tok.eot_id])
    start = len(ids)
    idx = torch.tensor([ids])
    steps = []
    with torch.no_grad():
        for _ in range(a.n):
            logits, _ = model(idx[:, -T:])
            lg = logits[0, -1] / a.temp
            p = F.softmax(lg, -1)
            v, i = p.topk(a.topk)
            nx = torch.multinomial(p, 1)
            steps.append((tok.vocab[nx.item()],
                          [(tok.vocab[j], s) for s, j in zip(v.tolist(), i.tolist())],
                          float(p[nx.item()])))
            idx = torch.cat((idx, nx.view(1, 1)), 1)
            if nx.item() == tok.eot_id:
                break

    body = ["<h1>생성 후보 — 무엇과 고민했나</h1>",
            "<div class=sub>{} · {} · temperature {}</div>".format(
                esc(os.path.basename(os.path.dirname(a.ckpt))), arch, a.temp),
            "<div class=note>토큰을 하나 뽑을 때마다 상위 후보와 확률을 보여준다. "
            "1위 확률이 <b>계속 높으면 반복 루프</b>에 빠진 것이고, "
            "낮으면 모델이 갈피를 못 잡는 중이다.</div>",
            "<h2>생성 결과</h2><div>{}</div>".format(
                "".join('<span class=tok style="{}">{}</span>'.format(
                    heat(pr, 0, 1), esc(t)) for t, _, pr in steps)),
            "<h2>단계별 후보</h2><div class=scroll><table>"
            "<tr><th>#</th><th>선택</th><th>확률</th>"]
    body += ["<th>후보 {}</th>".format(k + 1) for k in range(a.topk)]
    body.append("</tr>")
    for n, (chosen, top, pr) in enumerate(steps):
        body.append('<tr><td class=lay>{}</td><td><b>{}</b></td>'
                    '<td class=lay>{:.3f}<span class=bar style="width:{:.0f}px"></span></td>'.format(
                        n, esc(chosen), pr, pr * 60))
        for t, s in top:
            mark = " style='outline:1px solid var(--acc)'" if t == chosen else ""
            body.append('<td style="{}"{}>{} <span class=lay>{:.2f}</span></td>'.format(
                heat(s), mark, esc(t), s))
        body.append("</tr>")
    body.append("</table></div>")
    avg = sum(p for _, _, p in steps) / max(1, len(steps))
    body.append("<div class=note>선택된 토큰의 평균 확률 <b>{:.3f}</b> — "
                "높을수록 모델이 확신하며(=반복하기 쉬움), 낮을수록 다양하다.</div>".format(avg))
    write("candidates", body, a.prompt)


# ─────────────────────────────────────────────── ④ 임베딩 공간
def cat_of(t):
    if len(t) >= 1 and all('가' <= c <= '힣' for c in t):
        return ('한글', '#6ea8fe')
    if all(c.isascii() and c.isalpha() for c in t.strip()) and t.strip():
        return ('라틴', '#f0883e')
    if any(c.isdigit() for c in t):
        return ('숫자', '#3fb950')
    if all(0x4E00 <= ord(c) <= 0x9FFF for c in t):
        return ('한자', '#d29922')
    return ('기호·기타', '#8b93a7')


def cmd_embed(a):
    model, tok, ck, arch = load(a.ckpt)
    W = model.tok_emb.weight.detach().numpy()
    # PCA (sklearn 없이 SVD로)
    X = W - W.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    var = (S[:2] ** 2).sum() / (S ** 2).sum()

    n = min(a.points, len(tok.vocab))
    step = max(1, len(tok.vocab) // n)
    sel = list(range(0, len(tok.vocab), step))
    zs = Z[sel]
    lo, hi = zs.min(0), zs.max(0)
    Wd, H = 1000, 620

    def px(z):
        return ((z - lo) / np.maximum(1e-9, hi - lo) * np.array([Wd - 60, H - 60])
                + np.array([30, 30]))

    pts, counts = [], {}
    for k in sel:
        c, color = cat_of(tok.vocab[k])
        counts[c] = counts.get(c, 0) + 1
        x, y = px(Z[k])
        pts.append('<circle cx="{:.1f}" cy="{:.1f}" r="2.2" fill="{}" opacity=".62">'
                   '<title>{}</title></circle>'.format(x, H - y, color,
                                                       html.escape(tok.vocab[k])))
    # 눈에 띄는 토큰 몇 개는 이름표
    labels = []
    for t in ['그', '의', '있다', '1', 'the', ' and', '.', ',', '<unk>', '<|endoftext|>']:
        if t in tok.stoi:
            k = tok.stoi[t]
            x, y = px(Z[k])
            labels.append('<text x="{:.1f}" y="{:.1f}" font-size="11" fill="var(--fg)">{}</text>'
                          .format(x + 5, H - y, html.escape(t)))

    legend = " ".join(
        '<span class=tok style="background:{}22;color:{}">{} {:,}</span>'.format(
            cat_of(k)[1], cat_of(k)[1], k, v)
        for k, v in sorted(counts.items(), key=lambda x: -x[1])
        for _ in [0] if True)
    # 위 표현이 복잡하므로 다시
    legend = " ".join('<span class=tok style="background:{c}22;color:{c}">{n} {v:,}</span>'.format(
        c=dict(한글='#6ea8fe', 라틴='#f0883e', 숫자='#3fb950', 한자='#d29922').get(k, '#8b93a7'),
        n=k, v=v) for k, v in sorted(counts.items(), key=lambda x: -x[1]))

    body = ["<h1>임베딩 공간 — 단어를 어떻게 배치했나</h1>",
            "<div class=sub>{} · {} · vocab {:,} · {}차원을 2차원으로 (PCA)</div>".format(
                esc(os.path.basename(os.path.dirname(a.ckpt))), arch,
                len(tok.vocab), W.shape[1]),
            "<div class=note>토큰 벡터 {:,}개를 주성분 2개로 투영했다. "
            "이 2축이 전체 분산의 <b>{:.1%}</b>를 설명한다 — 나머지는 안 보이는 차원에 있다."
            "<br>같은 색끼리 뭉치면 모델이 <b>문자 종류를 구분해 배치</b>했다는 뜻이다. "
            "점에 마우스를 올리면 토큰이 보인다.</div>".format(len(sel), var),
            "<div>{}</div>".format(legend),
            '<div class=scroll style="padding:8px"><svg width="{}" height="{}">{}{}</svg></div>'.format(
                Wd, H, "".join(pts), "".join(labels))]
    write("embeddings", body, "")


def write(name, body, title):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name + '.html')
    open(p, 'w', encoding='utf-8').write(
        '<!doctype html><meta charset="utf-8"><title>{}</title>{}<div class=wrap>{}</div>'.format(
            html.escape(title or name), CSS, "".join(body)))
    print("-> {}".format(p))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['lens', 'cand', 'embed'])
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('-p', '--prompt', default='빛의 속도는 초속 30만')
    ap.add_argument('-k', '--topk', type=int, default=5)
    ap.add_argument('-n', type=int, default=30, help='cand: 생성 토큰 수')
    ap.add_argument('-t', '--temp', type=float, default=0.8)
    ap.add_argument('--points', type=int, default=2500, help='embed: 표시할 토큰 수')
    a = ap.parse_args()
    {'lens': cmd_lens, 'cand': cmd_cand, 'embed': cmd_embed}[a.cmd](a)
