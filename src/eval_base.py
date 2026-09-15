"""기반(사전학습) 모델 고정 평가 — 런마다 같은 자로

    .venv/bin/python src/eval_base.py --ckpt runs/22_260909_pre-trained-v4_22M/best.pt

세 가지를 잰다. 전부 **고정 시드**라 두 체크포인트를 나란히 비교할 수 있다.

  출처별 loss   val 분할을 bpe_corpus.py와 같은 규칙으로 재현해 출처(나무위키·도서
               KDC·위키 언어·산술)마다 글자당 loss. "어디가 약한가"를 본다.
  복사 테스트   같은 구간을 두 번 붙이고 2회차 loss 감소. 거리 32~512.
               RAG의 최소 단위 능력(유도)이 어느 거리까지 사는지.
  위치별 loss   문서 경계를 안 넘는 창만 골라 위치별 평균. 문맥이 도움이 되는지.
               (경계를 넘는 창을 섞으면 뒤 위치가 새 문서 앞부분이라 오염된다 — notes/21)

val loss 하나로는 "왜 좋아졌나"를 못 가른다. 출처별로 갈라야 데이터 구성 변경의
효과가 보이고, 복사·위치 테스트가 있어야 문맥 확장의 효과가 보인다.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
EOT = 1


def load(ckpt, block=None):
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    tok = BPE([tuple(x) for x in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    cfg = dict(ck['cfg'])
    if block:
        cfg['block_size'] = block
    m = GPTv2(cfg, drop=0.0).to(DEV)
    sd = {k: v for k, v in ck['model'].items() if 'freqs_cis' not in k}
    m.load_state_dict(sd, strict=False); m.eval()
    return m, tok, ck


@torch.no_grad()
def tok_loss(m, x):
    """(1, T) -> (T-1,) 위치별 loss."""
    lg, _ = m(x[:, :-1])
    return F.cross_entropy(lg.view(-1, lg.size(-1)), x[:, 1:].reshape(-1),
                           reduction='none').float().cpu()


def group_of(d):
    if d.get('src'):
        return d['src']
    if d.get('lang'):
        return "wiki-" + d['lang']
    return "book-" + str(d.get('kdc_name', '?'))


def val_docs(sources, val_every):
    """bpe_corpus.py의 층화 분할을 그대로 재현 — 그룹 안에서 val_every번째."""
    docs = []
    for path in sources:
        for line in open(path, encoding='utf-8'):
            if line.strip():
                d = json.loads(line)
                docs.append((group_of(d), d['text']))
    by_g = collections.defaultdict(list)
    for i, (g, _) in enumerate(docs):
        by_g[g].append(i)
    out = collections.defaultdict(list)
    for g, ids in by_g.items():
        for i in ids[::val_every]:
            out[g].append(docs[i][1])
    return out


def per_source(m, tok, split_json, T, per=60, seed=3):
    sp = json.load(open(split_json))
    vd = val_docs(sp['sources'], sp['val_every'])
    rng = np.random.default_rng(seed)
    # 도서는 KDC가 20종이 넘으니 큰 묶음으로 합친다
    def coarse(g):
        if g.startswith('book-'):
            k = g[5:]
            if '산술' in k: return '산술'                 # make_arith.py가 kdc_name='합성-산술'로 쓴다
            if '문학' in k: return '도서-문학'
            if any(x in k for x in ('과학', '수학', '물리', '천문', '생명', '화학', '지학', '동물', '식물')):
                return '도서-과학'
            return '도서-기타'
        return g
    rows = collections.defaultdict(lambda: [0.0, 0, 0])      # loss합, 토큰, 글자
    for g, docs in vd.items():
        pick = [docs[i] for i in rng.choice(len(docs), min(per, len(docs)), replace=False)]
        for t in pick:
            ids = tok.encode(t)[:T]
            if len(ids) < 32:
                continue
            x = torch.tensor([ids], device=DEV)
            l = tok_loss(m, x)
            r = rows[coarse(g)]
            r[0] += l.sum().item(); r[1] += len(l); r[2] += len(tok.decode(ids[1:]))
    return {g: (v[0] / v[1], v[0] / v[2], v[1]) for g, v in rows.items() if v[1]}


def copy_test(m, val, T, dists=(32, 64, 128, 256, 384, 512), n=24, seed=11):
    rng = np.random.default_rng(seed); out = {}
    for L in dists:
        a1 = a2 = 0.0
        for _ in range(n):
            i = int(rng.integers(0, len(val) - L - 1))
            seg = val[i:i + L].astype(np.int64)
            l = tok_loss(m, torch.tensor(np.concatenate([seg, seg]), device=DEV).unsqueeze(0))
            a1 += l[:L - 1].mean().item(); a2 += l[L:].mean().item()
        out[L] = (a1 / n, a2 / n, 2 * L <= T)
    return out


def position_loss(m, val, T, n=48, seed=5):
    eot = np.where(val == EOT)[0]
    segs = [(a + 1, b) for a, b in zip(np.r_[-1, eot[:-1]], eot) if b - (a + 1) >= T + 1]
    rng = np.random.default_rng(seed); acc = torch.zeros(T - 1); k = 0
    for _ in range(n):
        if not segs:
            break
        a, b = segs[rng.integers(len(segs))]
        i = int(rng.integers(a, b - T))
        acc += tok_loss(m, torch.tensor(val[i:i + T].astype(np.int64), device=DEV).unsqueeze(0)); k += 1
    return acc / max(1, k), k, len(segs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--corpus', default='data/cleaned/corpus_v4')
    ap.add_argument('--block', type=int, default=1024, help='측정 문맥. 훈련 문맥보다 크면 RoPE 외삽')
    ap.add_argument('--per-source', type=int, default=60)
    a = ap.parse_args()

    val = np.load(os.path.join(a.corpus, 'tokens_val.npy'))
    names = [os.path.basename(os.path.dirname(c)).split('_')[0] for c in a.ckpt]
    R = {}
    for c, nm in zip(a.ckpt, names):
        m, tok, ck = load(c, a.block)
        trained = ck['cfg']['block_size']
        print("[{}] {} · 훈련 문맥 {} · 측정 {}".format(nm, c, trained, a.block), flush=True)
        R[nm] = dict(src=per_source(m, tok, os.path.join(a.corpus, 'split.json'), a.block, a.per_source),
                     copy=copy_test(m, val, trained), pos=position_loss(m, val, a.block), T=trained)
        del m
        if DEV == 'mps':
            torch.mps.empty_cache()

    W = 14
    print("\n" + "=" * (22 + W * len(names)))
    print("출처별 글자당 loss (val 분할 재현 · 출처당 {}문서 · 첫 {}토큰)".format(a.per_source, a.block))
    print("{:<22}".format("") + "".join("{:>{w}}".format(n, w=W) for n in names))
    srcs = sorted({g for r in R.values() for g in r['src']})
    for g in srcs:
        print("{:<22}".format(g) + "".join(
            "{:>{w}.4f}".format(R[n]['src'][g][1], w=W) if g in R[n]['src'] else " " * W for n in names))

    print("\n복사 테스트 — 2회차 loss 감소 (음수가 클수록 잘 베낌)")
    print("{:<22}".format("거리") + "".join("{:>{w}}".format(n, w=W) for n in names))
    for L in (32, 64, 128, 256, 384, 512):
        line = "{:<22}".format(L)
        for n in names:
            a1, a2, ok = R[n]['copy'][L]; d = a2 - a1
            mk = "✅" if d < -0.5 else ("△" if d < -0.15 else "❌")
            line += "{:>{w}}".format("{:+.3f} {}{}".format(d, mk, "" if ok else "*"), w=W)
        print(line)
    print("  * = 훈련 문맥 밖(외삽)")

    print("\n위치별 loss — 단일 문서 창 (문맥이 도움이 되면 내려간다)")
    print("{:<22}".format("구간") + "".join("{:>{w}}".format(n, w=W) for n in names))
    for s in range(0, a.block - 1, 128):
        print("{:<22}".format("{}~{}".format(s, s + 128)) + "".join(
            "{:>{w}.3f}".format(R[n]['pos'][0][s:s + 128].mean().item(), w=W) for n in names))
    for n in names:
        p = R[n]['pos'][0]; d = p[-128:].mean().item() - p[:128].mean().item()
        print("  {} 처음→마지막 {:+.3f}  {}  (창 {}개 / 후보 문서 {:,})".format(
            n, d, "✅" if d < -0.05 else "—", R[n]['pos'][1], R[n]['pos'][2]))
    print("=" * (22 + W * len(names)))


if __name__ == '__main__':
    main()
