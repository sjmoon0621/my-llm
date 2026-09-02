"""
한국어 GPT 훈련 (범용 버전)

    # 웹소설로 훈련
    .venv/bin/python -u src/train_gpt.py --data data/cleaned/webnovel/corpus.txt \
        --run 02_260901_pre-trained_5.4M

    # 중단된 훈련 이어서
    .venv/bin/python -u src/train_gpt.py --run 02_260901_pre-trained_5.4M --resume

03_korean_gpt.py에서 개선한 것:
  ① 체크포인트 3종 (best / last / snapshot) — last에 optimizer까지 저장해 **재개 가능**
  ② eval_iters 100 → 20 (오버헤드 14.8% → 3.0%, 실측)
  ③ early stopping
  ④ 데이터 경로·하이퍼파라미터를 인자로
  ⑤ manifest.md 자동 생성
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.nn import functional as F


# ─────────────────────────────────────────────────── 모델
class Head(nn.Module):
    def __init__(self, C, hs, T, drop):
        super().__init__()
        self.key = nn.Linear(C, hs, bias=False)
        self.query = nn.Linear(C, hs, bias=False)
        self.value = nn.Linear(C, hs, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(T, T)))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        return self.drop(F.softmax(wei, dim=-1)) @ self.value(x)


class MultiHead(nn.Module):
    def __init__(self, nh, C, T, drop):
        super().__init__()
        self.heads = nn.ModuleList([Head(C, C // nh, T, drop) for _ in range(nh)])
        self.proj = nn.Linear(C, C)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, C, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(),
                                 nn.Linear(4 * C, C), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, C, nh, T, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.attn = MultiHead(nh, C, T, drop)
        self.ffn = FeedForward(C, drop)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg, drop=0.1):
        super().__init__()
        C, T, V, L, H = (cfg['n_embd'], cfg['block_size'], cfg['vocab_size'],
                         cfg['n_layer'], cfg['n_head'])
        self.block_size = T
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(T, C)
        self.blocks = nn.Sequential(*[Block(C, H, T, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(C)
        self.head = nn.Linear(C, V)
        self.head.weight = self.tok_emb.weight          # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        logits = self.head(self.ln_f(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=50):
        for _ in range(n):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
            idx = torch.cat((idx, torch.multinomial(F.softmax(logits, -1), 1)), 1)
        return idx


# ─────────────────────────────────────────────────── 메인
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/cleaned/webnovel/corpus.txt')
    p.add_argument('--run', required=True, help='runs/ 아래 폴더명')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--n-layer', type=int, default=6)
    p.add_argument('--n-embd', type=int, default=256)
    p.add_argument('--n-head', type=int, default=8)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--max-iters', type=int, default=4600)   # 웹소설 716만자 → 약 4 epoch
    p.add_argument('--eval-interval', type=int, default=500)
    p.add_argument('--eval-iters', type=int, default=20)    # 100 → 20 (오버헤드 15%→3%)
    p.add_argument('--snap-interval', type=int, default=2000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--min-char-freq', type=int, default=5, help='이보다 드문 문자는 <unk>')
    p.add_argument('--patience', type=int, default=5, help='val 개선 없이 버틸 eval 횟수')
    a = p.parse_args()

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT = f'runs/{a.run}'
    os.makedirs(OUT, exist_ok=True)

    # ── 데이터 + vocab (롱테일 자르기)
    print("데이터 로딩...", flush=True)
    corpus = open(a.data, encoding='utf-8').read()
    import collections
    cnt = collections.Counter(corpus)
    chars = sorted([c for c, n in cnt.items() if n >= a.min_char_freq])
    dropped = len(cnt) - len(chars)
    stoi = {c: i + 1 for i, c in enumerate(chars)}   # 0 = <unk>
    itos = {i + 1: c for i, c in enumerate(chars)}
    itos[0] = '□'
    vocab_size = len(chars) + 1
    data = torch.tensor([stoi.get(c, 0) for c in corpus], dtype=torch.long)
    n = int(0.95 * len(data))
    train_data, val_data = data[:n], data[n:]
    epochs = a.max_iters * a.batch_size * a.block_size / len(data)
    print(f"  {len(corpus):,}자 · vocab {vocab_size} "
          f"(빈도<{a.min_char_freq} {dropped}개 제외) · {epochs:.1f} epoch\n")

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - a.block_size, (a.batch_size,))
        x = torch.stack([d[i:i + a.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + a.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    cfg = dict(n_layer=a.n_layer, n_embd=a.n_embd, n_head=a.n_head,
               block_size=a.block_size, vocab_size=vocab_size)
    model = GPT(cfg, a.dropout).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())

    decay = [q for q in model.parameters() if q.dim() >= 2]
    nodecay = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))

    start_iter, best, bad = 0, 1e9, 0
    if a.resume and os.path.exists(f'{OUT}/last.pt'):
        ck = torch.load(f'{OUT}/last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        start_iter, best = ck['iter'] + 1, ck['best_val']
        print(f"▶ 재개: step {start_iter}부터 (best val {best:.4f})\n")

    print(f"모델 {n_params/1e6:.2f}M · {device} · {a.n_layer}층 {a.n_embd}차원 "
          f"{a.n_head}헤드 · 문맥 {a.block_size}")
    print(f"{a.max_iters} 스텝 · eval {a.eval_interval}마다({a.eval_iters}배치) "
          f"· 스냅샷 {a.snap_interval}마다\n" + "="*76)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for split in ['train', 'val']:
            L = torch.zeros(a.eval_iters)
            for k in range(a.eval_iters):
                L[k] = model(*get_batch(split))[1].item()
            out[split] = L.mean().item()
        model.train()
        return out

    def sample(prompt, n=140, temp=0.8):
        ids = [stoi[c] for c in prompt if c in stoi] or [0]
        model.eval()
        o = model.generate(torch.tensor([ids], device=device), n, temperature=temp)
        model.train()
        return ''.join(itos[i] for i in o[0].tolist())

    def lr_at(it):
        if it < a.warmup:
            return a.lr * it / a.warmup
        r = (it - a.warmup) / max(1, a.max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    base = dict(stoi=stoi, itos=itos, cfg=cfg)
    t0 = time.time()
    hist = []

    for it in range(start_iter, a.max_iters + 1):
        for g in opt.param_groups:
            g['lr'] = lr_at(it)

        if it % a.eval_interval == 0:
            L = evaluate()
            el = (time.time() - t0) / 60
            hist.append((it, L['train'], L['val']))
            print(f"\nstep {it:>5}  train {L['train']:.4f}  val {L['val']:.4f}  "
                  f"(ppl {math.exp(L['val']):>6.1f})  격차 {L['val']-L['train']:+.4f}  {el:.1f}분")
            print(f"  → {sample('그는')!r}")

            # ① last — 재개용 (optimizer 포함)
            torch.save({**base, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                        'iter': it, 'best_val': best}, f'{OUT}/last.pt')
            # ② best — val 최저
            if L['val'] < best:
                best, bad = L['val'], 0
                torch.save({**base, 'model': model.state_dict(), 'val': best, 'iter': it},
                           f'{OUT}/best.pt')
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"\n[early stop] val이 {a.patience}회 연속 개선 없음")
                    break
            # ③ snapshot — 학습 과정 연구용 (안 덮어씀)
            if it > 0 and it % a.snap_interval == 0:
                torch.save({**base, 'model': model.state_dict(), 'iter': it,
                            'val': L['val']}, f'{OUT}/snap_{it}.pt')

        if it >= a.max_iters:
            break
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    mins = (time.time() - t0) / 60
    print("\n" + "="*76)
    print(f"완료 · best val {best:.4f} (ppl {math.exp(best):.1f}) · {mins:.1f}분")

    # manifest 자동 생성
    rows = "\n".join(f"| {i} | {t:.4f} | {v:.4f} | {math.exp(v):.1f} | {v-t:+.4f} |"
                     for i, t, v in hist)
    open(f'{OUT}/manifest.md', 'w', encoding='utf-8').write(f"""# {a.run}

## 데이터
- `{a.data}`
- {len(corpus):,}자 · vocab {vocab_size} (빈도<{a.min_char_freq} 문자 {dropped}개 제외)
- **{epochs:.1f} epoch**

## 모델
| | |
|---|---|
| 파라미터 | {n_params/1e6:.2f}M |
| n_embd / n_layer / n_head | {a.n_embd} / {a.n_layer} / {a.n_head} |
| block_size | {a.block_size} |
| dropout | {a.dropout} |
| weight tying | ✅ |

## 훈련
| | |
|---|---|
| 스크립트 | `src/train_gpt.py` |
| lr | {a.lr} → {a.min_lr} (warmup {a.warmup} + cosine) |
| batch × block | {a.batch_size} × {a.block_size} |
| eval | {a.eval_interval}스텝마다 {a.eval_iters}배치 |
| 장비 | {device} |
| 소요 | {mins:.1f}분 |
| **best val** | **{best:.4f} (ppl {math.exp(best):.1f})** |

## 결과
| step | train | val | ppl | 격차 |
|---|---|---|---|---|
{rows}

## 체크포인트
- `best.pt` — val 최저 (배포·생성용)
- `last.pt` — 최종 (optimizer 포함, `--resume`으로 재개)
- `snap_*.pt` — {a.snap_interval}스텝마다 (학습 과정 비교용)
""")
    print(f"manifest: {OUT}/manifest.md")

    print("\n=== 여러 프롬프트 ===")
    for pr in ["그는", "\"", "[", "나는"]:
        print(f"\n[{pr!r}]\n  {sample(pr, 200)!r}")


if __name__ == '__main__':
    main()
