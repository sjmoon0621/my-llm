"""
Phase 1 - 실습 3: 한국어 GPT 처음부터 훈련하기

우리가 직접 크롤링한 클리앙·디시인사이드 글로 소형 GPT를 훈련한다.
셰익스피어가 아니라 **내 데이터, 내 모델**이다.

    .venv/bin/python src/03_korean_gpt.py

약 30분. 훈련 중간중간 샘플을 뽑아주므로
**모델이 점점 한국어를 배워가는 과정**을 눈으로 볼 수 있다.

구조는 study_note 06~12에서 배운 그대로다:
  임베딩 → (어텐션 + FFN) × 6층 → 출력층
"""
import json
import glob
import math
import os
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

# ──────────────────────────────────────────────── 설정
n_layer      = 6        # 블록 수
n_embd       = 256      # 벡터 차원
n_head       = 8        # 헤드 수 (head_size = 32)
block_size   = 128      # 문맥 길이 (글자 128개)
dropout      = 0.1

batch_size    = 48
max_iters     = 6000
eval_interval = 500
eval_iters    = 100
learning_rate = 3e-4
warmup_iters  = 200
min_lr        = 3e-5

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
OUT = 'runs/korean-gpt'


# ──────────────────────────────────────────────── 데이터
def load_corpus():
    texts = []
    for f in sorted(glob.glob('data/cleaned/*/*.jsonl')):
        for line in open(f, encoding='utf-8'):
            if line.strip():
                b = json.loads(line).get('body', '')
                if b:
                    texts.append(b)
    return "\n\n".join(texts)


print("데이터 로딩...", flush=True)
corpus = load_corpus()
chars = sorted(set(corpus))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[i] for i in l)

data = torch.tensor(encode(corpus), dtype=torch.long)
n = int(0.95 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"  {len(corpus):,}자 · vocab {vocab_size} · train {len(train_data):,} / val {len(val_data):,}\n")


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ──────────────────────────────────────────────── 모델 (study_note 06~12)
class Head(nn.Module):
    """single-head self-attention — [[07-어텐션-2]]"""
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5      # scaled
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # causal
        wei = self.drop(F.softmax(wei, dim=-1))
        return wei @ self.value(x)


class MultiHead(nn.Module):
    """[[08-multi-head]]"""
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.drop(self.proj(out))


class FeedForward(nn.Module):
    """[[10-FFN]] — 4배로 넓혔다 좁힌다"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """[[11-residual과-layernorm]] — pre-norm + residual"""
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHead(n_head, n_embd // n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # 소통 + 고속도로
        x = x + self.ffn(self.ln2(x))    # 계산 + 고속도로
        return x


class GPT(nn.Module):
    """[[12-GPT-전체구조]]"""
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)   # [[09-위치-인코딩]]
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.head.weight = self.tok_emb.weight            # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50):
        """[[15-생성-전략]] — temperature + top-k"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]        # 문맥 길이 초과분은 자른다
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx


# ──────────────────────────────────────────────── 훈련
@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            losses[k] = model(X, Y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    """[[13-하이퍼파라미터]] — warmup + cosine decay"""
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    r = (it - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * r))


def sample(model, prompt="오늘", n=180, temp=0.8):
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]], device=device)
    return decode(model.generate(ids, n, temperature=temp)[0].tolist())


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    model = GPT().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"모델: {n_params/1e6:.2f}M 파라미터  ·  device={device}")
    print(f"  n_layer={n_layer} n_embd={n_embd} n_head={n_head} block_size={block_size}\n")

    # weight decay를 임베딩·LayerNorm에는 걸지 않는다 ([[03-토큰과-임베딩]] Q&A)
    decay = [p for n_, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n_, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': 0.1},
         {'params': nodecay, 'weight_decay': 0.0}], lr=learning_rate, betas=(0.9, 0.95))

    print("훈련 전 생성 (순수 쓰레기):")
    print(f"  {sample(model, '오늘', 100)!r}\n")
    print("="*76)

    t0 = time.time()
    best = 1e9
    for it in range(max_iters + 1):
        for g in optimizer.param_groups:
            g['lr'] = get_lr(it)

        if it % eval_interval == 0:
            L = estimate_loss(model)
            el = time.time() - t0
            ppl = math.exp(L['val'])
            print(f"\nstep {it:>5}  train {L['train']:.4f}  val {L['val']:.4f}  "
                  f"(ppl {ppl:>6.1f})  lr {get_lr(it):.1e}  {el/60:.1f}분")
            print(f"  → {sample(model, '오늘', 120)!r}")
            if L['val'] < best:
                best = L['val']
                torch.save({'model': model.state_dict(), 'stoi': stoi, 'itos': itos,
                            'cfg': dict(n_layer=n_layer, n_embd=n_embd, n_head=n_head,
                                        block_size=block_size, vocab_size=vocab_size)},
                           f'{OUT}/best.pt')

        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print("\n" + "="*76)
    print(f"완료. best val loss {best:.4f} (ppl {math.exp(best):.1f}) · {(time.time()-t0)/60:.1f}분")
    print(f"체크포인트: {OUT}/best.pt\n")

    print("=== 여러 프롬프트로 생성 ===")
    for p in ["오늘", "안녕하세요", "질문이 있는데", "혹시"]:
        print(f"\n[{p}]\n  {sample(model, p, 200)!r}")
