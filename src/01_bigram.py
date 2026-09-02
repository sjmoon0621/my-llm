"""
Phase 1 - 실습 1: Bigram 언어 모델

읽고 실행하면서 원리를 보는 파일이다. 고칠 것 없다. 그냥 돌려라.

    .venv/bin/python src/01_bigram.py

이 프로그램은 7단계를 차례로 출력한다. 각 단계에서 "무엇이 어떤 모양인가"를
직접 찍어보게 되어 있다. 출력이 나올 때마다 위쪽 주석과 대조해가며 읽을 것.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)          # 매번 같은 결과가 나오게 난수 고정
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

def 단계(n, 제목):
    print(f"\n{'='*70}\n[{n}] {제목}\n{'='*70}")


# ══════════════════════════════════════════════════════════════════ 1
단계(1, "원본 텍스트")

with open('data/tinyshakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(f"전체 길이: {len(text):,} 글자")
print("--- 앞 120글자 ---")
print(text[:120])


# ══════════════════════════════════════════════════════════════════ 2
단계(2, "어휘(vocabulary) 만들기")
# 컴퓨터는 글자를 모른다. 숫자만 안다.
# 그래서 등장하는 모든 고유 문자를 모아 번호를 매긴다.

chars = sorted(set(text))        # set: 중복 제거 / sorted: 정렬
vocab_size = len(chars)

print(f"고유 문자 개수(vocab_size) = {vocab_size}")
print(f"문자 목록: {''.join(chars)!r}")


# ══════════════════════════════════════════════════════════════════ 3
단계(3, "문자 <-> 숫자 변환")

stoi = {ch: i for i, ch in enumerate(chars)}   # string to integer
itos = {i: ch for i, ch in enumerate(chars)}   # integer to string

def encode(s):  return [stoi[c] for c in s]    # 문자열 -> 숫자 리스트
def decode(l):  return ''.join(itos[i] for i in l)

print(f"encode('Hello') = {encode('Hello')}")
print(f"decode({encode('Hello')}) = {decode(encode('Hello'))!r}")

# 텍스트 전체를 숫자로 바꿔 텐서에 담는다
data = torch.tensor(encode(text), dtype=torch.long)
print(f"\n전체 데이터 텐서: shape={tuple(data.shape)}, dtype={data.dtype}")
print(f"앞 20개 숫자: {data[:20].tolist()}")

# 앞 90%는 훈련용, 뒤 10%는 검증용 (외웠는지 vs 배웠는지 구분하려고)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"train={len(train_data):,}  val={len(val_data):,}")


# ══════════════════════════════════════════════════════════════════ 4
단계(4, "배치 만들기 — x와 y가 왜 1칸 어긋나는가")

batch_size = 32     # 한 번에 처리할 시퀀스 개수
block_size = 8      # 한 시퀀스의 길이 (= 최대 문맥 길이)

def get_batch(split):
    d = train_data if split == 'train' else val_data
    # 무작위 시작 위치 batch_size개를 뽑는다
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i     : i+block_size  ] for i in ix])   # 입력
    y = torch.stack([d[i + 1 : i+block_size+1] for i in ix])   # 정답 = 입력을 1칸 민 것
    return x.to(device), y.to(device)

xb, yb = get_batch('train')
print(f"x shape = {tuple(xb.shape)}   (배치 크기, 문맥 길이)")
print(f"y shape = {tuple(yb.shape)}")
print(f"\nx[0] = {xb[0].tolist()}  ->  {decode(xb[0].tolist())!r}")
print(f"y[0] = {yb[0].tolist()}  ->  {decode(yb[0].tolist())!r}")

print("\n※ 시퀀스 하나에 학습 예시가 8개 들어있다:")
for t in range(block_size):
    문맥 = xb[0][:t+1].tolist()
    정답 = yb[0][t].item()
    print(f"   {decode(문맥)!r:<12} 다음은 -> {decode([정답])!r}")


# ══════════════════════════════════════════════════════════════════ 5
단계(5, "모델 — 표 한 장이 전부다")

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # (65 x 65) 표. i번째 행 = "문자 i 다음에 올 각 문자의 점수"
        self.표 = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (B, T) 정수 -> 표에서 해당 행을 꺼내온다
        logits = self.표(idx)                    # (B, T, C)  C = vocab_size = 65
        if targets is None:
            return logits, None
        # cross_entropy는 (N, C)와 (N,)을 원한다 -> 배치와 시간축을 하나로 편다
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]            # 마지막 시점만 (B, C)
            probs = F.softmax(logits, dim=-1)    # 점수 -> 확률
            next_idx = torch.multinomial(probs, 1)   # 확률대로 하나 뽑기
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

model = BigramLanguageModel(vocab_size).to(device)
logits, loss = model(xb, yb)

print(f"파라미터 수 = {sum(p.numel() for p in model.parameters()):,}  (= 65 x 65)")
print(f"logits shape = {tuple(logits.shape)}   (배치, 시간, 어휘)")

import math
print(f"\n훈련 전 loss  = {loss.item():.4f}")
print(f"이론 기준값   = {math.log(vocab_size):.4f}   (= ln 65, '완전히 균등하게 모를 때')")
print(f"\n※ 실측이 이론값보다 0.5 정도 높다. 이게 정상이고, 이유가 중요하다.")
print(f"   표의 초기값이 정규분포 난수라, 모델은 '균등하게 모르는' 상태가 아니라")
print(f"   '아무 근거 없이 확신하는' 상태다. 그래서 무작위보다도 나쁘다.")
print(f"   perplexity = exp(loss) = {math.exp(loss.item()):.1f}  <- 65보다 크다!")


# ══════════════════════════════════════════════════════════════════ 6
단계(6, "훈련 전 생성 — 순수한 쓰레기")

ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(repr(decode(model.generate(ctx, 200)[0].tolist())))


# ══════════════════════════════════════════════════════════════════ 7
단계(7, "훈련")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

@torch.no_grad()
def 평가():
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(200)
        for k in range(200):
            X, Y = get_batch(split)
            losses[k] = model(X, Y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out

for it in range(3001):
    if it % 500 == 0:
        L = 평가()
        print(f"step {it:5d}   train {L['train']:.4f}   val {L['val']:.4f}")
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)   # 이전 기울기 지우기
    loss.backward()                          # 기울기 계산 (역전파)
    optimizer.step()                         # 가중치 갱신

L = 평가()
print(f"\n※ loss를 perplexity로 읽으면:  exp({L['val']:.2f}) = {math.exp(L['val']):.1f}")
print(f"   '다음 글자를 {math.exp(L['val']):.0f}개 중에서 고민하는 수준'까지 좁혔다는 뜻.")
print(f"   시작은 65개(사실은 그보다 나쁨)였다.")

print("\n--- 훈련 후 생성 ---")
print(decode(model.generate(ctx, 500)[0].tolist()))
