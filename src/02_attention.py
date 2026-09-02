"""
Phase 1 - 실습 2: 어텐션은 어디서 나오는가

읽고 실행하면서 보는 파일이다. 고칠 것 없다.

    .venv/bin/python src/02_attention.py

이 파일의 주장은 하나다:
    어텐션은 갑자기 튀어나온 발명이 아니라,
    "앞의 것들을 평균내기"에서 출발해 한 단계씩 일반화한 결과다.

6단계로 그 길을 따라간다. 각 단계는 앞 단계와 **수치가 정확히 같음**을 확인하며 나아간다.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

def 단계(n, 제목):
    print(f"\n{'='*72}\n[{n}] {제목}\n{'='*72}")


# ══════════════════════════════════════════════════════════════════ 0
단계(0, "문제: bigram은 직전 한 글자만 본다")

print("""
실습 1의 모델은 (65 x 65) 표 한 장이었다.
    "Let's he" 를 다 봤는데도 예측에 쓴 건 마지막 'e' 하나뿐이다.
    앞의 7글자는 버려진다. 표에 넣을 자리가 없으니까.

그럼 앞의 것들을 어떻게 활용할까?
가장 단순한 발상부터 시작한다: **그냥 평균내자.**
""")

# 장난감 데이터: 배치 4, 시간 8, 채널 2
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)
print(f"장난감 입력 x: shape={tuple(x.shape)}  (배치 {B}, 시간 {T}, 채널 {C})")
print(f"x[0] =\n{x[0]}")


# ══════════════════════════════════════════════════════════════════ 1
단계(1, "가장 단순한 소통 — 앞의 것들을 평균낸다")
# t번째 토큰은 0..t 까지의 평균을 자기 표현으로 삼는다.
# 미래(t+1 이후)는 절대 못 본다. 다음 글자를 맞히는 게 과제니까 미리 보면 반칙이다.

xbow = torch.zeros(B, T, C)          # bow = bag of words
for b in range(B):
    for t in range(T):
        xprev = x[b, :t+1]           # (t+1, C)
        xbow[b, t] = xprev.mean(0)

print("이중 for문으로 계산한 결과 xbow[0]:")
print(xbow[0])
print("\n※ 0행은 x[0][0] 그대로다 (자기 자신만 평균).")
print("   1행은 x[0][0]과 x[0][1]의 평균이다. 직접 확인:")
print(f"   x[0][:2].mean(0) = {x[0][:2].mean(0)}")
print(f"   xbow[0][1]       = {xbow[0][1]}")


# ══════════════════════════════════════════════════════════════════ 2
단계(2, "같은 계산을 행렬곱 한 번으로")
# for문은 느리다. 그런데 "앞의 것들의 평균"은 행렬곱으로 표현된다.

wei = torch.tril(torch.ones(T, T))       # 하삼각행렬: 미래를 0으로 막는다
wei = wei / wei.sum(1, keepdim=True)     # 행마다 합이 1이 되게 정규화

print("가중치 행렬 wei (소수 2자리):")
print(torch.round(wei * 100) / 100)
print("""
읽는 법:
  0행: [1.00, 0, 0, ...]              -> 0번 토큰은 자기만 본다
  1행: [0.50, 0.50, 0, ...]           -> 1번 토큰은 0,1을 반반
  7행: [0.12, 0.12, ..., 0.12]        -> 7번 토큰은 8개를 균등하게
  위쪽 삼각형이 0 = **미래를 못 본다** (causal mask)
""")

xbow2 = wei @ x            # (T,T) @ (B,T,C) -> 브로드캐스트되어 (B,T,C)
print(f"for문 결과와 일치하는가? {torch.allclose(xbow, xbow2)}")
print("→ 같은 계산이다. 행렬곱은 그저 '가중 평균'을 한 번에 하는 도구다.")


# ══════════════════════════════════════════════════════════════════ 3
단계(3, "softmax로 다시 쓰기 — 왜 이 형태여야 하는가")
# 2단계의 wei는 손으로 만든 상수다. 학습되지 않는다.
# softmax 형태로 바꾸면 "점수(logits)를 넣으면 가중치가 나오는" 구조가 된다.
# 그 점수를 나중에 데이터가 정하게 만들 것이다.

tril = torch.tril(torch.ones(T, T))
wei3 = torch.zeros(T, T)                          # 점수: 지금은 전부 0 (=모두 동등)
wei3 = wei3.masked_fill(tril == 0, float('-inf')) # 미래는 -inf
wei3 = F.softmax(wei3, dim=-1)                    # -inf -> 0, 나머지는 균등

xbow3 = wei3 @ x
print(f"2단계 결과와 일치하는가? {torch.allclose(xbow2, xbow3)}")
print("""
※ -inf를 넣고 softmax를 취하면 정확히 0이 된다. exp(-inf) = 0 이니까.
   즉 masked_fill + softmax = '미래를 못 보게 하면서 가중치 합을 1로 만들기'

여기까지 왔으면 구조가 완성됐다:
    가중치 = softmax(점수, 미래는 -inf)
    출력   = 가중치 @ 입력

남은 건 하나다. **점수를 어디서 가져올 것인가?**
지금은 전부 0(=모두 동등)인데, 이걸 데이터가 정하게 하면 그게 어텐션이다.
""")


# ══════════════════════════════════════════════════════════════════ 4
단계(4, "self-attention — 점수를 데이터가 정한다")
print("""
발상:
  토큰마다 두 개의 벡터를 만든다.
    query (질의) : "나는 무엇을 찾고 있는가"
    key   (열쇠) : "나는 무엇을 갖고 있는가"
  둘의 내적이 크면 = 잘 맞는다 = 높은 점수를 준다.

  그리고 실제로 주고받는 내용은 세 번째 벡터로 따로 둔다.
    value (값)   : "내가 전달할 내용"

  왜 value를 따로 두나? key는 '검색용 표지', value는 '실제 내용'이라
  역할이 다르기 때문이다. 도서관 색인과 책 본문의 관계와 같다.
""")

B, T, C = 4, 8, 32          # 채널을 32로 키운다
x = torch.randn(B, T, C)
head_size = 16

key   = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k = key(x)      # (B, T, 16)
q = query(x)    # (B, T, 16)
v = value(x)    # (B, T, 16)

wei4 = q @ k.transpose(-2, -1)            # (B,T,16) @ (B,16,T) -> (B,T,T)
print(f"q shape    = {tuple(q.shape)}")
print(f"k shape    = {tuple(k.shape)}")
print(f"q @ k^T    = {tuple(wei4.shape)}   <- 토큰 쌍 사이의 '친화도' 행렬")

tril = torch.tril(torch.ones(T, T))
wei4 = wei4.masked_fill(tril == 0, float('-inf'))
wei4 = F.softmax(wei4, dim=-1)
out = wei4 @ v

print(f"\n가중치 wei4[0] (마지막 행만, 소수 2자리):")
print(torch.round(wei4[0][-1] * 100) / 100)
print("""
※ 2단계에서는 [0.12, 0.12, ..., 0.12] 로 **균등**했다.
   지금은 값이 제각각이다. **데이터가 '누구를 볼지' 정하고 있다.**
   이게 어텐션이다.
""")
print(f"출력 shape = {tuple(out.shape)}")


# ══════════════════════════════════════════════════════════════════ 5
단계(5, "왜 √head_size 로 나누는가")
# 나누지 않으면 점수의 분산이 head_size에 비례해 커진다.
# 그러면 softmax가 한 곳으로 쏠려서(포화) 사실상 argmax가 된다.

k2 = torch.randn(B, T, head_size)
q2 = torch.randn(B, T, head_size)
raw    = q2 @ k2.transpose(-2, -1)
scaled = raw * head_size ** -0.5

print(f"head_size = {head_size}")
print(f"q, k 각각의 분산      : {q2.var():.3f}, {k2.var():.3f}")
print(f"나누기 전 점수의 분산 : {raw.var():.3f}   <- head_size 배로 커진다")
print(f"나눈 후 점수의 분산   : {scaled.var():.3f}   <- 1 근처로 돌아온다")

print("\n분산이 크면 softmax가 어떻게 되는가:")
sharp = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"  softmax(x)     = {torch.round(F.softmax(sharp, -1)*100)/100}")
print(f"  softmax(x * 8) = {torch.round(F.softmax(sharp*8, -1)*100)/100}   <- 한 곳으로 쏠림")
print("""
쏠리면 '한 토큰만 보고 나머지는 무시'하는 상태가 된다. 정보가 섞이지 않는다.
초기화 시점에 이렇게 되면 학습이 시작조차 안 된다.
→ 그래서 √d_k 로 나눈다. 논문(Attention Is All You Need)의 'Scaled' Dot-Product Attention.
""")


# ══════════════════════════════════════════════════════════════════ 6
단계(6, "정리 — 한 덩어리로")

class Head(nn.Module):
    """single-head self-attention"""
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # 학습 대상이 아니므로 buffer로 등록 (파라미터가 아님)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                   # (B,T,hs)
        q = self.query(x)                                 # (B,T,hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5  # (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        return wei @ self.value(x)                        # (B,T,hs)

h = Head(n_embd=32, head_size=16, block_size=8)
print(f"입력 {tuple(x.shape)} -> 출력 {tuple(h(x).shape)}")
print(f"파라미터 수: {sum(p.numel() for p in h.parameters()):,}  (= 32x16 x 3)")

print("""
────────────────────────────────────────────────────────────────
지나온 길

  1단계  for문으로 앞의 것들 평균
  2단계  = 하삼각 행렬곱                        (같은 결과)
  3단계  = softmax(점수, 미래는 -inf) @ 입력    (같은 결과)
  4단계  점수를 q·k 내적으로 계산               ← 어텐션
  5단계  √d_k 로 나눔                           ← Scaled

  어텐션 = "가중 평균"인데, 그 가중치를 데이터가 스스로 정하는 것.
────────────────────────────────────────────────────────────────

다음 실습(03)에서 할 것:
  · multi-head  — 머리 여러 개가 서로 다른 관계를 본다
  · FFN         — 모아온 정보를 '생각'한다
  · residual + LayerNorm — 깊게 쌓아도 학습이 되게
  · 이것들을 블록으로 묶어 쌓으면 그게 GPT다
""")
