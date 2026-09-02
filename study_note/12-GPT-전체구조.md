# 12 — 블록 쌓기: 여기까지가 GPT 전체

작성: 2026-08-27
앞 노트: [[11-residual과-layernorm]]

> **조각이 다 모였다.** 이 노트는 조립이다.
> 여기까지 이해하면 minGPT 코드 전체를 읽을 수 있다.

---

## 전체 구조

```
"Let's he"
    │
    ├─ ① 토크나이징 ──────────→ [24, 43, 58, 5, 57, 1, 46, 43]
    │
    ├─ ② 토큰 임베딩 ─────────→ (T, n_embd)
    ├─ ③ 위치 임베딩 (더하기) ─→ (T, n_embd)
    │
    ├─ ④ 블록 × n_layer ───────┐
    │      ├ LayerNorm         │
    │      ├ Multi-head 어텐션 │  ← 소통
    │      ├ (+) residual      │
    │      ├ LayerNorm         │
    │      ├ FFN               │  ← 계산
    │      └ (+) residual      │
    │                          ┘  이걸 24번 반복
    │
    ├─ ⑤ 최종 LayerNorm
    ├─ ⑥ 출력층 (n_embd → vocab)  → 65개 점수
    ├─ ⑦ softmax                  → 확률
    └─ ⑧ 샘플링                    → 다음 글자 'a'
```

| 단계 | 어느 노트에서 배웠나 |
|---|---|
| ① 토크나이징 | [[03-토큰과-임베딩]] |
| ② 토큰 임베딩 | [[03-토큰과-임베딩]] |
| ③ 위치 임베딩 | [[09-위치-인코딩]] |
| ④ 어텐션 | [[06-어텐션-1]] · [[07-어텐션-2]] · [[08-multi-head]] |
| ④ FFN | [[10-FFN]] |
| ④ residual·LayerNorm | [[11-residual과-layernorm]] |
| ⑥⑦⑧ 출력 | [[03-토큰과-임베딩]] |

**새로운 개념이 하나도 없다.** 전부 앞에서 나온 것들의 조립이다.

---

## 코드 전체

```python
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)   # ②
        self.position_embedding = nn.Embedding(block_size, n_embd)   # ③
        self.blocks = nn.Sequential(*[                                # ④
            Block(n_embd, n_head, block_size) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)                              # ⑤
        self.head = nn.Linear(n_embd, vocab_size)                     # ⑥

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                       # (B,T,C)
        pos = self.position_embedding(torch.arange(T))        # (T,C)
        x = tok + pos                                          # (B,T,C)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)                                  # (B,T,vocab)

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss
```

**이게 GPT다.** 40줄 안쪽이고, `Block`·`MultiHeadAttention`·`Head`·`FeedForward`를
합쳐도 200줄이 안 된다.

> **GPT-2도 GPT-4도 구조는 이것과 거의 같다.**
> 다른 건 `n_layer`, `n_embd`, 훈련 데이터의 양뿐이다.

---

## bigram에서 여기까지 무엇이 달라졌나

| | bigram ([[03-토큰과-임베딩]]) | GPT |
|---|---|---|
| 임베딩 | (65, 65) — 꺼내면 곧바로 점수 | (vocab, n_embd) — 벡터 |
| 위치 정보 | 없음 | position embedding |
| 문맥 | **직전 1글자** | **block_size 전체** |
| 중간 처리 | 없음 | 블록 × n_layer |
| 파라미터 | 4,225 | 수천만~수억 |
| val loss | 2.49 | **약 1.48** |

**"임베딩과 출력층 사이에 블록을 끼워 넣은 것"** — 그게 전부다.

---

## 크기를 정하는 손잡이 4개

| 하이퍼파라미터 | 의미 | 우리 1차 런 |
|---|---|---|
| `n_layer` | 블록을 몇 개 쌓나 | 24 |
| `n_embd` | 벡터 차원 (모델의 "폭") | 1024 |
| `n_head` | 헤드 개수 | 16 (head_size = 64) |
| `block_size` | 최대 문맥 길이 | 512 |

### 파라미터 수 계산

$$N \approx \underbrace{12 \times n_{\text{layer}} \times n_{embd}^2}_{\text{블록들}} + \underbrace{V \times n_{embd}}_{\text{임베딩}}$$

블록 하나가 $12n_{embd}^2$인 이유:
- 어텐션 $4n_{embd}^2$ ([[08-multi-head]])
- FFN $8n_{embd}^2$ ([[10-FFN]])

**실제 계산 (n_layer=24, n_embd=1024, vocab=48000, weight tying):**

```
블록:   12 × 24 × 1024²  =  302M
임베딩: 48,000 × 1024    =  49.2M
────────────────────────────────
합계                     ≈ 351M
```

[[Decision]]의 1차 런(400M급)이 바로 이 형태다.

### 유명 모델들

| 모델 | n_layer | n_embd | n_head | 파라미터 |
|---|---|---|---|---|
| GPT-2 small | 12 | 768 | 12 | 124M |
| GPT-2 medium | 24 | 1024 | 16 | 355M |
| GPT-3 | 96 | 12288 | 96 | 175B |
| **우리 1차 런** | **24** | **1024** | **16** | **~351M** |

**우리 모델은 GPT-2 medium과 거의 같은 형태다.**
다른 건 데이터·토크나이저와 현대 기법(RoPE·RMSNorm·SwiGLU)이다.

---

## 훈련 연산량 공식이 여기서 나온다

[[Decision]]에서 계속 쓴 식:

$$C \approx 6ND$$

- $N$ = 파라미터 수 (위에서 계산한 것)
- $D$ = 훈련 토큰 수
- **6** = [[02-경사하강법]]에서 본 것 — 순전파 1 + 역전파 2, 각각 곱셈·덧셈 2회

이제 이 식의 모든 기호가 어디서 왔는지 안다.

---

## 정리

> **GPT = 임베딩 → (어텐션 + FFN) × N층 → 출력층**
>
> - 새로운 개념 없음. 06~11의 조립일 뿐
> - 코드 200줄 안쪽
> - **GPT-2도 GPT-4도 구조는 같다.** 크기와 데이터만 다르다
> - 파라미터 $\approx 12 \cdot n_{layer} \cdot n_{embd}^2 + V \cdot n_{embd}$

---

## ★ 여기까지 왔으면

Phase 1의 목표가 **"minGPT 코드 8할 이상 설명 가능"** 이었다.

```bash
# 이제 이 코드를 읽어보자
cat external/minGPT/mingpt/model.py
```

읽으면서 각 부분이 어느 노트의 내용인지 짚을 수 있으면 목표 달성이다.

---

## Q&A

*(질문할 때마다 여기 쌓임)*
