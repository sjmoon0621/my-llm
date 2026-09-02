# 11 — residual과 LayerNorm (깊게 쌓아도 학습되게)

작성: 2026-08-27
앞 노트: [[10-FFN]]

> 어텐션과 FFN을 만들었으니 이제 쌓으면 된다.
> **그런데 그냥 쌓으면 학습이 안 된다.** 이 노트는 그 문제와 해결책이다.

---

## 문제 — 깊으면 왜 학습이 안 되나

[[02-경사하강법]]의 역전파를 떠올리자. 기울기는 **연쇄법칙으로 곱해지며** 뒤에서 앞으로 전달된다.

$$\frac{\partial L}{\partial \theta_1} = \underbrace{\frac{\partial L}{\partial f_{12}}\cdot\frac{\partial f_{12}}{\partial f_{11}}\cdots\frac{\partial f_2}{\partial f_1}}_{\text{12번 곱해진다}}\cdot\frac{\partial f_1}{\partial \theta_1}$$

층이 12개면 **12개 항의 곱**이다. 여기서 문제가 생긴다.

| 각 항이 | 12번 곱하면 | 결과 |
|---|---|---|
| 평균 0.5 | $0.5^{12} \approx 0.0002$ | **기울기 소실.** 앞쪽 층이 학습 안 됨 |
| 평균 1.5 | $1.5^{12} \approx 130$ | **기울기 폭발.** 발산 |

**딱 1 근처가 아니면 지수적으로 망가진다.** 층이 깊을수록 심해진다.
2010년대 초반까지 신경망을 깊게 못 쌓았던 이유가 이것이다.

---

## 해결 ① — residual connection (잔차 연결)

**층을 통과한 결과를 입력에 "더한다."**

```python
x = x + self.attention(x)     # 그냥 통과시키는 게 아니라 더한다
x = x + self.ffn(x)
```

이 한 글자(`x +`)가 문제를 푼다.

### 왜 이게 되나

$y = x + f(x)$ 를 미분하면:

$$\frac{\partial y}{\partial x} = 1 + \frac{\partial f}{\partial x}$$

**항상 `1`이 더해진다.** $\partial f/\partial x$가 아무리 작아도 전체는 1 근처를 유지한다.
곱해도 $1^{12} = 1$ 이라 소실되지 않는다.

### 직관 — 고속도로

```
      ┌──────────────────────┐   ← 고속도로 (기울기가 그대로 통과)
      │                      ↓
x ────┴──→ [어텐션] ────────(+)───→ 출력
```

기울기가 **층을 우회해서** 앞쪽까지 곧장 갈 수 있는 길이 생긴다.
층은 "필수 통로"가 아니라 **"본선에 덧붙이는 보정"** 이 된다.

> 이 관점이 중요하다. 각 블록은 표현을 처음부터 다시 만드는 게 아니라,
> **본선(residual stream)에 조금씩 정보를 더해 나간다.**
> 그래서 트랜스포머 내부를 "residual stream에 각 층이 읽고 쓰는 구조"로 해석하기도 한다.

---

## 해결 ② — LayerNorm (층 정규화)

residual만으로는 부족하다. 층을 지날수록 **값의 크기(스케일)가 제멋대로** 커지거나 작아진다.
값이 너무 크면 softmax가 포화되고([[07-어텐션-2]]의 scaling 문제와 같은 종류), 너무 작으면 신호가 묻힌다.

**LayerNorm은 각 토큰의 벡터를 평균 0, 분산 1로 정규화한다.**

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \cdot \gamma + \beta$$

| 기호 | 의미 |
|---|---|
| $\mu, \sigma$ | **그 토큰 벡터 안에서** 계산한 평균·표준편차 |
| $\gamma, \beta$ | 학습되는 스케일·이동 파라미터 (필요하면 되돌릴 수 있게) |

물리의 규격화와 같은 발상이다. **크기를 표준 형태로 되돌려 다음 층에 넘긴다.**

> **BatchNorm과 다른 점:** BatchNorm은 배치 방향으로 정규화해서 배치 크기에 의존한다.
> LayerNorm은 **토큰 하나 안에서만** 계산하므로 배치와 무관하다.
> 시퀀스 길이가 제각각인 언어 모델에 적합한 이유다.

---

## pre-norm vs post-norm

LayerNorm을 **어디에 놓느냐**가 갈린다.

```python
# post-norm (원 논문, 2017)
x = LayerNorm(x + attention(x))

# pre-norm (현대 표준)
x = x + attention(LayerNorm(x))
```

| | post-norm | **pre-norm** |
|---|---|---|
| LayerNorm 위치 | 더한 **후** | 더하기 **전** (블록 안으로) |
| residual 경로 | LayerNorm을 **통과** | **깨끗하게 뚫려 있음** |
| 학습 안정성 | warmup 없으면 발산하기 쉬움 | 안정적 |

**pre-norm이 이긴 이유:** residual 고속도로에 아무것도 끼어 있지 않아서
기울기가 정말 손실 없이 통과한다. GPT-2 이후 사실상 모든 모델이 pre-norm이다.

> 현대 모델은 LayerNorm 대신 **RMSNorm**을 쓴다. 평균 빼기를 생략하고 크기만 맞추는 방식으로,
> 성능은 같고 계산이 더 싸다. 우리도 쓸 예정이다.

---

## 완성된 블록

```python
class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_head, n_embd, n_embd // n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # 소통 + residual
        x = x + self.ffn(self.ln2(x))    # 계산 + residual
        return x
```

**트랜스포머 블록 전체가 이 네 줄이다.**

```
x ──┬─→ LayerNorm → 어텐션 ──→ (+) ──┬─→ LayerNorm → FFN ──→ (+) ──→ 출력
    └──────────────────────────↗     └───────────────────────↗
         (residual 고속도로)                (residual 고속도로)
```

---

## 정리

> **깊게 쌓으면 기울기가 곱해지면서 소실되거나 폭발한다.**
>
> - **residual (`x + f(x)`)**: 미분에 항상 `1`이 더해져 기울기가 살아남는다. 고속도로
> - **LayerNorm**: 토큰 벡터를 평균 0·분산 1로 정규화해 스케일을 잡는다
> - **pre-norm**이 표준 — residual 경로를 깨끗하게 비워둔다
> - 이 둘이 있어야 **블록을 12개, 96개씩 쌓을 수 있다**

---

## Q&A

*(질문할 때마다 여기 쌓임)*
