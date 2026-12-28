# 52. Fine-Grained MoE Upcycling 설계 및 75M 파일럿 검증 (2026-12-17)

> **목적:** 시즌 1 `base_400M` (`GPTv2`, `396.03M`, 26L, `d=1024`, 16H, `SwiGLU h=2752`, `corpus_v6` 15.34B tok)을 바닥부터 다시 학습하지 않고 **Fine-Grained MoE Upcycling**으로 확장(`1.65B Total / 0.40B Active`)하여, 수학 특화가 아닌 **"지식이 풍부하고 앞뒤 맥락이 자연스럽게 이어지는 한국어 대화형 챗봇"**을 구축한다.

---

## 1. 왜 Fine-Grained MoE Upcycling인가? (기존 400M의 병목 진단)

1. **현재 `400M RLAIF R2`의 진단:**
   - `IFEval-7` 87.1%, `KoBEST 3-Task` 0.501을 달성했으나, 일반 대화에서는 헛소리(환각)·문맥 이탈이 발생한다.
   - 구조적 원인:
     1. **FFN(사실/상식 메모리) 절대 용량 부족:** `base_400M`의 Dense FFN은 `219.8M`(전체의 55.5%)뿐이라 `HAE-RAE 1.0` 20.6%(찍기), `KoSimpleQA Bare` 5.5%에 머문다.
     2. **기존 `corpus_v6` 한국어 원천 부족:** 전체 고유 토큰 `7.14B` 중 한국어 웹(`fineweb_edu_ko` + `webtext_edu`)은 `1.09B`에 불과하다.
     3. **후학습 방향:** `SFT v5`가 `mcqa_boolq`·`ifeval`·`rag_dec` 중심이라 자연스러운 일상·지식 멀티턴 대화 비중이 부족했다.
2. **왜 MoE가 "지식 + 대화 챗봇"에 찰떡인가:**
   - 트랜스포머에서 FFN은 사실 지식과 어휘/문체를 저장하는 Key-Value 메모리 역할을 한다(Geva et al.).
   - MoE Upcycling은 **동일한 Attention/임베딩(`176.2M`)을 그대로 재활용**하면서 FFN만 `219.8M → 1.47B` (약 **6.7배**)로 키워, M1 로컬 추론 연산량(`Active 0.40B ≈ 1.01×`)을 유지한 채 지식과 문체 저장고만 대폭 늘릴 수 있다.
   - `notes/50`·`notes/51`의 **UpLoop(깊이 반복)**은 레이어 반복으로 계산량은 `1.72×` 늘지만 파라미터(지식 용량)는 거의 안 늘어난다(`+0.037M`). 반면 **Fine-Grained MoE Upcycling**은 계산량을 `1.01×`로 묶고 지식 파라미터를 `4.16×` 늘려 **대화형 지식 챗봇** 목표에 정확히 부합한다.

---

## 2. 핵심 논문 및 SOTA 구조 요약

`AGENTS.md` 원칙에 따라 새 아키텍처 도입 전 근거 논문을 정리한다.

| 논문 / 모델 | 핵심 기여 | 본 설계 적용 포인트 |
|---|---|---|
| **Ludziejewski et al. (ICML 2024)** *Scaling Laws for Fine-Grained MoE* | Granularity $G = d_{\text{ff}}/d_{\text{expert}}$, Expansion $E = N_{\text{MoE}}/N_{\text{ff}}$ 정의. Mixtral식 거친 분할($G=1$)보다 잘게 쪼갠 fine-grained 분할($G \ge 4$)이 조합 수($\binom{24}{4}=10,626$ vs $\binom{12}{2}=66$)를 폭발적으로 늘려 동일 활성 FLOPs에서 일관되게 우위. | `base_400M`의 `h=2752`를 통째로 복제하지 않고 **`G=4`로 4등분**해 `24E top-4`로 구성한다. |
| **He et al. / NVIDIA (`arXiv:2410.07524`, 2024)** *Upcycling Large Language Models into Mixture of Experts* | Dense MLP를 `G`개 샤드로 분할 + **Virtual Group 초기화**(그룹 $g$에 샤드 $g$ 복제) + **`w_down` Weight Scaling**으로 Step-0 출력 분산 보존 + **`softmax-then-topK`**가 `topK-then-softmax`보다 우위 + **LR Re-warmup**으로 복제본 대칭성 해소. | 4분할 샤드 × 6복제 = 24E 초기화, `w_down` 스케일 `α` 75M 파일럿 검증, `softmax-then-topK`, 500~1,000 step LR 재워밍. |
| **DeepSeek-V3 / V4 (2025–2026)** | **Aux-Loss-Free Load Balancing:** Top-K **선택**에만 동적 bias $b_i$를 더하고(매 스텝 $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\text{target} - \text{load}_i)$), 실제 게이트 가중합에는 **bias 없는 순수 확률**을 써서 보조 손실의 그래디언트 간섭을 제거. **MTP(+1 head)**는 학습 시 표현 일관성 강화. | 학습 중 Aux-Loss-Free `expert_bias` 적용 + **마지막 10~15% cooldown에서 $b_i \to 0$ 감쇠**로 `qwen3moe` GGUF와 100% 호환 유지. MTP는 Phase 2 옵션. |
| **OLMoE (ICLR 2025)** | Fine-grained(`64E top-8`), **Router z-loss (`1e-3`)**가 저정밀(BF16/FP16) 라우터 로짓 폭주를 막는 핵심 안전장치, **Dropless Token-Choice** 라우팅. | `router` 계산은 `float32` 강제 + `router_z_loss = 1e-3` + 토큰 드롭 없는 정렬 기반 분산 계산. |
| **Qwen3-MoE (`qwen3moe`)** | QK-Norm + NEOX RoPE + RMSNorm + SwiGLU + Shared Expert 없는 순수 Fine-Grained Routed MoE (`norm_top_k_prob=True`). | 우리 `GPTv2`의 Attention/Norm 규약과 **1:1 일치**. `llama.cpp` `qwen3moe`로 M1에서 즉시 `Q8_0`/`Q4_K_M` 가속 서빙 가능. |

---

## 3. 목표 아키텍처: `base_400M` → `1.65B Total / 0.40B Active` (`qwen3moe`)

### 3.1 파라미터 및 계산량 분해

`base_400M` (`L=26, d=1024, H=16, KV=16, hd=64, V=32,768, tie_emb=False, qk_norm=True`):
- **고정 비-FFN 파라미터 (`176.2M`):**
  - `tok_emb` + `head`: `2 × 32,768 × 1024 = 67.11M`
  - Attention × 26층 (`wq, wk, wv, wo` + `q_norm, k_norm, n1, n2`): `109.10M`
- **Dense FFN (`219.83M`):** 층당 `3 × 1024 × 2752 = 8.454M` (총 `396.03M`)

### 3.2 `h=2752` 4분할 + `768` Zero-Padding 설계

1. `2752 = 64 × 43`이므로 `G = 4`로 정확히 나뉜다: 샤드 폭 `h_s = 2752 / 4 = 688`.
2. 그런데 `688`은 32로 나누어떨어지지 않아(`688 / 32 = 21.5`) `llama.cpp`의 **`Q8_0`(블록 32) 및 `Q4_K_M`(블록 256) 양자화 정렬에 부적합**하다.
3. 해결책: 각 샤드 `[0:688]` 뒤에 0으로 채운 80채널을 붙여 **`h_exp = 768` (`256 × 3`)**으로 맞춘다.
   - `Q8_0`, `Q4_K_M`, GPU Tensor Core 정렬을 모두 만족한다.
   - `w_down[:, :, 688:768] = 0`으로 초기화하므로 Step-0 출력은 0% 교란되면서, `w_gate[:, 688:768, :]`·`w_up[:, 688:768, :]`에 미세 노이즈(`std=1e-3`)를 넣어 **복제본 분화 + 신규 지식 흡수(+11.6% 빈 뉴런)** 용도로 동시에 활용한다.

| 항목 | `base_400M` (Dense) | **목표 `1.65B / A0.40B` (`24E top-4`, `h_exp=768`)** |
|---|---|---|
| Expert 수 / 활성 수 | 1 / 1 | **24 / 4** (`G=4` 샤드 × 6복제) |
| Expert 은닉 폭 | `2,752` | **`768`** (`688` 원본 + `80` zero-pad) |
| 층당 FFN 총 파라미터 | `8.45M` | `24 × 3 × 1024 × 768 = 56.62M` (+라우터 `0.025M`) |
| **총 파라미터** | `396.03M` | **`1,649.0M` (~1.65B, 4.16×)** |
| **토큰당 활성 파라미터** | `396.03M` | **`403.3M` (~0.40B, 1.018×)** |
| GGUF 아키텍처 | `qwen3` | **`qwen3moe` 100% 네이티브 (`Q8_0 ~1.67GB`, `Q4_K_M ~1.05GB`)** |

*(대안: CPT 토큰 예산이 10B 미만이라면 동일 코드에서 `16E top-4` = **`1.16B / A0.40B`**로 축소 가능)*

---

## 4. Upcycling 변환 및 학습 안정화 규약

### 4.1 Step-0 항등성, Weight Scaling, 대칭성 깨기
- Dense SwiGLU 출력은 4개 샤드 합과 수학적으로 정확히 같다: $\text{SwiGLU}_{\text{dense}}(x) = \sum_{s=0}^{3} y_s(x)$.
- Global `top-4` (`softmax` 후 선택된 4개 확률 합=1 재정규화)에서는 Step-0 가중치 합이 1이므로, 각 expert가 $1/4$의 비중을 가진다. 따라서 **`w_down[:, :, :h_s]`에 스케일 계수 $\alpha$를 곱한다:**
  - 이상적으로 4개 Virtual Group에서 1개씩 뽑혔을 때 완벽한 Step-0 항등성은 **`α = 4.0`** (`(1/4) * sum(4 * y_s) = sum y_s`).
  - 다만 랜덤 global top-4 초기에는 중복 샤드가 뽑혀 분산이 커질 수 있으므로, **75M 파일럿에서 `α = 2.0` vs `α = 4.0`을 직접 A/B 비교**하여 확정한다.
- 대칭성 깨기:
  - `router.weight`: `Normal(0, 0.01)` (초기 확률은 uniform에 가깝지만 토큰별 미세 차이로 서로 다른 expert 선택).
  - 패딩 채널(`h_s : h_exp`)의 `w_gate`, `w_up`: `Normal(0, 1e-3)` (`w_down` 패딩 열은 `0`).

### 4.2 라우팅, 부하 균형, GGUF 호환 전략
1. **Forward 라우팅 (`float32` logits + 로짓 공간 동적 Bias):**
   $$\text{logits} = \text{router}(x_{\text{fp32}}), \quad \text{probs} = \text{softmax}(\text{logits}), \quad \text{idx} = \text{TopK}(\text{logits} + b, k=4), \quad w_i = \frac{\text{probs}[\text{idx}_i]}{\sum_{j=1}^k \text{probs}[\text{idx}_j]}$$
   - *(파일럿 교훈)* `softmax` 확률 공간(`1/E = 0.0625`)에 `b`를 더하면 `E` 크기에 따라 과진동하거나 미보정된다. **로짓 공간**(`logits + b`, 단조 동치)에 더해야 전문가 수 `E`에 무관하게 안정적이다.
2. **Aux-Loss-Free 동적 Bias + 층별 합산 보조 손실:**
   - 매 스텝 optimizer.step 이후(no_grad): $\text{load}_i = \frac{\text{count}_i}{N \cdot k}$, $b_i \leftarrow b_i + \gamma \cdot \text{sign}(\frac{1}{E} - \text{load}_i)$, 평균 0으로 재중심화 (기본 `γ = 5e-3`).
   - 각 층별 균형 손실은 **층 평균이 아닌 합산(`0.02 × ∑_L aux_l`)**으로 더해 깊이가 `4L→20L→26L`로 커져도 층당 라우터 그래디언트가 `1/L`로 희석되지 않게 한다.
3. **Router Z-Loss:** $\mathcal{L}_{\text{rz}} = 10^{-3} \cdot \mathbb{E}[(\text{logsumexp}(\text{logits}))^2]$.
4. **GGUF 무손실 전환 Cooldown 트릭:**
   - `llama.cpp`의 `qwen3moe`는 추론 시 `expert_bias` 텐서를 지원하지 않는다.
   - 마지막 15% cooldown 구간에서 `aux_loss = 0.02`를 유지한 채 **$\gamma \to 0$, $b \to 0$으로 선형 감쇠**하면, `b = 0` 상태에서 `TopK(logits) == TopK(probs)`가 성립해 **`qwen3moe` GGUF와 수학적으로 100% 일치**한다.

### 4.3 Pure PyTorch 0-Loop Batched `torch.bmm` 실행 경로
- 커스텀 CUDA 커널 없이 표준 PyTorch만으로 구현(`src/model_moe.py`):
  - `(N*k)` 쌍을 `expert_id` 기준으로 `argsort` 정렬 → Python 전문가 루프 없이 패딩 버퍼 `(E, max_c, C)`에 `index_copy` 배치 후 `torch.bmm` 3회로 전 전문가를 한 번에 계산 → `index_add` 합산 (토큰 드롭 0, 빈 슬롯 미참조).
  - M1 MPS 실측 결과 16-expert `for` 루프 대비 **단일 층 기준 7배 가속**(`0.139s → 0.020s`). 추후 RTX PRO 6000 (PyTorch 2.6+)에서는 `torch._grouped_mm` 경로만 추가하면 더 가속 가능하다.

---

## 5. "지식 + 자연스러운 대화 챗봇" 전용 후학습 방향 (로드맵)

수학 벤치마크를 목표에서 내려놓는 대신, 어설픈 `<|think|>` CoT(소형 모델의 혼잣말 환각 악화 위험)를 **Phase 1에서 제외**하고 다음 3단계에 집중한다:
1. **CPT (~15~25B tok, 중복 제거 스트리밍):** 한국어 고품질 웹(단일 출처) + 한국어 합성 교과서/지식 + 영어 상식·교과서 + `corpus_v6` 고품질 Replay. (세부 스캔 결과는 `notes/53`에 기록)
2. **Phase 2 선택 확장 (`MTP +1 head`):** 2번째 토큰 동시 예측으로 문맥 일관성 향상. 학습 시에만 사용하고 GGUF 변환 시 제거해 호환성 100% 유지.
3. **SFT & RLAIF (대화 일관성 & 모르면 모른다고 말하기):**
   - 객관식/제약 비율을 낮추고 3~6턴 일상·지식 설명 대화 + `모름/되묻기` 데이터 5~10% 삽입 (`ReplayStream 0.8/0.2` 유지).
   - MoE RL 학습 시에는 **R3 (Rollout Routing Replay) / GSPO** 적용하여 라우터 드리프트 방지.

---

## 6. 구현 검증 및 파일럿 결과 (`2026-12-17`)

모든 원시 기록은 `runs/52_pilot_moe_75m/local_verify.json` 및 `runs/52_pilot_moe_75m/bench5.json`에 저장했다.

### 6.1 수학적 동등성 · 속도 최적화 · GGUF 호환 검증

| 검증 항목 | 측정 결과 | 통과 기준 |
|---|---|---|
| **2층 `fp64` Virtual Group Step-0 항등성** | `max_diff = 8.88e-16` | `< 1e-11` ✅ |
| **75M(20층) `fp32` Virtual Group Step-0** (`runs/25_colab_71m/best.pt` → `220.97M / A79.41M`) | `max_diff = 7.53e-05`, **`rel = 3.22e-06`**, `top1 = 100.0%` | `rel < 1e-5` ✅ |
| **0-루프 배치 `torch.bmm` vs 루프 1층 순전파·역전파** | `fwd 3.58e-07`, `x/router/gate/up/down grad <= 1.91e-06` | `< 1e-5` ✅ |
| **M1 MPS 1층 속도 (루프 vs 0-루프 `bmm`)** | 루프 `0.139s` (`warmup 3.56s`) → **`bmm 0.020s` (`warmup 0.88s`, 7× 가속)** | — ✅ |
| **M1 MPS KV 캐시 동등성** (`T=48`) | `1-tok max_diff = 2.48e-05`, `7-tok = 2.57e-05` | `< 1e-4` ✅ |
| **`llama.cpp` `qwen3moe` GGUF 정밀도 (`sr_f32` / `sr_q8`)** | `3D Q8_0 == 2D Q8_0: True` · **`sr_f32`: `max_diff 8.98e-04`, `cos 1.000000`, `top1 100.0%`** · `sr_q8`: `mean_diff 6.37e-03`, `cos 0.999669` | `f32 < 1e-3` ✅ |
| **400M 타깃 형상(`24E top-4, h_exp=768, d=1024, V=32768`) GGUF** | 2층 더미 `dummy_400m_q8.gguf (203.3 MB)` `llama_cpp` 로드·`eval` 통과 (`NEOX 6.26e-06`) | 로드·실행 ✅ |

*(참고: Step-0 랜덤 라우터 `std=0.01` 상태의 `test_q8_0.gguf`는 라우터 마진이 0에 가까워 양자화 오차로 top-4 전문가 선택이 뒤집혀 `cos=0.9968, top1=62.5%`를 보였고, 실제 학습 후 마진이 생긴 상태(`std=0.5`, `sr_f32/q8`)에서 정상 일치함을 확인했다.)*

### 6.2 75M Step-0 `w_down_scale (α)` 스위프 (`corpus_v5`, 8 val batches × 4 × 256)

| 구성 | `val_loss` | Dense 대비 차이 | 판단 |
|---|---:|---:|---|
| `Dense 75M` | `3.3355` | `0.0000` | 기준선 |
| `MoE VirtualGroup (α = 4.0)` | **`3.3355`** | **`+0.0000`** | Step-0 수학적 완전 일치 |
| `MoE GlobalTopK (α = 1.0)` | `9.7212` | `+6.3858` | 출력 분산 1/4 축소로 붕괴 — **탈락** |
| `MoE GlobalTopK (α = 2.0)` | `5.2362` | `+1.9007` | 과도 손실 |
| `MoE GlobalTopK (α = 4.0)` | **`4.2625`** | **`+0.9270`** | GlobalTopK 최선 → **`α = 4.0` 기본 채택** *(CUDA 파일럿에서 초기 VG 커리큘럼도 선택 비교 가능)* |

### 6.3 4층(`16.04M / A8.96M`) 60스텝 부하 균형·Cooldown·분화 진단 (`corpus_v5`)

초기 확률 공간 바이어스(`probs + b`) + 층 평균 `aux_loss` 조합에서 라우터 붕괴를 조기 포착하고 수정했다:

| 실험 설정 | Step 0 (`m/m · ent`) | Step 50 (`maxb` / `m/m` / `ent` / `dead`) | Step 60 Cooldown 후 (`maxb=0`) | 전문가 코사인 (`cos 0→60`) |
|---|---|---|---|---|
| **수정 전①** `prob bias (γ=1e-2)`, `aux=0`, `lr=1e-3` | `1.88 · 0.9605` | `0.364` / `3.28` / `0.7774` | `3.65` / `0.6594` *(과진동·붕괴)* | `0.9998 → 0.9391` |
| **수정 전②** `prob bias (γ=2e-4)`, `mean aux=0.01`, `lr=1e-3` | `1.88 · 0.9605` | `0.010` / `3.42` / `0.8044` | `3.46` / `0.8106` *(step 15에 6~8개 사망)* | `0.9998 → 0.9360` |
| **수정 후** **`logit bias (γ=5e-3)`, `sum aux=0.02`, `lr=3e-4`** | `1.88 · 0.9605` | `0.134` / **`1.79`** / **`0.9683`** / **`dead=0`** | **`2.18` / `0.9402` / `dead=0`** (`val 10.02→8.67`) | **`0.9998 → 0.9916` (분화)** |

- **진단 요약:** `logit` 공간 바이어스와 층 합산 `aux_loss(0.02)` 적용 후 **죽은 전문가 0개(`dead=0`)**를 달성했고, Step 50(`b` 활성) 기준 `load_m/m=1.79 · ent=0.9683`으로 Step 0보다 균형이 좋아졌다. Step 60에서 `b`를 단 10스텝 만에 0으로 줄이면서 `2.18`로 소폭 반등했으나(`ent=0.9402` 유지), 본 학습(500스텝 이상)에서는 마지막 15%(75스텝 이상) 동안 서서히 감쇠하므로 안정적으로 흡수된다.

### 6.4 M1 MPS 5스텝 속도 실측 및 CUDA GPU 본 파일럿 준비

- 동일 M1 호스트에서 다른 프로젝트(Whisper/OCR 등, `PhysMem 15G/16G`, `Load Avg ~36`)와 경합하며 측정한 `bench5.json` (`block=256, batch=4, accum=1`):
  - `Dense 75M`: `118.1 tok/s` (`5스텝 43.3s`, eval 포함 `92.3s`), `val 3.3216 → 3.4019`
  - `MoE 75M (α=4.0, 220.97M fp32 + AdamW ~3.54GB)`: **`17.9 tok/s`** (`5스텝 285.3s ≈ 57s/step`, eval 포함 `472.2s`), `val 4.2552 → 4.1646` (`-0.0906` 개선 시작)
- 스왑 경합으로 인해 로컬 100스텝 이상 완주에는 수 시간이 소요되므로, `AGENTS.md` 원칙에 따라 **전체 75M A/B 파일럿은 CUDA GPU(`molab` RTX PRO 6000 / Kaggle T4)에서 아래 명령으로 실행한다** (`src/pilot_moe_75m.py`에 CUDA/AMP/GradScaler 지원 반영 완료):

```bash
.venv/bin/python -u src/pilot_moe_75m.py \
  --device cuda --dtype bfloat16 \
  --block-size 512 --batch-size 8 --grad-accum 2 \
  --max-steps 500 --eval-every 100 --warmup 50 \
  --arms dense,moe_a2,moe_a4
```

### 6.5 Kaggle T4 75M 5-Arm 파일럿(`2026-12-17`), `corpus_v7` 20B 구축(`2026-12-18`), 실 400M Step-0 검증

1. **Kaggle T4 75M 5-arm A/B 파일럿 (`sjmoon0621/pilot-moe-75m`, `600 step = 4.92M tok/arm`, `16E top-4, h_exp=384`):**

| Arm | Step 0 | Step 200 | Step 600 (Final) | 속도 (`tok/s`) | `m/m · ent` | `max_bias` | `gguf_clean` |
|---|---:|---:|---:|---:|---:|---:|---|
| `dense` (대조군) | `3.1989` | `3.3989` | **`3.3054`** | `4,540` | — | — | — |
| `moe_a2` (`α=2.0`) | `5.0731` | `3.6257` | `3.4753` | `7,193` | `1.23 · 0.9965` | `0.0000` | ✅ |
| **`moe_a4`** (`α=4.0`) | `4.0961` | `3.6056` | **`3.4681`** *(MoE 1위)* | `7,204` | `1.24 · 0.9970` | `0.0000` | ✅ |
| `moe_a4_vg` (`VG 0..200→Global`) | `3.1989` | **`4.3041`** *(전환 충격)* | `3.5171` | `7,324` | `1.26 · 0.9967` | `0.0000` | ✅ |
| `moe_a4_mtp` (`α=4.0 + MTP`) | `4.0957` | `3.6057` | **`3.4699`** (`mtp 4.80`) | `6,612` | `1.26 · 0.9968` | `0.0000` | ✅ |

- **확정 레시피:** ① `α = top_k (4.0)`이 전 구간 우세, ② `VG`에서 `Global` 전환 시 `topk_w=1/k` 무그래디언트 상태의 라우터 충격(`4.3041`)이 발생하므로 **Step 0부터 `Global Top-4`**가 우월, ③ 전 MoE arm이 `ent ≥ 0.996`, `dead = 0`, `bias → 0` cooldown 및 `gguf_remap_clean = True` 통과.

2. **`base_400M` (`runs/28_400M_pretrain/best.pt`) → `32E Top-4 + MTP` (`2.14B / A0.42B`) 실제 Step-0 항등성 검증:**
   - 파라미터: `train_total = 2,154.76M` (`infer_total = 2,140.00M`, `active = 422.44M`, `mtp = 14.75M`)
   - VirtualGroup Step-0 parity (`fp32`, `meta+assign=True`): `max_diff = 1.13e-04`, **`rel = 4.17e-06 < 1e-5`**, `top1 = 100.0%` ✅

3. **`corpus_v7` 20B 구축 완료 (`data/cleaned/corpus_v7` → `/Volumes/T9`):**
   - `20,000,006,374` train 토큰 (`1B × 20샤드 = 40.00 GB`, `34,992,983`문서) + `val_v7.bin` `20,000,026` 토큰, `258,295` 중복 제거.
   - Private HF 업로드 완료: `sjmoon21/corpus-v7-20b` (`25/25`, `42.011 GB`).
   - 본 학습 런처: [src/train_moe_cpt.py](file:///Users/munseongjin/Desktop/Claude/my-llm/src/train_moe_cpt.py) · [src/train_moe_tpu.py](file:///Users/munseongjin/Desktop/Claude/my-llm/src/train_moe_tpu.py) · [colab/molab_train_moe_400m.py](file:///Users/munseongjin/Desktop/Claude/my-llm/colab/molab_train_moe_400m.py) · [colab/kaggle_moe_400m_tpu/build_nb.py](file:///Users/munseongjin/Desktop/Claude/my-llm/colab/kaggle_moe_400m_tpu/build_nb.py).

### 6.6 Kaggle T4×2 `75M → 32E` 160M 토큰 장기 리허설 (`2026-12-18`)

`runs/53_rehearsal_moe32_75m/`에 아카이브 완료 (`s1`: `dense` ‖ `moe32_dropless_lr3e4`, `s2`: `moe32_cf125_lr3e4` ‖ `moe32_dropless_lr15e4`, 각 `corpus_v5` 무중복 1M 청크 `160.0M` tok, 4,883스텝, WSD `1-sqrt` 15% 감쇠 + `b→0` 쿨다운):

| Arm | Step 0 | Step 750 (`24.6M`) | Step 4151 (Decay 직전) | **Final (`160.0M`)** | 속도 (`tok/s`) | `m/m · ent · dead` | `drop` | `intra_cos` | `GGUF` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `dense` (`lr=3e-4`) | `3.1766` | `3.5821` | `3.7585` | `3.4165` | `12,257` | — | — | — | — |
| `moe32_dropless_lr3e4` | `4.2142` | `3.7482` | `3.7824` | `3.4761` | `5,154` | `1.25 · 0.9978 · 0` | `0.00%` | `0.9470` | ✅ |
| **`moe32_cf125_lr3e4`** | `4.5194` | `3.7618` | `3.7852` | **`3.4750`** | `4,162` | `1.26 · 0.9979 · 0` | **`0.13%`** | `0.9468` | ✅ |
| **`moe32_dropless_lr15e4`** | `4.2139` | **`3.5705`** | **`3.5565`** | **`3.3707`** | `5,120` | **`1.23 · 0.9982 · 0`** | `0.00%` | `0.9862` | ✅ |

- **확정 400M 본 학습 설정:**
  1. **`--capacity-factor 1.25` 유지:** `CF=1.25`(`3.4750`)가 `dropless`(`3.4761`) 대비 손실 없이 동등(초반 드롭 `2.17% → 0.13%`).
  2. **`--lr 1.5e-4 --min-lr 1.5e-5` 채택:** `base_75M`(피크 `6e-4`)에서 `1.5e-4`가 `3e-4` 대비 `-0.1054` 앞섰고 `24.6M` 토큰부터 Dense를 역전. `base_400M`(피크 `3e-4`)의 기존 지식을 보존하면서 20B 동안 분화하기 위해 기본 LR을 `3e-4 → 1.5e-4`, `min_lr`을 `3e-5 → 1.5e-5`로 하향 적용.
  3. **32E 장기 라우팅/GGUF:** 3개 MoE Arm 모두 `dead=0`, `ent ≥ 0.9978`, `max_bias=0.0000`, `gguf_remap_clean=True` 통과.

