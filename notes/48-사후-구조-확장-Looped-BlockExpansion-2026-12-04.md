# 48 — 사후 구조 확장 검토: Looped Transformer & Block Expansion (2026-12-04)

기존에 사전학습한 `GPTv2` 체크포인트(`run25` 75M / `run28` 396M, `src/model_v2.py`)를 처음부터 다시 학습하지 않고, **사후 구조 변경 + 추가학습(upcycling)**으로 추론 깊이와 용량을 확장하는 방안을 정리한다.

## 1. Looped Transformer 사후 전환 (Upcycling)

사전학습된 일반 LLM에 루프 구조를 붙여 추가학습만으로 전환할 수 있다. 최근 [UpLoop](https://arxiv.org/html/2610.25004)은 Qwen3-4B Base에 게이트 기반 로컬 루프를 붙여 약 3,000스텝의 SFT만으로 20개 벤치마크 평균 정확도를 6.17% 끌어올렸다.

### 전환 방식 3가지 비교

| 방식 | 구조 요약 | 추가학습 부담 | 주 목적 및 `GPTv2` 적합도 |
| :--- | :--- | :--- | :--- |
| **Layer-wise Local Loop** ([UpLoop](https://arxiv.org/html/2610.25004)) | 각 레이어 $L_i$를 제자리에서 $R$번 반복 ($r \ge 2$에 0-초기화 게이트 적용) | **낮음** (SFT만으로도 가능) | 파라미터 고정 + 추론 깊이 확장. **사후 추가학습에 가장 적합** |
| **Prelude–Core–Coda Loop** ([Recurrent Depth](https://openreview.net/forum?id=S3GhJooWIC)) | 앞·뒤 층은 1회 고정, 중간 레이어 묶음 전체를 $R$번 반복 | **중간~높음** (continued PT 필요) | 잠재 추론 강화. 사전학습 모델에 바로 걸면 feature-space mismatch 큼 |
| **Layer-Tying 압축** ([Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672)) | 여러 층 가중치를 하나로 묶어 반복 + 층별 경량 어댑터 | **중간** | 파라미터 압축 목적. 고정 연산량에서 고유 파라미터 축소는 성능 손해 ([Looped LM Survey](https://www.preprints.org/manuscript/202610.1404)) |

### `run28` (396.03M, 26층) 기준 $R=3$ 연산량 등가 크기

`run28`은 untied 임베딩(`vocab=32,768`, `d=1024`) 구조라 입출력 비중이 약 17%다.

- **비반복층 (입출력):** `tok_emb`(33.55M) + `head`(33.55M) + `norm_f` ≈ **67.11M**
- **트랜스포머 블록 (26층):** 층당 12.65M × 26 ≈ **328.92M**

| 루프 적용 범위 ($R=3$) | 저장 파라미터 | 유효 깊이 | 연산량(FLOPs) 등가 크기 |
| :--- | :--- | :--- | :--- |
| 기존 `run28` ($R=1$) | 396M | 26층 | **396M** |
| 중간 18층만 반복 (4~21번 층) | ~396M | 62층 | **~851M** |
| 26층 전체 반복 | ~396M | 78층 | **~1.05B** |

- **연산량 ≠ 실제 성능:** 가중치를 재사용하므로 지식 저장 용량은 **396M 고정**이다. [Looped Language Models 서베이](https://www.preprints.org/manuscript/202610.1404)의 유효 파라미터 모델 $N_{\text{eff}} = N_{\text{once}} + r^\phi N_{\text{rec}}\;(\phi \in [0, 1])$처럼 반복 1회는 새 레이어 1개보다 효율이 낮다. 단순 암기보다 **다단계 추론·독해·지시 따르기**에서 이득이 난다.

### 주요 연구·모델별 $R$ 범위

실전·대형 모델은 **$R=2\sim4$**에 수렴하며, 코어가 매우 얇은 연구용 모델에서만 $R=32\sim64$를 사용한다.

| 모델 / 논문 | 루프 횟수 ($R$) | 반복 구조 및 특징 |
| :--- | :--- | :--- |
| **GLM-5.4** (Z.ai) | **$R=2$** | 750B 모델에서 중간 28층을 2회 반복 ([TetraNoodle](https://www.tetranoodle.com/blog/looped-transformer-explained)) |
| **Nanbeige 4.2** | **$R=2$** | 22층 스택을 별도 라우팅 없이 2회 고정 반복 ([Sebastian Raschka](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/), [Locsic](https://locsic.com/thinking/looped-transformer-recurrent-depth/)) |
| **Inkling 2 Mini** (Thinking Machines) | **기본 $R=3$** (가변 실험 최대 10) | 24층을 6층×4블록으로 나눠 **앞 6 + 중간 12×3 + 뒤 6 = 48층** (26.4B MoE, 활성 3.4B → 루프 포함 ~5.4B) ([MindStudio](https://www.mindstudio.ai/blog/loop-transformer-architecture-explained), [TetraNoodle](https://www.tetranoodle.com/blog/looped-transformer-explained), [PyTorchKR 정리](https://discuss.pytorch.kr/t/inkling-2-mini-glm-5-4-looped-transformer/12700)) |
| **Ouro-1.4B / 2.6B** (ByteDance) | **기본 $R=4$** | 24층 전체 반복 + early exit. 8스텝에서 loss spike 발생해 4로 축소 ([Ouro HF](https://huggingface.co/ByteDance/Ouro-1.4B), [Closing the Loop](https://arxiv.org/html/2610.00673v1)) |
| **UpLoop** | **$R=3\sim4$** | $R=1 \to 2 \to 3 \to 4$ 커리큘럼 SFT upcycling ([UpLoop](https://arxiv.org/html/2610.25004)) |
| **Mixture-of-Recursions (MoR)** | **$R=2, 3, 4$** | 토큰 난이도에 따라 라우터가 재귀 깊이를 동적 할당 ([arXiv:2507.10524](https://arxiv.org/abs/2507.10524), [논문리뷰](https://kimjy99.github.io/%EB%85%BC%EB%AC%B8%EB%A6%AC%EB%B7%B0/mor/)) |
| **NVIDIA Dory** | **$R=1, 2, 4$** | SWE-bench Verified: $R=1$(50.3%) → $R=2$(59.5%) → $R=4$(61.8%) ([TetraNoodle](https://www.tetranoodle.com/blog/looped-transformer-explained)) |
| **Huginn-3.5B** | **학습 평균 32, 추론 최대 64** | 고유 8층(앞 2 + 코어 4 + 뒤 2) 초소형 코어. $R=32$ 시 유효 132층 ([arXiv:2502.05171](https://arxiv.org/html/2502.05171v1), [Locsic](https://locsic.com/thinking/looped-transformer-recurrent-depth/)) |

### `src/model_v2.py` 수정 포인트 및 주의점

- **0-초기화 게이트 & 커리큘럼:** $r \ge 2$ 반복 잔차에 0 근처로 초기화된 게이트를 걸어 스텝 0에서 기존 체크포인트와 동일 출력을 유지하고, $R=1 \to 2 \to 3$ 커리큘럼 + depth-aware 손실로 학습한다 ([UpLoop](https://arxiv.org/html/2610.25004)).
- **KV 캐시 분리:** 현재 `empty_cache()`는 물리적 블록당 `(k, v)` 1개만 잡는다. 루프 적용 시 `(layer_idx, loop_idx)` 단위로 슬롯을 분리해야 하며, 루프 층의 KV 메모리가 $R$배 증가한다.
- **학습 안정성:** BPTT 경로 증가로 loss spike나 hidden-state collapse가 발생할 수 있다 ([Closing the Loop](https://arxiv.org/html/2610.00673v1)). `GPTv2`의 `qk_norm`·`z_loss`가 유리하며, gradient checkpointing과 truncated BPTT를 병행한다. (깊이 방향 attention residual을 추가하는 [ARLoop](https://arxiv.org/html/2611.05234v1)도 참고 가능.)
- **GGUF / `llama.cpp` 제약:** 루프 구조는 표준 `qwen3` GGUF로 바로 변환되지 않으므로 실험 단계에서는 PyTorch 추론 경로를 사용해야 한다.

---

## 2. 학습 시간 추정 및 데이터셋 전략 (`run28` 400M 기준)

`notes/25` 실측에서 `run28`은 T4×2 GPU당 **12.9GB / 16GB**를 쓰므로, $R \ge 2$에서는 **gradient checkpointing(+20~25% 시간)**이 필수다. `notes/41`의 SFT v3 기준(`R=1`, 2만 스텝, T4×2 **약 5.5시간**)에 반영한 추정치는 다음과 같다.

| 설정 (중간 18층 반복 기준) | 연산 배수 (체크포인팅 포함) | Kaggle T4×2 | V100×2 (추정) | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| **$R=1$** (기존 SFT v3) | 1.0× | **~5.5시간** | **~3시간** | `notes/41` 기준 |
| **$R=2$** 고정 | ~1.7~1.8× | **~9.5시간** | **~5.5시간** | Kaggle 1세션(12h) 내 완주 |
| **$R=3$** 고정 | ~2.4~2.6× | **~14시간** | **~8시간** | T4×2는 2세션 필요 |
| **$R=4$** 고정 | ~3.1~3.3× | **~18시간** | **~10시간** | T4×2 2세션 |
| **$R=1 \to 2 \to 3$ 커리큘럼** | 평균 ~2.1× | **~11.5시간** | **~6.5시간** | **추천** (동일 2만 스텝 분할) |

- **커리큘럼이 $R=3$ 고정보다 짧은 이유:** 총 2만 스텝을 늘리는 것이 아니라 같은 2만 스텝을 구간별로 나눠 쓰기 때문이다(예: 3천 스텝 $R=1$ + 5천 스텝 $R=2$ + 1만 2천 스텝 $R=3$ → 가중 평균 $2.09\times$).
- **26층 전체 반복 시:** 위 시간에서 약 15~25% 추가 소요.
- **Continued Pretraining 참고:** `notes/25` 실측(~9,000 tok/s, 32k 보정) 기준 **1억 토큰당** T4×2에서 $R=1$ ~3.1h → $R=2$ ~5.5h → $R=3$ ~8h.
- **75M(`run25`) PoC:** 400M의 약 1/5 시간($R=1\to2\to3$ 커리큘럼 T4×2 **2~3시간**).

### 데이터셋 구성 (`notes/41` SFT v3 + Replay 기반)

단순 일상 대화만 넣으면 1패스로 손실이 해결돼 루프 게이트가 닫힌 채 남을 수 있다 ([PyTorchKR 정리](https://discuss.pytorch.kr/t/inkling-2-mini-glm-5-4-looped-transformer/12700)). 추론 깊이가 필요한 과제 비중을 높인다.

- **핵심 추론·독해 과제 (45~55%):** 수능·LEET 기출(`4,768세트`), 지문 읽기/RAG-SFT(`read_sft_v6`·`rag_sft`, 답이 짧아 2~3배 업샘플링 권장), 도구 호출(`tool_sft`), `<|think|>` 짧은 사고 과정, 산술(`arith`), Python 코드(`code_python`).
- **사전학습 Replay (20~30%):** `run28-decay-p1`(위키·백과·논문·도서·NIKL) 전 토큰 loss로 언어 분포 망각 방지. (Inkling식 중간 블록 반복 시 SFT 전 1~2억 토큰 짧은 continued PT 선행 권장.)
- **일반 대화 (20~25%):** `rm`, `sft_pairs`, `multiturn` 축소 유지.
- **제외:** 지문 없는 토막글 질문(`stub_ds`)은 단순 암기·환각 유도 우려로 제외.

---

## 3. 기타 사후 구조 확장 아키텍처 비교

| 방식 | 핵심 아이디어 | 무엇이 늘어나나 | 추가학습 비용 | GGUF 호환 |
| :--- | :--- | :--- | :--- | :--- |
| **Block Expansion** ([LLaMA Pro](https://arxiv.org/abs/2401.02415)) | 기존 층 사이에 **0-초기화 항등 블록** 삽입 후 새 블록 위주 학습 | 파라미터 + 깊이 ↑ | **낮음** | **100% 호환** |
| **Depth Up-Scaling** ([SOLAR 10.7B](https://arxiv.org/abs/2312.15166)) | 모델 복제 후 앞·뒤 일부 층을 잘라 이어 붙여 깊이 확장 | 파라미터 + 깊이 크게 ↑ | **높음** (대규모 continued PT) | **100% 호환** |
| **Sparse Upcycling** ([Dense→MoE](https://arxiv.org/abs/2212.05055)) | SwiGLU FFN을 여러 전문가로 복제 + 라우터 부착 | 지식 용량 ↑ (연산량 유지) | **매우 높음** (원래 PT의 ~50%) | 별도 MoE 매핑 필요 |
| **연속 잠재 추론** ([Coconut](https://arxiv.org/abs/2412.06769)) | 마지막 hidden state를 디코딩 없이 다음 입력 임베딩으로 되먹임 | 추론 깊이 ↑ (파라미터 고정) | **낮음** (CoT SFT로 가능) | 커스텀 추론 필요 |
| **지연 연산 토큰** ([Pause Tokens](https://arxiv.org/abs/2310.02226)) | 질문 뒤에 학습 가능한 `<pause>` 토큰 삽입 (loss 마스킹) | 토큰당 연산량 ↑ | **낮음~중간** (PT+SFT 병행 시 효과) | **100% 호환** |

---

## 4. Block Expansion + Looped Transformer 결합안 비교

`run28`(26층, 396M) 기준 두 가지 결합 경로를 비교한다.

| 구분 | **A안: 32층 확장 → 전체/중간 $R=3$** (2단계 순차) | **B안: 코어만 루프 (Recurrent Core Insertion)** |
| :--- | :--- | :--- |
| **구조** | 26→32층(+6층) 확장 후 32층(또는 중간 24층)에 $R=3$ | 26층 중간에 새 4층 코어만 삽입해 **새 4층만 $R=3$** |
| **저장 파라미터** | **~472M** (+76M) | **~447M** (+51M) |
| **유효 깊이** | **80~96층** | **38층** ($26 + 4\times3$) |
| **연산량 등가 크기** | **~1.08B ~ 1.28B** | **~548M** |
| **T4×2 총 학습 시간** | **~20~23시간** (2단계 순차, 2~3세션) | **~8시간** (1세션) |
| **추론 KV / GGUF** | KV 3~3.7× 증가, M1 로컬 추론 무거움 ($R=2$ 64층 타협 가능) | KV ~1.46×. 단순 순차 반복 시 **38층(~548M)으로 언롤해 표준 `qwen3` GGUF 배포 가능** |

### 구현·학습 원칙

- **초기화:** [LLaMA Pro](https://arxiv.org/abs/2401.02415) 방식대로 새 블록의 `wq/wk/wv`·SwiGLU 입력은 직전 기존 층에서 복사하고, 출력 투영(`wo`, SwiGLU 출력층)만 0(또는 극소값)으로 초기화한다.
- **순차 학습 (A안):** 확장과 루프를 동시에 걸면 0-초기화 새 층과 루프 게이트가 간섭하므로, **① 26→32층 Block Expansion 완료(표준 GGUF 472M 모델 확보) → ② 32층 체크포인트에 UpLoop($R=1\to2\to3$) 적용** 순서로 진행한다.
- **2단계 동결 전략 (B안):** 1단계에서 기존 26층을 freeze하고 새 코어 4층(51M)만 $R=1\to2\to3$으로 깨운 뒤, 2단계에서 전체를 낮은 학습률로 짧게 푼다.

## 5. 추천 검증 순서 (`run25` 75M → `run28` 396M)

1. `run25`(75M, 20층)에서 T4×2로 1~2시간 통제 비교:
   - 베이스라인: 기존 `run25` (20층, $R=1$)
   - 대조군: 단순 Block Expansion (20 + 4층, $R=1$)
   - 실험군 B: Block Expansion + Looped Core (20 + 4층×3 = 유효 32층)
   - 실험군 A: 24층 확장 후 UpLoop ($R=1\to2\to3$)
2. 기출·지문 읽기·KoBEST 4종 점수 변화와 M1 추론 지연시간/KV 메모리 증가폭을 비교한 뒤, 승자 레시피를 `run28`(396M)에 적용한다.
