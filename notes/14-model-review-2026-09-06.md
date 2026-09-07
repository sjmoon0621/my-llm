# 모델 평가와 학습 효율 개선안 — 2026-09-06

현재 코드·run 12/14/15 기록·현재 SFT 파일을 검토했다. 새 모델 훈련이나 GPU 속도 벤치마크는 실행하지 않았다. 아래 속도 개선은 측정 전 가설이며, 데이터 길이와 중복 수는 CPU로 재계산했다.

## 현재 평가

- 10.973M, 12층, d=256, 8 heads, FFN=704, tied embeddings, RMSNorm/RoPE/SwiGLU/SDPA. 기반 구조는 합리적이다.
- run14: pretraining T=256, train 160.64M tokens, 기록상 2.03 epochs, best validation CE 3.3473, ppl 28.4. 글자당 1.7796은 nats/character 근사값이다.
- run14 시간은 재개 세션까지 487.2 + 90.5 + 556.1 = 1133.8분(18.90h). manifest의 556.1분은 전체 시간이 아니다.
- run15: SFT T=1024, best validation CE 2.0592. train.log의 마지막 총 시간은 768.2분이며 modellog의 645.2분 및 모델 카드의 10.8h와 불일치한다.
- run15 생성 로그에는 질문과 관련된 표현을 유지하면서도 사실 오류와 반복이 남는다. 대화 형식 학습은 이루어졌으나 사실 지식·추론의 신뢰성을 입증하지 못했다. 로그의 최종 샘플은 best checkpoint 재로딩 평가와 구분해야 한다.
- v2 도입 실험과 변환 동등성 검증은 좋은 기반이다. 다만 서로 다른 코퍼스·토크나이저·문맥 길이의 loss 차이를 구조 개선 효과로 해석하면 안 된다.

## 실측: SFT 패딩과 검증 중복

재현: bpe_v3.json으로 sft_pairs(32,275), identity_pairs(936), multiturn(4,908), arith_sft(2,000)를 이 순서로 합치고 Random(1337).shuffle, 앞 500개 검증. 현재 train_sft.py의 길이 계산과 동일하게 전체 대화 토큰을 합치고 1025 초과 제외. run15 기록과 데이터 구성이 일치하나 과거 파일 해시가 없어 당시 바이트 단위 동일성은 확인하지 못했다.

| 측정 | 값 |
|---|---:|
| 길이 제한 통과 학습 예제 | 39,384 |
| 길이 초과 학습 예제 | 235 |
| 평균 입력 길이 | 348.24 |
| 중앙값 / 90% / 95% 길이 | 357 / 559 / 718 |
| 1024 입력 칸 중 패딩 비중 | 65.99% |
| 1024 입력 칸 중 답변 target 비중 | 32.06% |
| 검증 대화가 학습 대화와 완전히 동일 | 19 / 500 |

전체 처리 길이 / 실제 입력 길이는 약 2.94배다. 이는 이상적 토큰 활용도 비율이며 실제 학습 속도 2.94배를 의미하지 않는다. 질문은 필요한 문맥이므로 패딩과 구분한다. 질문 위치도 이후 답변 loss를 통해 기울기를 받는다.

첫 개선은 길이 버킷(예: 128/256/512/768/1024)과 배치별 패딩 축소. 긴 예제를 버리는 block_size 일괄 축소는 피한다. 다음 단계로 packing을 검토하되 서로 다른 대화 간 attention 차단과 답변 loss mask를 유지하고 마스크 때문에 커널이 느려지지 않는지 측정한다. 동일한 유효 답변 토큰 수에 맞춰 배치·학습률을 비교한다.

split은 복제·템플릿 변형·다중 턴 합성 전에 원본 질문/문서 그룹 단위로 해야 한다. 정확 중복 19건 외 near-duplicate 및 합성 대화에 포함된 원본 질문 누출도 검사한다.

## 학습 엔진: 구조 변경 전에 할 일

1. src/model_v2.py는 설명과 달리 Q/K/V Linear 3개를 사용한다. MHA의 QKV와 SwiGLU의 gate/up 투영을 각각 하나의 Linear로 합칠 수 있다. 수학적으로 같은 연산이며 가중치 연결/분할과 GGUF 변환을 함께 검증한다. FLOPs 자체는 거의 같고 호출·메모리 접근 감소가 목표다.
2. src/mlx_engine/train.py는 mx.compile을 사용하지 않는다. forward/backward/update 전체를 compile하고 model/optimizer/random state를 캡처한다. [MLX 공식 문서](https://ml-explore.github.io/mlx/build/html/usage/compile.html).
3. MLX RMSNorm은 수동 연산이다. fused RMSNorm을 비교한다. 매 step loss.item() 동기화와 로깅 빈도도 측정한다.
4. MLX 모델의 새 가중치 초기화는 PyTorch의 std=0.02 및 residual output 1/sqrt(2L) 초기화를 재현하지 않는다. PyTorch는 attention 확률과 residual 출력에 dropout, MLX는 출력 dropout만 적용한다. 기존 test_equiv는 변환한 가중치의 drop=0 동등성이지 scratch training 동등성이 아니다.
5. MLX bf16은 FP32 master 없이 모델을 bf16으로 바꾸는 구현이다. 속도 실험과 수렴 검증을 구분한다. 초기에는 FP32 기준선을 만들고, FP32 master 및 필요한 optimizer state 정밀도를 유지하는 혼합정밀도를 별도 검증한다.
6. MLX GQA는 현재 K/V를 repeat한다. 공식 SDPA는 GQA 입력을 사전 복제하지 말라고 명시한다. 설치 버전에서 backward까지 확인하고 native GQA를 사용한다. [공식 API](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.fast.scaled_dot_product_attention.html).
7. model_v2.py의 generate는 KV cache가 없다. 캐시는 생성 및 중간 샘플링 비용을 줄이지만 teacher-forced 학습 step 자체를 가속하지 않는다.
8. MLX resume에는 best 갱신 전 last 저장 순서 문제가 남아 있다. PyTorch/MLX 모두 eval 직전에 저장한 iter를 resume 시 +1 하므로 업데이트 생략 여부를 점검한다. model cfg/dropout/schedule/RNG와 누적 시간을 저장하여 비교를 재현한다.

## 우선 실험할 구조와 최적화

### 얕고 넓은 dense Transformer

기존 코드의 FFN 반올림과 vocab=5206, MHA, weight tying 기준으로 파라미터를 계산했다.

| 후보 | head | FFN | 파라미터 |
|---|---:|---:|---:|
| 12층 × 256 (현재) | 8 | 704 | 10.973M |
| 8층 × 320 | 8 | 896 | 11.829M |
| 6층 × 384 | 6 | 1024 | 12.621M |

층수가 줄어 순차 실행과 커널 호출이 줄 수 있다. 행렬이 커져 M1에서 더 효율적으로 실행될 가능성이 있지만 품질/속도는 미검증이다. 동일 파라미터 실험은 아니므로 같은 실제 시간의 validation/과제 정확도로 판단하고 파라미터와 FLOPs도 보고한다. 먼저 8×320을 추천한다.

### Muon

[Muon is Scalable for LLM Training (2025)](https://arxiv.org/abs/2502.16982)은 실험한 설정에서 AdamW 대비 약 2배의 compute efficiency를 보고한다. 이것은 M1 step 시간 2배 단축 보장이 아니다. 직교화 연산의 추가 비용을 포함해 목표 loss까지 시간을 비교한다. attention/FFN 2D 행렬에 Muon, 임베딩/묶인 출력층과 norm에는 AdamW를 사용하는 A/B가 적합하다. 학습률은 optimizer별로 제한된 동일 예산으로 조정한다.

### Gated Attention

[Gated Attention (2025)](https://arxiv.org/abs/2505.06708)은 SDPA 결과에 query-dependent sigmoid gate를 적용해 품질과 안정성을 개선한다. 단순 실험 형태는 `wo(sdpa(q,k,v) * sigmoid(wg(x_norm)))`. 게이트는 추가 연산이므로 직접적인 step 가속이 아니라 같은 시간의 품질 개선을 노린다. 논문 주요 규모가 1.7B dense/15B MoE여서 11M 전이는 가설이다. 커스텀 gate는 기존 GGUF 변환 및 실행 경로 지원도 필요하다.

### Variable-Width Transformers — 2026년 6월

[논문](https://arxiv.org/abs/2606.18246): 앞뒤 층은 넓게, 중간 층은 좁게 구성한다. 200M~2B dense 및 3B MoE에서 평가했고, fitted loss-matched scaling curves 기준 22% FLOPs 감소를 보고했다. M1 실측 시간이나 11M에서의 22% 이득을 뜻하지 않는다. 100M 이상 다음 실험 단계의 후보로 보관한다. residual resizing, 층별 차원, 변환기 개편이 필요하다.

## 후순위

- [Gated DeltaNet (2024/2025)](https://arxiv.org/abs/2412.06464): 선택적으로 메모리를 지우는 gate와 delta update를 결합하며 hybrid attention도 연구했다. 긴 문맥에서 유망하지만 현재 T=256/1024와 M1에서는 최적화된 학습 커널 없이 이득을 장담할 수 없다. attention을 선형으로 바꿔도 FFN·투영·어휘 출력 비용은 남는다.
- [Multi-token prediction (2024)](https://arxiv.org/abs/2404.19737): 미래 여러 토큰을 보조 예측해 sample efficiency를 노린다. 원 논문도 큰 모델에서 이득이 더 컸다. 작은 모델에는 2-token 보조 목표부터 검증하며 미래 입력 누출을 막는다. 여러 출력 head 비용과 추론 가속을 학습 가속과 혼동하지 않는다.
- MoE: active compute만 줄어도 전체 expert 가중치와 optimizer state는 필요하다. 작은 M1 모델의 routing/불규칙 연산 비용을 고려하면 첫 개편으로 권하지 않는다.
- GQA: 주된 장점은 KV cache 절약이다. 현재 규모의 학습 품질/속도 첫 개선 대상으로 삼지 않는다.
- QK-Norm: loss spike 등 안정성 문제가 확인되면 고려한다. 자동적인 속도 개선 기법은 아니다.

## 데이터·평가 운영

- 같은 raw-text holdout을 고정하고 언어/출처별 CE와 한국어 과제 성능을 함께 본다. 토크나이저가 다르면 같은 원문에서 NLL 총합/문자 수 또는 byte 수로 정규화한다. 서로 다른 corpus의 chars_per_token으로 loss를 나눈 것만으로 공정 비교가 되지는 않는다.
- validation의 무작위 배치를 매 평가 다시 뽑으므로 작은 차이는 샘플 잡음일 수 있다. 고정 평가 배치와 분리된 평가 RNG를 사용한다.
- 산술은 자릿수/받아올림/미관측 조합, 지식은 사실 QA, 대화는 미관측 질문 및 정체성 과잉발화, 생성은 반복률/EOS 종료율로 평가한다.
- 지식 답변은 짧고 검증 가능한 자료와 연결된 문단을 우선한다. 긴 범용 답변 비중이 높은 데이터는 형식과 반복을 배우는 데 예산을 쓸 수 있다. 데이터 재구성의 효과도 A/B로 판단한다.
- 학습량 기준인 20 tokens/parameter는 보편적 정답이 아니다. 현재 29.7 tokens/parameter가 학습 완료를 의미하지 않는다. 기존 Decision.md의 능력 임계치나 비용 단정도 현재 프로젝트의 검증된 한계로 사용하지 않는다.
- notes/13의 QK-Norm/z-loss/WSD/packing 체크 표시에는 설계와 실제 구현이 섞여 있다. 현재 구현과 도입 예정 항목을 분리해야 한다. SDPA 호출 자체도 MPS의 FlashAttention 커널 사용 증명이 아니다.

## 실행 순서

1. 검증셋 중복 제거, 고정 평가, 시간/seed 기록 정비.
2. 기존 체크포인트로 SFT 길이 버킷 A/B. 같은 답변 학습량에서 소요 시간과 정확도 비교.
3. 동일 초기 가중치·dropout 정책으로 PyTorch/MLX compile FP32 비교. 혼합정밀도는 별도 비교.
4. 선택한 엔진에서 12×256 대 8×320, 이어서 Muon, Gated Attention을 각각 한 변수씩 비교.
5. 초기 1~5분 파이프라인 확인 → 15분 이상 지속 throughput → 동일 1시간 quality screening → 승자만 복수 seed와 완주로 검증. M1 Air 열 상태와 다른 작업을 통제한다.

첫 구현 권고는 **SFT 버킷 + 검증셋 정비**, 첫 구조 실험 권고는 **8층 × 320**, 최신 연구 적용 첫 후보는 **Muon 및 Gated Attention**이다.
