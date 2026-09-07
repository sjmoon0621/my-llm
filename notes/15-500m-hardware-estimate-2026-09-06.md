# 500M 사전학습 시간 추산 — 2026-09-06

## 확인된 하드웨어와 측정 범위

- 현재 장비: sysctl로 MacBookAir10,1 / Apple M1 / 17,179,869,184 bytes(16GiB)를 확인했다.
- M6: [Apple 공식 사양](https://www.apple.com/mac-mini/specs/)에서 12-core GPU, 16GB 구성 153GB/s, 24/32GB 구성 170GB/s, 최대 32GB를 확인했다.
- [Apple 발표](https://www.apple.com/newsroom/2026/08/apple-unveils-a-more-powerful-mac-mini-featuring-the-all-new-m6-and-m5-pro/)의 M1 대비 최대 13.5배는 LM Studio prompt processing 수치다. backward와 optimizer update를 포함한 학습 배율로 쓰지 않았다.
- M6에서 같은 모델을 학습한 직접 측정 자료는 확보하지 못했다. 아래 3/5/8배는 실제 배율 예측이나 신뢰구간이 아니라 시간 민감도를 보기 위한 가정이다.

## M1에서 실제 504.57M 모델 측정

기존 src/model_v2.py의 GPTv2를 이용해 임시 랜덤 모델을 생성했다. 기존 모델·데이터·체크포인트는 변경하지 않았다.

| 설정 | 값 |
|---|---|
| 파라미터 | 504,570,880 |
| 층 / 차원 / heads | 36 / 1024 / 16 |
| FFN / vocabulary | 2752 / 48,000 |
| 입력 / batch | 512 / 1 |
| precision / dropout | FP32 / 0 |
| optimizer | AdamW, betas=(0.9,0.95), lr=1e-4, foreach=False |
| gradient clipping | global norm 1.0 |
| PyTorch | 2.13.0, MPS |
| 입력 데이터 | GPU 상의 고정 랜덤 토큰 |
| 측정 | 8 steps, 앞 3 steps 제외 |
| 측정 5 steps 평균 | 4.557187 seconds |
| 처리량 | **112.350 tokens/s** |
| step 종료 후 allocated memory | 약 9.14GB |
| 관측 driver allocated memory | 약 11.04GB |

전체 step 소요 초: 5.305640, 5.228990, 4.546527, 4.412772, 5.253024, 4.431492, 4.401010, 4.287636.

메모리는 step 종료 시 API로 읽은 값이지 정확한 순간 peak가 아니다. driver 값은 모델에 사용 중인 할당과 캐시 등 추가 할당을 포함한다. 전체 시스템 메모리와 동일하지 않다.

이 측정은 batch=1의 짧은 synthetic training benchmark다. 긴 실행의 열 상태, 데이터 로딩, validation, checkpoint, 수렴 품질은 측정하지 않았다. 실제 학습의 global batch를 512토큰으로 권장하는 것이 아니다. gradient accumulation, 더 큰 microbatch, compile, 정밀도 변경으로 throughput은 달라질 수 있다.

## 계산 기준

500M는 파라미터 수로 해석했다. 사전학습만 계산하며 데이터 준비·SFT·중단 시간은 제외한다. 모든 시간은 24시간 연속 실행 기준이다.

`days = total_training_tokens / tokens_per_second / 86400`

대표 예산은 10B(100억) tokens. 500M×20이라는 compute allocation 참고점을 사용한 것이며, 이 양이 품질 목표 달성을 보장하지 않는다. 반복해서 본 토큰도 전체 학습량에 포함한다. 기존 5K tokenizer와 새 48K tokenizer의 토큰 수는 같은 원문량이 아니다.

## 같은 토큰 수를 처리하는 시간

M6의 3/5/8배는 위 M1의 특정 FP32·batch1 코드 대비 최종 throughput 가정이며, 하드웨어 배율과 엔진 최적화 배율을 분리 실측한 값이 아니다.

| 학습 토큰 | M1 112.35 tok/s | M6 가정 3배 | M6 가정 5배 | M6 가정 8배 |
|---|---:|---:|---:|---:|
| 325.632M | 33.55일 | 11.18일 | 6.71일 | 4.19일 |
| 1B | 103.02일 | 34.34일 | 20.60일 | 12.88일 |
| 10B | 1030.18일 | 343.39일 | 206.04일 | 128.77일 |
| 30B | 3090.54일 | 1030.18일 | 618.11일 | 386.32일 |

M1의 10B는 약 2.82년이다. 위 값에 평가·저장 등의 비용이 추가되고, 메모리와 kernel 최적화가 잘 되면 줄어든다. 일정상 overhead를 10%로 가정한다면 각 값에 1.1을 곱한다. 10% 자체는 실측이 아니다.

M6 5배 시나리오의 30일 처리량은 1.456B, 90일은 4.368B. 10B를 30일 안에 마치려면 3858 tok/s, 즉 현재 측정의 34.3배가 필요하다.

## 새 구조/기법: 같은 토큰 수와 같은 품질을 구분

아래 수치는 적용 효과 예측이 아니라 **효과가 해당 수준으로 관측될 경우**의 환산이다. M6 열은 5배 시나리오(206.04일)를 기준으로 한다.

| 가정 | 의미 | M1 | M6 5배 가정 |
|---|---|---:|---:|
| 기준선 | 10B tokens | 1030일 | 206일 |
| 구현 최적화로 throughput 1.5배 | 같은 10B tokens | 687일 | 137일 |
| 얕고 넓은 구조로 throughput 1.2배 | 같은 10B tokens, 품질 동일 미보장 | 858일 | 172일 |
| Muon으로 필요 tokens /1.5, token당 시간 ×1.1 | 같은 목표 품질을 가정 | 755일 | 151일 |
| Muon으로 필요 tokens /2, token당 시간 ×1.1 | 낙관적인 같은 품질 가정 | 567일 | 113일 |
| Variable-width의 22% FLOPs 절약이 시간에 그대로 전이 | 강한 가정, 같은 목표 loss | 804일 | 161일 |

- Muon: [원 논문](https://arxiv.org/abs/2502.16982)은 compute-optimal scaling 실험에서 약 2배 compute efficiency를 보고한다. 고정 500M에서 필요 tokens가 절반이 된다는 직접 증거로 해석하지 않는다. 표의 1.5배, 2배, optimizer 비용 10%는 민감도 가정이다.
- Variable-width: [원 논문](https://arxiv.org/abs/2606.18246)은 200M~2B dense 등에서 평가하고 fitted loss-matched scaling curves상 22% FLOPs 절약을 보고한다. M1/M6의 22% 실시간 절약은 미검증이다.
- Gated Attention은 gate 비용이 추가되므로 직접 속도 가산점을 부여하지 않았다. 같은 시간의 품질 개선을 측정해야 한다.
- Gated DeltaNet은 현재 T=512에서 우선순위가 낮다. 36×1024 모델의 단순 forward matmul 연산 근사상 attention의 QK/AV는 전체의 약 7%(T=1024 약 13%, T=4096 약 37%)다. 해당 항을 이상적으로 제거해도 T=512에서 절감은 약 7%뿐이며, 실제 대체 모듈도 비용이 든다. backward/kernel/메모리 효과를 포함한 실측 시간 비율은 아니다.
- SFT 패딩 66% 개선을 위 사전학습 시간에 곱하지 않는다. 사전학습은 이미 연속 토큰으로 창을 구성한다.
- MoE는 total/active parameters가 다른 문제이므로 dense 500M와 같은 조건으로 계산하지 않았다.
- 여러 기법의 개선율을 독립이라고 가정해 무작정 곱하지 않는다. 예를 들어 구현 1.5배 + Muon 필요량 1.5배 + 비용 10%가 모두 추가로 실현되면 M6 5배 시나리오는 약 101일이지만, 이는 복합 조건부 계산이지 예측이 아니다.

## 메모리 및 구조 제안

- 500M FP32 parameter 2GB + gradient 2GB + Adam m/v 4GB = 약 8GB의 상시 주요 tensor. activation, 임시 tensor, Metal/cache, OS 메모리는 별도다.
- M1 16GB에서 이번 작은 batch는 실행됐다. 큰 batch/긴 문맥까지 가능하다는 뜻은 아니다.
- M6를 이 용도로 선택한다면 32GB 구성이 배치/activation/데이터 처리 여유에 유리하다. 16GB가 불가능한 것은 아니지만 여유가 좁다.
- 10B-token corpus는 uint16만으로도 20GB, int32면 40GB다. 현재처럼 np.load로 전부 메모리에 올리는 경로는 mmap 또는 shard streaming으로 바꿔야 한다.
- 500M 부근의 얕고 넓은 후보: **22층 ×1280, heads=16, FFN=3456, vocab=48000, MHA, tied embedding → 497,639,680 parameters**. 기준 36×1024와 파라미터 차이는 약 1.4%. 품질과 속도는 아직 측정하지 않았다.
- 대규모 학습은 mixed precision의 정확성 검증, optimizer update 빈도를 고려한 gradient accumulation, 평가 비용과 누적 시간 기록이 필요하다.

## 판단

현재 구현·실측 처리량으로 M1에서 500M/10B를 완주하는 것은 년 단위 작업이다. M6도 같은 작업의 소요 시간을 공개 사양만으로 확정할 수 없으며, 위 3~8배 시나리오에서는 약 4~11개월이다. 500M을 며칠/몇 주 안에 사전학습한다는 기대는 이 측정으로 뒷받침되지 않는다. 구매 결정용 확정 추정에는 같은 설정의 M6 학습 벤치마크가 필요하다.
