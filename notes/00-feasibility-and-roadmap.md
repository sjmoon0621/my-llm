> 🚫 **이 문서는 2026-08-21자로 대체되었다 → [notes/07-roadmap-v2.md](07-roadmap-v2.md)**
> 비용 계산이 Chinchilla 하한 기준이라 실제의 1/30~1/1000로 과소추정돼 있고,
> M4 mini 관련 판단도 뒤집혔다. **역사 기록으로만 보관한다.**

# 하드웨어 실현 가능 범위 & 로드맵 결정

작성일: 2026-08-20
목적: 어떤 하드웨어에서 어디까지 되는지 감을 미리 확정. 새 세션에서 계획을 다시 세우지 않게.

## 1. 프로젝트 목표 (재확인)

두 축 병렬:
- **원리 학습**: 트랜스포머·어텐션·훈련·샘플링을 코드로 이해.
- **자체 훈련**: 원하는 도메인 데이터로 소형 GPT를 처음부터 사전학습(pre-train)해서 그럴싸한 생성.

접근: Karpathy 3단 로켓
1. **microGPT gist (~200줄)** — 기본 구조 눈으로 익힘
2. **minGPT (~300줄, 3파일)** — 좀 더 깨끗한 교육용 (선택)
3. **nanoGPT** — 실제 훈련 파이프라인 완비. 자체 데이터 훈련은 여기서.

## 2. 하드웨어별 실현 가능 스케일

### M1 MacBook Air (현재 보유)

| 티어 | 파라미터 | 훈련 시간 | 데이터 필요량 | 결과 수준 |
|------|---------|----------|--------------|-----------|
| 검증 | 0.2M (셰익스피어 char) | 30~90분 | 1MB | 셰익스피어 흉내 |
| 미니 도메인 | 1~10M | 몇 시간~하룻밤 | 10~50MB | 학습 데이터 톤 흉내 |
| 안전 도메인 | 10~30M | 하룻밤~며칠 | 100MB | 어느 정도 문법 있는 도메인 생성 |
| **1주일 상한** | **30~80M** | 5~7일 | 200~500MB | GPT-2 small에 근접 |
| GPT-2 small | 124M | 2~5일 (스로틀 감안 x2) | 2.4GB+ | 사실상 무리 (열 셧다운 리스크) |

**M1 Air의 제약 3가지**:
- 메모리 16GB → 최대 ~100M param
- 팬 없음 → 지속 부하 시 실효 속도 40~60%로 떨어짐
- 노트북이라 "일주일 연속 훈련" 자체가 이동·수업으로 방해받음

### M4 Mac mini 24GB (구입 고려 중)

M1 Air 대비 **실효 4~8배**의 훈련 처리량 (팬 있음 + M4 아키텍처 + 코어 수).

| 티어 | 파라미터 | 훈련 시간 | 비고 |
|------|---------|----------|------|
| 안전 sweet spot | 80~100M | 3~5일 | GPT-2 small 근접. 여유 있고 성공률 높음 |
| **1주일 상한** | **150~200M** | 5~7일 | bf16 필수. GPT-2 medium에 근접 |
| 무리 영역 | 350M+ | 1주일 초과 | 클라우드가 유리한 지점 |

**메모리(24GB) 활용**:
- 100M param: 여유 (~10GB 사용)
- 200M param: 배치 축소 필요 (~16GB)
- 350M param: bf16으로 아슬 (~22GB)
- 500M+: 스왑 시작. 불가.

**숨은 최대 장점**: 24/7 서버로 상시 켜둘 수 있음 → **"일주일 훈련"이 진짜 1주일 wall-clock이 됨**. 노트북은 실현 불가능한 시나리오.

### 클라우드 GPU (돈으로 시간을 사기)

5만원 예산 기준 얻는 시간:

| 옵션 | GPU | 시간 | 특성 |
|------|-----|------|------|
| **vast.ai** (스팟) | RTX 4090 | 100~140시간 | 가장 저렴. Docker 필수. 인스턴스 갑툭튀 종료 가능 |
| **RunPod** | RTX 4090 | ~80시간 | 안정적. UI 쉬움 |
| **Lambda Cloud** | A6000 Ada | ~50시간 | 학계 친화. 세션 예측 가능 |
| **Colab Pro** | A100 (제한적) | 월 15,000원, 무제한 (일 캡) | UX 가장 편함. 노트북 인터페이스 |
| **Kaggle Free** | T4/P100 | 무료 (주 30h) | 카드 없어도 됨. 세션 12h 보장 |
| **PC방** | RTX 4070/4090 | 17~25시간 | 비추 (아래 참고) |

### PC방은 왜 안 쓰나 (기록용)

- 시간당 원가 클라우드의 **3~5배**
- 세션 강제 종료 → **연속 훈련 불가**. 훈련 도중 프로세스 죽음
- 관리자 권한 없음, 게임용 세팅, 매번 셋업 30분 낭비
- 데이터 매번 업로드/다운로드
- 밤샘 불가
- **결제수단 없을 때만** 마지막 대안으로 고려. 그 외엔 Kaggle Free가 무조건 나음.

## 3. "나만의 AI" 정의별 시나리오

| 기대치 | 하드웨어 | 접근 | 가능? |
|--------|---------|------|-------|
| ChatGPT처럼 쓸 모델 | — | Pre-train 경로로는 불가 | ❌ 파인튜닝 경로로 방향 전환 필요 |
| 특정 도메인 톤 흉내 소형 생성기 | M1 Air | nanoGPT + 자기 데이터 pre-train | ✅ |
| 도메인다운 문장 잘 뽑는 미니 GPT | M4 mini / Colab | nanoGPT 100M+ pre-train | ✅ |
| 실용 어시스턴트 | M4 mini or cloud | Mistral-7B / LLaMA-3-8B에 LoRA 파인튜닝 | ✅ (M4 24GB에서 실질적으로 열림) |

## 4. 확정된 로드맵

```
Phase 1 — 원리 학습 (M1 Air, 1~2개월)
├─ Karpathy "Zero to Hero" 시청 (makemore 4편 → GPT from scratch 1편)
├─ minGPT/microGPT 소스 완전 이해
└─ nanoGPT 셰익스피어 훈련 반복 (하이퍼파라미터 감각)
     → 진입 기준: git clone 완료, MPS 확인, 첫 훈련 loss 하강 관찰

Phase 2 — 미니 자체 훈련 (M1 Air, 1개월)
├─ 본인 데이터 1~10MB 준비 + 토크나이저(BPE or sentencepiece)
├─ 5~10M param 모델 하룻밤 훈련
└─ 결과 관찰 → 데이터 크기 vs 모델 크기 감각
     → 진입 기준: Phase 1의 셰익스피어 실험 3회+ 반복

Phase 3 — 규모 확장 (분기점: M4 mini 사거나 클라우드 이동)
분기 A: M4 mini 도입 시
   └─ 100~150M param, 데이터 300~500MB, 상시 훈련
분기 B: 클라우드 (Kaggle Free 또는 Colab Pro)
   └─ GPT-2 small~medium (124~350M) 실험
     → 진입 기준: Phase 2에서 자체 데이터 훈련 최소 3회 완주

Phase 4 — 파인튜닝 실용 어시스턴트 (선택)
├─ Mistral-7B or LLaMA-3-8B QLoRA
├─ M4 mini 24GB에서 QLoRA 8bit로 실행 가능
└─ 개인 데이터에 맞춘 어시스턴트
     → 진입 기준: Phase 3까지 마쳐서 pre-training 감각 확보
```

## 5. 지금 당장의 결정

- **하드웨어 조달 결정은 Phase 2 후로 미룸**. M1 Air로 Phase 1~2를 완주하고 나면 자연스럽게 "M4 mini 필요한가 vs 클라우드로 충분한가" 판단이 섬.
- **PC방은 논외**. 5만원 쓸 여력 있으면 vast.ai에 충전하거나 Colab Pro 한 달 결제.
- **Phase 1 시작 자체엔 추가 지출 없음**. M1 Air만으로 착수 가능.

## 6. 데이터 관점 리마인더

Chinchilla scaling: **파라미터당 20토큰**이 훈련 최적. 즉:
- 10M 모델 → 200M 토큰(~800MB text) 필요
- 30M 모델 → 600M 토큰(~2.4GB text)
- 100M 모델 → 2B 토큰(~8GB text)
- 데이터 부족 상태로 파라미터만 키우면 오버핏 → 실질 성능 안 오름

**대응**:
- 개인 데이터로만 훈련 시 **모델은 10~30M이 sweet spot**
- 그 이상은 대형 오픈 corpus 섞기 (한국어: [국립국어원 modu-corpus](https://corpus.korean.go.kr/))

## 참고 링크

- [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)
- [karpathy/minGPT](https://github.com/karpathy/minGPT/)
- [Karpathy microGPT gist](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)
- [Zero to Hero playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [Chinchilla 논문 (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556)
- [PyTorch MPS 문서](https://pytorch.org/docs/stable/notes/mps.html)
- [vast.ai](https://vast.ai) · [RunPod](https://runpod.io) · [Kaggle](https://kaggle.com)
