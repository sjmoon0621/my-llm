# my-llm

Karpathy 스타일로 GPT를 밑바닥부터 이해하고, 원하는 데이터로 소형 모델을 훈련하는 개인 프로젝트.

## 목표

두 축이 병렬로 굴러가야 한다.

1. **원리 학습**: LLM(트랜스포머·attention·훈련·샘플링)을 코드 한 줄 한 줄 이해. 블랙박스 API 소비자가 아니라, "왜 이 텐서가 이 모양인가"를 답할 수 있는 상태가 목표.
2. **자체 훈련**: 원하는 도메인 데이터(예: 한국어 물리 노트, 개인 위키, 특정 저자 텍스트)로 소형 GPT를 처음부터 사전학습(pre-train)해서 그럴싸한 생성물을 뽑아낸다.

**현재 로드맵은** [notes/24](notes/24-roadmap-v3-2026-09-18.md) (최종 목표: ~400M + 도구·RAG SFT + 하네스 앱), **400M 사전학습 계획·실측은** [notes/25](notes/25-400M-계획-2026-09-24.md). notes/07은 notes/24로 대체됐다.
(notes/00은 계산 오류로 폐기됨 — 역사 기록용)

## 접근

Karpathy 계열 3단 로켓:

- **읽기용**: [karpathy/minGPT](https://github.com/karpathy/minGPT) — 300줄, 3파일. 아키텍처가 한눈에 들어옴.
- **훈련용**: [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — 데이터 준비·학습·샘플링 파이프라인 완비. 이걸로 실제 훈련한다.
- **강의**: [Karpathy Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) 시리즈 병행. 특히 "Let's build GPT: from scratch" 편은 minGPT 코드와 1:1 매칭.

## 환경

- **하드웨어**: MacBook Air M1 (통합메모리 제한). GPU 없음 → PyTorch **MPS** 백엔드로 Apple Silicon 가속.
- **파이썬**: 프로젝트 로컬 `.venv` 사용 (허브 규칙: venv/가상환경 안 옮김).
- **주요 의존성**: `torch` (MPS 지원 stable), `numpy`, `tiktoken` (선택), `sentencepiece` (한국어 시 유용).
- **M1 로컬 훈련 상한**: 파라미터 ~22M, 문맥 1024 (run22가 71시간). 그보다 큰 런은 Kaggle(T4×2)·Colab 또는 GPU 대여에서 돌린다 (notes/25 §5).

## 작업 규칙

- **개념 → 코드 → 실험** 순서. 개념 이해 없이 하이퍼파라미터 스위핑하지 말 것.
- 새 기법(attention 변형, positional encoding, optimizer 등)을 도입할 때는 **원 논문/문서 1문단이라도 요약**해 `notes/`에 남기고 그 아래 코드 링크.
- 훈련 실행마다 **`runs/NN_YYMMDD_태그_크기/`** 폴더(예: `24_260913_sft-rag_22M`)에 config, loss curve, sample generation을 남긴다. 실험이 늘어나도 되짚을 수 있게.
- 훈련 세션이 길어질 것 같으면 **작은 규모(1~5분)에서 파이프라인 검증 후** 큰 세션 돌리기. M1에서 밤새 돌렸다가 새벽에 크래시 나면 데미지 큼.
- 코드 수정 시 **왜 그렇게 바꿨는지** 커밋 메시지 또는 `notes/`에 짧게 기록. 실험 노트가 자산.

### 판단은 운영자가 한다 — 발견하면 멈추고 보고할 것

측정하고 원인을 찾는 것까지가 어시스턴트의 일이다. **거기서 멈추고 보고한다.**
"그래서 이렇게 했습니다"가 아니라 "이렇게 나왔는데 어떻게 할까요"로 끝낸다.

다음은 **반드시 먼저 묻는다.** 되돌릴 수 있든 없든, 싸든 비싸든 마찬가지다.

- **도구·모델·접근법 교체** — "A가 안 되니 B로 가겠습니다"를 실행까지 하지 말 것
- **돌고 있는 작업 종료·재시작** — 몇 시간짜리가 걸려 있어도 먼저 묻는다
- **실험의 의미를 바꾸는 값** — 임계값, 학습률, 데이터 비율, 필터 조건
- **데이터·체크포인트 덮어쓰기, 파일 삭제**
- **외부로 나가는 것** — 업로드, 배포, 유료 API 호출, 서버 변경
- **범위 확장** — 시킨 것 옆에 있는 "이왕 하는 김에"

문제를 발견했을 때의 올바른 형태:

    ❌ "임계 6이 정답의 45%를 오탐하길래 4로 고치고 다시 돌렸습니다"
    ✅ "임계 6이 정답의 45%를 오탐합니다. 4로 하면 3%인데, 검출률은
        22%로 떨어집니다. 어느 쪽으로 갈까요?"

선택지가 여럿이면 **번호를 붙여 제시하고 추천 하나를 밝힌다.** 고르는 건 운영자다.

## Deepseek 서브에이전트 활용

허브에 등록된 `deepseek` 서브에이전트를 무거운 부수 작업에 위임:

- 대용량 데이터 클리닝/토크나이징 스크립트 초안 생성
- 논문(예: "Attention Is All You Need", "GPT-2 paper") 절 단위 요약
- 훈련 로그 분석용 파이썬 스크립트 뽑기
- 한국어 tokenizer 학습용 스크립트

Pro 구독은 개념 이해·아키텍처 리뷰·에러 진단에 아껴 쓸 것.

## 안 할 것

- Hugging Face Transformers로 시작하기 (블랙박스 우회. 학습 목적 훼손). 나중 확장 단계에서만 씀.
- LoRA/QLoRA 파인튜닝부터 시작 (pre-training을 안 겪으면 파인튜닝의 의미도 안 옴).
- 작은 규모 검증 없이 큰 런 시도. 큰 런은 재시도 비용이 크니 작은 모델로 레시피를 먼저 확정한다 (400M은 75M으로 — notes/25 §6).
- 데이터셋 정의 없이 "그냥 위키 통째로" 붓기. 노이즈에 묻힘.

## 폴더 구조 (초기 계획)

```
my-llm/
├── CLAUDE.md         ← 이 파일
├── .venv/            ← 로컬 가상환경 (gitignore)
├── external/         ← 클론한 참고 저장소 (minGPT, nanoGPT)
├── data/             ← 원본·전처리 데이터
├── notes/            ← 개념 정리, 논문 요약, 실험 회고
├── runs/             ← 훈련 실행별 산출물 (config, ckpt, samples, loss log)
├── src/              ← 내가 직접 쓰는 코드 (config, tokenizer, loops)
└── README.md         ← (선택) 진행 상황 요약
```

## 참고 자원

- [minGPT](https://github.com/karpathy/minGPT)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [microGPT gist](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) — 200줄 극단 미니
- [Zero to Hero playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [Attention Is All You Need (원 논문)](https://arxiv.org/abs/1706.03762)
- [PyTorch MPS 문서](https://pytorch.org/docs/stable/notes/mps.html)

## 성공 지표 (Phase별 진입/종료 기준은 notes/00 참고)

- **1개월 (Phase 1 종료)**: nanoGPT 셰익스피어 훈련 정상 수렴, minGPT 코드 8할 이상 설명 가능.
- **2개월 (Phase 2 종료)**: 5~10M param 모델을 본인 데이터로 하룻밤 훈련해 도메인 톤 흉내 성공.
- **Phase 3 (진행 중)**: 75M 사전학습·도구 SFT 완료(run25~27) → ~400M 사전학습 → SFT → 하네스 앱 (notes/24·25). attention weight 시각화로 헤드 역할 관찰.
- **선택 (Phase 4)**: 7B 모델 QLoRA 파인튜닝으로 실용 어시스턴트 시제품.

## 세션 시작 체크리스트

새 세션을 이 폴더에서 열면 다음 순서로 컨텍스트 파악:

1. **[notes/25](notes/25-400M-계획-2026-09-24.md) — 지금 진행 중인 400M 계획·실측. 여기부터 읽을 것**
2. 이 파일 (CLAUDE.md) — 규칙·환경·성공 지표
3. [notes/24](notes/24-roadmap-v3-2026-09-18.md) — 로드맵 v3. [Decision.md](Decision.md)는 2026-08-26 기준이라 목표·하드웨어는 notes/24가 최신
4. `runs/` 최근 폴더 — 최근 실험 결과, 다음에 뭘 할지 힌트
5. `notes/` 나머지 — 개념 정리, 실험 회고

지출·하드웨어(GPU 대여·유료 플랜)는 notes/25 §5의 비교를 근거로 운영자가 정한다 — 위 「판단은 운영자가 한다」의 외부·유료 항목.
