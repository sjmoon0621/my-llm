# harness — 자체 하네스 앱

모델을 감싸는 루프. 도구 실행·결과 주입·문맥 예산·문법 제약 디코딩은 여기, 모델·토크나이저 코드는
리포의 `src/`를 import 한다(`src/_paths.py`). 설계는 [notes/24](../notes/24-roadmap-v3-2026-09-18.md) §5·§7.

```
harness/
  src/
    _paths.py   리포 src/ 경로
    bm25.py     BM25 직접 구현 (글자 2-gram · CSR postings · mmap)
    index.py    위키 ko → 300자 조각 검색 · 문단 ≤1,000자 반환 색인
    tools.py    calc · clock · search · 라우터(정규식 + BM25 문턱 + 질문 단서)
    gen.py      모델 로드 · KV 캐시 샘플링 · 생성 토큰만 페널티 · stop/UTF-8 스트리밍
    loop.py     Session: legacy 텍스트 주입 · forced/auto 도구 토큰 · 문맥 예산 · 대화별 이력
    decisions.py 교체형 분류기 계약 · 규칙 baseline · 로컬 HF 4분류기
    decision_laya.py 선택적 Laya choice adapter (로컬 체크포인트 또는 agent 주입)
    eval_decisions.py 한국어 JSONL로 분류기 비교 (정확도 · macro-F1 · 보류 · 지연)
    commands.py 생성·도구 설정 명령 (CLI·웹 직접 입력 공용)과 웹 기본 palette
    store.py    SQLite 저장소. 대화·메시지·도구 결과·요청 상태·설정
    server.py   웹 UI 서버 (http.server + SSE). 모델 관리 → 채팅·중지·복원
    cli.py      터미널 대화. /help /tools /rag /ctx /model …
  app/index.html  웹 화면 한 장 (사이드바 · 지문 카드 · / 팝업)
  app.py        데스크톱 진입점 — 서버 + pywebview 창
  build.sh      PyInstaller → dist/my-llm harness.app → dist/my-llm-harness.dmg (607MiB / 220MiB)
  data/         색인 (gitignore, 1.3GB) — index.py로 재생성
```

```
.venv/bin/python -u harness/src/index.py        # 색인 (3분)
.venv/bin/python harness/src/cli.py             # 터미널
.venv/bin/python harness/src/server.py          # 웹  http://localhost:8765
.venv/bin/python harness/app.py                 # 창
.venv/bin/python -m unittest discover -s harness/tests -v
node harness/tests/test_ui.cjs                   # 웹 상태·SSE·대화 전환 회귀
harness/build.sh                                # .app + dmg
```

**포장된 앱은 모델·색인을 앱 밖에서 찾는다** (`_paths.config`):
```
~/Library/Application Support/my-llm-harness/
  models/<이름>/best.pt   또는 models/이름.pt
  index/                  ← harness/data/wiki_ko 를 통째로 (심볼릭 링크도 됨)
  harness.sqlite3         대화·메시지·도구 결과·요청 상태·설정
  config.json             {"models_dir": …, "index_dir": …, "db_path": …}  (선택)
```
리포 안에서 돌릴 땐 runs/·harness/data/wiki_ko 를 그대로 쓴다. 개발·테스트에서는
`MY_LLM_HARNESS_HOME=/tmp/별도-폴더`로 설정 파일·DB·기본 모델 폴더를 한꺼번에 분리할 수 있다.
서명·공증 없음 — 첫 실행은 우클릭 → 열기.

SQLite가 대화와 설정의 원본이다. 앱을 다시 열거나 서버 포트가 바뀌어도 제목·메시지·도구 결과·중단 상태와
모델 폴더·기본 체크포인트·샘플링 설정을 복원한다. 예전 브라우저 `localStorage` 대화는 UI가 `/api/import-local`로
한 번만 가져오며, 같은 ID로 이미 저장된 서버 대화를 덮어쓰지 않는다. `/clear`는 현재 대화 ID와 제목을
유지한 채 메시지·요청·도구 결과를 SQLite에서 지운다. 실패했거나 중단된 답은 화면과 DB에는 남되 문맥에서 제외한다. 기본 `keep_turns=0`은
run24의 단일 턴 학습 조건을 유지한다.

앱의 기본 명령 palette는 다음 대화 작업만 보여준다. 이 제어 명령은 대화 메시지로 저장하지 않는다.

```
/new                 현재 대화를 보관하고 새 대화 시작
/resume [제목|ID]    인자가 없으면 사이드바 검색, 있으면 정확히 일치하는 대화 열기
/rename [새 제목]    인자가 없으면 이름 입력창, 있으면 바로 변경
/export [md|json]    현재 대화 내보내기 (기본 Markdown)
/context             마지막 완료 요청 당시의 체크포인트·토큰·실제 선택 입력 표시
/model [체크포인트]  인자가 없으면 모델 관리, 있으면 비동기 로드
/clear               현재 대화 내용 삭제
/help                위 명령 목록
```

`/resume`은 ID 일치를 먼저 확인한다. 제목이 같은 대화가 여러 개면 임의로 열지 않고 ID 입력을 요청한다.
데스크톱 앱의 `/export`는 네이티브 저장 대화상자를, 일반 브라우저는 다운로드를 사용한다. 위 명령은 모델을
불러오기 전에도 쓸 수 있다. CLI는 기존 `/tools`, `/rag`, `/k`, `/hist`, `/ctx`, `/temp`, `/n`, `/rep`,
`/model` 명령을 그대로 지원하며 앱 전용 대화 관리 명령은 지원하지 않는다.

채팅은 요청마다 `request_id`를 부여한다. 중지 버튼은 `/api/cancel`로 서버의 취소 이벤트를 켜므로 생성 중인
요청과 생성 lock을 기다리는 요청 모두 멈출 수 있다. 연결이 끊겨도 같은 중단 경로를 타며, 앱 종료 시 서버가
작업에 취소를 알리고 정리한 뒤 DB를 닫는다. SSE 상태는 `completed`, `interrupted`, `error`를 구분한다.

모델 관리 화면은 모델이 아직 없어도 열린다. 폴더 저장·재검색·선택 모델 로드·기본 모델 지정을 지원하고,
데스크톱 앱에서는 네이티브 폴더 선택기를 쓴다. 로드는 백그라운드에서 수행하며 v2+BPE metadata, 필수 special
token ID, vocabulary와 state dict 기본 호환성을 검사한다. 새 체크포인트 로드가 실패하면 기존 활성 모델과
기본 모델 설정을 유지한다. 모델과 검색 색인은 계속 앱 밖에서 관리한다.

문맥은 `block_size - 최대 생성 토큰`을 실제 BPE 토큰으로 검사한다. 오래된 이력을 먼저 빼고 검색 지문만
토큰 단위로 줄인다. 질문과 채팅 마커 자체가 남은 예산보다 크면 입력 앞부분을 조용히 버리지 않고 오류를
돌려준다. `/n` 등 샘플링 명령은 유한값과 안전 범위를 검사한다.

## 체크포인트와 도구 모드 (2026-09-23)

체크포인트의 `tool_mode`로 실행 형식을 정한다. `forced`는 하네스가 도구를 선택하고, `auto`는
모델의 호출을 해석한다. 값이 없는 기존 모델은 `legacy`로 기존 user 턴 지문 주입을 유지한다.
도구 토큰만 있다고 새 프로토콜을 켜지는 않는다. 규격은 [TOOL_FORMAT.md](TOOL_FORMAT.md).

이름과 인자는 `[tool] + encode(name) + encode(' ' + args) + [end]`로 분리한다.
auto 호출은 허용된 도구 이름·인자·종료 토큰·64토큰 상한을 검증한 뒤 실행한다. 비활성화한 도구는
실행하지 않는다. 한 턴 한 도구이며, 답변 단계에서 다시 도구를 호출하면 생성을 멈춘다.
이 검증은 생성 후 호출 검사다. `allow` 훅을 이용한 단계별 문법 제약 디코딩은 아직 별도 과제다.

도구 호출과 결과는 완료된 대화의 이력에 함께 복원하고 현재 모델의 토크나이저로 다시 인코딩한다.
`/context`에는 도구 결과까지 포함한 실제 답변 입력을 표시한다. 기본 `keep_turns=0`은 유지한다.

## 분류기 교체

후보 비교·한국어 지원 근거·직접 학습할 경우의 설계는 [DECISION_MODELS.md](DECISION_MODELS.md).
기본값은 기존 규칙이다. 외부 분류기는 forced/legacy 경로의 선택을 보조한다. auto의 도구 선택을
덮어쓰지 않는다. 결과에는 라벨별 점수, 보류 여부, backend, 보정 여부를 남긴다.
점수가 0~1이라고 실제 정답 확률이 되는 것은 아니며 기본 거절 임계값을 임의로 정하지 않는다.
규칙 fallback이 일어나면 최종 `label`은 규칙 결과이고, `scores`와 `calibrated`는 원 분류기의
관측값을 유지하며 `fallback: true`로 구분한다.

앱 지원 폴더의 `config.json`에 다음 중 하나를 넣고 서버/앱을 다시 시작한다.
HF는 **우리 네 라벨로 학습한** 체크포인트 전용이다. 사전학습 KoELECTRA나 NLI 모델을 그대로 넣으면
라우팅 분류기로 사용할 수 없다. `id2label`은 `calc`, `clock`, `search`, `none`을 각각 한 번 포함해야 한다.

```json
{
  "classifier": {
    "backend": "hf",
    "model_path": "/absolute/path/to/route-classifier",
    "device": "cpu"
  }
}
```

Laya는 한국어를 다루는 multilingual 체크포인트를 별도로 준비한다. 영어 모델까지 같이 불러오는
Laya Router를 사용하지 않는다. 로컬 폴더에는 `rl_agent_config.json`, `model.safetensors`,
`encoder/`, `tokenizer/`가 모두 있어야 한다.

```json
{
  "classifier": {
    "backend": "laya",
    "laya_path": "/absolute/path/to/laya-multilingual",
    "device": "cpu"
  }
}
```

`min_confidence`, `min_margin`은 별도 평가로 정한 경우에만 추가한다. `fallback`의 기본값은 `rule`이다.
분류기를 끄려면 `classifier` 항목을 지우거나 `null`로 설정한다.

외부 패키지와 가중치는 자동 설치·다운로드하지 않는다. HF에는 `transformers`, Laya에는 `laya`가
있는 개발 환경이 필요하다. **현재 기본 DMG 빌드는 이 외부 분류기 의존성을 포함하지 않는다.**
후보가 확정되면 해당 런타임을 포함해 패키징해야 한다. 어댑터 계약은 대역 모델로 검증했고,
공개 체크포인트의 한국어 품질·M1 속도·메모리는 아직 실측하지 않았다.
Laya의 의존성 버전이 현재 SFT 환경과 다를 수 있으므로 첫 실측은 별도 평가 환경에서 진행하고,
검증한 버전을 하네스 런타임에 고정하는 편이 좋다.

```sh
.venv/bin/python harness/src/eval_decisions.py harness/tests/fixtures/decision_smoke_ko.jsonl --backend rule
.venv/bin/python harness/src/eval_decisions.py /path/to/heldout.jsonl --backend hf --model-path /path/to/classifier
.venv/bin/python harness/src/eval_decisions.py /path/to/heldout.jsonl --backend laya --model-path /path/to/laya-multilingual
```

동봉 smoke 문항은 배선 확인용이다. 평가 CLI는 도구 실행 전의 의도 분류를 비교하며 BM25와 도구
가용성 검사를 포함한 하네스 종단 정확도는 아니다. 첫 호출은 워밍업으로 따로 재고, backend 생성,
워밍업, 둘을 합친 cold path, 이후 p50/p95를 구분한다. 최종 보류율과 규칙 fallback 비율도 따로
출력하므로 fallback 뒤 보류율 0만 보고 모델이 모든 요청을 확신했다고 해석하면 안 된다. 실제 채택은
별도 한국어 평가셋으로 판단한다.
