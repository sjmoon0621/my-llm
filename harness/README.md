# harness — 자체 하네스 앱

모델을 감싸는 루프. 도구 실행·결과 주입·문맥 예산·문법 제약 디코딩은 여기, 모델·토크나이저 코드는
리포의 `src/`를 import 한다(`src/_paths.py`). 설계는 [notes/24](../notes/24-roadmap-v3-2026-09-18.md) §5·§7.

```
harness/
  src/
    _paths.py   리포 src/ 경로
    bm25.py     BM25 직접 구현 (글자 2-gram · CSR postings · mmap)
    index.py    위키 ko → 문단 ≤300자 색인.  index.py --query "…"로 검색 확인
    tools.py    calc · clock · search · 라우터(정규식 + BM25 문턱 + 질문 단서)
    gen.py      모델 로드 · KV 캐시 샘플링 · 생성 토큰만 페널티 · allow 집합
    loop.py     Session: 라우팅 → 도구 → user 턴에 주입(run24 RAG 형식) → 생성 → 이력
    commands.py `/` 명령 (CLI·웹 공용)
    server.py   웹 UI 서버 (http.server + SSE). 준비 화면 → 모델 로드 → 채팅
    cli.py      터미널 대화. /help /tools /rag /ctx /model …
  app/index.html  웹 화면 한 장 (사이드바 · 지문 카드 · / 팝업)
  app.py        데스크톱 진입점 — 서버 + pywebview 창
  build.sh      PyInstaller → dist/my-llm harness.app → dist/my-llm-harness.dmg (607MB / 218MB)
  data/         색인 (gitignore, 1.3GB) — index.py로 재생성
```

```
.venv/bin/python -u harness/src/index.py        # 색인 (3분)
.venv/bin/python harness/src/cli.py             # 터미널
.venv/bin/python harness/src/server.py          # 웹  http://localhost:8765
.venv/bin/python harness/app.py                 # 창
harness/build.sh                                # .app + dmg
```

**포장된 앱은 모델·색인을 앱 밖에서 찾는다** (`_paths.config`):
```
~/Library/Application Support/my-llm-harness/
  models/<이름>/best.pt   또는 models/이름.pt
  index/                  ← harness/data/wiki_ko 를 통째로 (심볼릭 링크도 됨)
  config.json             {"models_dir": …, "index_dir": …}  (선택)
```
리포 안에서 돌릴 땐 runs/·harness/data/wiki_ko 를 그대로 쓴다. 서명·공증 없음 — 첫 실행은 우클릭 → 열기.

상태 (2026-09-18): forced 모드만. 모델이 도구 결과를 읽는 건 도구 SFT 뒤.
