# 도구 호출 형식 명세 — 하네스 forced / auto 모드

모델(도구 SFT 이후)과 하네스가 주고받는 토큰 규약. 데이터(`src/sft/make_tool_sft.py`), 훈련(`src/train_sft.py`
`--tool-mode`), 평가(`harness/src/eval_tools.py`)가 이 규약을 따른다.
**참조 구현: `eval_tools.run_turn(lm, q, search, mode)`** — loop.py의 두 모드는 이것과 같은 동작이어야 한다.

## 특수 토큰

체크포인트 `ck['special']`에 id가 있다 (`gen.LM.special`). `ck['tool_mode']`는 `'forced'`·`'auto'`·없음.

| 키 | 토큰 | 누가 쓰나 |
|---|---|---|
| `user` | `<|user|>` | 하네스 |
| `assistant` | `<|assistant|>` | 하네스 |
| `eot` | `<|endoftext|>` (id 1) | 모델 — 턴 끝 |
| `tool` | `<|tool|>` | forced: 하네스 / auto: 모델 |
| `end` | `<|end|>` | 호출 끝(calc는 모델, 그 외 forced는 하네스) · 결과 끝(하네스) |
| `result` | `<|result|>` | 하네스 |

`'tool' not in lm.special`이면 도구 SFT 이전 모델(run24) → 지금의 텍스트 주입 방식(`"{지문}\n\n질문: {q}"`).
토크나이저 `encode()`는 특수 토큰 문자열을 모른다 — id를 직접 붙인다.

## 한 턴의 시퀀스

```
<|user|> q <|assistant|> <|tool|> name ␣args <|end|> <|result|> 결과 <|end|> 답 <|endoftext|>
```

**토큰화 규칙: 이름과 인자를 따로 인코딩한다.** `[tool] + encode(name) + encode(' ' + args) + [end]`
(clock은 인자 없음: `[tool] + encode('clock') + [end]`). 훈련이 이 경계로 되어 있어, 하네스가 `[tool]+encode('calc')`까지
넣고 모델이 이어 쓰는 경계가 훈련과 같다.

## forced 모드 (도식 harness-structure.png — 기본)

1. 분류기(지금은 `tools.route` + 질문 단서 + BM25 문턱 25, 나중엔 Jev/자체 분류기)가 `{calc, clock, search, 없음}`을 고른다.
2. 없음 → `encode_chat(...)` 뒤를 그대로 생성. 정지 `{eot, user}`.
3. 도구가 있으면 하네스가 `ids + [tool] + encode(name)`까지 넣는다.
   - **calc**: 모델이 ` 식<|end|>`를 생성 (정지 `{end, eot, user}`). 모델이 말로 쓴 숫자·문장제를 식으로 바꾸는 자리(Sub Model).
     정규식 `find_expr`로 식이 확실히 뽑히는 경우 하네스가 직접 써 넣어도 된다 — 훈련 데이터엔 두 경우가 다 있다.
   - **search**: 하네스가 `encode(' ' + 질문) + [end]`를 넣는다.
   - **clock**: 하네스가 `[end]`를 넣는다.
4. 실행 → `[result] + encode(결과) + [end]` 이어 붙임 → 답 생성. 정지 `{eot, user, tool}`. 남은 문맥만큼만.

## auto 모드 (비교 실험용, run27)

1. `encode_chat(...)` 뒤를 생성, 정지 `{end, eot, user}`. `gen.generate`는 정지 토큰을 내보내지 않는다.
2. 첫 토큰이 `<|tool|>`이 아니면 그대로 답.
3. `<|tool|>`이면 나머지를 decode → `"name args"`. 이름이 목록 밖이거나 64토큰을 넘으면 형식 실패.
4. 이후는 forced 4번과 같다.
auto로 훈련한 모델도 forced 모드로 돌릴 수 있다 (시퀀스가 같다).

## 결과 문자열

하네스 함수가 만드는 그대로 (훈련 데이터도 같은 함수로 생성):
- calc `408` · `7,239` · `계산 불가 (…)` — `tools.calc`
- clock `2026-09-20 (일) 14:03` — `tools.clock`
- search `《제목》 문단` — `tools.Search`가 돌려주는 문단(≤1,000자, 300자 조각으로 찾아 그 조각의 문단을 준다)

## 이력

이전 턴을 넣는다면 도구 호출·결과도 그 모습 그대로 넣는다. 예산 초과 시 오래된 턴부터, 그다음 결과 구간을 줄인다.

## 새 도구 (400M부터, notes/38 — 아직 구현 전)

시퀀스·토큰화 규칙은 위와 같다. 인자는 `동작 글` 한 줄, 결과는 300자·목록 5개 이하.
- **memo** `add 글` → `저장함 #12 글` · `find 낱말` → `#12 글 (11-10)` 여러 줄 / `메모 없음` · `list` → 최근 5개
- **schedule** `add 때 | 할 일` → `추가함 #7 2026-11-17 (화) 15:00 할 일` · `list 범위`(오늘·내일·이번 주·다음 주·이번 달·날짜) · `done #7` → `완료 #7 할 일`.
  날짜는 하네스가 규칙으로 해석한다. 못 읽으면 `날짜를 모르겠음: 원문` → 모델이 되묻는다.
- **ask** `질문` → 결과는 사용자의 대답 원문, 대답이 없으면 `대답 없음`. 하네스가 질문 카드를 띄운다.
- 지우기는 도구에 없다(UI에서만).
- forced: memo·schedule은 라우터가 단서 말로 고르고 `[tool]+encode(name)`까지 넣는다(동작·글은 모델). ask는 라우터가 고르지 않는다 — 모델이 낼 때만.
