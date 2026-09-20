# 도구 호출 형식 명세 — 하네스 auto 모드용

모델(도구 SFT 이후)과 하네스가 주고받는 토큰 규약. 훈련 데이터(`src/sft/make_tool_sft.py`)와
훈련 코드(`src/train_sft.py`), 평가(`harness/src/eval_tools.py`)가 이 규약을 따른다.
**참조 구현: `eval_tools.run_turn()`** — loop.py의 auto 모드는 이것과 같은 동작이어야 한다.

## 특수 토큰

체크포인트 `ck['special']` 딕셔너리에 id가 있다 (`gen.LM.special`):

| 키 | 토큰 | 뜻 |
|---|---|---|
| `user` | `<|user|>` | 사용자 턴 시작 |
| `assistant` | `<|assistant|>` | 모델 턴 시작 |
| `eot` | `<|endoftext|>` (id 1) | 모델 턴 끝 |
| `tool` | `<|tool|>` | 도구 호출 시작 (모델이 생성) |
| `end` | `<|end|>` | 호출 끝 **또는** 결과 끝 (두 곳에 쓰임) |
| `result` | `<|result|>` | 도구 결과 시작 (하네스가 삽입) |

`'tool' in lm.special`이면 도구 SFT 모델 → auto 모드. 없으면 forced 모드(지금 run24 방식).
토크나이저 `encode()`는 특수 토큰 문자열을 인식하지 않는다 — id를 직접 붙인다.

## 한 턴의 시퀀스

```
<|user|> q <|assistant|> <|tool|>calc 12*34<|end|> <|result|>408<|end|> 12 × 34 = 408입니다. <|endoftext|>
                         └── 모델 생성 (1차) ──┘ └── 하네스 삽입 ──┘ └──── 모델 생성 (2차) ────┘
```

도구를 안 쓰면 `<|assistant|>` 뒤에 바로 답이 온다. 1턴 1도구, 연쇄 호출 없음 (notes/24 §5).

## 하네스 절차 (auto 모드)

1. `ids = encode_chat(이력 + [('user', q)])` → 생성. 정지 토큰 `{end, eot, user}`.
   - `gen.generate`는 정지 토큰을 **내보내지 않는다.** 그래서 `<|end|>`에서 멈추면 호출 토큰만 남는다.
2. 첫 토큰이 `<|tool|>`이 아니면 → 그대로 답. 끝.
3. `<|tool|>`이면 나머지를 decode → `"name args"`. `name ∈ {calc, clock, search}`가 아니거나 48토큰을 넘으면 형식 실패 → 도구 없이 다시 생성하거나 오류 표시.
4. 실행: `calc(args)` · `clock()` · `search(args, k=1)` → 결과 문자열 (≤400자로 자름).
   - search 결과 형식은 **`《제목》 본문`** — 훈련 데이터와 같아야 한다.
5. `ids2 = ids + [tool] + 호출토큰 + [end] + [result] + encode(결과) + [end]` → 생성, 정지 `{eot, user, tool}`.
   - 남은 문맥 `block - len(ids2) - 1`만큼만 생성.
6. 화면에는 호출·결과를 도구 카드로, 2차 생성만 답으로.

## 문법 제약 (선택, gen.generate의 `allow`)

`<|assistant|>` 직후 첫 토큰은 자유(도구 여부는 모델 판단). `<|tool|>` 다음 토큰은 도구 이름의 첫 토큰 집합만
허용하면 형식 오류가 구조적으로 사라진다: `allow = {encode('calc')[0], encode('clock')[0], encode('search')[0]}`
(첫 토큰만 제약해도 이름이 대부분 결정된다). forced 모드(라우터가 이름까지 넣어줌)는 인자만 생성.

## 호출 인자 규약

| 도구 | args | 예 |
|---|---|---|
| calc | 식 하나, 공백 없음, `* / + - ^ ( )` | `calc 12*34`, `calc (12+3)*4`, `calc 1250*7/100` |
| clock | 없음 | `clock` |
| search | 질문 문장 그대로 | `search 광합성은 어디서 일어나` |

결과 문자열은 하네스 `tools.calc`·`tools.clock`이 만드는 그대로 (훈련 데이터도 같은 함수로 생성했다):
calc `408` / `7,239` / `계산 불가 (…)`, clock `2026-09-20 (일) 14:03`.

## 이력에 넣을 때

이전 턴을 문맥에 넣는다면 도구 호출·결과도 **그 모습 그대로** 넣는다 (마스킹은 훈련 얘기고, 추론 시 문맥엔 전부 들어감).
예산 초과 시 오래된 턴부터 버리고, 그다음 결과 구간을 줄인다.
