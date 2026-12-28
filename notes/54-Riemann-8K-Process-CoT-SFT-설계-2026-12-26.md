# Riemann-8K 기반 한국어 Process + CoT SFT v6 설계 (2026-12-26)

> 논문: **Riemann-8K** (`arXiv:2612.32252`) — *Scaling Process-Verified SFT via Intermediate State Mining and Deterministic Verification*  
> 적용 대상: `my-llm` (`base_400M` T4×2 A/B 검증 → `400M→32E MoE` CPT 후속 SFT → 방학 `Looped Transformer` 실험까지 공용)

---

## 1. Riemann-8K 핵심 요약

기존 SFT가 **처음부터 끝까지 한 번에 완주한 정답(`Whole`)** 10만 건 이상을 붓는 데 집중했다면, Riemann-8K는 **단 8,058건의 검증된 고밀도 데이터(`Whole 75%` + `Process 25%`)** 만으로 대규모 SFT를 앞섰다.

핵심 3축:
1. **Intermediate State Mining (중간 상태 채굴):** 완결된 정답만 넣는 게 아니라, 추론·검색 도중 멈춘 지점·오류가 발생한 지점·함정 후보가 섞인 상태를 떼어 내 학습 예제로 만든다.
2. **4종 Process 연습 + Whole 혼합 (`75% / 25%`):**
   - **Whole (70~75%):** 처음부터 끝까지 완주하는 정규 풀이/응답
   - **Hinted (~10%):** 정답과 그럴듯한 함정 후보가 섞인 상태에서 올바른 근거를 가려내는 연습
   - **Repair (~8~9%):** 실제로 틀린 초안 + 결정론적 오류 피드백을 보고 오류 지점을 짚어 고치는 연습
   - **Continuation (~5%):** 중간까지 진행된 추론·멀티턴 대화 상태를 넘겨받아 끝까지 완결하는 연습
   - **Bridge (~5%):** 1차 검색 실패/부족 시 키워드를 바꿔 재검색하거나(`search → search`), 조회한 수치를 계산기로 넘기는(`search → calc`) 2단계 연결
3. **Deterministic Verifier + Multi-Teacher Diversity:** Teacher 출력을 무비판적으로 쓰지 않고 **정답키·Python 실행·규칙 정규식·근거율** 등 결정론적 검증기를 통과한 것만 채택한다.

---

## 2. 소형 모델(400M / 32E MoE) Goldilocks CoT & Adaptive Thinking 규약

### 왜 원문 직역도, 2줄 과압축도 안 되나?
- **원문 직역 실패:** DeepSeek/R1의 `reasoning_content` 원문(영어 600~2,000+ 토큰)을 직역하면 문맥(`1024~2048`)을 잠식하고, 400M 소형 모델은 `"잠깐, 다시 확인..."` 무한 반복(overthinking loop)에 빠진다.
- **2줄 과압축 실패:** 모범 해설지처럼 중간 논리를 건너뛰면 400M 모델이 추론 도약을 따라가지 못하며, 오류 시 되돌아가는(**Backtracking**) 행동 자체를 못 배운다.
- **해법 — Goldilocks Korean CoT:**
  1. **도약 없는 한국어 단계 풀이 + 검산 1회 (150~350토큰 수준):** 조건 추출 → 단계별 대조/계산 → 원래 조건으로 1회 검산.
  2. **Backtracking 약 30% 보존 (250~450토큰 수준):** 논리·함정 RAG·`Repair` 중 ~30%는 *"처음 떠오른 선택/문서를 검토 → 모순·불일치 발견 → 방향 수정 → 재검산"* 흐름을 자연스러운 한국어로 포함한다.
  3. **원문 백업(`raw_reasoning`):** API가 주는 `reasoning_content` 원문도 JSONL에 같이 보관해, 추후 대형/Looped 실험 비교용으로 활용한다.

### Adaptive Thinking 포맷 (Auto + 강제 토글)
Qwen3 스타일의 **빈 `<|think|>` 규약**을 기존 스페셜 토큰(`<|user|>`, `<|assistant|>`, `<|tool|>`, `<|result|>`, `<|end|>`)에 `<|think|>` 1개만 추가해 구현한다:

- **추론 ON (수리·논리·함정 RAG·2단 도구·Repair):**
  `<|assistant|><|think|>\n{think}\n<|end|>\n{answer}`
- **추론 OFF (일상 채팅·단순 도구·단순 사실):**
  `<|assistant|><|think|>\n<|end|>\n{answer}`

이렇게 하면 추론 시 `<|assistant|><|think|>\n`까지만 프롬프트로 넣어 **Auto 판단**이 가능하고, `<|end|>`를 프리필하거나 금지해 **강제 OFF / ON**도 즉시 된다. 또한 JSONL에 `think` · `answer` · `raw_reasoning`을 분리 저장하므로, 향후 **Looped Transformer**(`think` 제거 후 잠재 반복으로만 풀기) 실험에도 동일 데이터를 그대로 쓴다.

---

## 3. 18,000건 7-버킷 레시피 & 원천 풀

Teacher 모델: `deepseek/deepseek-v4.1-flash-santa` (OpenGateway, `$0.003/1M in · $0.012/1M out`, `2026-12-28 00:00 KST` 마감).  
전체 버킷에 `load_eval_exclusions()` + [csat_reading.jsonl](file:///Users/munseongjin/Desktop/Claude/my-llm/data/eval/csat_reading.jsonl) + [data/bench_pub/](file:///Users/munseongjin/Desktop/Claude/my-llm/data/bench_pub) 평가 누수 차단을 적용한다.

| 버킷 | 유형 | 목표량 | 로컬 원천 자산 | 결정론적 검증기 |
|---|---|---:|---|---|
| `a1_exam` | `whole` | 3,000 | `mcqa_boolq.jsonl`(14.9K) + `exam.jsonl`(4.8K) | 정답 기호 `(A)~(E)` / `예·아니오` / `①~⑤` 100% 일치 + 한글비율·길이 |
| `a2_math` | `whole` | 2,500 | `solve.jsonl`(5.0K) + 한국어 다단계 변형 문제 | AST-안전 Python 검산(`verify_py`) 실행 결과 == 최종 수치 & 골드 답 일치 |
| `a3_reason_proc` | `continuation` / `repair` | 2,500 | `solve.jsonl` · `mcqa_boolq.jsonl` 분리 슬라이스 | 이어풀기/오답 교정 후 최종 정답 100% 일치 (`repair`는 오류 지적 필수) |
| `b1_hinted_rag` | `hinted` | 3,000 | `data/rerank_v2/train.jsonl`(13.7K그룹 × 8후보) | Hit: 정답 문서/근거율 `≥0.30` / Miss(정답 제거): 거절 패턴 일치 |
| `b2_repair` | `repair` | 2,500 | `runs/42_rlaif_400m/candidates_r1..r3.jsonl`(18K 400M 출력) + `rlvr_anchors.jsonl`(313) + `rlvr_train.jsonl`(1.6K) | IFEval 7종 파이썬 검증기 / `calc_num` 일치 / RAG 근거 **Fail → Pass** 전환 |
| `b3_bridge` | `bridge` | 2,500 | `rerank_v2`(약한 후보 → 재검색 골드) + `embed_v2/ds_queries.jsonl`(수치 2+ 위키 → `search→calc`) | 2연타 도구 형식 + `call1≠call2` + `calc` AST 계산 & 근거 수치 일치 |
| `b4_multiturn` | `continuation` | 2,000 | `aihub_multiturn_rag.jsonl`(3턴+ 10.4K) + `ergo_daily_chat.jsonl`(10K) | 말투/제약·RAG 근거·반복 방지 필터 (일부 `use_think=false`) |

---

## 4. 검증 계획

1. **로컬 ~200건 드라이런 (`7 × 28 = 196건`):** `deepseek/deepseek-v4.1-flash-santa`의 실제 `raw_reasoning` 언어/길이, 한국어 `think` 품질, 버킷별 검증기 통과율을 확인.
2. **본 18,000건 생성:** 통과율 확인 후 산타 할인 마감 전 배치 실행 (`data/sft_v6_process/`).
3. **Kaggle GPU T4×2 통제 A/B 실험:** `base_400M`에서 동일 토큰 예산으로 **`Whole-only`** vs **`Whole + Adaptive CoT/Process(30%)`** SFT 비교 → 하네스 벤치 + `KoBEST`/`HAE-RAE`/`csat_reading` + 홀드아웃 Repair 정량 검증.
