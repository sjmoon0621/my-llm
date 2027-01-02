# 400M SFT v6 Full 결과 · 정제/Cooldown 마감 · TPU v5e-8 MoE OOM 분석 (2026-12-30)

## 1. Run 55 (`sft400-v6-full-gpu`) vs Run 54 (`sft400-v6-ab-gpu`)

- **산출물**: `runs/55_261230_sft-v6-full_400M/` (`best.pt`, `final.pt`, `snap_10000.pt`, `train.log`, `eval_summary.json`, `sft400-v6-full-gpu.log`)
  - `best.pt` (`757M`, `iter=18000`, `val=1.3368`, `think_mode=adaptive`), `final.pt` (`757M`, `iter=18000`) 로드 검증 완료.
  - `alarm 600` 타임아웃으로 `snap_15000.pt`는 `192M` 부분 저장, `snap_5000.pt`는 미수신.
- **학습 설정**: `base_400M/best.pt` (396.03M) → `2×T4 DDP`, `block=2048`, `bs=2 × ga=4`, `1.5 epoch` (`18,000스텝`), `lr 2e-5 → 2e-6`, `warmup=200`, `replay stream w=0.2 (shard_00.bin)`, 학습 `530.2분` (전체 세션 `36,459.9s` ≈ `10시간 8분`).
- **데이터셋 (`data/sft/v6_full/`, `manifest.json`)**:
  - `sft_v6_full.jsonl`: `183,374건` (`used 182,044 / skipped 1,330`, `51,164,661` tok, `loss 17,029,848` tok `33.3%`)
    - `whole`: `165,781건` (`v5_1`, Helium 정제본 6/23 반영)
    - `process`: `17,593건` (`full_v2_helium` **7/7 전량 반영**)
    - 턴 단위 `think ON 17,575 / OFF 233,612` (`7.0%`)
  - `eval_holdout.jsonl`: `350건` (버킷당 50건, 학습셋 `src_key` 겹침 **0건**, `b3_bridge` 프리필 수정 후 `train_sft._encode_bridge_steps`와 **50/50** 정확 프리픽스 일치).
- **검증 손실 (`best val`)**: Run 54 `Arm A` `1.4953` / `Arm B` `1.5701` → **Run 55 `1.3368`** (`-0.2333` vs `54B`, `-0.1585` vs `54A`, `step 18000`에서 최저).

### 전체 평가 결과 (`n=350`, `max_new_tokens=384`)

| 설정 | 정답률 | `think ON` | `<\|end\|>` 닫힘 | 실패 분해 (`off / closed / loop / trunc`) |
| :--- | ---: | ---: | ---: | :--- |
| Run 54 `arm_a_legacy` (2k, Whole) | 127/350 (36.29%) | - | - | - |
| Run 54 `arm_b_auto` (2k, greedy) | 105/350 (30.00%) | 64.0% | - | - |
| Run 54 `arm_b_force_off` (2k) | 130/350 (37.14%) | 0.0% | - | - |
| Run 54 `arm_b_force_on` (2k) | 104/350 (29.71%) | 100.0% | - | - |
| Run 55 **`full_auto_greedy`** | **186/350 (53.14%)** | 250/350 | 235/250 (94.0%) | `41 / 108 / 14 / 1` |
| Run 55 **`full_auto_rp112`** | **205/350 (58.57%)** | 250/350 | **249/250 (99.6%)** | `42 / 102 / 1 / 0` |
| Run 55 `full_force_off` | 168/350 (48.00%) | 0/350 | - | `182 / 0 / 0 / 0` |
| Run 55 `full_force_on_rp112` | 191/350 (54.57%) | 350/350 | 349/350 (99.7%) | `0 / 158 / 1 / 0` |

### 버킷별 정답률 (`n=50`/버킷)

| 버킷 | `54A_leg` | `54B_auto` | `54B_off` | `54B_on` | `55_auto` | `55_rp112` | `55_off` | `55_on_rp112` | `55_rp` `thON / closed` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `a1_exam` | 28.0% | 46.0% | 20.0% | 40.0% | **62.0%** | **62.0%** | 42.0% | 48.0% | `0.0% / 0` |
| `a2_math` | 4.0% | 2.0% | 6.0% | 0.0% | **26.0%** | 16.0% | **26.0%** | 2.0% | `38.0% / 19` |
| `a3_reason_proc` | 42.0% | 22.0% | 36.0% | 22.0% | 40.0% | **42.0%** | 38.0% | **42.0%** | `100.0% / 50` |
| `b1_hinted_rag` | 20.0% | 18.0% | 24.0% | 18.0% | **22.0%** | 18.0% | 2.0% | 18.0% | `100.0% / 50` |
| `b2_repair` | 72.0% | 36.0% | 64.0% | 36.0% | 54.0% | **90.0%** | 64.0% | **90.0%** | `100.0% / 49` |
| `b3_bridge` | 12.0% | 4.0% | 34.0% | 30.0% | 82.0% | **86.0%** | 70.0% | **86.0%** | `100.0% / 50` |
| `b4_multiturn` | 76.0% | 82.0% | 76.0% | 62.0% | 86.0% | **96.0%** | 94.0% | **96.0%** | `62.0% / 31` |

### 주요 발견
1. **Adaptive `<|think|>`가 `force_off`와 `force_on`을 모두 상회**: `auto_rp112 58.57%` > `force_on_rp112 54.57%` (+4.0%p) > `force_off 48.00%` (+10.6%p). 특히 `b1_hinted_rag`는 `force_off`에서 `2.0%`로 무너져 `<|think|>` 기여가 뚜렷하다.
2. **`<|think|>` 미닫힘 루프 사실상 해소**: `rp=1.12` 적용 시 닫힘률 `249/250 (99.6%)`, `unclosed_loop 14 → 1`, `unclosed_trunc 1 → 0`.
3. **`b3_bridge` 급등 (`4% → 86%`)**: 기존 `eval_sft_v6_ab.py`에서 `<|tool|>...<|result|>...<|end|>` 프리필이 누락돼 있던 버그 수정(커밋 `81c2162`) + Helium 7/7 + 9배 학습량 효과.
4. **`a2_math`의 `rep_pen=1.12` 역효과**: `greedy`/`force_off`에서는 `26.0%`였으나 `rep_pen=1.12`에서는 반복 숫자 감점으로 `16.0%`(`force_on_rp112 2.0%`)로 하락했다. 향후 산술/코드 구간은 `rep_pen` 완화 또는 숫자 토큰 예외를 검토할 가치가 있다.

---

## 2. 400M `Arm B` 로컬 디코딩 진단 & `full_v2_helium` 사후 감사

- **로컬 디코딩 대조 (`runs/54` `arm_b_process_cot_best.pt`, 버킷당 3문항=21문항, `MPS fp16`, `max_new=384`)**:
  - `greedy`: `5/21 (23.8%)`, `closed=4/10 (40%)`, `unclosed_loop=6`, `unclosed_trunc=0`
  - `greedy_rp112`: `6/21 (28.6%)`, `closed=6/10 (60%)`, `unclosed_loop=4`, `unclosed_trunc=0`
  - `sample_rp112 (T=0.6, p=0.9)`: `4/21 (19.1%)`, `closed=3/9 (33%)`, `unclosed_loop=5`, `unclosed_trunc=1`
  - **결론**: `max_new_tokens=384` 절단 가설은 기각(`full_v2_helium`에서 `>384` 비율이 최대 `0.8%`뿐이며 `unclosed_trunc=0`). Run 54 `Arm B` 저점수는 2,000스텝 과소학습 + `b3_bridge` 평가 버그가 본질 원인이었고, 18,000스텝(Run 55)에서 대부분 해소됐다.
  - **구현 함정 기록**: `GPTv2`를 MPS에서 `.to(dtype=torch.float16)`으로 통째로 내리면 복소수 RoPE 버퍼 `freqs_cis`의 허수부가 잘린다. 추론 시 반드시 파라미터와 실수 버퍼만 `float16`으로 캐스팅해야 한다.
- **`full_v2_helium` 7버킷(17,965건) 감사**:
  - 전 버킷 `think/answer` 반복 플래그(`hard`/`warn`), 특수태그 혼입, 빈 `think`/`answer` **0건**.
  - `b2_repair` 규칙 통과율: 정제 전 `ifeval 606/606`, `rag_miss 70/70` → 정제 후 `ifeval 605/605`, `rag_miss 70/70` (결함 1건 DROP, **회귀 0건**).
  - 후반 3버킷 FIX 18건·DROP 5건·`fix_fallback` 3건 육안 검수 이상 없음.

---

## 3. 데이터 정제 및 Cooldown 코퍼스 누적 현황

### `full_v2_helium` (Process+CoT 7버킷, 720청크, 2026-12-29 17:37 KST 완료)
- 원본 `18,000` → KEEP `12,641` / FIX `5,321` / fallback `3` / DROP `35` / missing `0` / **`clean_out 17,965`**.

### Batch 3 Helium (`v5_1` 고가치 5개 파일, 185청크, 2026-12-29 22:39 KST 완료)
- 원본 `6,356` → KEEP `1,385` / FIX `4,951` / fallback `19`(`arith` 자릿수 템플릿 `4gram_warn/rep` 안전 롤백) / DROP `1`(`search_c` 근거·라벨 모순) / missing `0` / 보호 키 위반 `0` / **`clean_out 6,355`**.
  - `identity 310` · `multiturn_clean 198` · `search_c 1,439` · `arith 1,955` · `tools2 2,453`
  - `v5_1` 누적: **11/23 파일 완료**, 미정제 잔여 **12개 파일 / 121,968건**.

### Amazon Ergo 50,000건 Cooldown 코퍼스 (`2026-12-30 06:39 KST` 완료)
- `data/midtrain_ko_reason/full/summary.json` (정기 점검 cron `task-7612` 취소, `.dori/progress.json` 완료 마감).
- **전체 누적**: 판정 `50,334건` → **합격 `45,733건` (`90.86%`)** / 거부 `4,601건` / **확보 `17,325,947 tok`** (바이트 폴백 `17,901 tok = 0.10%`).
- **누적 실비 (3회 세션 합산)**: 1차 `$0.6048` + 2차 `$0.0089` + 3차 `$0.214908` = **`$0.8286`** (잔액 `~$1.91` 보존).
  - `t1_stem`: `21,640 / 23,150` (`93.48%`, `6,352,944 tok`, fb `4,837`)
  - `t2_math`: `12,262 / 14,980` (`81.86%`, `5,325,650 tok`, fb `12,456`)
  - `t3_code`: `9,311 / 9,530` (`97.70%`, `4,813,676 tok`, fb `371`)
  - `t4_logic`: `2,520 / 2,674` (`94.24%`, `833,677 tok`, fb `237`)

---

## 4. Kaggle TPU v5e-8 MoE OOM 경과 (`v5 → v7 → v9`) 및 `v10` 수정

| 버전 | 주요 변경 | 진행 단계 | 실패/OOM 수치 | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| `v5` | 기존 ScatterAdd / 전역 `131K cumsum` | Step 0 `eval` 컴파일 | 57.7분 호스트 RAM `SIGKILL` | XLA 컴파일 폭발 |
| `v7` | GShard 소그룹 `einsum` (`S=512, CF=1.25`), `bs=2×ga=8` | **Step 1 완주 (2.8분)** → Step 2 실패 | 필요 **`4.87G`** / 여유 **`4.01G`** (`-0.86G`) | Step 1 끝 AdamW 할당 + `set_to_none` 불일치 |
| `v9` | `bs=1×ga=16`, AdamW 사전 샤딩(`opt_sharded=436`), `set_to_none=True` 통일 | `xla×8` 할당(`328s`) → Step 1 첫 `xla_sync()` 실패 | 필요 **`4.67G`** / 여유 **`4.41G`** (**`-0.26G`**) | 메모리 여유 `+0.40G` · 프로그램 `-0.20G` (`+0.60G` 진전), 단 AdamW 사전 할당으로 OOM을 Step 1 내부에서 조기 감지 |
| `v10` | `move_and_shard_model_spmd` + `ce_chunk=512`(8×`ckpt_fn`) + `grad_sharded=218` + `zero_grads_spmd` | 초기화 `137.7s` 통과 → Step 0 `43.0분` 무출력 | **`SIGKILL (-9)`** (`2,720.2s`, 호스트 RAM OOM) | `ce_chunk=512` 8중 `ckpt_fn` + `grad_sharded` HLO 그래프 폭발 |

### `v10` 3대 근본 수정 (`src/train_moe_tpu.py`, `colab/kaggle_moe_400m_tpu/build_nb.py`)
1. **Chunked Checkpointed Cross-Entropy (`--ce-chunk-size 512`)**: `(B, 2048, 32768)` float32 logits 및 MTP `(B, 2047, 32768)` logits를 동시에 잡지 않고 `512` 토큰 청크 단위로 `reduction='sum'` + `use_reentrant=True` 체크포인팅 계산 후 전체 유효 토큰 수로 정확 정규화(피크 logits/backward 메모리 약 4배 절감).
2. **파라미터 샤딩 즉시 materialize + `p.grad` 사전 할당·SPMD 샤딩 + `set_to_none=False` 단일 XLA 그래프**: `shard_model_spmd` 직후 `xla_sync()`로 복제 버퍼를 즉시 해제하고, `init_and_shard_grads_spmd`로 `p.grad`를 사전 샤딩 할당한 뒤 전 루프에서 `opt.zero_grad(set_to_none=False)`로 제자리 초기화해 단일 XLA 그래프 유지.
3. **GShard 그룹 축소 (`--capacity-group-size 256`)**: `S=256, CF=1.25` (`cap=40`)로 `dispatch/combine` 텐서 크기를 2배 절감.

### `v10` 추가 방어 조치 3건 (전체 OOM·디스크 점검 반영)
1. **`clip_grad_norm_(..., 1.0, foreach=False)`**: PyTorch 기본값 `foreach=None`이 백엔드별 분기로 다중 텐서 임시 버퍼/그래프 오버헤드를 만들지 않도록 단일 텐서 경로로 고정.
2. **모듈·블록 단위 이동+샤딩 (`move_and_shard_model_spmd`) + `[hbm-init]` 로깅**: 기존 `model.to(device)` 한 번에 전체 가중치가 칩마다 복제(`~8.62 GB`)되는 피크를 없애기 위해 `tok_emb`/`norm_f`/`head`/`mtp`와 각 `blocks[i]`를 순서대로 올린 직후 SPMD 샤딩(`seen_ids`로 `tie_emb` 중복 샤딩 방지) + `xla_sync()`하고, 마지막에 `model.to(device)`로 `freqs_cis` 등 최상위 버퍼를 정리한다. `after_model_shard`·`after_opt_and_grad_shard` 시점에 `[hbm-init]` HBM 사용량을 기록한다.
3. **HF 업로드 확인 후 로컬 `/tmp` 스냅샷 정리**: `upload_hf`가 성공 여부(`bool`)를 반환하도록 바꾸고, `--hf-sync-repo`가 설정되고 업로드가 성공한 경우에만 `latest_weights.pt`·`final.pt`를 제외한 로컬 스냅샷(`best.pt`, `stable.pt`, `snap_*.pt`)을 삭제한다. (`best.pt` 삭제 후 다음 평가에서 불필요하게 재저장·재업로드하지 않도록 `best_ckpt_saved` 플래그로 추적.)

### `v10` 2차 정밀 점검 반영 사항
1. **`grad_accum` 단일 XLA 그래프 통일**: 루프 상단의 중복 `opt.zero_grad(set_to_none=False)`를 제거(초기 `init_and_shard_grads_spmd` 및 직전 스텝 말미 `zero_grad` + `xla_sync()`로 이미 0)하고, `step_ce`/`step_mtp`는 루프 내 `torch.zeros` 누적 대신 `mb_ce`/`mb_mtp` 리스트 수집 후 `torch.stack(...).mean()`으로 계산해 micro-batch 0과 1~15가 동일한 XLA 실행파일 1벌로 컴파일되도록 했다.
2. **`move_and_shard_model_spmd` 말미 `model.to(device)` 제거**: 샤딩 완료된 파라미터 재순회를 없애고 `named_buffers(recurse=False)`로 최상위 버퍼(`freqs_cis` 등, `persistent` 속성 유지)만 이동한 뒤 `assert all(p.device == device ...)`로 누락을 점검한다.
3. **세션 재개 시 원격 `best.pt` 덮어쓰기 방지**: `best_ckpt_saved` 초기값에 `resuming_weights and math.isfinite(best_val)` 조건을 추가해, 로컬 `best.pt`가 없는 새 VM에서 더 나쁜 첫 평가로 HF `best.pt`를 덮어쓰지 않도록 수정했다.
4. **임시 HF 체크포인트 삭제 + 초기화 동기화 분할 + 재개 샤드 선다운로드 제거**:
   - `_ckpts/`로 받은 임시 `latest_weights.pt`·`base_400M/best.pt`는 로드 직후 삭제(로컬 지정 `--init-moe`/`--init-dense`는 보존)해 `/tmp` 피크를 `~4.3 GB` 절감.
   - `init_and_shard_adamw_spmd`와 `init_and_shard_grads_spmd` 사이에 `xla_sync()`를 추가해 990개 `zeros_like` 초기화(샤딩 대상 2D/3D `654개`) 컴파일을 분할.
   - `ShardedBinStream(..., init_state=...)`를 추가하고 재개 커서를 스트림 생성 전에 해석해 미사용 shard 0 선다운로드를 제거.
   - `export_model_weights_tpu(..., xla_sync=xla_sync)` 통일 및 상단 docstring 예시를 현행 `bs=1 × ga=16, S=512, ce_chunk=512, --skip-init-eval`로 갱신.

### `v10` 독립 재검증(커밋 `eff6fd1`, `PASS WITH WARNINGS`) 안 A 반영
- **`zero_grads_spmd` (`p.grad.mul_(0.0)`)**: `opt.zero_grad(set_to_none=False)`(`zero_()`) 대신 기존 샤딩 텐서를 입력으로 받는 `mul_(0.0)`을 사용해 XLA GSPMD 샤딩 애노테이션 유실 위험을 제거.
- **`--capacity-group-size 512` 복귀**: `S=256`은 `grad_ckpt` 기준 `dispatch/combine` 1개 층분(`~10~20 MB`)만 절감하고 균등 라우팅 기대 드롭률을 `0.08% → 0.54%`(약 7배)로 올리므로 `S=512`로 복귀(`CELL0_MD` `16Q/4KV → 16Q/16KV`도 정정).
- **`_chunked_ce_and_zloss` `-100` 마스킹**: `z_loss_coef > 0`일 때 `-100` 무시 토큰을 마스크한 뒤 `valid`로 나누도록 수정.
- **`move_and_shard_model_spmd` `tie_emb=True` 보존**: 이동 전 `tied` 여부를 기록해 `head` 개별 이동을 생략하고 `model.head.weight = model.tok_emb.weight`로 재연결.
- **`train_state.json` 동기화 범위 한정 + 엄격 JSON**: 로컬 `train_state.json`은 `latest_weights.pt`·`final.pt` 저장 시에만 갱신하고, 원격 HF `train_state.json` 업로드는 `latest_weights.pt` 업로드 성공(`uploaded=True`) 시에만 수행(실패 시 스큐 방지 생략 경고, 종료부도 동일 규칙)한다. 비유한 값(`inf`/`-inf`/`nan`)은 `None` 변환 + `allow_nan=False` 적용.
- **실측 보류 항목(HIGH #1)**: `AdamW(capturable=False)` Python-float 스칼라 재컴파일 여부는 실제 Kaggle TPU v5e-8 `v10` 첫 실행의 Step 1→4 `cmp=` 증가 여부로 판별한다.

### `v10` 실측 원인 확정 및 `v11` 수정 (`2027-01-02`)
- **수치 대조 결과:** `v9`는 컴파일이 **178초(2.96분)** 만에 끝났고, `model.to(device)`로 비샤딩 전체 모델(`8.62G`)을 칩마다 올린 탓에 `8.62G + 2.16G(AdamW) + 0.81G(런타임) = 11.59G`를 사용해 `4.41G`만 남았다(`4.67G` 필요 대비 `-0.26G`).
- `v10`에서 `move_and_shard_model_spmd`만으로도 모델이 `8.62G → 1.08G`(**`+7.54G`** 확보, `10.1초` 통과)되어 `v9` 원래 그래프(`4.67G` 필요 vs `~11.95G` 여유)만으로 충분했으나, 추가된 `ce_chunk=512` 8중 `ckpt_fn` 언롤링(`tie_emb=True` `tok_emb/head` 10갈래 역전파) + `grad_sharded=218`/`zero_grads_spmd`가 컴파일을 43분 호스트 RAM `SIGKILL`로 폭발시켰다.
- **`v11` 수정 (`src/train_moe_tpu.py`, `colab/kaggle_moe_400m_tpu/build_nb.py`):**
  1. **`--ce-chunk-size 0` 기본 비활성화** (`v9`의 직접 CE 그래프 복귀 — `use_z=False` fast-path 포함).
  2. **`init_and_shard_grads_spmd` / `zero_grads_spmd` 제거 → `opt.zero_grad(set_to_none=True)` 복귀** (`v7`·`v9` 검증 경로).
  3. **`move_and_shard_model_spmd` + `init_and_shard_adamw_spmd` 유지** (`+7.54G` 핵심 HBM 절감).
  4. **`clip_grad_norm_(foreach=False)` 직후 `xla_sync()` 분리**로 `clip`과 `opt.step()` 컴파일 그래프 분할.
  5. **Step 0 구간 타임스탬프 + `/proc/meminfo` 호스트 RAM 로그** (`after_model_shard`, `after_opt_shard`, `mb=0/1/15`, `clip`, `opt.step`) 추가.
  6. **프로브 없이 바로 `--max-minutes 490` 본 런**으로 `moe-400m-tpu.ipynb` 재생성 (`dry-run` 검증 통과).
