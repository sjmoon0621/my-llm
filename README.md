# my-llm: From-Scratch Korean LLM & Fine-Grained MoE Upcycling

A pure **PyTorch / PyTorch-XLA** research repository for building Korean small-to-mid language models **from scratch**—without Hugging Face Transformers or external training frameworks. Every core component is implemented by hand: a 32k byte-level BPE tokenizer, modern Transformer blocks (`RMSNorm`, `RoPE`, `SwiGLU`, `QK-Norm`, `GQA`, KV cache), Fine-Grained MoE upcycling with Multi-Token Prediction (MTP), PyTorch/XLA SPMD static-capacity training, Process+CoT SFT, a local RAG/tool-use harness, and `llama.cpp`-compatible GGUF exporters.

Public model releases are hosted on Hugging Face: **[huggingface.co/sjmoon21](https://huggingface.co/sjmoon21)**.

---

## Model Progression & Current Research

| Stage | Architecture | Params (Total / Active) | Corpus / Budget | Status |
|---|---|---|---|---|
| Early milestones | `11M` → `75.32M` (`GPTv2`, 20L, `d=512`, 8H, RMSNorm, RoPE, SwiGLU, QK-Norm) | `75.32M` / `75.32M` | Bilingual ko/en + wiki/namuwiki + SFT | Public GGUF (`SJ-0.7.1simft`) |
| Season 1 dense backbone (`base_400M`) | `GPTv2` (26L, `d=1024`, 16Q/16KV, `SwiGLU h=2752`, 32k byte-BPE) | `396.03M` / `396.03M` | `15.34B` tokens (`corpus_v6`) + SFT/RLAIF | Completed (`IFEval-7: 87.1%`, `KoBEST 3-Task: 0.501`, `HAE-RAE 1.0: 20.6%`, `KoSimpleQA: 5.5%`) |
| **Current: MoE Upcycling (`400M → 32E Top-4 + MTP`)** | Fine-Grained MoE (`32E top-4`, `h_exp=768`, `alpha=4.0`, `softmax-then-topK`, aux-loss-free bias balancing + cooldown, `MTP +1 head`) | **`2.155B` train / `2.140B` infer / `0.422B` active** | `20.00B` tokens (`corpus_v7`, 34.99M docs) + `20M` val | Code & data ready; PyTorch/XLA SPMD (`GShard S=512, CF=1.25, chunked CE`) targeting Cloud TPUs |

> **Research motivation:** In `base_400M`, instruction-following scaled well (`IFEval-7: 87.1%`), while factual Korean knowledge remained bottlenecked by dense FFN capacity (`219.8M`). Upcycling the dense FFN into a Fine-Grained `32E top-4` MoE expands knowledge capacity while keeping active inference cost near the 400M baseline (`~0.422B` active) for local Apple Silicon deployment.

---

## Verified Engineering Highlights

- **75M → 32E MoE Pilot & 160M-Token Rehearsal** ([notes/52](notes/52-Fine-Grained-MoE-Upcycling-설계-2026-12-17.md)):
  - **Step-0 functional identity:** `rel_diff < 1e-5` (verified on both 75M pilot and `base_400M → 32E + MTP`).
  - **Routing & cooldown health:** `dead=0` experts across all MoE arms, routing entropy `>= 0.9978`, and aux-loss-free bias cleanly decays to `max_bias = 0.0000` for zero-overhead inference.
  - **Re-warmup learning rate:** On the 75M 160M-token rehearsal, lowering peak LR to `1.5e-4` (with `min_lr=1.5e-5`) outperformed `3e-4` by `-0.1054` val loss and surpassed the dense baseline starting at `24.6M` tokens.
  - **GGUF export:** `qwen3moe` remapping and `llama.cpp` execution verified (`gguf_remap_clean=True`).
- **Prepared Data & Post-Training Pipeline:**
  - **`corpus_v7`:** Deduplicated `20,000,006,374` train tokens across 20 shards (`34,992,983` documents) plus a `20,000,026`-token validation split (`258,295` duplicates removed).
  - **Process+CoT SFT v6** ([notes/54](notes/54-Riemann-8K-Process-CoT-SFT-설계-2026-12-26.md), [notes/56](notes/56-400M-SFT-v6-Full-결과-및-TPU-OOM-분석-2026-12-30.md)): Inspired by *Riemann-8K*, a Korean dataset covering Whole, Hinted RAG, Repair, Bridge (`search → search` / `search → calc`), and Multi-turn supervision with toggleable Qwen3-style empty `<|think|>` blocks (Auto / forced ON / forced OFF). **Run 55 (`sft400-v6-full`, `183.4k` rows, `18,000` steps, `best val 1.3368`)** on the `350`-item disjoint holdout: **`auto_rp112` `58.57%`** (`99.6%` / `249/250` `<|think|>` closure) > `force_on_rp112` `54.57%` > `force_off` `48.00%` (`b3_bridge 86%`, `b2_repair 90%`, `b4_multiturn 96%`, `a1_exam 62%`).
- **Local RAG & Tool-Use Harness** (`harness/`):
  - Multi-step tool loop with custom retrieval, CLI/web UI, and unit tests.

---

## Repository Structure

```text
my-llm/
├── src/
│   ├── bpe.py                 # From-scratch byte-level BPE tokenizer
│   ├── model_v2.py            # GPTv2 dense backbone (RMSNorm, RoPE, SwiGLU, QK-Norm, GQA, KV cache)
│   ├── model_moe.py           # Fine-Grained MoE + aux-loss-free bias + MTP (+1 head)
│   ├── upcycle_moe.py         # Dense-to-MoE virtual-group shard initialization & scaling
│   ├── pilot_moe_75m.py       # 75M dense vs. MoE upcycling A/B pilot
│   ├── train_gpt.py           # Pretraining loop (MPS/CUDA)
│   ├── train_moe_cpt.py       # MoE continued pretraining loop (CUDA)
│   ├── train_moe_tpu.py       # PyTorch/XLA SPMD static-capacity (CF=1.25) MoE CPT loop
│   ├── train_sft.py           # Supervised fine-tuning loop
│   ├── to_gguf_qwen3.py       # Dense GPTv2 -> GGUF (qwen3 layout) exporter
│   └── to_gguf_qwen3moe.py    # MoE -> GGUF (qwen3moe layout) exporter
├── colab/
│   └── kaggle_moe_400m_tpu/   # Kaggle/TPU notebook & SPMD launch setup
├── harness/                   # Local RAG/tool-use loop, CLI/web app, and tests
├── upload/                    # Public Hugging Face GGUF release notes (upload/README.md)
└── notes/                     # Dated architecture specs, ablations, and experiment logs
```

---

## Quick Start

All local scripts use the project virtual environment (`.venv/bin/python`, pure PyTorch + NumPy):

```bash
# Pretraining (dense GPTv2)
.venv/bin/python -u src/train_gpt.py --run NN_YYMMDD_tag_size --arch v2 ...

# Supervised fine-tuning
.venv/bin/python -u src/train_sft.py --init runs/.../best.pt --run ...

# KV-cache position regression test
.venv/bin/python src/test_kv_cache.py

# Harness unit tests
.venv/bin/python -m unittest discover -s harness/tests -v
```

---

## Open Science, Author & License

- **Author:** Sungjin Moon (`문성진`), Seoul National University, Department of Physics & Astronomy
- **Contact:** `mongsil88@snu.ac.kr`
- **Hugging Face:** [https://huggingface.co/sjmoon21](https://huggingface.co/sjmoon21)
- **Licenses:** Code is licensed under the **MIT License** ([LICENSE](LICENSE)). Released model weights follow **CC BY-NC-SA 4.0** (see [upload/README.md](upload/README.md)).

---

## 한국어 요약

**my-llm**은 Hugging Face Transformers나 외부 학습 프레임워크 없이 순수 **PyTorch / PyTorch-XLA**로 한국어 소형·중형 언어 모델을 바닥부터 구현·학습하는 오픈소스 개인 연구 프로젝트입니다. 직접 구현한 32k 바이트 BPE 토크나이저, `GPTv2` 백본, Fine-Grained MoE Upcycling(`400M → 32E Top-4 + MTP`, `2.155B` 학습 / `2.140B` 추론 / `0.422B` 활성), PyTorch/XLA SPMD 정적 디스패치(`CF=1.25`) CPT, Process+CoT SFT(`<|think|>` on/off), `llama.cpp` 호환 GGUF 변환기, 로컬 RAG·도구 하네스를 포함합니다.

### 주요 설계·실험 노트
- 로드맵 v3: [notes/24-roadmap-v3-2026-09-18.md](notes/24-roadmap-v3-2026-09-18.md)
- 400M 계획: [notes/25-400M-계획-2026-09-24.md](notes/25-400M-계획-2026-09-24.md)
- Fine-Grained MoE Upcycling 설계·75M 리허설: [notes/52-Fine-Grained-MoE-Upcycling-설계-2026-12-17.md](notes/52-Fine-Grained-MoE-Upcycling-설계-2026-12-17.md)
- Process+CoT SFT v6 (Riemann-8K 기반) 설계: [notes/54-Riemann-8K-Process-CoT-SFT-설계-2026-12-26.md](notes/54-Riemann-8K-Process-CoT-SFT-설계-2026-12-26.md)
- Google TRC 신청서 초안: [notes/55-Google-TRC-신청서-초안-2026-12-28.md](notes/55-Google-TRC-신청서-초안-2026-12-28.md)
- 400M SFT v6 Full 결과 · TPU OOM 분석: [notes/56-400M-SFT-v6-Full-결과-및-TPU-OOM-분석-2026-12-30.md](notes/56-400M-SFT-v6-Full-결과-및-TPU-OOM-분석-2026-12-30.md)
