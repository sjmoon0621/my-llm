#!/bin/bash
# 파라미터 사다리 모델 일괄 다운로드 (약 9GB)
set -e
echo "[1/6] gemma3:270m (292MB) — 하한 확인용"
ollama pull gemma3:270m
echo "[2/6] HyperCLOVAX 0.5B (~0.4GB) — 네이버, 한국어 특화"
ollama pull hf.co/kexplo/HyperCLOVAX-SEED-Text-Instruct-0.5B-Q4_K_M-GGUF
echo "[3/6] Polyglot-Ko 1.3B base (~0.8GB) — SFT 없는 순수 pre-train 모델"
ollama pull hf.co/EnverLee/polyglot-ko-1.3b-Q4_0-GGUF
echo "[4/6] HyperCLOVAX 1.5B (~1GB)"
ollama pull joonoh/HyperCLOVAX-SEED-Text-Instruct-1.5B
echo "[5/6] EXAONE 3.5 2.4B (1.6GB) — LG"
ollama pull exaone3.5:2.4b
echo "[6/6] EXAONE 3.5 7.8B (4.8GB) — LG"
ollama pull exaone3.5:7.8b
echo ""
echo "완료. 실행: ollama run <모델명> --verbose"
ollama list
