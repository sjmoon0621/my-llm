#!/usr/bin/env bash
# Hugging Face Space 시작 스크립트: 모델·색인을 받아 하네스 웹 서버를 띄운다.
#   로컬 확인: DATA_DIR=<모델·색인이 이미 있는 폴더> SKIP_DOWNLOAD=1 PORT=7861 bash start.sh
# MY_LLM_HARNESS_HOME을 쓰면 기본 색인 경로를 못 찾아 search가 꺼지므로 config.json에 index_dir을 꼭 적는다.
set -euo pipefail
cd "$(dirname "$0")"

DATA="${DATA_DIR:-$HOME/data}"
MODEL_REPO="${MODEL_REPO:-sjmoon21/sj-ko-400m-v4-gguf}"
INDEX_REPO="${INDEX_REPO:-sjmoon21/sj-ko-wiki-bm25-index}"
GGUF="${GGUF_NAME:-sj-400m-v4-q8.gguf}"
mkdir -p "$DATA/model" "$DATA/index" "$DATA/home"

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  python - "$MODEL_REPO" "$INDEX_REPO" "$DATA" <<'PY'
import sys
from huggingface_hub import snapshot_download
model_repo, index_repo, data = sys.argv[1:4]
snapshot_download(model_repo, local_dir=data + '/model', allow_patterns=['*.gguf', '*.meta.json'])
snapshot_download(index_repo, repo_type='dataset', local_dir=data + '/index', allow_patterns=['*.npy', '*.npz', '*.json', '*.txt'])
PY
fi

cat > "$DATA/home/config.json" <<JSON
{"models_dir": "$DATA/model", "index_dir": "$DATA/index", "db_path": "$DATA/home/harness.sqlite3"}
JSON
export MY_LLM_HARNESS_HOME="$DATA/home"
exec python -u harness/src/server.py --host 0.0.0.0 --port "${PORT:-7860}" --ckpt "$DATA/model/$GGUF"
