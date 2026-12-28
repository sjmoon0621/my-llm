#!/usr/bin/env bash
# GitHub 배포 저장소(sjmoon0621/sj-ko-harness)에 올릴 폴더를 만든다. 리포 레이아웃(src/, harness/src/, harness/app/)을 유지해야 _paths.py가 경로를 찾는다.
#   bash harness/release/stage.sh <출력 폴더>   (출력 폴더의 .git은 남기고 나머지를 새로 채운다)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?출력 폴더}"
mkdir -p "$OUT"
find "$OUT" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
mkdir -p "$OUT/src" "$OUT/harness/src" "$OUT/harness/app"
cp "$ROOT"/src/{bpe.py,model_v2.py,train_embed.py,train_rerank.py} "$OUT/src/"
cp "$ROOT"/harness/src/*.py "$OUT/harness/src/"
cp "$ROOT/harness/app/index.html" "$OUT/harness/app/"
cp "$ROOT"/harness/release/{run.py,requirements.txt,README.md} "$OUT/"
printf '.venv/\n__pycache__/\n*.pyc\n' > "$OUT/.gitignore"
echo "staged -> $OUT"
