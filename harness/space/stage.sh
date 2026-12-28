#!/usr/bin/env bash
# Space에 올릴 폴더를 만든다. 리포 레이아웃(src/, harness/src/, harness/app/)을 그대로 유지해야 _paths.py가 경로를 찾는다.
#   bash harness/space/stage.sh <출력 폴더>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?출력 폴더}"
rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/harness/src" "$OUT/harness/app"
cp "$ROOT/src/bpe.py" "$ROOT/src/model_v2.py" "$OUT/src/"
cp "$ROOT"/harness/src/*.py "$OUT/harness/src/"
cp "$ROOT/harness/app/index.html" "$OUT/harness/app/"
cp "$ROOT"/harness/space/{Dockerfile,start.sh,README.md} "$OUT/"
echo "staged -> $OUT"
