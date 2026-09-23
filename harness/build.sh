#!/bin/sh
# .app → .dmg   (PyInstaller · torch 포함이라 ~1GB)
#   harness/build.sh
# 산출물: harness/dist/my-llm harness.app · harness/dist/my-llm-harness.dmg
# 서명·공증 없음 — 개인용. 첫 실행은 우클릭 → 열기.
set -e
cd "$(dirname "$0")/.."
.venv/bin/pyinstaller --noconfirm --clean --windowed --name "my-llm harness" \
  --distpath harness/dist --workpath harness/build --specpath harness/build \
  --paths src --paths harness/src \
  --icon "$(pwd)/harness/assets/app-icon.icns" \
  --hidden-import bpe --hidden-import model_v2 \
  --add-data "$(pwd)/harness/app/index.html:app" \
  --add-data "$(pwd)/harness/src:src" \
  --exclude-module datasets --exclude-module transformers --exclude-module huggingface_hub \
  --exclude-module pandas --exclude-module matplotlib --exclude-module scipy --exclude-module PIL \
  --exclude-module tkinter --exclude-module IPython --exclude-module jedi \
  --osx-bundle-identifier kr.ac.snu.my-llm.harness \
  harness/app.py
rm -f harness/dist/my-llm-harness.dmg
hdiutil create -quiet -volname "my-llm harness" -srcfolder "harness/dist/my-llm harness.app" -ov -format UDZO harness/dist/my-llm-harness.dmg
du -sh "harness/dist/my-llm harness.app" harness/dist/my-llm-harness.dmg
