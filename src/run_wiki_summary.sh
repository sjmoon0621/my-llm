#!/bin/bash
# 위키 요약 전량 생성 루프 (notes/27). 하루 한도(종료 코드 3)면 다음 UTC 0시 5분까지 기다렸다 이어 한다.
#   nohup bash src/run_wiki_summary.sh > data/wikisum/all_driver.log 2>&1 &
# 멈추기: pkill -f run_wiki_summary.sh; pkill -f make_wiki_summary.py   (이어 하기는 같은 명령으로 다시 시작)
cd "$(dirname "$0")/.." || exit 1
while true; do
  echo "[$(date '+%F %T')] 시작" >> data/wikisum/all.log
  .venv/bin/python -u src/make_wiki_summary.py --model opencode/deepseek-v4.1-flash-free \
      --out data/wikisum/all >> data/wikisum/all.log 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then
    now=$(date -u +%s); next=$(( (now / 86400 + 1) * 86400 + 300 ))
    echo "[$(date '+%F %T')] 하루 한도 — $(( (next - now) / 60 ))분 대기" >> data/wikisum/all.log
    sleep $(( next - now ))
  else
    echo "[$(date '+%F %T')] 종료 코드 $rc — 루프 끝" >> data/wikisum/all.log
    break
  fi
done
