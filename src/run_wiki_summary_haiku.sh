#!/bin/bash
# 위키 요약 전량 — Haiku 5.5 구독제(effort low), 조각 하나 (2026-10-18 주인님 결정, notes/27)
#   nohup perl -e 'setpgrp(0,0); exec @ARGV' bash src/run_wiki_summary_haiku.sh 0 >> data/wikisum/haiku/driver_0.log 2>&1 < /dev/null &
# 조각 번호 k의 문서 = data/wikisum/haiku/ids_k.json, 결과 = data/wikisum/haiku/part_k/
# 구독 사용 한도(종료 코드 3)면 30분 쉬고 이어 한다. 연속 오류(4)면 멈춘다.
# 멈추기: pkill -f run_wiki_summary_haiku.sh; pkill -f "make_wiki_summary.py --model claude"
k=${1:?조각 번호}
cd "$(dirname "$0")/.." || exit 1
log=data/wikisum/haiku/part_$k.log
while true; do
  echo "[$(date '+%F %T')] 시작" >> "$log"
  .venv/bin/python -u src/make_wiki_summary.py --model claude-haiku-5-5 --effort low \
      --ids data/wikisum/haiku/ids_$k.json --out data/wikisum/haiku/part_$k >> "$log" 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then
    echo "[$(date '+%F %T')] 사용 한도 — 30분 대기" >> "$log"; sleep 1800
  else
    echo "[$(date '+%F %T')] 종료 코드 $rc — 루프 끝" >> "$log"; break
  fi
done
