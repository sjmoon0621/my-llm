#!/bin/bash
# opencode 무료 등급 복구 대기 → 풀리면 위키 요약 이어 하기 (2026-10-18 주인님 결정: 1안 무료 복구 대기)
# 6시간마다 짧은 질문 1개로 확인. 생성이 다시 막혀(연속 오류) 끝나면 대기로 돌아간다.
#   nohup perl -e 'setpgrp(0,0); exec @ARGV' bash src/wait_wiki_free.sh >> data/wikisum/wait.log 2>&1 < /dev/null &
# 멈추기: pkill -f wait_wiki_free.sh; pkill -f run_wiki_summary.sh; pkill -f make_wiki_summary.py
cd "$(dirname "$0")/.." || exit 1
while true; do
  if (cd /tmp && opencode run -m opencode/deepseek-v4.1-flash-free --format json "한 단어로만 답해: 대한민국의 수도는?" 2>/dev/null | grep -q '"type":"text"'); then
    echo "[$(date '+%F %T')] 무료 등급 응답 확인 — 요약 이어 하기"
    bash src/run_wiki_summary.sh
    echo "[$(date '+%F %T')] 요약 루프 끝 — 다시 대기"
  else
    echo "[$(date '+%F %T')] 아직 거절 — 6시간 뒤 다시"
  fi
  sleep 21600
done
