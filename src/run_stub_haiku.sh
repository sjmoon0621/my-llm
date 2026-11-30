#!/bin/bash
# 토막글 시범 — Haiku 5.5 구독제(effort low) 질문·다시쓰기, 조각 하나 (2026-10-22, notes/30 §11)
#   조각 0~9를 함께: for k in $(seq 0 9); do bash src/run_stub_haiku.sh $k & done; wait
# 조각 번호 k의 문서 = data/wikisum/stub/ids_k.json (make_wiki_summary.py --pick-stubs), 결과 = data/wikisum/stub/part_k/
# 구독 사용 한도(종료 코드 3)면 30분 쉬고 이어 한다 (sum.jsonl에 있는 문서는 건너뛴다).
k=${1:?조각 번호}
cd "$(dirname "$0")/.." || exit 1
log=data/wikisum/stub/part_$k.log
while true; do
  .venv/bin/python -u src/make_wiki_summary.py --model claude-haiku-5-5 --effort low --batch-docs 20 --batch-chars 12000 \
      --ids data/wikisum/stub/ids_$k.json --out data/wikisum/stub/part_$k >> "$log" 2>&1
  rc=$?
  if [ $rc -eq 3 ]; then
    echo "[$(date '+%F %T')] 사용 한도 — 30분 대기" >> "$log"; sleep 1800
  else
    echo "EXIT $rc" >> "$log"; break
  fi
done
