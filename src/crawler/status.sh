#!/bin/bash
# 크롤러 진행 상황 확인 — 언제든 실행 가능
cd "$(dirname "$0")/../.."
PID=$(pgrep -f "clien_crawler.py" | head -1)

echo "════════ 크롤러 상태 ════════"
if [ -n "$PID" ]; then
  ET=$(ps -p "$PID" -o etime= | tr -d ' ')
  echo "✅ 실행 중 (PID $PID, 경과 $ET)"
else
  echo "⛔ 실행 중 아님 (종료됐거나 크래시)"
fi

echo ""
echo "── 게시판별 수집량 (목표 800) ──"
TOTAL=0
for f in data/raw/clien/*.jsonl; do
  [ -e "$f" ] || continue
  B=$(basename "$f" .jsonl)
  N=$(wc -l < "$f" | tr -d ' ')
  TOTAL=$((TOTAL+N))
  BAR=$(printf '█%.0s' $(seq 1 $((N/40+1)) 2>/dev/null))
  printf "  %-9s %4d  %s\n" "$B" "$N" "$BAR"
done
echo "  ───────────────"
printf "  %-9s %4d / 3200  (%d%%)\n" "합계" "$TOTAL" "$((TOTAL*100/3200))"

echo ""
echo "── 마지막 저장 시각 ──"
LAST=$(ls -t data/raw/clien/*.jsonl 2>/dev/null | head -1)
if [ -n "$LAST" ]; then
  MT=$(stat -f %m "$LAST"); NOW=$(date +%s); AGO=$(( (NOW-MT)/60 ))
  echo "  $(basename "$LAST")  —  ${AGO}분 전"
  [ "$AGO" -gt 20 ] && echo "  ⚠️  20분 이상 정지 — 쿨다운(10분)보다 김. 확인 필요"
fi

echo ""
echo "── 토큰 환산 ──"
.venv/bin/python - << 'PY'
import json, glob
c = n = 0
for f in glob.glob('data/raw/clien/*.jsonl'):
    for line in open(f, encoding='utf-8'):
        if line.strip():
            c += len(json.loads(line).get('body','') or ''); n += 1
if n:
    print(f"  {n}건 · {c:,}자 · 약 {c*3/5:,.0f} 토큰 (건당 {c*3/5/n:.0f})")
PY
