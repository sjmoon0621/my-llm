"""task-2947(ergo_daily_chat 1만 건) 완료 후 Ergo 4칸 슬롯을 순차 인계해 v5.1 데이터셋을 자동 완성하는 큐 러너.

    .venv/bin/python -u src/distill/run_ergo_followup_queue.py

순서 (동시 4칸 상한 충돌 0 보장):
  1. data/sft_v5/ergo_daily_chat.jsonl >= 10,000줄 및 마지막 수정 후 30초 경과 대기
  2. .dori/progress.json 의 make_ergo_chat.py 항목 finished=true 갱신
  3. make_ergo_edit.py (4,500건, $0.35 캡) 등록·실행 → 완료 표기
  4. make_ergo_tools.py (3,500건, $0.25 캡) 등록·실행 → 완료 표기
  5. src/sft/build_sft_v5_1.py 로 data/sft/v5_1/ 조립·누수·토큰 전수 검증
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
CHAT_PATH = os.path.join(ROOT, 'data/sft_v5/ergo_daily_chat.jsonl')
EDIT_PATH = os.path.join(ROOT, 'data/sft_v5/ergo_edit_sum.jsonl')
TOOL_PATH = os.path.join(ROOT, 'data/sft_v5/ergo_tools_v5.jsonl')
PROG_PATH = os.path.join(ROOT, '.dori/progress.json')


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def update_progress(proc_re, entry=None, finished=None, note=None):
    if not os.path.isfile(PROG_PATH):
        return
    with open(PROG_PATH, encoding='utf-8') as f:
        arr = json.load(f)
    found = False
    for x in arr:
        if x.get('proc') == proc_re:
            found = True
            if finished is not None:
                x['finished'] = finished
            if note is not None:
                x['note'] = note
    if not found and entry is not None:
        arr.insert(0, entry)
    with open(PROG_PATH, 'w', encoding='utf-8') as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)


def count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, 'rb') as f:
        return sum(1 for ln in f if ln.strip())


def wait_for_chat_done(target=10000, quiet_sec=30, poll_sec=60):
    log(f'Waiting for {CHAT_PATH} >= {target:,} lines (and mtime quiet >= {quiet_sec}s)...')
    while True:
        n = count_lines(CHAT_PATH)
        age = (time.time() - os.path.getmtime(CHAT_PATH)) if os.path.isfile(CHAT_PATH) else 0.0
        log(f'  poll chat: {n:,}/{target:,} lines (mtime age {age:.0f}s)')
        if n >= target and age >= quiet_sec:
            log(f'Chat generation settled at {n:,} lines. Proceeding.')
            return n
        time.sleep(poll_sec)


def run_step(cmd, label):
    log(f'START {label}: {" ".join(cmd)}')
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT)
    dt = (time.time() - t0) / 60.0
    if p.returncode != 0:
        raise SystemExit(f'FAILED {label} (rc={p.returncode}) after {dt:.1f}m')
    log(f'DONE {label} in {dt:.1f}m')


def main():
    n_chat = wait_for_chat_done()
    update_progress(
        'make_ergo_chat\\.py',
        finished=True,
        note=f'완료({n_chat:,}건). 순차 큐 러너가 완료 확인 후 다음 단계로 인계.',
    )

    # Stage 2: Practical Korean editing / summarization (4,500)
    update_progress(
        'make_ergo_edit\\.py',
        entry={
            'name': 'SFT v5.1 실용 편집·요약·구조화 4,500건 (OpenGateway Ergo · 4w×b3)',
            'proc': 'make_ergo_edit\\.py',
            'started': time.strftime('%Y-%m-%d %H:%M'),
            'cmd': f'wc -l < {EDIT_PATH} 2>/dev/null | awk \'{{print $1+0, 4500}}\'',
            'total': 4500,
            'unit': '건',
            'staleMin': 30,
            'finished': False,
            'note': 'amazon/ergo-1.0-ultrafast, 예산 캡 $0.35, 가상 OmO 비용 로깅 ON.',
        },
        finished=False,
    )
    run_step(
        [PY, '-u', 'src/distill/make_ergo_edit.py', '--target', '4500', '--workers', '4', '--batch', '3', '--max-budget', '0.35'],
        'make_ergo_edit',
    )
    n_edit = count_lines(EDIT_PATH)
    if n_edit < 4500:
        raise SystemExit(f'make_ergo_edit finished short: {n_edit}/4500')
    update_progress('make_ergo_edit\\.py', finished=True, note=f'완료({n_edit:,}/4,500건).')

    # Stage 3: Harness non-search tools + tool-neg (3,500)
    update_progress(
        'make_ergo_tools\\.py',
        entry={
            'name': 'SFT v5.1 하네스 비검색도구·tool-neg 3,500건 (OpenGateway Ergo · 4w×b4)',
            'proc': 'make_ergo_tools\\.py',
            'started': time.strftime('%Y-%m-%d %H:%M'),
            'cmd': f'wc -l < {TOOL_PATH} 2>/dev/null | awk \'{{print $1+0, 3500}}\'',
            'total': 3500,
            'unit': '건',
            'staleMin': 30,
            'finished': False,
            'note': 'amazon/ergo-1.0-ultrafast, 예산 캡 $0.25, calc/organizer 포맷 직접 계산·검증.',
        },
        finished=False,
    )
    run_step(
        [PY, '-u', 'src/distill/make_ergo_tools.py', '--target', '3500', '--workers', '4', '--batch', '4', '--max-budget', '0.25'],
        'make_ergo_tools',
    )
    n_tools = count_lines(TOOL_PATH)
    if n_tools < 3500:
        raise SystemExit(f'make_ergo_tools finished short: {n_tools}/3500')
    update_progress('make_ergo_tools\\.py', finished=True, note=f'완료({n_tools:,}/3,500건).')

    # Stage 4: Assemble & verify data/sft/v5_1/
    run_step([PY, '-u', 'src/sft/build_sft_v5_1.py', '--seed', '42', '--overwrite'], 'build_sft_v5_1')
    log('ALL FOLLOW-UP STAGES COMPLETED SUCCESSFULLY!')


if __name__ == '__main__':
    main()
