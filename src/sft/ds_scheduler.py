"""DeepSeek 칸 스케줄러 (11-16 주인님: 빈 칸을 놀리지 말고 승인된 대기열 다음 작업에 자동 배정)

    setsid .venv/bin/python -u src/sft/ds_scheduler.py >> /tmp/ds_sched.log 2>&1 &

| 키 | 한도 | 비고 |
|---|---|---|
| 키1 (hms)  | my-llm 4칸 | 1칸은 llm_wiki 몫이라 여기서 안 셈 |
| 키2 (hms2) | 5칸        | 토막글 2칸은 예약(11-16 주인님 배분), 남으면 더 씀 |

동작 (20초마다)
  1. 실측: ps에서 deepseek omo 호출을 부모 프로세스(작업)별로 센다.
  2. 계획: 우선순위(판정 0 → 일반 대화 생성 1 → 토막글 2) 순으로 키별 칸을 나눈다. 아직 안 뜬 작업도 계획에 넣어
     낮은 순위 작업의 칸을 줄여 자리를 만든다.
  3. 적용: 줄이는 건 바로(진행 중 호출은 끝날 때까지 둠), 늘리거나 새로 띄우는 건 그 키의 실제 점유
     (칸 수와 진행 중 호출 중 큰 값의 합)가 한도 아래일 때만 → 키별 한도를 넘지 않는다.
  각 작업은 --slots-file(토막글은 STUB_SLOTS_FILE)을 묶음마다 다시 읽어 동시 수를 따른다.
  작업은 이어 하기라 끝나면 한 번 더(응답 없음 재전송), 그래도 응답 없음이 남으면 세 번째까지.
대기열은 이미 승인된 것만: SFT 판정 묶음들, 일반 대화 1.5만(시범 20 통과 50% 이상일 때) → 그 판정, 토막글 질문 전량.
상태: .dori/ds_sched.json(칸 배정) · .dori/ds_sched_state.json(실행 횟수) · 이벤트: /tmp/ds_queue.log
"""
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.path.join(ROOT, '.venv/bin/python')
CAP = {'k1': 4, 'k2': 5}
HOLDFILE = os.path.join(ROOT, '.dori/ds_hold.json')   # ["stub_wiki", ...] 여기 있는 작업은 안 띄우고, 도는 중이면 멈춤(이어 하기)
CAPFILE = os.path.join(ROOT, '.dori/ds_cap.json')     # 한도를 바꾸면 다음 틱부터 따름 (11-17 키1 5칸)
MODEL = {'k1': 'hms/deepseek-v4.1-flash-free', 'k2': 'hms2/deepseek-v4.1-flash-free'}
RESERVE = {}      # 11-18 주인님: SFT 판정 끝 → 두 키 모두 토막글(예약 없음)
SLOTD = os.path.join(ROOT, '.dori/slots')
STATE = os.path.join(ROOT, '.dori/ds_sched_state.json')
STATUS = os.path.join(ROOT, '.dori/ds_sched.json')
QLOG = '/tmp/ds_queue.log'
LOGD = '/tmp/sched'
JUDGE = ['src/sft/judge_clean_v2.py']
GEN = ['src/sft/make_extra_sft.py']
STUB = ['src/make_stub_qa.py']
EXAM = ['src/sft/make_exam_sft.py']
DONE_RE = re.compile(r'(JUDGE_DONE|EXTRA_DONE|STUB_DONE).*응답 없음 (\d+)')


class Task:
    def __init__(self, name, args, cap, prio, needs=(), runs=2, group=None, pin=None):
        self.name, self.args, self.cap, self.prio = name, args, cap, prio
        self.needs, self.runs_needed, self.group, self.pin = list(needs), runs, group, pin
        self.runs, self.done, self.skipped = 0, False, False
        self.pid, self.key, self.fixed, self.slot, self.proc = None, None, None, 0, None
        self.slots_file = os.path.join(SLOTD, name)
        self.log = os.path.join(LOGD, name + '.log')


TASKS = [Task('J_' + g, JUDGE + [g], 4, 0, group=g) for g in ('rag', 'identity', 'tools2', 'multi2', 'search2')]
TASKS += [Task('J_system', JUDGE + ['system'], 5, 0, group='system'),
          Task('chat_pilot', GEN + ['chat', '--pilot', '20'], 2, 1, runs=1),
          Task('chat', GEN + ['chat', '--n', '15000'], 5, 1, needs=['chat_pilot']),
          Task('J_chat0', JUDGE + ['chat', '--shard', '0/2'], 5, 0, needs=['chat'], group='chat', pin='k1'),
          Task('J_chat1', JUDGE + ['chat', '--shard', '1/2'], 5, 0, needs=['chat'], group='chat', pin='k2'),
          Task('exam_pilot', EXAM + ['csat', '--pilot', '6'], 2, 1, runs=1),
          Task('exam_csat0', EXAM + ['csat', '--shard', '0/2'], 5, 1, needs=['exam_pilot'], pin='k1'),
          Task('exam_csat1', EXAM + ['csat', '--shard', '1/2'], 5, 1, needs=['exam_pilot'], pin='k2'),
          Task('exam_redo', EXAM + ['csat', '--redo'], 5, 1, needs=['exam_csat0', 'exam_csat1'], runs=1),
          Task('exam_fix0', EXAM + ['csat', '--shard', '0/2'], 5, 1, needs=['exam_redo'], pin='k1'),   # 11-18 키 충돌로 빠진 지문
          Task('exam_fix1', EXAM + ['csat', '--shard', '1/2'], 5, 1, needs=['exam_redo'], pin='k2'),
          Task('exam_raw0', EXAM + ['raw', '--shard', '0/2'], 5, 1, pin='k1'),   # 11-18 모의·수능·LEET·M/D/PEET 시험지(시범 4세트 통과)
          Task('exam_raw1', EXAM + ['raw', '--shard', '1/2'], 5, 1, pin='k2'),
          Task('exam_rawb0', EXAM + ['raw', '--shard', '0/2'], 5, 1, pin='k1'),   # 11-20 머리말 '[' 떨어진 LEET 2024·2025·MEET 2005~2008 65세트
          Task('exam_rawb1', EXAM + ['raw', '--shard', '1/2'], 5, 1, pin='k2'),
          Task('exam_rawc0', EXAM + ['raw', '--merged', '--shard', '0/2'], 5, 1, pin='k1'),   # 11-22 호출 합치기 적용   # 11-21 2차 수집(수능 원본·교육청·PSAT·옛 모의) 약 3,900세트, 2회차에 OCR분 포함
          Task('exam_rawc1', EXAM + ['raw', '--merged', '--shard', '1/2'], 5, 1, pin='k2'),
          Task('exam_rawd0', EXAM + ['raw', '--merged', '--shard', '0/2'], 5, 1, pin='k1'),   # 11-22 PSAT 문항 분할 수정 뒤 남은 297세트
          Task('exam_rawd1', EXAM + ['raw', '--merged', '--shard', '1/2'], 5, 1, pin='k2'),
          Task('stub_wiki0', STUB + ['--shard', '0/2'], 5, 2, pin='k1'),
          Task('stub_wiki1', STUB + ['--shard', '1/2'], 5, 2, pin='k2'),
          Task('stub_namu0', STUB + ['--src', 'namu', '--shard', '0/2'], 5, 2, needs=['stub_wiki0'], pin='k1'),
          Task('stub_namu1', STUB + ['--src', 'namu', '--shard', '1/2'], 5, 2, needs=['stub_wiki1'], pin='k2')]
BY = {t.name: t for t in TASKS}


def say(msg):
    with open(QLOG, 'a') as f:
        f.write('[{}] {}\n'.format(time.strftime('%m-%d %H:%M'), msg))


def note(msg):
    subprocess.run(['bun', os.path.expanduser('~/.dori/hub/send.ts'), '1553833061009981572', msg],
                   capture_output=True, timeout=60)


def write_slot(t, n):
    t.slot = n
    with open(t.slots_file, 'w') as f:
        f.write(str(n))


def read_cap():
    try:
        CAP.update({k: int(v) for k, v in json.load(open(CAPFILE)).items() if k in CAP})
    except (OSError, ValueError):
        pass


def adopt_legacy():
    """이미 도는 작업을 이어받는다(스케줄러 재시작 포함). 키는 환경변수 DS_MODEL로 알아낸다."""
    ps = subprocess.run(['ps', '-Ao', 'pid=,command='], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        pid, _, cmd = line.strip().partition(' ')
        if 'ds_scheduler' in cmd or not re.search(r'judge_clean_v2|make_extra_sft|make_stub_qa|make_exam_sft', cmd):
            continue
        env = subprocess.run(['ps', '-wwE', '-p', pid, '-o', 'command='], capture_output=True, text=True).stdout
        key = 'k2' if 'DS_MODEL=hms2/' in env else 'k1'
        m = re.search(r'--slots-file (\S+)', cmd)
        if m and os.path.basename(m[1]) in BY:
            t = BY[os.path.basename(m[1])]
            t.pid, t.key, t.slots_file = int(pid), key, m[1]
            t.slot = int(open(m[1]).read().strip() or 0)
            continue
        if 'make_stub_qa.py' in cmd:
            sh_m = re.search(r'--shard (\d)/', cmd)
            t = BY.get(('stub_namu' if '--src namu' in cmd else 'stub_wiki') + (sh_m[1] if sh_m else ''))
            if t is None:
                continue
            sf = re.search(r'STUB_SLOTS_FILE=(\S+)', env)
            t.pid, t.key = int(pid), key
            t.slots_file = sf[1] if sf else os.path.join(ROOT, '.dori/stub_slots')
            t.slot = int(open(t.slots_file).read().strip() or 2)
            continue
        m = re.search(r'judge_clean_v2\.py (\w+) --workers (\d+)', cmd)
        if m and 'J_' + m[1] in BY and '--slots-file' not in cmd:
            t = BY['J_' + m[1]]
            t.pid, t.fixed = int(pid), int(m[2])
            t.key = 'k2' if m[1] == 'system' else 'k1'


def inflight():
    ps = subprocess.run(['ps', '-Ao', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
    cnt = {}
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and 'deepseek-v4.1-flash' in parts[2] and ' -p ' in parts[2]:
            cnt[int(parts[1])] = cnt.get(int(parts[1]), 0) + 1
    return cnt


def alive(t):
    if t.proc is not None:
        return t.proc.poll() is None
    if t.pid:
        try:
            os.kill(t.pid, 0)
            return True
        except OSError:
            return False
    return False


def finish(t):
    t.runs += 1
    nr = 0
    if os.path.exists(t.log):
        hits = DONE_RE.findall(open(t.log, encoding='utf-8', errors='ignore').read())
        nr = int(hits[-1][1]) if hits else 1
    else:
        nr = 1
    say('SCHED {} 실행 {} 끝 (응답 없음 {})'.format(t.name, t.runs, nr))
    t.pid, t.proc, t.fixed, t.key, t.slot = None, None, None, None, 0
    t.slots_file = os.path.join(SLOTD, t.name)
    if t.runs >= t.runs_needed and (nr == 0 or t.runs >= 3):
        t.done = True
        on_done(t)


def on_done(t):
    if t.group:
        say('JUDGE_GROUP_DONE {}'.format(t.group))
    if t.name == 'chat_pilot':
        p = os.path.join(ROOT, 'data/sft/extra_v1/chat_pilot.jsonl')
        ok = sum(1 for _ in open(p)) if os.path.exists(p) else 0
        say('LANE_PILOT chat 시범 통과 {}/20'.format(ok))
        if ok < 10:
            BY['chat'].skipped = BY['J_chat'].skipped = True
            note('일반 대화 시범 통과 {}/20 — 본 생성 건너뜀, 확인 필요'.format(ok))
    if t.name == 'exam_pilot':
        p = os.path.join(ROOT, 'data/sft/exam/csat_pilot.jsonl')
        ok = sum(1 for _ in open(p)) if os.path.exists(p) else 0
        say('LANE_PILOT exam 수능 지문 시범 통과 {}/6'.format(ok))
        if ok < 3:
            BY['exam_csat0'].skipped = BY['exam_csat1'].skipped = True
            note('기출(수능) 풀이 시범 통과 {}/6 — 본 생성 건너뜀, 확인 필요'.format(ok))
    if t.name.startswith('exam_csat') and all(BY[n].done for n in ('exam_csat0', 'exam_csat1')):
        say('LANE_DONE exam_csat')
        note('수능 지문 풀이 SFT 생성 끝. data/sft/exam/csat.jsonl')
    if t.name == 'chat':
        n = sum(1 for _ in open(os.path.join(ROOT, 'data/sft/extra_v1/chat.jsonl')))
        say('LANE_DONE chat 통과 {}'.format(n))
    judges = [x for x in TASKS if x.group and x.group != 'chat']
    if t.group and t.group != 'chat' and all(x.done for x in judges):
        say('JUDGE_LANE_DONE')
        note('SFT 정제본 v2 판정 끝(rag·identity·tools2·multi2·search2·system). 결과 data/sft/clean_v2/judged/.')
    if t.name.startswith('J_chat') and all(BY[n].done for n in ('J_chat0', 'J_chat1')):
        note('일반 대화 생성·판정 끝. build_clean_v2.py로 최종 반영 예정.')
    if t.name.startswith('stub_namu') and all(BY[n].done for n in ('stub_namu0', 'stub_namu1')):
        say('STUB_CHAIN_DONE')
        note('토막글 질문 전량(위키+나무위키) 생성 끝. 파일 data/wikisum/stub_ds/sum.jsonl')


def launch(t, key, n):
    os.makedirs(LOGD, exist_ok=True)
    write_slot(t, n)
    env = dict(os.environ, DS_MODEL=MODEL[key], STUB_SLOTS_FILE=t.slots_file)
    args = t.args + (['--workers', '5'] if t.args[0] == STUB[0] else ['--workers', str(t.cap), '--slots-file', t.slots_file])
    log = '/tmp/stub_ds.log' if t.args[0] == STUB[0] else t.log
    if log != t.log:
        t.log = log
    t.proc = subprocess.Popen([PY, '-u'] + args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                              stdout=open(log, 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    t.pid, t.key = t.proc.pid, key
    say('SCHED {} 시작 {} {}칸'.format(t.name, key, n))


def held():
    try:
        return set(json.load(open(HOLDFILE)))
    except (OSError, ValueError):
        return set()


def ready(t):
    return t.name not in held() and not (t.done or t.skipped or alive(t)) and all(BY[n].done for n in t.needs) \
        and not any(BY[n].skipped for n in t.needs)


def plan(running, pending):
    """키별 칸 계획: 예약 → 우선순위 → 남는 칸은 토막글."""
    want = {}
    rem = {}
    for k in CAP:
        fixed = sum(t.fixed for t in running if t.key == k and t.fixed)
        res = sum(n for name, (kk, n) in RESERVE.items() if kk == k and any(
            t.name.startswith(name) and (t.key == k or t.pin == k) for t in running + pending))
        rem[k] = CAP[k] - fixed - res
    order = sorted([t for t in running if not t.fixed] + pending, key=lambda t: (t.prio, t.name))
    for t in order:
        if t.name.startswith('stub'):
            continue
        k = t.key or t.pin or max(CAP, key=lambda kk: rem[kk])
        n = max(0, min(t.cap, rem[k]))
        want[t.name] = (k, n)
        rem[k] -= n
    for t in order:
        if t.name.startswith('stub'):
            k = t.key or t.pin
            rk, rn = RESERVE.get('stub', (None, 0))
            res = rn if rk == k else 0
            want[t.name] = (k, min(t.cap, res + max(0, rem[k])))
            rem[k] -= max(0, want[t.name][1] - res)
    return want


def save():
    json.dump({t.name: {'runs': t.runs, 'done': t.done, 'skipped': t.skipped} for t in TASKS},
              open(STATE, 'w'), ensure_ascii=False, indent=1)


def main():
    os.makedirs(SLOTD, exist_ok=True)
    if os.path.exists(STATE):
        for name, s in json.load(open(STATE)).items():
            if name in BY:
                BY[name].runs, BY[name].done, BY[name].skipped = s['runs'], s['done'], s['skipped']
    read_cap()
    adopt_legacy()
    say('SCHED_START 키1 {}칸 · 키2 {}칸 · 이어받은 작업 {}'.format(
        CAP['k1'], CAP['k2'], ', '.join('{}({})'.format(t.name, t.key) for t in TASKS if t.pid)))
    while True:
        read_cap()
        for t in TASKS:
            if t.name in held() and alive(t):
                os.kill(t.pid, 15)
                say('SCHED {} 멈춤(hold, 이어 하기)'.format(t.name))
                time.sleep(3)
                t.pid, t.proc, t.fixed, t.key, t.slot = None, None, None, None, 0
                continue
            if (t.pid or t.proc) and not alive(t):
                finish(t)
        running = [t for t in TASKS if alive(t)]
        pending = [t for t in TASKS if ready(t)]
        if not running and not pending and not any(not (t.done or t.skipped) for t in TASKS if t.name not in held()):
            say('QUEUE_ALL_DONE2 스케줄러 대기열 끝')
            note('DeepSeek 대기열(판정·일반 대화·토막글) 모두 끝.')
            save()
            return
        want = plan(running, pending)
        live = inflight()
        for k in CAP:
            mine = [t for t in running if t.key == k]
            for t in mine:
                if not t.fixed and want.get(t.name, (k, 0))[1] < t.slot:
                    write_slot(t, want[t.name][1])
            used = lambda: sum(t.fixed or max(t.slot, live.get(t.pid, 0)) for t in mine)
            for t in sorted(mine, key=lambda x: x.prio):
                w = want.get(t.name, (k, 0))[1]
                if not t.fixed and w > t.slot and used() < CAP[k]:
                    write_slot(t, t.slot + min(w - t.slot, CAP[k] - used()))
            for t in sorted(pending, key=lambda x: (x.prio, x.name)):
                kk, w = want.get(t.name, (None, 0))
                if kk == k and w > 0 and used() < CAP[k]:
                    launch(t, k, min(w, CAP[k] - used()))
                    mine.append(t)
        json.dump({'updated': time.strftime('%m-%d %H:%M:%S'),
                   'keys': {k: [{'task': t.name, 'slots': t.fixed or t.slot, 'inflight': live.get(t.pid, 0),
                                 'fixed': bool(t.fixed)} for t in TASKS if alive(t) and t.key == k] for k in CAP},
                   'cap': CAP}, open(STATUS, 'w'), ensure_ascii=False, indent=1)
        save()
        time.sleep(20)


if __name__ == '__main__':
    main()
