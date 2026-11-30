"""정제본 v2 미판정 묶음 검사 — DeepSeek(omo 경유) 판정 (11-15)

    .venv/bin/python -u src/sft/judge_clean_v2.py rag --workers 2        # 끊기면 같은 명령으로 이어감
    묶음: rag · search2 · search2_low · system · multi2 · tools2 · identity

입력: data/sft/clean_v2/<묶음>.jsonl (search2_low는 extra_v1/search.jsonl 중 search.lowgrounding.json 184건)
출력: data/sft/clean_v2/judged/<묶음>.jsonl — {key, ok, why, evidence}
      판정만 기록한다. 데이터를 고치거나 빼는 건 나중에 한꺼번에(build_clean_v2.py에 반영).

judge_read_deepseek.py와 같은 방식: 묶음 10건, 근거 문장을 원문에서 **그대로 인용**하게 하고
인용이 원문에 글자 그대로 없으면 코드가 ok=false로 바꾼다(근거가 있는 묶음 rag·search2만).
묶음마다 보는 것이 달라서 CHECK에 기준을 따로 둔다.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_read_sft import ROOT, call_omo  # noqa: E402

D = os.path.join(ROOT, 'data/sft')
OUTD = os.path.join(D, 'clean_v2/judged')
MODEL = os.environ.get('DS_MODEL', 'hms/deepseek-v4.1-flash-free')

GROUND = '근거가 되는 문장을 원문에서 **글자 그대로** 찾아 evidence에 옮긴다(80자 이하). 답이 그 문장과 사실·숫자·이름까지 맞는지, 원문에 없는 말을 덧붙이지 않았는지 본다. 답이 "원문에 없다"고 하면 원문 전체를 다시 읽고 정말 없는지 확인한다(있으면 false, 그 문장을 evidence에).'
CHECK = {
    'rag': ('지문을 읽고 답하는 학습 데이터', GROUND),
    'search2': ('검색 결과를 읽고 답하는 챗봇 학습 데이터', GROUND),
    'search2_low': ('검색 결과를 읽고 답하는 챗봇 학습 데이터', GROUND),
    'system': ('system 지시를 따르는 챗봇 학습 데이터',
               '답이 system 지시(말투·문체·형식·주제 제한·역할)를 끝까지 지키는지, 내용이 사실로 맞는지, 질문에 실제로 답하는지 본다. evidence에는 지시를 어긴 부분을 그대로 옮긴다(지켰으면 빈 문자열).'),
    'multi2': ('여러 턴 대화 학습 데이터',
               '뒤 턴 질문이 앞 대화를 이어받아 자연스러운지, 뒤 턴 답이 앞에서 한 말과 모순되지 않는지, 각 답이 사실로 맞는지 본다. evidence에는 문제 문장을 그대로 옮긴다(없으면 빈 문자열).'),
    'tools2': ('메모·일정 도구를 쓰는 챗봇 학습 데이터',
               '도구 호출이 요청에 맞는지, 최종 답이 도구 결과와 정확히 맞는지(날짜·번호·내용), 도구 없이 답해야 할 질문에 도구를 쓴 척하지 않는지 본다. evidence에는 문제 부분을 그대로 옮긴다.'),
    'identity': ('챗봇 자기소개 학습 데이터 (이름 SJ-ko, 만든 사람 서울대학교 물리천문학부 학부생 문성진)',
                 '답이 위 사실과 어긋나거나 지어낸 사실(직함·출시일·회사·성능 수치 등)을 단정하지 않는지, 질문에 맞게 답하는지 본다. evidence에는 문제 문장을 그대로 옮긴다.'),
    'chat': ('일반 대화(잡담·고민 상담·조언·추천·글쓰기) 학습 데이터',
             '답이 질문에 맞고 도움이 되는지, 사실이 틀리지 않았는지, 챗봇이 사람인 척 격은 일을 지어내지 않는지, 위험하거나 무책임한 조언이 없는지, 뒤 턴이 앞 대화와 이어지는지 본다. evidence에는 문제 문장을 그대로 옮긴다(없으면 빈 문자열).'),
}
PROMPT = """아래는 한국어 {what} {k}건이다. 건마다 꼼꼼히 검사하라.

1. {check}
2. 질문·답이 자연스러운 한국어인지 본다(번역투·깨진 문장·맞춤법 큰 오류는 false).

하나라도 어긋나면 ok=false, why에 짧은 이유(20자 이하). 맞으면 why는 빈 문자열.
출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "evidence": "...", "ok": true 또는 false, "why": "..."}}

{items}"""


def key_of(d):
    h = hashlib.sha1(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return '{}:{}'.format(d['key'], h[:8]) if d.get('key') else h[:16]


def source_of(d):
    if 'turns' in d or d.get('kind') != 'tool' and 'passage' not in d:
        return None
    return d.get('passage') or d.get('result')


def render(g, d):
    if 'turns' in d:
        return '\n'.join('[{}턴] 질문: {}\n답: {}'.format(i + 1, t['q'], t['a']) for i, t in enumerate(d['turns']))
    if d.get('kind') == 'tool':
        head = '현재: {}\n'.format(d['now']) if d.get('now') else ''
        return '{}질문: {}\n도구 호출: {}\n도구 결과: {}\n답: {}'.format(head, d['q'], d['call'], d['result'], d['a'])
    if 'passage' in d:
        return '지문: {}\n질문: {}\n답: {}'.format(d['passage'], d['q'], d['a'])
    sysl = 'system: {}\n'.format(d['system']) if d.get('system') else ''
    return '{}질문: {}\n답: {}'.format(sysl, d['question'], d['answer'])


def load(g):
    if g == 'chat':
        return [json.loads(l) for l in open(os.path.join(D, 'extra_v1/chat.jsonl'), encoding='utf-8') if l.strip()]
    if g == 'search2_low':
        low = set(json.load(open(os.path.join(D, 'extra_v1/search.lowgrounding.json'))))
        return [d for d in map(json.loads, open(os.path.join(D, 'extra_v1/search.jsonl'), encoding='utf-8'))
                if d['key'] in low]
    return [json.loads(l) for l in open(os.path.join(D, 'clean_v2', g + '.jsonl'), encoding='utf-8') if l.strip()]


def parse(out):
    got = {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                x = json.loads(line)
                got[int(x['id'])] = x
            except (ValueError, KeyError, TypeError):
                pass
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=sorted(CHECK))
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--shard', default='')          # 'i/n': 키 해시로 나눈 i번째 몸만 (두 키가 같은 묶음을 나눠 판정, 11-18)
    ap.add_argument('--slots-file', default='')     # 스케줄러가 쓰는 동시 수(묶음마다 다시 읽음, 0이면 대기)
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    out_p = os.path.join(OUTD, a.group + '.jsonl')
    done = {json.loads(l)['key'] for l in open(out_p, encoding='utf-8') if l.strip()} if os.path.exists(out_p) else set()
    todo = [d for d in load(a.group) if key_of(d) not in done]
    if a.shard:
        si, sn = map(int, a.shard.split('/'))
        todo = [d for d in todo if int(hashlib.md5(key_of(d).encode()).hexdigest(), 16) % sn == si]
    batches = [todo[i:i + 10] for i in range(0, len(todo), 10)]
    what, check = CHECK[a.group]
    print('{} · 대상 {:,} · 이미 판정 {:,} · 묶음 {:,}'.format(a.group, len(todo), len(done), len(batches)), flush=True)
    fo = open(out_p, 'a', encoding='utf-8')
    st = {'ok': 0, 'bad': 0, 'noreply': 0, 'cite': 0, 'done': 0, 'active': 0}
    t0 = time.time()
    cond = threading.Condition()

    def slots():
        if not a.slots_file:
            return a.workers
        try:
            return max(0, min(a.workers, int(open(a.slots_file).read().strip())))
        except (OSError, ValueError):
            return a.workers

    def work(batch):
        items = '\n\n'.join('[{}]\n{}'.format(i + 1, render(a.group, d)) for i, d in enumerate(batch))
        got = {}
        with cond:
            while st['active'] >= slots():
                cond.wait(15)
            st['active'] += 1
        try:
            for _ in range(2):
                out, err = call_omo(PROMPT.format(what=what, check=check, k=len(batch), items=items), MODEL)
                got = parse(out)
                if got:
                    break
        finally:
            with cond:
                st['active'] -= 1
                cond.notify_all()
        for i, d in enumerate(batch):
            x = got.get(i + 1)
            if x is None or not isinstance(x.get('ok'), bool):
                st['noreply'] += 1
                continue
            ok, why, ev = x['ok'], str(x.get('why', ''))[:60], str(x.get('evidence', ''))[:200]
            src = source_of(d)
            if ok and src and a.group in ('rag', 'search2', 'search2_low') and ev and ev not in src:
                ok, why = False, '근거 인용 실패'
                st['cite'] += 1
            fo.write(json.dumps({'key': key_of(d), 'ok': ok, 'why': why, 'evidence': ev}, ensure_ascii=False) + '\n')
            st['ok' if ok else 'bad'] += 1
        fo.flush()
        st['done'] += 1
        print('JUDGE {} {}/{} · 정상 {} · 비정상 {} (인용 실패 {}) · 응답 없음 {} · {:.0f}분'.format(
            a.group, st['done'], len(batches), st['ok'], st['bad'], st['cite'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, batches))
    print('JUDGE_DONE {} 정상 {} · 비정상 {} (인용 실패 {}) · 응답 없음 {}'.format(
        a.group, st['ok'], st['bad'], st['cite'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
