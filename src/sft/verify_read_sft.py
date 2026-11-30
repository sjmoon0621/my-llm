"""지문 읽기 SFT 판정 (Gemini, notes/37) — make_read_sft.py 출력 → 정상/비정상만

    .venv/bin/python -u src/sft/verify_read_sft.py                     # data/sft/read_sft_v6.jsonl 전부 (이어 하기 가능)
    .venv/bin/python -u src/sft/verify_read_sft.py --tag lowtest       # 출력 파일 이름에 꼬리표 (설정 비교용)

출력: data/sft/read_sft_v6.verified.jsonl  (정상 판정. 원문 그대로)
      data/sft/read_sft_v6.flagged.jsonl   (비정상 판정. 고치거나 뺄지는 나중에 한꺼번에 — 11-10 주인님 결정)
      /tmp/read_verify_usage.jsonl          (호출마다 agy usage — 건당 토큰 실측)

역할 분담: 생성은 opencode(deepseek·glm), 판정은 Gemini(agy CLI, 학생 요금제).
토큰 절약(11-10): 출력은 {"id","ok"}만, 40건씩 묶음, flash-medium.
  시범 341건 비교: 이전(윤문 포함) 비정상 29건 중 low는 8건, medium은 17건을 잡음.
  건당 토큰 low 644 · medium 1,032. low는 너무 관대해서 medium.
agy는 호출마다 고정 입력 ~9천 토큰이 붙는다 — 묶음이 클수록 건당 몫이 준다.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_read_sft import ROOT, parse  # noqa: E402

SRC = os.path.join(ROOT, 'data/sft/read_sft_v6.jsonl')
USAGE = '/tmp/read_verify_usage.jsonl'

PROMPT = """아래는 한국어 지문 읽기 학습 데이터 {k}건이다. 건마다 정상인지 비정상인지만 판정하라.

비정상:
- 종류 A: 답이 지문으로 완전히 뒷받침되지 않음 · 질문에 맞는 답이 아님 · 지문만으로 답이 하나로 정해지지 않음
- 종류 N: 질문의 답이 사실은 지문에 있음
- 공통: 질문이나 답의 문장이 깨지거나 뜻이 통하지 않음

출력은 JSONL {k}줄만. 설명·코드블록 금지. 각 줄: {{"id": 번호, "ok": true 또는 false}}

{items}"""


AGY_CWD = '/tmp/agy_empty'                                   # agy는 실행 위치를 작업 공간으로 훑는다 — 저장소 밖 빈 폴더에서


NO_TOOLS = '도구·명령·파일을 쓰지 말고, 아래 글만 읽고 바로 답하라.\n\n'   # agy가 명령 실행을 시도하다 권한 거부되면 빈 응답 + 토큰만 소모 (11-10)


def call(prompt, model, effort):
    os.makedirs(AGY_CWD, exist_ok=True)
    prompt = NO_TOOLS + prompt
    for _ in range(2):
        try:
            r = subprocess.run(['agy', '-p', prompt, '--model', model, '--effort', effort, '--output-format', 'json'],
                               capture_output=True, text=True, timeout=600, cwd=AGY_CWD)
            d = json.loads(r.stdout)
            if d.get('response'):
                return d['response'], d.get('usage', {})
        except (subprocess.TimeoutExpired, ValueError):
            pass
    return '', {}


SKIP_FLAG = os.path.join(ROOT, '.dori/skip_gemini')   # 있으면 판정을 건너뛴다 — Gemini 주간 한도 아끼기 (11-13 주인님)


def main():
    if os.path.exists(SKIP_FLAG) and '--force' not in sys.argv:
        print('VERIFY_SKIP .dori/skip_gemini 있음 — 판정 안 하고 쌓아 둠', flush=True)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--batch', type=int, default=40)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--model', default='gemini-3.8-flash-medium')
    ap.add_argument('--effort', default='medium')
    ap.add_argument('--force', action='store_true', help='skip_gemini 표시가 있어도 판정')
    ap.add_argument('--tag', default='', help='출력 파일 꼬리표 (비교 시험용, 본 파일을 건드리지 않는다)')
    a = ap.parse_args()
    suffix = ('.' + a.tag) if a.tag else ''
    out_path = a.src.replace('.jsonl', '.verified{}.jsonl'.format(suffix))
    flag_path = a.src.replace('.jsonl', '.flagged{}.jsonl'.format(suffix))
    seen_paths = [out_path, flag_path] + ([] if a.tag else [a.src.replace('.jsonl', '.dropped.jsonl')])

    seen = set()
    for path in seen_paths:
        if os.path.exists(path):
            seen |= {json.loads(l)['key'] for l in open(path, encoding='utf-8') if l.strip()}
    rows = [json.loads(l) for l in open(a.src, encoding='utf-8') if l.strip()]
    todo = [r for r in rows if r['key'] not in seen]
    print('대상 {:,} · 이미 처리 {:,} · {} {}'.format(len(todo), len(seen), a.model, a.effort), flush=True)
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    fo, ff, fu = open(out_path, 'a', encoding='utf-8'), open(flag_path, 'a', encoding='utf-8'), open(USAGE, 'a')
    st = {'ok': 0, 'flag': 0, 'noreply': 0}
    t0 = time.time()

    def work(batch):
        items = '\n\n'.join('[{} · 종류 {}]\n지문: {}\n질문: {}\nspan: {}\n답: {}'.format(
            i + 1, r['kind'], r['passage'], r['q0'] if 'q0' in r else r['q'], r['span'], r['a0'] if 'a0' in r else r['a'])
            for i, r in enumerate(batch))
        got = {}
        for _ in range(2):
            out, usage = call(PROMPT.format(k=len(batch), items=items), a.model, a.effort)
            fu.write(json.dumps({'n': len(batch), 'tag': a.tag, 'model': a.model, **usage}) + '\n'); fu.flush()
            got = {g.get('id'): g for g in parse(out) if isinstance(g, dict)}
            if got:
                break
        for i, r in enumerate(batch):
            g = got.get(i + 1)
            if g is None or not isinstance(g.get('ok'), bool):
                st['noreply'] += 1            # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            rec = {**r, 'verifier': a.model}
            if g['ok']:
                fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); st['ok'] += 1
            else:
                ff.write(json.dumps(rec, ensure_ascii=False) + '\n'); st['flag'] += 1
        fo.flush(); ff.flush()
        print('VERIFY 정상 {} · 비정상 {} · 응답 없음 {} · {:.1f}분'.format(
            st['ok'], st['flag'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, batches))
    print('VERIFY_DONE 정상 {} · 비정상 {} · 응답 없음 {}'.format(st['ok'], st['flag'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
