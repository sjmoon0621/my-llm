"""도구 SFT 평가 4종 — 라우팅 · 형식 · 결과 읽기 · 종단.   (notes/24 §5 평가)

    .venv/bin/python harness/src/eval_tools.py --ckpt runs/XX/best.pt [--n-search 100] [--device mps]

데이터: data/sft/tool_eval.jsonl (calc 60 · clock 40 · none 10, 훈련에 없음) + data/sft/rag_eval.jsonl (search, 훈련에 없음)

| 지표 | 무엇을 재나 | 방법 |
|---|---|---|
| 라우팅 | 도구를 부를지·어느 것인지 | <|assistant|> 뒤 첫 토큰이 <|tool|>인지, 이름이 맞는지. none 예시는 안 부르면 정답 |
| 형식 | 호출이 파싱되는가 | <|tool|>name args<|end|> 꼴, 이름 유효, calc면 식이 계산됨 |
| 읽기 | 결과를 답에 옮기는가 | 정답 호출·결과를 **넣어 주고**(teacher forcing) 답만 생성 → 핵심 값 포함 여부 |
| 종단 | 실제로 도구를 돌려 답까지 | 생성 → 파싱 → 실행 → 결과 주입 → 답 생성 → 핵심 값 포함 |

읽기 판정: calc = 결과 숫자 · clock = 정답 문장의 숫자 전부 + 요일 · search = eval_sft.py의 키워드 절반 이상.
이 파일의 auto 루프(run_turn)가 하네스 auto 모드의 참조 구현이다 (harness/TOOL_FORMAT.md).
"""
import argparse
import json
import os
import re
import time

import torch

import _paths                                    # noqa: F401
from gen import LM
from tools import calc, clock, Search

TOOLS = ('calc', 'clock', 'search')


# ── 하네스 auto 루프 (참조 구현)
def parse_call(text):
    """'calc 12*34' → ('calc', '12*34'). 이름이 목록에 없으면 None."""
    name, _, arg = text.strip().partition(' ')
    return (name, arg.strip()) if name in TOOLS else None


def gen_text(lm, ids, n, stop):
    out = []
    for t in lm.generate(ids, n=n, temp=0.0001, top_k=1, rep=1.0, stop=stop):
        out.append(t)
    return out


def run_turn(lm, q, search, n_call=48, n_ans=160):
    """한 턴: 호출 생성 → 실행 → 결과 주입 → 답. (tool, arg, result, answer, raw_call)를 돌려준다.
    gen.generate는 정지 토큰을 내보내지 않는다 — <|end|>에서 멈추면 호출 토큰만 남는다."""
    sp = lm.special
    ids = lm.encode_chat([('user', q)])
    out = gen_text(lm, ids, n_ans, stop={sp['end'], sp['eot'], sp['user']})
    if not out or out[0] != sp['tool']:                       # 도구 없이 바로 답
        return None, None, None, lm.decode([t for t in out if t not in sp.values()]).strip(), None
    call_ids = [t for t in out[1:] if t not in sp.values()]
    raw = lm.decode(call_ids)
    pc = parse_call(raw) if len(call_ids) <= n_call else None  # <|end|> 없이 길게 뻗으면 형식 실패
    if pc is None:
        return '?', raw[:80], None, '', raw[:80]
    name, arg = pc
    if name == 'calc':
        result = calc(arg)
    elif name == 'clock':
        result = clock()
    else:
        hits = search(arg, 1) if search else []
        result = '《{}》 {}'.format(hits[0][0], hits[0][1]) if hits else '(검색 결과 없음)'
    result = result[:400]
    ids2 = ids + [sp['tool']] + call_ids + [sp['end']] + [sp['result']] + lm.tok.encode(result) + [sp['end']]
    n_left = max(16, min(n_ans, lm.block - len(ids2) - 1))
    ans = gen_text(lm, ids2, n_left, {sp['eot'], sp['user'], sp['tool']})
    return name, arg, result, lm.decode([t for t in ans if t not in sp.values()]).strip(), raw


def read_answer(lm, q, call, result, n_ans=160):
    """teacher forcing: 정답 호출·결과를 넣고 답만 생성."""
    sp = lm.special
    ids = (lm.encode_chat([('user', q)]) + [sp['tool']] + lm.tok.encode(call) + [sp['end']]
           + [sp['result']] + lm.tok.encode(result) + [sp['end']])
    n_left = max(16, min(n_ans, lm.block - len(ids) - 1))
    ans = gen_text(lm, ids, n_left, {sp['eot'], sp['user'], sp['tool']})
    return lm.decode([t for t in ans if t not in sp.values()]).strip()


# ── 판정
def nums(s):
    return re.findall(r'\d+', s.replace(',', ''))


def key_ok(tool, gold_a, got, q=''):
    got_n = got.replace(',', '')
    if tool == 'calc':
        return nums(gold_a)[-1] in got_n if nums(gold_a) else False
    if tool == 'clock':
        ks = nums(gold_a) + re.findall(r'[월화수목금토일]요일', gold_a)
        return bool(ks) and all(k in got_n for k in ks)
    keys = [w for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', gold_a) if w not in q]
    return bool(keys) and sum(w in got for w in keys) >= len(keys) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--n-search', type=int, default=100)
    ap.add_argument('--no-e2e', action='store_true', help='종단 평가 생략 (색인 없을 때)')
    ap.add_argument('--show', type=int, default=3, help='도구별 예시 몇 개 출력')
    a = ap.parse_args()
    lm = LM(a.ckpt, a.device)
    assert 'tool' in lm.special, '도구 토큰이 없는 체크포인트'
    rows = [json.loads(l) for l in open(os.environ.get('TOOL_EVAL', os.path.join(_paths.ROOT, 'data/sft/tool_eval.jsonl')), encoding='utf-8')]
    for r in [json.loads(l) for l in open(os.path.join(_paths.ROOT, 'data/sft/rag_eval.jsonl'), encoding='utf-8')][:a.n_search]:
        rows.append(dict(kind='tool', tool='search', q=r['q'], call='search ' + r['q'].strip(),
                         result='《{}》 {}'.format(r['title'], ' '.join(r['passage'].split())), a=r['a'], source='tool-search'))
    search = None
    if not a.no_e2e:
        try:
            search = Search()
        except FileNotFoundError as e:
            print('색인 없음 — search 종단은 건너뜀:', e)
    print(lm.info()); print('평가 {}개'.format(len(rows)))

    stat = {}                                   # tool -> dict(n, route, fmt, read, e2e)
    shown = {}
    t0 = time.time()
    for i, r in enumerate(rows):
        tool = r.get('tool', 'none')
        q = r.get('q') or r.get('question')
        s = stat.setdefault(tool, dict(n=0, route=0, fmt=0, read=0, e2e=0, e2e_n=0))
        s['n'] += 1
        name, arg, result, ans, raw = run_turn(lm, q, search)
        if tool == 'none':
            s['route'] += name is None
            continue
        s['route'] += name == tool
        s['fmt'] += name == tool and (tool != 'calc' or not str(result).startswith('계산 불가'))
        got = read_answer(lm, q, r['call'], r['result'])
        s['read'] += key_ok(tool, r['a'], got, q)
        if name == tool and result is not None and not (tool == 'search' and search is None):
            s['e2e_n'] += 1
            if tool == 'clock':
                s['e2e'] += any(k in ans.replace(',', '') for k in nums(result)[2:3] + nums(result)[3:4])   # 일 또는 시
            elif tool == 'calc':
                s['e2e'] += result.replace(',', '') in ans.replace(',', '')
            else:
                s['e2e'] += key_ok('search', r['a'], ans, q)
        if shown.get(tool, 0) < a.show:
            shown[tool] = shown.get(tool, 0) + 1
            print('\n[{}] {}\n  호출: {!r} → {}\n  종단: {!r}\n  읽기: {!r}\n  정답: {!r}'.format(
                tool, q, raw, (result or '')[:60], ans[:100], got[:100], r['a'][:100]))
        if (i + 1) % 50 == 0:
            print('  {}/{} · {:.1f}분'.format(i + 1, len(rows), (time.time() - t0) / 60), flush=True)

    print('\n{:<8} {:>4} {:>8} {:>8} {:>8} {:>10}'.format('도구', 'n', '라우팅', '형식', '읽기', '종단'))
    for tool, s in stat.items():
        pct = lambda k, d: '{:6.1f}%'.format(s[k] / d * 100) if d else '     -'
        print('{:<8} {:>4} {:>8} {:>8} {:>8} {:>10}'.format(
            tool, s['n'], pct('route', s['n']), pct('fmt', s['n']) if tool != 'none' else '-',
            pct('read', s['n']) if tool != 'none' else '-',
            (pct('e2e', s['e2e_n']) + ' ({})'.format(s['e2e_n'])) if tool != 'none' else '-'))
    tot_n = sum(s['n'] for s in stat.values()); tot_r = sum(s['route'] for s in stat.values())
    print('라우팅 전체 {:.1f}% ({}/{}) · {:.1f}분'.format(tot_r / tot_n * 100, tot_r, tot_n, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
