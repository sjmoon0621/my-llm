"""SFT 정제본 v2 묶기 (11-15). 원천을 덮어쓰지 않고 data/sft/clean_v2/ 에 새로 쓴다.

실행:  .venv/bin/python src/sft/build_clean_v2.py

| 묶음      | 원천                                                         | 처리                                                        |
|-----------|--------------------------------------------------------------|-------------------------------------------------------------|
| pairs     | clean_v1/sft_pairs (Gemini 판정·luna 수정 끝)                | code_check의 링크·한글 비율·반복 줄 제외                    |
| facts     | clean_v1/facts_train                                         | 그대로                                                      |
| multiturn | clean_v1/multiturn + audit/followup_fixed(keep·rewrite)      | 링크 줄 제외, 자리표시(<NAME> 등) 남은 대화 제외            |
| tool      | tool_sft + audit/tool_sft_fixed                              | rewrite는 답 교체, drop·미수정 flagged 제외                 |
| read      | read_sft_v6 + read_sft_v6_redo                               | DeepSeek 판정 비정상(ds_judged ok=false) 제외               |
| rag       | rag_sft                                                      | 미판정 — 그대로 (판정 대상)                                 |
| arith     | arith_sft                                                    | 중복만 제거                                                 |
| identity  | extra_v1/identity_sjko                                       | 옛 identity_pairs(117 고유를 최대 8번 반복)는 넣지 않음     |
| search2   | extra_v1/search                                              | search.lowgrounding.json(근거 겹침 낮음) 제외 — 판정 대상   |
| tools2    | extra_v1/tools (+ sched_fix 있으면)                          | tools.badrange.json·tools.askdelete.json 제외               |
| system    | extra_v1/system                                              | 그대로 (아직 생성 중이면 그 시점 스냅샷)                    |
| multi2    | extra_v1/multi                                               | 그대로                                                      |
| search_c  | extra_v1/search_c (압축 지문 읽기, 11-16)                      | 그대로 (생성 때 지문 밖·정답 빠짐 코드 검사를 거침)          |
| solve     | extra_v1/solve (짧은 풀이, 11-16)                              | 그대로                                                      |

모든 묶음 공통: 자리표시 제외, 답에 링크(http·www) 있으면 제외, 묶음 사이까지 정확 중복 제거.
DeepSeek 판정(judge_clean_v2.py → clean_v2/judged/<묶음>.jsonl)이 있으면 ok=false 행을 빼고,
search2_low 중 ok=true는 search2로 되돌린다. 판정이 일부만 끝났으면 판정된 행만 반영(report의 '판정됨').
train_sft.py가 읽는 세 형식(question/answer · turns · kind=tool)을 그대로 유지한다. system 필드는 남겨 두지만
train_sft.py는 아직 읽지 않는다(지원 추가 전에는 질문·답만 학습됨).
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_clean_v2 import key_of  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
S = os.path.join(ROOT, 'data/sft')
OUT = os.path.join(S, 'clean_v2')
PH = re.compile(r'<(NAME|PERSON|ADDR|PHONE|EMAIL|URL|NUM|ORG|LOC)[^>]{0,10}>')
LINK = re.compile(r'https?://|www\.', re.I)


def rows(f):
    p = os.path.join(S, f)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def keys(f):
    p = os.path.join(S, f)
    return set(json.load(open(p, encoding='utf-8'))) if os.path.exists(p) else set()


def answer_text(d):
    if 'turns' in d:
        return ' '.join(t['a'] for t in d['turns'])
    return d.get('a') or d.get('answer') or ''


def all_text(d):
    if 'turns' in d:
        return ' '.join(t['q'] + ' ' + t['a'] for t in d['turns'])
    return ' '.join(str(d.get(k, '')) for k in ('system', 'question', 'answer', 'q', 'call', 'result', 'a'))


def sig(d):
    if 'turns' in d:
        return tuple((t['q'].strip(), t['a'].strip()) for t in d['turns'])
    if d.get('kind') == 'tool':
        return (d.get('system', ''), d['q'].strip(), d['call'], d['a'].strip())
    return (d.get('system', ''), d['question'].strip(), d['answer'].strip())


def code_check_lines():
    bad = collections.defaultdict(set)
    for d in rows('audit/code_check.jsonl'):
        if d['reason'].startswith('정체성'):        # 대부분 오탐 (11-14 점검)
            continue
        if d['reason'].startswith('중복'):          # 중복은 아래에서 통째로 처리
            continue
        bad[d['file']].add(d['line'])
    return bad


def main():
    os.makedirs(OUT, exist_ok=True)
    cc = code_check_lines()
    groups, why = {}, collections.defaultdict(collections.Counter)

    def drop(g, r):
        why[g][r] += 1

    groups['pairs'] = [d for i, d in enumerate(rows('clean_v1/sft_pairs.jsonl'))
                       if i not in cc['clean_v1/sft_pairs.jsonl'] or drop('pairs', 'code_check')]
    groups['facts'] = rows('clean_v1/facts_train.jsonl')
    mt = [d for i, d in enumerate(rows('clean_v1/multiturn.jsonl'))
          if i not in cc['clean_v1/multiturn.jsonl'] or drop('multiturn', 'code_check')]
    for d in rows('audit/followup_fixed.jsonl'):
        if d['verdict'] == 'drop':
            drop('multiturn', 'followup 수정 drop')
            continue
        mt.append({'kind': 'followup', 'source': 'followup-fixed', 'turns': d['turns']})
    groups['multiturn'] = mt

    fixed = {d['line']: d for d in rows('audit/tool_sft_fixed.jsonl')}
    flagged = {d['line'] for d in rows('audit/tool_sft.flagged.jsonl')}
    tool = []
    for i, d in enumerate(rows('tool_sft.jsonl')):
        if i in cc['tool_sft.jsonl']:
            drop('tool', 'code_check')
            continue
        if i in fixed:
            v = fixed[i]['verdict']
            if v == 'drop':
                drop('tool', 'luna drop')
                continue
            if v == 'rewrite':
                d = dict(d, a=fixed[i]['answer'], fixed='luna')
        elif i in flagged:
            drop('tool', '비정상인데 수정 응답 없음')
            continue
        tool.append(d)
    groups['tool'] = tool

    bad_read = {d['key'] for d in rows('read_sft_v6.ds_judged.jsonl') if not d['ok']}
    rd = []
    for f in ('read_sft_v6.jsonl', 'read_sft_v6_redo.jsonl'):
        for i, d in enumerate(rows(f)):
            if d['key'] in bad_read:
                drop('read', 'DeepSeek 비정상')
            elif i in cc[f]:
                drop('read', 'code_check')
            else:
                rd.append(d)
    groups['read'] = rd

    groups['rag'] = rows('rag_sft.jsonl')
    groups['arith'] = rows('arith_sft.jsonl')
    groups['identity'] = rows('extra_v1/identity_sjko.jsonl')

    low = keys('extra_v1/search.lowgrounding.json')
    low_ok = {j['key'] for j in rows('clean_v2/judged/search2_low.jsonl') if j['ok']}
    groups['search2'] = [d for d in rows('extra_v1/search.jsonl')
                         if d['key'] not in low or key_of(d) in low_ok or drop('search2', '근거 겹침 낮음(판정 비정상·대기)')]
    excl = keys('extra_v1/tools.badrange.json') | keys('extra_v1/tools.askdelete.json')
    groups['tools2'] = [d for d in rows('extra_v1/tools.jsonl') + rows('extra_v1/sched_fix.jsonl')
                        if d['key'] not in excl or drop('tools2', '규격 위반(일정 범위·지우기)')]
    groups['system'] = rows('extra_v1/system.jsonl')
    groups['multi2'] = rows('extra_v1/multi.jsonl')
    groups['search_c'] = rows('extra_v1/search_c.jsonl')
    groups['solve'] = rows('extra_v1/solve.jsonl')
    groups['chat'] = rows('extra_v1/chat.jsonl')      # 11-16 일반 대화 1.5만(판정 반영)

    seen, report = set(), {}
    for g, rs in groups.items():
        judged = {j['key']: j['ok'] for j in rows('clean_v2/judged/{}.jsonl'.format(g))}
        kept = []
        for d in rs:
            if judged.get(key_of(d)) is False:
                drop(g, 'DeepSeek 비정상')
            elif PH.search(all_text(d)):
                drop(g, '자리표시')
            elif LINK.search(answer_text(d)):
                drop(g, '링크')
            elif sig(d) in seen:
                drop(g, '중복')
            else:
                seen.add(sig(d))
                kept.append(d)
        with open(os.path.join(OUT, g + '.jsonl'), 'w', encoding='utf-8') as fo:
            for d in kept:
                fo.write(json.dumps(d, ensure_ascii=False) + '\n')
        report[g] = {'들어감': len(rs) + sum(v for k, v in why[g].items() if k not in ('자리표시', '링크', '중복', 'DeepSeek 비정상')),
                     '남음': len(kept), '빠짐': dict(why[g]), '판정됨': len(judged)}
        print('{:10s} 남음 {:>6,} · 빠짐 {}'.format(g, len(kept), dict(why[g])))
    report['합계'] = sum(v['남음'] for v in report.values())
    report['미판정'] = ['rag', 'tools2', 'system', 'multi2', 'identity', 'search2', 'search_c', 'solve']
    json.dump(report, open(os.path.join(OUT, 'report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('합계', report['합계'])


if __name__ == '__main__':
    main()
