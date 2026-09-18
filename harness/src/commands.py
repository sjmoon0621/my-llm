"""`/` 명령 — CLI와 웹 UI가 같은 코드를 쓴다.

`/`로 시작하는 줄은 모델에 보내지 않고 하네스 상태를 바꾼다 (로컬 명령). 프롬프트 확장형은 없다 —
소형 모델일수록 제어는 하네스가 갖는 게 맞다.
"""
import glob
import os

import _paths                                    # noqa: F401
from gen import LM

# (이름, 인자, 설명) — 웹 UI의 `/` 팝업과 /help가 같이 쓴다
COMMANDS = [
    ('help', '', '명령 목록'),
    ('clear', '', '대화 이력 비우기'),
    ('tools', '[calc|clock|search on|off]', '도구 상태 보기 · 켜기/끄기'),
    ('rag', '<문턱>', 'search가 지문을 붙이는 BM25 최소 점수'),
    ('k', '<n>', 'search 지문 개수'),
    ('hist', '<n>', '모델에 넣는 이전 턴 수 (run24는 0 권장)'),
    ('ctx', '', '마지막 턴의 문맥 사용량 · 실제 프롬프트'),
    ('temp', '<t>', '샘플링 온도'),
    ('n', '<n>', '최대 생성 토큰'),
    ('rep', '<r>', '반복 페널티 (생성 토큰만)'),
    ('models', '', '체크포인트 목록'),
    ('model', '<ckpt>', '체크포인트 교체'),
    ('quit', '', '종료 (CLI)'),
]

HELP = """/help              이 도움말
/clear             대화 이력 비우기
/tools             도구 상태 · /tools calc off · /tools search on
/rag <문턱>        search가 지문을 붙이는 BM25 최소 점수 (현재 {rag_min})
/k <n>             search 지문 개수 (현재 {rag_k})
/hist <n>          모델에 넣는 이전 턴 수 (현재 {keep_turns}; run24는 단일 턴 학습이라 0 권장)
/ctx               마지막 턴의 문맥 사용량과 실제로 모델에 들어간 user 턴
/temp <t> /n <n> /rep <r>   샘플링 (현재 temp {temp} · n {n} · rep {rep})
/model <ckpt>      체크포인트 교체 (/models 로 목록)
/quit"""


def state(sess, lm):
    return dict(model=lm.info(), ckpt=lm.ckpt, mode=sess.mode, commands=COMMANDS,
                tools=dict(sess.tools), rag_min=sess.rag_min, rag_k=sess.rag_k,
                keep_turns=sess.keep_turns, block=lm.block, **sess.gen)


def models():
    """models_dir 안의 체크포인트: <run>/best.pt(SFT 폴더만) 또는 바로 아래 *.pt. 웹 UI의 모델 선택용."""
    d = _paths.config()['models_dir']
    out = [p for p in sorted(glob.glob(os.path.join(d, '*/best.pt'))) if 'sft' in os.path.basename(os.path.dirname(p))]
    out += sorted(glob.glob(os.path.join(d, '*.pt')))
    return out


def ctx(sess, lm):
    L = sess.last
    if not L:
        return '아직 턴이 없다'
    head = '프롬프트 {}토큰 + 생성 {}토큰 / 문맥 {} · 이력 {}턴 · 도구 {}'.format(
        L['prompt_tokens'], L['gen_tokens'], lm.block, L['turns_used'], L['tool'])
    return head + '\n── 모델에 들어간 user 턴 ──\n' + L['user_turn']


def apply(line, sess, lm):
    """(lm, 메시지). lm은 /model로 바뀔 수 있다. /quit은 EOFError."""
    cmd, *args = line[1:].split()
    g = sess.gen
    if cmd == 'help':
        return lm, HELP.format(**state(sess, lm))
    if cmd == 'clear':
        sess.clear(); return lm, '이력 비움'
    if cmd == 'tools':
        if len(args) == 2 and args[0] in sess.tools:
            sess.tools[args[0]] = args[1] == 'on'
        return lm, ' · '.join('{} {}'.format(k, 'on' if v else 'off') for k, v in sess.tools.items()) \
            + '  (모드 {})'.format(sess.mode)
    if cmd == 'rag' and args:
        sess.rag_min = float(args[0]); return lm, 'rag 문턱 {}'.format(sess.rag_min)
    if cmd == 'k' and args:
        sess.rag_k = max(1, int(args[0])); return lm, '지문 {}개'.format(sess.rag_k)
    if cmd == 'hist' and args:
        sess.keep_turns = max(0, int(args[0])); return lm, '이력 {}턴'.format(sess.keep_turns)
    if cmd in ('temp', 'n', 'rep') and args:
        g[cmd] = (int if cmd == 'n' else float)(args[0]); return lm, str(g)
    if cmd == 'ctx':
        return lm, ctx(sess, lm)
    if cmd == 'models':
        return lm, '\n'.join(models())
    if cmd == 'model' and args:
        p = args[0] if os.path.isabs(args[0]) else os.path.join(_paths.ROOT, args[0])
        if not os.path.exists(p):
            return lm, '없음: {}'.format(p)
        lm = LM(p, lm.dev); sess.lm = lm
        sess.mode = 'auto' if 'tool' in lm.special else 'forced'
        return lm, lm.info()
    if cmd in ('quit', 'exit', 'q'):
        raise EOFError
    return lm, '? /help'
