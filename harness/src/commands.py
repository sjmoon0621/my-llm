"""`/` 명령 — CLI와 웹 UI가 같은 코드를 쓴다.

`/`로 시작하는 줄은 모델에 보내지 않고 하네스 상태를 바꾼다 (로컬 명령). 프롬프트 확장형은 없다 —
소형 모델일수록 제어는 하네스가 갖는 게 맞다.
"""
import glob
import math
import os

import _paths                                    # noqa: F401
from gen import LM

# (이름, 인자, 설명) — CLI와 직접 입력에서 지원하는 기존 명령
COMMANDS = [
    ('help', '', '명령 목록'),
    ('clear', '', '현재 대화 내용 지우기'),
    ('tools', '[calc|clock|search|memo|schedule on|off]', '도구 허용 설정 (호출은 자동 — 명령으로 부르지 않는다)'),
    ('rag', '<문턱>', 'search가 지문을 붙이는 BM25 최소 점수'),
    ('k', '<n>', 'search 지문 개수'),
    ('hist', '<n>', '모델에 넣는 이전 턴 수 (run24는 0 권장)'),
    ('ctx', '', '마지막 턴의 문맥 사용량 · 실제 프롬프트'),
    ('temp', '<t>', '샘플링 온도'),
    ('n', '<n>', '최대 생성 토큰'),
    ('rep', '<r>', '반복 페널티 (생성 토큰만)'),
    ('model', '<ckpt>', '체크포인트 교체'),
    ('models', '', '체크포인트 목록'),
    ('quit', '', '종료 (CLI)'),
]

# 웹의 기본 palette는 대화 작업에 집중한다. 수치·도구 명령은 CLI와 직접 입력에서 계속 지원한다.
PALETTE_COMMANDS = [
    ('help', '', '명령 목록'), ('new', '', '새 대화 시작'), ('resume', '', '저장된 대화 열기'),
    ('rename', '', '현재 대화 이름 변경'), ('export', '', '현재 대화 Markdown 내보내기'),
    ('context', '', '마지막 실제 프롬프트와 토큰 정보'), ('model', '', '모델 선택'),
    ('clear', '', '현재 대화 내용 지우기'),
]

HELP = """/help              이 도움말
/clear             현재 대화 내용 지우기
/tools             도구 허용 설정 · /tools calc off (호출 자체는 자동)
/rag <문턱>        search가 지문을 붙이는 BM25 최소 점수 (현재 {rag_min})
/k <n>             search 지문 개수 (현재 {rag_k})
/hist <n>          모델에 넣는 이전 턴 수 (현재 {keep_turns}; run24는 단일 턴 학습이라 0 권장)
/ctx               마지막 턴의 문맥 사용량과 실제로 모델에 들어간 user 턴
/temp <t> /n <n> /rep <r>   샘플링 (현재 temp {temp} · n {n} · rep {rep})
/model <ckpt>      체크포인트 교체 (/models 로 목록)
/quit"""


def state(sess, lm, models_dir=None):
    return dict(ready=True, model=lm.info(), ckpt=lm.ckpt, mode=sess.mode, commands=COMMANDS,
                models=models(models_dir),
                tools=dict(sess.tools), rag_min=sess.rag_min, rag_k=sess.rag_k,
                keep_turns=sess.keep_turns, block=lm.block, **sess.gen)


def _ggufs(pattern):
    """메타 파일이 있는 GGUF만 (없으면 하네스가 토크나이저를 모른다)."""
    return [p for p in glob.glob(pattern) if os.path.exists(os.path.splitext(p)[0] + '.meta.json')]


def models(models_dir=None):
    """models_dir 안의 체크포인트. 개발 runs에서만 기존 SFT 폴더 필터를 유지한다."""
    d = models_dir or _paths.config()['models_dir']
    nested = sorted(glob.glob(os.path.join(d, '*/best.pt')) + _ggufs(os.path.join(d, '*/*.gguf')))
    dev_runs = not _paths.FROZEN and os.path.realpath(d) == os.path.realpath(os.path.join(_paths.ROOT, 'runs'))
    out = [p for p in nested if not dev_runs or 'sft' in os.path.basename(os.path.dirname(p)).lower()]
    out += sorted(glob.glob(os.path.join(d, '*.pt')) + _ggufs(os.path.join(d, '*.gguf')))
    return out


def ctx(sess, lm, conversation_id=None):
    L = sess.last_for(conversation_id)
    if not L:
        return '아직 턴이 없다'
    block, ckpt = L.get('block', lm.block), L.get('ckpt', getattr(lm, 'ckpt', ''))
    head = '프롬프트 {}토큰 + 생성 {}토큰 / 문맥 {} · 이력 {}턴 · 도구 {}'.format(
        L['prompt_tokens'], L['gen_tokens'], block, L['turns_used'], L['tool'] or '없음')
    if ckpt:
        head += '\n체크포인트 ' + str(ckpt)
    decision = L.get('decision')
    if isinstance(decision, dict):
        flags = [name for name in ('fallback', 'abstained') if decision.get(name)]
        head += '\n분류 {} → {}{}'.format(
            decision.get('backend') or 'unknown', decision.get('label') or 'unknown',
            (' · ' + ', '.join(flags)) if flags else '')
        if decision.get('reason'):
            head += '\n분류 근거 ' + str(decision['reason'])
    if L.get('prompt_display'):
        shown = L['prompt_display']
    else:
        prompt_turns = L.get('prompt_turns') or [('user', L['user_turn'])]
        shown = '\n\n'.join('[{}]\n{}'.format('사용자' if role == 'user' else '어시스턴트', text)
                             for role, text in prompt_turns)
    return head + '\n── 마지막 요청의 실제 입력 ──\n' + shown


def _finite(value, name, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError('{}는 숫자여야 한다'.format(name))
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError('{}는 {}~{}여야 한다'.format(name, low, high))
    return number


def _integer(value, name, low, high):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError('{}는 정수여야 한다'.format(name))
    if str(number) != str(value).strip() or not low <= number <= high:
        raise ValueError('{}는 {}~{}의 정수여야 한다'.format(name, low, high))
    return number


def apply(line, sess, lm, conversation_id=None):
    """(lm, 메시지). lm은 /model로 바뀔 수 있다. /quit은 EOFError."""
    if not isinstance(line, str) or not line.startswith('/'):
        raise ValueError('명령은 /로 시작해야 한다')
    raw = line[1:].strip()
    if not raw:
        return lm, '? /help'
    cmd, _, argstr = raw.partition(' ')
    argstr = argstr.strip()
    args = argstr.split()
    g = sess.gen
    if cmd in ('help', 'clear', 'ctx', 'models', 'quit', 'exit', 'q') and args:
        raise ValueError('/{}에는 인자가 없다'.format(cmd))
    if cmd == 'help':
        return lm, HELP.format(**state(sess, lm))
    if cmd == 'clear':
        sess.clear(conversation_id); return lm, '이력 비움'
    if cmd == 'tools':
        if args:
            if len(args) != 2 or args[0] not in sess.tools or args[1] not in ('on', 'off'):
                raise ValueError('사용법: /tools calc|clock|search|memo|schedule on|off')
            sess.tools[args[0]] = args[1] == 'on'
        return lm, ' · '.join('{} {}'.format(k, 'on' if v else 'off') for k, v in sess.tools.items()) \
            + '  (모드 {})'.format(sess.mode)
    if cmd == 'rag' and args:
        if len(args) != 1: raise ValueError('사용법: /rag <문턱>')
        sess.rag_min = _finite(args[0], 'rag 문턱', 0, 1000000); return lm, 'rag 문턱 {}'.format(sess.rag_min)
    if cmd == 'k' and args:
        if len(args) != 1: raise ValueError('사용법: /k <n>')
        sess.rag_k = _integer(args[0], '지문 개수', 1, 5); return lm, '지문 {}개'.format(sess.rag_k)
    if cmd == 'hist' and args:
        if len(args) != 1: raise ValueError('사용법: /hist <n>')
        sess.keep_turns = _integer(args[0], '이력 턴 수', 0, 100); return lm, '이력 {}턴'.format(sess.keep_turns)
    if cmd in ('temp', 'n', 'rep') and args:
        if len(args) != 1: raise ValueError('사용법: /{} <값>'.format(cmd))
        if cmd == 'n':
            g[cmd] = _integer(args[0], '생성 토큰', 1, lm.block - 2)
        elif cmd == 'temp':
            g[cmd] = _finite(args[0], 'temperature', 0.05, 5.0)
        else:
            g[cmd] = _finite(args[0], '반복 페널티', 1.0, 5.0)
        return lm, str(g)
    if cmd in ('rag', 'k', 'hist', 'temp', 'n', 'rep'):
        raise ValueError('/{} 값이 필요하다'.format(cmd))
    if cmd == 'ctx':
        return lm, ctx(sess, lm, conversation_id)
    if cmd == 'models':
        return lm, '\n'.join(models())
    if cmd == 'model' and argstr:
        p = os.path.expanduser(argstr)
        p = p if os.path.isabs(p) else os.path.join(_paths.ROOT, p)
        if not os.path.exists(p):
            return lm, '없음: {}'.format(p)
        lm = LM(p, lm.dev); sess.lm = lm
        sess.mode = getattr(lm, 'tool_mode', None) or 'legacy'
        sess.gen['n'] = min(sess.gen['n'], lm.block - 2)
        sess._last.clear()
        return lm, lm.info()
    if cmd == 'model':
        raise ValueError('/model 경로가 필요하다')
    if cmd in ('quit', 'exit', 'q'):
        raise EOFError
    return lm, '? /help'
