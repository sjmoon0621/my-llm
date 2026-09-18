"""하네스 CLI — 터미널 대화.   (하네스 앱 1단계: CLI → 로컬 웹 UI → dmg)

    .venv/bin/python harness/src/cli.py                                  # run24 (22M RAG SFT)
    .venv/bin/python harness/src/cli.py --ckpt runs/XX/best.pt --device mps

`/`로 시작하는 줄은 모델에 보내지 않고 하네스가 처리한다. /help
"""
import argparse
import os
import sys

import _paths                                    # noqa: F401
from gen import LM
from loop import Session
from tools import Search

DEFAULT_CKPT = os.path.join(_paths.ROOT, 'runs/24_260913_sft-rag_22M/best.pt')
DIM, RST, BOLD = '\033[2m', '\033[0m', '\033[1m'


def show_tool(name, arg, result):
    if name is None:
        return
    if name == 'search':
        t, x, s = result[0]
        print(DIM + '  ⚙ search {:.1f} 《{}》 {}…'.format(s, t, x[:60].replace('\n', ' ')) + RST)
    else:
        print(DIM + '  ⚙ {} {} → {}'.format(name, arg, result) + RST)


def stream(sess, msg, lm):
    """토큰을 흘려 찍는다. 바이트 폴백 토큰이 반쯤 온 상태를 찍지 않도록 3토큰 뒤에서 따라간다."""
    out, printed = [], ''
    sys.stdout.write(BOLD + '  ' + RST)
    for ev in sess.step(msg):
        if ev[0] == 'tool':
            show_tool(*ev[1:]); sys.stdout.write('  ')
        elif ev[0] == 'token':
            out.append(ev[1])
            text = lm.decode(out[:-3]) if len(out) > 3 else ''
            if len(text) > len(printed):
                sys.stdout.write(text[len(printed):]); sys.stdout.flush(); printed = text
        elif ev[0] == 'done':
            _, text, n, sec = ev
            full = lm.decode(out)
            sys.stdout.write(full[len(printed):].rstrip() + '\n')
            print(DIM + '  ({}토큰 · {:.1f}s · {:.0f} tok/s · 프롬프트 {}토큰)'.format(
                n, sec, n / max(1e-6, sec), sess.last['prompt_tokens']) + RST)


HELP = """  /help              이 도움말
  /clear             대화 이력 비우기
  /tools             도구 상태 · /tools calc off · /tools search on
  /rag <문턱>        search가 지문을 붙이는 BM25 최소 점수 (현재 {rag})
  /k <n>             search 지문 개수 (현재 {k})
  /hist <n>          모델에 넣는 이전 턴 수 (현재 {hist}; run24는 단일 턴 학습이라 0 권장)
  /ctx               마지막 턴의 문맥 사용량과 실제로 모델에 들어간 user 턴
  /temp <t> /n <n> /rep <r>   샘플링 (현재 temp {temp} · n {n} · rep {rep})
  /model <ckpt>      체크포인트 교체
  /quit"""


def command(line, sess, lm):
    cmd, *args = line[1:].split()
    g = sess.gen
    if cmd == 'help':
        print(HELP.format(rag=sess.rag_min, k=sess.rag_k, hist=sess.keep_turns, **g))
    elif cmd == 'clear':
        sess.clear(); print('  이력 비움')
    elif cmd == 'tools':
        if len(args) == 2 and args[0] in sess.tools:
            sess.tools[args[0]] = args[1] == 'on'
        print('  ' + ' · '.join('{} {}'.format(k, 'on' if v else 'off') for k, v in sess.tools.items())
              + '  (모드 {})'.format(sess.mode))
    elif cmd == 'rag' and args:
        sess.rag_min = float(args[0]); print('  rag 문턱', sess.rag_min)
    elif cmd == 'k' and args:
        sess.rag_k = int(args[0])
    elif cmd == 'hist' and args:
        sess.keep_turns = int(args[0])
    elif cmd in ('temp', 'n', 'rep') and args:
        g[cmd] = (int if cmd == 'n' else float)(args[0]); print('  ', g)
    elif cmd == 'ctx':
        L = sess.last
        if not L:
            print('  아직 턴이 없다'); return lm
        print('  프롬프트 {}토큰 + 생성 {}토큰 / 문맥 {} · 이력 {}턴 · 도구 {}'.format(
            L['prompt_tokens'], L['gen_tokens'], lm.block, L['turns_used'], L['tool']))
        print(DIM + '  ── 모델에 들어간 user 턴 ──\n' + '\n'.join('  ' + l for l in L['user_turn'].split('\n')) + RST)
    elif cmd == 'model' and args:
        lm = LM(args[0], lm.dev); sess.lm = lm; sess.mode = 'auto' if 'tool' in lm.special else 'forced'
        print('  ' + lm.info())
    elif cmd in ('quit', 'exit', 'q'):
        raise EOFError
    else:
        print('  ? /help')
    return lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--no-search', action='store_true')
    a = ap.parse_args()
    lm = LM(a.ckpt, a.device)
    search = None if a.no_search else Search()
    sess = Session(lm, search)
    print(lm.info())
    print(DIM + '도구: ' + ' · '.join(k for k, v in sess.tools.items() if v) + ' (모드 {}) · /help'.format(sess.mode) + RST)
    while True:
        try:
            line = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line:
            continue
        if line.startswith('/'):
            try:
                lm = command(line, sess, lm)
            except EOFError:
                break
            continue
        stream(sess, line, lm)


if __name__ == '__main__':
    main()
