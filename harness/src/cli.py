"""하네스 CLI — 터미널 대화.   (하네스 앱 1단계: CLI → 로컬 웹 UI → dmg)

    .venv/bin/python harness/src/cli.py                                  # run24 (22M RAG SFT)
    .venv/bin/python harness/src/cli.py --ckpt runs/XX/best.pt --device mps

`/`로 시작하는 줄은 모델에 보내지 않고 하네스가 처리한다. /help
"""
import argparse
import os
import sys

import _paths                                    # noqa: F401
from decisions import build_router
from gen import LM, Streamer
from loop import Session
from organizer import Organizer
from tools import Search
import commands

DEFAULT_CKPT = os.path.join(_paths.ROOT, 'runs/24_260913_sft-rag_22M/best.pt')
DIM, RST, BOLD = '\033[2m', '\033[0m', '\033[1m'


def show_tool(name, arg, result):
    if name is None:
        return
    if name == 'search':
        if result:
            hit = result[0]
            if isinstance(hit, dict):
                t, x, s = hit.get('title', ''), hit.get('text', ''), hit.get('score', 0)
            else:
                t, x, s = hit
            print(DIM + '  ⚙ search {:.1f} 《{}》 {}…'.format(s, t, x[:60].replace('\n', ' ')) + RST)
        else:
            print(DIM + '  ⚙ search → 결과 없음' + RST)
    else:
        print(DIM + '  ⚙ {} {} → {}'.format(name, arg, result) + RST)


def stream(sess, msg, lm):
    st = Streamer(lm)
    sys.stdout.write('  ')
    for ev in sess.step(msg):
        if ev[0] == 'tool':
            show_tool(*ev[1:]); sys.stdout.write('  ')
        elif ev[0] == 'token':
            sys.stdout.write(st.feed(ev[1])); sys.stdout.flush()
        elif ev[0] == 'done':
            _, text, n, sec = ev
            sys.stdout.write(st.finish().rstrip() + '\n')
            print(DIM + '  ({}토큰 · {:.1f}s · {:.0f} tok/s · 프롬프트 {}토큰)'.format(
                n, sec, n / max(1e-6, sec), sess.last['prompt_tokens']) + RST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--no-search', action='store_true')
    a = ap.parse_args()
    lm = LM(a.ckpt, a.device)
    search = None if a.no_search else Search()
    cfg = _paths.config()
    os.makedirs(os.path.dirname(cfg['db_path']), exist_ok=True)
    sess = Session(lm, search, router=build_router(cfg), organizer=Organizer(cfg['db_path']))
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
                lm, msg = commands.apply(line, sess, lm)
            except EOFError:
                break
            except Exception as e:
                msg = '오류: {}'.format(e)
            print('\n'.join('  ' + l for l in msg.split('\n')))
            continue
        try:
            stream(sess, line, lm)
        except Exception as e:
            print('\n  오류: {}'.format(e))


if __name__ == '__main__':
    main()
