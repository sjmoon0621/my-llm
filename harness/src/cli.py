"""하네스 CLI — 터미널 대화.   (하네스 앱 1단계: CLI → 로컬 웹 UI → dmg)

    .venv/bin/python harness/src/cli.py                                  # RLAIF R2 Q8_0 GGUF (최종 기본 모델)
    .venv/bin/python harness/src/cli.py --ckpt runs/XX/best.pt --device mps

`/`로 시작하는 줄은 모델에 보내지 않고 하네스가 처리한다. /help
"""
import argparse
import json
import os
import sqlite3
import sys

import _paths                                    # noqa: F401
from decisions import build_router
from gen import LM, Streamer
from loop import Session
from organizer import Organizer
from tools import Search
import commands

DEFAULT_CKPT = os.path.join(_paths.ROOT, 'runs/42_rlaif_400m/sj-400m-rlaif-r2-q8_0.gguf')
DIM, RST, BOLD = '\033[2m', '\033[0m', '\033[1m'


def _saved_setting(db_path, key):
    if not os.path.exists(db_path):
        return None
    try:
        db = sqlite3.connect('file:{}?mode=ro'.format(db_path), uri=True)
        try:
            row = db.execute('SELECT value_json FROM settings WHERE key=?', (key,)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            db.close()
    except Exception:
        return None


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
    think_st = Streamer(lm)
    in_think = False
    sys.stdout.write('  ')
    for ev in sess.step(msg):
        if ev[0] == 'tool':
            show_tool(*ev[1:]); sys.stdout.write('  ')
        elif ev[0] == 'think':
            if not in_think:
                sys.stdout.write(DIM + '💭 ')
                in_think = True
            sys.stdout.write(think_st.feed(ev[1])); sys.stdout.flush()
        elif ev[0] == 'token':
            if in_think:
                sys.stdout.write(think_st.finish().rstrip() + RST + '\n  ')
                in_think = False
            sys.stdout.write(st.feed(ev[1])); sys.stdout.flush()
        elif ev[0] == 'done':
            if in_think:
                sys.stdout.write(think_st.finish().rstrip() + RST + '\n  ')
                in_think = False
            _, text, n, sec = ev
            sys.stdout.write(st.finish().rstrip() + '\n')
            print(DIM + '  ({}토큰 · {:.1f}s · {:.0f} tok/s · 프롬프트 {}토큰)'.format(
                n, sec, n / max(1e-6, sec), sess.last['prompt_tokens']) + RST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='체크포인트 경로 · 번호 · 이름 일부 (생략하면 기본/최신 모델)')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'mlx'])
    ap.add_argument('--retriever', default='hybrid', choices=['hybrid', 'bm25'], help='검색기 (기본 hybrid, 없으면 bm25)')
    ap.add_argument('--no-search', action='store_true')
    ap.add_argument('--no-web', action='store_true', help='웹 검색 비활성화 (기본 on)')
    a = ap.parse_args()
    cfg = _paths.config()
    models_dir = _saved_setting(cfg['db_path'], 'models_dir') or cfg['models_dir']
    index_dir = _saved_setting(cfg['db_path'], 'index_dir') or cfg['index_dir']
    if a.ckpt:
        ckpt = commands.resolve_model(a.ckpt, models_dir)
    else:
        saved = _saved_setting(cfg['db_path'], 'default_ckpt')
        if saved and commands.is_model_path(os.path.abspath(os.path.expanduser(str(saved)))):
            ckpt = os.path.abspath(os.path.expanduser(str(saved)))
        else:
            ckpt = (commands.models(models_dir) or [DEFAULT_CKPT])[-1]
    lm = LM(ckpt, a.device)
    saved_web = _saved_setting(cfg['db_path'], 'web_search')
    web_on = False if a.no_web else (saved_web if isinstance(saved_web, bool) else True)
    search, retriever_name = None, 'off'
    if not a.no_search:
        local_search = None
        try:
            local_search = Search(index_dir)
            retriever_name = 'bm25'
        except FileNotFoundError:
            local_search = None
        if local_search is not None and a.retriever == 'hybrid':
            try:
                import retrieve
                local_search, retriever_name = retrieve.build_retriever(local_search, use_rerank=True)
            except Exception:
                pass
        if web_on or local_search is not None:
            try:
                import retrieve
                import web_search as web_mod
                search = retrieve.HybridWebSearch(local_search, web=web_mod.WebSearch(), web_enabled=web_on)
                if local_search is None:
                    retriever_name = 'web'
                elif web_on:
                    retriever_name += '+web'
            except Exception:
                search = local_search
    os.makedirs(os.path.dirname(cfg['db_path']), exist_ok=True)
    sess = Session(lm, search, router=build_router(cfg), organizer=Organizer(cfg['db_path']))
    sess.web_search = web_on
    sess.rag_min = float(_saved_setting(cfg['db_path'], 'rag_min') or 20.0)
    sess.rag_k = int(_saved_setting(cfg['db_path'], 'rag_k') or 2)
    saved_comp = _saved_setting(cfg['db_path'], 'rag_compress')
    sess.rag_compress = 3 if saved_comp is None else int(saved_comp)
    saved_assist = _saved_setting(cfg['db_path'], 'search_assist')
    if isinstance(saved_assist, bool):
        sess.search_assist = saved_assist
    saved_temp = _saved_setting(cfg['db_path'], 'temp')
    if isinstance(saved_temp, (int, float)):
        sess.gen['temp'] = float(saved_temp)
    saved_minp = _saved_setting(cfg['db_path'], 'min_p')
    if isinstance(saved_minp, (int, float)):
        sess.gen['min_p'] = float(saved_minp)
    saved_sys = _saved_setting(cfg['db_path'], 'system_prompt')
    if isinstance(saved_sys, str) and saved_sys.strip():
        sess.system_prompt = saved_sys.strip()
    print(commands.model_label(ckpt) + '  (' + lm.info() + ')')
    print(DIM + '도구: ' + ' · '.join(k for k, v in sess.tools.items() if v)
          + ' (모드 {} · 검색 {}) · /help'.format(sess.mode, retriever_name) + RST)
    while True:
        try:
            line = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line:
            continue
        if line.startswith('/'):
            try:
                lm, msg = commands.apply(line, sess, lm, models_dir=models_dir)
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
