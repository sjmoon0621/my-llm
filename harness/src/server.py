"""로컬 웹 UI 서버 — 하네스 앱 2단계.   (CLI → **웹 UI** → .app)

    .venv/bin/python harness/src/server.py            → http://localhost:8765
    .venv/bin/python harness/src/server.py --device mps --port 9000

표준 라이브러리 http.server만 쓴다 (serve.py와 같은 원칙). 화면은 harness/app/index.html 한 장.
    GET  /            페이지 (모델이 아직 없으면 준비 화면)
    GET  /api/state   모델·도구·샘플링 상태 + 체크포인트 목록  (준비 전엔 {ready:false, ...})
    POST /api/chat    {msg} → SSE 스트림: tool · prompt · delta · done
    POST /api/cmd     {line} → `/` 명령 (commands.py, CLI와 동일)
    POST /api/reload  모델·색인을 다시 찾는다 (준비 화면의 버튼)
세션은 하나(개인용). 생성은 락으로 직렬화. 모델 로드는 별도 스레드 — 창을 먼저 띄우고 기다리게.
"""
import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import _paths                                    # noqa: F401
import commands
from gen import LM, Streamer
from loop import Session

APP = os.path.join(_paths.BUNDLE, 'app', 'index.html')
S = dict(lm=None, sess=None, lock=threading.Lock(), status='시작 중', device='cpu', ckpt=None)

SETUP = """<!doctype html><meta charset="utf-8"><title>my-llm harness</title>
<style>body{{font:15px/1.7 -apple-system,"Apple SD Gothic Neo",sans-serif;max-width:640px;margin:60px auto;padding:0 20px;color:#222}}
code{{background:#eee;padding:1px 5px;border-radius:4px}} .s{{color:#666}} button{{padding:8px 16px}}</style>
<h2>my-llm harness</h2><p class=s>{status}</p>
<p>모델 폴더: <code>{models_dir}</code> — {n_models}개<br>색인 폴더: <code>{index_dir}</code> — {index}</p>
<p class=s>모델은 <code>models/&lt;이름&gt;/best.pt</code> 또는 <code>models/이름.pt</code>. 색인은 리포에서
<code>harness/src/index.py</code>로 만든 <code>wiki_ko/</code> 폴더를 통째로. 경로를 바꾸려면 <code>{config_path}</code>.</p>
<button onclick="fetch('/api/reload',{{method:'POST'}}).then(()=>location.reload())">다시 확인</button>
<script>if({auto}) setTimeout(()=>location.reload(), 1500);</script>"""


def load(ckpt=None):
    """모델 + 색인. 실패하면 status에 이유를 남기고 lm=None."""
    from tools import Search
    cfg = _paths.config()
    try:
        ckpt = ckpt or S['ckpt'] or (commands.models() or [None])[-1]
        if not ckpt:
            S['status'] = '모델이 없다'; S['lm'] = None; return
        S['status'] = '모델 로드 중: ' + os.path.basename(os.path.dirname(ckpt))
        lm = LM(ckpt, S['device'])
        try:
            search = Search(cfg['index_dir'])
        except FileNotFoundError as e:
            search, S['status'] = None, str(e)
        S['sess'] = Session(lm, search); S['lm'] = lm; S['ckpt'] = ckpt
        S['status'] = '준비됨' if search else S['status'] + ' — search 없이 시작'
    except Exception as e:
        S['status'] = '로드 실패: {}'.format(e); S['lm'] = None


def sse(ev):
    return ('data: ' + json.dumps(ev, ensure_ascii=False) + '\n\n').encode('utf-8')


class H(BaseHTTPRequestHandler):
    def _send(self, b, ctype, code=200):
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8', code)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        if self.path == '/':
            if S['lm'] is None:
                cfg = _paths.config()
                page = SETUP.format(status=S['status'], n_models=len(commands.models()),
                                    index='있음' if os.path.exists(os.path.join(cfg['index_dir'], 'bm25_terms.json')) else '없음',
                                    auto='true' if '중' in S['status'] else 'false', **cfg)
                self._send(page.encode('utf-8'), 'text/html; charset=utf-8'); return
            self._send(open(APP, 'rb').read(), 'text/html; charset=utf-8')   # 매번 읽는다 — 화면 수정 후 새로고침만
        elif self.path == '/api/state':
            if S['lm'] is None:
                self._json(dict(ready=False, status=S['status'], **_paths.config())); return
            self._json(dict(commands.state(S['sess'], S['lm']), ready=True, models=commands.models()))
        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        if self.path == '/api/reload':
            with S['lock']:
                load()
            self._json(dict(status=S['status'], ready=S['lm'] is not None))
        elif S['lm'] is None:
            self._json({'error': S['status']}, 503)
        elif self.path == '/api/cmd':
            line = self._body().get('line', '').strip()
            try:
                with S['lock']:
                    S['lm'], msg = commands.apply(line, S['sess'], S['lm'])
                    S['ckpt'] = S['lm'].ckpt
            except EOFError:
                msg = '(웹에서는 /quit이 없다 — 창을 닫으면 된다)'
            except Exception as e:                   # 잘못된 인자 등
                msg = '오류: {}'.format(e)
            self._json(dict(message=msg, state=commands.state(S['sess'], S['lm'])))
        elif self.path == '/api/chat':
            msg = self._body().get('msg', '').strip()
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache'); self.end_headers()
            with S['lock']:
                sess, lm = S['sess'], S['lm']
                st = Streamer(lm)
                try:
                    for ev in sess.step(msg):
                        if ev[0] == 'tool':
                            _, name, arg, result = ev
                            if name == 'search':
                                result = [dict(title=t, text=x, score=round(s, 1)) for t, x, s in result]
                            self.wfile.write(sse(dict(type='tool', name=name, arg=arg, result=result)))
                        elif ev[0] == 'prompt':
                            self.wfile.write(sse(dict(type='prompt', n=ev[1])))
                        elif ev[0] == 'token':
                            d = st.feed(ev[1])
                            if d:
                                self.wfile.write(sse(dict(type='delta', text=d))); self.wfile.flush()
                        elif ev[0] == 'done':
                            _, text, n, sec = ev
                            self.wfile.write(sse(dict(type='delta', text=st.finish())))
                            self.wfile.write(sse(dict(type='done', n=n, sec=round(sec, 2),
                                                      prompt_tokens=sess.last['prompt_tokens'],
                                                      ctx=commands.ctx(sess, lm))))
                except (BrokenPipeError, ConnectionResetError):
                    pass
        else:
            self._json({'error': 'not found'}, 404)

    def log_message(self, *a):
        pass


def start(host='127.0.0.1', port=8765, ckpt=None, device='cpu', background=False):
    """서버를 띄우고 모델을 스레드에서 로드. background=True면 서버 스레드를 돌려주고 바로 돌아온다 (app.py)."""
    S['device'], S['ckpt'] = device, ckpt
    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=load, daemon=True).start()
    if background:
        t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
        return srv
    print('http://localhost:{}  (Ctrl+C 종료)'.format(srv.server_address[1]))
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None, help='기본: models_dir의 마지막 SFT 체크포인트')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1')
    a = ap.parse_args()
    start(a.host, a.port, a.ckpt, a.device)


if __name__ == '__main__':
    main()
