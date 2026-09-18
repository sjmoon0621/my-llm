"""로컬 웹 UI 서버 — 하네스 앱 2단계.   (CLI → **웹 UI** → dmg)

    .venv/bin/python harness/src/server.py            → http://localhost:8765
    .venv/bin/python harness/src/server.py --device mps --port 9000

표준 라이브러리 http.server만 쓴다 (serve.py와 같은 원칙). 화면은 harness/app/index.html 한 장.
    GET  /            페이지
    GET  /api/state   모델·도구·샘플링 상태 + 체크포인트 목록
    POST /api/chat    {msg} → SSE 스트림: tool · prompt · delta · done
    POST /api/cmd     {line} → `/` 명령 (commands.py, CLI와 동일)
세션은 하나(개인용). 생성은 락으로 직렬화.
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
from tools import Search

APP = os.path.join(_paths.ROOT, 'harness', 'app', 'index.html')
S = {}                                           # lm · sess · lock


def sse(ev):
    return ('data: ' + json.dumps(ev, ensure_ascii=False) + '\n\n').encode('utf-8')


class H(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        if self.path == '/':
            b = open(APP, 'rb').read()               # 매번 읽는다 — 화면을 고치면서 새로고침만 하면 되게
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
        elif self.path == '/api/state':
            self._json(dict(commands.state(S['sess'], S['lm']), models=commands.models()))
        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        if self.path == '/api/cmd':
            line = self._body().get('line', '').strip()
            try:
                with S['lock']:
                    S['lm'], msg = commands.apply(line, S['sess'], S['lm'])
            except EOFError:
                msg = '(웹에서는 /quit이 없다 — 터미널에서 Ctrl+C)'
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(_paths.ROOT, 'runs/24_260913_sft-rag_22M/best.pt'))
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'])
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--no-search', action='store_true')
    a = ap.parse_args()
    lm = LM(a.ckpt, a.device)
    S.update(lm=lm, sess=Session(lm, None if a.no_search else Search()), lock=threading.Lock())
    print(lm.info())
    print('http://localhost:{}  (Ctrl+C 종료)'.format(a.port))
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == '__main__':
    main()
