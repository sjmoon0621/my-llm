"""로컬 웹 UI 서버 — SQLite 영구 저장, SSE 생성, 취소, 비동기 모델 관리."""
import argparse
import json
import os
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import _paths
import commands
from decisions import build_router
from gen import GenerationCancelled, LM, Streamer
from loop import Session
from organizer import Organizer
from store import Store

APP = os.path.join(_paths.BUNDLE, 'app', 'index.html')
DEFAULTS = dict(rag_min=25.0, rag_k=1, keep_turns=0, temp=0.7, n=300, rep=1.2,
                tools={'calc': True, 'clock': True, 'search': True, 'memo': True, 'schedule': True}, default_ckpt=None)
S = dict(lm=None, sess=None, store=None, cfg=None, status='시작 중', load_error=None, loading=False,
         device='cpu', generation_lock=threading.Lock(), state_lock=threading.RLock(),
         load_lock=threading.Lock(), load_thread=None, tasks={}, tasks_lock=threading.Lock(), stopping=False)


def initialize(db_path=None):
    if S['store'] is not None:
        return
    cfg = _paths.config()
    if db_path:
        cfg['db_path'] = db_path
    defaults = dict(DEFAULTS, models_dir=cfg['models_dir'], index_dir=cfg['index_dir'])
    S['cfg'], S['store'] = cfg, Store(cfg['db_path'], defaults)


def _settings():
    return S['store'].settings()


def _apply_settings(sess):
    settings = _settings()
    sess.rag_min = float(settings.get('rag_min', DEFAULTS['rag_min']))
    sess.rag_k = int(settings.get('rag_k', DEFAULTS['rag_k']))
    sess.keep_turns = int(settings.get('keep_turns', 0))
    wanted_n = int(settings.get('n', 300))
    actual_n = min(wanted_n, sess.lm.block - 2)
    sess.gen.update(n=actual_n,
                    temp=float(settings.get('temp', 0.7)), rep=float(settings.get('rep', 1.2)))
    if actual_n != wanted_n:
        S['store'].set_settings({'n': actual_n})
    wanted = settings.get('tools') or DEFAULTS['tools']
    for name in sess.tools:
        sess.tools[name] = bool(wanted.get(name, sess.tools[name])) and (name != 'search' or sess.search is not None)


def _persist_session(sess):
    S['store'].set_settings(dict(rag_min=sess.rag_min, rag_k=sess.rag_k,
                                  keep_turns=sess.keep_turns, temp=sess.gen['temp'],
                                  n=sess.gen['n'], rep=sess.gen['rep'], tools=dict(sess.tools)))


def state():
    initialize()
    settings = _settings()
    models_dir = settings.get('models_dir') or S['cfg']['models_dir']
    with S['state_lock']:
        lm, sess = S['lm'], S['sess']
        common = dict(ready=lm is not None, status=S['status'], loading=S['loading'],
                      load_error=S['load_error'], models=commands.models(models_dir),
                      models_dir=models_dir, index_dir=settings.get('index_dir') or S['cfg']['index_dir'],
                      default_ckpt=settings.get('default_ckpt'), commands=commands.PALETTE_COMMANDS,
                      mode=sess.mode if sess is not None else None)
        if lm is None:
            return dict(common, model=None, ckpt=None, block=None,
                        tools=settings.get('tools') or DEFAULTS['tools'],
                        rag_min=settings.get('rag_min', 25.0), rag_k=settings.get('rag_k', 1),
                        keep_turns=settings.get('keep_turns', 0), temp=settings.get('temp', 0.7),
                        n=settings.get('n', 300), rep=settings.get('rep', 1.2), top_k=50)
        return dict(commands.state(sess, lm, models_dir), **common)


def _load_worker(ckpt, set_default=False):
    from tools import Search
    with S['load_lock']:
        with S['state_lock']:
            S['loading'], S['load_error'] = True, None
            S['status'] = '모델 로드 중: ' + os.path.basename(os.path.dirname(ckpt) or ckpt)
        try:
            candidate = LM(ckpt, S['device'])
            index_dir = _settings().get('index_dir') or S['cfg']['index_dir']
            try:
                search = Search(index_dir); search_note = None
            except FileNotFoundError as e:
                search, search_note = None, str(e)
            candidate_session = Session(candidate, search, router=build_router(S['cfg']),
                                        organizer=Organizer(S['cfg']['db_path']))
            if S['stopping']:
                return
            with S['generation_lock']:
                with S['state_lock']:
                    # 로드 중 바뀐 설정까지 새 세션에 적용한 뒤 한 번에 교체한다.
                    _apply_settings(candidate_session)
                    S['lm'], S['sess'] = candidate, candidate_session
                    S['status'] = '준비됨' if search_note is None else '준비됨 · search 없음'
                    S['load_error'] = None
            if set_default:
                S['store'].set_settings({'default_ckpt': os.path.abspath(ckpt)})
        except Exception as e:
            with S['state_lock']:
                S['load_error'] = str(e)
                S['status'] = '모델 로드 실패' + (' · 기존 모델 유지' if S['lm'] is not None else '')
        finally:
            with S['state_lock']:
                S['loading'] = False


def load_async(ckpt=None, set_default=False):
    initialize()
    settings = _settings()
    models_dir = settings.get('models_dir') or S['cfg']['models_dir']
    ckpt = ckpt or settings.get('default_ckpt') or (commands.models(models_dir) or [None])[-1]
    if not ckpt:
        with S['state_lock']:
            S['status'], S['load_error'], S['loading'] = '모델을 선택해 주세요', None, False
        return False
    ckpt = os.path.abspath(os.path.expanduser(str(ckpt)))
    if not os.path.isfile(ckpt):
        raise ValueError('모델 파일이 없다: ' + ckpt)
    with S['state_lock']:
        if S['loading']:
            raise RuntimeError('이미 모델을 불러오는 중이다')
        S['loading'] = True
    thread = threading.Thread(target=_load_worker, args=(ckpt, set_default), daemon=True)
    S['load_thread'] = thread; thread.start()
    return True


def sse(event):
    return ('data: ' + json.dumps(event, ensure_ascii=False) + '\n\n').encode('utf-8')


def _task(request_id):
    with S['tasks_lock']:
        return S['tasks'].get(str(request_id))


def cancel(request_id):
    task = _task(request_id)
    if task:
        task['event'].set(); S['store'].mark_cancelling(str(request_id)); return 'cancelling'
    return S['store'].request_status(str(request_id))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype, code=200):
        self.send_response(code); self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj, ensure_ascii=False).encode(), 'application/json; charset=utf-8', code)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if not 0 <= n <= 8 * 1024 * 1024: raise ValueError('요청 본문이 너무 크다')
        obj = json.loads(self.rfile.read(n) or b'{}')
        if not isinstance(obj, dict): raise ValueError('JSON 객체가 필요하다')
        return obj

    def _post_body(self):
        try: return self._body()
        except (ValueError, json.JSONDecodeError) as e:
            self._json({'error': '잘못된 요청: ' + str(e)}, 400); return None

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/': self._send(open(APP, 'rb').read(), 'text/html; charset=utf-8'); return
        if parsed.path == '/api/state': self._json(state()); return
        if parsed.path == '/api/conversations': self._json({'conversations': S['store'].list_conversations()}); return
        if parsed.path == '/api/conversation':
            cid = (parse_qs(parsed.query).get('id') or [''])[0]; conv = S['store'].conversation(cid)
            self._json({'conversation': conv}, 200 if conv else 404); return
        self._json({'error': 'not found'}, 404)

    def do_POST(self):
        body = self._post_body()
        if body is None: return
        path = urlparse(self.path).path
        try:
            if path == '/api/conversation/new':
                self._json({'conversation': S['store'].create_conversation(body.get('id'), body.get('title') or '새 대화')}); return
            if path == '/api/conversation/rename':
                cid = str(body.get('conversation_id') or ''); S['store'].rename_conversation(cid, body.get('title') or '')
                self._json({'conversation': S['store'].conversation(cid)}); return
            if path == '/api/conversation/delete':
                cid = str(body.get('conversation_id') or '')
                with S['tasks_lock']:
                    for task in S['tasks'].values():
                        if task['conversation_id'] == cid: task['event'].set()
                    S['store'].delete_conversation(cid)
                self._json({'ok': True}); return
            if path == '/api/cancel':
                rid = str(body.get('request_id') or ''); status = cancel(rid)
                self._json({'ok': status in ('queued','running','cancelling'), 'status': status or 'not_found'}, 200 if status else 404); return
            if path == '/api/settings': self._settings(body.get('settings')); self._json({'state': state()}); return
            if path == '/api/models/config':
                directory = os.path.abspath(os.path.expanduser(str(body.get('models_dir') or '')))
                if not os.path.isdir(directory): raise ValueError('모델 폴더가 없다')
                S['store'].set_settings({'models_dir': directory}); self._json({'state': state()}); return
            if path == '/api/models/rescan': self._json({'state': state()}); return
            if path == '/api/models/load':
                ckpt = body.get('ckpt'); load_async(ckpt, bool(body.get('set_default')))
                self._json({'accepted': True, 'status': 'loading', 'ckpt': os.path.abspath(os.path.expanduser(str(ckpt)))}, 202); return
            if path == '/api/import-local': self._json({'imported': S['store'].import_local(body.get('conversations'))}); return
            if path == '/api/feedback':
                saved = S['store'].set_feedback(body.get('request_id'), body.get('verdict'),
                                                body.get('expected_tool'), body.get('note') or '')
                self._json({'request_id': str(body.get('request_id')), 'feedback': saved}); return
            if path == '/api/cmd': self._command(body); return
            if path == '/api/chat': self._chat(body); return
            self._json({'error': 'not found'}, 404)
        except (ValueError, KeyError) as e: self._json({'error': str(e)}, 400)
        except RuntimeError as e: self._json({'error': str(e)}, 409)
        except Exception as e: self._json({'error': str(e)}, 500)

    def _settings(self, values):
        if not isinstance(values, dict): raise ValueError('settings 객체가 필요하다')
        allowed, out = {'rag_min','rag_k','keep_turns','temp','n','rep','tools'}, {}
        if set(values) - allowed: raise ValueError('알 수 없는 설정이 있다')
        lm = S['lm']
        if 'rag_min' in values: out['rag_min'] = commands._finite(values['rag_min'], 'rag 문턱', 0, 1000000)
        if 'rag_k' in values: out['rag_k'] = commands._integer(values['rag_k'], '지문 개수', 1, 5)
        if 'keep_turns' in values: out['keep_turns'] = commands._integer(values['keep_turns'], '이력 턴 수', 0, 100)
        if 'temp' in values: out['temp'] = commands._finite(values['temp'], 'temperature', .05, 5)
        if 'n' in values: out['n'] = commands._integer(values['n'], '생성 토큰', 1, (lm.block - 2) if lm else 100000)
        if 'rep' in values: out['rep'] = commands._finite(values['rep'], '반복 페널티', 1, 5)
        if 'tools' in values:
            if not isinstance(values['tools'], dict): raise ValueError('tools 객체가 필요하다')
            current = dict(DEFAULTS['tools'], **(_settings().get('tools') or {}))
            for key, value in values['tools'].items():
                if key not in current or not isinstance(value, bool): raise ValueError('잘못된 도구 설정')
                current[key] = value
            out['tools'] = current
        S['store'].set_settings(out)
        with S['state_lock']:
            if S['sess'] is not None: _apply_settings(S['sess'])

    def _command(self, body):
        line, cid = body.get('line'), str(body.get('conversation_id') or '')
        if not isinstance(line, str) or not line.startswith('/'): raise ValueError('잘못된 명령')
        if not cid or len(cid) > 200: raise ValueError('대화 ID 형식이 잘못됐다')
        raw = line[1:].strip()
        if not raw: raise ValueError('명령이 비었다')
        cmd, _, arg = raw.partition(' '); arg = arg.strip()
        S['store'].create_conversation(cid)

        if cmd == 'new':
            if arg: raise ValueError('/new에는 인자가 없다')
            conversation = S['store'].create_conversation()
            self._json({'action': 'new', 'message': '', 'state': state(), 'conversation': conversation})
            return
        if cmd == 'resume':
            if not arg:
                self._json({'action': 'resume', 'message': '', 'state': state(),
                            'conversations': S['store'].list_conversations()})
                return
            target = S['store'].resolve_conversation(arg)
            self._json({'action': 'open', 'message': '', 'state': state(),
                        'conversation': S['store'].conversation(target)})
            return
        if cmd == 'rename':
            if not arg:
                self._json({'action': 'rename', 'message': '', 'state': state(),
                            'conversation': S['store'].conversation(cid)})
                return
            S['store'].rename_conversation(cid, arg)
            self._json({'action': 'renamed', 'message': '', 'state': state(),
                        'conversation': S['store'].conversation(cid)})
            return
        if cmd == 'export':
            parts = arg.split()
            if len(parts) > 1: raise ValueError('사용법: /export [md|json]')
            exported = S['store'].export_conversation(cid, parts[0] if parts else 'md')
            self._json({'action': 'export', 'message': '', 'state': state(), 'export': exported})
            return
        if cmd == 'context':
            if arg: raise ValueError('/context에는 인자가 없다')
            context = S['store'].last_context(cid)
            with S['state_lock']:
                if context is None and S['sess'] is not None and S['sess'].last_for(cid):
                    context = commands.ctx(S['sess'], S['lm'], cid)
            context = context or S['store'].last_context(cid) or '아직 완료된 생성 기록이 없다'
            self._json({'action': 'context', 'message': '', 'state': state(), 'context': context,
                        'conversation': S['store'].conversation(cid)})
            return
        if cmd == 'model':
            if not arg:
                self._json({'action': 'model', 'message': '', 'state': state(),
                            'conversation': S['store'].conversation(cid)})
                return
            load_async(arg, True)
            self._json({'action': 'model-loading', 'message': '모델 로드 시작', 'state': state(),
                        'conversation': S['store'].conversation(cid)}, 202)
            return
        if cmd == 'help' and not arg:
            message = '\n'.join('/{}{}  {}'.format(name, (' ' + args) if args else '', description)
                                for name, args, description in commands.PALETTE_COMMANDS)
            self._json({'action': 'help', 'message': message, 'state': state(),
                        'conversation': S['store'].conversation(cid)})
            return
        if cmd == 'clear' and not arg:
            # task 등록과 DB 요청 생성을 같은 lock으로 묶어 clear와 선후 관계를 확정한다.
            with S['tasks_lock']:
                for task in S['tasks'].values():
                    if task['conversation_id'] == cid: task['event'].set()
                S['store'].clear_conversation(cid)
            with S['state_lock']:
                if S['sess'] is not None: S['sess'].clear(cid)
            self._json({'message': '이력 비움', 'state': state(),
                        'conversation': S['store'].conversation(cid)})
            return
        if cmd == 'clear': raise ValueError('/clear에는 인자가 없다')
        if S['lm'] is None: message = '오류: 모델을 먼저 선택해 주세요'
        else:
            try:
                with S['state_lock']:
                    _, message = commands.apply(line, S['sess'], S['lm'], cid); _persist_session(S['sess'])
            except EOFError: message = '웹에서는 /quit을 사용하지 않는다'
            except Exception as e: message = '오류: ' + str(e)
        self._json({'message': message, 'state': state(), 'conversation': S['store'].conversation(cid)})

    def _chat(self, body):
        if S['lm'] is None: self._json({'error': '모델을 먼저 선택해 주세요'}, 503); return
        msg = body.get('msg')
        if not isinstance(msg, str) or not msg.strip(): raise ValueError('메시지가 비었다')
        cid, rid = str(body.get('conversation_id') or ''), str(body.get('request_id') or uuid.uuid4())
        if not cid or len(cid) > 200 or not rid or len(rid) > 200: raise ValueError('ID 형식이 잘못됐다')
        task = {'event': threading.Event(), 'done': threading.Event(), 'conversation_id': cid}
        # clear/delete와 원자적으로 순서를 정해 지운 요청이 뒤늦게 등록되는 일을 막는다.
        with S['tasks_lock']:
            if rid in S['tasks']: raise ValueError('이미 사용 중인 request_id다')
            S['store'].start_request(cid, rid, msg.strip())
            S['tasks'][rid] = task
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache'); self.end_headers()
        threading.Thread(target=self._watch_disconnect, args=(task,), daemon=True).start()
        generator, text, persisted_at, last_persist = None, '', 0, time.monotonic()
        try:
            self.wfile.write(sse({'type': 'accepted', 'request_id': rid})); self.wfile.flush()
            acquired = False
            while not task['event'].is_set():
                acquired = S['generation_lock'].acquire(timeout=.1)
                if acquired: break
            if not acquired: raise GenerationCancelled()
            try:
                if task['event'].is_set(): raise GenerationCancelled()
                with S['state_lock']:
                    sess, lm = S['sess'], S['lm']
                    execution = sess.execution_settings()
                sess.set_history(cid, S['store'].context_records(cid)); S['store'].set_running(rid)
                streamer = Streamer(lm); generator = sess.step(msg.strip(), cid, task['event'], execution)
                for event in generator:
                    if event[0] == 'tool':
                        _, name, arg, result = event
                        if name == 'search': result = [dict(title=t, text=x, score=round(score, 1)) for t, x, score in result]
                        if name:
                            S['store'].add_tool(rid, name, arg, result)
                            self.wfile.write(sse({'type':'tool','name':name,'arg':arg,'result':result}))
                    elif event[0] == 'prompt': self.wfile.write(sse({'type':'prompt','n':event[1]}))
                    elif event[0] == 'token':
                        delta = streamer.feed(event[1])
                        if delta:
                            text += delta; self.wfile.write(sse({'type':'delta','text':delta})); self.wfile.flush()
                            if len(text) - persisted_at >= 64 or time.monotonic() - last_persist >= .25:
                                S['store'].update_text(rid, text); persisted_at, last_persist = len(text), time.monotonic()
                    elif event[0] == 'done':
                        _, final_text, n, sec = event; tail = streamer.finish()
                        if tail: text += tail; self.wfile.write(sse({'type':'delta','text':tail}))
                        last = sess.last_for(cid)
                        meta = dict(prompt_tokens=last['prompt_tokens'], gen_tokens=n, sec=sec,
                                    mode=last.get('mode'), decision=last.get('decision'), ckpt=last.get('ckpt'),
                                    ctx=commands.ctx(sess, lm, cid))
                        self.wfile.write(sse(dict(type='done',request_id=rid,status='completed',n=n,sec=round(sec,2),
                                                 prompt_tokens=last['prompt_tokens'],ctx=meta['ctx']))); self.wfile.flush()
                        S['store'].finish_request(rid, 'completed', final_text, meta=meta)
            finally:
                S['generation_lock'].release()
        except GenerationCancelled:
            if generator is not None: generator.close()
            S['store'].finish_request(rid, 'interrupted', text, error='사용자가 중지함')
            try: self.wfile.write(sse({'type':'interrupted','request_id':rid,'status':'interrupted','message':'생성 중지됨'})); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError): pass
        except (BrokenPipeError, ConnectionResetError):
            task['event'].set()
            if generator is not None: generator.close()
            S['store'].finish_request(rid, 'interrupted', text, error='연결 종료')
        except Exception as e:
            if generator is not None: generator.close()
            S['store'].finish_request(rid, 'error', text, error=str(e))
            try: self.wfile.write(sse({'type':'error','request_id':rid,'status':'error','message':str(e)})); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError): pass
        finally:
            task['done'].set()
            with S['tasks_lock']: S['tasks'].pop(rid, None)

    def _watch_disconnect(self, task):
        """생성 lock 대기 중에도 클라이언트 연결 종료를 취소 신호로 바꾼다."""
        while not task['done'].wait(.2):
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if readable and self.connection.recv(1, socket.MSG_PEEK) == b'':
                    task['event'].set(); return
            except (OSError, ValueError):
                task['event'].set(); return

    def log_message(self, *args): pass


def start(host='127.0.0.1', port=8765, ckpt=None, device='cpu', background=False, db_path=None):
    initialize(db_path); S['device'], S['stopping'] = device, False
    srv = Server((host, port), H)
    try: load_async(ckpt, False)
    except Exception as e:
        with S['state_lock']: S['status'], S['load_error'], S['loading'] = '모델 로드 실패', str(e), False
    if background:
        threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv
    print('http://localhost:{}  (Ctrl+C 종료)'.format(srv.server_address[1]))
    try: srv.serve_forever()
    finally: stop(srv, shutdown=False)


def stop(srv, shutdown=True):
    if S['stopping']: return
    S['stopping'] = True
    with S['tasks_lock']:
        for task in S['tasks'].values(): task['event'].set()
    if shutdown: srv.shutdown()
    srv.server_close()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with S['tasks_lock']:
            if not S['tasks']: break
        time.sleep(.05)
    thread = S.get('load_thread')
    if thread is not None and thread.is_alive():
        thread.join(timeout=max(0, deadline - time.monotonic()))
    with S['tasks_lock']:
        workers_done = not S['tasks']
    loader_done = thread is None or not thread.is_alive()
    if S['store'] is not None and workers_done and loader_done:
        S['store'].close(); S['store'] = None
    with S['state_lock']:
        S['lm'], S['sess'], S['loading'], S['load_thread'] = None, None, False, None


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--ckpt'); parser.add_argument('--device', default='cpu', choices=['cpu','mps'])
    parser.add_argument('--port', type=int, default=8765); parser.add_argument('--host', default='127.0.0.1'); parser.add_argument('--db')
    args = parser.parse_args(); start(args.host, args.port, args.ckpt, args.device, db_path=args.db)


if __name__ == '__main__': main()
