import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))
sys.path.insert(0, str(ROOT / 'src'))

import server
from store import Store


class ServerCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, 'state.sqlite3'), {
            'models_dir': os.path.join(self.tmp.name, 'models'),
            'index_dir': os.path.join(self.tmp.name, 'index'),
            'tools': {'calc': True, 'clock': True, 'search': True},
        })
        self.old = {key: server.S[key] for key in server.S}
        server.S.update(store=self.store,
                        cfg={'models_dir': os.path.join(self.tmp.name, 'models'),
                             'index_dir': os.path.join(self.tmp.name, 'index')},
                        lm=None, sess=None, tasks={}, stopping=False,
                        status='모델 준비 필요', loading=False, load_error=None)

    def tearDown(self):
        self.store.close()
        server.S.clear()
        server.S.update(self.old)
        self.tmp.cleanup()

    def test_clear_without_model_removes_echoes_and_cancels_active_request(self):
        self.store.create_conversation('c', '제목')
        self.store.add_system('c', '기존 시스템 메시지')
        self.store.start_request('c', 'running', '질문')
        self.store.set_running('running')
        event = threading.Event()
        server.S['tasks']['running'] = {
            'event': event, 'done': threading.Event(), 'conversation_id': 'c'}

        response = {}
        handler = object.__new__(server.H)
        handler._json = lambda obj, code=200: response.update(obj=obj, code=code)
        handler._command({'line': '/clear', 'conversation_id': 'c'})

        self.assertTrue(event.is_set())
        self.assertEqual(response['obj']['message'], '이력 비움')
        self.assertFalse(response['obj']['state']['ready'])
        self.assertEqual(response['obj']['conversation']['id'], 'c')
        self.assertEqual(response['obj']['conversation']['title'], '제목')
        self.assertEqual(response['obj']['conversation']['items'], [])
        self.assertIsNone(self.store.request_status('running'))

    def command(self, line, conversation_id='c'):
        response = {}
        handler = object.__new__(server.H)
        handler._json = lambda obj, code=200: response.update(obj=obj, code=code)
        handler._command({'line': line, 'conversation_id': conversation_id})
        return response

    def test_app_commands_work_without_model_and_do_not_add_log_items(self):
        self.store.create_conversation('c', '원래 제목')
        self.store.start_request('c', 'r', '질문')
        self.store.finish_request('r', 'completed', '답', meta={'ctx': '저장 당시 context'})
        before = list(self.store.conversation('c')['items'])

        renamed = self.command('/rename 바꾼 제목')['obj']
        self.assertEqual(renamed['action'], 'renamed')
        self.assertEqual(renamed['conversation']['title'], '바꾼 제목')
        self.assertEqual(renamed['conversation']['items'], before)
        self.assertEqual(self.command('/resume c')['obj']['conversation']['id'], 'c')
        self.assertEqual(self.command('/resume')['obj']['action'], 'resume')
        self.assertEqual(self.command('/context')['obj']['context'], '저장 당시 context')
        self.assertEqual(self.command('/model')['obj']['action'], 'model')

        exported = self.command('/export json')['obj']['export']
        self.assertEqual(exported['format'], 'json')
        self.assertIn('"바꾼 제목"', exported['content'])
        created = self.command('/new')['obj']['conversation']
        self.assertNotEqual(created['id'], 'c')
        self.assertEqual(self.store.conversation('c')['items'], before)

    def post(self, path, body):
        raw = json.dumps(body).encode()
        response = {}
        handler = object.__new__(server.H)
        handler.path, handler.headers, handler.rfile = path, {'Content-Length': str(len(raw))}, io.BytesIO(raw)
        handler._json = lambda obj, code=200: response.update(obj=obj, code=code)
        handler.do_POST()
        return response

    def test_feedback_endpoint_saves_and_rejects_without_a_model(self):
        self.store.start_request('c', 'r', '질문')
        self.store.finish_request('r', 'completed', '답')
        saved = self.post('/api/feedback', {'request_id': 'r', 'verdict': 'route', 'expected_tool': 'clock'})
        self.assertEqual(saved['code'], 200)
        self.assertEqual(saved['obj']['feedback']['expected_tool'], 'clock')
        self.assertEqual(self.store.conversation('c')['items'][1]['feedback']['verdict'], 'route')
        rejected = self.post('/api/feedback', {'request_id': 'r', 'verdict': 'route'})
        self.assertEqual(rejected['code'], 400)
        self.assertIn('정답 도구', rejected['obj']['error'])
        self.assertEqual(self.post('/api/feedback', {'request_id': 'nope', 'verdict': 'ok'})['code'], 400)
        self.assertEqual(self.post('/api/feedback', {'request_id': 'nope', 'verdict': 'ok'})['obj']['error'], '요청이 없다')
        self.assertEqual(self.post('/api/feedback', {'request_id': 'r', 'verdict': None})['obj']['feedback'], None)

    def test_models_load_rejects_missing_ckpt(self):
        resp = self.post('/api/models/load', {})
        self.assertEqual(resp['code'], 400)
        self.assertIn('모델 경로', resp['obj']['error'])

    def test_load_worker_reuses_search_and_closes_previous_lm(self):
        from unittest import mock

        closed = []
        old_lm = type('OldLM', (), {'close': lambda self: closed.append('old'), 'block': 128, 'tool_mode': 'auto'})()
        new_lm = type('NewLM', (), {'close': lambda self: closed.append('new'), 'block': 128, 'tool_mode': 'auto',
                                    'ckpt': '/tmp/m2.pt', 'info': lambda self: 'new'})()
        server.S['lm'] = old_lm
        server.S['cfg']['db_path'] = os.path.join(self.tmp.name, 'state.sqlite3')
        server.S['search'] = None
        server.S['bm25_search'] = None
        server.S['hybrid_search'] = None
        server.S['search_dir'] = None
        server.S['retriever_active'] = None
        server.S['hybrid_available'] = False
        server.S['router'] = None
        server.S['router_ready'] = False
        server.S['organizer'] = None
        server.S['organizer_path'] = None

        search_inits = []
        fake_search = object()

        def make_search(index_dir):
            search_inits.append(index_dir)
            return fake_search

        with mock.patch.object(server, 'LM', return_value=new_lm), \
                mock.patch('tools.Search', side_effect=make_search):
            server._load_worker('/tmp/m2.pt', False)
            self.assertEqual(closed, ['old'])
            self.assertIs(server.S['lm'], new_lm)
            self.assertEqual(len(search_inits), 1)
            server._load_worker('/tmp/m2.pt', False)
            self.assertEqual(len(search_inits), 1, '같은 index_dir면 Search를 재사용한다')

    def test_search_settings_validate_and_persist(self):
        res = self.post('/api/settings', {'settings': {'rag_k': 2, 'rag_compress': 3,
                                                       'search_assist': False, 'retriever': 'bm25'}})
        self.assertEqual(res['code'], 200)
        st = res['obj']['state']
        self.assertEqual((st['rag_k'], st['rag_compress'], st['search_assist'], st['retriever']),
                         (2, 3, False, 'bm25'))
        bad = self.post('/api/settings', {'settings': {'retriever': 'unknown'}})
        self.assertEqual(bad['code'], 400)

    def test_system_prompt_setting_and_organizer_endpoints(self):
        server.S['cfg']['db_path'] = os.path.join(self.tmp.name, 'state.sqlite3')
        server.S['organizer'] = None
        server.S['organizer_path'] = None
        res = self.post('/api/settings', {'settings': {'system_prompt': '반말로 한 문장만 답해.'}})
        self.assertEqual(res['code'], 200)
        self.assertEqual(res['obj']['state']['system_prompt'], '반말로 한 문장만 답해.')

        org = server._get_organizer()
        org('memo', 'add 테스트 메모')
        org('schedule', 'add 내일 오후 3시 | 테스트 일정')
        mid = org.list_memos()[0]['id']
        eid = org.list_events()[0]['id']
        done_res = self.post('/api/organizer/event/done', {'id': eid, 'done': True})
        self.assertEqual(done_res['code'], 200)
        self.assertTrue(done_res['obj']['events'][0]['done'])
        del_ev = self.post('/api/organizer/event/delete', {'id': eid})
        self.assertEqual(del_ev['code'], 200)
        self.assertEqual(del_ev['obj']['events'], [])
        del_memo = self.post('/api/organizer/memo/delete', {'id': mid})
        self.assertEqual(del_memo['code'], 200)
        self.assertEqual(del_memo['obj']['memos'], [])

    def test_resume_rejects_ambiguous_title(self):
        self.store.create_conversation('one', '같은 제목')
        self.store.create_conversation('two', '같은 제목')
        with self.assertRaisesRegex(ValueError, '여러 개'):
            self.command('/resume 같은 제목')


if __name__ == '__main__':
    unittest.main()
