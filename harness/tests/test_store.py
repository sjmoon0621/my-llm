import contextlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))

import export_feedback
from store import Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'state.sqlite3')
        self.store = Store(self.path, {'keep_turns': 0, 'models_dir': '/models'})

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def request(self, cid, rid, user, assistant, status='completed'):
        self.store.start_request(cid, rid, user)
        self.store.set_running(rid)
        self.store.finish_request(rid, status, assistant, meta={'prompt_tokens': 5, 'gen_tokens': 2, 'sec': .1})

    def test_persists_settings_conversations_tools_and_messages(self):
        self.store.set_settings({'keep_turns': 2})
        self.store.create_conversation('c', '제목')
        self.store.start_request('c', 'r', '질문')
        self.store.add_tool('r', 'calc', '1+1', '2')
        self.store.finish_request('r', 'completed', '답', meta={'gen_tokens': 1})
        self.store.close()
        self.store = Store(self.path)
        self.assertEqual(self.store.setting('keep_turns'), 2)
        conv = self.store.conversation('c')
        self.assertEqual(conv['title'], '제목')
        self.assertEqual(conv['items'][1]['tools'][0]['name'], 'calc')
        self.assertEqual(conv['items'][1]['status'], 'completed')

    def test_only_completed_requests_after_clear_enter_context(self):
        self.request('c', 'old', '이전 질문', '이전 답')
        self.store.clear_context('c')
        self.request('c', 'stopped', '중단 질문', '일부', 'interrupted')
        self.request('c', 'new', '새 질문', '새 답')
        self.assertEqual(self.store.context_turns('c'), [('user', '새 질문'), ('assistant', '새 답')])
        self.assertEqual(self.store.conversation('c')['items'][3]['status'], 'interrupted')

    def test_context_records_preserve_completed_tool_text_for_reencoding(self):
        self.store.start_request('c', 'tool', '검색 질문')
        self.store.add_tool('tool', 'search', '검색 질문',
                            [{'title': '문서', 'text': '지문', 'score': 30.0}])
        self.store.finish_request('tool', 'completed', '검색 답')
        self.request('c', 'stopped-tool', '중단 질문', '부분 답', 'interrupted')
        self.assertEqual(self.store.context_records('c'), [{
            'user': '검색 질문', 'assistant': '검색 답',
            'tool': {'name': 'search', 'arg': '검색 질문',
                     'result': [{'title': '문서', 'text': '지문', 'score': 30.0}]},
        }])

    def test_clear_conversation_persists_and_does_not_touch_other_data(self):
        self.store.set_settings({'temp': .9})
        self.store.create_conversation('clear-me', '유지할 제목')
        self.store.start_request('clear-me', 'r1', '질문')
        self.store.add_tool('r1', 'calc', '1+1', '2')
        self.store.finish_request('r1', 'completed', '답')
        self.store.add_system('clear-me', '시스템 기록')
        self.request('other', 'r2', '다른 질문', '다른 답')

        self.store.clear_conversation('clear-me')
        # 이미 지운 요청의 worker가 늦게 끝나도 UPDATE는 행을 되살리지 않는다.
        self.store.finish_request('r1', 'completed', '늦은 답')
        cleared = self.store.conversation('clear-me')
        self.assertEqual(cleared['id'], 'clear-me')
        self.assertEqual(cleared['title'], '유지할 제목')
        self.assertEqual(cleared['items'], [])
        self.assertEqual(self.store.context_turns('clear-me'), [])
        self.assertEqual(self.store.context_turns('other'), [('user', '다른 질문'), ('assistant', '다른 답')])
        self.assertEqual(self.store.setting('temp'), .9)

        self.store.close()
        self.store = Store(self.path)
        self.assertEqual(self.store.conversation('clear-me')['items'], [])
        self.assertEqual(self.store.context_turns('other'), [('user', '다른 질문'), ('assistant', '다른 답')])

    def test_duplicate_request_is_atomic(self):
        self.store.start_request('c', 'same', '첫 질문')
        before = len(self.store.conversation('c')['items'])
        with self.assertRaises(ValueError):
            self.store.start_request('c', 'same', '중복 질문')
        self.store.set_settings({'temp': .8})
        self.assertEqual(len(self.store.conversation('c')['items']), before)

    def test_first_message_replaces_both_supported_default_titles(self):
        for i, title in enumerate(('새 대화', '새 채팅')):
            cid = 'c' + str(i)
            self.store.create_conversation(cid, title)
            self.store.start_request(cid, 'r' + str(i), '첫 질문 ' + str(i))
            self.assertEqual(self.store.conversation(cid)['title'], '첫 질문 ' + str(i))

    def test_restart_marks_running_request_interrupted(self):
        self.store.start_request('c', 'r', '질문')
        self.store.set_running('r')
        self.store.update_text('r', '부분 답')
        self.store.close()
        self.store = Store(self.path)
        bot = self.store.conversation('c')['items'][1]
        self.assertEqual(bot['status'], 'interrupted')
        self.assertEqual(bot['text'], '부분 답')
        self.assertEqual(self.store.context_turns('c'), [])

    def test_local_import_is_once_and_never_overwrites_server_data(self):
        self.store.create_conversation('same', '서버 제목')
        old = [
            {'id': 'same', 'title': '덮어쓰기', 'items': []},
            {'id': 'new', 'title': '가져온 대화', 'contextStart': 0, 'items': [
                {'type': 'user', 'text': '질문'},
                {'type': 'bot', 'text': '답', 'complete': True, 'tools': []},
            ]},
        ]
        self.assertEqual(self.store.import_local(old), 1)
        self.assertEqual(self.store.conversation('same')['title'], '서버 제목')
        self.assertEqual(self.store.context_turns('new'), [('user', '질문'), ('assistant', '답')])
        self.assertEqual(self.store.import_local(old), 0)

    def test_malformed_local_import_does_not_leave_partial_data(self):
        old = [
            {'id': 'would-be-created', 'items': []},
            {'id': 'bad', 'items': [{'type': 'bot', 'tools': 'invalid'}]},
        ]
        with self.assertRaises(ValueError):
            self.store.import_local(old)
        self.assertIsNone(self.store.conversation('would-be-created'))
        self.assertFalse(self.store.setting('local_import_done', False))

    def test_resolve_export_and_saved_context(self):
        long_title = '긴제목' * 40
        self.store.create_conversation('exact-id', long_title)
        self.store.start_request('exact-id', 'r', '질문 ``` 포함')
        self.store.add_tool('r', 'calc', '```', {'result': '```'})
        self.store.finish_request('r', 'completed', '답', meta={'ctx': '저장 당시 실제 입력과 토큰'})
        self.assertEqual(self.store.resolve_conversation('exact-id'), 'exact-id')
        self.assertEqual(self.store.resolve_conversation(long_title), 'exact-id')
        self.assertEqual(self.store.last_context('exact-id'), '저장 당시 실제 입력과 토큰')

        markdown = self.store.export_conversation('exact-id')
        self.assertEqual(markdown['format'], 'md')
        self.assertLessEqual(len(markdown['filename'].encode('utf-8')), 183)
        self.assertIn('````text\n```\n````', markdown['content'])
        exported_json = self.store.export_conversation('exact-id', 'json')
        self.assertEqual(exported_json['format'], 'json')
        self.assertEqual(__import__('json').loads(exported_json['content'])['id'], 'exact-id')

        self.store.create_conversation('duplicate-1', '같은 제목')
        self.store.create_conversation('duplicate-2', '같은 제목')
        with self.assertRaisesRegex(ValueError, '여러 개'):
            self.store.resolve_conversation('같은 제목')
        with self.assertRaisesRegex(ValueError, '일치하는 대화'):
            self.store.resolve_conversation('없는 제목')


class FeedbackTests(unittest.TestCase):
    DECISION = {'label': 'search', 'scores': {'calc': 0, 'clock': 0, 'search': 1, 'none': 0},
                'abstained': False, 'backend': 'rules', 'calibrated': False, 'fallback': False}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'state.sqlite3')
        self.store = Store(self.path)
        self.store.start_request('c', 'r', '광합성은 어디에서 일어나?')
        self.store.add_tool('r', 'search', '광합성은 어디에서 일어나?',
                            [{'title': '광합성', 'text': '잎의 엽록체에서 일어난다', 'score': 31.0}])
        self.store.finish_request('r', 'completed', '뿌리에서 일어난다', meta={
            'mode': 'forced', 'decision': self.DECISION, 'ckpt': '/models/run26/best.pt'})

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def bot(self):
        return self.store.conversation('c')['items'][1]

    def test_verdict_is_saved_updated_cleared_and_shown_on_the_answer(self):
        self.assertIsNone(self.bot()['feedback'])
        self.assertEqual(self.store.set_feedback('r', 'read')['verdict'], 'read')
        self.store.close()
        self.store = Store(self.path)
        self.assertEqual(self.bot()['feedback']['verdict'], 'read')
        saved = self.store.set_feedback('r', 'route', 'calc')
        self.assertEqual((saved['verdict'], saved['expected_tool']), ('route', 'calc'))
        self.assertEqual(self.bot()['feedback']['expected_tool'], 'calc')
        self.assertIsNone(self.store.set_feedback('r', None))
        self.assertIsNone(self.bot()['feedback'])

    def test_invalid_verdicts_are_rejected_without_writing(self):
        cases = [(('r', 'great'), ValueError), (('r', 'route'), ValueError), (('r', 'route', 'web'), ValueError),
                 (('r', 'ok', 'calc'), ValueError), (('missing', 'ok'), KeyError)]
        for args, error in cases:
            with self.subTest(args=args), self.assertRaises(error):
                self.store.set_feedback(*args)
        self.store.start_request('c', 'stopped', '중단 질문')
        self.store.finish_request('stopped', 'interrupted', '부분')
        with self.assertRaisesRegex(ValueError, '완료된'):
            self.store.set_feedback('stopped', 'read')
        self.assertEqual(self.store.feedback_rows(), [])

    def test_clearing_the_conversation_removes_its_verdicts(self):
        self.store.set_feedback('r', 'retrieval')
        self.store.clear_conversation('c')
        self.assertEqual(self.store.feedback_rows(), [])

    def test_database_created_before_feedback_table_is_migrated(self):
        self.store.close()
        raw = sqlite3.connect(self.path)
        raw.executescript('DROP TABLE feedback; PRAGMA user_version=1;')
        raw.close()
        self.store = Store(self.path)
        self.assertEqual(self.store.db.execute('PRAGMA user_version').fetchone()[0], 3)
        self.assertEqual(self.bot()['text'], '뿌리에서 일어난다')
        self.assertEqual(self.store.set_feedback('r', 'ok')['verdict'], 'ok')

    def test_v2_feedback_table_migrates_to_v3_with_memo_and_schedule(self):
        self.store.set_feedback('r', 'route', 'calc', note='기존 판정')
        self.store.close()
        raw = sqlite3.connect(self.path)
        raw.executescript("""
            PRAGMA foreign_keys=OFF;
            CREATE TABLE fb_old(
              request_id TEXT PRIMARY KEY REFERENCES requests(id) ON DELETE CASCADE,
              verdict TEXT NOT NULL CHECK(verdict IN ('ok','route','retrieval','read')),
              expected_tool TEXT CHECK(expected_tool IS NULL OR expected_tool IN ('calc','clock','search','none')),
              note TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            INSERT INTO fb_old SELECT * FROM feedback;
            DROP TABLE feedback;
            ALTER TABLE fb_old RENAME TO feedback;
            PRAGMA user_version=2;
        """)
        raw.close()
        self.store = Store(self.path)
        self.assertEqual(self.store.db.execute('PRAGMA user_version').fetchone()[0], 3)
        self.assertEqual(self.bot()['feedback']['expected_tool'], 'calc')
        self.assertEqual(self.store.set_feedback('r', 'route', 'memo')['expected_tool'], 'memo')
        self.assertEqual(self.store.set_feedback('r', 'route', 'schedule')['expected_tool'], 'schedule')

    def test_export_writes_one_jsonl_row_per_verdict_without_touching_live_requests(self):
        self.store.set_feedback('r', 'route', 'none', note='상식은 외운 답이 낫다')
        self.store.start_request('c', 'live', '생성 중')
        self.store.set_running('live')
        out = os.path.join(self.tmp.name, 'feedback.jsonl')
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(export_feedback.main(['--db', self.path, '--out', out]), 0)
        rows = [json.loads(line) for line in Path(out).read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['q'], '광합성은 어디에서 일어나?')
        self.assertEqual(row['tool']['name'], 'search')
        self.assertEqual(row['tool']['result'][0]['title'], '광합성')
        self.assertEqual(row['answer'], '뿌리에서 일어난다')
        self.assertEqual((row['verdict'], row['expected_tool']), ('route', 'none'))
        self.assertEqual(row['decision']['label'], 'search')
        self.assertEqual((row['mode'], row['ckpt']), ('forced', '/models/run26/best.pt'))
        self.assertEqual(self.store.request_status('live'), 'running', 'export opens the DB read-only')
        with contextlib.redirect_stderr(io.StringIO()):
            export_feedback.main(['--db', self.path, '--out', out, '--verdict', 'read'])
        self.assertEqual(Path(out).read_text(encoding='utf-8'), '')


if __name__ == '__main__':
    unittest.main()
