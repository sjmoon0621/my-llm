import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))
sys.path.insert(0, str(ROOT / 'src'))

import commands
from bpe import BPE, BYTE_TOK, EOT, UNK
from gen import Streamer
from index import Passages, passages, top_passages
from loop import ContextBudgetError, Session
from tools import calc, find_expr, route, wants_search


class CharTokenizer:
    byte_fallback = False
    vocab = []
    _byte_val = {}

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


class FakeLM:
    def __init__(self, block=64, ckpt='fake.pt'):
        self.block = block
        self.ckpt = ckpt
        self.dev = 'cpu'
        self.special = {'tool': 9}
        self.tok = CharTokenizer()

    def info(self):
        return 'fake'

    def encode_chat(self, turns):
        ids = []
        for role, text in turns:
            ids.append(1 if role == 'user' else 2)
            ids.extend(self.tok.encode(text))
            if role == 'assistant':
                ids.append(3)
        return ids + [2]

    def generate(self, ids, **kwargs):
        yield from self.tok.encode('답')

    def decode(self, ids):
        return self.tok.decode(ids)


class ByteFallbackLM:
    """v5 방식 byte fallback으로 실제 BPE 토큰 예산을 재는 작은 LM 대역."""
    def __init__(self, block=1024):
        self.block = block
        self.ckpt = 'byte-fallback-v5.pt'
        self.dev = 'cpu'
        self.special = {}
        self.tok = BPE([], [UNK, EOT] + BYTE_TOK)

    def encode_chat(self, turns):
        ids = []
        for role, text in turns:
            ids.append(0)  # role marker 한 토큰
            ids.extend(self.tok.encode(text))
            if role == 'assistant':
                ids.append(1)
        return ids + [0]   # assistant marker

    def generate(self, ids, **kwargs):
        yield from self.tok.encode('답')

    def decode(self, ids):
        return self.tok.decode(ids).replace(EOT, '')


class HarnessTests(unittest.TestCase):
    def test_router_preserves_sign_parentheses_and_avoids_dates(self):
        self.assertEqual(find_expr('-2+3 계산해줘'), '-2+3')
        self.assertEqual(find_expr('(2+3)*4 계산해줘'), '(2+3)*4')
        self.assertEqual(route('2026-09-18은 무슨 요일이야?'), None)
        self.assertEqual(route('크리스마스는 무슨 요일이야?'), None)
        self.assertEqual(route('지금 몇 시야?'), ('clock', ''))
        self.assertTrue(wants_search('광합성을 설명해줘'))

    def test_calc_routes_valid_but_failing_expressions_and_caps_growth(self):
        self.assertEqual(route('1/0 계산해줘'), ('calc', '1/0'))
        self.assertEqual(route('(9^64)^64 계산해줘'), ('calc', '(9^64)^64'))
        self.assertTrue(calc('1/0').startswith('계산 불가'))
        self.assertTrue(calc('(9^64)^64').startswith('계산 불가'))

    def test_passages_never_exceed_max_chars(self):
        chunks = passages('가' * 1000, max_chars=300)
        self.assertEqual([len(x) for x in chunks], [300, 300, 300, 100])
        self.assertTrue(all(len(x) <= 300 for x in chunks))

    def test_session_rejects_question_that_cannot_fit(self):
        sess = Session(FakeLM(block=24))
        sess.gen['n'] = 8
        with self.assertRaises(ContextBudgetError):
            list(sess.step('가' * 30))

    def test_search_passage_is_trimmed_by_final_token_budget(self):
        search = lambda q, k: [('제목', '가' * 100, 50.0)]
        sess = Session(FakeLM(block=48), search)
        sess.gen['n'] = 8
        events = list(sess.step('설명해줘', 'one'))
        tool = next(x for x in events if x[0] == 'tool')
        self.assertLess(len(tool[3][0][1]), 100)
        self.assertLessEqual(sess.last_for('one')['prompt_tokens'], 40)

    def test_1000_char_search_fits_1024_block_with_v5_byte_fallback(self):
        passage = ('𠀋🙂한글' * 250)[:1000]
        search = lambda q, k: [('긴 문단', passage, 50.0)]
        sess = Session(ByteFallbackLM(), search)
        sess.gen['n'] = 300
        sess.keep_turns = 1
        sess.set_history('c', [('user', '이전 질문' * 120), ('assistant', '이전 답' * 120)])

        events = list(sess.step('희귀 문자와 이모지를 설명해줘', 'c'))
        result = next(event for event in events if event[0] == 'tool')[3][0][1]
        last = sess.last_for('c')
        self.assertLessEqual(len(result), 1000)
        self.assertNotIn('\ufffd', result)
        self.assertEqual(last['turns_used'], 0, '검색 지문을 자르기 전에 오래된 이력을 제거한다')
        self.assertLessEqual(last['prompt_tokens'], 724)
        self.assertGreater(last['prompt_tokens'], 700)
        self.assertLessEqual(last['prompt_tokens'] + sess.gen['n'], 1024)

        with self.assertRaises(ContextBudgetError):
            list(sess.step('𠀋' * 300 + ' 설명해줘', 'too-long'))

    def test_top_passages_deduplicates_parent_and_legacy_index_is_identity(self):
        class FakeBM25:
            def search(self, terms, k):
                self.requested = k
                return [(1, 10.0), (0, 9.0), (2, 8.0), (3, 7.0)]

        bm = FakeBM25()
        ps = type('PS', (), {'parent': [0, 0, 1, 2]})()
        self.assertEqual(top_passages(bm, ps, ['검색'], 3), [(0, 10.0), (1, 8.0), (2, 7.0)])
        self.assertEqual(bm.requested, 12)

        with tempfile.TemporaryDirectory() as d:
            texts = ['첫 문단', '둘째 문단']
            encoded = [(text + '\n').encode('utf-8') for text in texts]
            offsets = [0]
            for value in encoded:
                offsets.append(offsets[-1] + len(value))
            import json
            import numpy as np
            Path(d, 'passages.txt').write_bytes(b''.join(encoded))
            np.savez(Path(d, 'passages.npz'), off=np.array(offsets), doc=np.array([0, 1]))
            Path(d, 'titles.json').write_text(json.dumps(['첫', '둘째'], ensure_ascii=False), encoding='utf-8')
            legacy = Passages(d)
            try:
                self.assertEqual(legacy.parent.tolist(), [0, 1])
                self.assertEqual(legacy[1], ('둘째', '둘째 문단'))
            finally:
                legacy.f.close()

    def test_histories_restore_once_and_remain_separate(self):
        sess = Session(FakeLM())
        sess.gen['n'] = 8
        list(sess.step('첫째', 'a'))
        list(sess.step('둘째', 'b'))
        self.assertEqual(sess.history_for('a')[0][1], '첫째')
        self.assertEqual(sess.history_for('b')[0][1], '둘째')

        restored = Session(FakeLM())
        self.assertTrue(restored.restore('a', [['user', '예전'], ['assistant', '답변']]))
        self.assertFalse(restored.restore('a', []))
        self.assertEqual(restored.history_for('a')[0][1], '예전')
        with self.assertRaises(ValueError):
            Session(FakeLM()).restore('bad', [['user', '미완료']])

    def test_history_commits_only_after_done_is_consumed(self):
        sess = Session(FakeLM())
        sess.gen['n'] = 8
        events = sess.step('전달 실패', 'broken')
        for event in events:
            if event[0] == 'done':
                break
        events.close()
        self.assertEqual(sess.history_for('broken'), [])
        list(sess.step('전달 성공', 'ok'))
        self.assertEqual(sess.history_for('ok')[0][1], '전달 성공')

    def test_context_uses_request_time_model_and_selected_turns(self):
        lm, sess = FakeLM(), Session(FakeLM())
        sess.lm = lm
        sess.gen['n'] = 8
        sess.keep_turns = 1
        list(sess.step('첫 질문', 'c'))
        list(sess.step('둘째 질문', 'c'))
        lm.block, lm.ckpt = 999, 'new-model.pt'
        shown = commands.ctx(sess, lm, 'c')
        self.assertIn('문맥 64', shown)
        self.assertIn('체크포인트 fake.pt', shown)
        self.assertIn('[사용자]\n첫 질문', shown)
        self.assertIn('[어시스턴트]\n답', shown)
        self.assertIn('[사용자]\n둘째 질문', shown)

    def test_streamer_matches_full_decode_for_byte_fallback(self):
        tok = BPE([], [UNK, EOT] + BYTE_TOK + ['a'])

        class ByteLM:
            def __init__(self):
                self.tok = tok

            def decode(self, ids):
                return tok.decode(ids).replace(EOT, '')

        ids = [tok.stoi['<0xED>'], tok.stoi['<0x95>'], tok.stoi['<0x9C>'], tok.stoi['a']]
        st = Streamer(ByteLM())
        parts = [st.feed(i) for i in ids] + [st.finish()]
        self.assertEqual(''.join(parts), '한a')
        self.assertNotIn('\ufffd', ''.join(parts))

    def test_commands_validate_ranges_and_accept_space_in_model_path(self):
        lm, sess = FakeLM(), Session(FakeLM())
        for line in ('/n -1', '/temp nan', '/rep 0', '/k 6'):
            with self.assertRaises(ValueError, msg=line):
                commands.apply(line, sess, lm)

        with tempfile.TemporaryDirectory(prefix='harness model ') as d:
            path = os.path.join(d, 'best model.pt')
            Path(path).touch()
            replacement = FakeLM(ckpt=path)
            with mock.patch.object(commands, 'LM', return_value=replacement) as load:
                got, _ = commands.apply('/model ' + path, sess, lm)
            self.assertIs(got, replacement)
            load.assert_called_once_with(path, 'cpu')
            self.assertEqual(sess.mode, 'forced')

    def test_state_and_custom_model_discovery_include_models(self):
        lm, sess = FakeLM(), Session(FakeLM())
        with tempfile.TemporaryDirectory() as d:
            nested = Path(d, 'plain-name', 'best.pt')
            nested.parent.mkdir()
            nested.touch()
            with mock.patch.object(commands._paths, 'config', return_value={'models_dir': d}), \
                    mock.patch.object(commands._paths, 'FROZEN', True):
                found = commands.models()
                state = commands.state(sess, lm)
            self.assertIn(str(nested), found)
            self.assertEqual(state['models'], found)
            self.assertTrue(state['ready'])


if __name__ == '__main__':
    unittest.main()
