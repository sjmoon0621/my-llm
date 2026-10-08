import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))
sys.path.insert(0, str(ROOT / 'src'))

import commands
from bpe import BPE, BYTE_TOK, EOT, UNK
from gen import GenerationCancelled, Streamer, checkpoint_tool_mode
from index import Passages, passages, top_passages
from loop import ContextBudgetError, Session, ToolProtocolError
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


class ScriptedLM:
    """호출별 출력과 정지 토큰을 지정하는 protocol LM 대역."""
    def __init__(self, mode, outputs, block=256):
        self.tool_mode = mode
        self.outputs = list(outputs)
        self.calls = []
        self.block = block
        self.ckpt = mode + '.pt'
        self.dev = 'cpu'
        self.tok = CharTokenizer()
        self.special = {'user': 1001, 'assistant': 1002, 'eot': 1003,
                        'tool': 1004, 'end': 1005, 'result': 1006}

    def info(self):
        return 'scripted-' + self.tool_mode

    def encode_chat(self, turns):
        raise AssertionError('protocol 모델은 encode_chat 텍스트 주입을 쓰면 안 된다')

    def generate(self, ids, n, stop=None, stop_state=None, cancel_event=None, **kwargs):
        if cancel_event is not None and cancel_event.is_set():
            from gen import GenerationCancelled
            raise GenerationCancelled()
        output, terminal = self.outputs.pop(0)
        self.calls.append(dict(ids=list(ids), n=n, stop=set(stop or ())))
        if stop_state is not None:
            stop_state.clear(); stop_state.update(token=None, exhausted=False)
        emitted = list(output[:n])
        yield from emitted
        if stop_state is not None:
            if len(output) < n and terminal in set(stop or ()):
                stop_state['token'] = terminal
            elif len(emitted) == n:
                stop_state['exhausted'] = True

    def decode(self, ids):
        return self.tok.decode(ids)


class ProtocolByteLM(ByteFallbackLM):
    def __init__(self, outputs, block=1024):
        super().__init__(block)
        self.tool_mode = 'forced'
        self.special = {'user': 300, 'assistant': 301, 'eot': 302,
                        'tool': 303, 'end': 304, 'result': 305}
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, ids, n, stop=None, **kwargs):
        self.calls.append(dict(ids=list(ids), n=n))
        yield from self.outputs.pop(0)[:n]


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

    def test_checkpoint_tool_mode_requires_complete_distinct_specials(self):
        special = {'user': 1, 'assistant': 2, 'eot': 3, 'tool': 4, 'end': 5, 'result': 6}
        self.assertEqual(checkpoint_tool_mode({}, {'user': 1, 'assistant': 2, 'eot': 3}, 10), 'legacy')
        self.assertEqual(checkpoint_tool_mode({'tool_mode': 'forced'}, special, 10), 'forced')
        self.assertEqual(checkpoint_tool_mode({'tool_mode': 'auto'}, special, 10), 'auto')
        with self.assertRaises(ValueError):
            checkpoint_tool_mode({'tool_mode': 'auto'}, dict(special, result=5), 10)
        with self.assertRaises(ValueError):
            checkpoint_tool_mode({'tool_mode': 'future'}, special, 10)

    def test_forced_protocol_separates_call_fields_and_preserves_tool_history(self):
        answer = [ord(c) for c in '답']
        lm = ScriptedLM('forced', [(answer, 1003)], block=256)
        sess = Session(lm, router=lambda *a, **k: 'none')
        sess.gen['n'] = 8
        sess.keep_turns = 1
        old_tool = {'name': 'search', 'arg': '질문',
                    'result': [{'title': '문서', 'text': '지문', 'score': 31.0}]}
        sess.set_history('c', [{'user': '예전 질문', 'assistant': '예전 답', 'tool': old_tool}])

        list(sess.step('새 질문', 'c'))
        sp, tok = lm.special, lm.tok
        expected = ([sp['user']] + tok.encode('예전 질문') + [sp['assistant'], sp['tool']]
                    + tok.encode('search') + tok.encode(' 질문') + [sp['end'], sp['result']]
                    + tok.encode('《문서》 지문') + [sp['end']] + tok.encode('예전 답') + [sp['eot']]
                    + [sp['user']] + tok.encode('새 질문') + [sp['assistant']])
        self.assertEqual(lm.calls[0]['ids'], expected)
        self.assertIn('<|tool|>search 질문<|end|><|result|>《문서》 지문<|end|>',
                      sess.last_for('c')['prompt_display'])

    def test_forced_protocol_injects_exact_call_result_and_reserves_answer_budget(self):
        lm = ScriptedLM('forced', [([ord('답')], 1003)], block=80)
        sess = Session(lm)
        sess.gen['n'] = 12
        events = list(sess.step('1+1 계산해줘'))
        tool = next(event for event in events if event[0] == 'tool')
        prompt = next(event[1] for event in events if event[0] == 'prompt')
        self.assertEqual(tool[1:4], ('calc', '1+1', '2'))
        self.assertLessEqual(prompt, 68)
        call = ([lm.special['tool']] + lm.tok.encode('calc') + lm.tok.encode(' 1+1')
                + [lm.special['end'], lm.special['result']] + lm.tok.encode('2') + [lm.special['end']])
        ids = lm.calls[0]['ids']
        self.assertTrue(any(ids[i:i + len(call)] == call for i in range(len(ids) - len(call) + 1)))
        self.assertEqual(lm.calls[0]['n'], 12)

    def test_protocol_search_trims_to_block_minus_generation_budget(self):
        passage = ('𠀋🙂한글' * 250)[:1000]
        search = lambda q, k: [('긴 문단', passage, 50.0)]
        answer = BPE([], [UNK, EOT] + BYTE_TOK).encode('답')
        lm = ProtocolByteLM([answer])
        sess = Session(lm, search)
        sess.gen['n'] = 300
        events = list(sess.step('희귀 문자와 이모지를 설명해줘'))
        result = next(event for event in events if event[0] == 'tool')[3][0][1]
        prompt = next(event[1] for event in events if event[0] == 'prompt')
        self.assertLessEqual(prompt, 724)
        self.assertLessEqual(prompt + 300, 1024)
        self.assertNotIn('\ufffd', result)

    def test_auto_protocol_handles_plain_answer_and_valid_call(self):
        plain = ScriptedLM('auto', [([ord('일')], None), ([ord(c) for c in '반답'], 1003)], block=128)
        plain_sess = Session(plain)
        plain_sess.gen['n'] = 12
        plain_events = list(plain_sess.step('안녕'))
        self.assertEqual(next(e for e in plain_events if e[0] == 'done')[1], '일반답')
        self.assertEqual(next(e for e in plain_events if e[0] == 'done')[2], 3)

        probe = ScriptedLM('auto', [], block=160)
        call = probe.tok.encode('calc') + probe.tok.encode(' 2+3')
        probe.outputs = [([probe.special['tool']], None), (call, probe.special['end']),
                         ([ord(c) for c in '결과는 5'], probe.special['eot'])]
        sess = Session(probe)
        sess.gen['n'] = 20
        events = list(sess.step('둘 더하기 셋'))
        self.assertEqual(next(e for e in events if e[0] == 'tool')[1:4], ('calc', '2+3', '5'))
        self.assertEqual(next(e for e in events if e[0] == 'done')[1], '결과는 5')

    def test_auto_protocol_rejects_wrong_stop_cap_and_disabled_tool_before_execution(self):
        for terminal in (1003, None):
            lm = ScriptedLM('auto', [], block=256)
            output = lm.tok.encode('calc 1+1')
            if terminal is None:
                output += lm.tok.encode('x' * (63 - len(output)))
            lm.outputs = [([lm.special['tool']], None), (output, terminal)]
            sess = Session(lm); sess.gen['n'] = 80
            with self.assertRaises(ToolProtocolError):
                list(sess.step('계산'))

        lm = ScriptedLM('auto', [], block=128)
        call = lm.tok.encode('calc 1+1')
        lm.outputs = [([lm.special['tool']], None), (call, lm.special['end'])]
        sess = Session(lm); sess.gen['n'] = 20; sess.tools['calc'] = False
        with mock.patch('loop.calc', side_effect=AssertionError('disabled calc executed')):
            with self.assertRaisesRegex(ToolProtocolError, '비활성화'):
                list(sess.step('계산'))

    def test_router_abstain_falls_back_and_metadata_is_kept(self):
        class Abstain:
            label = 'clock'; scores = {'calc': 0, 'clock': 1, 'search': 0, 'none': 0}
            abstained = True; backend = 'test'; calibrated = False; reason = 'low'; fallback = False
            def to_dict(self):
                return {k: getattr(self, k) for k in ('label', 'scores', 'abstained', 'backend',
                                                       'calibrated', 'reason', 'fallback')}

        lm = ScriptedLM('forced', [([ord('답')], 1003)], block=128)
        sess = Session(lm, router=lambda *a, **k: Abstain())
        sess.gen['n'] = 8
        events = list(sess.step('그냥 인사'))
        self.assertIsNone(next(e for e in events if e[0] == 'tool')[1])
        self.assertTrue(sess.last['decision']['abstained'])
        shown = commands.ctx(sess, lm)
        self.assertIn('분류 test → clock · abstained', shown)
        self.assertIn('분류 근거 low', shown)

    def test_router_and_execution_share_one_search_result(self):
        calls = []

        def search(query, k):
            calls.append((query, k))
            return [('문서', '지문', 30.0)]

        def router(msg, search=None, execution=None):
            self.assertEqual(search(msg, execution['rag_k'])[0][1], '지문')
            return 'search'

        lm = ScriptedLM('forced', [([ord('답')], 1003)], block=128)
        sess = Session(lm, search, router=router); sess.gen['n'] = 8
        events = list(sess.step('설명해줘'))
        self.assertEqual(calls, [('설명해줘', 1)])
        self.assertEqual(next(e for e in events if e[0] == 'tool')[1], 'search')

    def test_cancel_after_empty_generation_never_commits_history(self):
        event = threading.Event()
        auto = ScriptedLM('auto', [([], 1003)], block=128)
        sess = Session(auto); sess.gen['n'] = 8
        stream = sess.step('취소', cancel_event=event)
        self.assertEqual(next(stream)[0], 'tool')
        self.assertEqual(next(stream)[0], 'prompt')
        event.set()
        with self.assertRaises(GenerationCancelled):
            next(stream)
        self.assertEqual(sess.history, [])

        class EmptyLegacy(FakeLM):
            def generate(self, ids, **kwargs):
                if False:
                    yield None

        event = threading.Event()
        legacy = Session(EmptyLegacy()); legacy.gen['n'] = 8
        stream = legacy.step('취소', cancel_event=event)
        self.assertEqual(next(stream)[0], 'tool')
        self.assertEqual(next(stream)[0], 'prompt')
        event.set()
        with self.assertRaises(GenerationCancelled):
            next(stream)
        self.assertEqual(legacy.history, [])

    def test_legacy_first_turn_is_not_duplicated_when_switching_to_protocol(self):
        sess = Session(FakeLM())
        sess.gen['n'] = 8
        list(sess.step('첫 질문'))
        self.assertEqual(len(sess._records_for()), 1)

        protocol = ScriptedLM('forced', [([ord('답')], 1003)], block=128)
        sess.lm, sess.mode, sess.keep_turns = protocol, 'forced', 1
        list(sess.step('둘째 질문'))
        rendered = sess.last['prompt_display']
        self.assertEqual(rendered.count('<|user|>첫 질문'), 1)
        self.assertEqual(sess.history, [('user', '첫 질문'), ('assistant', '답'),
                                        ('user', '둘째 질문'), ('assistant', '답')])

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
            self.assertEqual(sess.mode, 'legacy')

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
