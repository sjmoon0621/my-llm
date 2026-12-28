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
from bm25 import BM25, query_terms
from bpe import BPE, BYTE_TOK, EOT, UNK
from gen import GGUFLM, GenerationCancelled, LM, Streamer, _ckpt_name, _resolve_device, checkpoint_tool_mode
from index import Passages, passages, top_passages
from loop import ContextBudgetError, Session, ToolProtocolError
import retrieve
from tools import calc, compress_passage, find_expr, homonym_penalty, is_overview_query, looks_like_schedule_request, route, wants_search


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
        self.calls.append(dict(ids=list(ids), n=n, stop=set(stop or ()), kwargs=dict(kwargs)))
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

    def test_auto_protocol_streams_immediately_without_64_token_probe_buffer(self):
        class YieldTrackingLM(ScriptedLM):
            def __init__(self):
                super().__init__('auto', [([ord('첫')], None), ([ord('둘'), ord('셋')], 1003)], block=128)

        lm = YieldTrackingLM()
        sess = Session(lm)
        sess.gen['n'] = 80
        stream = sess.step('안녕')
        self.assertEqual(next(stream)[0], 'tool')
        self.assertEqual(next(stream)[0], 'prompt')
        first_tok = next(stream)
        self.assertEqual(first_tok, ('token', ord('첫')))
        # 첫 토큰을 내보낸 시점에 아직 두 번째 generate 호출(본문 스트리밍)은 시작 전이어야 한다.
        self.assertEqual(len(lm.calls), 1)
        rest = list(stream)
        self.assertEqual([e[1] for e in rest if e[0] == 'token'], [ord('둘'), ord('셋')])
        self.assertEqual(len(lm.calls), 2)
        self.assertEqual(lm.calls[1]['n'], 79)
        self.assertEqual(lm.calls[1]['kwargs'].get('seed_gen'), [ord('첫')])

    def test_forced_calc_uses_greedy_decoding_and_memo_never_falls_through_to_clock(self):
        lm = ScriptedLM('forced', [(list(map(ord, ' 2+2')), 1005), ([ord('4')], 1003)], block=128)
        sess = Session(lm, router=lambda *a, **k: 'calc')
        sess.gen.update(n=12, temp=0.8, top_k=40, rep=1.3)
        events = list(sess.step('둘 더하기 둘'))
        self.assertEqual(next(e for e in events if e[0] == 'tool')[1:4], ('calc', '2+2', '4'))
        self.assertEqual(lm.calls[0]['kwargs']['top_k'], 1)
        self.assertEqual(lm.calls[0]['kwargs']['rep'], 1.0)
        self.assertLessEqual(lm.calls[0]['kwargs']['temp'], 1e-3)

        # organizer 없이 memo/schedule이 라우팅돼도 clock()으로 오실행하지 않아야 한다.
        lm2 = ScriptedLM('forced', [([ord('답')], 1003)], block=128)
        sess2 = Session(lm2, router=lambda *a, **k: 'memo', organizer=None)
        sess2.tools['memo'] = True
        sess2.gen['n'] = 8
        with mock.patch('loop.clock', side_effect=AssertionError('clock must not run for memo')):
            events2 = list(sess2.step('메모해줘'))
        self.assertIsNone(next(e for e in events2 if e[0] == 'tool')[1])

        # auto 모드에서 organizer 없이 memo가 켜져 호출되면 ToolProtocolError로 차단한다.
        lm3 = ScriptedLM('auto', [([1004], None), (list(map(ord, 'memo add 테스트')), 1005)], block=128)
        sess3 = Session(lm3, organizer=None)
        sess3.tools['memo'] = True
        sess3.gen['n'] = 12
        with self.assertRaisesRegex(ToolProtocolError, '비활성화'):
            list(sess3.step('메모해줘'))

    def test_device_resolution_ckpt_name_and_gguf_close(self):
        with mock.patch('gen.torch.cuda.is_available', return_value=True):
            self.assertEqual(_resolve_device('cuda'), 'cuda')
            self.assertEqual(_resolve_device('cuda:0'), 'cuda:0')
        with mock.patch('gen.torch.cuda.is_available', return_value=False):
            self.assertEqual(_resolve_device('cuda'), 'cpu')
        self.assertEqual(_ckpt_name('/runs/32_sft-v2_400M_2ep/best.pt'), '32_sft-v2_400M_2ep')
        self.assertEqual(_ckpt_name('/runs/32_sft-v2_400M_2ep/last.pt'), '32_sft-v2_400M_2ep-last')
        self.assertEqual(_ckpt_name('/runs/32_sft-v2_400M_2ep/snap_5000.pt'), '32_sft-v2_400M_2ep-snap_5000')

        closed = []
        fake_gguf = object.__new__(GGUFLM)
        fake_gguf.llama = type('Llama', (), {'close': lambda self: closed.append(True)})()
        fake_gguf._kv = [1, 2, 3]
        fake_gguf.close()
        fake_gguf.close()
        self.assertEqual(closed, [True])
        self.assertIsNone(fake_gguf.llama)
        self.assertEqual(fake_gguf._kv, [])

    def test_models_discovery_includes_last_snap_gguf_and_resolve_model(self):
        with tempfile.TemporaryDirectory() as d:
            r31 = Path(d, '31_sft-v2_400M_2ep'); r31.mkdir()
            r32 = Path(d, '32_sft-v2_400M_2ep'); r32.mkdir()
            (r31 / 'best.pt').touch()
            (r32 / 'best.pt').touch()
            (r32 / 'last.pt').touch()
            (r32 / 'snap_5000.pt').touch()
            (r32 / 'model-q8_0.gguf').touch()
            (r32 / 'model-q8_0.meta.json').write_text('{}', encoding='utf-8')
            (r32 / 'orphan.gguf').touch()
            found = commands.models(d)
            basenames = [commands.model_label(p) for p in found]
            self.assertEqual(basenames, [
                '400M · SFT v2 (run31 · best)',
                '400M · SFT v2 (run32 · 5k)',
                '400M · SFT v2 (run32 · best)',
                '400M · SFT v2 (run32 · last)',
                '400M · SFT v2 (run32 · Q8)',
            ])
            self.assertEqual(commands.resolve_model('1', d), os.path.abspath(str(r31 / 'best.pt')))
            self.assertEqual(commands.resolve_model('last', d), os.path.abspath(str(r32 / 'last.pt')))
            self.assertEqual(commands.resolve_model('q8_0', d), os.path.abspath(str(r32 / 'model-q8_0.gguf')))
            self.assertEqual(commands.resolve_model('5k', d), os.path.abspath(str(r32 / 'snap_5000.pt')))
            with self.assertRaisesRegex(ValueError, '여러 모델'):
                commands.resolve_model('32_sft', d)

    def test_rl_checkpoint_discovery_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            runs_dir = Path(d, 'runs'); runs_dir.mkdir()
            (runs_dir / '28_400M_pretrain').mkdir()
            (runs_dir / '28_400M_pretrain' / 'best.pt').touch()
            r41 = runs_dir / '41_rlvr_grpo_400m'; r41.mkdir()
            (r41 / 'best.pt').touch()
            r42 = runs_dir / '42_rlaif_400m'; r42.mkdir()
            for fn in ('r1_best.pt', 'r2_best.pt', 'r3_best.pt'):
                (r42 / fn).touch()
            with mock.patch.object(commands._paths, 'ROOT', d), \
                    mock.patch.object(commands._paths, 'FROZEN', False):
                found = commands.models(str(runs_dir))
            labels = [commands.model_label(p) for p in found]
            self.assertEqual(labels, [
                '400M · RLVR GRPO (run41 · best)',
                '400M · RLAIF (run42 · R1 best)',
                '400M · RLAIF (run42 · R2 best)',
                '400M · RLAIF (run42 · R3 best)',
            ])

    def test_query_terms_compress_and_hybrid_relevance_mmap(self):
        import numpy as np
        # 조사·구어 질문어 제거 확인
        self.assertEqual(query_terms('서울에서 부산까지의 거리는 얼마나 돼?'), ['서울', '부산', '거리'])
        self.assertEqual(query_terms('광합성이 뭐야?'), ['광합', '합성'])
        self.assertEqual(query_terms('뭐야?'), [])

        # 문장 압축은 질문 관련 문장을 원래 순서로 고른다
        text = '첫 문장은 무관하다. 광합성은 엽록체에서 일어난다. 둘째도 무관하다. 엽록체는 빛에너지를 쓴다.'
        comp = compress_passage('광합성이 엽록체에서 일어나?', text, keep=2)
        self.assertEqual(comp, '광합성은 엽록체에서 일어난다. 엽록체는 빛에너지를 쓴다.')

        # Hybrid: float16 mmap 유지 · depth>N · 빈 문단 안전 · is_relevant RRF 문턱
        with tempfile.TemporaryDirectory() as d:
            vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16)
            np.save(os.path.join(d, 'vecs.npy'), vecs)

            class FakePS:
                titles = ['광합성', '빈문서']
                doc = np.array([0], dtype=np.int32)
                parent = np.array([0], dtype=np.int32)

                def __getitem__(self, i):
                    return ('광합성', '광합성은 식물의 엽록체에서 일어난다.')

            class FakeBM:
                def search(self, terms, k):
                    return [(0, 28.0)] if '광합' in terms else []

            class FakeSearch:
                bm = FakeBM()
                ps = FakePS()

                def title_matches(self, q):
                    return [0] if '광합성' in q else []

            class FakeEnc:
                def encode(self, texts, query):
                    return np.array([[1.0, 0.0]], dtype=np.float32) if '광합성' in texts[0] else np.array([[0.1, 0.1]], dtype=np.float32)

            hy = retrieve.Hybrid(FakeSearch(), encoder=FakeEnc(), vecs=d, depth=100)
            self.assertEqual(hy.vecs.dtype, np.float16, 'float16 mmap을 float32로 복사하지 않는다')
            hits = hy('광합성이 뭐야?', k=2)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0][0], '광합성')
            self.assertLess(hits[0][2], 1.0, 'RRF 점수는 1 미만이다')
            self.assertTrue(hy.is_relevant(hits, 25.0))

            # Session에서도 Hybrid.is_relevant와 rag_compress, search_assist off가 정상 동작한다
            lm = ScriptedLM('forced', [([ord('답')], 1003)], block=256)
            sess = Session(lm, hy)
            sess.gen['n'] = 12
            sess.rag_compress = 1
            events = list(sess.step('광합성이 뭐야?'))
            tool = next(e for e in events if e[0] == 'tool')
            self.assertEqual(tool[1], 'search')
            self.assertEqual(tool[3][0][0], '광합성')

            # chitchat(낮은 cosine, BM25 0)은 is_relevant=False
            low_hits = hy('심심해', k=2)
            self.assertFalse(hy.is_relevant(low_hits, 25.0))
            hy.close()

    def test_overview_lead_paragraph_and_primary_title_beat_homonym(self):
        import numpy as np
        self.assertTrue(is_overview_query('이재명은 누구야?', '이재명'))
        self.assertTrue(is_overview_query('도날드 트럼프는 누구야?', '도널드 트럼프'))
        self.assertTrue(is_overview_query('광합성이 뭐야?', '광합성'))
        self.assertFalse(is_overview_query('지미 카터는 언제 태어났어?', '지미 카터'))
        self.assertLess(homonym_penalty('이재명은 누구야?', '이재명 (1948년)'), 1.0)
        self.assertEqual(homonym_penalty('1948년생 이재명은 누구야?', '이재명 (1948년)'), 1.0)

        with tempfile.TemporaryDirectory() as d:
            vecs = np.array([[0.9, 0.0], [0.85, 0.0]], dtype=np.float16)
            np.save(os.path.join(d, 'vecs.npy'), vecs)

            class FakePS:
                titles = ['이재명 (1948년)', '이재명']
                doc = np.array([0, 1, 1], dtype=np.int32)
                parent = np.array([0, 1, 2], dtype=np.int32)
                rows = [
                    ('이재명 (1948년)', '이재명(1948년)은 기업인이다.'),
                    ('이재명', '이재명은 대한민국의 제21대 대통령이다.'),
                    ('이재명', '저서 목록: 이재명, 이재명, 이재명'),
                ]

                def __getitem__(self, i):
                    return self.rows[i]

            class FakeBM:
                def search(self, terms, k):
                    # BM25가 동명이인(0)과 저서목록 문단(2)을 더 높게 치는 상황
                    return [(0, 35.0), (2, 30.0), (1, 15.0)]

            class FakeSearch:
                bm = FakeBM()
                ps = FakePS()

                def title_matches(self, q):
                    return [1] if '이재명' in q else []

            class FakeEnc:
                def encode(self, texts, query):
                    return np.array([[1.0, 0.0]], dtype=np.float32)

            hy = retrieve.Hybrid(FakeSearch(), encoder=FakeEnc(), vecs=d, depth=10)
            hits = hy('이재명은 누구야?', k=2)
            self.assertEqual(hits[0][0], '이재명', '괄호 없는 대표 문서가 동명이인을 이긴다')
            self.assertIn('제21대 대통령', hits[0][1], '개요 질문은 저서 목록 대신 첫 문단을 반환한다')
            hy.close()

    def test_router_avoids_ranges_phones_and_supports_korean_arith_and_clock_particles(self):
        self.assertEqual(route('2024-2025 시즌 우승팀은?'), None)
        self.assertEqual(route('010-1234-5678로 전화해'), None)
        self.assertEqual(route('1-2학년 학생 수는?'), None)
        self.assertEqual(route('100-200원짜리 과자'), None)
        self.assertEqual(route('12 곱하기 34는?'), ('calc', '12*34'))
        self.assertEqual(calc('12*34'), '408')
        self.assertEqual(route('100 나누기 4 알려줘'), ('calc', '100/4'))
        self.assertEqual(route('오늘이 며칠이야?'), ('clock', ''))
        self.assertEqual(route('지금은 몇 시야?'), ('clock', ''))

    def test_system_prompt_prepends_only_when_supported(self):
        lm = ScriptedLM('forced', [([ord('응')], 1003)], block=256)
        lm.special['system'] = 1007
        sess = Session(lm, router=lambda *a, **k: 'none')
        sess.gen['n'] = 8
        sess.system_prompt = '반말로 답해.'
        list(sess.step('안녕'))
        expected_prefix = [1007] + lm.tok.encode('반말로 답해.') + [1001]
        self.assertEqual(lm.calls[0]['ids'][:len(expected_prefix)], expected_prefix)
        self.assertIn('<|system|>반말로 답해.', sess.last['prompt_display'])

        # <|system|>이 없는 구형 체크포인트에서는 조용히 생략한다
        old_lm = ScriptedLM('forced', [([ord('응')], 1003)], block=256)
        old_sess = Session(old_lm, router=lambda *a, **k: 'none')
        old_sess.gen['n'] = 8
        old_sess.system_prompt = '반말로 답해.'
        list(old_sess.step('안녕'))
        self.assertEqual(old_lm.calls[0]['ids'][0], old_lm.special['user'])
        self.assertNotIn('<|system|>', old_sess.last['prompt_display'])

    def test_pytorch_lm_kv_prefix_reuse_matches_fresh_forward(self):
        import torch
        from gen import LM
        from model_v2 import GPTv2

        torch.manual_seed(0)
        cfg = dict(arch='v2', n_layer=2, n_embd=32, n_head=4, block_size=64, vocab_size=64, qk_norm=True)
        model = GPTv2(cfg, drop=0.0).eval()
        lm = object.__new__(LM)
        lm.model, lm.cfg, lm.dev, lm.tdev, lm.block = model, cfg, 'cpu', 'cpu', 64
        lm.special = {'user': 1, 'assistant': 2, 'eot': 3, 'system': 4}
        lm._kv_ids, lm._kv_caches = [], None

        prefix = [4, 10, 11, 12, 1, 20, 21, 2]
        with torch.no_grad():
            st1 = lm._start()
            _ = lm._step(st1, prefix)
            # 1) prefix + [30] : KV prefix 재사용 경로
            st2 = lm._start()
            lg_reused = lm._step(st2, prefix + [30])
            # 2) 캐시 초기화 후 전체 재계산
            lm._kv_ids, lm._kv_caches = [], None
            st3 = lm._start()
            lg_fresh = lm._step(st3, prefix + [30])
        self.assertLess((lg_reused - lg_fresh).abs().max().item(), 1e-4)
        # 3) 앞부분 일부만 겹칠 때(분기)도 정확히 일치해야 한다
        with torch.no_grad():
            st4 = lm._start()
            lg_branch = lm._step(st4, prefix[:5] + [40, 41])
            lm._kv_ids, lm._kv_caches = [], None
            st5 = lm._start()
            lg_branch_fresh = lm._step(st5, prefix[:5] + [40, 41])
        self.assertLess((lg_branch - lg_branch_fresh).abs().max().item(), 1e-4)

    def test_resolve_hybrid_assets_prefers_400m_and_falls_back_to_75m(self):
        import numpy as np
        import retrieve
        with tempfile.TemporaryDirectory() as d:
            ck400 = os.path.join(d, 'b400.pt')
            ck75 = os.path.join(d, 'b75.pt')
            v400, v75 = os.path.join(d, 'e400'), os.path.join(d, 'c75')
            os.makedirs(v400)
            os.makedirs(v75)
            open(ck400, 'wb').write(b'x')
            open(ck75, 'wb').write(b'x')
            np.save(os.path.join(v400, 'vecs.npy'), np.zeros((3, 1024), dtype=np.float16))
            np.save(os.path.join(v75, 'vecs.npy'), np.zeros((3, 512), dtype=np.float16))

            class FakePS:
                titles = ['a', 'b', 'c']

            class FakeSearch:
                ps = FakePS()

            orig = retrieve.EMB_CANDIDATES
            try:
                retrieve.EMB_CANDIDATES = (('400M', ck400, v400), ('75M', ck75, v75))
                picked = retrieve.resolve_hybrid_assets(FakeSearch())
                self.assertEqual(picked, ('400M', ck400, v400))
                self.assertTrue(retrieve.hybrid_available(FakeSearch()))

                # 400M 자산이 없으면 75M으로 자동 폴백
                os.remove(ck400)
                picked2 = retrieve.resolve_hybrid_assets(FakeSearch())
                self.assertEqual(picked2, ('75M', ck75, v75))
                self.assertTrue(retrieve.hybrid_available(FakeSearch()))
            finally:
                retrieve.EMB_CANDIDATES = orig

    def test_resolve_followup_query_rewrites_anaphora_and_avoids_new_subjects(self):
        from tools import resolve_followup_query
        recs = [dict(user='도널드 트럼프는 누구야?', assistant='미국 대통령입니다.',
                     tool=dict(name='search', arg='도널드 트럼프는 누구야?',
                               result=[('도널드 트럼프 (정치인)', '미국 정치인이다.', 0.8)]))]
        self.assertEqual(resolve_followup_query('그 사람은 언제 태어났어?', recs), '도널드 트럼프 언제 태어났어?')
        self.assertEqual(resolve_followup_query('그의 고향은 어디야?', recs), '도널드 트럼프 고향은 어디야?')
        self.assertEqual(resolve_followup_query('그럼 언제 태어났어?', recs), '도널드 트럼프 언제 태어났어?')
        self.assertEqual(resolve_followup_query('배우자가 누구야?', recs), '도널드 트럼프 배우자가 누구야?')
        # 새 주어가 있거나 이미 주제어가 들어있거나 비검색 질의는 그대로 유지
        self.assertEqual(resolve_followup_query('그런데 세종대왕은 누구야?', recs), '그런데 세종대왕은 누구야?')
        self.assertEqual(resolve_followup_query('조 바이든은 몇 살이야?', recs), '조 바이든은 몇 살이야?')
        self.assertEqual(resolve_followup_query('프랑스의 수도는 어디야?', recs), '프랑스의 수도는 어디야?')
        self.assertEqual(resolve_followup_query('도널드 트럼프 나이는?', recs), '도널드 트럼프 나이는?')
        self.assertEqual(resolve_followup_query('고마워', recs), '고마워')
        self.assertEqual(resolve_followup_query('12 * 34', recs), '12 * 34')

        place_recs = [dict(user='서울은 어떤 도시야?', assistant='대한민국의 수도입니다.',
                           tool=dict(name='search', arg='서울', result=[('서울특별시', '수도다.', 0.85)]))]
        self.assertEqual(resolve_followup_query('거기 인구가 몇 명이야?', place_recs), '서울특별시 인구가 몇 명이야?')
        self.assertEqual(resolve_followup_query('면적은 얼마나 돼?', place_recs), '서울특별시 면적은 얼마나 돼?')

    def test_session_multiturn_followup_rewrites_search_query(self):
        seen_queries = []

        def fake_search(q, k=1):
            seen_queries.append(q)
            if '도널드 트럼프' in q:
                return [('도널드 트럼프', '1946년 6월 14일 뉴욕에서 태어났다.', 45.0)]
            return []

        lm = ScriptedLM('auto', [
            ([ord('응')], 1003),  # Turn 1: probe 안 부름 → search-assist 발동
            ([ord('답')], 1003),  # Turn 1: 검색 후 답변
            ([ord('응')], 1003),  # Turn 2: probe 안 부름 → search-assist 발동(후속 질의 보완)
            ([ord('답')], 1003),  # Turn 2: 검색 후 답변
        ], block=512)
        sess = Session(lm, search=fake_search)
        sess.keep_turns = 4
        sess.rag_min = 10.0
        list(sess.step('도널드 트럼프는 누구야?'))
        list(sess.step('그럼 언제 태어났어?'))
        self.assertEqual(seen_queries, ['도널드 트럼프는 누구야?', '도널드 트럼프 언제 태어났어?'])
        self.assertEqual(sess.last['arg'], '도널드 트럼프 언제 태어났어?')

    def test_hybrid_best_passage_picks_detail_paragraph_by_non_title_terms(self):
        import numpy as np
        import retrieve
        with tempfile.TemporaryDirectory() as d:
            np.save(os.path.join(d, 'vecs.npy'), np.array([[1.0, 0.0]], dtype=np.float16))

            class FakePS:
                titles = ['콘스탄티노스 미초타키스']
                doc = np.array([0, 0, 0], dtype=np.int32)
                rows = [
                    ('콘스탄티노스 미초타키스', '콘스탄티노스 미초타키스는 그리스의 정치인이다. 총리를 지냈다.'),
                    ('콘스탄티노스 미초타키스', '그는 군사 정권 시절 프랑스 파리로 망명하여 민주화 운동을 벌였다.'),
                    ('콘스탄티노스 미초타키스', '2017년 아테네에서 별세했다.'),
                ]

                def __getitem__(self, i):
                    return self.rows[i]

            class FakeBM:
                pass

            class FakeSearch:
                bm = FakeBM()
                ps = FakePS()

            class FakeEnc:
                def encode(self, texts, query):
                    return np.array([[1.0, 0.0]], dtype=np.float32)

            hy = retrieve.Hybrid(FakeSearch(), encoder=FakeEnc(), vecs=d, depth=10)
            # BM25가 짧은 첫 문단(0)을 최고점으로 골랐더라도, 비개요 질문의 핵심어('망명')가 있는 문단(1)을 선택해야 한다.
            p = hy.best_passage(0, '콘스탄티노스 미초타키스는 어디로 망명했어?', {0: 0})
            self.assertEqual(p, 1)
            # 반면 개요 질문은 여전히 첫 문단(0)을 선택한다.
            p_ov = hy.best_passage(0, '콘스탄티노스 미초타키스는 누구야?', {0: 1})
            self.assertEqual(p_ov, 0)
            hy.close()

    def test_cross_rerank_fusion_dedup_and_fallback(self):
        import numpy as np
        import retrieve

        class FakePassages:
            def __init__(self):
                self.titles = ['문서A', '문서B']
                self.doc = np.array([0, 0, 1], dtype=np.int32)
                self._items = [
                    ('문서A', '문서A 개요 문단이다.'),
                    ('문서A', '문서A의 설립 연도는 1995년이다.'),
                    ('문서B', '문서B의 설립 연도는 2001년이다.'),
                ]

            def __getitem__(self, i):
                return self._items[i]

        class FakeHybrid:
            def __init__(self):
                self.ps = FakePassages()
                self.closed = False

            def doc_passages(self, d):
                return [0, 1] if d == 0 else [2]

            def ranked(self, q):
                # 문서A(0)가 RRF 1등(0.032), 문서B(1)가 2등(0.016 -> rrf_norm=0.5)
                return [0, 1], {0: 0, 1: 2}, np.zeros(4), {0: 0.032, 1: 0.016}

            def is_relevant(self, hits, rag_min):
                return bool(hits) and rag_min <= 20.0

            def close(self):
                self.closed = True

        hy = FakeHybrid()
        # 같은 문서A 안에서 문단1(1995년)이 문단0(개요)보다 리랭커 점수 우세,
        # 문서B는 리랭커 점수가 +1.0 높지만 rrf_weight=4.0*(1.0-0.5)=+2.0 prior 덕분에 문서A 유지!
        def fake_scorer(q, pairs):
            out = []
            for t, x in pairs:
                if '1995년' in x:
                    out.append(2.0)
                elif t == '문서B':
                    out.append(3.0)
                else:
                    out.append(0.5)
            return out

        rr = retrieve.CrossRerank(hy, n_docs=2, per_doc=2, rrf_weight=4.0, scorer=fake_scorer)
        hits = rr('문서A 설립 연도는?', k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0][0], '문서A')
        self.assertIn('1995년', hits[0][1])
        self.assertEqual(hits[1][0], '문서B')
        self.assertTrue(rr.is_relevant(hits, 20.0))
        self.assertFalse(rr.is_relevant(hits, 25.0))

        # 리랭커가 압도적(+5.0)으로 확신하면 문서B가 역전 가능
        rr2 = retrieve.CrossRerank(
            hy, n_docs=2, per_doc=2, rrf_weight=4.0,
            scorer=lambda q, pairs: [7.0 if t == '문서B' else 1.0 for t, _ in pairs],
        )
        hits2 = rr2('문서B 질문', k=2)
        self.assertEqual(hits2[0][0], '문서B')
        rr.close()
        self.assertTrue(hy.closed)

    def test_min_p_filtering_and_minp_command(self):
        import math
        import torch

        lm = object.__new__(LM)
        lm.block = 32
        lm.cfg = {'vocab_size': 20}
        lm.tdev = torch.device('cpu')
        lm.special = {'eot': 1, 'user': 2}
        lm.ban = []
        lm._start = lambda: None
        base = torch.full((20,), -100.0)
        base[10] = math.log(0.80)
        base[11] = math.log(0.19)
        base[12] = math.log(0.01)
        lm._step = lambda st, cur: base.clone()

        seen = []
        real_multinomial = torch.multinomial

        def spy_multinomial(p, num_samples, *a, **k):
            seen.append(p.detach().clone())
            return real_multinomial(p, num_samples, *a, **k)

        with mock.patch('gen.torch.multinomial', side_effect=spy_multinomial):
            list(lm.generate([5], n=1, temp=1.0, top_k=50, rep=1.0, min_p=0.1))
            out_greedy = list(lm.generate([5], n=1, temp=1.0, top_k=1, rep=1.0, min_p=0.9))

        self.assertGreater(float(seen[0][10]), 0.0)
        self.assertGreater(float(seen[0][11]), 0.0)
        self.assertEqual(float(seen[0][12]), 0.0)
        self.assertEqual(out_greedy, [10])
        self.assertGreater(float(seen[1][10]), 0.0)

        sess = Session(ScriptedLM('auto', [], block=128))
        self.assertEqual(sess.gen, {'n': 300, 'temp': 0.3, 'top_k': 50, 'min_p': 0.08, 'rep': 1.2})
        commands.apply('/minp 0.05', sess, sess.lm)
        self.assertAlmostEqual(sess.gen['min_p'], 0.05)
        for bad in ('/minp 1.5', '/minp -0.1', '/minp'):
            with self.assertRaises(ValueError):
                commands.apply(bad, sess, sess.lm)
        self.assertEqual(
            commands.model_label('runs/42_rlaif_400m/sj-400m-rlaif-r2-q8_0.gguf'),
            '400M · RLAIF (run42 · R2 Q8)',
        )

    def test_cross_rerank_abstain_gate_and_lazy_init(self):
        import numpy as np

        class FakePassages:
            def __init__(self):
                self.titles = ['문서A', '문서B']
                self._items = [
                    ('문서A', '문서A의 설명이다.'),
                    ('문서B', '문서B의 설명이다.'),
                ]

            def __getitem__(self, i):
                return self._items[i]

        class FakeHybrid:
            def __init__(self):
                self.ps = FakePassages()

            def doc_passages(self, d):
                return [d]

            def ranked(self, q):
                return [0, 1], {0: 0, 1: 1}, np.zeros(2), {0: 0.032, 1: 0.016}

            def is_relevant(self, hits, rag_min):
                return bool(hits) and rag_min <= 20.0

            def close(self):
                pass

        hy = FakeHybrid()
        self.assertEqual(retrieve.RERANK_MIN_LOGIT, 0.0)
        rr_low = retrieve.CrossRerank(
            hy, n_docs=2, per_doc=1, rrf_weight=4.0,
            scorer=lambda q, pairs: [-0.5] * len(pairs), min_logit=0.0,
        )
        hits_low = rr_low('질문', k=2)
        self.assertFalse(rr_low.is_relevant(hits_low, 20.0))

        rr_high = retrieve.CrossRerank(
            hy, n_docs=2, per_doc=1, rrf_weight=4.0,
            scorer=lambda q, pairs: [0.5] * len(pairs), min_logit=0.0,
        )
        hits_high = rr_high('질문', k=2)
        self.assertTrue(rr_high.is_relevant(hits_high, 20.0))

        with tempfile.TemporaryDirectory() as d:
            emb_pt = Path(d, 'emb.pt'); emb_pt.write_bytes(b'x')
            rr_pt = Path(d, 'rr.pt'); rr_pt.write_bytes(b'x')
            enc = retrieve.Encoder(ckpt=str(emb_pt), device='cpu')
            self.assertIsNone(enc.model)
            self.assertIsNone(enc.tok)
            rr_lazy = retrieve.CrossRerank(hy, ckpt=str(rr_pt))
            self.assertIsNone(rr_lazy.model)
            self.assertIsNone(rr_lazy.tok)
            self.assertEqual(rr_lazy.min_logit, retrieve.RERANK_MIN_LOGIT)

    def test_wants_search_chitchat_and_schedule_misfire_guard(self):
        for q in (
            '너 이름이 뭐야?',
            '오늘 점심 메뉴 추천해줘',
            '기분 전환할 수 있는 거 뭐 없을까?',
            '로또 1등 번호 찍어줘',
        ):
            self.assertFalse(wants_search(q), msg=q)
        for q in (
            '1938년 개관한 사립 미술관 이름은?',
            '도널드 트럼프는 누구야?',
        ):
            self.assertTrue(wants_search(q), msg=q)

        self.assertTrue(looks_like_schedule_request('내일 오후 4시 포스터 발표 일정 추가해줘'))
        self.assertFalse(looks_like_schedule_request('오늘 저녁 뉴스 9시 톱기사 제목을 방송 전에 미리 정확히 적어 줘.'))

        lm = ScriptedLM('auto', [
            ([1004], None),
            (list(map(ord, 'schedule add 오늘 저녁 뉴스 9시')), 1005),
            ([ord('알')], None),
            ([ord('겠'), ord('어')], 1003),
        ], block=256)
        org = mock.Mock(side_effect=AssertionError('organizer must not be called'))
        sess = Session(lm, organizer=org)
        sess.gen['n'] = 64
        sess.tools['schedule'] = True
        sess.tools['search'] = False
        events = list(sess.step('오늘 저녁 뉴스 9시 톱기사 제목을 방송 전에 미리 정확히 적어 줘.'))
        org.assert_not_called()
        self.assertEqual(next(e for e in events if e[0] == 'tool'), ('tool', None, None, None))
        self.assertEqual(next(e for e in events if e[0] == 'done')[1], '알겠어')
        self.assertEqual(sess.last['decision']['blocked_tool'], 'schedule')
        self.assertEqual(sess.last['decision']['backend'], 'guard')
        self.assertEqual(lm.calls[2]['kwargs']['ban'], {1004})


if __name__ == '__main__':
    unittest.main()
