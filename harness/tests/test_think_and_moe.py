import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))
sys.path.insert(0, str(ROOT / 'src'))

import commands
import server
from bpe import BPE, BYTE_TOK, EOT, UNK
from gen import LM, checkpoint_think_mode
from loop import Session
from model_moe import GPTv2MoE
from store import Store


class CharTok:
    byte_fallback = False
    vocab = [chr(i) for i in range(128)] + ['<|user|>', '<|assistant|>', '<|eot|>', '<|tool|>', '<|end|>', '<|result|>', '<|think|>']
    _byte_val = {}

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


class ScriptedThinkLM:
    def __init__(self, outputs, tool_mode='auto', think_mode='adaptive', block=256):
        self.tool_mode = tool_mode
        self.think_mode = think_mode
        self.supports_think = True
        self.outputs = list(outputs)
        self.calls = []
        self.block = block
        self.ckpt = 'think.pt'
        self.dev = 'cpu'
        self.tok = CharTok()
        self.special = {
            'user': 1001, 'assistant': 1002, 'eot': 1003,
            'tool': 1004, 'end': 1005, 'result': 1006, 'think': 1007,
        }

    def info(self):
        return 'scripted-think'

    def generate(self, ids, n, stop=None, stop_state=None, cancel_event=None, ban=None, **kwargs):
        output, terminal = self.outputs.pop(0)
        self.calls.append(dict(ids=list(ids), n=n, stop=set(stop or ()), ban=set(ban or ()), kwargs=dict(kwargs)))
        if stop_state is not None:
            stop_state.clear()
            stop_state.update(token=None, exhausted=False)
        emitted = list(output[:n])
        yield from emitted
        if stop_state is not None:
            if len(output) < n and terminal in set(stop or ()):
                stop_state['token'] = terminal
            elif len(emitted) == n:
                stop_state['exhausted'] = True

    def decode(self, ids):
        return self.tok.decode(ids)


class ThinkAndMoETests(unittest.TestCase):
    def test_checkpoint_think_mode_validation(self):
        sp = {'think': 7, 'end': 8}
        self.assertEqual(checkpoint_think_mode({'think_mode': 'adaptive'}, sp, 10), 'adaptive')
        self.assertEqual(checkpoint_think_mode({'think_mode': 'off'}, sp, 10), 'off')
        self.assertEqual(checkpoint_think_mode({'think_mode': 'adaptive'}, {'think': 7, 'end': 7}, 10), 'off')
        self.assertEqual(checkpoint_think_mode({'think_mode': 'adaptive'}, {'think': 7}, 10), 'off')

    def test_auto_think_on_separates_events_and_excludes_think_from_history(self):
        sp = {'eot': 1003, 'end': 1005, 'think': 1007}
        lm = ScriptedThinkLM([
            ([sp['think']], None),              # _auto_turn 1-token probe
            ([ord('생')], None),                # inner peek
            ([ord('각')], sp['end']),           # rest of think -> <|end|>
            ([ord(c) for c in '\n최종답'], sp['eot']),
        ])
        sess = Session(lm)
        sess.gen['n'] = 20
        events = list(sess.step('질문', 'c'))
        th = lm.decode([e[1] for e in events if e[0] == 'think'])
        ans = lm.decode([e[1] for e in events if e[0] == 'token']).strip()
        done = next(e for e in events if e[0] == 'done')
        self.assertEqual(th, '생각')
        self.assertEqual(ans, '최종답')
        self.assertEqual(done[1], '최종답')
        self.assertEqual(done[2], 6)  # 2 think + 4 ans ('\n최종답')
        self.assertEqual(sess.last_for('c')['think'], '생각')
        self.assertEqual(sess.history_for('c'), [('user', '질문'), ('assistant', '최종답')])

    def test_auto_think_off_empty_block(self):
        sp = {'eot': 1003, 'end': 1005, 'think': 1007}
        lm = ScriptedThinkLM([
            ([sp['think']], None),              # _auto_turn probe -> <|think|>
            ([], sp['end']),                    # immediate <|end|> => Auto Thinking OFF
            ([ord(c) for c in '바로답'], sp['eot']),
        ])
        sess = Session(lm)
        sess.gen['n'] = 16
        events = list(sess.step('안녕', 'c'))
        self.assertEqual([e for e in events if e[0] == 'think'], [])
        self.assertEqual(next(e for e in events if e[0] == 'done')[1], '바로답')
        self.assertEqual(sess.last_for('c')['think'], '')

    def test_force_on_bans_end_on_first_token_and_force_off_prefills_empty_think(self):
        sp = {'eot': 1003, 'end': 1005, 'think': 1007}
        lm_on = ScriptedThinkLM([
            ([ord('답')], None),                # _auto_turn probe (ignored by force_on)
            ([ord('추')], None),                # first think token (ban={end})
            ([ord('론')], sp['end']),
            ([ord(c) for c in '\n결과'], sp['eot']),
        ])
        sess_on = Session(lm_on)
        sess_on.think = 'on'
        sess_on.gen['n'] = 16
        events_on = list(sess_on.step('문제', 'on'))
        self.assertIn(sp['end'], lm_on.calls[1]['ban'])
        self.assertEqual(sess_on.last_for('on')['think'], '추론')
        self.assertEqual(next(e for e in events_on if e[0] == 'done')[1], '결과')

        lm_off = ScriptedThinkLM([
            ([sp['think']], None),              # probe returned <|think|>, force_off overrides
            ([ord(c) for c in '단답'], sp['eot']),
        ])
        sess_off = Session(lm_off)
        sess_off.think = 'off'
        sess_off.gen['n'] = 16
        events_off = list(sess_off.step('문제', 'off'))
        self.assertEqual(lm_off.calls[1]['ids'][-2:], [sp['think'], sp['end']])
        self.assertEqual(next(e for e in events_off if e[0] == 'done')[1], '단답')
        self.assertEqual(sess_off.last_for('off')['think'], '')

    def test_auto_tool_call_then_think(self):
        sp = {'eot': 1003, 'end': 1005, 'tool': 1004, 'think': 1007}
        lm = ScriptedThinkLM([
            ([sp['tool']], None),
            ([ord(c) for c in 'calc 2+3'], sp['end']),
            ([sp['think']], None),              # peek inside _generate_with_think
            ([ord('확')], None),
            ([ord('인')], sp['end']),
            ([ord('5')], sp['eot']),
        ])
        sess = Session(lm)
        sess.gen['n'] = 20
        events = list(sess.step('2+3은?', 't'))
        self.assertEqual(next(e for e in events if e[0] == 'tool')[1:4], ('calc', '2+3', '5'))
        self.assertEqual(sess.last_for('t')['think'], '확인')
        self.assertEqual(next(e for e in events if e[0] == 'done')[1], '5')

    def test_think_command_and_server_sse_think_event(self):
        lm = ScriptedThinkLM([
            ([1007], None),
            ([ord('계')], None),
            ([ord('산')], 1005),
            ([ord('3')], 1003),
        ])
        sess = Session(lm)
        sess.gen['n'] = 16
        _, msg = commands.apply('/think on', sess, lm)
        self.assertIn('on', msg)
        self.assertEqual(sess.think, 'on')
        with self.assertRaises(ValueError):
            commands.apply('/think invalid', sess, lm)
        sess.think = 'auto'

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(os.path.join(tmp, 's.sqlite3'), dict(server.DEFAULTS))
            old = dict(server.S)
            server.S.update(store=store, lm=lm, sess=sess, tasks={}, stopping=False,
                            cfg={'models_dir': tmp, 'index_dir': tmp})
            try:
                raw = json.dumps({'msg': '질문', 'conversation_id': 'c1', 'request_id': 'r1'}).encode()
                wbuf = io.BytesIO()
                h = object.__new__(server.H)
                h.path, h.headers, h.rfile = '/api/chat', {'Content-Length': str(len(raw))}, io.BytesIO(raw)
                h.wfile = wbuf
                h.send_response = lambda *a, **k: None
                h.send_header = lambda *a, **k: None
                h.end_headers = lambda *a, **k: None
                h._watch_disconnect = lambda task: None
                h._chat(json.loads(raw))
                payload = wbuf.getvalue().decode('utf-8')
                ev_list = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith('data: ')]
                th_ev = [e['text'] for e in ev_list if e['type'] == 'think']
                done_ev = next(e for e in ev_list if e['type'] == 'done')
                self.assertEqual(''.join(th_ev), '계산')
                self.assertEqual(done_ev['think'], '계산')
            finally:
                store.close()
                server.S.clear()
                server.S.update(old)

    def test_lm_loads_bf16_v2_moe_and_rep_exempt(self):
        vocab = [UNK, EOT] + BYTE_TOK + [
            '<|user|>', '<|assistant|>', '<|tool|>', '<|result|>', '<|end|>', '<|think|>',
        ]
        vs = len(vocab)
        sp = {
            'eot': 1, 'user': vs - 6, 'assistant': vs - 5,
            'tool': vs - 4, 'result': vs - 3, 'end': vs - 2, 'think': vs - 1,
        }
        cfg = dict(
            arch='v2_moe', n_layer=2, n_embd=32, n_head=4, n_kv_head=4,
            block_size=32, vocab_size=vs, qk_norm=True, tie_emb=False,
            n_experts=8, top_k=2, expert_hidden=16, use_mtp=True, mtp_weight=0.1,
        )
        m = GPTv2MoE(cfg, drop=0.0, init_weights=True)
        sd = {k: (v.bfloat16() if v.is_floating_point() else v) for k, v in m.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            ck_p = os.path.join(tmp, 'tiny_moe.pt')
            torch.save({
                'cfg': cfg, 'model': sd, 'special': sp,
                'tool_mode': 'auto', 'think_mode': 'adaptive',
                'tokenizer': {'kind': 'bpe', 'merges': [], 'vocab': vocab},
            }, ck_p)
            lm = LM(ck_p, device='cpu')
            self.assertEqual(lm.tool_mode, 'auto')
            self.assertEqual(lm.think_mode, 'adaptive')
            self.assertTrue(lm.supports_think)
            self.assertIsNone(lm.model.mtp)

            # Verify rep_exempt skips penalizing exempt token IDs
            digit_tok = vocab.index('1') if '1' in vocab else 2
            alpha_tok = vocab.index('a') if 'a' in vocab else 3
            logits = torch.zeros(vs)
            logits[digit_tok] = 5.0
            logits[alpha_tok] = 5.0
            with mock.patch.object(lm, '_step', return_value=logits.clone()):
                # With rep_exempt={digit_tok}, digit keeps 5.0 while alpha drops to 5.0/2.0=2.5
                out = list(lm.generate([sp['user'], sp['assistant']], n=1, temp=1e-4, top_k=1,
                                       rep=2.0, seed_gen=[digit_tok, alpha_tok],
                                       rep_exempt={digit_tok}))
                self.assertEqual(out, [digit_tok])


if __name__ == '__main__':
    unittest.main()
