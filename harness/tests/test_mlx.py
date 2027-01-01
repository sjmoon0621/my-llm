"""순수 MLX 추론 엔진 (`gen_mlx.py`) · `to_mlx.py` · `model_moe.py` N=1 fast-path 회귀 테스트."""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))

from model_moe import GPTv2MoE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402

try:
    import mlx.core as mx
    HAS_MLX = True
except Exception:
    HAS_MLX = False


def _tiny_tok_and_special(vocab_size=256):
    vocab = [chr(ord('a') + (i % 26)) if i < 240 else f'<s{i}>' for i in range(vocab_size)]
    sp = {
        'system': 248, 'think': 249, 'user': 250, 'assistant': 251,
        'eot': 252, 'tool': 253, 'end': 254, 'result': 255,
    }
    return {'kind': 'bpe', 'vocab': vocab, 'merges': []}, sp


def _make_tiny_moe_pt(path, seed=7):
    cfg = {
        'arch': 'v2_moe', 'n_layer': 2, 'n_embd': 128, 'n_head': 4, 'n_kv_head': 2,
        'block_size': 128, 'vocab_size': 256, 'qk_norm': True, 'rope_theta': 10000.0,
        'n_experts': 8, 'top_k': 2, 'expert_hidden': 128, 'norm_topk_prob': True,
        'tie_emb': True, 'use_mtp': True, 'mtp_weight': 0.1, 'use_static_capacity': True,
    }
    torch.manual_seed(seed)
    m = GPTv2MoE(dict(cfg, use_static_capacity=False), drop=0.0)
    m.eval()
    tk, sp = _tiny_tok_and_special(256)
    torch.save({
        'cfg': cfg, 'model': m.state_dict(), 'tokenizer': tk, 'special': sp,
        'tool_mode': 'auto', 'think_mode': 'adaptive',
    }, path)
    return cfg, m


def _make_tiny_dense_pt(path, seed=11):
    cfg = {
        'arch': 'v2', 'n_layer': 2, 'n_embd': 128, 'n_head': 4, 'n_kv_head': 2,
        'block_size': 128, 'vocab_size': 256, 'qk_norm': True, 'rope_theta': 10000.0,
        'tie_emb': True,
    }
    torch.manual_seed(seed)
    m = GPTv2(cfg, drop=0.0)
    m.eval()
    tk, sp = _tiny_tok_and_special(256)
    torch.save({
        'cfg': cfg, 'model': m.state_dict(), 'tokenizer': tk, 'special': sp,
        'tool_mode': 'auto', 'think_mode': 'adaptive',
    }, path)
    return cfg, m


class TestMoEFastPath(unittest.TestCase):
    def test_n1_decode_matches_bmm(self):
        cfg = {
            'arch': 'v2_moe', 'n_layer': 2, 'n_embd': 64, 'n_head': 4, 'n_kv_head': 2,
            'block_size': 64, 'vocab_size': 128, 'qk_norm': True, 'rope_theta': 10000.0,
            'n_experts': 8, 'top_k': 2, 'expert_hidden': 64, 'norm_topk_prob': True,
            'tie_emb': True, 'use_mtp': False, 'use_static_capacity': False,
        }
        torch.manual_seed(3)
        m = GPTv2MoE(cfg, drop=0.0)
        m.eval()
        idx_full = torch.randint(0, 128, (1, 10))
        with torch.no_grad():
            lg_full, _ = m(idx_full)
            _, caches = m(idx_full[:, :-1], caches=m.empty_cache(), pos=0)
            lg_step, _ = m(idx_full[:, -1:], caches=caches, pos=9)
        diff = float((lg_full[0, -1] - lg_step[0, -1]).abs().max())
        self.assertLess(diff, 1e-5)
        self.assertEqual(int(lg_full[0, -1].argmax()), int(lg_step[0, -1].argmax()))


@unittest.skipUnless(HAS_MLX, 'mlx 미설치')
class TestPureMLX(unittest.TestCase):
    def test_moe_fp32_parity_and_kv_reuse(self):
        from gen import LM
        from gen_mlx import build_mlx_from_pt, save_mlx_bundle
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, 'moe.pt')
            _, m_pt = _make_tiny_moe_pt(pt_path)
            idx_np = np.array([[1, 5, 9, 12, 3, 7, 2]], dtype=np.int32)
            with torch.no_grad():
                lg_pt, _ = m_pt(torch.from_numpy(idx_np).long())
            mlx_m, meta = build_mlx_from_pt(pt_path, dtype='fp32', bits=None, keep_mtp=True, compile_decode=False)
            lg_mx, _ = mlx_m.forward(mx.array(idx_np))
            mx.eval(lg_mx)
            diff = float(np.abs(lg_pt.numpy() - np.array(lg_mx)).max())
            self.assertLess(diff, 1e-4)
            self.assertTrue(np.array_equal(lg_pt.numpy().argmax(-1), np.array(lg_mx).argmax(-1)))

            # Incremental decode parity (dynamic, static compiled, shapeless compiled + fused greedy)
            nxt = [14, 22, 8]
            with torch.no_grad():
                lg_full, _ = m_pt(torch.from_numpy(np.array([[1, 5, 9, 12, 3, 7, 2] + nxt])).long())
            for st_mode, comp in [(False, False), (True, True)]:
                ms, _ = build_mlx_from_pt(pt_path, dtype='fp32', bits=None, compile_decode=comp,
                                          use_static_kv_mask=st_mode)
                _, cs = ms.forward(mx.array(idx_np))
                pos = idx_np.shape[1]
                for t in nxt:
                    lgt, cs = ms.forward(mx.array([[t]], dtype=mx.int32), caches=cs, pos=pos)
                    pos += 1
                mx.eval(lgt)
                self.assertLess(float(np.abs(lg_full[0, -1].numpy() - np.array(lgt[0, -1])).max()), 1e-4)

                # fused forward_greedy_step matches argmax
                _, cs2 = ms.forward(mx.array(idx_np))
                pos2 = idx_np.shape[1]
                for t in nxt[:-1]:
                    _, cs2 = ms.forward(mx.array([[t]], dtype=mx.int32), caches=cs2, pos=pos2)
                    pos2 += 1
                g_tok, _ = ms.forward_greedy_step(mx.array([nxt[-1]], dtype=mx.int32), cs2, pos2)
                mx.eval(g_tok)
                self.assertEqual(int(g_tok.item()), int(lg_full[0, -1].argmax()))

            # Non-zero expert_bias top-k softmax parity
            with torch.no_grad():
                for blk in m_pt.blocks:
                    blk.ffn.expert_bias.copy_(torch.linspace(-0.5, 0.5, blk.ffn.n_experts))
                lg_bias_pt, _ = m_pt(torch.from_numpy(idx_np).long())
            pt_bias_path = os.path.join(td, 'moe_bias.pt')
            tk, sp = _tiny_tok_and_special(256)
            torch.save({'cfg': m_pt.cfg, 'model': m_pt.state_dict(), 'tokenizer': tk, 'special': sp}, pt_bias_path)
            mlx_b, _ = build_mlx_from_pt(pt_bias_path, dtype='fp32', bits=None, compile_decode=False)
            lg_bias_mx, _ = mlx_b.forward(mx.array(idx_np))
            mx.eval(lg_bias_mx)
            self.assertLess(float(np.abs(lg_bias_pt.numpy() - np.array(lg_bias_mx)).max()), 1e-4)

            # Prefix reuse & LM auto-dispatch
            b_dir = os.path.join(td, 'moe.mlx')
            save_mlx_bundle(b_dir, mlx_m, meta)
            lm = LM(b_dir, 'mlx')
            try:
                o1 = list(lm.generate([1, 5, 9, 12], n=8, temp=0.0, top_k=1, rep=1.0, stop={252}))
                o2 = list(lm.generate([1, 5, 9, 12, 3], n=8, temp=0.0, top_k=1, rep=1.0, stop={252}))
                lm_fresh = LM(b_dir, 'mlx')
                try:
                    o2_ref = list(lm_fresh.generate([1, 5, 9, 12, 3], n=8, temp=0.0, top_k=1, rep=1.0, stop={252}))
                finally:
                    lm_fresh.close()
                self.assertEqual(len(o1), 8)
                self.assertEqual(o2, o2_ref)
            finally:
                lm.close()

    def test_dense_fp32_parity(self):
        from gen_mlx import build_mlx_from_pt
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, 'dense.pt')
            _, m_pt = _make_tiny_dense_pt(pt_path)
            idx_np = np.array([[2, 4, 6, 8, 10]], dtype=np.int32)
            with torch.no_grad():
                lg_pt, _ = m_pt(torch.from_numpy(idx_np).long())
            mlx_m, _ = build_mlx_from_pt(pt_path, dtype='fp32', bits=None, compile_decode=False)
            lg_mx, _ = mlx_m.forward(mx.array(idx_np))
            mx.eval(lg_mx)
            self.assertLess(float(np.abs(lg_pt.numpy() - np.array(lg_mx)).max()), 1e-4)

    def test_quant4_bundle_mtp_kvbits_and_session(self):
        from gen import LM
        from gen_mlx import MLXLM, build_mlx_from_pt, save_mlx_bundle
        from loop import Session
        with tempfile.TemporaryDirectory() as td:
            pt_path = os.path.join(td, 'moe.pt')
            _make_tiny_moe_pt(pt_path)
            b_dir = os.path.join(td, 'moe_q4.mlx')
            mq, meta = build_mlx_from_pt(pt_path, dtype='fp16', bits=4, group_size=64, keep_mtp=True)
            save_mlx_bundle(b_dir, mq, meta)

            lm_std = LM(b_dir)  # 확장자 .mlx 자동 분기 확인
            lm_mtp = MLXLM(b_dir, use_mtp=True, compile_decode=False)
            try:
                self.assertIsInstance(lm_std, MLXLM)
                o_std = list(lm_std.generate([1, 5, 9, 12], n=16, temp=0.0, top_k=1, rep=1.0, stop={252}))
                o_mtp = list(lm_mtp.generate([1, 5, 9, 12], n=16, temp=0.0, top_k=1, rep=1.0, stop={252}))
                self.assertEqual(o_std, o_mtp)

                # kv_bits=8/4 smoke (hd=32 -> auto fallback gs=32)
                for kvb in (8, 4):
                    lm_kv = MLXLM(b_dir, kv_bits=kvb, kv_group_size=64, compile_decode=False)
                    try:
                        okv = list(lm_kv.generate([1, 5, 9, 12], n=8, temp=0.0, top_k=1, rep=1.0, stop={252}))
                        self.assertEqual(len(okv), 8)
                    finally:
                        lm_kv.close()

                # Session integration (adaptive think + rep_exempt)
                sess = Session(lm_std)
                sess.gen.update(n=6, temp=0.0, top_k=1, rep=1.2, rep_exempt_digits=True)
                ev = list(sess.step('hello'))
                self.assertTrue(any(e[0] == 'done' for e in ev))
            finally:
                lm_std.close()
                lm_mtp.close()


if __name__ == '__main__':
    unittest.main()
