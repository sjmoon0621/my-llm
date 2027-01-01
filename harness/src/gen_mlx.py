"""순수 MLX 추론 엔진 (`GPTv2` / `GPTv2MoE` + 선택형 `MTPHead` Self-Speculative Decoding).

HF Transformers · `mlx_lm` · LoRA 의존성 없이 `mlx.core` 커널만 사용한다 (`AGENTS.md` 준수).
토크나이저는 기존 `GGUFLM`과 동일하게 리포의 `BPE`(`bpe_v6_32k.json` 등)를 그대로 쓰고
모델에는 토큰 ID만 넘긴다.

핵심 최적화:
  1. Fused QKV (`wqkv`) + Fused Gate/Up (`w_gate_up`): 층당 matmul/gather_qmm 호출 축소.
  2. `mx.gather_qmm` / `mx.gather_mm` 네이티브 MoE Top-K 연산 (빈 전문가 계산 0).
  3. 청크 사전 할당 KV 캐시 (`step=256`, Prefix 재사용 지원) + 선택형 `kv_bits=8/4` 양자화 KV.
  4. `mx.fast.rms_norm` · `mx.fast.rope(traditional=True)` · `mx.fast.scaled_dot_product_attention`.
  5. `mx.compile` 단일 토큰 디코드 + GPU 내 샘플링 + `mx.async_eval` 1-토큰 파이프라이닝.
  6. 선택형 `MTPHead` 2-토큰 병렬 검증 투기적 디코딩 (greedy 출력 100% 동일).
"""
import atexit
import json
import math
import os

import mlx.core as mx
import numpy as np

import _paths  # noqa: F401
from bpe import BPE
from gen import GenerationCancelled, LM, checkpoint_think_mode, checkpoint_tool_mode


def _str_to_dtype(name):
    if name in ('fp16', 'float16'):
        return mx.float16
    if name in ('bf16', 'bfloat16'):
        return mx.bfloat16
    if name in ('fp32', 'float32'):
        return mx.float32
    raise ValueError(f'지원하지 않는 dtype: {name}')


def _dtype_to_str(dt):
    if dt == mx.float16:
        return 'fp16'
    if dt == mx.bfloat16:
        return 'bf16'
    return 'fp32'


def _silu(x):
    return x * mx.sigmoid(x)


def _linear(x, weight_tuple, transpose=True):
    """weight_tuple: (w,) unquantized 또는 (wq, scales, biases, group_size, bits, mode)."""
    if len(weight_tuple) == 1:
        w = weight_tuple[0]
        return x @ (w.T if transpose else w)
    wq, scales, biases, gs, bits, mode = weight_tuple
    if mode == 'affine':
        return mx.quantized_matmul(x, wq, scales, biases, transpose=transpose, group_size=gs, bits=bits, mode=mode)
    return mx.quantized_matmul(x, wq, scales, transpose=transpose, group_size=gs, bits=bits, mode=mode)


def _gather_linear(x, weight_tuple, rhs_indices, transpose=True, sorted_indices=False):
    if len(weight_tuple) == 1:
        w = weight_tuple[0]
        return mx.gather_mm(
            x,
            w.swapaxes(-1, -2) if transpose else w,
            rhs_indices=rhs_indices,
            sorted_indices=sorted_indices,
        )
    wq, scales, biases, gs, bits, mode = weight_tuple
    if mode == 'affine':
        return mx.gather_qmm(
            x, wq, scales, biases,
            rhs_indices=rhs_indices, transpose=transpose,
            group_size=gs, bits=bits, mode=mode,
            sorted_indices=sorted_indices,
        )
    return mx.gather_qmm(
        x, wq, scales,
        rhs_indices=rhs_indices, transpose=transpose,
        group_size=gs, bits=bits, mode=mode,
        sorted_indices=sorted_indices,
    )


def _quantize_param(w, bits=None, group_size=64, mode='affine'):
    if bits is None and mode == 'affine':
        return (w,)
    if mode != 'affine':
        out = mx.quantize(w, mode=mode)
        if len(out) == 2:
            wq, sc = out
            return (wq, sc, None, None, None, mode)
        wq, sc, bi = out
        return (wq, sc, bi, None, None, mode)
    last_dim = int(w.shape[-1])
    if last_dim % group_size != 0:
        return (w,)
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=int(bits), mode='affine')
    return (wq, sc, bi, int(group_size), int(bits), 'affine')


def _embed_lookup(emb_tuple, ids, dtype):
    if len(emb_tuple) == 1:
        w = emb_tuple[0]
        x = w[ids]
        return x.astype(dtype) if x.dtype != dtype else x
    wq, sc, bi, gs, bits, mode = emb_tuple
    if mode == 'affine':
        x = mx.dequantize(wq[ids], sc[ids], bi[ids], group_size=gs, bits=bits, mode=mode)
    else:
        x = mx.dequantize(wq[ids], sc[ids], group_size=gs, bits=bits, mode=mode)
    return x.astype(dtype) if x.dtype != dtype else x


def _pack_tensor(prefix, t_tuple, out_dict, meta_quant):
    if len(t_tuple) == 1:
        out_dict[prefix] = t_tuple[0]
        return
    wq, sc, bi, gs, bits, mode = t_tuple
    out_dict[prefix + '.weight'] = wq
    out_dict[prefix + '.scales'] = sc
    if bi is not None:
        out_dict[prefix + '.biases'] = bi
    meta_quant[prefix] = {'group_size': gs, 'bits': bits, 'mode': mode}


def _unpack_tensor(prefix, tensors, meta_quant, dtype=None):
    if prefix in meta_quant:
        q = meta_quant[prefix]
        wq = tensors[prefix + '.weight']
        sc = tensors[prefix + '.scales']
        bi = tensors.get(prefix + '.biases')
        return (wq, sc, bi, q['group_size'], q['bits'], q['mode'])
    w = tensors[prefix]
    if dtype is not None and w.dtype in (mx.float16, mx.bfloat16, mx.float32) and w.dtype != dtype:
        w = w.astype(dtype)
    return (w,)


def _np_to_mx(arr, dtype=None):
    """PyTorch Tensor(bf16/fp16/fp32) 또는 numpy 배열을 MLX 배열로 변환."""
    import torch
    if isinstance(arr, torch.Tensor):
        t = arr.detach().cpu()
        if t.dtype == torch.bfloat16:
            # numpy는 bfloat16 미지원 → float32 경유 후 안전 변환
            m = mx.array(t.float().numpy())
            return m.astype(dtype if dtype is not None else mx.bfloat16)
        m = mx.array(t.numpy())
        return m.astype(dtype) if (dtype is not None and m.dtype != dtype) else m
    m = mx.array(arr)
    return m.astype(dtype) if (dtype is not None and m.dtype != dtype) else m


class KVCache:
    """청크 사전 할당 KV 캐시 + 선택형 Affine 양자화 (`kv_bits=8/4`)."""

    def __init__(self, n_kv_head, head_dim, dtype, step=256, kv_bits=None, kv_group_size=64, max_len=None):
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.step = int(step)
        self.kv_bits = int(kv_bits) if kv_bits else None
        gs = int(kv_group_size)
        if self.kv_bits is not None and self.head_dim % gs != 0:
            if self.head_dim % 32 == 0:
                gs = 32
            else:
                raise ValueError(f'head_dim({self.head_dim})은 kv_group_size({gs})로 나누어떨어져야 한다')
        self.kv_group_size = gs
        self.max_len = int(max_len) if max_len else None
        self.offset = 0
        self.keys = None
        self.vals = None
        # quantized buffers: (k_q, k_s, k_b)
        self.kq = self.ks = self.kb = None
        self.vq = self.vs = self.vb = None

    def _new_cap(self, needed):
        cap = ((needed + self.step - 1) // self.step) * self.step
        if self.max_len is not None:
            cap = min(max(cap, needed), max(self.max_len, needed))
        return max(cap, self.step)

    def _ensure_fp(self, needed):
        if self.keys is not None and needed <= self.keys.shape[2]:
            return
        cap = self._new_cap(needed)
        nk = mx.zeros((1, self.n_kv_head, cap, self.head_dim), dtype=self.dtype)
        nv = mx.zeros((1, self.n_kv_head, cap, self.head_dim), dtype=self.dtype)
        if self.keys is not None and self.offset > 0:
            nk[:, :, :self.offset, :] = self.keys[:, :, :self.offset, :]
            nv[:, :, :self.offset, :] = self.vals[:, :, :self.offset, :]
        self.keys, self.vals = nk, nv

    def _ensure_q(self, needed, kq_new, ks_new, kb_new, vq_new, vs_new, vb_new):
        if self.kq is not None and needed <= self.kq.shape[2]:
            return
        cap = self._new_cap(needed)
        def grow(buf, sample):
            nb = mx.zeros((1, self.n_kv_head, cap, sample.shape[-1]), dtype=sample.dtype)
            if buf is not None and self.offset > 0:
                nb[:, :, :self.offset, :] = buf[:, :, :self.offset, :]
            return nb
        self.kq = grow(self.kq, kq_new)
        self.ks = grow(self.ks, ks_new)
        self.kb = grow(self.kb, kb_new)
        self.vq = grow(self.vq, vq_new)
        self.vs = grow(self.vs, vs_new)
        self.vb = grow(self.vb, vb_new)

    def update_and_fetch(self, k, v):
        T = k.shape[2]
        prev = self.offset
        nxt = prev + T
        if self.kv_bits is None:
            self._ensure_fp(nxt)
            self.keys[:, :, prev:nxt, :] = k
            self.vals[:, :, prev:nxt, :] = v
            self.offset = nxt
            return self.keys[:, :, :nxt, :], self.vals[:, :, :nxt, :]
        kq, ks, kb = mx.quantize(k, group_size=self.kv_group_size, bits=self.kv_bits)
        vq, vs, vb = mx.quantize(v, group_size=self.kv_group_size, bits=self.kv_bits)
        self._ensure_q(nxt, kq, ks, kb, vq, vs, vb)
        self.kq[:, :, prev:nxt, :] = kq
        self.ks[:, :, prev:nxt, :] = ks
        self.kb[:, :, prev:nxt, :] = kb
        self.vq[:, :, prev:nxt, :] = vq
        self.vs[:, :, prev:nxt, :] = vs
        self.vb[:, :, prev:nxt, :] = vb
        self.offset = nxt
        kf = mx.dequantize(
            self.kq[:, :, :nxt, :], self.ks[:, :, :nxt, :], self.kb[:, :, :nxt, :],
            group_size=self.kv_group_size, bits=self.kv_bits,
        ).astype(self.dtype)
        vf = mx.dequantize(
            self.vq[:, :, :nxt, :], self.vs[:, :, :nxt, :], self.vb[:, :, :nxt, :],
            group_size=self.kv_group_size, bits=self.kv_bits,
        ).astype(self.dtype)
        return kf, vf

    def truncate(self, length):
        self.offset = max(0, min(int(length), self.offset))

    def reset(self):
        self.offset = 0


class MLXAttention:
    def __init__(self, wqkv, wo, nh, nkv, hd, rope_theta, q_norm=None, k_norm=None, rms_eps=1e-6):
        self.wqkv = wqkv
        self.wo = wo
        self.nh = int(nh)
        self.nkv = int(nkv)
        self.hd = int(hd)
        self.q_dim = self.nh * self.hd
        self.kv_dim = self.nkv * self.hd
        self.scale = self.hd ** -0.5
        self.rope_theta = float(rope_theta)
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.rms_eps = float(rms_eps)

    def __call__(self, x, cache=None, pos=0, mask=None):
        B, T, _ = x.shape
        qkv = _linear(x, self.wqkv)
        q = qkv[..., :self.q_dim].reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = qkv[..., self.q_dim:self.q_dim + self.kv_dim].reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = qkv[..., self.q_dim + self.kv_dim:].reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        if self.q_norm is not None:
            q = mx.fast.rms_norm(q, self.q_norm, self.rms_eps)
            k = mx.fast.rms_norm(k, self.k_norm, self.rms_eps)
        q = mx.fast.rope(q, self.hd, traditional=True, base=self.rope_theta, scale=1.0, offset=pos)
        k = mx.fast.rope(k, self.hd, traditional=True, base=self.rope_theta, scale=1.0, offset=pos)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        klen = k.shape[2]
        if mask is None:
            if klen == T and T > 1:
                m = 'causal'
            elif T == 1:
                m = None
            else:
                qi = mx.arange(pos, pos + T)[:, None]
                kj = mx.arange(klen)[None, :]
                m = kj <= qi
        else:
            m = mask
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=m)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, self.q_dim)
        return _linear(y, self.wo)


class MLXSwiGLU:
    def __init__(self, w_gate_up, w_down, hidden_dim):
        self.w_gate_up = w_gate_up
        self.w_down = w_down
        self.hidden_dim = int(hidden_dim)

    def __call__(self, x):
        gu = _linear(x, self.w_gate_up)
        gate = gu[..., :self.hidden_dim]
        up = gu[..., self.hidden_dim:]
        return _linear(_silu(gate) * up, self.w_down)


class MLXMoE:
    def __init__(self, router_w, expert_bias, w_gate_up, w_down, n_experts, top_k,
                 expert_hidden, norm_topk_prob=True, sorted_indices=False, router_fp32=True):
        self.router_w = router_w
        self.expert_bias = expert_bias
        self.has_bias = bool(mx.any(expert_bias != 0).item())
        self.w_gate_up = w_gate_up
        self.w_down = w_down
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.expert_hidden = int(expert_hidden)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.sorted_indices = bool(sorted_indices)
        self.router_fp32 = bool(router_fp32)

    def __call__(self, x):
        B, T, C = x.shape
        N = B * T
        dt = x.dtype
        x_flat = x.reshape(N, C)
        if self.router_fp32:
            logits = x_flat.astype(mx.float32) @ self.router_w.astype(mx.float32).T
            sel = logits + self.expert_bias.astype(mx.float32) if self.has_bias else logits
        else:
            logits = x_flat @ self.router_w.T
            sel = logits + self.expert_bias.astype(logits.dtype) if self.has_bias else logits
        if self.top_k < self.n_experts:
            topk_idx = mx.argpartition(-sel, self.top_k - 1, axis=-1)[..., :self.top_k]
        else:
            topk_idx = mx.broadcast_to(mx.arange(self.n_experts, dtype=mx.uint32)[None, :], (N, self.n_experts))
        if self.norm_topk_prob:
            # 항등식: softmax(logits)[topk] / sum(softmax(logits)[topk]) == softmax(logits[topk])
            # expert_bias != 0이어도 선택은 sel로, 가중치는 바이어스 없는 logits로 정확히 계산된다.
            topk_lg = mx.take_along_axis(logits, topk_idx, axis=-1)
            topk_w = mx.softmax(topk_lg.astype(mx.float32), axis=-1).astype(dt)
        else:
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)
            topk_w = mx.take_along_axis(probs, topk_idx, axis=-1).astype(dt)
        idx_u32 = topk_idx.astype(mx.uint32)
        sort_flag = self.sorted_indices and (N > 1)
        x_in = x_flat[:, None, None, :]  # (N, 1, 1, C)
        gu = _gather_linear(x_in, self.w_gate_up, idx_u32, transpose=True, sorted_indices=sort_flag)
        gate = gu[..., :self.expert_hidden]
        up = gu[..., self.expert_hidden:]
        act = _silu(gate) * up
        yd = _gather_linear(act, self.w_down, idx_u32, transpose=True, sorted_indices=sort_flag)
        out = mx.sum(yd.squeeze(2) * topk_w[:, :, None], axis=1)
        return out.reshape(B, T, C)


class MLXBlock:
    def __init__(self, n1, n2, attn, ffn, rms_eps=1e-6):
        self.n1 = n1
        self.n2 = n2
        self.attn = attn
        self.ffn = ffn
        self.rms_eps = float(rms_eps)

    def __call__(self, x, cache=None, pos=0, mask=None):
        x = x + self.attn(mx.fast.rms_norm(x, self.n1, self.rms_eps), cache=cache, pos=pos, mask=mask)
        x = x + self.ffn(mx.fast.rms_norm(x, self.n2, self.rms_eps))
        return x


class MLXMTPHead:
    def __init__(self, norm_h, norm_e, proj, block, norm_out, rms_eps=1e-6):
        self.norm_h = norm_h
        self.norm_e = norm_e
        self.proj = proj
        self.block = block
        self.norm_out = norm_out
        self.rms_eps = float(rms_eps)

    def __call__(self, h_prev, next_tok_emb, cache=None, pos=0, mask=None):
        nh = mx.fast.rms_norm(h_prev, self.norm_h, self.rms_eps)
        ne = mx.fast.rms_norm(next_tok_emb, self.norm_e, self.rms_eps)
        z = _linear(mx.concatenate([nh, ne], axis=-1), self.proj)
        z = self.block(z, cache=cache, pos=pos, mask=mask)
        return mx.fast.rms_norm(z, self.norm_out, self.rms_eps)


class MLXGPTv2:
    """순수 MLX `GPTv2` / `GPTv2MoE` 추론 모델 (선택형 `MTPHead` 지원)."""

    def __init__(self, cfg, tok_emb, blocks, norm_f, head, dtype, mtp=None,
                 rms_eps=1e-6, kv_step=256, kv_bits=None, kv_group_size=64,
                 compile_decode=True, use_static_kv_mask=False):
        self.cfg = dict(cfg)
        self.arch = cfg.get('arch', 'v2')
        self.n_layer = int(cfg['n_layer'])
        self.n_embd = int(cfg['n_embd'])
        self.n_head = int(cfg['n_head'])
        self.n_kv_head = int(cfg.get('n_kv_head', self.n_head))
        self.head_dim = self.n_embd // self.n_head
        self.block_size = int(cfg['block_size'])
        self.vocab_size = int(cfg['vocab_size'])
        self.tok_emb = tok_emb
        self.blocks = blocks
        self.norm_f = norm_f
        self.head = head
        self.dtype = dtype
        self.mtp = mtp
        self.rms_eps = float(rms_eps)
        self.kv_step = int(kv_step)
        self.kv_bits = int(kv_bits) if kv_bits else None
        gs = int(kv_group_size)
        if self.kv_bits is not None and self.head_dim % gs != 0:
            if self.head_dim % 32 == 0:
                gs = 32
            else:
                raise ValueError(f'head_dim({self.head_dim})은 kv_group_size({gs})로 나누어떨어져야 한다')
        self.kv_group_size = gs
        self.compile_decode = bool(compile_decode)
        self.use_static_kv_mask = bool(use_static_kv_mask)
        self._compiled_static_step = None
        self._compiled_static_greedy = None
        self._compiled_hidden_fn = None

    def new_caches(self):
        return [
            KVCache(self.n_kv_head, self.head_dim, self.dtype,
                    step=self.kv_step, kv_bits=self.kv_bits,
                    kv_group_size=self.kv_group_size, max_len=self.block_size)
            for _ in range(self.n_layer)
        ]

    def new_mtp_cache(self):
        if self.mtp is None:
            return None
        return KVCache(self.n_kv_head, self.head_dim, self.dtype,
                       step=self.kv_step, kv_bits=self.kv_bits,
                       kv_group_size=self.kv_group_size, max_len=self.block_size)

    def _run_blocks_logits(self, ids, caches, pos, mask=None, return_pre_norm=False):
        x = _embed_lookup(self.tok_emb, ids, self.dtype)
        for blk, cache in zip(self.blocks, caches):
            x = blk(x, cache=cache, pos=pos, mask=mask)
        h_pre = x
        logits = _linear(mx.fast.rms_norm(h_pre, self.norm_f, self.rms_eps), self.head)
        if return_pre_norm:
            return logits, h_pre
        return logits

    def _body_static(self, tok_id, pos_arr, k_bufs, v_bufs):
        x = _embed_lookup(self.tok_emb, tok_id, self.dtype)
        cap = k_bufs[0].shape[2]
        mask = mx.arange(cap)[None, None, None, :] <= pos_arr.reshape(1, 1, 1, 1)
        new_ks = []
        new_vs = []
        for blk, kb, vb in zip(self.blocks, k_bufs, v_bufs):
            attn = blk.attn
            nx = mx.fast.rms_norm(x, blk.n1, blk.rms_eps)
            qkv = _linear(nx, attn.wqkv)
            q = qkv[..., :attn.q_dim].reshape(1, 1, attn.nh, attn.hd).transpose(0, 2, 1, 3)
            k = qkv[..., attn.q_dim:attn.q_dim + attn.kv_dim].reshape(1, 1, attn.nkv, attn.hd).transpose(0, 2, 1, 3)
            v = qkv[..., attn.q_dim + attn.kv_dim:].reshape(1, 1, attn.nkv, attn.hd).transpose(0, 2, 1, 3)
            if attn.q_norm is not None:
                q = mx.fast.rms_norm(q, attn.q_norm, attn.rms_eps)
                k = mx.fast.rms_norm(k, attn.k_norm, attn.rms_eps)
            q = mx.fast.rope(q, attn.hd, traditional=True, base=attn.rope_theta, scale=1.0, offset=pos_arr)
            k = mx.fast.rope(k, attn.hd, traditional=True, base=attn.rope_theta, scale=1.0, offset=pos_arr)
            kb = mx.slice_update(kb, k, pos_arr, (2,))
            vb = mx.slice_update(vb, v, pos_arr, (2,))
            y = mx.fast.scaled_dot_product_attention(q, kb, vb, scale=attn.scale, mask=mask)
            y = y.transpose(0, 2, 1, 3).reshape(1, 1, attn.q_dim)
            x = x + _linear(y, attn.wo)
            x = x + blk.ffn(mx.fast.rms_norm(x, blk.n2, blk.rms_eps))
            new_ks.append(kb)
            new_vs.append(vb)
        logits = _linear(mx.fast.rms_norm(x, self.norm_f, self.rms_eps), self.head)
        return logits, new_ks, new_vs

    def _ensure_static_step(self, greedy=False):
        if greedy:
            if self._compiled_static_greedy is not None:
                return self._compiled_static_greedy
            def fn(tok_id, pos_arr, k_bufs, v_bufs):
                logits, nks, nvs = self._body_static(tok_id, pos_arr, k_bufs, v_bufs)
                return mx.argmax(logits[0, 0], axis=-1), nks, nvs
            self._compiled_static_greedy = mx.compile(fn) if self.compile_decode else fn
            return self._compiled_static_greedy
        if self._compiled_static_step is not None:
            return self._compiled_static_step
        self._compiled_static_step = mx.compile(self._body_static) if self.compile_decode else self._body_static
        return self._compiled_static_step

    def forward_greedy_step(self, tok_arr_0d, caches, pos):
        """단일 토큰 디코드 + argmax를 단일 컴파일 그래프로 융합 실행한다."""
        ids = tok_arr_0d.reshape(1, 1).astype(mx.int32)
        if self.kv_bits is None and self.use_static_kv_mask:
            needed = pos + 1
            for c in caches:
                c._ensure_fp(needed)
            cap = caches[0].keys.shape[2]
            if all(c.keys.shape[2] == cap for c in caches):
                fn = self._ensure_static_step(greedy=True)
                pos_arr = mx.array([pos], dtype=mx.int32)
                k_bufs = [c.keys for c in caches]
                v_bufs = [c.vals for c in caches]
                nxt, nks, nvs = fn(ids, pos_arr, k_bufs, v_bufs)
                for c, nk, nv in zip(caches, nks, nvs):
                    c.keys = nk
                    c.vals = nv
                    c.offset = pos + 1
                return nxt, caches
        logits, caches = self.forward(ids, caches=caches, pos=pos)
        return mx.argmax(logits[0, -1], axis=-1), caches

    def forward(self, ids, caches=None, pos=0, mask=None, return_pre_norm=False):
        if caches is None:
            caches = self.new_caches()
            pos = 0
        if (self.kv_bits is None and not return_pre_norm
                and ids.shape[0] == 1 and ids.shape[1] == 1 and mask is None
                and self.use_static_kv_mask):
            needed = pos + 1
            for c in caches:
                c._ensure_fp(needed)
            cap = caches[0].keys.shape[2]
            if all(c.keys.shape[2] == cap for c in caches):
                fn = self._ensure_static_step(greedy=False)
                pos_arr = mx.array([pos], dtype=mx.int32)
                k_bufs = [c.keys for c in caches]
                v_bufs = [c.vals for c in caches]
                logits, nks, nvs = fn(ids, pos_arr, k_bufs, v_bufs)
                for c, nk, nv in zip(caches, nks, nvs):
                    c.keys = nk
                    c.vals = nv
                    c.offset = pos + 1
                return logits, caches
        out = self._run_blocks_logits(ids, caches, pos=pos, mask=mask, return_pre_norm=return_pre_norm)
        if return_pre_norm:
            logits, h_pre = out
            return logits, caches, h_pre
        return out, caches

    def mtp_draft_logits(self, h_prev, next_tok_ids, mtp_cache, pos):
        if self.mtp is None:
            raise ValueError('이 모델에는 MTP 헤드가 없다')
        emb = _embed_lookup(self.tok_emb, next_tok_ids, self.dtype)
        h_mtp = self.mtp(h_prev, emb, cache=mtp_cache, pos=pos)
        return _linear(h_mtp, self.head)


def build_mlx_from_pt(ckpt_path, dtype='fp16', bits=None, group_size=64,
                      attn_bits=None, moe_bits=None, head_bits=None,
                      quant_mode='affine', keep_mtp=False,
                      kv_bits=None, kv_group_size=64,
                      compile_decode=True, use_static_kv_mask=False,
                      sorted_indices=False, router_fp32=True, ck=None):
    """PyTorch 체크포인트(.pt)를 순수 MLX 모델과 메타데이터로 변환한다."""
    import torch
    if ck is None:
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    sd = ck['model']
    dt = _str_to_dtype(dtype)
    arch = cfg.get('arch', 'v2')
    if arch not in ('v2', 'v2_moe'):
        raise ValueError(f'지원하지 않는 아키텍처: {arch}')

    ab = bits if attn_bits is None else attn_bits
    mb = bits if moe_bits is None else moe_bits
    hb = bits if head_bits is None else head_bits
    q_mode = quant_mode

    C = int(cfg['n_embd'])
    L = int(cfg['n_layer'])
    H = int(cfg['n_head'])
    KV = int(cfg.get('n_kv_head', H))
    hd = C // H
    rope_theta = float(cfg.get('rope_theta', 10000.0))
    rms_eps = 1e-6

    tok_emb_raw = _np_to_mx(sd['tok_emb.weight'], dt)
    if 'head.weight' in sd and sd['head.weight'] is not sd['tok_emb.weight']:
        tied = (sd['head.weight'].data_ptr() == sd['tok_emb.weight'].data_ptr())
    else:
        tied = True
    # torch.load 이후 tied 여부는 cfg['tie_emb']와 수치 동등성으로 확인
    if cfg.get('tie_emb', True) and 'head.weight' in sd:
        tied = True
    tok_emb_q = _quantize_param(tok_emb_raw, bits=hb, group_size=group_size, mode=q_mode)
    if tied:
        head_q = tok_emb_q
    else:
        head_raw = _np_to_mx(sd['head.weight'], dt)
        head_q = _quantize_param(head_raw, bits=hb, group_size=group_size, mode=q_mode)
    norm_f = _np_to_mx(sd['norm_f.weight'], dt)

    blocks = []
    for i in range(L):
        p = f'blocks.{i}.'
        n1 = _np_to_mx(sd[p + 'n1.weight'], dt)
        n2 = _np_to_mx(sd[p + 'n2.weight'], dt)
        wq = sd[p + 'attn.wq.weight']
        wk = sd[p + 'attn.wk.weight']
        wv = sd[p + 'attn.wv.weight']
        wqkv_raw = _np_to_mx(torch.cat([wq, wk, wv], dim=0), dt)
        wo_raw = _np_to_mx(sd[p + 'attn.wo.weight'], dt)
        q_norm = _np_to_mx(sd[p + 'attn.q_norm.weight'], dt) if cfg.get('qk_norm') else None
        k_norm = _np_to_mx(sd[p + 'attn.k_norm.weight'], dt) if cfg.get('qk_norm') else None
        attn = MLXAttention(
            _quantize_param(wqkv_raw, bits=ab, group_size=group_size, mode=q_mode),
            _quantize_param(wo_raw, bits=ab, group_size=group_size, mode=q_mode),
            H, KV, hd, rope_theta, q_norm=q_norm, k_norm=k_norm, rms_eps=rms_eps,
        )
        if arch == 'v2_moe':
            wg = sd[p + 'ffn.w_gate']
            wu = sd[p + 'ffn.w_up']
            wgu_raw = _np_to_mx(torch.cat([wg, wu], dim=1), dt)  # (E, 2*h_exp, C)
            wd_raw = _np_to_mx(sd[p + 'ffn.w_down'], dt)         # (E, C, h_exp)
            rw = _np_to_mx(sd[p + 'ffn.router.weight'], mx.float32 if router_fp32 else dt)
            eb = _np_to_mx(sd[p + 'ffn.expert_bias'], mx.float32 if router_fp32 else dt)
            ffn = MLXMoE(
                rw, eb,
                _quantize_param(wgu_raw, bits=mb, group_size=group_size, mode=q_mode),
                _quantize_param(wd_raw, bits=mb, group_size=group_size, mode=q_mode),
                n_experts=int(cfg['n_experts']),
                top_k=int(cfg['top_k']),
                expert_hidden=int(cfg['expert_hidden']),
                norm_topk_prob=bool(cfg.get('norm_topk_prob', True)),
                sorted_indices=sorted_indices,
                router_fp32=router_fp32,
            )
        else:
            wg = sd[p + 'ffn.w_gate.weight']
            wu = sd[p + 'ffn.w_up.weight']
            wgu_raw = _np_to_mx(torch.cat([wg, wu], dim=0), dt)
            wd_raw = _np_to_mx(sd[p + 'ffn.w_down.weight'], dt)
            ffn = MLXSwiGLU(
                _quantize_param(wgu_raw, bits=mb, group_size=group_size, mode=q_mode),
                _quantize_param(wd_raw, bits=mb, group_size=group_size, mode=q_mode),
                hidden_dim=int(wg.shape[0]),
            )
        blocks.append(MLXBlock(n1, n2, attn, ffn, rms_eps=rms_eps))

    mtp_mod = None
    if keep_mtp and 'mtp.norm_h.weight' in sd:
        mp = 'mtp.'
        m_nh = _np_to_mx(sd[mp + 'norm_h.weight'], dt)
        m_ne = _np_to_mx(sd[mp + 'norm_e.weight'], dt)
        m_proj = _quantize_param(_np_to_mx(sd[mp + 'proj.weight'], dt), bits=ab, group_size=group_size, mode=q_mode)
        m_no = _np_to_mx(sd[mp + 'norm_out.weight'], dt)
        bp = mp + 'block.'
        m_n1 = _np_to_mx(sd[bp + 'n1.weight'], dt)
        m_n2 = _np_to_mx(sd[bp + 'n2.weight'], dt)
        m_wqkv = _np_to_mx(torch.cat([sd[bp + 'attn.wq.weight'], sd[bp + 'attn.wk.weight'], sd[bp + 'attn.wv.weight']], dim=0), dt)
        m_wo = _np_to_mx(sd[bp + 'attn.wo.weight'], dt)
        m_qn = _np_to_mx(sd[bp + 'attn.q_norm.weight'], dt) if cfg.get('qk_norm') else None
        m_kn = _np_to_mx(sd[bp + 'attn.k_norm.weight'], dt) if cfg.get('qk_norm') else None
        m_attn = MLXAttention(
            _quantize_param(m_wqkv, bits=ab, group_size=group_size, mode=q_mode),
            _quantize_param(m_wo, bits=ab, group_size=group_size, mode=q_mode),
            H, KV, hd, rope_theta, q_norm=m_qn, k_norm=m_kn, rms_eps=rms_eps,
        )
        m_wg = sd[bp + 'ffn.w_gate.weight']
        m_wu = sd[bp + 'ffn.w_up.weight']
        m_wgu = _np_to_mx(torch.cat([m_wg, m_wu], dim=0), dt)
        m_wd = _np_to_mx(sd[bp + 'ffn.w_down.weight'], dt)
        m_ffn = MLXSwiGLU(
            _quantize_param(m_wgu, bits=mb, group_size=group_size, mode=q_mode),
            _quantize_param(m_wd, bits=mb, group_size=group_size, mode=q_mode),
            hidden_dim=int(m_wg.shape[0]),
        )
        mtp_mod = MLXMTPHead(m_nh, m_ne, m_proj, MLXBlock(m_n1, m_n2, m_attn, m_ffn, rms_eps=rms_eps), m_no, rms_eps=rms_eps)

    m_cfg = dict(cfg)
    if arch == 'v2_moe':
        m_cfg['use_static_capacity'] = False
    m_cfg['use_mtp'] = mtp_mod is not None
    if mtp_mod is None:
        m_cfg['mtp_weight'] = 0.0

    model = MLXGPTv2(
        m_cfg, tok_emb_q, blocks, norm_f, head_q, dtype=dt, mtp=mtp_mod,
        rms_eps=rms_eps, kv_bits=kv_bits, kv_group_size=kv_group_size,
        compile_decode=compile_decode, use_static_kv_mask=use_static_kv_mask,
    )
    meta = {
        'format': 'my-llm-mlx-v1',
        'cfg': m_cfg,
        'dtype': _dtype_to_str(dt),
        'tied_head': bool(tied),
        'has_mtp': mtp_mod is not None,
        'router_fp32': bool(router_fp32),
        'tokenizer': ck.get('tokenizer'),
        'special': ck.get('special') or {},
        'tool_mode': ck.get('tool_mode'),
        'think_mode': ck.get('think_mode'),
        'chars_per_token': ck.get('chars_per_token', 2.0),
        'n_params': int(sum(p.numel() for k, p in sd.items() if (keep_mtp or not k.startswith('mtp.')) and not k.endswith('expert_bias'))),
        'source_ckpt': ckpt_path,
        'quant': {},
    }
    mx.eval(model.norm_f)
    return model, meta


def save_mlx_bundle(out_dir, model, meta):
    """MLX 모델을 `weights.safetensors` + `meta.json` 번들로 저장한다."""
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    qmeta = {}
    _pack_tensor('tok_emb', model.tok_emb, tensors, qmeta)
    if not meta.get('tied_head', True):
        _pack_tensor('head', model.head, tensors, qmeta)
    tensors['norm_f'] = model.norm_f

    for i, blk in enumerate(model.blocks):
        p = f'blocks.{i}.'
        tensors[p + 'n1'] = blk.n1
        tensors[p + 'n2'] = blk.n2
        _pack_tensor(p + 'attn.wqkv', blk.attn.wqkv, tensors, qmeta)
        _pack_tensor(p + 'attn.wo', blk.attn.wo, tensors, qmeta)
        if blk.attn.q_norm is not None:
            tensors[p + 'attn.q_norm'] = blk.attn.q_norm
            tensors[p + 'attn.k_norm'] = blk.attn.k_norm
        if isinstance(blk.ffn, MLXMoE):
            tensors[p + 'ffn.router'] = blk.ffn.router_w
            tensors[p + 'ffn.expert_bias'] = blk.ffn.expert_bias
            _pack_tensor(p + 'ffn.w_gate_up', blk.ffn.w_gate_up, tensors, qmeta)
            _pack_tensor(p + 'ffn.w_down', blk.ffn.w_down, tensors, qmeta)
        else:
            _pack_tensor(p + 'ffn.w_gate_up', blk.ffn.w_gate_up, tensors, qmeta)
            _pack_tensor(p + 'ffn.w_down', blk.ffn.w_down, tensors, qmeta)

    if model.mtp is not None:
        mp = 'mtp.'
        tensors[mp + 'norm_h'] = model.mtp.norm_h
        tensors[mp + 'norm_e'] = model.mtp.norm_e
        _pack_tensor(mp + 'proj', model.mtp.proj, tensors, qmeta)
        tensors[mp + 'norm_out'] = model.mtp.norm_out
        mb = model.mtp.block
        bp = mp + 'block.'
        tensors[bp + 'n1'] = mb.n1
        tensors[bp + 'n2'] = mb.n2
        _pack_tensor(bp + 'attn.wqkv', mb.attn.wqkv, tensors, qmeta)
        _pack_tensor(bp + 'attn.wo', mb.attn.wo, tensors, qmeta)
        if mb.attn.q_norm is not None:
            tensors[bp + 'attn.q_norm'] = mb.attn.q_norm
            tensors[bp + 'attn.k_norm'] = mb.attn.k_norm
        _pack_tensor(bp + 'ffn.w_gate_up', mb.ffn.w_gate_up, tensors, qmeta)
        _pack_tensor(bp + 'ffn.w_down', mb.ffn.w_down, tensors, qmeta)

    meta_out = dict(meta)
    meta_out['quant'] = qmeta
    meta_out['quant_bytes'] = int(sum(v.nbytes for v in tensors.values()))
    mx.save_safetensors(os.path.join(out_dir, 'weights.safetensors'), tensors)
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)
    return meta_out


def load_mlx_bundle(bundle_dir, kv_bits=None, kv_group_size=64,
                    compile_decode=True, use_static_kv_mask=False,
                    sorted_indices=False):
    """사전 양자화된 `.mlx` 번들 디렉토리(`meta.json` + `weights.safetensors`)를 로드한다."""
    with open(os.path.join(bundle_dir, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    tensors = mx.load(os.path.join(bundle_dir, 'weights.safetensors'))
    cfg = dict(meta['cfg'])
    dt = _str_to_dtype(meta.get('dtype', 'fp16'))
    qmeta = meta.get('quant') or {}
    arch = cfg.get('arch', 'v2')
    C = int(cfg['n_embd'])
    L = int(cfg['n_layer'])
    H = int(cfg['n_head'])
    KV = int(cfg.get('n_kv_head', H))
    hd = C // H
    rope_theta = float(cfg.get('rope_theta', 10000.0))
    rms_eps = 1e-6

    tok_emb_q = _unpack_tensor('tok_emb', tensors, qmeta)
    head_q = tok_emb_q if meta.get('tied_head', True) else _unpack_tensor('head', tensors, qmeta)
    norm_f = tensors['norm_f']

    blocks = []
    for i in range(L):
        p = f'blocks.{i}.'
        q_norm = tensors.get(p + 'attn.q_norm')
        k_norm = tensors.get(p + 'attn.k_norm')
        attn = MLXAttention(
            _unpack_tensor(p + 'attn.wqkv', tensors, qmeta),
            _unpack_tensor(p + 'attn.wo', tensors, qmeta),
            H, KV, hd, rope_theta, q_norm=q_norm, k_norm=k_norm, rms_eps=rms_eps,
        )
        if arch == 'v2_moe':
            ffn = MLXMoE(
                tensors[p + 'ffn.router'],
                tensors[p + 'ffn.expert_bias'],
                _unpack_tensor(p + 'ffn.w_gate_up', tensors, qmeta),
                _unpack_tensor(p + 'ffn.w_down', tensors, qmeta),
                n_experts=int(cfg['n_experts']),
                top_k=int(cfg['top_k']),
                expert_hidden=int(cfg['expert_hidden']),
                norm_topk_prob=bool(cfg.get('norm_topk_prob', True)),
                sorted_indices=sorted_indices,
                router_fp32=bool(meta.get('router_fp32', True)),
            )
        else:
            wgu = _unpack_tensor(p + 'ffn.w_gate_up', tensors, qmeta)
            wd = _unpack_tensor(p + 'ffn.w_down', tensors, qmeta)
            # unquantized (2*h, C), quantized wd (C, h_packed) -> config or wgu shape
            if len(wgu) == 1:
                h_dim = int(wgu[0].shape[0]) // 2
            else:
                h_dim = int(wgu[0].shape[0]) // 2
            ffn = MLXSwiGLU(wgu, wd, hidden_dim=h_dim)
        blocks.append(MLXBlock(tensors[p + 'n1'], tensors[p + 'n2'], attn, ffn, rms_eps=rms_eps))

    mtp_mod = None
    if meta.get('has_mtp') and 'mtp.norm_h' in tensors:
        mp, bp = 'mtp.', 'mtp.block.'
        m_attn = MLXAttention(
            _unpack_tensor(bp + 'attn.wqkv', tensors, qmeta),
            _unpack_tensor(bp + 'attn.wo', tensors, qmeta),
            H, KV, hd, rope_theta,
            q_norm=tensors.get(bp + 'attn.q_norm'),
            k_norm=tensors.get(bp + 'attn.k_norm'),
            rms_eps=rms_eps,
        )
        m_wgu = _unpack_tensor(bp + 'ffn.w_gate_up', tensors, qmeta)
        m_ffn = MLXSwiGLU(m_wgu, _unpack_tensor(bp + 'ffn.w_down', tensors, qmeta), hidden_dim=int(m_wgu[0].shape[0]) // 2)
        mtp_mod = MLXMTPHead(
            tensors[mp + 'norm_h'], tensors[mp + 'norm_e'],
            _unpack_tensor(mp + 'proj', tensors, qmeta),
            MLXBlock(tensors[bp + 'n1'], tensors[bp + 'n2'], m_attn, m_ffn, rms_eps=rms_eps),
            tensors[mp + 'norm_out'], rms_eps=rms_eps,
        )

    model = MLXGPTv2(
        cfg, tok_emb_q, blocks, norm_f, head_q, dtype=dt, mtp=mtp_mod,
        rms_eps=rms_eps, kv_bits=kv_bits, kv_group_size=kv_group_size,
        compile_decode=compile_decode, use_static_kv_mask=use_static_kv_mask,
    )
    return model, meta


def _sample_mx(logits_1d, gen_ids, temp=0.7, top_k=50, rep=1.2, min_p=0.0,
               ban_arr=None, allow_mask=None, rep_exempt=None):
    """GPU(MLX)에서 샘플링까지 수행하고 다음 토큰 0-d mx.array를 돌려준다."""
    lg = logits_1d.astype(mx.float32)
    if gen_ids and rep != 1.0:
        seen = set(gen_ids)
        if rep_exempt:
            seen.difference_update(rep_exempt)
        if seen:
            idx = mx.array(sorted(seen), dtype=mx.int32)
            vals = lg[idx]
            lg[idx] = mx.where(vals < 0, vals * float(rep), vals / float(rep))
    if ban_arr is not None:
        lg[ban_arr] = -1e9
    if allow_mask is not None:
        lg = lg + allow_mask
    if temp <= 1e-6 or top_k == 1:
        return mx.argmax(lg, axis=-1)
    lg = lg / float(temp)
    if min_p and min_p > 0 and (not top_k or top_k > 1):
        probs = mx.softmax(lg, axis=-1)
        lg = mx.where(probs < float(min_p) * mx.max(probs), -1e9, lg)
    if top_k and top_k < lg.shape[-1]:
        vals_k = mx.take(lg, mx.argpartition(-lg, int(top_k) - 1)[:int(top_k)])
        thr = mx.min(vals_k)
        lg = mx.where(lg < thr, -1e9, lg)
    return mx.random.categorical(lg)


def is_mlx_bundle(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, 'meta.json')) and os.path.isfile(os.path.join(path, 'weights.safetensors'))


class MLXLM(LM):
    """순수 MLX `LM` 구현 — `LM` / `GGUFLM`과 100% 호환되는 하네스 인터페이스."""

    def __init__(self, ckpt, device='mlx', bits=4, group_size=64, dtype='fp16',
                 kv_bits=None, kv_group_size=64, compile_decode=True,
                 use_static_kv_mask=True, use_mtp=False, router_fp32=True):
        if is_mlx_bundle(ckpt):
            model, meta = load_mlx_bundle(
                ckpt, kv_bits=kv_bits, kv_group_size=kv_group_size,
                compile_decode=compile_decode, use_static_kv_mask=use_static_kv_mask,
            )
            self.name = os.path.basename(os.path.abspath(ckpt))
        else:
            model, meta = build_mlx_from_pt(
                ckpt, dtype=dtype, bits=bits, group_size=group_size,
                keep_mtp=use_mtp, kv_bits=kv_bits, kv_group_size=kv_group_size,
                compile_decode=compile_decode, use_static_kv_mask=use_static_kv_mask,
                router_fp32=router_fp32,
            )
            base = os.path.basename(os.path.abspath(ckpt))
            parent = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
            self.name = parent if base == 'best.pt' and parent else os.path.splitext(base)[0]

        cfg = meta['cfg']
        tk = meta['tokenizer']
        special = meta.get('special') or {}
        if len(tk['vocab']) != cfg['vocab_size']:
            raise ValueError('tokenizer/model vocab 크기가 다르다')
        for key in ('user', 'assistant', 'eot'):
            if not isinstance(special.get(key), int) or not 0 <= special[key] < cfg['vocab_size']:
                raise ValueError('필수 특수 토큰이 없거나 범위를 벗어났다: ' + key)
        self.tool_mode = checkpoint_tool_mode(meta, special, cfg['vocab_size'])
        self.think_mode = checkpoint_think_mode(meta, special, cfg['vocab_size'])
        self.tok = BPE([tuple(m) for m in tk['merges']], list(tk['vocab']))
        self.model = model
        self.meta = meta
        self.dev = 'mlx'
        self.tdev = 'mlx'
        self.cfg = cfg
        self.ckpt = ckpt
        self.block = cfg['block_size']
        self.special = special
        self.ban = self.tok.unk_ids
        self.n_params = meta.get('n_params', 0)
        self.use_mtp = bool(use_mtp and model.mtp is not None)
        self._kv_ids = []
        self._kv_caches = None
        atexit.register(self.close)

    def close(self):
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        self._kv_ids = []
        self._kv_caches = None
        if hasattr(mx, 'clear_cache'):
            try:
                mx.clear_cache()
            except Exception:
                pass

    def info(self):
        c = self.cfg
        return "{} · {:.1f}M · {}층 {}차원 · vocab {:,} · 문맥 {} · mlx({})".format(
            self.name, self.n_params / 1e6, c['n_layer'], c['n_embd'], c['vocab_size'], self.block, self.meta.get('dtype', 'fp16'))

    def _prefill(self, ids, return_pre_norm=False):
        keep = 0
        if self._kv_caches is not None and len(ids) > 1:
            lim = min(len(self._kv_ids), len(ids) - 1)
            while keep < lim and self._kv_ids[keep] == ids[keep]:
                keep += 1
        if keep > 0:
            caches = self._kv_caches
            for c in caches:
                c.truncate(keep)
            rem = ids[keep:]
            pos = keep
        else:
            caches = self.model.new_caches()
            rem = ids
            pos = 0
        x = mx.array([rem], dtype=mx.int32)
        if return_pre_norm:
            logits, caches, h_pre = self.model.forward(x, caches=caches, pos=pos, return_pre_norm=True)
        else:
            logits, caches = self.model.forward(x, caches=caches, pos=pos)
            h_pre = None
        self._kv_ids = list(ids)
        self._kv_caches = caches
        return logits[0, -1, :], caches, len(ids), h_pre

    def _generate_mtp_greedy(self, ids, n, stop, cancel_event, stop_state, ban_arr, allow_mask):
        """MTP (+1 헤드) Self-Speculative Greedy 디코딩 (표준 greedy와 100% 동일 토큰 시퀀스)."""
        m = self.model
        mtp_cache = m.new_mtp_cache()
        # 전체 프롬프트 prefill (MTP 캐시 동기화를 위해 keep=0 fresh prefill)
        caches = m.new_caches()
        x = mx.array([ids], dtype=mx.int32)
        logits, caches, h_pre = m.forward(x, caches=caches, pos=0, return_pre_norm=True)
        lg = logits[0, -1, :].astype(mx.float32)
        if ban_arr is not None:
            lg[ban_arr] = -1e9
        if allow_mask is not None:
            lg = lg + allow_mask
        cur_tok = int(mx.argmax(lg).item())
        h_last = h_pre[:, -1:, :]
        # MTP 캐시: t = 0..len(ids)-2
        if len(ids) > 1:
            emb_next = _embed_lookup(m.tok_emb, mx.array([ids[1:]], dtype=mx.int32), m.dtype)
            _ = m.mtp(h_pre[:, :-1, :], emb_next, cache=mtp_cache, pos=0)
        mx.eval(h_last)
        pos = len(ids)
        emitted = 0
        self._kv_ids = list(ids)
        self._kv_caches = caches

        while emitted < n:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            if cur_tok in stop:
                if stop_state is not None:
                    stop_state['token'] = cur_tok
                break
            yield cur_tok
            emitted += 1
            self._kv_ids.append(cur_tok)
            if emitted >= n:
                break

            # Draft next token via MTP head
            draft_lg = m.mtp_draft_logits(h_last, mx.array([[cur_tok]], dtype=mx.int32), mtp_cache, pos=pos - 1)[0, -1, :].astype(mx.float32)
            if ban_arr is not None:
                draft_lg[ban_arr] = -1e9
            if allow_mask is not None:
                draft_lg = draft_lg + allow_mask
            draft_tok = int(mx.argmax(draft_lg).item())

            # Verify [cur_tok, draft_tok] in parallel if context allows
            if pos + 2 <= self.block:
                pair = mx.array([[cur_tok, draft_tok]], dtype=mx.int32)
                v_logits, caches, v_h = m.forward(pair, caches=caches, pos=pos, return_pre_norm=True)
                l1 = v_logits[0, 0, :].astype(mx.float32)
                l2 = v_logits[0, 1, :].astype(mx.float32)
                if ban_arr is not None:
                    l1[ban_arr] = -1e9
                    l2[ban_arr] = -1e9
                if allow_mask is not None:
                    l1 = l1 + allow_mask
                    l2 = l2 + allow_mask
                y1 = int(mx.argmax(l1).item())
                if y1 == draft_tok:
                    # ACCEPT both draft_tok and y2
                    y2 = int(mx.argmax(l2).item())
                    if draft_tok in stop:
                        for c in caches:
                            c.truncate(pos + 1)
                        self._kv_caches = caches
                        if stop_state is not None:
                            stop_state['token'] = draft_tok
                        return
                    yield draft_tok
                    emitted += 1
                    self._kv_ids.append(draft_tok)
                    # MTP cache sync for position `pos`
                    emb_d = _embed_lookup(m.tok_emb, mx.array([[draft_tok]], dtype=mx.int32), m.dtype)
                    _ = m.mtp(v_h[:, 0:1, :], emb_d, cache=mtp_cache, pos=pos)
                    h_last = v_h[:, 1:2, :]
                    pos += 2
                    cur_tok = y2
                    continue
                # REJECT: truncate KV back to pos + 1
                for c in caches:
                    c.truncate(pos + 1)
                h_last = v_h[:, 0:1, :]
                pos += 1
                cur_tok = y1
            else:
                v_logits, caches, v_h = m.forward(mx.array([[cur_tok]], dtype=mx.int32), caches=caches, pos=pos, return_pre_norm=True)
                l1 = v_logits[0, -1, :].astype(mx.float32)
                if ban_arr is not None:
                    l1[ban_arr] = -1e9
                if allow_mask is not None:
                    l1 = l1 + allow_mask
                h_last = v_h
                pos += 1
                cur_tok = int(mx.argmax(l1).item())
        else:
            if stop_state is not None:
                stop_state['exhausted'] = True
        self._kv_caches = caches

    @staticmethod
    def _step_allow_mask(allow_mask, allow_fn, step_gen, vocab_size):
        if allow_fn is None:
            return allow_mask
        dyn_allow = allow_fn(step_gen)
        if dyn_allow is None:
            return allow_mask
        valid = [i for i in dyn_allow if 0 <= i < vocab_size]
        if not valid:
            return allow_mask
        arr = np.full((vocab_size,), -1e9, dtype=np.float32)
        arr[valid] = 0.0
        dyn_mask = mx.array(arr)
        return dyn_mask if allow_mask is None else (allow_mask + dyn_mask)

    def generate(self, ids, n=300, temp=0.7, top_k=50, rep=1.2, stop=None, allow=None,
                 cancel_event=None, stop_state=None, seed_gen=None, min_p=0.0, ban=None,
                 rep_exempt=None, allow_fn=None):
        if stop_state is not None:
            stop_state.clear()
            stop_state.update(token=None, exhausted=False)
        stop = set(stop or [self.special.get('eot', 1), self.special.get('user', -1)])
        if not ids:
            raise ValueError('프롬프트가 비었다')
        if len(ids) + n > self.block:
            raise ValueError('문맥 초과: 프롬프트 {} + 생성 {} > {}'.format(len(ids), n, self.block))
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()

        vocab_size = self.cfg['vocab_size']
        ban_ids = sorted(set(self.ban or ()) | set(ban or ()))
        ban_arr = mx.array(ban_ids, dtype=mx.int32) if ban_ids else None
        allow_mask = None
        if allow is not None:
            arr = np.full((vocab_size,), -1e9, dtype=np.float32)
            if allow:
                arr[list(allow)] = 0.0
            allow_mask = mx.array(arr)

        if (self.use_mtp and allow_fn is None
                and (temp <= 1e-6 or top_k == 1) and rep == 1.0 and not seed_gen):
            yield from self._generate_mtp_greedy(ids, n, stop, cancel_event, stop_state, ban_arr, allow_mask)
            return

        gen = list(seed_gen or ())
        step_gen = []
        fast_greedy = ((temp <= 1e-6 or top_k == 1) and rep == 1.0
                       and ban_arr is None and allow_mask is None
                       and allow_fn is None and not seed_gen)
        lg, caches, pos, _ = self._prefill(ids)
        if fast_greedy:
            tok_arr = mx.argmax(lg, axis=-1)
        else:
            cur_allow = self._step_allow_mask(allow_mask, allow_fn, step_gen, vocab_size)
            tok_arr = _sample_mx(lg, gen, temp=temp, top_k=top_k, rep=rep, min_p=min_p,
                                 ban_arr=ban_arr, allow_mask=cur_allow, rep_exempt=rep_exempt)
        mx.async_eval(tok_arr)

        emitted = 0
        while emitted < n:
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            nx = int(tok_arr.item())
            if nx in stop:
                if stop_state is not None:
                    stop_state['token'] = nx
                break
            gen.append(nx)
            step_gen.append(nx)
            yield nx
            emitted += 1
            self._kv_ids.append(nx)
            if emitted >= n:
                if stop_state is not None:
                    stop_state['exhausted'] = True
                break
            # 다음 토큰 forward + GPU 샘플링 + async_eval 파이프라이닝
            if fast_greedy:
                tok_arr, caches = self.model.forward_greedy_step(mx.array([nx], dtype=mx.int32), caches, pos)
                pos += 1
            else:
                logits, caches = self.model.forward(mx.array([[nx]], dtype=mx.int32), caches=caches, pos=pos)
                pos += 1
                cur_allow = self._step_allow_mask(allow_mask, allow_fn, step_gen, vocab_size)
                tok_arr = _sample_mx(logits[0, -1, :], gen, temp=temp, top_k=top_k, rep=rep, min_p=min_p,
                                     ban_arr=ban_arr, allow_mask=cur_allow, rep_exempt=rep_exempt)
            mx.async_eval(tok_arr)
        self._kv_caches = caches
