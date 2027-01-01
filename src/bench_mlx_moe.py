"""Apple M1 16GB `2.15B MoE` 추론 TPS 벤치마크 (PyTorch Baseline vs Pure MLX 최적화 단계별 측정).

    # Before/After PyTorch 측정
    .venv/bin/python -u src/bench_mlx_moe.py --ckpt /tmp/bench_2b_moe_bf16.pt --mode pt --tag B0

    # MLX 전체 최적화 아블레이션 (M0 -> M6)
    .venv/bin/python -u src/bench_mlx_moe.py --ckpt /tmp/bench_2b_moe_bf16.pt --mode mlx
"""
import argparse
import gc
import json
import os
import resource
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))


def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _pt_sync(device):
    if device == 'mps':
        torch.mps.synchronize()
    elif str(device).startswith('cuda'):
        torch.cuda.synchronize()


def bench_pytorch(ckpt_path, device='cpu', dtype='fp32', prompt_len=64, warmup=5, decode_n=32, tag='pt'):
    from model_moe import GPTv2MoE
    from model_v2 import rope_tables

    t_load0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'], use_mtp=False, mtp_weight=0.0, use_static_capacity=False)
    sd_raw = ck['model']
    del ck
    sd = {}
    for k in list(sd_raw.keys()):
        v = sd_raw.pop(k)
        if k.startswith('mtp.'):
            continue
        if v.is_floating_point():
            if dtype == 'fp32':
                v = v.float()
            elif dtype == 'fp16':
                v = v.half()
            elif dtype == 'bf16':
                v = v.bfloat16()
        sd[k] = v
    del sd_raw
    gc.collect()

    with torch.device('meta'):
        model = GPTv2MoE(cfg, drop=0.0, init_weights=False)
    model.load_state_dict(sd, assign=True, strict=True)
    del sd
    gc.collect()
    theta = float(cfg.get('rope_theta', 10000.0))
    model.freqs_cis = rope_tables(cfg['n_embd'] // cfg['n_head'], cfg['block_size'], theta)
    model = model.to(device)
    model.eval()
    _pt_sync(device)
    load_s = time.perf_counter() - t_load0

    rng = np.random.RandomState(42)
    prompt = torch.from_numpy(rng.randint(0, cfg['vocab_size'], size=(1, prompt_len))).long().to(device)

    with torch.no_grad():
        # Prefill
        t0 = time.perf_counter()
        logits, caches = model(prompt, caches=model.empty_cache(), pos=0)
        nxt = logits[0, -1].argmax().view(1, 1)
        _pt_sync(device)
        prefill_s = time.perf_counter() - t0
        pos = prompt_len

        # Warmup
        for _ in range(warmup):
            logits, caches = model(nxt, caches=caches, pos=pos)
            nxt = logits[0, -1].argmax().view(1, 1)
            pos += 1
        _pt_sync(device)

        # Timed decode
        t1 = time.perf_counter()
        for _ in range(decode_n):
            logits, caches = model(nxt, caches=caches, pos=pos)
            nxt = logits[0, -1].argmax().view(1, 1)
            pos += 1
        _pt_sync(device)
        decode_s = time.perf_counter() - t1

    res = {
        'tag': tag,
        'engine': f'pt-{device}-{dtype}',
        'load_s': round(load_s, 3),
        'prompt_len': prompt_len,
        'decode_n': decode_n,
        'prefill_tok_s': round(prompt_len / prefill_s, 2),
        'decode_tok_s': round(decode_n / decode_s, 2),
        'ms_per_tok': round(decode_s / decode_n * 1000.0, 2),
        'peak_rss_mb': round(_rss_mb(), 1),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    del model, caches
    if device == 'mps':
        torch.mps.empty_cache()
    gc.collect()
    return res


def _bench_mlx_model(model, tag, prompt_len=64, warmup=10, decode_n=128,
                     repeats=3, async_pipe=True, ref_logits=None, ref_ids=None,
                     kv_bits=None, use_greedy_step=False):
    import mlx.core as mx
    rng = np.random.RandomState(42)
    prompt_np = rng.randint(0, model.vocab_size, size=(1, prompt_len)).astype(np.int32)
    prompt = mx.array(prompt_np)

    # Logit fidelity check vs reference
    fid = {}
    if ref_ids is not None:
        lg_r, _ = model.forward(mx.array(ref_ids))
        mx.eval(lg_r)
        arr = np.array(lg_r[0].astype(mx.float32))
        if ref_logits is None:
            fid['__ref__'] = arr
        else:
            dot = (arr * ref_logits).sum(axis=-1)
            cos = float((dot / (np.linalg.norm(arr, axis=-1).clip(1e-9) * np.linalg.norm(ref_logits, axis=-1).clip(1e-9))).mean())
            top1 = float((arr.argmax(axis=-1) == ref_logits.argmax(axis=-1)).mean())
            fid = {'cos_vs_fp16': round(cos, 6), 'top1_vs_fp16': round(top1, 4)}

    mx.clear_cache()
    mx.reset_peak_memory()
    prefill_rates = []
    decode_rates = []

    for rep in range(repeats):
        caches = model.new_caches()
        t0 = time.perf_counter()
        lg, caches = model.forward(prompt, caches=caches, pos=0)
        tok = mx.argmax(lg[0, -1])
        mx.eval(tok)
        prefill_s = time.perf_counter() - t0
        pos = prompt_len

        for _ in range(warmup):
            if use_greedy_step:
                tok, caches = model.forward_greedy_step(tok, caches, pos)
            else:
                lg, caches = model.forward(tok.reshape(1, 1), caches=caches, pos=pos)
                tok = mx.argmax(lg[0, -1])
            mx.eval(tok)
            pos += 1

        t1 = time.perf_counter()
        if async_pipe:
            nxt_tok = tok
            mx.async_eval(nxt_tok)
            for _ in range(decode_n):
                cur = int(nxt_tok.item())
                if use_greedy_step:
                    nxt_tok, caches = model.forward_greedy_step(mx.array([cur], dtype=mx.int32), caches, pos)
                else:
                    lg, caches = model.forward(mx.array([[cur]], dtype=mx.int32), caches=caches, pos=pos)
                    nxt_tok = mx.argmax(lg[0, -1])
                mx.async_eval(nxt_tok)
                pos += 1
            _ = int(nxt_tok.item())
        else:
            for _ in range(decode_n):
                if use_greedy_step:
                    tok, caches = model.forward_greedy_step(tok, caches, pos)
                else:
                    lg, caches = model.forward(tok.reshape(1, 1), caches=caches, pos=pos)
                    tok = mx.argmax(lg[0, -1])
                mx.eval(tok)
                pos += 1
        decode_s = time.perf_counter() - t1
        prefill_rates.append(prompt_len / prefill_s)
        decode_rates.append(decode_n / decode_s)

    peak_mem_mb = mx.get_peak_memory() / (1024 * 1024)
    res = {
        'tag': tag,
        'prompt_len': prompt_len,
        'decode_n': decode_n,
        'kv_bits': kv_bits,
        'prefill_tok_s': round(float(np.median(prefill_rates)), 2),
        'decode_tok_s_med': round(float(np.median(decode_rates)), 2),
        'decode_tok_s_max': round(float(np.max(decode_rates)), 2),
        'ms_per_tok': round(1000.0 / float(np.median(decode_rates)), 2),
        'mlx_peak_mb': round(peak_mem_mb, 1),
        'peak_rss_mb': round(_rss_mb(), 1),
    }
    if 'cos_vs_fp16' in fid:
        res.update(fid)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res, fid.get('__ref__')


def bench_mlx_mtp_verify(model, prompt_len=64, repeats=30):
    """MTP 2-토큰 병렬 검증 지연 vs 1-토큰 디코드 지연 실측 + 수락률별 기대 가속비 계산."""
    import mlx.core as mx
    from gen_mlx import MLXAttention, MLXBlock, MLXMTPHead, MLXSwiGLU, _quantize_param
    if model.mtp is None:
        # upcycle_moe.py는 mtp.* 가중치를 쓰지 않으므로 동일 형상(14.75M)의 합성 MTP 헤드로 지연을 측정
        C, H, KV, hd = model.n_embd, model.n_head, model.n_kv_head, model.head_dim
        h_d = ((int(2 * (4 * C) / 3) + 63) // 64) * 64
        dt = model.dtype
        rt = float(model.cfg.get('rope_theta', 10000.0))
        q_norm = mx.ones((hd,), dtype=dt) if model.cfg.get('qk_norm') else None
        k_norm = mx.ones((hd,), dtype=dt) if model.cfg.get('qk_norm') else None
        attn = MLXAttention(
            _quantize_param(mx.random.normal(((H + 2 * KV) * hd, C)).astype(dt) * 0.02, bits=4, group_size=64),
            _quantize_param(mx.random.normal((C, H * hd)).astype(dt) * 0.02, bits=4, group_size=64),
            H, KV, hd, rt, q_norm=q_norm, k_norm=k_norm,
        )
        ffn = MLXSwiGLU(
            _quantize_param(mx.random.normal((2 * h_d, C)).astype(dt) * 0.02, bits=4, group_size=64),
            _quantize_param(mx.random.normal((C, h_d)).astype(dt) * 0.02, bits=4, group_size=64),
            hidden_dim=h_d,
        )
        proj = _quantize_param(mx.random.normal((C, 2 * C)).astype(dt) * 0.02, bits=4, group_size=64)
        model.mtp = MLXMTPHead(
            mx.ones((C,), dtype=dt), mx.ones((C,), dtype=dt), proj,
            MLXBlock(mx.ones((C,), dtype=dt), mx.ones((C,), dtype=dt), attn, ffn),
            mx.ones((C,), dtype=dt),
        )
        mx.eval(model.mtp.norm_h)
    rng = np.random.RandomState(42)
    prompt = mx.array(rng.randint(0, model.vocab_size, size=(1, prompt_len)).astype(np.int32))
    caches = model.new_caches()
    lg, caches, h_pre = model.forward(prompt, caches=caches, pos=0, return_pre_norm=True)
    mx.eval(lg, h_pre)
    mtp_cache = model.new_mtp_cache()
    # Warmup 1-tok, 2-tok, mtp-draft
    emb1 = mx.array([[5]], dtype=mx.int32)
    emb2 = mx.array([[5, 9]], dtype=mx.int32)
    h1 = h_pre[:, -1:, :]
    for _ in range(5):
        l1, caches = model.forward(emb1, caches=caches, pos=prompt_len)
        mx.eval(l1)
        for c in caches:
            c.truncate(prompt_len)
        l2, caches = model.forward(emb2, caches=caches, pos=prompt_len)
        mx.eval(l2)
        for c in caches:
            c.truncate(prompt_len)
        ld = model.mtp_draft_logits(h1, emb1, mtp_cache, pos=prompt_len - 1)
        mx.eval(ld)
        mtp_cache.truncate(0)

    t_1tok, t_2tok, t_mtp = [], [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        l1, caches = model.forward(emb1, caches=caches, pos=prompt_len)
        mx.eval(l1)
        t_1tok.append((time.perf_counter() - t0) * 1000.0)
        for c in caches:
            c.truncate(prompt_len)

        t0 = time.perf_counter()
        l2, caches = model.forward(emb2, caches=caches, pos=prompt_len)
        mx.eval(l2)
        t_2tok.append((time.perf_counter() - t0) * 1000.0)
        for c in caches:
            c.truncate(prompt_len)

        t0 = time.perf_counter()
        ld = model.mtp_draft_logits(h1, emb1, mtp_cache, pos=prompt_len - 1)
        mx.eval(ld)
        t_mtp.append((time.perf_counter() - t0) * 1000.0)
        mtp_cache.truncate(0)

    d1 = float(np.median(t_1tok))
    d2 = float(np.median(t_2tok))
    dm = float(np.median(t_mtp))
    step_ms = d2 + dm
    res = {
        'tag': 'M6_mtp_latency',
        't_1tok_ms': round(d1, 2),
        't_2tok_verify_ms': round(d2, 2),
        't_mtp_draft_ms': round(dm, 2),
        'expected_speedup_acc60': round((1.6 * d1) / step_ms, 2),
        'expected_speedup_acc70': round((1.7 * d1) / step_ms, 2),
        'expected_speedup_acc80': round((1.8 * d1) / step_ms, 2),
    }
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def run_mlx_suite(ckpt_path, bundle_dir='/tmp/bench_2b_moe_best.mlx', prompt_len=64, decode_n=128):
    import mlx.core as mx
    from gen_mlx import build_mlx_from_pt, load_mlx_bundle, save_mlx_bundle

    ref_ids = np.random.RandomState(123).randint(0, 32768, size=(1, 16)).astype(np.int32)
    results = []

    # M0: FP16 fused, uncompiled, sync eval
    m, _ = build_mlx_from_pt(ckpt_path, dtype='fp16', bits=None, compile_decode=False, use_static_kv_mask=False)
    r, ref_logits = _bench_mlx_model(m, 'M0_fp16_sync', prompt_len, 10, decode_n, 2, async_pipe=False, ref_ids=ref_ids)
    results.append(r)

    # M1: FP16 fused + async_eval
    r, _ = _bench_mlx_model(m, 'M1_fp16_async', prompt_len, 10, decode_n, 3, async_pipe=True)
    results.append(r)

    # M2: FP16 + static KV mask + mx.compile
    m.use_static_kv_mask = True
    m.compile_decode = True
    m._compiled_static_step = None
    r, _ = _bench_mlx_model(m, 'M2_fp16_compiled', prompt_len, 10, decode_n, 3, async_pipe=True)
    results.append(r)
    del m
    mx.clear_cache()
    gc.collect()

    # M3: Quantization sweep (static compiled vs dynamic)
    configs = [
        ('M3_q8_all_gs64', dict(dtype='fp16', bits=8, group_size=64)),
        ('M3_q4_h16_gs64', dict(dtype='fp16', attn_bits=4, moe_bits=4, head_bits=None, group_size=64)),
        ('M3_q4_h8_gs64', dict(dtype='fp16', attn_bits=4, moe_bits=4, head_bits=8, group_size=64)),
        ('M3_q4_all_gs64', dict(dtype='fp16', bits=4, group_size=64)),
        ('M3_q4_all_gs128', dict(dtype='fp16', bits=4, group_size=128)),
        ('M3_q4_bf16_gs64', dict(dtype='bf16', bits=4, group_size=64)),
        ('M3_m3_a4_h8_gs64', dict(dtype='fp16', attn_bits=4, moe_bits=3, head_bits=8, group_size=64)),
        ('M3_m3_a4_h6_gs128', dict(dtype='fp16', attn_bits=4, moe_bits=3, head_bits=6, group_size=128)),
        ('M3_mxfp4', dict(dtype='fp16', bits=None, quant_mode='mxfp4')),
    ]
    for tag, kw in configs:
        for compiled, suffix in [(False, '_dyn'), (True, '_cmp')]:
            # Only compare dyn vs cmp on q4_all_gs64 and m3_a4_h8_gs64 to save time
            if compiled and tag not in ('M3_q4_all_gs64', 'M3_q4_h8_gs64', 'M3_m3_a4_h8_gs64', 'M3_q4_all_gs128'):
                continue
            try:
                mq, _ = build_mlx_from_pt(ckpt_path, compile_decode=compiled, use_static_kv_mask=compiled, **kw)
                gc.collect()
                r, _ = _bench_mlx_model(mq, tag + suffix, prompt_len, 10, decode_n, 3, async_pipe=True,
                                        ref_logits=ref_logits if not compiled else None, ref_ids=ref_ids if not compiled else None)
                results.append(r)
                del mq
            except Exception as e:
                print(json.dumps({'tag': tag + suffix, 'error': str(e)}, ensure_ascii=False), flush=True)
            mx.clear_cache()
            gc.collect()

    # M4: Long-context KV cache sweep (Q4 all gs64, prompt=512 & 1024 & 1536)
    mq4, meta4 = build_mlx_from_pt(ckpt_path, dtype='fp16', bits=4, group_size=64, keep_mtp=True,
                                   compile_decode=True, use_static_kv_mask=True)
    # Save bundle (M5)
    t_s = time.perf_counter()
    save_mlx_bundle(bundle_dir, mq4, meta4)
    save_s = time.perf_counter() - t_s
    t_l = time.perf_counter()
    m_b, meta_b = load_mlx_bundle(bundle_dir, compile_decode=True, use_static_kv_mask=True)
    load_b_s = time.perf_counter() - t_l
    print(json.dumps({'tag': 'M5_bundle_io', 'save_s': round(save_s, 2), 'load_s': round(load_b_s, 3),
                      'size_mb': round(meta_b['quant_bytes'] / (1024 * 1024), 1)}, ensure_ascii=False), flush=True)
    del mq4
    mx.clear_cache()
    gc.collect()

    for pl in (512, 1024, 1536):
        for kvb, use_st in [(None, True), (None, False), (8, False), (4, False)]:
            m_b.kv_bits = kvb
            m_b.use_static_kv_mask = use_st
            m_b._compiled_static_step = None
            tag = f'M4_p{pl}_kv{kvb or "fp16"}_{"cmp" if use_st else "dyn"}'
            r, _ = _bench_mlx_model(m_b, tag, pl, 5, 64, 2, async_pipe=True, kv_bits=kvb)
            results.append(r)

    # M6: MTP verify overhead on Q4 bundle
    m_b.kv_bits = None
    m_b.use_static_kv_mask = False
    r_mtp = bench_mlx_mtp_verify(m_b, prompt_len=64, repeats=30)
    results.append(r_mtp)
    return results


def run_peak_sweep(ckpt_path, prompt_len=64, decode_n=128):
    """체크포인트 1회 로드 후 최고 속도 후보군(bf16/fp16, gs=128, static/shapeless, Q3/Q4/mxfp4) 비교."""
    import mlx.core as mx
    from gen_mlx import build_mlx_from_pt

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    gc.collect()
    contenders = [
        ('P1_q4_all_fp16_gs128_rfp32',   dict(dtype='fp16', bits=4, group_size=128, router_fp32=True,  use_static_kv_mask=True)),
        ('P1_q4_all_fp16_gs128_rfast',   dict(dtype='fp16', bits=4, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P2_q4_all_bf16_gs128_rfp32',   dict(dtype='bf16', bits=4, group_size=128, router_fp32=True,  use_static_kv_mask=True)),
        ('P2_q4_all_bf16_gs128_rfast',   dict(dtype='bf16', bits=4, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P3_q4_all_fp16_gs64_rfast',    dict(dtype='fp16', bits=4, group_size=64,  router_fp32=False, use_static_kv_mask=True)),
        ('P4_q4_all_bf16_gs64_rfast',    dict(dtype='bf16', bits=4, group_size=64,  router_fp32=False, use_static_kv_mask=True)),
        ('P5_q4_h8_bf16_gs128_rfast',    dict(dtype='bf16', attn_bits=4, moe_bits=4, head_bits=8, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P6_moe3_a4_h4_fp16_gs128',     dict(dtype='fp16', attn_bits=4, moe_bits=3, head_bits=4, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P6_moe3_a4_h4_bf16_gs128',     dict(dtype='bf16', attn_bits=4, moe_bits=3, head_bits=4, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P7_q3_all_fp16_gs128',         dict(dtype='fp16', bits=3, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P7_q3_all_bf16_gs128',         dict(dtype='bf16', bits=3, group_size=128, router_fp32=False, use_static_kv_mask=True)),
        ('P8_mxfp4_fp16',                dict(dtype='fp16', bits=None, quant_mode='mxfp4', router_fp32=False, use_static_kv_mask=True)),
        ('P8_mxfp4_bf16',                dict(dtype='bf16', bits=None, quant_mode='mxfp4', router_fp32=False, use_static_kv_mask=True)),
    ]
    results = []
    for tag, kw in contenders:
        try:
            m, _ = build_mlx_from_pt(ckpt_path, compile_decode=True, ck=ck, **kw)
            mx.clear_cache()
            r, _ = _bench_mlx_model(m, tag, prompt_len, 10, decode_n, 3, async_pipe=True, use_greedy_step=True)
            results.append(r)
            del m
        except Exception as e:
            print(json.dumps({'tag': tag, 'error': str(e)}, ensure_ascii=False), flush=True)
        mx.clear_cache()
        gc.collect()
    return results


def run_fidelity_check(dense_ckpt_path):
    """학습 완료된 400M SFT v6 dense 체크포인트로 양자화 비트별 순수 로짓 보존율(라우터 노이즈 0) 측정."""
    import mlx.core as mx
    from gen_mlx import build_mlx_from_pt

    ck = torch.load(dense_ckpt_path, map_location='cpu', weights_only=False)
    ref_ids = np.random.RandomState(123).randint(0, ck['cfg']['vocab_size'], size=(1, 64)).astype(np.int32)
    m_fp16, _ = build_mlx_from_pt(dense_ckpt_path, dtype='fp16', bits=None, compile_decode=False, ck=ck)
    lg_ref, _ = m_fp16.forward(mx.array(ref_ids))
    mx.eval(lg_ref)
    ref = np.array(lg_ref[0].astype(mx.float32))
    del m_fp16
    mx.clear_cache()

    cfgs = [
        ('Q8_fp16_gs64',   dict(dtype='fp16', bits=8, group_size=64)),
        ('Q4_fp16_gs64',   dict(dtype='fp16', bits=4, group_size=64)),
        ('Q4_fp16_gs128',  dict(dtype='fp16', bits=4, group_size=128)),
        ('Q4_bf16_gs128',  dict(dtype='bf16', bits=4, group_size=128)),
        ('Q4_h8_gs128',    dict(dtype='fp16', attn_bits=4, moe_bits=4, head_bits=8, group_size=128)),
        ('M3_a4_h4_gs128', dict(dtype='fp16', attn_bits=4, moe_bits=3, head_bits=4, group_size=128)),
        ('Q3_fp16_gs128',  dict(dtype='fp16', bits=3, group_size=128)),
        ('mxfp4_fp16',     dict(dtype='fp16', bits=None, quant_mode='mxfp4')),
    ]
    for tag, kw in cfgs:
        mq, _ = build_mlx_from_pt(dense_ckpt_path, compile_decode=False, ck=ck, **kw)
        lg, _ = mq.forward(mx.array(ref_ids))
        mx.eval(lg)
        arr = np.array(lg[0].astype(mx.float32))
        dot = (arr * ref).sum(axis=-1)
        cos = float((dot / (np.linalg.norm(arr, axis=-1).clip(1e-9) * np.linalg.norm(ref, axis=-1).clip(1e-9))).mean())
        top1 = float((arr.argmax(axis=-1) == ref.argmax(axis=-1)).mean())
        max_diff = float(np.abs(arr - ref).max())
        # KL(fp16 || quant)
        rp = np.exp(ref - ref.max(axis=-1, keepdims=True)); rp /= rp.sum(axis=-1, keepdims=True)
        qp = np.exp(arr - arr.max(axis=-1, keepdims=True)); qp /= qp.sum(axis=-1, keepdims=True)
        kl = float((rp * (np.log(np.clip(rp, 1e-12, 1.0)) - np.log(np.clip(qp, 1e-12, 1.0)))).sum(axis=-1).mean())
        print(json.dumps({'tag': tag, 'cos': round(cos, 6), 'top1': round(top1, 4),
                          'kl': round(kl, 5), 'max_diff': round(max_diff, 4)}, ensure_ascii=False), flush=True)
        del mq
        mx.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--mode', choices=('pt', 'mlx', 'peak', 'fidelity'), required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dtype', default='fp32')
    ap.add_argument('--prompt-len', type=int, default=64)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--decode-n', type=int, default=32)
    ap.add_argument('--tag', default='pt')
    ap.add_argument('--bundle-dir', default='/tmp/bench_2b_moe_best.mlx')
    a = ap.parse_args()

    if a.mode == 'pt':
        bench_pytorch(a.ckpt, device=a.device, dtype=a.dtype,
                      prompt_len=a.prompt_len, warmup=a.warmup, decode_n=a.decode_n, tag=a.tag)
    elif a.mode == 'peak':
        run_peak_sweep(a.ckpt, prompt_len=a.prompt_len, decode_n=a.decode_n)
    elif a.mode == 'fidelity':
        run_fidelity_check(a.ckpt)
    else:
        run_mlx_suite(a.ckpt, bundle_dir=a.bundle_dir, prompt_len=a.prompt_len, decode_n=a.decode_n)


if __name__ == '__main__':
    main()
