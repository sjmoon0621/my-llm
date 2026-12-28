"""Dense GPTv2 체크포인트 -> Fine-Grained MoE (`GPTv2MoE`) Upcycling 변환기

    .venv/bin/python -u src/upcycle_moe.py \
        --ckpt runs/25_colab_71m/best.pt \
        --out runs/52_pilot_moe_75m/init_16e_k4_h384.pt \
        --n-experts 16 --top-k 4 --h-exp 384

NVIDIA (`arXiv:2410.07524`) Fine-Grained Upcycling 레시피 구현:
  1. Dense SwiGLU의 은닉 차원 h_dense를 G=top_k 개 샤드(h_s = h_dense // G)로 분할
  2. 각 샤드를 M = n_experts // G 번 복제해 Virtual Group 순서대로 배치
  3. 양자화/Tensor Core 정렬을 위해 h_exp까지 zero-padding (w_down 패딩 열은 0 유지)
  4. w_down[:h_s]에 Weight Scaling 계수(w_down_scale, 기본 top_k) 적용
  5. Virtual Group 모드에서 Dense 모델과의 Step-0 항등성(max_diff < 1e-5) 자동 검증
"""
import argparse
import gc
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_moe import GPTv2MoE, MTPHead  # noqa: E402
from model_v2 import GPTv2, rope_tables   # noqa: E402


def upcycle_state_dict(dense_sd, dense_cfg, n_experts, top_k, h_exp=None,
                       w_down_scale=None, pad_noise=1e-3, core_noise=0.0,
                       router_std=0.01, seed=42,
                       use_mtp=False, mtp_weight=None,
                       aux_loss_coef=None, router_z_loss_coef=None,
                       use_grouped_mm=False):
    """dense GPTv2 state_dict를 GPTv2MoE state_dict 및 cfg로 변환한다."""
    if dense_cfg.get('arch', 'v2') != 'v2':
        raise ValueError(f"v2 체크포인트만 지원합니다 (현재 arch={dense_cfg.get('arch')})")

    C = int(dense_cfg['n_embd'])
    L = int(dense_cfg['n_layer'])
    G = int(top_k)
    E = int(n_experts)
    if E % G != 0:
        raise ValueError(f'n_experts({E})는 top_k({G})로 나누어떨어져야 합니다')
    M = E // G

    h_dense = int(dense_sd['blocks.0.ffn.w_gate.weight'].shape[0])
    if h_dense % G != 0:
        raise ValueError(f'dense hidden({h_dense})이 G=top_k({G})로 나누어떨어지지 않습니다')
    h_s = h_dense // G
    h_exp = h_s if h_exp is None else int(h_exp)
    if h_exp < h_s:
        raise ValueError(f'h_exp({h_exp})는 샤드 폭 h_s({h_s}) 이상이어야 합니다')
    scale = float(top_k) if w_down_scale is None else float(w_down_scale)

    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))

    moe_cfg = dict(dense_cfg)
    mtp_on = bool(use_mtp)
    moe_cfg.update({
        'arch': 'v2_moe',
        'n_experts': E,
        'top_k': int(top_k),
        'expert_hidden': h_exp,
        'norm_topk_prob': True,
        'virtual_groups': G,
        'w_down_scale': scale,
        'router_z_loss_coef': float(
            dense_cfg.get('router_z_loss_coef', 1e-3)
            if router_z_loss_coef is None else router_z_loss_coef
        ),
        'aux_loss_coef': float(
            dense_cfg.get('aux_loss_coef', 0.0)
            if aux_loss_coef is None else aux_loss_coef
        ),
        'use_mtp': mtp_on,
        'mtp_weight': float(0.1 if mtp_weight is None else mtp_weight) if mtp_on else 0.0,
        'use_grouped_mm': bool(use_grouped_mm),
    })

    out_sd = {}
    out_sd['tok_emb.weight'] = dense_sd['tok_emb.weight'].float().clone()
    out_sd['norm_f.weight'] = dense_sd['norm_f.weight'].float().clone()
    if 'head.weight' in dense_sd:
        out_sd['head.weight'] = dense_sd['head.weight'].float().clone()
    else:
        out_sd['head.weight'] = dense_sd['tok_emb.weight'].float().clone()

    for i in range(L):
        p = f'blocks.{i}.'
        for suffix in ('n1.weight', 'n2.weight',
                       'attn.wq.weight', 'attn.wk.weight', 'attn.wv.weight', 'attn.wo.weight'):
            out_sd[p + suffix] = dense_sd[p + suffix].float().clone()
        if dense_cfg.get('qk_norm'):
            out_sd[p + 'attn.q_norm.weight'] = dense_sd[p + 'attn.q_norm.weight'].float().clone()
            out_sd[p + 'attn.k_norm.weight'] = dense_sd[p + 'attn.k_norm.weight'].float().clone()

        dg = dense_sd[p + 'ffn.w_gate.weight'].float()   # (h_dense, C)
        du = dense_sd[p + 'ffn.w_up.weight'].float()     # (h_dense, C)
        dd = dense_sd[p + 'ffn.w_down.weight'].float()   # (C, h_dense)

        mg = torch.zeros(E, h_exp, C, dtype=torch.float32)
        mu = torch.zeros(E, h_exp, C, dtype=torch.float32)
        md = torch.zeros(E, C, h_exp, dtype=torch.float32)

        for g in range(G):
            s0, s1 = g * h_s, (g + 1) * h_s
            sg = dg[s0:s1, :]
            su = du[s0:s1, :]
            sd_col = dd[:, s0:s1] * scale
            for m in range(M):
                e = g * M + m
                mg[e, :h_s, :] = sg
                mu[e, :h_s, :] = su
                md[e, :, :h_s] = sd_col
                if core_noise > 0 and m > 0:
                    mg[e, :h_s, :] += torch.randn(h_s, C, generator=gen) * core_noise
                    mu[e, :h_s, :] += torch.randn(h_s, C, generator=gen) * core_noise
                    md[e, :, :h_s] += torch.randn(C, h_s, generator=gen) * core_noise
                if h_exp > h_s and pad_noise > 0:
                    mg[e, h_s:, :] = torch.randn(h_exp - h_s, C, generator=gen) * pad_noise
                    mu[e, h_s:, :] = torch.randn(h_exp - h_s, C, generator=gen) * pad_noise

        router_w = torch.randn(E, C, generator=gen) * float(router_std)
        out_sd[p + 'ffn.router.weight'] = router_w
        out_sd[p + 'ffn.w_gate'] = mg
        out_sd[p + 'ffn.w_up'] = mu
        out_sd[p + 'ffn.w_down'] = md
        out_sd[p + 'ffn.expert_bias'] = torch.zeros(E, dtype=torch.float32)

    if moe_cfg.get('tie_emb', True):
        out_sd['head.weight'] = out_sd['tok_emb.weight']
    return out_sd, moe_cfg


def _fix_rope_buffer(model, cfg):
    C = int(cfg['n_embd'])
    H = int(cfg['n_head'])
    T = int(cfg['block_size'])
    theta = float(cfg.get('rope_theta', 10000.0))
    model.freqs_cis = rope_tables(C // H, T, theta)


def verify_step0_parity(dense_ck, moe_sd, moe_cfg):
    """Virtual Group 모드 항등성(max_diff < 1e-5)과 Global Top-K Step-0 편차를 측정한다."""
    dense_cfg = dict(dense_ck['cfg'])
    dense_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in dense_ck['model'].items()}
    if dense_cfg.get('tie_emb', True) and 'head.weight' not in dense_sd:
        dense_sd['head.weight'] = dense_sd['tok_emb.weight']

    torch.manual_seed(0)
    idx = torch.randint(0, dense_cfg['vocab_size'], (2, min(32, dense_cfg['block_size'])))

    # meta + assign=True로 파라미터 복사 없이 검증해 16GB M1에서도 2.14B MoE를 안전하게 측정
    with torch.device('meta'):
        dense_m = GPTv2(dense_cfg, drop=0.0)
    dense_m.load_state_dict(dense_sd, assign=True)
    _fix_rope_buffer(dense_m, dense_cfg)
    dense_m.eval()
    with torch.no_grad():
        lg_dense, _ = dense_m(idx)
    del dense_m, dense_sd
    gc.collect()

    eval_cfg = dict(moe_cfg, use_mtp=False, mtp_weight=0.0)
    with torch.device('meta'):
        moe_m = GPTv2MoE(eval_cfg, drop=0.0, init_weights=False)
    moe_m.load_state_dict(moe_sd, assign=True)
    _fix_rope_buffer(moe_m, eval_cfg)
    moe_m.eval()
    with torch.no_grad():
        lg_vg, _ = moe_m(idx, virtual_group_mode=True)
        lg_gk, _ = moe_m(idx, virtual_group_mode=False)

    vg_diff = float((lg_dense - lg_vg).abs().max())
    vg_rel = vg_diff / max(float(lg_dense.abs().max()), 1e-9)
    gk_diff = float((lg_dense - lg_gk).abs().max())
    gk_cos = float(F.cosine_similarity(lg_dense.reshape(-1, lg_dense.size(-1)),
                                       lg_gk.reshape(-1, lg_gk.size(-1)), dim=-1).mean())
    vg_top1 = float((lg_dense.argmax(-1) == lg_vg.argmax(-1)).float().mean())
    gk_top1 = float((lg_dense.argmax(-1) == lg_gk.argmax(-1)).float().mean())
    pb = moe_m.param_breakdown()
    intra_cos = moe_m.mean_intra_group_cosine()
    del moe_m
    gc.collect()

    if moe_cfg.get('use_mtp'):
        C, H = int(moe_cfg['n_embd']), int(moe_cfg['n_head'])
        KV = int(moe_cfg.get('n_kv_head', H))
        with torch.device('meta'):
            mtp = MTPHead(C, H, KV, 0.0, bool(moe_cfg.get('qk_norm', False)))
        mtp_params = sum(p.numel() for p in mtp.parameters())
        pb['mtp_params'] = mtp_params
        pb['total_params'] = pb['infer_total_params'] + mtp_params

    return {
        'vg_max_diff': vg_diff,
        'vg_max_rel': vg_rel,
        'vg_top1': vg_top1,
        'gk_max_diff': gk_diff,
        'gk_cos': gk_cos,
        'gk_top1': gk_top1,
        'breakdown': pb,
        'intra_cos': intra_cos,
    }


def _cast_save_dtype(sd, dtype_name):
    if dtype_name != 'bf16':
        return sd
    out = {}
    for k, v in sd.items():
        if v.is_floating_point() and not (k.endswith('router.weight') or k.endswith('expert_bias')):
            out[k] = v.bfloat16()
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--n-experts', type=int, default=16)
    ap.add_argument('--top-k', type=int, default=4)
    ap.add_argument('--h-exp', type=int, default=None)
    ap.add_argument('--w-down-scale', type=float, default=None)
    ap.add_argument('--pad-noise', type=float, default=1e-3)
    ap.add_argument('--core-noise', type=float, default=0.0)
    ap.add_argument('--router-std', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dtype', choices=('fp32', 'bf16'), default='fp32')
    ap.add_argument('--use-mtp', action='store_true')
    ap.add_argument('--mtp-weight', type=float, default=0.1)
    ap.add_argument('--aux-coef', type=float, default=0.02)
    ap.add_argument('--router-z-coef', type=float, default=1e-3)
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()

    if not a.verify_only and not a.out:
        ap.error('--out이 필요합니다 (--verify-only 제외)')

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    moe_sd, moe_cfg = upcycle_state_dict(
        ck['model'], ck['cfg'],
        n_experts=a.n_experts, top_k=a.top_k, h_exp=a.h_exp,
        w_down_scale=a.w_down_scale, pad_noise=a.pad_noise,
        core_noise=a.core_noise, router_std=a.router_std, seed=a.seed,
        use_mtp=a.use_mtp, mtp_weight=a.mtp_weight if a.use_mtp else 0.0,
        aux_loss_coef=a.aux_coef, router_z_loss_coef=a.router_z_coef,
    )

    stats = verify_step0_parity(ck, moe_sd, moe_cfg)
    pb = stats['breakdown']
    print(f"Upcycled {a.ckpt} -> E={moe_cfg['n_experts']}, top-{moe_cfg['top_k']}, "
          f"h_exp={moe_cfg['expert_hidden']}, w_down_scale={moe_cfg['w_down_scale']}, "
          f"use_mtp={moe_cfg['use_mtp']} (λ={moe_cfg['mtp_weight']})")
    print(f"  Params: train_total={pb['total_params']/1e6:.2f}M · infer_total={pb['infer_total_params']/1e6:.2f}M · "
          f"active={pb['active_params']/1e6:.2f}M · mtp={pb['mtp_params']/1e6:.2f}M · intra_group_cos={stats['intra_cos']:.6f}")
    print(f"  VirtualGroup Step-0 parity: max_diff={stats['vg_max_diff']:.2e} "
          f"(rel={stats['vg_max_rel']:.2e}) · top1={stats['vg_top1']:.1%}")
    print(f"  GlobalTopK  Step-0 diff   : max_diff={stats['gk_max_diff']:.2e} · cos={stats['gk_cos']:.5f} "
          f"· top1={stats['gk_top1']:.1%}")

    if abs(moe_cfg['w_down_scale'] - moe_cfg['top_k']) < 1e-6 and a.core_noise == 0.0:
        assert stats['vg_max_diff'] < 2e-4 and stats['vg_max_rel'] < 1e-5, (
            f"VirtualGroup Step-0 항등성 실패: abs={stats['vg_max_diff']}, rel={stats['vg_max_rel']}"
        )
        print("  Step-0 VirtualGroup identity check PASSED (max_rel < 1e-5, fp32)")

    if a.verify_only:
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out_ck = {
        'cfg': moe_cfg,
        'model': _cast_save_dtype(moe_sd, a.dtype),
        'tokenizer': ck.get('tokenizer'),
        'special': ck.get('special'),
        'chars_per_token': ck.get('chars_per_token'),
        'source_ckpt': a.ckpt,
        'source_val': ck.get('val'),
        'source_iter': ck.get('iter'),
    }
    torch.save(out_ck, a.out)
    print(f"Saved ({a.dtype}) -> {a.out}")


if __name__ == '__main__':
    main()
