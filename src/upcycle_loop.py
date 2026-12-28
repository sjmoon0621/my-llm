"""사전학습 GPTv2 체크포인트 사후 구조 확장(Upcycling) 및 표준 GGUF용 언롤 (notes/48, notes/49).

    # B안 Recurrent Core (추천): 400M 26층 + 새 4층 코어×3 = 447M, 유효 38층
    .venv/bin/python src/upcycle_loop.py core \
        --in runs/28_400M_pretrain/best_29250_final.pt \
        --out runs/upcycle_400M_core4x3/init.pt \
        --n-new 4 --repeats 3 --verify

    # A안 UpLoop: 기존 중간층 제자리 R회 반복 (0-초기화 게이트)
    .venv/bin/python src/upcycle_loop.py uploop \
        --in runs/28_400M_pretrain/best_29250_final.pt \
        --out runs/upcycle_400M_uploop_r2/init.pt \
        --start 4 --end 22 --repeats 2 --verify

    # 학습 완료된 루프 체크포인트 → 표준 38층 GPTv2로 무손실 언롤 (to_gguf_qwen3.py 100% 호환)
    .venv/bin/python src/upcycle_loop.py unroll \
        --in runs/upcycle_400M_core4x3/best.pt \
        --out runs/upcycle_400M_core4x3/best_unrolled_38L.pt --verify
"""
import argparse
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import GPTv2, build_exec_plan  # noqa: E402


def _copy_block(sd, src_idx, dst_idx, zero_out=False, scale_attn=None, scale_ffn=None,
                n1_weight=None, n2_weight=None):
    prefix_s = f'blocks.{src_idx}.'
    prefix_d = f'blocks.{dst_idx}.'
    out = {}
    for k, v in sd.items():
        if not k.startswith(prefix_s):
            continue
        sub = k[len(prefix_s):]
        t = v.clone()
        if sub == 'n1.weight' and n1_weight is not None:
            t = n1_weight.clone().to(t.dtype)
        elif sub == 'n2.weight' and n2_weight is not None:
            t = n2_weight.clone().to(t.dtype)
        elif zero_out and (sub == 'attn.wo.weight' or sub == 'ffn.w_down.weight'):
            t.zero_()
        elif sub == 'attn.wo.weight' and scale_attn is not None:
            sc = scale_attn.float().view(-1, 1) if torch.is_tensor(scale_attn) and scale_attn.ndim == 1 else float(scale_attn)
            t = (t.float() * sc).to(t.dtype)
        elif sub == 'ffn.w_down.weight' and scale_ffn is not None:
            sc = scale_ffn.float().view(-1, 1) if torch.is_tensor(scale_ffn) and scale_ffn.ndim == 1 else float(scale_ffn)
            t = (t.float() * sc).to(t.dtype)
        out[prefix_d + sub] = t
    return out


def upcycle_core(ck, n_new=4, insert_at=None, repeats=3, use_gate=False):
    """LLaMA Pro Block Expansion + B안 Recurrent Core (새 n_new층만 R회 반복)."""
    cfg = copy.deepcopy(ck['cfg'])
    L = int(cfg['n_layer'])
    ins = L // 2 if insert_at is None else int(insert_at)
    assert 1 <= ins <= L, f'insert_at={ins} 범위 오류 (1..{L})'
    assert n_new >= 1 and repeats >= 1

    old_sd = ck['model']
    new_sd = {k: v.clone() for k, v in old_sd.items() if not k.startswith('blocks.')}
    for i in range(ins):
        new_sd.update(_copy_block(old_sd, i, i))
    for j in range(n_new):
        new_sd.update(_copy_block(old_sd, ins - 1, ins + j, zero_out=True))
    for i in range(ins, L):
        new_sd.update(_copy_block(old_sd, i, i + n_new))

    new_L = L + n_new
    cfg['n_layer'] = new_L
    cfg['loop_start'] = ins
    cfg['loop_end'] = ins + n_new
    cfg['loop_repeats'] = int(repeats)
    cfg['loop_mode'] = 'core'
    cfg['loop_gate'] = bool(use_gate)
    cfg['upcycle_new_blocks'] = list(range(ins, ins + n_new))

    _, n_gates = build_exec_plan(new_L, ins, ins + n_new, repeats, 'core', use_gate)
    if n_gates > 0:
        new_sd['loop_gates'] = torch.zeros(n_gates, dtype=torch.float32)

    out_ck = {k: copy.deepcopy(v) for k, v in ck.items() if k not in ('model', 'opt', 'scaler')}
    out_ck['cfg'] = cfg
    out_ck['model'] = new_sd
    out_ck['iter'] = 0
    return out_ck


def upcycle_uploop(ck, start=4, end=None, repeats=2, mode='local', chunk_size=6,
                   gate_type='vector', sep_norm=True):
    """UpLoop (local 또는 chunk): 기존 [start, end) 층에 0-초기화 게이트(+2회차 전용 RMSNorm) 루프 적용."""
    cfg = copy.deepcopy(ck['cfg'])
    L = int(cfg['n_layer'])
    C = int(cfg['n_embd'])
    ls = int(start)
    le = (L - 4) if end is None else int(end)
    assert 0 <= ls < le <= L and repeats >= 2
    assert mode in ('local', 'chunk'), f'mode={mode}'
    assert gate_type in ('scalar', 'vector'), f'gate_type={gate_type}'

    new_sd = {k: v.clone() for k, v in ck['model'].items()}
    cfg['loop_start'] = ls
    cfg['loop_end'] = le
    cfg['loop_repeats'] = int(repeats)
    cfg['loop_mode'] = mode
    cfg['loop_gate'] = True
    cfg['loop_gate_type'] = gate_type
    cfg['loop_sep_norm'] = bool(sep_norm)
    if mode == 'chunk':
        cfg['loop_chunk_size'] = int(chunk_size)

    plan, n_gates = build_exec_plan(L, ls, le, repeats, mode, True, chunk_size if mode == 'chunk' else 0)
    if gate_type == 'vector':
        new_sd['loop_gate_attn'] = torch.zeros(n_gates, C, dtype=torch.float32)
        new_sd['loop_gate_ffn'] = torch.zeros(n_gates, C, dtype=torch.float32)
    else:
        new_sd['loop_gates'] = torch.zeros(n_gates, dtype=torch.float32)

    if sep_norm:
        for phys_i, g_i in plan:
            if g_i is not None:
                new_sd[f'loop_n1.{g_i}.weight'] = ck['model'][f'blocks.{phys_i}.n1.weight'].clone()
                new_sd[f'loop_n2.{g_i}.weight'] = ck['model'][f'blocks.{phys_i}.n2.weight'].clone()

    out_ck = {k: copy.deepcopy(v) for k, v in ck.items() if k not in ('model', 'opt', 'scaler')}
    out_ck['cfg'] = cfg
    out_ck['model'] = new_sd
    out_ck['iter'] = 0
    return out_ck


def unroll_loop_checkpoint(ck):
    """학습된 Looped GPTv2 체크포인트를 표준 GPTv2(loop_repeats=1)로 무손실 언롤한다.

    스칼라/분리형 벡터 게이트(tanh(g_attn), tanh(g_ffn))는 wo.weight·w_down.weight의 행에
    대수적으로 흡수하고, 2회차 전용 RMSNorm(loop_n1, loop_n2)은 해당 언롤 층의 n1·n2로 복사한다.
    """
    cfg = copy.deepcopy(ck['cfg'])
    L = int(cfg['n_layer'])
    old_sd = ck['model']
    plan, n_gates = build_exec_plan(
        L,
        loop_start=cfg.get('loop_start', 0),
        loop_end=cfg.get('loop_end', 0),
        loop_repeats=cfg.get('loop_repeats', 1),
        loop_mode=cfg.get('loop_mode', 'core'),
        loop_gate=bool(cfg.get('loop_gate', False)),
        loop_chunk_size=cfg.get('loop_chunk_size', 0),
    )
    gate_type = cfg.get('loop_gate_type', 'scalar')
    sep_norm = bool(cfg.get('loop_sep_norm', False))
    gates = old_sd.get('loop_gates')
    g_attn = old_sd.get('loop_gate_attn')
    g_ffn = old_sd.get('loop_gate_ffn')
    if n_gates > 0:
        if gate_type == 'vector':
            assert g_attn is not None and g_ffn is not None and g_attn.shape[0] == n_gates
        else:
            assert gates is not None and len(gates) == n_gates

    skip_keys = {'loop_gates', 'loop_gate_attn', 'loop_gate_ffn'}
    new_sd = {
        k: v.clone() for k, v in old_sd.items()
        if not k.startswith(('blocks.', 'loop_n1.', 'loop_n2.')) and k not in skip_keys
    }
    for new_i, (phys_i, g_i) in enumerate(plan):
        sa = sf = n1_w = n2_w = None
        if g_i is not None:
            if gate_type == 'vector':
                sa = torch.tanh(g_attn[g_i])
                sf = torch.tanh(g_ffn[g_i])
            else:
                sa = sf = float(torch.tanh(gates[g_i]).item())
            if sep_norm:
                n1_w = old_sd[f'loop_n1.{g_i}.weight']
                n2_w = old_sd[f'loop_n2.{g_i}.weight']
        new_sd.update(_copy_block(old_sd, phys_i, new_i, scale_attn=sa, scale_ffn=sf,
                                  n1_weight=n1_w, n2_weight=n2_w))

    cfg['n_layer'] = len(plan)
    for k in ('loop_start', 'loop_end', 'loop_repeats', 'loop_mode', 'loop_gate',
              'loop_gate_type', 'loop_sep_norm', 'loop_chunk_size', 'upcycle_new_blocks'):
        cfg.pop(k, None)

    out_ck = {k: copy.deepcopy(v) for k, v in ck.items() if k not in ('model', 'opt', 'scaler')}
    out_ck['cfg'] = cfg
    out_ck['model'] = new_sd
    return out_ck


@torch.no_grad()
def verify_equivalence(ck_a, ck_b, label=''):
    """두 체크포인트의 순전파 로짓이 수치적으로 동일한지 검증한다."""
    ma = GPTv2(ck_a['cfg'], drop=0.0).eval()
    ma.load_state_dict(ck_a['model'])
    mb = GPTv2(ck_b['cfg'], drop=0.0).eval()
    mb.load_state_dict(ck_b['model'])
    torch.manual_seed(0)
    idx = torch.randint(0, ck_a['cfg']['vocab_size'], (2, 24))
    la, _ = ma(idx)
    lb, _ = mb(idx)
    diff = (la.float() - lb.float()).abs().max().item()
    na = sum(p.numel() for p in ma.parameters()) / 1e6
    nb = sum(p.numel() for p in mb.parameters()) / 1e6
    print(f'[verify {label}] {na:.2f}M ({ma.effective_layers}L) vs {nb:.2f}M ({mb.effective_layers}L) '
          f'→ max_abs_diff={diff:.2e}', flush=True)
    assert diff < 1e-4, f'항등성/언롤 검증 실패: diff={diff}'
    return diff


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_core = sub.add_parser('core', help='B안 Block Expansion + Recurrent Core')
    p_core.add_argument('--in', dest='in_path', required=True)
    p_core.add_argument('--out', required=True)
    p_core.add_argument('--n-new', type=int, default=4)
    p_core.add_argument('--insert-at', type=int, default=None)
    p_core.add_argument('--repeats', type=int, default=3)
    p_core.add_argument('--gate', action='store_true', help='r>=2에 0-초기화 게이트도 추가')
    p_core.add_argument('--verify', action='store_true')

    p_up = sub.add_parser('uploop', help='UpLoop (local 또는 chunk 게이트 루프)')
    p_up.add_argument('--in', dest='in_path', required=True)
    p_up.add_argument('--out', required=True)
    p_up.add_argument('--start', type=int, default=4)
    p_up.add_argument('--end', type=int, default=None)
    p_up.add_argument('--repeats', type=int, default=2)
    p_up.add_argument('--mode', default='local', choices=('local', 'chunk'))
    p_up.add_argument('--chunk-size', type=int, default=6)
    p_up.add_argument('--gate-type', default='vector', choices=('scalar', 'vector'))
    p_up.add_argument('--no-sep-norm', action='store_true')
    p_up.add_argument('--verify', action='store_true')

    p_un = sub.add_parser('unroll', help='Looped 체크포인트 → 표준 GPTv2 무손실 언롤')
    p_un.add_argument('--in', dest='in_path', required=True)
    p_un.add_argument('--out', required=True)
    p_un.add_argument('--verify', action='store_true')

    a = ap.parse_args()
    ck = torch.load(a.in_path, map_location='cpu', weights_only=False)
    if a.cmd == 'core':
        out_ck = upcycle_core(ck, n_new=a.n_new, insert_at=a.insert_at, repeats=a.repeats, use_gate=a.gate)
    elif a.cmd == 'uploop':
        out_ck = upcycle_uploop(
            ck, start=a.start, end=a.end, repeats=a.repeats,
            mode=a.mode, chunk_size=a.chunk_size,
            gate_type=a.gate_type, sep_norm=not a.no_sep_norm,
        )
    else:
        out_ck = unroll_loop_checkpoint(ck)

    if a.verify:
        verify_equivalence(ck, out_ck, label=a.cmd)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(out_ck, a.out)
    print(f'저장 완료: {a.out} (n_layer={out_ck["cfg"]["n_layer"]}, '
          f'loop={out_ck["cfg"].get("loop_mode", "none")}×{out_ck["cfg"].get("loop_repeats", 1)})')


if __name__ == '__main__':
    main()
