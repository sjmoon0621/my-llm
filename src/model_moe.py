"""Fine-Grained Mixture of Experts (MoE) 아키텍처 — GPTv2 확장 (Qwen3-MoE + DeepSeek-V3 호환)

기존 dense GPTv2 (`src/model_v2.py`)의 Attention · RMSNorm · QK-Norm · RoPE 규약을
그대로 유지한 채, FFN(SwiGLU)만 **Fine-Grained MoE**로 대체한다.

────────────────────────────────────────────────────────────────
왜 이 구조인가 (`notes/52-Fine-Grained-MoE-Upcycling-설계-2026-12-17.md`)
────────────────────────────────────────────────────────────────
1. **Fine-Grained 분할 (Ludziejewski et al., ICML 2024; NVIDIA arXiv:2410.07524):**
   큰 Dense FFN 하나를 통째로 복제(Mixtral식 G=1)하는 대신, 은닉 차원 h를 G=4로
   쪼개고 각 샤드를 M배 복제해 24E top-4를 만든다. 조합 수가 C(24,4)=10,626으로 늘고,
   노이즈/빈 슬롯(zero-pad → 768)에 새 지식을 채우기 좋다.

2. **Aux-Loss-Free 동적 바이어스 (DeepSeek-V3/V4):**
   라우터 확률에 보조 손실 그래디언트를 섞지 않고, top-k **선택**에만 동적 바이어스
   `expert_bias`를 더해 부하를 맞춘다. 실제 가중합에는 바이어스 없는 순수 확률을 쓴다.
   학습 말미 cooldown에서 `expert_bias -> 0`으로 감쇠하면 `llama.cpp`의 `qwen3moe`
   GGUF 스펙과 추가 텐서 없이 100% 호환된다.

3. **Pure PyTorch Dropless Token-Choice (OLMoE, ICLR 2025, 0-Loop Batched BMM):**
   커스텀 CUDA 커널 없이 `(N*k)` 쌍을 expert_id로 정렬(`argsort`)한 뒤,
   Python 전문가 루프 없이 패딩 버퍼 `(E, max_c, C)` 위에서 `torch.bmm` 3회로
   전 전문가를 병렬 계산하고 out-of-place `index_add`로 합산한다. 토큰 드롭이 없고
   M1 MPS(루프 대비 7배 가속)·CUDA·CPU 모두 동일 코드로 동작한다.

4. **GShard 그룹 단위 순수 `einsum` 정적 디스패치 (`use_static_capacity=True`, TPU XLA용):**
   전역 `index_add`(ScatterAdd)나 긴 `cumsum`은 26층 XLA GSPMD 컴파일 시 호스트 RAM 폭발을 일으킨다.
   시퀀스를 칩 내부 소그룹 `S <= capacity_group_size`(기본 512)로 쪼갠 뒤 `(G, S, E, cap)`
   마스크와 순수 `torch.einsum` 5회(`dispatch→gate/up→down→combine`)만으로 처리해
   Scatter/Gather·호스트 동기화를 0으로 없앤다. 파라미터 `state_dict`는 CUDA와 100% 동일하다.
"""
import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from model_v2 import Attention, Block as DenseBlock, RMSNorm, apply_rope, rope_tables


def _compute_swiglu_hidden(n_embd, multiple_of=64):
    h = int(2 * (4 * n_embd) / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


class FineGrainedMoE(nn.Module):
    """Fine-Grained SwiGLU MoE 층 (Q = softmax-then-topK + Aux-Loss-Free 동적 바이어스).

    매개변수 형상 (GGUF `qwen3moe`와 1:1 대응):
      router.weight : (E, C)       -> ffn_gate_inp.weight
      w_gate        : (E, h_exp, C)-> ffn_gate_exps.weight
      w_up          : (E, h_exp, C)-> ffn_up_exps.weight
      w_down        : (E, C, h_exp)-> ffn_down_exps.weight
    """

    def __init__(self, C, n_experts, top_k, expert_hidden, norm_topk_prob=True,
                 use_grouped_mm=False, use_static_capacity=False, capacity_factor=1.25,
                 capacity_group_size=512):
        super().__init__()
        self.n_embd = C
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.expert_hidden = int(expert_hidden)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.use_grouped_mm = bool(use_grouped_mm)
        self.use_static_capacity = bool(use_static_capacity)
        self.capacity_factor = float(capacity_factor)
        self.capacity_group_size = int(capacity_group_size)

        self.router = nn.Linear(C, self.n_experts, bias=False)
        self.w_gate = nn.Parameter(torch.empty(self.n_experts, self.expert_hidden, C))
        self.w_up = nn.Parameter(torch.empty(self.n_experts, self.expert_hidden, C))
        self.w_down = nn.Parameter(torch.empty(self.n_experts, C, self.expert_hidden))

        # DeepSeek-V3 Aux-Loss-Free 부하 균형용 동적 바이어스 (역전파 대상 아님)
        self.register_buffer('expert_bias', torch.zeros(self.n_experts), persistent=True)

        # 최근 forward 통계/손실 (학습 루프 및 모니터링에서 읽음)
        self.last_load = None
        self.last_z_loss = None
        self.last_aux_loss = None
        self.last_drop_frac = None

    def forward(self, x, virtual_group_mode=False):
        B, T, C = x.shape
        if self.use_static_capacity:
            # TPU XLA용 GShard 그룹 단위 순수 einsum 정적 디스패치 (ScatterAdd/전역 cumsum 제거)
            S = T if T <= self.capacity_group_size else max(
                d for d in range(1, self.capacity_group_size + 1) if T % d == 0
            )
            G_grp = B * (T // S)
            x_g = x.reshape(G_grp, S, C)
            E = self.n_experts

            rdtype = torch.float64 if x_g.dtype == torch.float64 else torch.float32
            router_logits = F.linear(x_g.to(rdtype), self.router.weight.to(rdtype))
            probs = F.softmax(router_logits, dim=-1)                # (G, S, E)
            sel_logits = router_logits + self.expert_bias.to(rdtype)

            if virtual_group_mode:
                assert E % self.top_k == 0, f'n_experts={E} must be divisible by top_k={self.top_k}'
                G_vg = self.top_k
                M = E // G_vg
                local_idx = sel_logits.view(G_grp, S, G_vg, M).argmax(dim=-1)
                offsets = torch.arange(G_vg, device=x.device).view(1, 1, G_vg) * M
                topk_idx = local_idx + offsets                      # (G, S, K)
                topk_w = torch.full((G_grp, S, self.top_k), 1.0 / self.top_k,
                                    device=x.device, dtype=rdtype)
            else:
                topk_idx = sel_logits.topk(self.top_k, dim=-1).indices  # (G, S, K)
                topk_w = probs.gather(-1, topk_idx)                     # (G, S, K)
                if self.norm_topk_prob:
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            oh_i = F.one_hot(topk_idx, num_classes=E).to(torch.int32)   # (G, S, K, E)
            counts = oh_i.sum(dim=(0, 1, 2)).to(rdtype)                 # (E,)
            load = counts / max(G_grp * S * self.top_k, 1)
            self.last_load = load.detach()
            self.last_z_loss = (torch.logsumexp(router_logits, dim=-1) ** 2).mean()
            self.last_aux_loss = E * (self.last_load * probs.mean(dim=(0, 1))).sum()

            mask_e = oh_i.sum(dim=2)                                    # (G, S, E) in {0, 1}
            weight_e = (oh_i.to(rdtype) * topk_w.unsqueeze(-1)).sum(dim=2)
            cap = max(1, math.ceil((S * self.top_k / E) * self.capacity_factor))
            pos_1based = torch.cumsum(mask_e, dim=1) * mask_e           # 칩 내부 S<=512 로컬 cumsum
            valid = (pos_1based > 0) & (pos_1based <= cap)
            dropped = (pos_1based > cap).to(rdtype).sum()
            self.last_drop_frac = (dropped / max(G_grp * S * self.top_k, 1)).detach()

            dt = x_g.dtype
            slot_idx = (pos_1based - 1).clamp(0, cap - 1).long()
            dispatch = F.one_hot(slot_idx, num_classes=cap).to(dt) * valid.to(dt).unsqueeze(-1)
            combine = dispatch * weight_e.to(dt).unsqueeze(-1)          # (G, S, E, P)

            bx = torch.einsum('gsep,gsd->gepd', dispatch, x_g)          # (G, E, P, C)
            gate = F.silu(torch.einsum('gepd,ehd->geph', bx, self.w_gate.to(dt)))
            up = torch.einsum('gepd,ehd->geph', bx, self.w_up.to(dt))
            by = torch.einsum('geph,edh->gepd', gate * up, self.w_down.to(dt))
            out = torch.einsum('gsep,gepd->gsd', combine, by)           # (G, S, C)
            return out.reshape(B, T, C)

        N = B * T
        x_flat = x.reshape(N, C)

        # OLMoE: 저정밀(fp16/bf16)에서도 라우터 폭주를 막기 위해 float32로 계산
        # (단 float64 검증 모드에서는 float64 유지, autocast/half에서도 안전하도록 weight도 캐스팅)
        rdtype = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
        router_logits = F.linear(x_flat.to(rdtype), self.router.weight.to(rdtype))
        probs = F.softmax(router_logits, dim=-1)                # (N, E)
        # Aux-Loss-Free 동적 바이어스는 로짓 공간에서 더해 E 크기에 무관하게 스케일 일관성 유지
        sel_logits = router_logits + self.expert_bias.to(rdtype)

        if virtual_group_mode:
            assert self.n_experts % self.top_k == 0, (
                f'n_experts={self.n_experts} must be divisible by top_k={self.top_k}'
            )
            G = self.top_k
            M = self.n_experts // G
            local_idx = sel_logits.view(N, G, M).argmax(dim=-1) # (N, G)
            offsets = torch.arange(G, device=x.device).unsqueeze(0) * M
            topk_idx = local_idx + offsets                      # (N, k)
            # Step-0 항등성 대조: 각 Virtual Group에 동일 비중(1/k) 부여
            topk_w = torch.full((N, self.top_k), 1.0 / self.top_k,
                                device=x.device, dtype=rdtype)
        else:
            topk_idx = sel_logits.topk(self.top_k, dim=-1).indices  # (N, k)
            # 가중합에는 바이어스 없는 순수 확률만 사용
            topk_w = probs.gather(-1, topk_idx)                     # (N, k)
            if self.norm_topk_prob:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        self.last_drop_frac = None
        if not self.training and N == 1:
            # 단일 토큰 디코드 fast-path: argsort/패딩 32E bmm 없이 Top-K 전문가만 직접 연산
            idx = topk_idx[0]                                   # (k,)
            dt = x_flat.dtype
            x0 = x_flat[0]                                      # (C,)
            gate = F.silu(torch.einsum('d,khd->kh', x0, self.w_gate[idx].to(dt)))
            up = torch.einsum('d,khd->kh', x0, self.w_up[idx].to(dt))
            y = torch.einsum('kh,kdh->kd', gate * up, self.w_down[idx].to(dt))
            out = (y * topk_w[0].to(dt).unsqueeze(-1)).sum(dim=0, keepdim=True)
            return out.view(B, T, C)
        flat_exp = topk_idx.reshape(-1)                             # (N*k,)
        counts = torch.bincount(flat_exp, minlength=self.n_experts) # (E,)
        load = counts.float() / max(N * self.top_k, 1)
        self.last_load = load.detach()
        self.last_z_loss = (torch.logsumexp(router_logits, dim=-1) ** 2).mean()
        self.last_aux_loss = self.n_experts * (self.last_load * probs.mean(dim=0)).sum()

        # Dropless Token-Choice (0-loop padded batched bmm):
        # expert별 Python 루프 없이 (E, max_c, C) 버퍼에 out-of-place 배치 후
        # bmm 3회로 병렬 계산하고 빈 슬롯은 읽지 않는다.
        flat_tok = torch.arange(N, device=x.device).repeat_interleave(self.top_k)
        flat_w = topk_w.reshape(-1).to(x.dtype)
        order = torch.argsort(flat_exp)
        se = flat_exp[order]
        st = flat_tok[order]
        sw = flat_w[order]
        if (self.use_grouped_mm and x_flat.is_cuda and x_flat.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(x_flat.device)[0] >= 8
                and hasattr(F, 'grouped_mm')):
            xs = x_flat[st].contiguous()
            offs = counts.cumsum(0, dtype=torch.int32)
            dt = xs.dtype
            gate = F.silu(F.grouped_mm(xs, self.w_gate.to(dt).transpose(1, 2), offs=offs))
            up = F.grouped_mm(xs, self.w_up.to(dt).transpose(1, 2), offs=offs)
            sy = F.grouped_mm(
                (gate * up).contiguous(),
                self.w_down.to(dt).transpose(1, 2),
                offs=offs,
            ) * sw.unsqueeze(-1)
        else:
            max_c = int(counts.max().item())
            if max_c == 0:
                return x_flat.new_zeros((B, T, C))
            starts = counts.cumsum(0) - counts
            pos_in_e = torch.arange(se.numel(), device=x.device) - starts[se]
            flat_slot = se * max_c + pos_in_e
            bx = x_flat.new_zeros((self.n_experts * max_c, C)).index_copy(
                0, flat_slot, x_flat[st]
            ).view(self.n_experts, max_c, C)
            dt = bx.dtype
            gate = F.silu(torch.bmm(bx, self.w_gate.to(dt).transpose(1, 2)))
            up = torch.bmm(bx, self.w_up.to(dt).transpose(1, 2))
            by = torch.bmm(gate * up, self.w_down.to(dt).transpose(1, 2))
            sy = by.reshape(self.n_experts * max_c, C)[flat_slot] * sw.unsqueeze(-1)
        out = x_flat.new_zeros((N, C)).index_add(0, st, sy)

        return out.view(B, T, C)

    @torch.no_grad()
    def update_bias(self, gamma):
        if self.last_load is None or gamma <= 0:
            return
        target = 1.0 / self.n_experts
        self.expert_bias.add_(gamma * torch.sign(target - self.last_load))
        self.expert_bias.sub_(self.expert_bias.mean())


class MoEBlock(nn.Module):
    def __init__(self, C, n_head, n_kv_head, drop, qk_norm, n_experts, top_k,
                 expert_hidden, norm_topk_prob=True, use_grouped_mm=False,
                 use_static_capacity=False, capacity_factor=1.25, capacity_group_size=512):
        super().__init__()
        self.n1, self.n2 = RMSNorm(C), RMSNorm(C)
        self.attn = Attention(C, n_head, n_kv_head, drop, qk_norm)
        self.ffn = FineGrainedMoE(
            C, n_experts, top_k, expert_hidden, norm_topk_prob,
            use_grouped_mm=use_grouped_mm,
            use_static_capacity=use_static_capacity,
            capacity_factor=capacity_factor,
            capacity_group_size=capacity_group_size,
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x, freqs_cis, cache=None, pos=0, virtual_group_mode=False):
        if cache is None:
            x = x + self.drop(self.attn(self.n1(x), freqs_cis))
            x = x + self.drop(self.ffn(self.n2(x), virtual_group_mode=virtual_group_mode))
            return x
        y, cache = self.attn(self.n1(x), freqs_cis, cache, pos)
        x = x + self.drop(y)
        x = x + self.drop(self.ffn(self.n2(x), virtual_group_mode=virtual_group_mode))
        return x, cache


class MTPHead(nn.Module):
    """DeepSeek-V3 스타일 Multi-Token Prediction (+1 head, 학습 전용).

    t 위치에서 메인 백본의 마지막 hidden h_t(pre-norm)와 정답 다음 토큰 임베딩
    Emb(x_{t+1})을 각각 RMSNorm 후 concat → Linear(2C -> C) → 경량 Transformer 1층을
    거쳐 x_{t+2}를 예측한다. 추론 및 GGUF 변환(to_gguf_qwen3moe.py) 시에는
    완전히 떼어낼 수 있어 추론 파라미터/지연 증가가 0이다.
    """

    def __init__(self, C, n_head, n_kv_head, drop, qk_norm):
        super().__init__()
        self.norm_h = RMSNorm(C)
        self.norm_e = RMSNorm(C)
        self.proj = nn.Linear(2 * C, C, bias=False)
        self.block = DenseBlock(C, n_head, n_kv_head, drop, qk_norm)
        self.norm_out = RMSNorm(C)

    def forward(self, h_prev, next_tok_emb, freqs_cis, use_ckpt=False):
        z = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(next_tok_emb)], dim=-1))
        if use_ckpt and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            z = checkpoint(lambda a, b: self.block(a, b), z, freqs_cis, use_reentrant=False)
        else:
            z = self.block(z, freqs_cis)
        return self.norm_out(z)


class GPTv2MoE(nn.Module):
    """GPTv2와 동일한 외부 인터페이스를 가지는 Fine-Grained MoE 모델."""

    def __init__(self, cfg, drop=0.1, init_weights=True):
        super().__init__()
        C, T, V, L = (cfg['n_embd'], cfg['block_size'],
                      cfg['vocab_size'], cfg['n_layer'])
        H = cfg['n_head']
        KV = cfg.get('n_kv_head', H)
        E = int(cfg['n_experts'])
        K = int(cfg['top_k'])
        h_dense = _compute_swiglu_hidden(C, cfg.get('multiple_of', 64))
        h_exp = int(cfg.get('expert_hidden', h_dense // K))
        norm_topk = bool(cfg.get('norm_topk_prob', True))

        self.cfg = dict(cfg)
        self.block_size = T
        self.n_experts = E
        self.top_k = K
        self.expert_hidden = h_exp
        self.virtual_groups = int(cfg.get('virtual_groups', K))
        self.qk_norm = bool(cfg.get('qk_norm', False))
        self.z_loss = float(cfg.get('z_loss', 0.0))
        self.router_z_loss_coef = float(cfg.get('router_z_loss_coef', 1e-3))
        self.aux_loss_coef = float(cfg.get('aux_loss_coef', 0.0))
        self.mtp_weight = float(cfg.get('mtp_weight', 0.0))
        self.use_mtp = bool(cfg.get('use_mtp', self.mtp_weight > 0.0))
        self.use_grouped_mm = bool(cfg.get('use_grouped_mm', False))
        self.use_static_capacity = bool(cfg.get('use_static_capacity', False))
        self.capacity_factor = float(cfg.get('capacity_factor', 1.25))
        self.capacity_group_size = int(cfg.get('capacity_group_size', 512))
        self.grad_ckpt = False

        self.tok_emb = nn.Embedding(V, C)
        self.blocks = nn.ModuleList([
            MoEBlock(C, H, KV, drop, self.qk_norm, E, K, h_exp, norm_topk,
                     use_grouped_mm=self.use_grouped_mm,
                     use_static_capacity=self.use_static_capacity,
                     capacity_factor=self.capacity_factor,
                     capacity_group_size=self.capacity_group_size)
            for _ in range(L)
        ])
        self.norm_f = RMSNorm(C)
        self.head = nn.Linear(C, V, bias=False)
        if cfg.get('tie_emb', True):
            self.head.weight = self.tok_emb.weight
        self.mtp = MTPHead(C, H, KV, drop, self.qk_norm) if self.use_mtp else None

        self.register_buffer(
            'freqs_cis',
            rope_tables(C // H, T, float(cfg.get('rope_theta', 10000.0))),
            persistent=False,
        )
        self.last_moe_stats = {}
        if init_weights:
            self.apply(self._init)
            out_std = 0.02 / math.sqrt(2 * L)
            for n, p in self.named_parameters():
                if (n.endswith('wo.weight') or n.endswith('w_down')
                        or (n.startswith('mtp.') and n.endswith('w_down.weight'))):
                    nn.init.normal_(p, 0.0, out_std)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, FineGrainedMoE):
            nn.init.normal_(m.w_gate, 0.0, 0.02)
            nn.init.normal_(m.w_up, 0.0, 0.02)
            nn.init.normal_(m.router.weight, 0.0, 0.01)

    def forward(self, idx, targets=None, caches=None, pos=0, virtual_group_mode=False):
        B, T = idx.shape
        x = self.tok_emb(idx)
        f = self.freqs_cis
        if caches is None:
            f = f[:T]
            use_ckpt = self.grad_ckpt and torch.is_grad_enabled()
            if use_ckpt:
                from torch.utils.checkpoint import checkpoint
            for blk in self.blocks:
                if use_ckpt:
                    x = checkpoint(
                        lambda a, b, _blk=blk: _blk(a, b, None, 0, virtual_group_mode),
                        x, f, use_reentrant=False,
                    )
                else:
                    x = blk(x, f, virtual_group_mode=virtual_group_mode)
            logits = self.head(self.norm_f(x))
            self._collect_stats()
            if targets is None:
                return logits, None
            ce_loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            loss = ce_loss
            mtp_loss_val = None
            if self.training and self.mtp is not None and self.mtp_weight > 0 and T > 1:
                # SFT(-100 마스킹)에서도 embedding 인덱스 오류가 나지 않게 idx[:, 1:]로 보정
                next_ids = torch.where(targets[:, :-1] >= 0, targets[:, :-1], idx[:, 1:])
                mtp_h = self.mtp(x[:, :-1, :], self.tok_emb(next_ids), f[:T - 1], use_ckpt=use_ckpt)
                mtp_logits = self.head(mtp_h)
                mtp_loss = F.cross_entropy(
                    mtp_logits.reshape(-1, mtp_logits.size(-1)),
                    targets[:, 1:].reshape(-1),
                )
                loss = loss + self.mtp_weight * mtp_loss
                mtp_loss_val = float(mtp_loss.detach())
            if self.z_loss > 0 and self.training:
                lz = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.z_loss * (lz ** 2).mean()
            rz = self._mean_router_z_loss()
            aux_sum = self._sum_aux_loss()
            aux_mean = aux_sum / max(len(self.blocks), 1)
            if self.training:
                if self.router_z_loss_coef > 0:
                    loss = loss + self.router_z_loss_coef * rz
                if self.aux_loss_coef > 0:
                    # 층 수 L이 커져도 층당 라우터 균형 그래디언트가 1/L로 희석되지 않게 합산
                    loss = loss + self.aux_loss_coef * aux_sum
            self.last_moe_stats.update({
                'ce_loss': float(ce_loss.detach()),
                'router_z_loss': float(rz.detach()),
                'aux_loss': float(aux_mean.detach()),
            })
            if mtp_loss_val is not None:
                self.last_moe_stats['mtp_loss'] = mtp_loss_val
            return logits, loss

        new = []
        for blk, c in zip(self.blocks, caches):
            x, c = blk(x, f, c, pos, virtual_group_mode=virtual_group_mode)
            new.append(c)
        return self.head(self.norm_f(x)), new

    def _mean_router_z_loss(self):
        vals = [b.ffn.last_z_loss for b in self.blocks if b.ffn.last_z_loss is not None]
        if not vals:
            return self.tok_emb.weight.new_zeros((), dtype=torch.float32)
        return torch.stack(vals).mean()

    def _sum_aux_loss(self):
        vals = [b.ffn.last_aux_loss for b in self.blocks if b.ffn.last_aux_loss is not None]
        if not vals:
            return self.tok_emb.weight.new_zeros((), dtype=torch.float32)
        return torch.stack(vals).sum()

    @torch.no_grad()
    def _collect_stats(self):
        loads = [b.ffn.last_load for b in self.blocks if b.ffn.last_load is not None]
        if not loads:
            self.last_moe_stats = {}
            return
        stacked = torch.stack(loads, dim=0)     # (L, E)
        mean_load = 1.0 / self.n_experts
        max_over_mean = float((stacked.max(dim=-1).values / mean_load).mean())
        p = stacked.clamp_min(1e-12)
        entropy = -(p * p.log()).sum(dim=-1)
        entropy_ratio = float((entropy / math.log(self.n_experts)).mean())
        self.last_moe_stats = {
            'load_max_over_mean': max_over_mean,
            'load_entropy_ratio': entropy_ratio,
            'load_min': float(stacked.min()),
            'load_max': float(stacked.max()),
        }

    @torch.no_grad()
    def update_expert_biases(self, gamma):
        for blk in self.blocks:
            blk.ffn.update_bias(gamma)

    @torch.no_grad()
    def decay_expert_biases(self, factor):
        for blk in self.blocks:
            blk.ffn.expert_bias.mul_(factor)

    def set_grouped_mm(self, enabled):
        self.use_grouped_mm = bool(enabled)
        self.cfg['use_grouped_mm'] = self.use_grouped_mm
        for blk in self.blocks:
            blk.ffn.use_grouped_mm = self.use_grouped_mm

    def set_static_capacity(self, enabled, capacity_factor=None, capacity_group_size=None):
        self.use_static_capacity = bool(enabled)
        self.cfg['use_static_capacity'] = self.use_static_capacity
        if capacity_factor is not None:
            self.capacity_factor = float(capacity_factor)
            self.cfg['capacity_factor'] = self.capacity_factor
        if capacity_group_size is not None:
            self.capacity_group_size = int(capacity_group_size)
            self.cfg['capacity_group_size'] = self.capacity_group_size
        for blk in self.blocks:
            blk.ffn.use_static_capacity = self.use_static_capacity
            if capacity_factor is not None:
                blk.ffn.capacity_factor = self.capacity_factor
            if capacity_group_size is not None:
                blk.ffn.capacity_group_size = self.capacity_group_size

    @torch.no_grad()
    def mean_intra_group_cosine(self, n_groups=None):
        """같은 Virtual Group에서 복제된 expert 간 평균 코사인 유사도를 계산한다.

        Step 0에서는 1.0(동일 복제본, 패딩 노이즈 제외)이며, 학습이 진행되어
        expert들이 분화할수록 1.0보다 낮아진다.
        """
        G = int(n_groups or self.virtual_groups)
        assert self.n_experts % G == 0
        M = self.n_experts // G
        if M < 2:
            return 1.0
        sims = []
        for blk in self.blocks:
            ffn = blk.ffn
            # w_gate, w_up, w_down 전체를 expert당 1벡터로 펴서 비교
            flat = torch.cat([
                ffn.w_gate.float().reshape(self.n_experts, -1),
                ffn.w_up.float().reshape(self.n_experts, -1),
                ffn.w_down.float().reshape(self.n_experts, -1),
            ], dim=-1)
            normed = F.normalize(flat, dim=-1)
            for g in range(G):
                grp = normed[g * M:(g + 1) * M]
                mat = grp @ grp.t()
                triu = torch.triu_indices(M, M, offset=1, device=mat.device)
                sims.append(mat[triu[0], triu[1]].mean())
        return float(torch.stack(sims).mean())

    def param_breakdown(self):
        mtp_params = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        total = sum(p.numel() for p in self.parameters())
        exp_params = sum(
            b.ffn.w_gate.numel() + b.ffn.w_up.numel() + b.ffn.w_down.numel()
            for b in self.blocks
        )
        active_exp = int(round(exp_params * (self.top_k / self.n_experts)))
        # MTP 헤드는 학습 전용이며 추론/GGUF 변환 시 제거되므로 추론 active 파라미터에서 제외
        backbone_total = total - mtp_params
        active = (backbone_total - exp_params) + active_exp
        return {
            'total_params': total,
            'infer_total_params': backbone_total,
            'active_params': active,
            'expert_params': exp_params,
            'common_params': backbone_total - exp_params,
            'mtp_params': mtp_params,
        }

    def empty_cache(self):
        return [(None, None) for _ in self.blocks]

    def grow_positions(self, new_T):
        hd = self.freqs_cis.shape[1] * 2
        self.freqs_cis = rope_tables(
            hd, new_T, float(self.cfg.get('rope_theta', 10000.0)),
            device=self.tok_emb.weight.device,
        )
        self.block_size = new_T
        return self

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=50, use_cache=True, eot=None,
                 ban=None):
        if not use_cache:
            for _ in range(n):
                logits, _ = self(idx[:, -self.block_size:])
                idx = torch.cat((idx, self._pick(logits[:, -1, :], temperature, top_k, ban)), 1)
            return idx

        caches = self.empty_cache()
        cur, pos = idx, 0
        for _ in range(n):
            if pos + cur.shape[1] > self.block_size:
                idx = idx[:, -self.block_size + 1:]
                caches, cur, pos = self.empty_cache(), idx, 0
            logits, caches = self(cur, caches=caches, pos=pos)
            pos += cur.shape[1]
            cur = self._pick(logits[:, -1, :], temperature, top_k, ban)
            idx = torch.cat((idx, cur), 1)
            if eot is not None and bool((cur == eot).all()):
                break
        return idx

    @staticmethod
    def _pick(logits, temperature, top_k, ban=None):
        logits = logits / temperature
        if ban is not None:
            logits[:, ban] = -float('inf')
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], -float('inf'))
        return torch.multinomial(F.softmax(logits, -1), 1)
