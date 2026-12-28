# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.4.0",
#     "numpy",
#     "huggingface_hub",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import gc
    import json
    import math
    import os
    import time

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.nn import functional as F

    return F, gc, json, math, mo, nn, np, os, plt, time, torch


@app.cell
def _(mo, torch):
    has_cuda = torch.cuda.is_available()
    bf16_ok = False
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        bf16_ok = torch.cuda.is_bf16_supported()
        hw_banner = mo.callout(
            mo.md(
                f"**GPU 감지됨:** `{gpu_name}` (`{vram_gb:.1f} GB VRAM`) · "
                f"PyTorch `{torch.__version__}` · BF16 `{bf16_ok}`"
            ),
            kind="success",
        )
    else:
        hw_banner = mo.callout(
            mo.md(
                f"**현재 CPU 모드 (`PyTorch {torch.__version__}`).** "
                "molab 우측 상단 **Resources → NVIDIA RTX PRO 6000 Blackwell** 선택 후 Save & restart 하세요."
            ),
            kind="warn",
        )
    mo.vstack([
        mo.md("# 75M Fine-Grained MoE Upcycling A/B 파일럿 (molab)"),
        mo.md(
            "`runs/25_colab_71m/best.pt` (`75.3M`, `20L, d=512, h=1408`)을 "
            "`16E top-4 (h_exp=384, 220.97M / A79.41M)`로 Upcycling하여 "
            "`Dense` vs `MoE (α=2.0)` vs `MoE (α=4.0)` vs `MoE (α=4.0 + VG warmup)`을 동일 배치에서 비교합니다."
        ),
        hw_banner,
    ])
    return bf16_ok, has_cuda


@app.cell
def _(F, gc, math, nn, np, os, time, torch):
    # ── GPTv2 + FineGrainedMoE + Upcycling 핵심 모듈 (Pure PyTorch, 로컬 src/ 동기화)
    class RMSNorm(nn.Module):
        def __init__(self, C, eps=1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(C))

        def forward(self, x):
            rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            return (x * rms) * self.weight


    def rope_tables(head_dim, max_T, theta=10000.0, device=None):
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        t = torch.arange(max_T, device=device).float()
        freqs = torch.outer(t, inv)
        return torch.polar(torch.ones_like(freqs), freqs)


    def apply_rope(x, freqs_cis, pos=0):
        T = x.shape[2]
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        f = freqs_cis[pos:pos + T].view(1, 1, T, -1)
        return torch.view_as_real(xc * f).flatten(-2).type_as(x)


    class Attention(nn.Module):
        def __init__(self, C, n_head, n_kv_head, drop, qk_norm=False):
            super().__init__()
            self.nh, self.nkv, self.hd = n_head, n_kv_head, C // n_head
            self.rep = n_head // n_kv_head
            self.wq = nn.Linear(C, n_head * self.hd, bias=False)
            self.wk = nn.Linear(C, n_kv_head * self.hd, bias=False)
            self.wv = nn.Linear(C, n_kv_head * self.hd, bias=False)
            self.wo = nn.Linear(C, C, bias=False)
            self.drop = drop
            self.qk_norm = qk_norm
            if qk_norm:
                self.q_norm = RMSNorm(self.hd)
                self.k_norm = RMSNorm(self.hd)

        def forward(self, x, freqs_cis, cache=None, pos=0):
            B, T, C = x.shape
            q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
            k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
            v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
            if self.qk_norm:
                q, k = self.q_norm(q), self.k_norm(k)
            q, k = apply_rope(q, freqs_cis, pos), apply_rope(k, freqs_cis, pos)
            if self.rep > 1:
                k = k.repeat_interleave(self.rep, dim=1)
                v = v.repeat_interleave(self.rep, dim=1)
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.drop if self.training else 0.0,
            )
            return self.wo(y.transpose(1, 2).reshape(B, T, C))


    class SwiGLU(nn.Module):
        def __init__(self, C, multiple_of=64):
            super().__init__()
            h = int(2 * (4 * C) / 3)
            h = multiple_of * ((h + multiple_of - 1) // multiple_of)
            self.w_gate = nn.Linear(C, h, bias=False)
            self.w_up = nn.Linear(C, h, bias=False)
            self.w_down = nn.Linear(h, C, bias=False)
            self.hidden = h

        def forward(self, x):
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


    class DenseBlock(nn.Module):
        def __init__(self, C, n_head, n_kv_head, drop, qk_norm=False):
            super().__init__()
            self.n1, self.n2 = RMSNorm(C), RMSNorm(C)
            self.attn = Attention(C, n_head, n_kv_head, drop, qk_norm)
            self.ffn = SwiGLU(C)
            self.drop = nn.Dropout(drop)

        def forward(self, x, freqs_cis):
            x = x + self.drop(self.attn(self.n1(x), freqs_cis))
            return x + self.drop(self.ffn(self.n2(x)))


    class GPTv2(nn.Module):
        def __init__(self, cfg, drop=0.0):
            super().__init__()
            C, T, V, L = cfg["n_embd"], cfg["block_size"], cfg["vocab_size"], cfg["n_layer"]
            H, KV = cfg["n_head"], cfg.get("n_kv_head", cfg["n_head"])
            self.block_size = T
            self.tok_emb = nn.Embedding(V, C)
            qk = bool(cfg.get("qk_norm", False))
            self.z_loss = float(cfg.get("z_loss", 0.0))
            self.blocks = nn.ModuleList([DenseBlock(C, H, KV, drop, qk) for _ in range(L)])
            self.norm_f = RMSNorm(C)
            self.head = nn.Linear(C, V, bias=False)
            if cfg.get("tie_emb", True):
                self.head.weight = self.tok_emb.weight
            self.register_buffer(
                "freqs_cis", rope_tables(C // H, T, float(cfg.get("rope_theta", 10000.0))), persistent=False
            )

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.tok_emb(idx)
            f = self.freqs_cis[:T]
            for blk in self.blocks:
                x = blk(x, f)
            logits = self.head(self.norm_f(x))
            if targets is None:
                return logits, None
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            if self.z_loss > 0 and self.training:
                lz = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.z_loss * (lz ** 2).mean()
            return logits, loss


    class FineGrainedMoE(nn.Module):
        def __init__(self, C, n_experts, top_k, expert_hidden, norm_topk_prob=True):
            super().__init__()
            self.n_embd = C
            self.n_experts = int(n_experts)
            self.top_k = int(top_k)
            self.expert_hidden = int(expert_hidden)
            self.norm_topk_prob = bool(norm_topk_prob)
            self.router = nn.Linear(C, self.n_experts, bias=False)
            self.w_gate = nn.Parameter(torch.empty(self.n_experts, self.expert_hidden, C))
            self.w_up = nn.Parameter(torch.empty(self.n_experts, self.expert_hidden, C))
            self.w_down = nn.Parameter(torch.empty(self.n_experts, C, self.expert_hidden))
            self.register_buffer("expert_bias", torch.zeros(self.n_experts), persistent=True)
            self.last_load = None
            self.last_z_loss = None
            self.last_aux_loss = None

        def forward(self, x, virtual_group_mode=False, vg_soft_weights=False):
            B, T, C = x.shape
            N = B * T
            x_flat = x.reshape(N, C)
            rdtype = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
            router_logits = F.linear(x_flat.to(rdtype), self.router.weight.to(rdtype))
            probs = F.softmax(router_logits, dim=-1)
            sel_logits = router_logits + self.expert_bias.to(rdtype)

            if virtual_group_mode:
                G = self.top_k
                M = self.n_experts // G
                local_idx = sel_logits.view(N, G, M).argmax(dim=-1)
                offsets = torch.arange(G, device=x.device).unsqueeze(0) * M
                topk_idx = local_idx + offsets
                if vg_soft_weights:
                    topk_w = probs.gather(-1, topk_idx)
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                else:
                    topk_w = torch.full((N, self.top_k), 1.0 / self.top_k, device=x.device, dtype=rdtype)
            else:
                topk_idx = sel_logits.topk(self.top_k, dim=-1).indices
                topk_w = probs.gather(-1, topk_idx)
                if self.norm_topk_prob:
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            flat_exp = topk_idx.reshape(-1)
            counts = torch.bincount(flat_exp, minlength=self.n_experts)
            load = counts.float() / max(N * self.top_k, 1)
            self.last_load = load.detach()
            self.last_z_loss = (torch.logsumexp(router_logits, dim=-1) ** 2).mean()
            self.last_aux_loss = self.n_experts * (self.last_load * probs.mean(dim=0)).sum()

            flat_tok = torch.arange(N, device=x.device).repeat_interleave(self.top_k)
            flat_w = topk_w.reshape(-1).to(x.dtype)
            order = torch.argsort(flat_exp)
            se, st, sw = flat_exp[order], flat_tok[order], flat_w[order]
            max_c = int(counts.max().item())
            if max_c == 0:
                return x_flat.new_zeros((B, T, C))
            starts = counts.cumsum(0) - counts
            pos_in_e = torch.arange(se.numel(), device=x.device) - starts[se]
            flat_slot = se * max_c + pos_in_e
            bx = x_flat.new_zeros((self.n_experts * max_c, C)).index_copy(0, flat_slot, x_flat[st]).view(
                self.n_experts, max_c, C
            )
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
        def __init__(self, C, n_head, n_kv_head, drop, qk_norm, n_experts, top_k, expert_hidden, norm_topk_prob=True):
            super().__init__()
            self.n1, self.n2 = RMSNorm(C), RMSNorm(C)
            self.attn = Attention(C, n_head, n_kv_head, drop, qk_norm)
            self.ffn = FineGrainedMoE(C, n_experts, top_k, expert_hidden, norm_topk_prob)
            self.drop = nn.Dropout(drop)

        def forward(self, x, freqs_cis, virtual_group_mode=False, vg_soft_weights=False):
            x = x + self.drop(self.attn(self.n1(x), freqs_cis))
            return x + self.drop(self.ffn(self.n2(x), virtual_group_mode=virtual_group_mode, vg_soft_weights=vg_soft_weights))


    class GPTv2MoE(nn.Module):
        def __init__(self, cfg, drop=0.0):
            super().__init__()
            C, T, V, L = cfg["n_embd"], cfg["block_size"], cfg["vocab_size"], cfg["n_layer"]
            H, KV = cfg["n_head"], cfg.get("n_kv_head", cfg["n_head"])
            E, K = int(cfg["n_experts"]), int(cfg["top_k"])
            h_dense = 64 * ((int(2 * (4 * C) / 3) + 63) // 64)
            h_exp = int(cfg.get("expert_hidden", h_dense // K))
            self.cfg = dict(cfg)
            self.block_size = T
            self.n_experts = E
            self.top_k = K
            self.virtual_groups = int(cfg.get("virtual_groups", K))
            self.qk_norm = bool(cfg.get("qk_norm", False))
            self.z_loss = float(cfg.get("z_loss", 0.0))
            self.router_z_loss_coef = float(cfg.get("router_z_loss_coef", 1e-3))
            self.aux_loss_coef = float(cfg.get("aux_loss_coef", 0.02))
            self.tok_emb = nn.Embedding(V, C)
            self.blocks = nn.ModuleList([
                MoEBlock(C, H, KV, drop, self.qk_norm, E, K, h_exp, bool(cfg.get("norm_topk_prob", True)))
                for _ in range(L)
            ])
            self.norm_f = RMSNorm(C)
            self.head = nn.Linear(C, V, bias=False)
            if cfg.get("tie_emb", True):
                self.head.weight = self.tok_emb.weight
            self.register_buffer(
                "freqs_cis", rope_tables(C // H, T, float(cfg.get("rope_theta", 10000.0))), persistent=False
            )
            self.last_moe_stats = {}

        def forward(self, idx, targets=None, virtual_group_mode=False, vg_soft_weights=False):
            B, T = idx.shape
            x = self.tok_emb(idx)
            f = self.freqs_cis[:T]
            for blk in self.blocks:
                x = blk(x, f, virtual_group_mode=virtual_group_mode, vg_soft_weights=vg_soft_weights)
            logits = self.head(self.norm_f(x))
            self._collect_stats()
            if targets is None:
                return logits, None
            ce_loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            loss = ce_loss
            if self.z_loss > 0 and self.training:
                lz = torch.logsumexp(logits.float(), dim=-1)
                loss = loss + self.z_loss * (lz ** 2).mean()
            rz_vals = [b.ffn.last_z_loss for b in self.blocks if b.ffn.last_z_loss is not None]
            aux_vals = [b.ffn.last_aux_loss for b in self.blocks if b.ffn.last_aux_loss is not None]
            rz = torch.stack(rz_vals).mean() if rz_vals else ce_loss.new_zeros(())
            aux_sum = torch.stack(aux_vals).sum() if aux_vals else ce_loss.new_zeros(())
            if self.training:
                if self.router_z_loss_coef > 0:
                    loss = loss + self.router_z_loss_coef * rz
                if self.aux_loss_coef > 0:
                    loss = loss + self.aux_loss_coef * aux_sum
            self.last_moe_stats["ce_loss"] = float(ce_loss.detach())
            self.last_moe_stats["aux_loss"] = float((aux_sum / max(len(self.blocks), 1)).detach())
            return logits, loss

        @torch.no_grad()
        def _collect_stats(self):
            loads = [b.ffn.last_load for b in self.blocks if b.ffn.last_load is not None]
            if not loads:
                self.last_moe_stats = {}
                return
            stacked = torch.stack(loads, dim=0)
            max_over_mean = float((stacked.max(dim=-1).values * self.n_experts).mean())
            p = stacked.clamp_min(1e-12)
            entropy_ratio = float((-(p * p.log()).sum(dim=-1) / math.log(self.n_experts)).mean())
            self.last_moe_stats = {
                "load_max_over_mean": max_over_mean,
                "load_entropy_ratio": entropy_ratio,
            }

        @torch.no_grad()
        def update_expert_biases(self, gamma):
            for blk in self.blocks:
                blk.ffn.update_bias(gamma)

        @torch.no_grad()
        def decay_expert_biases(self, factor):
            for blk in self.blocks:
                blk.ffn.expert_bias.mul_(factor)

        @torch.no_grad()
        def mean_intra_group_cosine(self):
            G = self.virtual_groups
            M = self.n_experts // G
            if M < 2:
                return 1.0
            sims = []
            for blk in self.blocks:
                ffn = blk.ffn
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


    def upcycle_state_dict(dense_sd, dense_cfg, n_experts=16, top_k=4, h_exp=384, w_down_scale=4.0,
                           pad_noise=1e-3, router_std=0.01, seed=42):
        C = int(dense_cfg["n_embd"])
        L = int(dense_cfg["n_layer"])
        G, E = int(top_k), int(n_experts)
        M = E // G
        h_dense = int(dense_sd["blocks.0.ffn.w_gate.weight"].shape[0])
        h_s = h_dense // G
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        moe_cfg = dict(dense_cfg)
        moe_cfg.update({
            "arch": "v2_moe", "n_experts": E, "top_k": int(top_k),
            "expert_hidden": int(h_exp), "norm_topk_prob": True,
            "virtual_groups": G, "w_down_scale": float(w_down_scale),
            "router_z_loss_coef": 1e-3, "aux_loss_coef": 0.02,
        })
        out_sd = {
            "tok_emb.weight": dense_sd["tok_emb.weight"].float().clone(),
            "norm_f.weight": dense_sd["norm_f.weight"].float().clone(),
            "head.weight": (dense_sd["head.weight"] if "head.weight" in dense_sd else dense_sd["tok_emb.weight"]).float().clone(),
        }
        for i in range(L):
            p = f"blocks.{i}."
            for suf in ("n1.weight", "n2.weight", "attn.wq.weight", "attn.wk.weight", "attn.wv.weight", "attn.wo.weight"):
                out_sd[p + suf] = dense_sd[p + suf].float().clone()
            if dense_cfg.get("qk_norm"):
                out_sd[p + "attn.q_norm.weight"] = dense_sd[p + "attn.q_norm.weight"].float().clone()
                out_sd[p + "attn.k_norm.weight"] = dense_sd[p + "attn.k_norm.weight"].float().clone()
            dg = dense_sd[p + "ffn.w_gate.weight"].float()
            du = dense_sd[p + "ffn.w_up.weight"].float()
            dd = dense_sd[p + "ffn.w_down.weight"].float()
            mg = torch.zeros(E, h_exp, C, dtype=torch.float32)
            mu = torch.zeros(E, h_exp, C, dtype=torch.float32)
            md = torch.zeros(E, C, h_exp, dtype=torch.float32)
            for g in range(G):
                s0, s1 = g * h_s, (g + 1) * h_s
                for m in range(M):
                    e = g * M + m
                    mg[e, :h_s, :] = dg[s0:s1, :]
                    mu[e, :h_s, :] = du[s0:s1, :]
                    md[e, :, :h_s] = dd[:, s0:s1] * float(w_down_scale)
                    if h_exp > h_s and pad_noise > 0:
                        mg[e, h_s:, :] = torch.randn(h_exp - h_s, C, generator=gen) * pad_noise
                        mu[e, h_s:, :] = torch.randn(h_exp - h_s, C, generator=gen) * pad_noise
            out_sd[p + "ffn.router.weight"] = torch.randn(E, C, generator=gen) * float(router_std)
            out_sd[p + "ffn.w_gate"] = mg
            out_sd[p + "ffn.w_up"] = mu
            out_sd[p + "ffn.w_down"] = md
            out_sd[p + "ffn.expert_bias"] = torch.zeros(E, dtype=torch.float32)
        if moe_cfg.get("tie_emb", True):
            out_sd["head.weight"] = out_sd["tok_emb.weight"]
        return out_sd, moe_cfg


    def fixed_val_batches(val_mm, block_size, batch_size, n_batches, seed=12345):
        rng = np.random.default_rng(seed)
        hi = len(val_mm) - block_size - 1
        out = []
        for _ in range(n_batches):
            starts = rng.integers(0, hi, size=batch_size)
            x = np.stack([val_mm[s:s + block_size] for s in starts]).astype(np.int64)
            y = np.stack([val_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
            out.append((torch.from_numpy(x), torch.from_numpy(y)))
        return out


    def sample_train_batch(train_mm, rng, block_size, batch_size, device):
        hi = len(train_mm) - block_size - 1
        starts = rng.integers(0, hi, size=batch_size)
        x = np.stack([train_mm[s:s + block_size] for s in starts]).astype(np.int64)
        y = np.stack([train_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


    @torch.no_grad()
    def eval_arm(model, val_batches, device, is_moe=False, amp_dtype=torch.float32, vg_mode=False):
        model.eval()
        use_amp = device.type == "cuda" and amp_dtype != torch.float32
        losses, lmm, ent = [], [], []
        acc_loads = [torch.zeros(model.n_experts) for _ in model.blocks] if is_moe else None
        for xb, yb in val_batches:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb, virtual_group_mode=vg_mode) if is_moe else model(xb, yb)
            losses.append(float(loss))
            if is_moe and model.last_moe_stats:
                lmm.append(model.last_moe_stats["load_max_over_mean"])
                ent.append(model.last_moe_stats["load_entropy_ratio"])
                for li, b in enumerate(model.blocks):
                    if b.ffn.last_load is not None:
                        acc_loads[li] += b.ffn.last_load.cpu()
        model.train()
        res = {"val_loss": round(sum(losses) / len(losses), 4)}
        if is_moe:
            res["load_max_over_mean"] = round(sum(lmm) / max(len(lmm), 1), 3)
            res["load_entropy_ratio"] = round(sum(ent) / max(len(ent), 1), 4)
            res["dead_experts"] = sum(int((al == 0).sum()) for al in acc_loads)
            res["intra_group_cos"] = round(model.mean_intra_group_cosine(), 5)
            res["max_bias"] = round(max(float(b.ffn.expert_bias.abs().max()) for b in model.blocks), 5)
        return res


    def lr_at(step, max_steps, peak_lr, min_lr, warmup):
        if step <= warmup:
            return peak_lr * step / max(warmup, 1)
        r = (step - warmup) / max(max_steps - warmup, 1)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(r, 1.0)))


    def run_single_arm(arm, dense_ck, train_mm, val_batches, cfg_run, device, amp_dtype, log_fn=print, save_ckpt_dir=None):
        scales = {"moe_a2": 2.0, "moe_a4": 4.0, "moe_a4_vg": 4.0}
        dcfg = dict(dense_ck["cfg"])
        dcfg["block_size"] = max(dcfg["block_size"], cfg_run["block_size"])
        if arm == "dense":
            model = GPTv2(dcfg, drop=0.0)
            model.load_state_dict({k: v.float() for k, v in dense_ck["model"].items()})
            is_moe = False
        else:
            n_exp = int(cfg_run.get("n_experts", 16))
            top_k = int(cfg_run.get("top_k", 4))
            h_exp = int(cfg_run.get("h_exp", 384))
            msd, mcfg = upcycle_state_dict(
                dense_ck["model"], dense_ck["cfg"],
                n_experts=n_exp, top_k=top_k, h_exp=h_exp,
                w_down_scale=scales[arm], pad_noise=1e-3, router_std=0.01, seed=42,
            )
            mcfg["block_size"] = max(mcfg["block_size"], cfg_run["block_size"])
            mcfg["aux_loss_coef"] = float(cfg_run["aux_loss"])
            model = GPTv2MoE(mcfg, drop=0.0)
            model.load_state_dict(msd)
            is_moe = True

        model = model.to(device)
        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
            lr=cfg_run["lr"], betas=(0.9, 0.95),
        )
        use_amp = device.type == "cuda" and amp_dtype != torch.float32
        scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and amp_dtype == torch.float16) else None

        max_steps = int(cfg_run["max_steps"])
        eval_every = int(cfg_run["eval_every"])
        vg_warmup = int(cfg_run["vg_warmup"]) if arm == "moe_a4_vg" else 0
        cooldown_start = int(0.85 * max_steps)
        tps = int(cfg_run["batch_size"]) * int(cfg_run["block_size"]) * int(cfg_run["grad_accum"])
        rng = np.random.default_rng(20261217)

        evals = {}
        ev0 = eval_arm(model, val_batches, device, is_moe=is_moe, amp_dtype=amp_dtype, vg_mode=(vg_warmup > 0))
        evals["0"] = ev0
        log_fn(f"[{arm}] step   0 | val={ev0['val_loss']:.4f}" + (
            f" | m/m={ev0['load_max_over_mean']:.2f} ent={ev0['load_entropy_ratio']:.4f} "
            f"dead={ev0['dead_experts']} cos={ev0['intra_group_cos']:.5f}" if is_moe else ""
        ))

        t0 = time.time()
        model.train()
        for step in range(1, max_steps + 1):
            cur_lr = lr_at(step, max_steps, cfg_run["lr"], cfg_run["lr"] * 0.1, cfg_run["warmup"])
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            use_vg = is_moe and (step <= vg_warmup)
            if is_moe and step >= cooldown_start:
                rem = max(max_steps - cooldown_start, 1)
                gamma = cfg_run["bias_gamma"] * max(0.0, 1.0 - (step - cooldown_start) / rem)
                model.decay_expert_biases(0.85)
            else:
                gamma = cfg_run["bias_gamma"]

            opt.zero_grad(set_to_none=True)
            tr_loss = 0.0
            for _ in range(cfg_run["grad_accum"]):
                xb, yb = sample_train_batch(train_mm, rng, cfg_run["block_size"], cfg_run["batch_size"], device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, loss = model(xb, yb, virtual_group_mode=use_vg, vg_soft_weights=use_vg) if is_moe else model(xb, yb)
                    ls = loss / cfg_run["grad_accum"]
                if scaler is not None:
                    scaler.scale(ls).backward()
                else:
                    ls.backward()
                tr_loss += float(loss.detach()) / cfg_run["grad_accum"]

            if not math.isfinite(tr_loss):
                raise RuntimeError(f"[{arm}] step {step} non-finite loss: {tr_loss}")
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

            if is_moe and not use_vg:
                if step >= cooldown_start and step == max_steps:
                    model.decay_expert_biases(0.0)
                elif gamma > 0:
                    model.update_expert_biases(gamma)

            if step % eval_every == 0 or step == max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_s = max(time.time() - t0, 1e-6)
                tok_s = (step * tps) / dt_s
                ev = eval_arm(model, val_batches, device, is_moe=is_moe, amp_dtype=amp_dtype, vg_mode=False)
                ev["train_loss"] = round(tr_loss, 4)
                ev["tok_s"] = round(tok_s, 1)
                ev["elapsed_s"] = round(dt_s, 1)
                evals[str(step)] = ev
                log_fn(f"[{arm}] step {step:3d} | val={ev['val_loss']:.4f} | tr={tr_loss:.4f} | {tok_s:6.0f} tok/s" + (
                    f" | m/m={ev['load_max_over_mean']:.2f} ent={ev['load_entropy_ratio']:.4f} "
                    f"dead={ev['dead_experts']} cos={ev['intra_group_cos']:.5f} maxb={ev['max_bias']:.4f}"
                    if is_moe else ""
                ))

        if device.type == "cuda":
            torch.cuda.synchronize()
        total_s = round(time.time() - t0, 2)
        if save_ckpt_dir and is_moe and arm in ("moe_a4", "moe_a4_vg"):
            os.makedirs(save_ckpt_dir, exist_ok=True)
            ckpt_p = os.path.join(save_ckpt_dir, f"{arm}_step{max_steps}.pt")
            torch.save({
                "cfg": model.cfg,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "tokenizer": dense_ck.get("tokenizer"),
                "special": dense_ck.get("special"),
            }, ckpt_p)
            log_fn(f"[{arm}] 체크포인트 저장 -> {ckpt_p}")

        del model, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"arm": arm, "is_moe": is_moe, "total_s": total_s, "total_tokens": max_steps * tps, "evals": evals}

    return GPTv2, GPTv2MoE, fixed_val_batches, run_single_arm, upcycle_state_dict


@app.cell
def _(mo):
    hf_repo = mo.ui.text(value="sjmoon21/pilot-moe-75m-assets", label="HF Dataset Repo ID")
    hf_token = mo.ui.text(value="", kind="password", label="HF Token (Private 레포일 때)")
    hf_dl_btn = mo.ui.run_button(label="Hugging Face에서 파일 다운로드", kind="neutral")
    refresh_btn = mo.ui.run_button(label="로컬 파일 다시 스캔", kind="neutral")
    mo.vstack([
        mo.md("## 1. 입력 파일 준비 (`best.pt`, `tokens_train_50m.npy`, `tokens_val.npy`)"),
        mo.md("왼쪽 파일 탐색기로 3개 파일을 드래그 앤 드롭하거나, HF 레포에서 내려받으세요."),
        mo.hstack([hf_repo, hf_token, hf_dl_btn, refresh_btn], wrap=True),
    ])
    return hf_dl_btn, hf_repo, hf_token, refresh_btn


@app.cell
def _(hf_dl_btn, hf_repo, hf_token, mo, os, refresh_btn):
    if refresh_btn.value:
        pass
    dl_msg = None
    if hf_dl_btn.value and hf_repo.value.strip():
        from huggingface_hub import hf_hub_download

        os.makedirs("molab_assets", exist_ok=True)
        tok_arg = hf_token.value.strip() or None
        downloaded = []
        for fn in ("best.pt", "tokens_train_50m.npy", "tokens_val.npy"):
            p = hf_hub_download(
                repo_id=hf_repo.value.strip(),
                filename=fn,
                repo_type="dataset",
                token=tok_arg,
                local_dir="molab_assets",
            )
            downloaded.append(p)
        dl_msg = f"HF 다운로드 완료: {len(downloaded)}개 파일"

    search_roots = [".", "molab_assets", "runs/25_colab_71m", "data/cleaned/corpus_v5", "runs/52_pilot_moe_75m/molab_bundle"]

    def find_file(names):
        for r in search_roots:
            for nm in names:
                cand = os.path.join(r, nm)
                if os.path.exists(cand):
                    return cand
        return None

    ckpt_path = find_file(["best.pt"])
    train_path = find_file(["tokens_train_50m.npy", "tokens_train.npy"])
    val_path = find_file(["tokens_val.npy"])
    all_ready = bool(ckpt_path and train_path and val_path)
    status_lines = [
        f"- `ckpt`: `{ckpt_path or '없음 (best.pt 업로드 필요)'}`",
        f"- `train`: `{train_path or '없음 (tokens_train_50m.npy 업로드 필요)'}`",
        f"- `val`: `{val_path or '없음 (tokens_val.npy 업로드 필요)'}`",
    ]
    if dl_msg:
        status_lines.insert(0, f"**{dl_msg}**")
    mo.callout(mo.md("\n".join(status_lines)), kind="success" if all_ready else "warn")
    return all_ready, ckpt_path, train_path, val_path


@app.cell
def _(all_ready, mo):
    arm_dense = mo.ui.checkbox(value=True, label="dense (대조군)")
    arm_a2 = mo.ui.checkbox(value=True, label="moe_a2 (α=2.0)")
    arm_a4 = mo.ui.checkbox(value=True, label="moe_a4 (α=4.0)")
    arm_a4_vg = mo.ui.checkbox(value=True, label="moe_a4_vg (α=4.0 + VG warmup)")
    max_steps = mo.ui.slider(start=100, stop=2000, step=100, value=600, label="Max Steps (~16k tok/step)")
    eval_every = mo.ui.slider(start=50, stop=400, step=50, value=100, label="Eval Every")
    vg_warmup = mo.ui.slider(start=0, stop=200, step=25, value=50, label="VG Warmup Steps (moe_a4_vg)")
    batch_size = mo.ui.dropdown(options=["4", "8", "16"], value="8", label="Micro Batch")
    grad_accum = mo.ui.dropdown(options=["1", "2", "4", "8"], value="4", label="Grad Accum")
    lr_slider = mo.ui.dropdown(options=["1e-4", "2e-4", "3e-4", "5e-4"], value="3e-4", label="Peak LR")
    save_ckpt = mo.ui.checkbox(value=False, label="MoE 체크포인트 저장 (runs_molab/)")
    run_btn = mo.ui.run_button(label="75M MoE A/B 파일럿 실행", kind="success", disabled=not all_ready)

    mo.vstack([
        mo.md("## 2. 실험 설정 및 실행"),
        mo.hstack([arm_dense, arm_a2, arm_a4, arm_a4_vg, save_ckpt], wrap=True),
        mo.hstack([max_steps, eval_every, vg_warmup, batch_size, grad_accum, lr_slider], wrap=True),
        run_btn,
    ])
    return arm_a2, arm_a4, arm_a4_vg, arm_dense, batch_size, eval_every, grad_accum, lr_slider, max_steps, run_btn, save_ckpt, vg_warmup


@app.cell
def _(
    all_ready,
    arm_a2,
    arm_a4,
    arm_a4_vg,
    arm_dense,
    batch_size,
    bf16_ok,
    ckpt_path,
    eval_every,
    fixed_val_batches,
    grad_accum,
    has_cuda,
    json,
    lr_slider,
    max_steps,
    mo,
    np,
    run_btn,
    run_single_arm,
    save_ckpt,
    torch,
    train_path,
    val_path,
    vg_warmup,
):
    run_result = None
    logs = []
    if run_btn.value and all_ready:
        arms = []
        if arm_dense.value:
            arms.append("dense")
        if arm_a2.value:
            arms.append("moe_a2")
        if arm_a4.value:
            arms.append("moe_a4")
        if arm_a4_vg.value:
            arms.append("moe_a4_vg")

        device = torch.device("cuda" if has_cuda else "cpu")
        amp_dtype = torch.bfloat16 if (has_cuda and bf16_ok) else (torch.float16 if has_cuda else torch.float32)
        dense_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_mm = np.load(train_path, mmap_mode="r")
        val_mm = np.load(val_path, mmap_mode="r")
        bs = int(batch_size.value)
        ga = int(grad_accum.value)
        cfg_run = {
            "block_size": 512,
            "batch_size": bs,
            "grad_accum": ga,
            "max_steps": int(max_steps.value),
            "eval_every": int(eval_every.value),
            "warmup": max(20, int(max_steps.value) // 12),
            "vg_warmup": int(vg_warmup.value),
            "lr": float(lr_slider.value),
            "aux_loss": 0.02,
            "bias_gamma": 5e-3,
        }
        val_batches = fixed_val_batches(val_mm, cfg_run["block_size"], bs, n_batches=24)

        arm_results = []
        for arm_name in arms:
            res = run_single_arm(
                arm_name, dense_ck, train_mm, val_batches, cfg_run, device, amp_dtype,
                log_fn=lambda s: (print(s, flush=True), logs.append(s)),
                save_ckpt_dir="runs_molab" if save_ckpt.value else None,
            )
            arm_results.append(res)

        run_result = {"cfg": cfg_run, "device": str(device), "amp_dtype": str(amp_dtype), "results": arm_results}
        with open("pilot_moe_75m_ab.json", "w", encoding="utf-8") as f:
            json.dump(run_result, f, ensure_ascii=False, indent=2)

    mo.md("```\n" + ("\n".join(logs) if logs else "실행 버튼을 누르면 실시간 로그가 출력되고 `pilot_moe_75m_ab.json`이 저장됩니다.") + "\n```")
    return (run_result,)


@app.cell
def _(json, mo, os, plt, run_result):
    data = run_result
    if data is None and os.path.exists("pilot_moe_75m_ab.json"):
        with open("pilot_moe_75m_ab.json", "r", encoding="utf-8") as _f:
            data = json.load(_f)

    if data is None:
        view = mo.md("아직 완료된 실험 결과(`pilot_moe_75m_ab.json`)가 없습니다.")
    else:
        rows = ["| Arm | Step 0 val | Final val | tok/s | max/mean | entropy | dead | cos | max|bias| |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for r in data["results"]:
            ev = r["evals"]
            steps = sorted(int(k) for k in ev.keys())
            s_last = str(steps[-1])
            e0, el = ev["0"], ev[s_last]
            rows.append(
                f"| `{r['arm']}` | {e0['val_loss']:.4f} | **{el['val_loss']:.4f}** | {el.get('tok_s', '-')} | "
                f"{el.get('load_max_over_mean', '-')} | {el.get('load_entropy_ratio', '-')} | "
                f"{el.get('dead_experts', '-')} | {el.get('intra_group_cos', '-')} | {el.get('max_bias', '-')} |"
            )
            axes[0].plot(steps, [ev[str(s)]["val_loss"] for s in steps], marker="o", label=r["arm"])
            if r["is_moe"]:
                axes[1].plot(steps, [ev[str(s)]["load_max_over_mean"] for s in steps], marker="o", label=f"{r['arm']} m/m")
                axes[2].plot(steps, [ev[str(s)]["intra_group_cos"] for s in steps], marker="s", label=r["arm"])

        axes[0].set_title("Validation Loss"); axes[0].set_xlabel("Step"); axes[0].grid(alpha=0.3); axes[0].legend()
        axes[1].set_title("Load Max/Mean (< 1.5 ideal)"); axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend()
        axes[2].set_title("Intra-Group Expert Cosine"); axes[2].set_xlabel("Step"); axes[2].grid(alpha=0.3); axes[2].legend()
        plt.tight_layout()
        view = mo.vstack([mo.md("## 3. A/B 결과 비교"), mo.md("\n".join(rows)), fig])
    view
    return


if __name__ == "__main__":
    app.run()
