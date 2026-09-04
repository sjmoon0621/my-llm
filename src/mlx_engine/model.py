"""GPTv2를 MLX로 — src/model_v2.py와 **파라미터 이름·모양이 완전히 같다**

PyTorch 엔진을 대체하는 게 아니라 **나란히 두는 별도 엔진**이다.
src/model_v2.py는 건드리지 않는다.

────────────────────────────────────────────────────────────────
이름을 일부러 똑같이 맞춘 이유
────────────────────────────────────────────────────────────────
    blocks.0.attn.wq.weight     PyTorch  ==  MLX
    blocks.0.ffn.w_gate.weight  PyTorch  ==  MLX

이러면 변환이 이름 대응표 없이 **그대로 복사**가 된다 (src/mlx_engine/convert.py).
MLX와 PyTorch 모두 nn.Linear의 weight를 (out, in)으로 두고 `x @ W.T`로 계산하므로
전치도 필요 없다.

변환이 되어야 하는 이유는 하나다 — **GGUF 경로가 PyTorch에 묶여 있다.**
src/gguf_remap.py는 state_dict를 받는다. MLX로 훈련해도 배포는 그 길로 나가야 한다.

────────────────────────────────────────────────────────────────
⚠️ RoPE 규약 — 여기서 틀리면 조용히 망가진다
────────────────────────────────────────────────────────────────
우리 PyTorch는 `reshape(..., -1, 2)`로 **인접한 쌍**을 복소수로 묶는다:
    (x0,x1) (x2,x3) (x4,x5) ...        <- interleaved

MLX nn.RoPE의 기본값은 `traditional=False`로 **절반씩 나누는** 방식이다:
    (x0,x32) (x1,x33) ...              <- split-half (GPT-NeoX 계열)

둘은 회전 결과가 다르다. 파라미터가 0개라 모양 검사로는 절대 안 잡히고,
loss도 그냥 조금 나쁘게 나올 뿐이라 눈치채기 어렵다.
-> **traditional=True 를 반드시 쓴다.** test_equiv.py가 이걸 수치로 검증한다.
"""
import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    """model_v2.RMSNorm과 동일. eps를 mean 안쪽에 더한다."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((C,))
        self.eps = eps

    def __call__(self, x):
        rms = mx.rsqrt(mx.mean(x.astype(mx.float32) ** 2, -1, keepdims=True) + self.eps)
        return (x * rms.astype(x.dtype)) * self.weight


class Attention(nn.Module):
    def __init__(self, C, n_head, n_kv_head, drop):
        super().__init__()
        assert C % n_head == 0 and n_head % n_kv_head == 0
        self.nh, self.nkv, self.hd = n_head, n_kv_head, C // n_head
        self.rep = n_head // n_kv_head
        self.wq = nn.Linear(C, n_head * self.hd, bias=False)
        self.wk = nn.Linear(C, n_kv_head * self.hd, bias=False)
        self.wv = nn.Linear(C, n_kv_head * self.hd, bias=False)
        self.wo = nn.Linear(C, C, bias=False)
        self.rope = nn.RoPE(self.hd, traditional=True, base=10000)   # 위 주석 참조
        self.dropout = nn.Dropout(drop)

    def __call__(self, x):
        B, T, C = x.shape
        q = self.wq(x).reshape(B, T, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.wk(x).reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.wv(x).reshape(B, T, self.nkv, self.hd).transpose(0, 2, 1, 3)
        q, k = self.rope(q), self.rope(k)
        if self.rep > 1:                              # GQA
            k = mx.repeat(k, self.rep, axis=1)
            v = mx.repeat(v, self.rep, axis=1)
        y = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.hd ** -0.5, mask='causal')
        return self.dropout(self.wo(y.transpose(0, 2, 1, 3).reshape(B, T, C)))


class SwiGLU(nn.Module):
    def __init__(self, C, drop, multiple_of=64):
        super().__init__()
        h = int(2 * (4 * C) / 3)
        h = multiple_of * ((h + multiple_of - 1) // multiple_of)
        self.w_gate = nn.Linear(C, h, bias=False)
        self.w_up = nn.Linear(C, h, bias=False)
        self.w_down = nn.Linear(h, C, bias=False)
        self.dropout = nn.Dropout(drop)
        self.hidden = h

    def __call__(self, x):
        return self.dropout(self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, C, n_head, n_kv_head, drop):
        super().__init__()
        self.n1, self.n2 = RMSNorm(C), RMSNorm(C)
        self.attn = Attention(C, n_head, n_kv_head, drop)
        self.ffn = SwiGLU(C, drop)

    def __call__(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


class GPTv2(nn.Module):
    """model_v2.GPTv2의 MLX판.

    head는 만들지 않는다 — weight tying이라 tok_emb.weight를 전치해 쓴다.
    (PyTorch 쪽은 nn.Linear를 만들고 weight를 묶어서 state_dict에 head.weight가
     중복으로 들어간다. 변환기가 이 차이를 처리한다.)
    """
    def __init__(self, cfg, drop=0.0):
        super().__init__()
        C, T, V, L, H = (cfg['n_embd'], cfg['block_size'], cfg['vocab_size'],
                         cfg['n_layer'], cfg['n_head'])
        kv = cfg.get('n_kv_head') or H
        assert not cfg.get('head_bias'), "MLX 엔진은 head_bias=False만 지원한다"
        self.cfg, self.block_size = dict(cfg), T
        self.tok_emb = nn.Embedding(V, C)
        self.blocks = [Block(C, H, kv, drop) for _ in range(L)]
        self.norm_f = RMSNorm(C)

    def __call__(self, idx):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.norm_f(x) @ self.tok_emb.weight.T          # weight tying

    def loss(self, idx, targets):
        logits = self(idx).astype(mx.float32)       # CE는 항상 fp32에서
        V = logits.shape[-1]
        return mx.mean(nn.losses.cross_entropy(
            logits.reshape(-1, V), targets.reshape(-1)))

    def n_params(self):
        import mlx.nn as _nn
        return sum(v.size for _, v in _nn.utils.tree_flatten(self.parameters()))


def generate(model, idx, n, temperature=0.8, top_k=50, eot=None):
    """KV 캐시 없는 단순 생성. 진단·샘플 출력용."""
    T = model.block_size
    for _ in range(n):
        logits = model(idx[:, -T:])[:, -1, :].astype(mx.float32)
        if temperature != 1.0:
            logits = logits / temperature
        if top_k:
            k = min(top_k, logits.shape[-1])
            kth = mx.sort(logits, axis=-1)[:, -k][:, None]
            logits = mx.where(logits < kth, -mx.inf, logits)
        nxt = mx.random.categorical(logits)[:, None]
        idx = mx.concatenate([idx, nxt], axis=1)
        mx.eval(idx)
        if eot is not None and nxt.item() == eot:
            break
    return idx
