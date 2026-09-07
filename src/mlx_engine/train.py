"""MLX 사전학습 — src/train_gpt.py의 MLX판 (별도 엔진, 기존 파일은 안 건드린다)

    .venv/bin/python -u src/mlx_engine/train.py --run 13_mlx_test \
        --data data/tokenized/corpus_v2 --epochs 0.05 --progress bar

데이터 형식·체크포인트 의미·조기종료·manifest 모두 PyTorch 엔진과 같게 맞췄다.
같은 데이터로 두 엔진을 돌려 val loss를 비교할 수 있어야 하기 때문이다.

────────────────────────────────────────────────────────────────
PyTorch 엔진과 다른 점
────────────────────────────────────────────────────────────────
  저장 형식   .pt          ->  .safetensors  (convert.py로 상호 변환)
  아키텍처    v1/v2 선택   ->  v2만          (v1은 MLX에서 오히려 느리다 — 실측 0.80x)
  dtype      fp32         ->  fp32 / bf16   (bf16은 실측 1.48x)

⚠️ **--dtype bf16은 속도만 검증됐고 품질은 아직 검증 안 됐다.**
   파라미터·옵티마이저 상태를 전부 bf16으로 두는 순수 bf16이라,
   작은 갱신량이 반올림으로 사라질 수 있다(fp32 마스터 가중치를 두지 않았다).
   실제로 쓰기 전에 **같은 설정으로 fp32와 짧게 돌려 val loss를 비교할 것.**
"""
import argparse
import json
import math
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from bpe import BPE                                             # noqa: E402
from mlx_engine.model import GPTv2, generate                    # noqa: E402
from progress import Progress                                   # noqa: E402

META = ('cfg', 'tokenizer', 'chars_per_token', 'val', 'iter', 'best_val')


def save_ckpt(path, model, meta, opt=None):
    """모델(+옵티마이저)을 safetensors로. meta는 문자열 메타데이터에 json으로."""
    w = dict(nn.utils.tree_flatten(model.parameters()))
    mx.save_safetensors(path, w, metadata={'meta': json.dumps(meta, ensure_ascii=False)})
    if opt is not None:
        mx.save_safetensors(path.replace('.safetensors', '_opt.safetensors'),
                            dict(nn.utils.tree_flatten(opt.state)))


def load_npy(dirpath):
    """PyTorch 엔진과 **같은 캐시**를 읽는다 (src/bpe_corpus.py 산출물)."""
    meta = json.load(open(os.path.join(dirpath, 'split.json'), encoding='utf-8'))
    tr = np.load(os.path.join(dirpath, 'tokens_train.npy'))
    va = np.load(os.path.join(dirpath, 'tokens_val.npy'))
    tok = BPE.load(meta['tokenizer'])
    assert len(tok.vocab) == meta['vocab_size'], "토크나이저와 캐시 불일치"
    print("  캐시 {} · vocab {:,} · {:.3f}자/토큰".format(
        dirpath, meta['vocab_size'], meta['chars_per_token']))
    n_all = meta.get('n_docs', meta.get('n_books'))
    n_val = meta.get('n_val_docs', meta.get('n_val_books'))
    print("  문서 {:,}편 (val {:,}편)".format(n_all, n_val))
    return tok, tr, va, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='runs/ 아래 폴더명')
    p.add_argument('--data', required=True, help='split.json이 있는 토큰 캐시 폴더')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--n-layer', type=int, default=6)
    p.add_argument('--n-embd', type=int, default=256)
    p.add_argument('--n-head', type=int, default=8)
    p.add_argument('--n-kv-head', type=int, default=None, help='GQA용 kv 헤드 수')
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--dtype', default='fp32', choices=['fp32', 'bf16'])
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--epochs', type=float, default=4.0)
    p.add_argument('--max-iters', type=int, default=None, help='주면 --epochs 무시')
    p.add_argument('--eval-interval', type=int, default=500)
    p.add_argument('--eval-iters', type=int, default=20)
    p.add_argument('--snap-interval', type=int, default=2000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--progress', default='auto', choices=['auto', 'bar', 'plain', 'off'])
    a = p.parse_args()

    OUT = 'runs/{}'.format(a.run)
    os.makedirs(OUT, exist_ok=True)

    print("데이터 로딩...", flush=True)
    t_load = time.time()
    tok, train_data, val_data, dmeta = load_npy(a.data)
    cpt = dmeta['chars_per_token']
    vocab_size = len(tok.vocab)
    T, B = a.block_size, a.batch_size
    tps = B * T

    if a.max_iters is None:
        raw = a.epochs * len(train_data) / tps
        a.max_iters = int(math.ceil(raw / a.eval_interval) * a.eval_interval)
    epochs = a.max_iters * tps / len(train_data)
    print("  train {:,} / val {:,} 토큰 · {:.2f}자/토큰 · {:.2f} epoch · {:.1f}초\n".format(
        len(train_data), len(val_data), cpt, epochs, time.time() - t_load))

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = np.random.randint(len(d) - T - 1, size=B)
        x = np.stack([d[i:i + T] for i in ix]).astype(np.int32)
        y = np.stack([d[i + 1:i + T + 1] for i in ix]).astype(np.int32)
        return mx.array(x), mx.array(y)

    # ── 모델
    cfg = dict(n_layer=a.n_layer, n_embd=a.n_embd, n_head=a.n_head,
               block_size=T, vocab_size=vocab_size, head_bias=False, arch='v2')
    if a.n_kv_head:
        cfg['n_kv_head'] = a.n_kv_head
    model = GPTv2(cfg, drop=a.dropout)
    if a.dtype == 'bf16':
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    n_params = model.n_params()
    n_emb = vocab_size * a.n_embd

    # weight decay는 2차원 이상(행렬)에만. norm·bias 같은 1차원에는 걸지 않는다.
    # PyTorch 엔진의 param_groups와 같은 처리다.
    opt = optim.MultiOptimizer(
        [optim.AdamW(learning_rate=a.lr, betas=[0.9, 0.95], weight_decay=0.1),
         optim.AdamW(learning_rate=a.lr, betas=[0.9, 0.95], weight_decay=0.0)],
        [lambda path, w: w.ndim >= 2])

    start_iter, best, bad = 0, 1e9, 0
    if a.resume and os.path.exists('{}/last.safetensors'.format(OUT)):
        w, md = mx.load('{}/last.safetensors'.format(OUT), return_metadata=True)
        model.update(nn.utils.tree_unflatten(list(w.items())))
        m = json.loads(md.get('meta', '{}'))
        start_iter, best = m.get('iter', 0) + 1, m.get('best_val', 1e9)
        po = '{}/last_opt.safetensors'.format(OUT)
        if os.path.exists(po):
            opt.state = nn.utils.tree_unflatten(list(mx.load(po).items()))
        mx.eval(model.parameters())
        print("재개: step {}부터 (best val {:.4f})\n".format(start_iter, best))

    print("[MLX v2] 모델 {:.2f}M · {}층 {}차원 {}헤드 · 임베딩 {:.1f}% · "
          "문맥 {}토큰({:.0f}자) · {}".format(
              n_params / 1e6, a.n_layer, a.n_embd, a.n_head,
              n_emb / n_params * 100, T, T * cpt, a.dtype))
    print("{:,} 스텝 · eval {}마다({}배치) · 스냅샷 {}마다 · 토큰/파라미터 {:.2f}".format(
        a.max_iters, a.eval_interval, a.eval_iters, a.snap_interval,
        a.max_iters * tps / n_params))
    print("=" * 76)

    def loss_fn(x, y):
        return model.loss(x, y)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def evaluate():
        model.eval()
        out = {}
        for split in ('train', 'val'):
            tot = 0.0
            for _ in range(a.eval_iters):
                tot += model.loss(*get_batch(split)).item()
            out[split] = tot / a.eval_iters
        model.train()
        return out

    def sample(prompt, n=110, temp=0.8):
        ids = tok.encode(prompt) or [tok.eot_id]
        model.eval()
        o = generate(model, mx.array([ids]), n, temperature=temp)
        model.train()
        return tok.decode(o[0].tolist())

    def lr_at(i):
        if i < a.warmup:
            return a.lr * i / a.warmup
        r = (i - a.warmup) / max(1, a.max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    base = dict(cfg=cfg, chars_per_token=cpt,
                tokenizer={'kind': 'bpe', 'merges': tok.merges, 'vocab': tok.vocab})
    hist, t0, ema = [], time.time(), None
    bar = Progress(a.max_iters, mode=a.progress)
    logf = open('{}/train.log'.format(OUT), 'a', encoding='utf-8')

    def say(text):
        bar.write(text)
        logf.write(text + "\n")
        logf.flush()

    say("# {} · {} · MLX {} · {:.2f}M · {}층 {}차원 · vocab {:,} · {:,}스텝 {:.2f}epoch".format(
        time.strftime("%Y-%m-%d %H:%M"), a.run, a.dtype, n_params / 1e6,
        a.n_layer, a.n_embd, vocab_size, a.max_iters, epochs))

    model.train()
    for it in range(start_iter, a.max_iters + 1):
        lr = lr_at(it)
        for o in opt.optimizers:
            o.learning_rate = lr

        if it % a.eval_interval == 0:
            L = evaluate()
            hist.append((it, L['train'], L['val']))
            say("\nstep {:>5}  train {:.4f}  val {:.4f}  (ppl {:>6.1f})  "
                "글자당 {:.4f}  격차 {:+.4f}  {:.1f}분".format(
                    it, L['train'], L['val'], math.exp(min(L['val'], 20)),
                    L['val'] / cpt, L['val'] - L['train'], (time.time() - t0) / 60))
            say("  -> " + repr(sample('그는')))

            # ⚠️ best를 **먼저** 갱신하고 last를 저장한다.
            #    순서가 반대면 last의 best_val이 한 박자 낡아,
            #    --resume 시 낡은 기준으로 판정해 진짜 best를 덮어쓴다.
            #    (train_gpt.py에서 실측한 버그: last 3.4580 vs 실제 best 3.3937)
            if L['val'] < best:
                best, bad = L['val'], 0
                save_ckpt('{}/best.safetensors'.format(OUT), model,
                          {**base, 'val': best, 'iter': it})
            else:
                bad += 1
                if bad >= a.patience:
                    say("\n[early stop] val이 {}회 연속 개선 없음".format(a.patience))
                    break
            save_ckpt('{}/last.safetensors'.format(OUT), model,
                      {**base, 'iter': it, 'best_val': best}, opt)
            if it > 0 and it % a.snap_interval == 0:
                save_ckpt('{}/snap_{}.safetensors'.format(OUT, it), model,
                          {**base, 'iter': it, 'val': L['val']})

        if it >= a.max_iters:
            break

        loss, grads = loss_and_grad(*get_batch('train'))
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)

        lv = loss.item()
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        bar.update(it + 1, loss="{:.3f}".format(ema), lr="{:.1e}".format(lr),
                   ep="{:.2f}".format((it + 1) * tps / len(train_data)))

    bar.close()
    mins = (time.time() - t0) / 60
    say("=" * 76)
    say("완료 · best val {:.4f} (ppl {:.1f}, 글자당 {:.4f}) · {:.1f}분".format(
        best, math.exp(min(best, 20)), best / cpt, mins))

    rows = "\n".join("| {} | {:.4f} | {:.4f} | {:.1f} | {:.4f} | {:+.4f} |".format(
        i, t, v, math.exp(min(v, 20)), v / cpt, v - t) for i, t, v in hist)
    open('{}/manifest.md'.format(OUT), 'w', encoding='utf-8').write(MANIFEST.format(
        run=a.run, data=a.data, tokz=dmeta['tokenizer'], V=vocab_size, cpt=cpt,
        ntr=len(train_data), nva=len(val_data), ep=epochs,
        P=n_params / 1e6, embp=n_emb / n_params * 100, dt=a.dtype,
        C=a.n_embd, L=a.n_layer, H=a.n_head, T=T, ctx=T * cpt, do=a.dropout,
        tpp=a.max_iters * tps / n_params, lr=a.lr, mlr=a.min_lr, wu=a.warmup, B=B,
        ei=a.eval_interval, en=a.eval_iters, mins=mins, si=a.snap_interval,
        best=best, bppl=math.exp(min(best, 20)), bpc=best / cpt, rows=rows))
    print("manifest: {}/manifest.md".format(OUT))

    say("\n=== 여러 프롬프트 ===")
    for pr in ["그는", "\"", "나는"]:
        say("\n[{!r}]\n  {!r}".format(pr, sample(pr, 180)))
    logf.close()


MANIFEST = """# {run}

**엔진: MLX** (`src/mlx_engine/train.py`) — PyTorch 런과 비교할 땐 글자당 loss로.

## 데이터
- `{data}`
- 토크나이저: `{tokz}` (vocab {V:,}, {cpt:.3f}자/토큰)
- train {ntr:,} / val {nva:,} 토큰 · **{ep:.2f} epoch**

## 모델
| | |
|---|---|
| 파라미터 | {P:.2f}M (임베딩 {embp:.1f}%) |
| 아키텍처 | v2 (RMSNorm·RoPE·SwiGLU·SDPA) |
| n_embd / n_layer / n_head | {C} / {L} / {H} |
| block_size | {T}토큰 = {ctx:.0f}자 |
| dropout | {do} |
| dtype | **{dt}** |
| 토큰/파라미터 | {tpp:.2f} |

## 훈련
| | |
|---|---|
| lr | {lr} -> {mlr} (warmup {wu} + cosine) |
| batch x block | {B} x {T} |
| eval | {ei}스텝마다 {en}배치 |
| 소요 | {mins:.1f}분 |
| **best val** | **{best:.4f} (ppl {bppl:.1f})** |
| **글자당 loss** | **{bpc:.4f}** |

## 결과
| step | train | val | ppl | 글자당 | 격차 |
|---|---|---|---|---|---|
{rows}

## 체크포인트
- `best.safetensors` · `last.safetensors`(+`_opt`) · `snap_*.safetensors`
- PyTorch로: `.venv/bin/python src/mlx_engine/convert.py --to-torch runs/{run}/best.safetensors`
"""


if __name__ == '__main__':
    main()
