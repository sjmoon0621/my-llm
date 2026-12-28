"""Stage 2 On-Policy RLAIF 후보 생성기 — 프롬프트당 K=4 다양 온도(0.0, 0.5, 0.7, 0.9) 배치 생성.

    .venv/bin/python -u src/rl/rollout_rlaif.py \
        --ckpt runs/41_rlvr_grpo_400m/best.pt \
        --prompts data/rl/rlaif_r1.jsonl \
        --out runs/42_rlaif_400m/candidates_r1.jsonl \
        --temps 0.0,0.5,0.7,0.9 --device cuda --bf16
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import encode_rl_prompt, generate_group, load_gptv2  # noqa: E402


def assert_no_aihub(items):
    for it in items:
        blob = json.dumps({'source': it.get('source', ''), 'src_key': it.get('src_key', '')}, ensure_ascii=False).lower()
        if 'aihub' in blob or 'ai_hub' in blob:
            raise RuntimeError(f'AI-Hub 데이터 유입 감지 — 중단: {it.get("id")}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--temps', default='0.0,0.5,0.7,0.9')
    ap.add_argument('--max-new', type=int, default=220)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--rep', type=float, default=1.15)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', default='', help='병렬 샤딩 k/n (예: 0/3)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    temps = [float(x.strip()) for x in a.temps.split(',') if x.strip()]
    p_path = a.prompts if os.path.isabs(a.prompts) else os.path.join(ROOT, a.prompts)
    items = [json.loads(l) for l in open(p_path, encoding='utf-8') if l.strip()]
    assert_no_aihub(items)
    if a.shard:
        k_s, n_s = (int(x) for x in a.shard.split('/'))
        assert 0 <= k_s < n_s, f'잘못된 --shard: {a.shard}'
        items = [it for i, it in enumerate(items) if i % n_s == k_s]
    if a.limit > 0:
        items = items[:a.limit]

    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    seen = set()
    if os.path.isfile(out_path):
        for l in open(out_path, encoding='utf-8'):
            if l.strip():
                try:
                    seen.add(json.loads(l)['id'])
                except (KeyError, ValueError):
                    continue

    ck_meta, tok, sp, model = load_gptv2(a.ckpt, device=a.device, drop=0.0)
    if str(a.device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    if a.bf16 and str(a.device).startswith('cuda'):
        model = model.bfloat16()
    assert model.freqs_cis.dtype == torch.complex64, f'freqs_cis dtype 손상: {model.freqs_cis.dtype}'
    model.eval()
    stop_ids = [sp['eot'], sp['user']]
    ban_ids = list(tok.unk_ids)
    use_bf16 = bool(a.bf16 and str(a.device).startswith('cuda'))

    todo = [it for it in items if it['id'] not in seen]
    print(f'[rollout] ckpt={a.ckpt} total={len(items)} resume_skip={len(seen)} todo={len(todo)} temps={temps}', flush=True)

    t0 = time.time()
    dup_total = 0
    with open(out_path, 'a', encoding='utf-8') as f:
        for idx, it in enumerate(todo, 1):
            p_ids = encode_rl_prompt(it, tok, sp, max_prompt_len=model.block_size - a.max_new - 8)
            outs = generate_group(
                model, p_ids, n_samples=len(temps), max_new=a.max_new,
                temps=temps, top_k=a.top_k, rep=a.rep,
                stop_ids=stop_ids, ban_ids=ban_ids, device=a.device, use_bf16=use_bf16,
                include_eot_in_seq=True,
            )
            cands = []
            seen_txt = set()
            for temp_val, o in zip(temps, outs):
                txt = tok.decode(o['text_ids']).strip()
                if txt in seen_txt:
                    dup_total += 1
                seen_txt.add(txt)
                cands.append({
                    'temp': temp_val,
                    'text': txt,
                    'ntok': len(o['gen_ids']),
                    'exhausted': bool(o['exhausted']),
                })
            rec = dict(it)
            rec['ckpt'] = a.ckpt
            rec['candidates'] = cands
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            if idx % 25 == 0 or idx == len(todo):
                print(f'  rollout {idx}/{len(todo)} | dups={dup_total} | {(time.time()-t0)/60:.1f}m', flush=True)

    print(f'ROLLOUT_DONE written={len(todo)} out={out_path}', flush=True)


if __name__ == '__main__':
    main()
