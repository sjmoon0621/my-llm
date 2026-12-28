"""Stage 1 RLVR — GRPO + Unbiased k3 KL + Pretraining Replay (pure PyTorch, GPTv2).

    .venv/bin/python -u src/rl/train_grpo.py \
        --init runs/40_sft-v5_1_400M_base26L/best.pt \
        --run 41_rlvr_grpo_400m \
        --train-data data/rl/rlvr_train.jsonl \
        --val-data data/rl/rlvr_val.jsonl \
        --replay-data data/cleaned/decay_v6/p1_tok/tokens_train.bin \
        --steps 300 --device cuda --bf16

핵심 설계:
  1) IFEval-ko(three_lines · bullets3 · one_sent · banmal · formal 등)와
     MCQA/BoolQ/RAG/Calc를 결정적 파이썬 검증기(verifiers.py)로 직접 채점.
  2) 각 프롬프트마다 G=8개 응답을 생성할 때 `eot` 토큰까지 생성 시퀀스에 포함해
     "정확히 3줄/3개에서 멈추는 법"을 정책 기울기로 학습.
  3) 동결된 참조 모델(π_ref)에 대한 비편향 k3 KL 페널티 + 사전학습 ReplayStream(w=0.10)으로
     KoBEST/COPA 망각을 방지.
  4) 보상 격차가 큰 승/패 쌍을 `rlvr_anchors.jsonl`로 자동 수확해 Stage 2 RLAIF 앵커로 전달.
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    compute_response_logps,
    encode_rl_prompt,
    generate_group,
    load_gptv2,
    save_gptv2_ckpt,
)
from train_sft import ReplayStream  # noqa: E402
from verifiers import score_response  # noqa: E402


def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def evaluate_val(model, ck_meta, tok, sp, val_items, max_new, device, use_bf16):
    """검증셋을 결정적 탐욕(temp=0.0)으로 평가해 과제별 strict pass와 평균 보상을 반환한다."""
    model.eval()
    stop_ids = [sp['eot'], sp['user']]
    ban_ids = list(tok.unk_ids)
    by_group = collections.defaultdict(list)
    by_task = collections.defaultdict(list)
    rep_cnt = 0
    lens = []

    for it in val_items:
        p_ids = encode_rl_prompt(it, tok, sp, max_prompt_len=model.block_size - max_new - 8)
        out = generate_group(
            model, p_ids, n_samples=1, max_new=max_new, temps=0.0, top_k=1, rep=1.0,
            stop_ids=stop_ids, ban_ids=ban_ids, device=device, use_bf16=use_bf16,
            include_eot_in_seq=True,
        )[0]
        txt = tok.decode(out['text_ids']).strip()
        rew, info = score_response(it, txt)
        ok = 1 if info['strict_pass'] else 0
        t = it['task']
        grp = 'ifeval' if t.startswith('ifeval:') else t
        by_group[grp].append((ok, rew))
        by_task[t].append((ok, rew))
        if info['rep_pen'] < 0:
            rep_cnt += 1
        lens.append(len(txt))

    n = max(1, len(val_items))
    all_ok = sum(ok for rows in by_group.values() for ok, _ in rows) / n
    all_rew = sum(r for rows in by_group.values() for _, r in rows) / n
    task_acc = {t: round(sum(ok for ok, _ in rs) / len(rs), 4) for t, rs in sorted(by_task.items())}
    grp_acc = {g: round(sum(ok for ok, _ in rs) / len(rs), 4) for g, rs in sorted(by_group.items())}
    return {
        'strict_acc': round(all_ok, 4),
        'mean_rew': round(all_rew, 4),
        'rep_rate': round(rep_cnt / n, 4),
        'avg_chars': round(sum(lens) / n, 1),
        'groups': grp_acc,
        'tasks': task_acc,
    }


def cosine_lr(step, total_steps, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--train-data', default='data/rl/rlvr_train.jsonl')
    ap.add_argument('--val-data', default='data/rl/rlvr_val.jsonl')
    ap.add_argument('--replay-data', default='')
    ap.add_argument('--replay-weight', type=float, default=0.10)
    ap.add_argument('--replay-len', type=int, default=512)
    ap.add_argument('--replay-bs', type=int, default=2)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--prompts-per-step', type=int, default=4)
    ap.add_argument('--group-size', type=int, default=8)
    ap.add_argument('--micro-bs', type=int, default=4)
    ap.add_argument('--max-new', type=int, default=180)
    ap.add_argument('--temp', type=float, default=0.85)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--beta-kl', type=float, default=0.04)
    ap.add_argument('--clip-eps', type=float, default=0.2)
    ap.add_argument('--lr', type=float, default=1.5e-6)
    ap.add_argument('--min-lr', type=float, default=3e-7)
    ap.add_argument('--warmup', type=int, default=15)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    out_dir = a.run if os.path.isabs(a.run) else os.path.join(ROOT, 'runs', a.run)
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(os.path.join(out_dir, 'train.log'), 'w', encoding='utf-8')
    anchors_path = os.path.join(out_dir, 'rlvr_anchors.jsonl')
    seen_anchor_ids = set()
    anchor_f = open(anchors_path, 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + '\n')
        log_f.flush()

    ck_meta, tok, sp, policy = load_gptv2(a.init, device=a.device, drop=0.0)
    _, _, _, ref_model = load_gptv2(a.init, device=a.device, drop=0.0)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    if str(a.device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    if a.bf16 and str(a.device).startswith('cuda'):
        ref_model = ref_model.bfloat16()
    assert ref_model.freqs_cis.dtype == torch.complex64, f'freqs_cis dtype 손상: {ref_model.freqs_cis.dtype}'

    train_items = load_jsonl(a.train_data if os.path.isabs(a.train_data) else os.path.join(ROOT, a.train_data))
    val_items = load_jsonl(a.val_data if os.path.isabs(a.val_data) else os.path.join(ROOT, a.val_data))

    replay = None
    if a.replay_data and a.replay_weight > 0:
        rp = a.replay_data if os.path.isabs(a.replay_data) else os.path.join(ROOT, a.replay_data)
        replay = ReplayStream(rp, a.replay_len, a.replay_bs, a.seed + 77, 0, ck_meta['cfg']['vocab_size'])

    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    stop_ids = [sp['eot'], sp['user']]
    ban_ids = list(tok.unk_ids)
    pad_id = sp['eot']
    use_bf16 = bool(a.bf16 and str(a.device).startswith('cuda'))

    log(f'# RLVR GRPO init={a.init} | train={len(train_items)} val={len(val_items)} | '
        f'steps={a.steps} pps={a.prompts_per_step} G={a.group_size} beta_kl={a.beta_kl} '
        f'replay_w={a.replay_weight if replay else 0.0} dev={a.device} bf16={use_bf16}')

    val0 = evaluate_val(policy, ck_meta, tok, sp, val_items, a.max_new, a.device, use_bf16)
    best_val = val0['strict_acc']
    log(f"step    0 VAL strict={val0['strict_acc']*100:5.1f}% rew={val0['mean_rew']:.3f} "
        f"rep={val0['rep_rate']*100:4.1f}% groups={val0['groups']} tasks={val0['tasks']}")
    save_gptv2_ckpt(os.path.join(out_dir, 'best.pt'), policy, ck_meta, 0, best_val,
                     extra={'rlvr_val': val0})

    order = list(range(len(train_items)))
    rng.shuffle(order)
    ptr = 0
    t0 = time.time()
    n_anchors = 0

    for step in range(1, a.steps + 1):
        cur_lr = cosine_lr(step - 1, a.steps, a.warmup, a.lr, a.min_lr)
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_rews, step_strict, step_kls, step_lens = [], [], [], []
        active_groups = 0
        skipped_zero_var = 0

        for _ in range(a.prompts_per_step):
            if ptr >= len(order):
                rng.shuffle(order)
                ptr = 0
            it = train_items[order[ptr]]
            ptr += 1

            p_ids = encode_rl_prompt(it, tok, sp, max_prompt_len=policy.block_size - a.max_new - 8)
            outs = generate_group(
                policy, p_ids, n_samples=a.group_size, max_new=a.max_new,
                temps=a.temp, top_k=a.top_k, rep=1.0,
                stop_ids=stop_ids, ban_ids=ban_ids, device=a.device, use_bf16=use_bf16,
                include_eot_in_seq=True,
            )

            texts, rews, stricts = [], [], []
            for o in outs:
                txt = tok.decode(o['text_ids']).strip()
                r_val, info = score_response(it, txt)
                texts.append(txt)
                rews.append(r_val)
                stricts.append(info['strict_pass'])
                step_lens.append(len(o['gen_ids']))

            step_rews.extend(rews)
            step_strict.extend(stricts)

            # 고대비 Win/Loss 앵커 수확 (Stage 2 RLAIF용)
            pid = it.get('id', it.get('question', '')[:40])
            if pid not in seen_anchor_ids and (max(rews) - min(rews)) >= 0.75:
                bi = max(range(len(rews)), key=lambda i: rews[i])
                wi = min(range(len(rews)), key=lambda i: rews[i])
                if stricts[bi] and not stricts[wi] and texts[bi] and texts[wi]:
                    if len(texts[bi]) <= 1.3 * len(texts[wi]) + 40:
                        seen_anchor_ids.add(pid)
                        anchor_rec = {k: it[k] for k in ('id', 'task', 'system', 'question', 'turns', 'q', 'call', 'result') if k in it}
                        anchor_rec.update({
                            'source': 'rlvr_anchor',
                            'chosen': texts[bi],
                            'rejected': texts[wi],
                            'chosen_rew': rews[bi],
                            'rejected_rew': rews[wi],
                        })
                        anchor_f.write(json.dumps(anchor_rec, ensure_ascii=False) + '\n')
                        anchor_f.flush()
                        n_anchors += 1

            r_t = torch.tensor(rews, dtype=torch.float32, device=a.device)
            r_std = r_t.std(unbiased=False)
            if float(r_std.item()) < 1e-6:
                skipped_zero_var += 1
                continue

            adv = (r_t - r_t.mean()) / (r_std + 1e-4)
            active_groups += 1

            seqs_p = [o['prompt_ids'] for o in outs]
            seqs_g = [o['gen_ids'] for o in outs]

            with torch.no_grad():
                ref_lp, mask_ref = compute_response_logps(
                    ref_model, seqs_p, seqs_g, pad_id, a.device, use_bf16=use_bf16, chunk_size=a.micro_bs
                )

            # 마이크로배치 단위로 policy 순전파/역전파하여 VRAM 폭증 방지
            policy.train()
            G = len(outs)
            for s0 in range(0, G, a.micro_bs):
                s1 = min(G, s0 + a.micro_bs)
                pol_lp, mask_c = compute_response_logps(
                    policy, seqs_p[s0:s1], seqs_g[s0:s1], pad_id, a.device, use_bf16=use_bf16, chunk_size=(s1 - s0)
                )
                ref_c = ref_lp[s0:s1, :pol_lp.shape[1]]
                adv_c = adv[s0:s1].unsqueeze(1)
                with torch.no_grad():
                    old_c = pol_lp.detach()

                log_ratio_old = pol_lp - old_c
                ratio = torch.exp(log_ratio_old.clamp(-20.0, 20.0))
                ratio_clip = torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps)
                surr = torch.minimum(ratio * adv_c, ratio_clip * adv_c)

                log_ref_diff = ref_c - pol_lp
                kl_tok = torch.exp(log_ref_diff.clamp(-20.0, 20.0)) - log_ref_diff - 1.0

                tok_cnt = mask_c.sum(-1).clamp_min(1.0)
                seq_pg = -(surr * mask_c).sum(-1) / tok_cnt
                seq_kl = (kl_tok * mask_c).sum(-1) / tok_cnt
                loss_chunk = ((seq_pg + a.beta_kl * seq_kl).sum() / (G * a.prompts_per_step))
                loss_chunk.backward()
                step_kls.append(float(seq_kl.mean().item()))

        # 사전학습 Replay (w = 0.10)
        rep_loss_val = 0.0
        if replay is not None and active_groups > 0:
            policy.train()
            rx, ry = replay.batch(step)
            rx, ry = rx.to(a.device), ry.to(a.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                _, ce_loss = policy(rx, targets=ry)
            (a.replay_weight * ce_loss).backward()
            rep_loss_val = float(ce_loss.item())

        if active_groups > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
            opt.step()
        else:
            gnorm = 0.0

        mean_r = sum(step_rews) / max(1, len(step_rews))
        mean_ok = sum(step_strict) / max(1, len(step_strict))
        mean_kl = sum(step_kls) / max(1, len(step_kls))
        mean_tok = sum(step_lens) / max(1, len(step_lens))
        if step == 1 or step % 5 == 0 or step == a.steps:
            log(f'step {step:4d}/{a.steps} | rew {mean_r:.3f} ok {mean_ok*100:4.1f}% | '
                f'kl {mean_kl:.4f} rep {rep_loss_val:.3f} | act {active_groups}/{a.prompts_per_step} '
                f'skip {skipped_zero_var} | tok {mean_tok:4.1f} gn {gnorm:.2f} lr {cur_lr:.2e} '
                f'anc {n_anchors} | {(time.time()-t0)/60:.1f}m')

        if step % a.eval_every == 0 or step == a.steps:
            val_res = evaluate_val(policy, ck_meta, tok, sp, val_items, a.max_new, a.device, use_bf16)
            log(f"step {step:4d} VAL strict={val_res['strict_acc']*100:5.1f}% rew={val_res['mean_rew']:.3f} "
                f"rep={val_res['rep_rate']*100:4.1f}% groups={val_res['groups']}")
            if val_res['strict_acc'] >= best_val:
                best_val = val_res['strict_acc']
                save_gptv2_ckpt(os.path.join(out_dir, 'best.pt'), policy, ck_meta, step, best_val,
                                 extra={'rlvr_val': val_res})
                log(f'  -> NEW BEST saved ({best_val*100:.1f}%)')
            save_gptv2_ckpt(os.path.join(out_dir, 'last.pt'), policy, ck_meta, step, val_res['strict_acc'],
                             extra={'rlvr_val': val_res})

    log_f.close()
    anchor_f.close()
    print(f'RLVR_GRPO_DONE best_val={best_val*100:.1f}% anchors={n_anchors} out={out_dir}', flush=True)


if __name__ == '__main__':
    main()
