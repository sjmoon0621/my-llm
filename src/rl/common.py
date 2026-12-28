"""RLVR(GRPO) · On-Policy RLAIF(rollout) · SimPO 공통 인코딩 · 배치 KV 생성 · 체크포인트 유틸리티."""
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if os.path.join(ROOT, 'src') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'src'))

from bpe import BPE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402


def load_gptv2(ckpt_path, device='cpu', drop=0.0):
    """SFT/사전학습 체크포인트를 로드해 (ck_meta, tok, special, model)을 반환한다.

    `ck_meta`에는 가중치 Tensor를 뺀 메타 정보만 남겨 RAM을 절약한다.
    """
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    model = GPTv2(ck['cfg'], drop=drop)
    model.load_state_dict(ck['model'])
    del ck['model']
    model = model.to(device)
    sp = ck.get('special') or {}
    return ck, tok, sp, model


def save_gptv2_ckpt(path, model, ck_meta, iter_step, val_metric, extra=None):
    """LM · eval_bench · eval_pub_gen · bench2와 100% 호환되는 GPTv2 체크포인트 저장."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # fp32 가중치로 저장해 추론·추가 학습 호환성 유지 (복소수 버퍼는 dtype 보존)
    sd = {k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu()
          for k, v in model.state_dict().items()}
    obj = {
        'cfg': ck_meta['cfg'],
        'chars_per_token': ck_meta.get('chars_per_token', 2.0),
        'tokenizer': ck_meta['tokenizer'],
        'special': ck_meta.get('special', {}),
        'tool_mode': ck_meta.get('tool_mode', 'auto'),
        'model': sd,
        'val': float(val_metric),
        'iter': int(iter_step),
    }
    if extra:
        obj.update(extra)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def encode_rl_prompt(item, tok, sp, max_prompt_len=None):
    """단일턴 · 멀티턴 · system · 도구/RAG 결과 프롬프트를 토큰 id 리스트로 인코딩한다.

    `src/train_sft.py` · `harness/src/eval_tools.py`와 정확히 같은 특수 토큰 경계를 쓴다.
    """
    ids = []
    sys_txt = (item.get('system') or '').strip()
    if sys_txt and 'system' in sp:
        ids += [sp['system']] + tok.encode(sys_txt)

    if 'call' in item and 'result' in item:
        q_txt = (item.get('q') or item.get('question') or '').strip()
        call_s = item['call'].strip()
        name, _, arg = call_s.partition(' ')
        ids += ([sp['user']] + tok.encode(q_txt) + [sp['assistant']]
                + [sp['tool']] + tok.encode(name)
                + (tok.encode(' ' + arg) if arg else [])
                + [sp['end'], sp['result']] + tok.encode(item['result']) + [sp['end']])
    elif 'turns' in item:
        turns = item['turns']
        # 마지막 턴이 user인 상태까지 인코딩 후 열린 <|assistant|> 붙임
        for idx, (role, txt) in enumerate(turns):
            if role == 'user':
                ids += [sp['user']] + tok.encode(txt)
            elif role == 'assistant':
                ids += [sp['assistant']] + tok.encode(txt) + [sp['eot']]
        if not turns or turns[-1][0] != 'assistant':
            ids += [sp['assistant']]
    else:
        q_txt = (item.get('question') or item.get('q') or '').strip()
        ids += [sp['user']] + tok.encode(q_txt) + [sp['assistant']]

    if max_prompt_len and len(ids) > max_prompt_len:
        # 맨 앞(system/초기 컨텍스트) 자르더라도 끝 경계(<|assistant|> 또는 <|end|>) 보존
        ids = ids[-max_prompt_len:]
    return ids


@torch.no_grad()
def generate_group(model, prompt_ids, n_samples, max_new, temps=0.85, top_k=50, rep=1.0,
                   stop_ids=None, ban_ids=None, device='cpu', use_bf16=False, include_eot_in_seq=True):
    """하나의 프롬프트에 대해 KV 캐시를 공유 프리필해 n_samples개의 응답을 배치 생성한다.

    반환: list[dict(tok_ids, mask, text_ids, stop_token, exhausted)]
      - `tok_ids`: loss/logp 계산용 생성 토큰 시퀀스 (정상 종료 시 `eot` 포함 가능)
      - `mask`: 유효 생성 토큰 마스크 (1=유효, 0=패딩)
      - `text_ids`: 디코딩용 토큰(stop 토큰 제외)
    """
    model.eval()
    eot_id = stop_ids[0] if isinstance(stop_ids, (list, tuple)) else next(iter(stop_ids))
    stop_set = set(stop_ids or [eot_id])
    temp_list = [float(temps)] * n_samples if isinstance(temps, (int, float)) else [float(t) for t in temps]
    assert len(temp_list) == n_samples

    # prompt가 block_size - max_new를 넘지 않게 안전 절단
    max_in = model.block_size - max_new - 1
    p_ids = list(prompt_ids[-max_in:]) if len(prompt_ids) > max_in else list(prompt_ids)
    Lp = len(p_ids)

    x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
    amp_ok = bool(use_bf16 and str(device).startswith('cuda'))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_ok):
        logits0, caches1 = model(x0, caches=model.empty_cache(), pos=0)

    # 첫 토큰 logits (1, V) -> (G, V) 및 KV 캐시 복제 (1, nkv, Lp, hd) -> (G, nkv, Lp, hd)
    lg = logits0[0, -1, :].float().unsqueeze(0).repeat(n_samples, 1)
    caches = [(pk.repeat(n_samples, 1, 1, 1), pv.repeat(n_samples, 1, 1, 1)) for pk, pv in caches1]
    pos = Lp

    finished = [False] * n_samples
    stop_toks = [None] * n_samples
    gen_rows = [[] for _ in range(n_samples)]
    text_rows = [[] for _ in range(n_samples)]
    ban_t = torch.tensor(list(ban_ids), dtype=torch.long, device=device) if ban_ids else None
    V = lg.shape[-1]

    def pick_batch(step_lg, hist_rows):
        nxt = []
        for i in range(n_samples):
            if finished[i]:
                nxt.append(eot_id)
                continue
            li = step_lg[i].clone()
            if rep != 1.0 and hist_rows[i]:
                seen = torch.tensor(list(set(hist_rows[i])), dtype=torch.long, device=li.device)
                vals = li[seen]
                li[seen] = torch.where(vals < 0, vals * rep, vals / rep)
            if ban_t is not None and len(ban_t) > 0:
                li[ban_t] = float('-inf')
            ti = temp_list[i]
            if ti <= 0.0:
                tok_i = int(torch.argmax(li).item())
            else:
                li = li / ti
                if top_k and top_k < V:
                    v, _ = torch.topk(li, top_k)
                    li[li < v[-1]] = float('-inf')
                probs = F.softmax(li, dim=-1)
                tok_i = int(torch.multinomial(probs, 1).item())
            nxt.append(tok_i)
        return nxt

    cur_toks = pick_batch(lg, text_rows)
    for step in range(max_new):
        for i, nx in enumerate(cur_toks):
            if finished[i]:
                continue
            if nx in stop_set:
                finished[i] = True
                stop_toks[i] = nx
                if include_eot_in_seq and nx == eot_id:
                    gen_rows[i].append(nx)
            else:
                gen_rows[i].append(nx)
                text_rows[i].append(nx)

        if all(finished) or step == max_new - 1:
            break

        cur_x = torch.tensor(cur_toks, dtype=torch.long, device=device).unsqueeze(1)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_ok):
            logits_step, caches = model(cur_x, caches=caches, pos=pos)
        pos += 1
        lg = logits_step[:, -1, :].float()
        cur_toks = pick_batch(lg, text_rows)

    out = []
    for i in range(n_samples):
        if not gen_rows[i]:
            gen_rows[i] = [eot_id]
        out.append({
            'prompt_ids': p_ids,
            'gen_ids': gen_rows[i],
            'text_ids': text_rows[i],
            'stop_token': stop_toks[i],
            'exhausted': not finished[i],
        })
    return out


def compute_response_logps(model, seqs_prompt, seqs_gen, pad_id, device, use_bf16=False, chunk_size=4):
    """여러 (prompt_ids, gen_ids) 쌍에 대해 각 생성 토큰의 로그확률 합과 평균·토큰별 logp를 반환.

    반환: (tok_lps [N, M], mask [N, M]) — 여기서 M = max(len(gen_ids)).
    """
    N = len(seqs_prompt)
    M = max(len(g) for g in seqs_gen)
    full_seqs = [p + g for p, g in zip(seqs_prompt, seqs_gen)]
    T_max = max(len(s) for s in full_seqs)
    T_in = min(T_max - 1, model.block_size)

    amp_ok = bool(use_bf16 and str(device).startswith('cuda'))
    tok_lps_all = torch.zeros(N, M, dtype=torch.float32, device=device)
    mask_all = torch.zeros(N, M, dtype=torch.float32, device=device)

    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        B = s1 - s0
        # 청크 안 최대 길이로 동적 패딩해 연산 최소화
        c_full = full_seqs[s0:s1]
        c_gen = seqs_gen[s0:s1]
        c_prom = seqs_prompt[s0:s1]
        c_t = min(max(len(s) for s in c_full) - 1, model.block_size)
        x = torch.full((B, c_t), pad_id, dtype=torch.long, device=device)
        for bi, seq in enumerate(c_full):
            inp = seq[:-1][-c_t:]
            x[bi, :len(inp)] = torch.tensor(inp, dtype=torch.long, device=device)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_ok):
            logits, _ = model(x)
        lp = F.log_softmax(logits.float(), dim=-1)

        for bi in range(B):
            gi = s0 + bi
            p_len = len(c_prom[bi])
            g_ids = c_gen[bi]
            seq_len = len(c_full[bi])
            drop = max(0, (seq_len - 1) - c_t)
            raw_start = (p_len - 1) - drop
            if raw_start < 0:
                g_skip = -raw_start
                start_pos = 0
                g_slice = g_ids[g_skip:]
            else:
                start_pos = raw_start
                g_slice = g_ids
            k = min(len(g_slice), max(0, c_t - start_pos))
            if k <= 0:
                continue
            tgt = torch.tensor(g_slice[:k], dtype=torch.long, device=device)
            pos = torch.arange(start_pos, start_pos + k, device=device)
            tok_lps_all[gi, :k] = lp[bi, pos, tgt]
            mask_all[gi, :k] = 1.0

    return tok_lps_all, mask_all
