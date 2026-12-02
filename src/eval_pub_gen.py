"""공개 벤치마크 3종(KoBEST · HAERAE · KoSimpleQA) 생성 채점 — 순정(bare) vs 최종 하네스(harness) 비교 (12-02).

    # 순정(bare) 50문항 속도 점검
    .venv/bin/python -u src/eval_pub_gen.py \
      --ckpt ~/ckpt_tmp/sft400_v4/my-llm/runs/34_sft-v4_400M_stream/best.pt \
      --mode bare --tasks kobest_copa,haerae_history,kosimpleqa \
      --limit 50 --device mps --fp16 --out /tmp/pub_gen_smoke.json

    # 순정(bare) 전체 실행 (문항별 .jsonl 저장, 중단 시 이어서 재개)
    .venv/bin/python -u src/eval_pub_gen.py \
      --ckpt ~/ckpt_tmp/sft400_v4/my-llm/runs/34_sft-v4_400M_stream/best.pt \
      --mode bare --device mps --fp16 \
      --out runs/eval_pub_v4/gen_bare.json

왜 이 스크립트인가 (notes/44 §3)
  - eval_bench.py(갈래 A, 로그우도)는 선택지 확률만 재므로 하네스의 생성 제어(P1)와
    위키 RAG + 리랭커(P3), 계산기(calc)가 개입하지 못한다.
  - 이 스크립트(갈래 B)는 실제로 답을 생성하게 해서 **순정 400M vs 최종 하네스**를
    같은 문항·같은 프롬프트·결정적 탐욕 디코딩(top_k=1)으로 짝지어(McNemar) 비교한다.

두 조건
  | 조건 | 구성 |
  |---|---|
  | bare (순정) | 채팅 형식(<|user|>..<|assistant|>) + <|endoftext|>만 정지 + 탐욕 + rep=1.0 + <unk> 금지 없음 + 검색/도구 없음 |
  | harness (최종 하네스) | harness Session(P1 생성 제어: <|user|> 정지·rep=1.2·<unk> 금지 + Hybrid 400M/BM25 + 3문장 압축 + 도구) |

지원 과제 (data/bench_pub/)
  - KoBEST 3종: kobest_copa(1000), kobest_hellaswag(500), kobest_boolq(1404)
  - HAERAE 1.0: haerae_general_knowledge(176), haerae_history(188), haerae_loan_words(169),
                haerae_rare_words(405), haerae_standard_nomenclature(153), haerae_reading_comprehension(936)
  - KoSimpleQA: kosimpleqa(1000) — 단답 사실 QA (EM / 포함률 + 원문 보존)
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))

from gen import LM  # noqa: E402

DATA = os.path.join(ROOT, 'data', 'bench_pub')

KOBEST_TASKS = ['kobest_copa', 'kobest_hellaswag', 'kobest_boolq']
HAERAE_CORE = [
    'haerae_history', 'haerae_general_knowledge', 'haerae_loan_words',
    'haerae_rare_words', 'haerae_standard_nomenclature',
]
HAERAE_ALL = HAERAE_CORE + ['haerae_reading_comprehension']
# 핵심 비교 순: KoSimpleQA -> HAERAE 5종 -> KoBEST 3종
DEFAULT_TASKS = ['kosimpleqa'] + HAERAE_CORE + KOBEST_TASKS
CIRCLE = '①②③④⑤'


def _jsonl(data_dir, name):
    with open(os.path.join(data_dir, name), encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(name, data_dir=DATA):
    """과제별 표준 dict 목록: {id, kind, prompt, search_q, gold, n_cls, meta}."""
    items = []
    if name == 'kobest_copa':
        for i, d in enumerate(_jsonl(data_dir, 'kobest_copa.jsonl')):
            q_type = '원인' if d['question'].strip() == '원인' else '결과'
            prompt = (
                f"다음 문장의 {q_type}으로 더 알맞은 것을 고르고 마지막에 '정답: 번호'로 답하세요.\n\n"
                f"문장: {d['premise'].strip()}\n"
                f"① {d['alternative_1'].strip()}\n"
                f"② {d['alternative_2'].strip()}"
            )
            items.append(dict(id=i, kind='mc_num', prompt=prompt, search_q=d['premise'].strip(),
                              gold=int(d['label']), n_cls=2,
                              choices=[d['alternative_1'].strip(), d['alternative_2'].strip()]))
    elif name == 'kobest_hellaswag':
        for i, d in enumerate(_jsonl(data_dir, 'kobest_hellaswag.jsonl')):
            choices = [d[f'ending_{k}'].strip() for k in range(1, 5)]
            prompt = (
                "다음 문장에 가장 자연스럽게 이어질 것을 고르고 마지막에 '정답: 번호'로 답하세요.\n\n"
                f"문장: {d['context'].strip()}\n"
                + '\n'.join(f"{CIRCLE[k]} {c}" for k, c in enumerate(choices))
            )
            items.append(dict(id=i, kind='mc_num', prompt=prompt, search_q=d['context'].strip(),
                              gold=int(d['label']), n_cls=4, choices=choices))
    elif name == 'kobest_boolq':
        for i, d in enumerate(_jsonl(data_dir, 'kobest_boolq.jsonl')):
            prompt = (
                "다음 글을 읽고 질문이 맞으면 '예', 틀리면 '아니오'로 답하세요.\n\n"
                f"{d['paragraph'].strip()}\n\n"
                f"질문: {d['question'].strip()}"
            )
            items.append(dict(id=i, kind='boolq', prompt=prompt, search_q=d['question'].strip(),
                              gold=int(d['label']), n_cls=2, choices=['아니오', '예']))
    elif name.startswith('haerae_'):
        letters = ['(A)', '(B)', '(C)', '(D)', '(E)']
        for i, d in enumerate(_jsonl(data_dir, name + '.jsonl')):
            q_full = d['query'].strip()
            # 검색용 질의: 선택지 앞의 질문 본문만 추출
            stem = q_full.split('### 선택지:')[0]
            stem = re.sub(r'다음\s+질문을\s+읽고[^\n]*', '', stem)
            stem = re.sub(r'###\s*(질문|참고)\s*:', ' ', stem)
            stem = re.sub(r'\s+', ' ', stem).strip()
            q_chat = re.sub(r'\s*###\s*정답\s*:\s*$', '', q_full)
            q_chat += "\n\n가장 알맞은 기호를 골라 '정답: (A)' 형식으로 답하세요."
            items.append(dict(id=i, kind='mc_abc', prompt=q_chat, search_q=stem,
                              gold=letters.index(d['answer'].strip()), n_cls=5,
                              choices=['A', 'B', 'C', 'D', 'E']))
    elif name == 'kosimpleqa':
        for i, d in enumerate(_jsonl(data_dir, 'kosimpleqa.jsonl')):
            prob = d['problem'].strip()
            items.append(dict(id=i, kind='qa', prompt=prob, search_q=prob,
                              gold=d['answer'].strip(), n_cls=0, topic=d.get('topic', '')))
    else:
        raise ValueError('알 수 없는 과제: ' + name)
    return items


# ── 답 추출 및 채점 ──────────────────────────────────────────────────────────────
_CIRCLED_NUM = {'①': 0, '②': 1, '③': 2, '④': 3, '⑤': 4}
_TOOL_SPAN_RE = re.compile(r'<\|tool\|>.*?(?:<\|end\|>|$)', re.DOTALL)


def _strip_tool_calls(text):
    return _TOOL_SPAN_RE.sub('', text).strip()


def extract_mc_num(text, n_cls):
    t = _strip_tool_calls(text)
    if not t:
        return None
    # 1) 명시적 '정답: ①' / '답: 2번' 우선 (선택지 되풀이 오탐 방지)
    m = re.findall(r'(?:정답|답)\s*(?:번호)?\s*[:：]?\s*([①②③④⑤1-' + str(n_cls) + r'])', t)
    if m:
        tok = m[-1]
        idx = _CIRCLED_NUM[tok] if tok in _CIRCLED_NUM else int(tok) - 1
        return idx if idx < n_cls else None
    # 2) 원문자 단발 출현
    circs = [_CIRCLED_NUM[ch] for ch in t if ch in _CIRCLED_NUM and _CIRCLED_NUM[ch] < n_cls]
    if len(set(circs)) == 1:
        return circs[0]
    # 3) 첫 줄 시작 숫자 ('2번입니다' 등, 단 '1) ... 2) ...' 나열은 제외)
    first = t.splitlines()[0].strip()
    if not re.search(r'1\)\s*.*\n?\s*2\)', t):
        m2 = re.match(r'^([1-' + str(n_cls) + r'])(?:번|\.|입니다|\s|$)', first)
        if m2:
            return int(m2.group(1)) - 1
    return None


def extract_mc_abc(text, n_cls=5):
    t = _strip_tool_calls(text)
    if not t:
        return None
    # 1) 명시적 '정답: (B)' / '답: C' 우선
    m = re.findall(r'(?:정답|답)\s*[:：]?\s*\(?([A-E])\)?', t, re.IGNORECASE)
    if m:
        idx = ord(m[-1].upper()) - ord('A')
        return idx if idx < n_cls else None
    m_c = re.findall(r'(?:정답|답)\s*[:：]?\s*([①②③④⑤1-5])', t)
    if m_c:
        tok = m_c[-1]
        idx = _CIRCLED_NUM[tok] if tok in _CIRCLED_NUM else int(tok) - 1
        return idx if idx < n_cls else None
    # 2) 선택지 나열('(A) ... (B) ...')이 아닐 때만 단독 기호 추출
    letters = [ord(x.upper()) - ord('A') for x in re.findall(r'\(([A-E])\)', t, re.IGNORECASE)]
    if len(set(letters)) == 1 and letters[0] < n_cls:
        return letters[0]
    m2 = re.match(r'^\s*\(?([A-E])\)?(?:\s|입니다|번|\.|$)', t, re.IGNORECASE)
    if m2:
        idx = ord(m2.group(1).upper()) - ord('A')
        return idx if idx < n_cls else None
    return None


def extract_boolq(text):
    """0=아니오, 1=예, None=무답."""
    t = _strip_tool_calls(text)
    if not t:
        return None
    head = t[:80]
    m_no = re.search(r'(아니오|아니요|아닙니다|아니며|아니다|거짓|틀림|틀렸|부정|False|\bNo\b)', head, re.IGNORECASE)
    m_yes = re.search(r'(?<![아])(예[.,!\s]|예$|네[.,!\s]|네$|맞습니다|맞다|그렇습니다|참입니다|긍정|True|\bYes\b)', head, re.IGNORECASE)
    if m_no and m_yes:
        return 0 if m_no.start() < m_yes.start() else 1
    if m_no:
        return 0
    if m_yes:
        return 1
    return None


def _norm_qa(s):
    s = s.lower().strip()
    s = re.sub(r'[\s\.,!?;:\'"`“”‘’\(\)\[\]<>《》「」『』·\-_/]+', '', s)
    return s


def score_qa(pred_text, gold_text):
    """KoSimpleQA 자동 채점: <|tool|> 호출문 제거 후 (exact_match, contains_match)."""
    clean = _strip_tool_calls(pred_text)
    p = _norm_qa(clean)
    g = _norm_qa(gold_text)
    if not p or not g:
        return 0, 0
    em = int(p == g)
    # 숫자 전용 정답은 앞뒤 숫자 경계 확인 (예: 1950 이 19500 에 매칭되지 않게)
    if g.isdigit():
        m = re.search(r'(?<!\d)' + re.escape(g) + r'(?!\d)', clean)
        inc = int(m is not None)
    else:
        inc = int(g in p)
    return em, inc


def macro_f1(preds, golds, n_cls):
    f = []
    for c in range(n_cls):
        tp = sum(p == c and g == c for p, g in zip(preds, golds))
        fp = sum(p == c and g != c for p, g in zip(preds, golds))
        fn = sum(p != c and g == c for p, g in zip(preds, golds))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / n_cls


def generate_bare(lm, prompt, max_new):
    """순정 생성: <|user|> prompt <|assistant|>, 탐욕(top_k=1), <|endoftext|>만 정지, rep=1.0."""
    ids = lm.encode_chat([('user', prompt)])
    # 문맥 초과 방지: 뒤쪽(질문+선택지)을 우선 살리지 않고 block-max_new-8 안으로 자름
    max_in = lm.block - max_new - 4
    if len(ids) > max_in:
        ids = [lm.special['user']] + ids[-(max_in - 2):-1] + [lm.special['assistant']]
    out_ids = list(lm.generate(
        ids, n=max_new, temp=1.0, top_k=1, rep=1.0,
        stop=[lm.special['eot']],
    ))
    return lm.decode(out_ids)


def build_harness_session(lm, a):
    from loop import Session
    from tools import Search
    import retrieve

    index_dir = a.index_dir or os.path.join(ROOT, 'harness', 'data', 'wiki_ko_20261001')
    bm25 = Search(index_dir)
    rdev = lm.dev if isinstance(lm.dev, str) and lm.dev.startswith('cuda') else 'cpu'
    search, label = retrieve.build_retriever(
        bm25, use_rerank=(not a.no_rerank),
        emb_ckpt=(a.emb_ckpt or None), emb_vecs=(a.emb_vecs or None), emb_device=rdev,
        rerank_ckpt=(a.rerank_ckpt or None), rerank_device=rdev,
    )
    sess = Session(lm, search=search)
    sess.rag_min = a.rag_min
    sess.rag_k = a.rag_k
    sess.rag_compress = a.rag_compress
    sess.search_assist = True
    sess.gen = dict(n=64, temp=1.0, top_k=1, rep=1.2)
    print(f'[harness] retriever={label} rdev={rdev} rag_k={sess.rag_k} compress={sess.rag_compress} rag_min={sess.rag_min}',
          flush=True)
    return sess


def generate_harness(sess, item, max_new):
    """최종 하네스 생성: Session(P1 + 400M Hybrid + 75M CrossRerank + 3문장 압축 + 도구)."""
    from loop import ContextBudgetError, ToolProtocolError

    sess.gen['n'] = max_new
    cid = f"eval_{item['id']}"
    sess.set_history(cid, [])
    text, tool_name, err = '', None, None
    try:
        for ev in sess.step(item['prompt'], conversation_id=cid):
            if ev[0] == 'tool' and ev[1]:
                tool_name = ev[1]
            elif ev[0] == 'done':
                text = ev[1]
    except (ToolProtocolError, ContextBudgetError) as e:
        err = str(e)
    meta = dict(sess.last_for(cid) or {})
    meta['tool'] = tool_name
    if err:
        meta['error'] = err
    return text, meta


def summarize_task(name, kind, n_cls, records):
    n = len(records)
    if kind == 'qa':
        em = sum(r['em'] for r in records)
        inc = sum(r['correct'] for r in records)
        empty = sum(1 for r in records if not r['raw'].strip())
        # 토픽별 집계
        by_topic = {}
        for r in records:
            tp = r.get('topic', '') or 'other'
            by_topic.setdefault(tp, []).append(r['correct'])
        return {
            'n': n, 'kind': kind,
            'acc': round(inc / n, 4), 'em': round(em / n, 4),
            'empty_rate': round(empty / n, 4),
            'stderr': round(((inc / n) * (1 - inc / n) / n) ** 0.5, 4),
            'by_topic': {k: {'n': len(v), 'acc': round(sum(v) / len(v), 4)} for k, v in sorted(by_topic.items())},
            'items': [r['correct'] for r in records],
        }
    preds = [r['pred'] for r in records]
    golds = [r['gold'] for r in records]
    correct = [r['correct'] for r in records]
    no_ans = sum(1 for p in preds if p is None)
    acc = sum(correct) / n
    return {
        'n': n, 'kind': kind, 'chance': round(1 / n_cls, 4),
        'acc': round(acc, 4),
        'stderr': round((acc * (1 - acc) / n) ** 0.5, 4),
        'macro_f1': round(macro_f1([(-1 if p is None else p) for p in preds], golds, n_cls), 4),
        'no_ans_rate': round(no_ans / n, 4),
        'items': correct,
    }


def merge_shards(paths, tasks_csv, out_path, data_dir, mode='bare'):
    """여러 샤드 .jsonl을 합쳐 전체 .jsonl과 요약 .json을 만든다 (id 순 정렬 → McNemar 짝 비교용)."""
    by_key = {}
    for p in paths:
        with open(p, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    by_key[(rec['task'], rec['id'])] = rec
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    merged_jsonl = os.path.splitext(out_path)[0] + '.jsonl'
    summary = {'mode': mode, 'merged_from': list(paths), 'tasks': {}}
    with open(merged_jsonl, 'w', encoding='utf-8') as jf:
        for name in [t.strip() for t in tasks_csv.split(',') if t.strip()]:
            items = load_items(name, data_dir=data_dir)
            kind, n_cls = items[0]['kind'], items[0]['n_cls']
            recs = [by_key[(name, it['id'])] for it in items if (name, it['id']) in by_key]
            if not recs:
                continue
            for r in recs:
                jf.write(json.dumps(r, ensure_ascii=False) + '\n')
            res = summarize_task(name, kind, n_cls, recs)
            summary['tasks'][name] = res
            if kind == 'qa':
                print(f"MERGED {name} · inc {res['acc']:.1%} · em {res['em']:.1%} · n={res['n']}/{len(items)}", flush=True)
            else:
                print(f"MERGED {name} · acc {res['acc']:.1%} ±{res['stderr']:.1%} · f1 {res['macro_f1']:.3f} "
                      f"· 무답 {res['no_ans_rate']:.1%} · n={res['n']}/{len(items)}", flush=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'MERGE_DONE -> {out_path} ({len(by_key)} records)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--mode', choices=['bare', 'harness'], default='bare')
    ap.add_argument('--tasks', default=','.join(DEFAULT_TASKS))
    ap.add_argument('--data-dir', default=DATA, help='data/bench_pub 디렉토리 경로')
    ap.add_argument('--limit', type=int, default=0, help='과제마다 고정 시드(0)로 섞은 앞 N문항 (0=전부)')
    ap.add_argument('--shard', default='0/1', help='i/n: 멀티 GPU 병렬 실행용 샤드 (예: 0/2, 1/2)')
    ap.add_argument('--merge', nargs='+', default=None, help='샤드 .jsonl 경로들을 합쳐 --out 생성')
    ap.add_argument('--device', default='mps')
    ap.add_argument('--fp16', action='store_true', help='MPS/CUDA 반정밀도(fp16) 추론')
    ap.add_argument('--max-new-mc', type=int, default=80, help='객관식(KoBEST/HAERAE) 최대 생성 토큰')
    ap.add_argument('--max-new-qa', type=int, default=80, help='단답 QA(KoSimpleQA) 최대 생성 토큰')
    ap.add_argument('--rag-k', type=int, default=2, help='harness 모드 검색 상위 문서 수')
    ap.add_argument('--rag-min', type=float, default=20.0, help='harness 모드 BM25 최소 점수')
    ap.add_argument('--rag-compress', type=int, default=3, help='harness 모드 문장 압축 수')
    ap.add_argument('--index-dir', default='', help='BM25 위키 색인 폴더 (비우면 기본 harness/data/wiki_ko_20261001)')
    ap.add_argument('--emb-ckpt', default='', help='임베딩 체크포인트 경로 (비우면 기본 400M)')
    ap.add_argument('--emb-vecs', default='', help='임베딩 벡터 폴더 (비우면 기본 e400)')
    ap.add_argument('--rerank-ckpt', default='', help='리랭커 체크포인트 경로 (비우면 기본 75M)')
    ap.add_argument('--no-rerank', action='store_true', help='harness 모드에서 리랭커 끄기')
    ap.add_argument('--out', required=True, help='요약 JSON 경로 (옆에 .jsonl 문항 로그 자동 저장)')
    a = ap.parse_args()

    if a.merge:
        merge_shards(a.merge, a.tasks, a.out, data_dir=a.data_dir, mode=a.mode)
        return
    if not a.ckpt:
        raise SystemExit('--ckpt 필요 (--merge 모드가 아닐 때)')

    si, sn = map(int, a.shard.split('/'))
    if not (0 <= si < sn):
        raise SystemExit(f'잘못된 --shard: {a.shard}')

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    jsonl_path = os.path.splitext(a.out)[0] + '.jsonl'

    # 기존 .jsonl이 있으면 재개 (mode·task·id 기준)
    done = {}
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[(rec['task'], rec['id'])] = rec
        print(f'[resume] 기존 {len(done)}문항 로드 ({jsonl_path})', flush=True)

    lm = LM(a.ckpt, device=a.device)
    if a.fp16 and lm.dev != 'cpu':
        lm.model = lm.model.half()
    if a.mode == 'bare':
        lm.ban = []  # 순정: <unk> 금지 없음
    sess = build_harness_session(lm, a) if a.mode == 'harness' else None
    print(f'[init] mode={a.mode} shard={si}/{sn} fp16={a.fp16} {lm.info()}', flush=True)

    summary = {
        'ckpt': a.ckpt, 'mode': a.mode, 'shard': a.shard, 'fp16': a.fp16, 'limit': a.limit,
        'max_new_mc': a.max_new_mc, 'max_new_qa': a.max_new_qa,
        'tasks': {},
    }
    t0 = time.time()

    with open(jsonl_path, 'a', encoding='utf-8') as jf:
        for name in a.tasks.split(','):
            name = name.strip()
            if not name:
                continue
            items = load_items(name, data_dir=a.data_dir)
            random.Random(0).shuffle(items)
            if a.limit:
                items = items[:a.limit]
            if sn > 1:
                items = items[si::sn]
            kind = items[0]['kind']
            n_cls = items[0]['n_cls']
            max_new = a.max_new_qa if kind == 'qa' else a.max_new_mc
            recs = []
            tk0 = time.time()
            n_new = 0
            for idx, item in enumerate(items):
                key = (name, item['id'])
                if key in done:
                    recs.append(done[key])
                    continue
                t_item = time.time()
                if a.mode == 'bare':
                    raw = generate_bare(lm, item['prompt'], max_new)
                    extra = {}
                else:
                    raw, meta = generate_harness(sess, item, max_new)
                    extra = {'tool': meta.get('tool'), 'used_search': bool(meta.get('rag'))}
                dt = round(time.time() - t_item, 3)

                if kind == 'mc_num':
                    pred = extract_mc_num(raw, n_cls)
                    cor = int(pred == item['gold'])
                    rec = dict(task=name, id=item['id'], gold=item['gold'], pred=pred,
                               correct=cor, raw=raw, sec=dt, **extra)
                elif kind == 'mc_abc':
                    pred = extract_mc_abc(raw, n_cls)
                    cor = int(pred == item['gold'])
                    rec = dict(task=name, id=item['id'], gold=item['gold'], pred=pred,
                               correct=cor, raw=raw, sec=dt, **extra)
                elif kind == 'boolq':
                    pred = extract_boolq(raw)
                    cor = int(pred == item['gold'])
                    rec = dict(task=name, id=item['id'], gold=item['gold'], pred=pred,
                               correct=cor, raw=raw, sec=dt, **extra)
                else:
                    em, inc = score_qa(raw, item['gold'])
                    rec = dict(task=name, id=item['id'], topic=item.get('topic', ''),
                               gold=item['gold'], em=em, correct=inc, raw=raw, sec=dt, **extra)
                jf.write(json.dumps(rec, ensure_ascii=False) + '\n')
                jf.flush()
                done[key] = rec
                recs.append(rec)
                n_new += 1
                if lm.dev == 'mps' and n_new % 50 == 0:
                    torch.mps.empty_cache()
                if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
                    cur_acc = sum(r['correct'] for r in recs) / len(recs)
                    el = time.time() - tk0
                    rate = n_new / max(el, 1e-6)
                    print(f'  [{name} {si}/{sn}] {idx + 1}/{len(items)} acc={cur_acc:.1%} '
                          f'({rate:.2f} q/s, {el / 60:.1f}분)', flush=True)

            res = summarize_task(name, kind, n_cls, recs)
            summary['tasks'][name] = res
            if kind == 'qa':
                print(f"GEN {a.mode} {name} ({si}/{sn}) · inc {res['acc']:.1%} · em {res['em']:.1%} "
                      f"· empty {res['empty_rate']:.1%} · n={res['n']} · {(time.time() - t0) / 60:.1f}분", flush=True)
            else:
                print(f"GEN {a.mode} {name} ({si}/{sn}) · acc {res['acc']:.1%} ±{res['stderr']:.1%} "
                      f"· f1 {res['macro_f1']:.3f} · 무답 {res['no_ans_rate']:.1%} "
                      f"· n={res['n']} · {(time.time() - t0) / 60:.1f}분", flush=True)

            # 매 과제 끝날 때마다 요약 JSON 중간 저장
            with open(a.out, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f'GEN_DONE mode={a.mode} shard={si}/{sn} total={(time.time() - t0) / 60:.1f}분', flush=True)
    lm.close()


if __name__ == '__main__':
    main()
