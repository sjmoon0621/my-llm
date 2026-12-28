"""공용 Amazon Ergo 생성기 유틸리티 (직렬 배치 실행 · 품질 검열 · train_sft 빌드 검증)."""
import collections
import concurrent.futures
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hms_pool import (  # noqa: E402
    OPENGATEWAY_URL,
    VirtualOmoLogger,
    calc_cost,
    call_hms_http,
    load_api_key,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = 'amazon/ergo-1.0-ultrafast'

CLICHE_RE = re.compile(
    r'물론입니다|물론이죠|도움이\s*되셨길|더\s*궁금한\s*점이\s*있으시면|언제든(지)?\s*(물어|말씀|연락|찾아)|'
    r'좋은\s*질문입니다|훌륭한\s*질문|여정을\s*함께|당신의\s|추가적인\s*토론|통찰을\s*위한|'
    r'아무래도\s*좋습니다|새로운\s*관점을\s*제시|언제나\s*여기에\s*있|도움이\s*되었으면\s*좋겠습니다'
)
HUMAN_AI_RE = re.compile(
    r'(저도|나도)\s*(어제|오늘|요즘|가끔|자주|항상|회사|출근|퇴근|먹|마시|가봤|해봤|힘들|지쳐|피곤|졸려|살고|키우)|'
    r'(제가|저는)\s*[^.?!]{0,20}(어릴\s*때|학창|출근|퇴근|먹어봤|살았|다녔|결혼|월급|직장)|'
    r'(우리|저희)\s*(가족|엄마|아빠|남편|아내|회사|집에서)|제\s*(친구|남편|아내|엄마|아빠)가'
)
MD_STRONG_RE = re.compile(r'\*\*|__|##|```')
MD_LIST_RE = re.compile(r'^[-*•]\s|^\d+\.\s', re.M)
EMOJI_RE = re.compile(r'[\U0001f300-\U0001faff\u2600-\u27bf\u2b50\ufe0f]')
FOREIGN_RE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u0400-\u052f\u0590-\u08ff]')
EN_LOWER_RE = re.compile(r'\b[a-z]{3,}\b')
EN_UNIT_OK = {
    'kcal', 'kwh', 'khz', 'mhz', 'ghz', 'kbps', 'mbps', 'gbps', 'ppm', 'rpm',
    'spf', 'min', 'max', 'app', 'pdf', 'url', 'wifi', 'led', 'usb', 'ktx', 'sns',
    'mbti', 'bmi', 'rem', 'csv', 'ppt', 'xlsx', 'docx', 'jpg', 'png', 'zip',
    'json', 'html', 'http', 'https', 'etc', 'rgb', 'ssd', 'hdd', 'ram', 'cpu',
}
POLITE_END_RE = re.compile(r'(요|니다|니까|죠|세요|게요|예요|이에요|군요|네요|까요|래요|나요|봐요|셔요)[.!?~\'"”’)\s]*$')
SLANG_AI_RE = re.compile(r'[ㅋㅎㅠㅜ]{2,}|;;')


def clean_ws(s, preserve_newlines=False):
    if not isinstance(s, str):
        return ''
    if preserve_newlines:
        lines = [re.sub(r'[ \t]+', ' ', ln).strip() for ln in s.replace('\r\n', '\n').split('\n')]
        return '\n'.join(ln for ln in lines if ln).strip()
    return re.sub(r'\s+', ' ', s).strip()


def norm_cmp(s):
    return re.sub(r'\s+', '', re.sub(r'[.!?~,"\'\s]+', '', s))


def shingles(s, n=4):
    t = re.sub(r'\s+', '', s)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def check_text_clean(text, *, is_ai=True, allow_list=False, require_polite=True):
    """단일 발화 텍스트의 공통 금지 패턴을 검사해 사유 문자열 또는 None 반환."""
    if FOREIGN_RE.search(text):
        return 'foreign'
    if any(w not in EN_UNIT_OK for w in EN_LOWER_RE.findall(text)):
        return 'en_bleed'
    if EMOJI_RE.search(text):
        return 'emoji'
    if not is_ai:
        return None
    if MD_STRONG_RE.search(text):
        return 'markdown'
    if not allow_list and MD_LIST_RE.search(text):
        return 'markdown_list'
    if SLANG_AI_RE.search(text):
        return 'slang_ai'
    if CLICHE_RE.search(text):
        return 'cliche'
    if HUMAN_AI_RE.search(text):
        return 'human_claim'
    if require_polite and not POLITE_END_RE.search(text):
        return 'not_polite'
    return None


def extract_json(txt):
    s = (txt or '').strip()
    if s.startswith('```'):
        s = s.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    if not s.startswith('{'):
        m = re.search(r'\{.*\}', s, re.S)
        if m:
            s = m.group(0)
    return json.loads(s)


def verify_sft_build(rows, block=4096):
    """mock 또는 실 생성 행이 src/train_sft.py build()를 auto·forced 모두 통과하는지 검증한다."""
    src_dir = os.path.join(ROOT, 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from bpe import BPE
    from train_sft import build

    tok = BPE.load(os.path.join(ROOT, 'data/tokenizer/bpe_v6_32k.json'))
    sp_names = {
        'user': '<|user|>', 'assistant': '<|assistant|>', 'system': '<|system|>',
        'tool': '<|tool|>', 'result': '<|result|>', 'end': '<|end|>',
    }
    special = {k: tok.stoi[v] for k, v in sp_names.items() if v in tok.stoi}
    uid, aid, eot = special['user'], special['assistant'], tok.eot_id
    counts = {}
    for mode in ('auto', 'forced'):
        X, Y = build(rows, tok, uid, aid, eot, block, verbose=False, special=special, tool_mode=mode)
        assert len(X) == len(rows) and len(Y) == len(rows), f'{mode}: {len(X)} != {len(rows)}'
        counts[mode] = len(X)
    return counts


def run_ergo_batch(
    args,
    *,
    system_prompt,
    make_spec_fn,
    validate_item_fn,
    key_fn,
    user_batch_header='아래 {n}개의 서로 완전히 독립된 작업 각각에 대해 결과를 작성하고 {{"items": [{{"idx": 번호, ...}}]}} JSON 하나로만 출력하라.',
    max_tokens_per_item=1500,
    temperature=0.8,
):
    """Amazon Ergo 병렬 배치 생성기 공통 러너 (이어쓰기 · 429 백오프 · 예산 캡 · OmO 로깅)."""
    import random

    key = load_api_key('opengateway')
    assert key, '~/.config/my-llm/opengateway_key 없음'
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    existing = 0
    seen_keys = set()
    if os.path.isfile(args.out):
        with open(args.out, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                existing += 1
                dk = key_fn(obj)
                if dk:
                    seen_keys.add(dk)

    print(
        f'[start] model={args.model} | out={args.out} | target={args.target:,} | '
        f'existing={existing:,} | workers={args.workers} | batch={args.batch} | budget=${args.max_budget:.2f}',
        flush=True,
    )
    if existing >= args.target:
        print('이미 목표 건수 달성됨. 종료.')
        return {'saved': existing, 'cost': 0.0, 'calls': 0}

    logger = VirtualOmoLogger(tag=args.tag, default_provider='opengateway', default_model=args.model)
    lock = threading.Lock()
    stop_evt = threading.Event()
    rng_master = random.Random(args.seed + existing * 17)

    stats = collections.Counter()
    rejects = collections.Counter()
    state = {
        'saved': existing,
        'calls': 0,
        'attempted': 0,
        'in_tok': 0,
        'cached_tok': 0,
        'out_tok': 0,
        'reas_tok': 0,
        'cost': 0.0,
        'idx_seq': existing,
        'backoff_until': 0.0,
    }
    t0 = time.time()
    out_f = open(args.out, 'a', encoding='utf-8')

    def next_batch():
        with lock:
            rem = args.target - state['saved']
            if rem <= 0 or stop_evt.is_set():
                return None
            k = min(args.batch, max(1, rem))
            specs = []
            for _ in range(k):
                i = state['idx_seq']
                state['idx_seq'] += 1
                specs.append(make_spec_fn(i, rng_master))
            return specs

    def worker_loop():
        while not stop_evt.is_set():
            specs = next_batch()
            if not specs:
                return
            now = time.time()
            with lock:
                wait_s = state['backoff_until'] - now
            if wait_s > 0:
                time.sleep(min(wait_s, 10.0))

            header = user_batch_header.format(n=len(specs))
            user_prompt = header + '\n\n' + '\n\n'.join(s['prompt'] for s in specs)
            txt, usg, meta, err = call_hms_http(
                user_prompt, key, system=system_prompt, model=args.model,
                temperature=temperature, max_tokens=max_tokens_per_item * len(specs),
                timeout=180, url=OPENGATEWAY_URL,
                extra_body={'reasoning_effort': 'none', 'response_format': {'type': 'json_object'}},
            )
            if usg:
                logger.log_call('opengateway', args.model, usg, txt, meta.get('id', ''), meta.get('elapsed_ms', 0))
                raw_in = int(usg.get('prompt_tokens') or 0)
                cached = int((usg.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
                out_t = int(usg.get('completion_tokens') or 0)
                reas_t = int((usg.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0)
                call_cost = calc_cost('opengateway', max(0, raw_in - cached), out_t, cached, 0, model=args.model)['total']
                with lock:
                    state['in_tok'] += max(0, raw_in - cached)
                    state['cached_tok'] += cached
                    state['out_tok'] += out_t
                    state['reas_tok'] += reas_t
                    state['cost'] += call_cost
                    if state['cost'] >= args.max_budget:
                        stop_evt.set()

            with lock:
                state['calls'] += 1
                state['attempted'] += len(specs)

            if err:
                with lock:
                    stats['http_err'] += 1
                    es = str(err)
                    if es == 'rate' or '429' in es:
                        stats['err_rate'] += 1
                        state['backoff_until'] = max(state['backoff_until'], time.time() + 1.5)
                    else:
                        state['backoff_until'] = max(state['backoff_until'], time.time() + 2.0)
                continue

            try:
                parsed = extract_json(txt)
                items = parsed.get('items') if isinstance(parsed, dict) else None
                if not isinstance(items, list):
                    if isinstance(parsed, dict) and any(k in parsed for k in ('turns', 'question', 'q', 'call')):
                        items = [dict(parsed, idx=specs[0]['idx'])]
                    else:
                        raise ValueError('no items list')
            except Exception:
                with lock:
                    rejects['json_parse'] += len(specs)
                continue

            spec_map = {s['idx']: s for s in specs}
            for pos, it in enumerate(items):
                if not isinstance(it, dict):
                    with lock:
                        rejects['bad_item'] += 1
                    continue
                sp = spec_map.get(it.get('idx')) or (specs[pos] if pos < len(specs) else specs[0])
                row_partial, why = validate_item_fn(it, sp)
                if why is not None:
                    with lock:
                        rejects[why] += 1
                    continue

                dk = key_fn(row_partial)
                with lock:
                    if state['saved'] >= args.target:
                        stop_evt.set()
                        return
                    if dk and dk in seen_keys:
                        rejects['dup_key'] += 1
                        continue
                    if dk:
                        seen_keys.add(dk)
                    state['saved'] += 1
                    row = dict(row_partial)
                    if '{id}' in row.get('src_key', ''):
                        row['src_key'] = row['src_key'].format(id=state['saved'])
                    out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    stats['ok'] += 1
                    if state['saved'] % 100 == 0 or state['saved'] == args.target or (args.target <= 50 and state['saved'] % 5 == 0):
                        out_f.flush()
                        el = max(1e-3, time.time() - t0)
                        rate = stats['ok'] / (el / 60.0)
                        acc = 100.0 * stats['ok'] / max(1, state['attempted'])
                        rem_m = (args.target - state['saved']) / max(rate, 1e-3)
                        print(
                            f"  [{state['saved']:5d}/{args.target:,}] calls={state['calls']:,} acc={acc:.1f}% "
                            f"err={stats['http_err']}(rate:{stats['err_rate']}) | ${state['cost']:.4f} | "
                            f"{rate:.1f}/m (ETA {rem_m:.1f}m) | top_rej={rejects.most_common(3)}",
                            flush=True,
                        )
                    if state['saved'] >= args.target:
                        stop_evt.set()
                        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker_loop) for _ in range(args.workers)]
        for f in futs:
            f.result()

    out_f.flush()
    out_f.close()
    el = (time.time() - t0) / 60.0
    print('=' * 82)
    print(
        f"DONE saved={state['saved']:,}/{args.target:,} | calls={state['calls']:,} | ok={stats['ok']:,}/{state['attempted']:,} "
        f"({100*stats['ok']/max(1,state['attempted']):.1f}%) | http_err={stats['http_err']} (rate:{stats['err_rate']}) | "
        f"cost=${state['cost']:.5f} | {el:.2f}m"
    )
    print(f"  tokens: in={state['in_tok']:,} cached={state['cached_tok']:,} out={state['out_tok']:,} reas={state['reas_tok']:,}")
    print(f"  rejects: {dict(rejects.most_common())}")
    print('=' * 82)
    return state
