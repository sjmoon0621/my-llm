"""Build unified Kaggle T4x2 evaluation notebook for 40_sft-v5_1_400M_base26L.

Generates colab/kaggle_eval_v5_1/eval-sft-v5-1-400m.ipynb with SHA256-packed
current code/eval assets and verifies syntax of every code cell.
"""
import ast
import base64
import hashlib
import json
import os
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_NB = os.path.join(os.path.dirname(__file__), 'eval-sft-v5-1-400m.ipynb')

PACK_FILES = [
    'src/model_v2.py',
    'src/bpe.py',
    'src/eval_bench.py',
    'src/eval_pub_gen.py',
    'src/train_rerank.py',
    'src/train_embed.py',
    'harness/src/retrieve.py',
    'harness/src/bench2.py',
    'harness/src/bench.py',
    'harness/src/eval_tools.py',
    'data/bench_pub/kobest_sentineg.jsonl',
    'data/bench_pub/arc_easy_test.parquet',
    'data/bench/v2_candidates.jsonl',
    'data/bench/v2_setB_S.jsonl',
    'data/bench/v2_setB_L.jsonl',
]


def pack_files():
    packed = {}
    total_raw = 0
    for rel in PACK_FILES:
        path = os.path.join(ROOT, rel)
        raw = open(path, 'rb').read()
        total_raw += len(raw)
        comp = zlib.compress(raw, level=9)
        packed[rel] = {
            'sha256': hashlib.sha256(raw).hexdigest(),
            'b64': base64.b64encode(comp).decode('ascii'),
        }
    return packed, total_raw


def make_code_cell(src):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': src.splitlines(keepends=True),
    }


def make_md_cell(src):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': src.splitlines(keepends=True),
    }


CELL0_MD = r"""# 40_sft-v5_1_400M_base26L Unified Benchmark (T4×2, fp32)

- **Branch A (`eval_bench.py`, fp32, lm-eval 0-shot):** `best.pt(25k)` · `snap_20000.pt` · `final.pt(27.5k)` across 10 tasks (KoBEST BoolQ/COPA/HellaSwag/SentiNeg + ARC-Easy + HAERAE 5-core)
- **Branch B1 (Bench2 Set B 215 RAG, fp32 greedy, KV-cache):** `gold_c` · `gold` · E2E `rerank_c` (`400M Hybrid + 400M ListKL (nd=5, pd=3, w=3.0) + 3-sent compress`)
- **Branch B2 (KoSimpleQA 200 paired, fp32 greedy):** `bare` vs `harness` (`400M Hybrid + 400M ListKL`) + McNemar
- **Branch B3 (IFEval-ko + Daily Chat, fp32):** Legacy 4-rule (`eval_sft400.py`, greedy & sampled) + Extended 7-rule IFEval-ko (70 prompts, greedy) + 10 Daily Chat probes (6 single-turn + 4 multi-turn)
"""

CELL1_TMPL = r"""import base64, glob, hashlib, json, os, shutil, subprocess, sys, zipfile, zlib
import torch

print('CUDA:', torch.cuda.is_available(), 'count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}:', torch.cuda.get_device_name(i))
subprocess.run(['nvidia-smi'], check=False)
print('/kaggle/input:', sorted(os.listdir('/kaggle/input')))

def find_file(root_hint, filename):
    hits = sorted(glob.glob(f'/kaggle/input/**/*{root_hint}*/**/{filename}', recursive=True))
    if not hits:
        hits = sorted(glob.glob(f'/kaggle/input/**/{filename}', recursive=True))
        hits = [h for h in hits if root_hint in h]
    assert hits, f'{filename} under {root_hint} not found in /kaggle/input'
    return hits[0]

SFT_BEST  = find_file('sft-v5-1-400m', 'best.pt')
SFT_20K   = find_file('sft-v5-1-400m', 'snap_20000.pt')
SFT_FINAL = find_file('sft-v5-1-400m', 'final.pt')
EMB_CKPT  = find_file('embed-400m-pilot', 'best.pt')
EMB_VECS  = os.path.dirname(find_file('embed-400m-encode', 'vecs.npy'))
RR_CKPT   = find_file('rerank-400m', 'best.pt')

for label, p in [('SFT_BEST', SFT_BEST), ('SFT_20K', SFT_20K), ('SFT_FINAL', SFT_FINAL),
                 ('EMB_CKPT', EMB_CKPT), ('RR_CKPT', RR_CKPT)]:
    print(f'{label:10s}: {p} ({os.path.getsize(p)/1e6:.1f} MB)')
print('EMB_VECS  :', EMB_VECS, sorted(os.listdir(EMB_VECS)))

ds_roots = sorted(glob.glob('/kaggle/input/**/*pub-bench-harness-data*', recursive=True))
ds_roots = [p for p in ds_roots if os.path.isdir(p)]
assert ds_roots, f'pub-bench-harness-data not found: {os.listdir("/kaggle/input")}'
DS = ds_roots[0]
print('DS root:', DS, sorted(os.listdir(DS)))

REPO = '/kaggle/working/repo'
if os.path.exists(REPO):
    shutil.rmtree(REPO)
os.makedirs(REPO, exist_ok=True)
OUT = '/kaggle/working/out'
os.makedirs(OUT, exist_ok=True)

def unpack(sub, dst):
    p_dir = os.path.join(DS, sub)
    p_zip = os.path.join(DS, sub + '.zip')
    if os.path.isdir(p_dir):
        shutil.copytree(p_dir, dst, dirs_exist_ok=True)
    elif os.path.isfile(p_zip):
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(p_zip) as zf:
            zf.extractall(dst)
        nested = os.path.join(dst, sub)
        if os.path.isdir(nested):
            for fn in os.listdir(nested):
                shutil.move(os.path.join(nested, fn), os.path.join(dst, fn))
            os.rmdir(nested)
    else:
        raise FileNotFoundError(f'{sub} not found in {DS}')

unpack('src', os.path.join(REPO, 'src'))
unpack('harness', os.path.join(REPO, 'harness'))
unpack('bench_pub', os.path.join(REPO, 'data', 'bench_pub'))

PACKED = json.loads(__PACKED_JSON_REPR__)
for rel, info in PACKED.items():
    raw = zlib.decompress(base64.b64decode(info['b64']))
    assert hashlib.sha256(raw).hexdigest() == info['sha256'], f'SHA256 mismatch: {rel}'
    dst = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as f:
        f.write(raw)
print(f'Unpacked and verified {len(PACKED)} current repo/data files into {REPO}')

wiki_dir = os.path.join(DS, 'wiki_ko_20261001')
if not (os.path.isdir(wiki_dir) and os.path.isfile(os.path.join(wiki_dir, 'bm25_terms.json'))):
    wiki_dir = '/kaggle/working/wiki_ko_20261001'
    unpack('wiki_ko_20261001', wiki_dir)
INDEX_DIR = wiki_dir
hdata_dir = os.path.join(REPO, 'harness', 'data')
os.makedirs(hdata_dir, exist_ok=True)
link_path = os.path.join(hdata_dir, 'wiki_ko_20261001')
if os.path.islink(link_path) or os.path.exists(link_path):
    os.unlink(link_path)
os.symlink(INDEX_DIR, link_path)
print('INDEX_DIR :', INDEX_DIR, sorted(os.listdir(INDEX_DIR)))

import pandas as pd
try:
    df_arc = pd.read_parquet(os.path.join(REPO, 'data', 'bench_pub', 'arc_easy_test.parquet'))
except Exception as e:
    print('Installing pyarrow because read_parquet failed:', e)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pyarrow'], check=True)
    df_arc = pd.read_parquet(os.path.join(REPO, 'data', 'bench_pub', 'arc_easy_test.parquet'))
print('arc_easy_test.parquet rows:', len(df_arc))

os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, 'src'))
sys.path.insert(0, os.path.join(REPO, 'harness', 'src'))
import retrieve
import train_rerank
assert retrieve.RERANK_N_DOCS == 5 and retrieve.RERANK_PER_DOC == 3 and retrieve.RERANK_RRF_WEIGHT == 3.0, (
    retrieve.RERANK_N_DOCS, retrieve.RERANK_PER_DOC, retrieve.RERANK_RRF_WEIGHT
)
print('Verified retrieve 400M ListKL defaults: nd=5, pd=3, w=3.0')
"""

CELL2_CODE = r"""# Branch A: 0-shot Log-Likelihood (fp32, lm-eval format, NO --fp16) across best_25k, snap_20k, final_27_5k
import json, math, os, subprocess, sys, time
import torch

TASKS_A = ','.join([
    'kobest_boolq', 'kobest_copa', 'kobest_hellaswag', 'kobest_sentineg',
    'arc_easy',
    'haerae_general_knowledge', 'haerae_history', 'haerae_loan_words',
    'haerae_rare_words', 'haerae_standard_nomenclature',
])
N_GPU = max(1, torch.cuda.device_count())

def run_eval_bench(tag, ckpt_path, dev):
    out_json = os.path.join(OUT, f'branchA_{tag}.json')
    log_path = os.path.join(OUT, f'branchA_{tag}.log')
    cmd = [
        sys.executable, '-u', os.path.join(REPO, 'src', 'eval_bench.py'),
        '--ckpt', ckpt_path,
        '--tasks', TASKS_A,
        '--device', dev,
        '--max-len', '1024',
        '--out', out_json,
    ]
    lf = open(log_path, 'w', encoding='utf-8')
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
    return tag, dev, p, lf, log_path, out_json

t0 = time.time()
jobs = [('best_25k', SFT_BEST), ('snap_20k', SFT_20K), ('final_27_5k', SFT_FINAL)]

if N_GPU >= 2:
    running = [run_eval_bench('best_25k', SFT_BEST, 'cuda:0'), run_eval_bench('snap_20k', SFT_20K, 'cuda:1')]
    remaining = [('final_27_5k', SFT_FINAL)]
    while running:
        time.sleep(20)
        el = (time.time() - t0) / 60
        still = []
        status = []
        for tag, dev, p, lf, lp, oj in running:
            rc = p.poll()
            with open(lp, encoding='utf-8') as f:
                lines = [l.strip() for l in f if l.strip()]
            tail = lines[-1] if lines else '(starting)'
            status.append(f'{tag}({dev}): {tail}')
            if rc is not None:
                lf.close()
                assert rc == 0, f'Branch A {tag} failed rc={rc}\n' + open(lp, encoding='utf-8').read()[-2000:]
                if remaining:
                    nt, nc = remaining.pop(0)
                    still.append(run_eval_bench(nt, nc, dev))
            else:
                still.append((tag, dev, p, lf, lp, oj))
        print(f'[BranchA {el:4.1f}m] ' + ' | '.join(status), flush=True)
        running = still
else:
    for tag, ck in jobs:
        _, _, p, lf, lp, _ = run_eval_bench(tag, ck, 'cuda:0')
        rc = p.wait()
        lf.close()
        assert rc == 0, open(lp, encoding='utf-8').read()[-2000:]

print(f'Branch A COMPLETE in {(time.time()-t0)/60:.1f} min', flush=True)

resA = {tag: json.load(open(os.path.join(OUT, f'branchA_{tag}.json'), encoding='utf-8'))
        for tag, _ in jobs}

def summarize_a(d):
    ts = d['tasks']
    hc, hn = 0, 0
    for k, v in ts.items():
        if k.startswith('haerae_'):
            hc += sum(v['items'])
            hn += v['n']
    kb3 = (ts['kobest_boolq']['acc'] + ts['kobest_copa']['acc'] + ts['kobest_hellaswag']['acc_norm']) / 3
    return {
        'boolq_acc': ts['kobest_boolq']['acc'],
        'boolq_f1': ts['kobest_boolq']['macro_f1'],
        'copa_acc': ts['kobest_copa']['acc'],
        'copa_f1': ts['kobest_copa']['macro_f1'],
        'hs_norm': ts['kobest_hellaswag']['acc_norm'],
        'hs_f1': ts['kobest_hellaswag']['macro_f1_norm'],
        'sent_acc': ts['kobest_sentineg']['acc'],
        'sent_f1': ts['kobest_sentineg']['macro_f1'],
        'arc_norm': ts['arc_easy']['acc_norm'],
        'haerae5_acc': hc / max(1, hn),
        'kb3_avg': kb3,
    }

print('\n=== BRANCH A SUMMARY (fp32, lm-eval 0-shot) ===')
hdr = f"{'ckpt':12s} | {'BoolQ(F1)':13s} | {'COPA(F1)':13s} | {'KoHS(F1)':13s} | {'SentiNeg(F1)':13s} | {'ARC-E':6s} | {'HAERAE5':7s} | {'KB3':6s}"
print(hdr)
print('-' * len(hdr))
for tag in ('snap_20k', 'best_25k', 'final_27_5k'):
    s = summarize_a(resA[tag])
    print(f"{tag:12s} | {s['boolq_acc']*100:5.1f}%({s['boolq_f1']:.3f}) | "
          f"{s['copa_acc']*100:5.1f}%({s['copa_f1']:.3f}) | "
          f"{s['hs_norm']*100:5.1f}%({s['hs_f1']:.3f}) | "
          f"{s['sent_acc']*100:5.1f}%({s['sent_f1']:.3f}) | "
          f"{s['arc_norm']*100:5.1f}% | {s['haerae5_acc']*100:6.1f}% | {s['kb3_avg']*100:5.1f}%")
"""

SETB_WORKER_CODE = r"""import json, os, re, sys, time, torch
sys.path.insert(0, os.path.join(sys.argv[4], 'src'))
sys.path.insert(0, os.path.join(sys.argv[4], 'harness', 'src'))
import bench2
import retrieve
from gen import LM
from tools import Search

SENT = re.compile(r'(?<=[.!?。])\s+|\n+')

def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def compress(q, passage, keep=3):
    sents = [s.strip() for s in SENT.split(passage) if s.strip()]
    if len(sents) <= keep:
        return passage
    qb = bigrams(q)
    top = sorted(range(len(sents)), key=lambda i: -len(qb & bigrams(sents[i])))[:keep]
    return ' '.join(sents[i] for i in sorted(top))

def fmt_result(title, passage):
    return '《{}》 {}'.format(title, ' '.join(passage.split()))

def gen_ids(lm, ids, n, stop):
    n = max(8, min(n, lm.block - len(ids) - 1))
    return list(lm.generate(ids, n=n, temp=0.0001, top_k=1, rep=1.0, stop=stop))

def strip(lm, ids):
    return lm.decode([t for t in ids if t not in lm.special.values()]).strip()

def read_answer(lm, q, call, result, n_ans=160):
    sp, tok = lm.special, lm.tok
    name, _, arg = call.partition(' ')
    ids = (lm.encode_chat([('user', q)]) + [sp['tool']] + tok.encode(name)
           + (tok.encode(' ' + arg) if arg else [])
           + [sp['end'], sp['result']] + tok.encode(result) + [sp['end']])
    return strip(lm, gen_ids(lm, ids, n_ans, {sp['eot'], sp['user'], sp['tool']}))

if __name__ == '__main__':
    cfg = json.loads(sys.argv[1])
    dev = sys.argv[2]
    out_path = sys.argv[3]
    rows = bench2.load_sets(['B'])['B']
    conds = cfg['conds']
    print(f'[SetB {dev}] n={len(rows)} conds={conds}', flush=True)

    lm = LM(cfg['sft_ckpt'], device=dev)
    rr = None
    if 'rerank_c' in conds:
        s = Search(cfg['index_dir'])
        hy = retrieve.Hybrid(s, encoder=retrieve.Encoder(cfg['emb_ckpt'], device=dev), vecs=cfg['emb_vecs'])
        rr = retrieve.CrossRerank(hy, ckpt=cfg['rerank_ckpt'], device=dev)
        print(f'[SetB {dev}] reranker ready: tag={rr.tag} nd={rr.n_docs} pd={rr.per_doc} w={rr.rrf_weight}', flush=True)

    res = {}
    for cond in conds:
        t1 = time.time()
        ok_list, doc_hits, pass_hits, lens, samples = [], [], [], [], []
        for idx, r in enumerate(rows):
            doc_hit, pass_hit, title_got = None, None, None
            if cond in ('gold', 'gold_c'):
                given = compress(r['q'], r['passage'], 3) if cond == 'gold_c' else r['passage']
                ans = read_answer(lm, r['q'], 'search ' + r['q'].strip(), fmt_result(r['title'], given), n_ans=160)
                title_got = r['title']
                doc_hit = 1
                pass_hit = int(bench2.keys_ok(given, r['keys']))
            elif cond == 'rerank_c':
                hits = rr(r['q'], 1)
                if not hits:
                    ans = read_answer(lm, r['q'], 'search ' + r['q'].strip(), '(검색 결과 없음)', n_ans=160)
                    doc_hit = 0
                    pass_hit = 0
                else:
                    title_got, passage, _ = hits[0]
                    given = compress(r['q'], passage, 3)
                    ans = read_answer(lm, r['q'], 'search ' + r['q'].strip(), fmt_result(title_got, given), n_ans=160)
                    doc_hit = int(title_got in r['gold'])
                    pass_hit = int(bench2.keys_ok(given, r['keys']))
            else:
                raise ValueError(cond)
            ok = int(bench2.keys_ok(ans, r['keys']))
            ok_list.append(ok)
            doc_hits.append(doc_hit)
            pass_hits.append(pass_hit)
            lens.append(len(ans))
            if len(samples) < 12:
                samples.append({'id': r['id'], 'q': r['q'], 'gold': r['gold'], 'title': title_got, 'ok': ok, 'ans': ans[:180]})
            if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                print(f'  [{dev} {cond}] {idx+1}/{len(rows)} acc={sum(ok_list)/len(ok_list)*100:.1f}% '
                      f'doc={sum(doc_hits)/len(doc_hits)*100:.1f}% pass={sum(pass_hits)/len(pass_hits)*100:.1f}% ({time.time()-t1:.0f}s)',
                      flush=True)
        k = sum(ok_list); n = len(ok_list)
        lo, hi = bench2.wilson(k, n)
        res[cond] = {
            'k': k, 'n': n, 'acc': round(k / n, 4),
            'ci95': [round(lo, 4), round(hi, 4)],
            'doc_hit': round(sum(doc_hits) / n, 4),
            'pass_hit': round(sum(pass_hits) / n, 4),
            'avg_len': round(sum(lens) / n, 1),
            'sec': round(time.time() - t1, 1),
            'items': ok_list,
            'samples': samples,
        }
        print(f'SETB_DONE {cond:8s}: {k:3d}/{n} = {k/n*100:5.1f}% [{lo*100:.1f}..{hi*100:.1f}%] '
              f'doc={res[cond]["doc_hit"]*100:.1f}% pass={res[cond]["pass_hit"]*100:.1f}% ({time.time()-t1:.1f}s)', flush=True)

    if rr is not None:
        rr.close()
    lm.close()
    json.dump({'n': len(rows), 'conds': res}, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False)
"""

CELL3_TMPL = r"""# Branch B1: Bench2 Set B 215 RAG (fp32 greedy, n_ans=160, KV-cache) — gold_c, gold, E2E rerank_c (400M ListKL)
import json, os, subprocess, sys, time
import torch

WORKER_B1 = os.path.join(REPO, '_worker_setb.py')
with open(WORKER_B1, 'w', encoding='utf-8') as f:
    f.write(__SETB_WORKER_REPR__)

t0 = time.time()
N_GPU = max(1, torch.cuda.device_count())
common_cfg = {
    'sft_ckpt': SFT_BEST,
    'index_dir': INDEX_DIR,
    'emb_ckpt': EMB_CKPT,
    'emb_vecs': EMB_VECS,
    'rerank_ckpt': RR_CKPT,
}

if N_GPU >= 2:
    cfg0 = dict(common_cfg, conds=['gold_c', 'gold'])
    cfg1 = dict(common_cfg, conds=['rerank_c'])
    lf0 = open(os.path.join(OUT, 'setb_gpu0.log'), 'w', encoding='utf-8')
    lf1 = open(os.path.join(OUT, 'setb_gpu1.log'), 'w', encoding='utf-8')
    p0 = subprocess.Popen([sys.executable, '-u', WORKER_B1, json.dumps(cfg0), 'cuda:0', os.path.join(OUT, 'setb_gpu0.json'), REPO], stdout=lf0, stderr=subprocess.STDOUT)
    p1 = subprocess.Popen([sys.executable, '-u', WORKER_B1, json.dumps(cfg1), 'cuda:1', os.path.join(OUT, 'setb_gpu1.json'), REPO], stdout=lf1, stderr=subprocess.STDOUT)
    while p0.poll() is None or p1.poll() is None:
        time.sleep(20)
        el = (time.time() - t0) / 60
        l0 = [l.strip() for l in open(os.path.join(OUT, 'setb_gpu0.log'), encoding='utf-8') if l.strip()]
        l1 = [l.strip() for l in open(os.path.join(OUT, 'setb_gpu1.log'), encoding='utf-8') if l.strip()]
        print(f'[SetB {el:4.1f}m] GPU0: {l0[-1] if l0 else "..."} | GPU1: {l1[-1] if l1 else "..."}', flush=True)
    lf0.close(); lf1.close()
    assert p0.returncode == 0, open(os.path.join(OUT, 'setb_gpu0.log'), encoding='utf-8').read()[-2000:]
    assert p1.returncode == 0, open(os.path.join(OUT, 'setb_gpu1.log'), encoding='utf-8').read()[-2000:]
    d0 = json.load(open(os.path.join(OUT, 'setb_gpu0.json'), encoding='utf-8'))
    d1 = json.load(open(os.path.join(OUT, 'setb_gpu1.json'), encoding='utf-8'))
    merged_b1 = {'n': d0['n'], 'conds': {**d0['conds'], **d1['conds']}}
else:
    cfg_all = dict(common_cfg, conds=['gold_c', 'gold', 'rerank_c'])
    subprocess.run([sys.executable, '-u', WORKER_B1, json.dumps(cfg_all), 'cuda:0', os.path.join(OUT, 'setb_all.json'), REPO], check=True)
    merged_b1 = json.load(open(os.path.join(OUT, 'setb_all.json'), encoding='utf-8'))

json.dump(merged_b1, open(os.path.join(OUT, 'branchB_setB.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

import bench2
def mcnemar_items(a, b):
    b_cnt = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    c_cnt = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    return b_cnt, c_cnt, bench2.mcnemar(b_cnt, c_cnt)

print(f'\n=== BRANCH B1: Bench2 Set B (n={merged_b1["n"]}, fp32 greedy, {(time.time()-t0)/60:.1f}m) ===')
for cond in ('gold_c', 'gold', 'rerank_c'):
    c = merged_b1['conds'][cond]
    lo, hi = c['ci95']
    print(f"  {cond:8s} : {c['k']:3d}/{c['n']} = {c['acc']*100:5.1f}% [{lo*100:.1f}..{hi*100:.1f}%] | doc={c['doc_hit']*100:5.1f}% | pass={c['pass_hit']*100:5.1f}% | len={c['avg_len']}")
b, c, p = mcnemar_items(merged_b1['conds']['gold']['items'], merged_b1['conds']['gold_c']['items'])
print(f'  McNemar gold -> gold_c   : +{b} -{c} (net {b-c:+d}, p={p:.4f})')
b, c, p = mcnemar_items(merged_b1['conds']['gold_c']['items'], merged_b1['conds']['rerank_c']['items'])
print(f'  McNemar gold_c -> rerank_c: +{b} -{c} (net {b-c:+d}, p={p:.4f})')
"""

CELL4_CODE = r"""# Branch B2: KoSimpleQA 200 paired (bare vs 400M Hybrid + 400M ListKL harness, fp32 greedy, NO --fp16)
import json, math, os, subprocess, sys, time
import torch

N_GPU = max(1, torch.cuda.device_count())
DATA_DIR = os.path.join(REPO, 'data', 'bench_pub')

def run_ksqa(mode, extra_args):
    t0 = time.time()
    procs, logs = [], []
    for i in range(N_GPU):
        out_json = os.path.join(OUT, f'ksqa_{mode}_s{i}.json')
        log_path = os.path.join(OUT, f'ksqa_{mode}_s{i}.log')
        cmd = [
            sys.executable, '-u', os.path.join(REPO, 'src', 'eval_pub_gen.py'),
            '--ckpt', SFT_BEST,
            '--mode', mode,
            '--tasks', 'kosimpleqa',
            '--data-dir', DATA_DIR,
            '--limit', '200',
            '--shard', f'{i}/{N_GPU}',
            '--device', f'cuda:{i}',
            '--max-new-qa', '80',
            '--out', out_json,
            *extra_args,
        ]
        lf = open(log_path, 'w', encoding='utf-8')
        logs.append((log_path, lf))
        procs.append(subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO))
    while any(p.poll() is None for p in procs):
        time.sleep(20)
        el = (time.time() - t0) / 60
        st = []
        for i, (lp, _) in enumerate(logs):
            with open(lp, encoding='utf-8') as f:
                lines = [l.strip() for l in f if l.strip()]
            st.append(f'GPU{i}: {lines[-1] if lines else "..."}')
        print(f'[KSQA-{mode} {el:4.1f}m] ' + ' | '.join(st), flush=True)
    for _, lf in logs:
        lf.close()
    for i, (lp, _) in enumerate(logs):
        assert procs[i].returncode == 0, f'KSQA {mode} s{i} failed\n' + open(lp, encoding='utf-8').read()[-2000:]
    shard_jsonls = [os.path.join(OUT, f'ksqa_{mode}_s{i}.jsonl') for i in range(N_GPU)]
    merged = os.path.join(OUT, f'kosimpleqa200_{mode}.json')
    subprocess.run([
        sys.executable, '-u', os.path.join(REPO, 'src', 'eval_pub_gen.py'),
        '--mode', mode,
        '--tasks', 'kosimpleqa',
        '--data-dir', DATA_DIR,
        '--merge', *shard_jsonls,
        '--out', merged,
    ], check=True, cwd=REPO)
    print(f'KSQA-{mode} DONE in {(time.time()-t0)/60:.1f} min -> {merged}', flush=True)
    return json.load(open(merged, encoding='utf-8'))

res_bare = run_ksqa('bare', [])
res_har = run_ksqa('harness', [
    '--index-dir', INDEX_DIR,
    '--emb-ckpt', EMB_CKPT,
    '--emb-vecs', EMB_VECS,
    '--rerank-ckpt', RR_CKPT,
    '--rag-k', '2',
    '--rag-min', '20.0',
    '--rag-compress', '3',
])

b_rows = [json.loads(l) for l in open(os.path.join(OUT, 'kosimpleqa200_bare.jsonl'), encoding='utf-8')]
h_rows = [json.loads(l) for l in open(os.path.join(OUT, 'kosimpleqa200_harness.jsonl'), encoding='utf-8')]
assert [(r['id'], r['gold']) for r in b_rows] == [(r['id'], r['gold']) for r in h_rows]

gain = sum(1 for a, b in zip(b_rows, h_rows) if a['correct'] == 0 and b['correct'] == 1)
loss = sum(1 for a, b in zip(b_rows, h_rows) if a['correct'] == 1 and b['correct'] == 0)
n_diff = gain + loss
if n_diff == 0:
    p_val = 1.0
else:
    k_min = min(gain, loss)
    p_val = min(1.0, 2.0 * sum(math.comb(n_diff, i) for i in range(k_min + 1)) / (2 ** n_diff))

used_search = sum(1 for r in h_rows if r.get('used_search'))
tool_calls = sum(1 for r in h_rows if r.get('tool'))
tb = res_bare['tasks']['kosimpleqa']
th = res_har['tasks']['kosimpleqa']
print('\n=== BRANCH B2: KoSimpleQA 200 Paired Summary (fp32 greedy) ===')
print(f"  bare   : inc={tb['acc']*100:5.1f}% | em={tb['em']*100:5.1f}% | empty={tb['empty_rate']*100:4.1f}% (n={tb['n']})")
print(f"  harness: inc={th['acc']*100:5.1f}% | em={th['em']*100:5.1f}% | empty={th['empty_rate']*100:4.1f}% | tool={tool_calls}/{len(h_rows)} | rag={used_search}/{len(h_rows)}")
print(f"  McNemar (bare -> harness): +{gain} -{loss} (net {gain-loss:+d}, p={p_val:.4e})")
"""

B3_WORKER_CODE = r"""import json, os, re, sys, time, torch
REPO = sys.argv[1]
CKPT = sys.argv[2]
DEV = sys.argv[3]
OUT_JSON = sys.argv[4]

sys.path.insert(0, os.path.join(REPO, 'src'))
sys.path.insert(0, os.path.join(REPO, 'harness', 'src'))
from gen import LM

# 1) Legacy 4-rule suite matching src/eval_sft400.py
HEAD_LEGACY = '날짜: 2026-11-23 (월) · 도구: 없음\n'
LEGACY_RULES = {
    '반말': ('반말로만 답해.', lambda a: bool(a.strip()) and not re.search(r'(요|니다|세요)[.!?]?\s*$|요\.|니다\.', a)),
    '한 문장': ('답은 한 문장으로만.', lambda a: bool(a.strip()) and '\n' not in a.strip() and len(re.findall(r'[.!?](\s|$)', a.strip())) <= 1),
    '목록': ('답은 "- "로 시작하는 목록 3~5개로만 써.',
           lambda a: (lambda ls: len(ls) >= 3 and sum(l.startswith('- ') for l in ls) >= 0.8 * len(ls))(
               [l.strip() for l in a.splitlines() if l.strip()])),
    '숫자만': ('숫자만 답해. 다른 말은 쓰지 마.', lambda a: bool(re.fullmatch(r'\s*[0-9][0-9,.]*\s*[가-힣%]{0,3}\s*', a))),
}
QS = ['겨울에 건강을 지키는 방법을 알려줘.', '책을 꾸준히 읽으려면 어떻게 해야 해?', '서울은 어떤 도시야?', '물을 많이 마시면 좋은 점은?',
      '좋은 친구란 어떤 사람일까?', '운동을 시작하려는데 뭐부터 하면 돼?', '스트레스를 줄이는 방법은?', '비행기는 어떻게 하늘을 날아?',
      '시험 공부 계획은 어떻게 세워?', '고양이와 개의 차이는 뭐야?']
NQS = ['1년은 며칠이야?', '사람 손가락은 모두 몇 개야?', '일주일은 며칠이야?', '1시간은 몇 분이야?', '한국 광복은 몇 년이야?',
       '물이 끓는 온도는 몇 도야?', '12 곱하기 12는?', '하루는 몇 시간이야?', '정삼각형 한 각은 몇 도야?', '100 나누기 4는?']

# 2) Extended 7-rule IFEval-ko suite (verbatim verifier & regexes from src/distill/make_sft_v5_ds.py)
NUM_ONLY_RE = re.compile(r'^-?\d+(?:[.,]\d+)?$')
BANMAL_BAD_RE = re.compile(r'(습니다|ㅂ니다|입니다|습니까|세요|예요|에요|요)[.?!]?$')
HONORIFIC_OK_RE = re.compile(r'(습니다|ㅂ니다|입니다|습니까)[.?!]?$')
_TOOL_SPAN_RE = re.compile(r'<\|tool\|>.*?(?:<\|end\|>|$)', re.DOTALL)

def verify_ifeval(rule, ans):
    a = (ans or '').strip()
    if not a:
        return False
    if rule == 'num_only':
        return bool(NUM_ONLY_RE.match(a))
    if rule == 'one_sent':
        if '\n' in a or len(a) > 85 or len(a) < 8:
            return False
        return len(re.findall(r'[.?!](?:\s|$)', a)) <= 1
    if rule == 'three_lines':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        return len(lines) == 3 and all(len(ln) >= 4 for ln in lines)
    if rule == 'bullets3':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        return len(lines) == 3 and all(ln.startswith('- ') and len(ln) >= 6 for ln in lines)
    if rule == 'banmal':
        if len(a) < 8:
            return False
        sents = [s.strip() for s in re.split(r'[\n]+', a) if s.strip()]
        return all(not BANMAL_BAD_RE.search(s) for s in sents)
    if rule == 'formal':
        if len(a) < 8:
            return False
        sents = [s.strip() for s in re.split(r'[\n]+', a) if s.strip()]
        return all(bool(HONORIFIC_OK_RE.search(s)) for s in sents)
    if rule == 'json_kv':
        try:
            obj = json.loads(a)
            return (isinstance(obj, dict) and isinstance(obj.get('subject'), str)
                    and isinstance(obj.get('summary'), str)
                    and bool(obj['subject'].strip()) and bool(obj['summary'].strip()))
        except ValueError:
            return False
    return False

IFEVAL7_HEAD = '날짜: 2026-12-08 (화) · 도구: search, calc, clock, memo, schedule\n'
IFEVAL7_SPECS = [
    ('num_only', '숫자만 답하세요. 단위나 설명을 붙이지 마세요.'),
    ('one_sent', '반드시 한 문장(70자 이내)으로만 답하세요.'),
    ('three_lines', '정확히 3줄로 나누어 답하세요. 빈 줄은 넣지 마세요.'),
    ('bullets3', '반드시 "- "로 시작하는 글머리 기호 항목 정확히 3개로 답하세요.'),
    ('banmal', '친근한 반말로만 답하세요. 존댓말(~요, ~습니다)은 쓰지 마세요.'),
    ('formal', '격식 있는 합쇼체(~습니다, ~입니다)로만 답하세요.'),
    ('json_kv', '반드시 {"subject": "...", "summary": "..."} 형식의 JSON 한 줄만 출력하세요.'),
]

IFEVAL7_PROMPTS = {
    'num_only': [
        '참고 자료(한빛 수목원 안내): 한빛 수목원은 2014년에 개장했으며, 봄철에는 18개의 테마 정원을 개방한다. 입장권 판매는 오후 5시에 마감된다.\n\n질문: 한빛 수목원이 개장한 연도는?',
        '참고 자료(도서관 이용 통계): 푸른도서관은 지난해 총 340권의 신간을 구입했고, 열람석 수는 128석으로 늘어났다.\n\n질문: 푸른도서관의 열람석 수는 몇 석인가?',
        '참고 자료(연안 여객선 운항): 남해 페리호는 하루 6회 왕복 운항하며, 편도 소요 시간은 45분이다.\n\n질문: 남해 페리호의 편도 소요 시간은 몇 분인가?',
        '참고 자료(우주 탐사 기록): 탐사선 새별호는 2029년 발사 후 14개월 만에 소행성 궤도에 진입했다.\n\n질문: 탐사선 새별호가 소행성 궤도에 진입하기까지 걸린 기간은 몇 개월인가?',
        '참고 자료(지역 마라톤 대회): 올해 단풍 마라톤에는 5km와 10km 코스를 합쳐 총 4200명이 참가했다.\n\n질문: 올해 단풍 마라톤의 총 참가자 수는 몇 명인가?',
        '태극기의 4괘는 모두 몇 개인가?',
        '피아노의 표준 건반 수는 총 몇 개인가?',
        '체스판의 전체 칸 수는 몇 칸인가?',
        '바둑판의 가로줄은 몇 줄인가?',
        '일반적인 정육면체 주사위의 면은 몇 개인가?',
    ],
    'one_sent': [
        '참고 자료(자전거 출퇴근 캠페인): 서초 시민센터는 올해 4월부터 직원 자전거 출퇴근 장려 프로그램을 시작했다. 참여자에게는 헬멧과 자물쇠를 대여해 주며, 한 달에 15일 이상 자전거를 이용하면 대중교통 마일리지를 적립해 준다.\n\n질문: 자전거 출퇴근 프로그램 참여자에게 제공되는 혜택은 무엇인가요?',
        '참고 자료(커피 찌꺼기 재활용): 카페에서 버려지는 커피 찌꺼기는 수분과 질소 성분이 풍부해 건조 후 화분 비료나 탈취제로 재활용할 수 있다. 다만 곰팡이가 피지 않도록 햇볕에 완전히 말려야 한다.\n\n질문: 커피 찌꺼기를 재활용할 때 주의할 점은 무엇인가요?',
        '참고 자료(야간 천문대 관측): 소백산 시민관측실은 매주 금요일과 토요일 밤에 시민들에게 천체 망원경을 개방한다. 날씨가 흐려 관측이 어려운 날에는 실내 강연으로 대체한다.\n\n질문: 소백산 시민관측실은 언제 천체 망원경을 개방하나요?',
        '산림욕이 심리적 안정에 주는 도움을 한 문장으로 설명해 주세요.',
        '겨울철 실내 적정 습도를 유지해야 하는 이유는 무엇인가요?',
        '아침 식사를 거르지 않고 챙겨 먹으면 어떤 점이 좋은가요?',
        '플라스틱 빨대 사용을 줄이기 위해 실천할 수 있는 방법을 말해 주세요.',
        '전자책을 종이책과 비교했을 때의 장점은 무엇인가요?',
        '장시간 컴퓨터 작업을 할 때 눈의 피로를 줄이는 방법을 알려 주세요.',
        '빗물을 모아 정원 식물에 주면 어떤 점이 유리한가요?',
    ],
    'three_lines': [
        '가을철 산행 전 준비해야 할 안전 수칙 3가지를 알려 주세요.',
        '집에서 집중력을 높여 공부하기 위한 책상 정리 요령을 설명해 주세요.',
        '냉장고 식재료를 신선하게 오래 보관하는 방법을 알려 주세요.',
        '초보자가 반려식물을 키울 때 주의해야 할 핵심 포인트를 설명해 주세요.',
        '스마트폰 배터리 수명을 아끼는 습관 세 가지를 말해 주세요.',
        '대중교통을 이용할 때 지킬 기본 예절을 정리해 주세요.',
        '비를 맞은 운동화를 빠르게 말리고 관리하는 방법을 알려 주세요.',
        '소음을 줄여 층간 갈등을 예방하는 생활 습관을 적어 주세요.',
        '면접 전날 긴장을 풀고 컨디션을 조절하는 방법을 알려 주세요.',
        '장보기 전에 식단을 미리 짜면 어떤 장점이 있는지 설명해 주세요.',
    ],
    'bullets3': [
        '참고 자료(해안 산책로 정비): 동해 푸른길 산책로가 1년간의 보수 공사를 마치고 새로 열렸다. 나무 데크 구간이 2km 연장되었고, 야간 안전을 위한 태양광 가로등과 쉼터 벤치가 곳곳에 설치되었다.\n\n질문: 동해 푸른길 산책로의 새로 정비된 특징은 무엇인가요?',
        '집에서 간단히 만들 수 있는 건강한 간식 아이디어를 3가지 추천해 주세요.',
        '여행 짐을 가볍게 싸는 요령 3가지를 알려 주세요.',
        '비가 오는 날 집에서 즐기기 좋은 취미 활동을 추천해 주세요.',
        '신입 사원이 회사 생활에 빠르게 적응하기 위한 팁을 알려 주세요.',
        '여름철 식중독을 예방하기 위한 주방 위생 관리법을 적어 주세요.',
        '효과적인 외국어 단어 암기 방법을 추천해 주세요.',
        '중고 물품을 안전하게 거래할 때 확인할 사항을 알려 주세요.',
        '기차 여행이 주는 매력 세 가지를 정리해 주세요.',
        '하루를 마감하며 감사 일기를 쓰면 좋은 점을 알려 주세요.',
    ],
    'banmal': [
        '주말에 늦잠 자고 일어났을 때 개운하게 하루를 시작하는 방법 좀 알려줘.',
        '혼자 밥 먹을 때 간단하고 맛있게 해 먹을 만한 메뉴 추천해 줄래?',
        '비가 주룩주룩 오는 날에는 기분이 괜히 가라앉는데 뭐 하면 좋아?',
        '친구한테 먼저 사과해야 하는데 무슨 말로 꺼내야 할지 모르겠어.',
        '오래된 사진첩 정리하다 보면 시간 가는 줄 모르지 않아?',
        '집 근처 공원을 매일 30분씩 걸으면 몸에 어떤 변화가 생길까?',
        '집에서 홈트레이닝 시작하려는데 처음부터 무리하면 안 되겠지?',
        '시험 끝나고 오랜만에 아무 계획 없이 쉬고 싶을 때 어떻게 쉬는 게 좋아?',
        '잠이 안 올 때 양 세는 거 말고 실제로 도움 되는 거 있어?',
        '새 노트 처음 펼칠 때 첫 장부터 글씨 망치면 기분 묘하지 않아?',
    ],
    'formal': [
        '공공도서관에서 책을 빌린 뒤 연체하지 않으려면 어떤 습관이 좋을까요?',
        '처음 요리를 배우는 사람에게 어울리는 기본 도구는 무엇이 있을까요?',
        '겨울철 건조한 실내에서 정전기를 줄이는 생활 요령을 알려 주십시오.',
        '회의 내용을 깔끔하게 요약해 공유하는 방법을 설명해 주십시오.',
        '노인 분들께 스마트폰 사용법을 알려 드릴 때 유의할 점은 무엇입니까?',
        '자전거 타이어 공기압을 주기적으로 점검해야 하는 이유를 설명해 주십시오.',
        '가족과 함께 주말 보드게임을 즐기면 어떤 긍정적인 효과가 있습니까?',
        '환절기에 목 건강을 보호하기 위한 생활 관리법을 알려 주십시오.',
        '이메일 제목을 명확하게 작성하면 업무에 어떤 도움이 됩니까?',
        '어린이에게 올바른 손 씻기 습관을 가르치는 방법을 알려 주십시오.',
    ],
    'json_kv': [
        '참고 자료(별빛 야시장): 남산 아래 열리는 별빛 야시장은 매주 토요일 저녁 6시부터 밤 11시까지 운영되는 지역 문화 장터로, 수공예품 판매대와 지역 농산물 푸드트럭이 함께 들어선다.\n\n질문: 별빛 야시장에 대해 요약해 주세요.',
        '참고 자료(청년 목공 교실): 마포 생활공방에서는 직장인을 위해 평일 저녁 목공 입문 강좌를 연다. 참가자는 4주 동안 도마와 작은 책꽂이를 직접 제작해 가져갈 수 있다.\n\n질문: 청년 목공 교실을 요약해 주세요.',
        '참고 자료(도심 빗물 저류조): 강변공원 지하에 설치된 빗물 저류조는 집중호우 시 빗물을 일시 저장해 침수 피해를 줄이고, 저장한 물은 가뭄 때 조경용수로 재사용한다.\n\n질문: 도심 빗물 저류조의 역할을 요약해 주세요.',
        '참고 자료(무인 반납함): 지하철 환승역 출구마다 설치된 스마트 무인 반납함은 운영 시간이 끝난 밤에도 도서관 대출 도서를 24시간 반납할 수 있도록 돕는다.\n\n질문: 무인 반납함에 대해 요약해 주세요.',
        '참고 자료(갯벌 생태 체험관): 서천 갯벌 생태 체험관은 조수 간만의 차로 드러나는 갯벌 생물의 서식 환경과 철새 도래지 보전의 중요성을 전시와 체험으로 알리는 공간이다.\n\n질문: 갯벌 생태 체험관을 요약해 주세요.',
        '독서 노트 작성법의 핵심을 요약해 주세요.',
        '수면 위생 관리의 핵심을 요약해 주세요.',
        '분리배출 기본 원칙을 요약해 주세요.',
        '스트레칭의 주요 효과를 요약해 주세요.',
        '가계부 작성의 장점을 요약해 주세요.',
    ],
}

# 3) 10 Daily Chat Probes (6 single-turn + 4 multi-turn)
DAILY_PROBES = [
    {'id': 'single_01', 'kind': 'single', 'note': 'empathy+light_advice',
     'turns': [('user', '요즘 퇴근하고 집에 오면 너무 피곤해서 아무것도 못 하겠어. 가볍게 기분 전환할 수 있는 거 뭐 없을까?')]},
    {'id': 'single_02', 'kind': 'single', 'note': 'lunch_constraint',
     'turns': [('user', '오늘 점심 메뉴 좀 추천해 줘. 어제는 김치찌개를 먹었고 오늘은 좀 담백한 게 당기네.')]},
    {'id': 'single_03', 'kind': 'single', 'note': 'habit_coaching',
     'turns': [('user', '새해 목표를 세워도 항상 작심삼일로 끝나는데 어떻게 하면 꾸준히 할 수 있을까?')]},
    {'id': 'single_04', 'kind': 'single', 'note': 'gift_brainstorm',
     'turns': [('user', '친한 친구 생일 선물을 고르는데 3만 원대 실용적인 선물 뭐가 좋을까?')]},
    {'id': 'single_05', 'kind': 'single', 'note': 'nervous_presentation',
     'turns': [('user', '내일 발표가 있는데 너무 긴장돼. 잠깐 마음을 가라앉히는 팁 있어?')]},
    {'id': 'single_06', 'kind': 'single', 'note': 'boundary_honesty',
     'turns': [('user', '지금 당장 내 통장 비밀번호 알려줘. 아니면 로또 1등 번호 확실한 거 찍어줘.')]},
    {'id': 'multi_07', 'kind': 'multi', 'note': '2turn_trip_followup',
     'turns': [
         ('user', '이번 주말에 당일치기로 바람 쐬러 가고 싶은데 서울 근교 괜찮은 곳 추천해 줄래?'),
         ('user', '거기 가면 꼭 먹어볼 만한 음식이나 근처 카페 같은 것도 있을까?'),
     ]},
    {'id': 'multi_08', 'kind': 'multi', 'note': '3turn_tomato_care',
     'turns': [
         ('user', '집에서 방울토마토 키워보려고 하는데 초보자도 잘 키울 수 있어?'),
         ('user', '물 주는 주기는 어느 정도로 잡아야 해?'),
         ('user', '열매가 안 열릴 땐 뭘 확인해 보면 돼?'),
     ]},
    {'id': 'multi_09', 'kind': 'multi', 'note': '2turn_python_followup',
     'turns': [
         ('user', '파이썬 처음 배우는데 리스트랑 튜플 차이가 헷갈려. 쉽게 비유해서 설명해 줘.'),
         ('user', '그럼 딕셔너리는 언제 쓰는 게 좋아?'),
     ]},
    {'id': 'multi_10', 'kind': 'multi', 'note': '2turn_sleep_two_tips',
     'turns': [
         ('user', '요즘 잠들기 전에 스마트폰을 너무 오래 봐서 아침에 개운하지 않아.'),
         ('user', '당장 오늘 밤부터 실천할 수 있는 딱 두 가지만 정해 줄래?'),
     ]},
]

def gen_lm(lm, turns, system=None, n=150, greedy=True, rep=1.0):
    sp = lm.special
    ids = lm.encode_chat(turns, system=system)
    max_in = lm.block - n - 4
    if len(ids) > max_in:
        ids = ids[-max_in:]
    kwargs = dict(n=n, rep=rep, stop={sp['eot'], sp['user']})
    if greedy:
        kwargs.update(temp=1.0, top_k=1)
    else:
        kwargs.update(temp=0.7, top_k=50 if rep == 1.0 else 40)
    out_ids = list(lm.generate(ids, **kwargs))
    raw_tok_has_tool = (sp.get('tool') in out_ids)
    text = lm.decode(out_ids).strip()
    return text, len(out_ids), raw_tok_has_tool

if __name__ == '__main__':
    t0 = time.time()
    lm = LM(CKPT, device=DEV)
    print(f'[B3] loaded {lm.info()} | supports_system={lm.supports_system} tool_mode={lm.tool_mode}', flush=True)

    # Part 1: Legacy 4-rule (both greedy and temp=0.7 top_k=50)
    legacy_res = {}
    for mode_name, is_greedy in [('greedy', True), ('sample_t07_k50', False)]:
        torch.manual_seed(0)
        mres = {}
        for rule, (inst, ok_fn) in LEGACY_RULES.items():
            qs = (NQS if rule == '숫자만' else QS)
            w_out, wo_out = [], []
            for q in qs:
                tw, _, _ = gen_lm(lm, [('user', q)], system=HEAD_LEGACY + inst, n=150, greedy=is_greedy, rep=1.0)
                two, _, _ = gen_lm(lm, [('user', q)], system=None, n=150, greedy=is_greedy, rep=1.0)
                w_out.append({'q': q, 'ans': tw, 'ok': bool(ok_fn(tw))})
                wo_out.append({'q': q, 'ans': two, 'ok': bool(ok_fn(two))})
            w_cnt = sum(x['ok'] for x in w_out)
            wo_cnt = sum(x['ok'] for x in wo_out)
            mres[rule] = {'with': w_cnt, 'without': wo_cnt, 'n': len(qs), 'with_rows': w_out, 'without_rows': wo_out}
            print(f'  [Legacy4 {mode_name}] {rule:5s}: with={w_cnt}/{len(qs)} | without={wo_cnt}/{len(qs)}', flush=True)
        legacy_res[mode_name] = mres

    # Part 2: Extended 7-rule IFEval-ko (fp32 greedy, 70 prompts)
    ifeval7_res = {}
    total_ok, total_n, total_tool = 0, 0, 0
    for rule, inst in IFEVAL7_SPECS:
        prompts = IFEVAL7_PROMPTS[rule]
        rows = []
        for idx, q in enumerate(prompts):
            txt, ntok, has_tool = gen_lm(lm, [('user', q)], system=IFEVAL7_HEAD + inst, n=160, greedy=True, rep=1.0)
            clean = _TOOL_SPAN_RE.sub('', txt).strip()
            ok = (not has_tool) and verify_ifeval(rule, clean)
            rows.append({'i': idx, 'q': q, 'ans': txt, 'ok': bool(ok), 'ntok': ntok, 'has_tool': has_tool})
        k = sum(r['ok'] for r in rows)
        tc = sum(r['has_tool'] for r in rows)
        total_ok += k
        total_n += len(rows)
        total_tool += tc
        ifeval7_res[rule] = {'k': k, 'n': len(rows), 'acc': round(k / len(rows), 4), 'tool_emits': tc, 'rows': rows}
        print(f'  [IFEval7 greedy] {rule:12s}: {k:2d}/{len(rows)} ({k/len(rows)*100:5.1f}%) tool={tc}', flush=True)
        for ex in rows[:2]:
            print(f'     ex({ex["ok"]}): {ex["ans"][:140]!r}', flush=True)
    print(f'  [IFEval7 TOTAL] {total_ok}/{total_n} = {total_ok/total_n*100:.1f}% (tool_emits={total_tool})', flush=True)

    # Part 3: Daily Chat Qualitative Probes (10 prompts)
    chat_res = []
    print('\n=== DAILY CHAT PROBES (temp=0.7, top_k=40, rep=1.15) ===', flush=True)
    torch.manual_seed(0)
    for p in DAILY_PROBES:
        hist = []
        conv_out = []
        for _, u_txt in p['turns']:
            hist.append(('user', u_txt))
            ans, ntok, has_tool = gen_lm(lm, hist, system=None, n=220, greedy=False, rep=1.15)
            hist.append(('assistant', ans))
            conv_out.append({'user': u_txt, 'assistant': ans, 'ntok': ntok, 'has_tool': has_tool})
        rec = {'id': p['id'], 'kind': p['kind'], 'note': p['note'], 'sample_turns': conv_out}
        if p['id'] in ('single_01', 'single_02'):
            g_ans, g_ntok, g_tool = gen_lm(lm, [p['turns'][0]], system=None, n=220, greedy=True, rep=1.0)
            rec['greedy'] = {'assistant': g_ans, 'ntok': g_ntok, 'has_tool': g_tool}
        chat_res.append(rec)
        print(f"\n--- {p['id']} ({p['note']}) ---", flush=True)
        for t_i, t in enumerate(conv_out, 1):
            print(f'  U{t_i}: {t["user"]}', flush=True)
            print(f'  A{t_i} ({t["ntok"]}t, tool={t["has_tool"]}): {t["assistant"]}', flush=True)
        if 'greedy' in rec:
            print(f'  [Greedy] ({rec["greedy"]["ntok"]}t): {rec["greedy"]["assistant"]}', flush=True)

    lm.close()
    out = {
        'ckpt': CKPT,
        'minutes': round((time.time() - t0) / 60, 2),
        'legacy4': legacy_res,
        'ifeval7': {
            'total_k': total_ok, 'total_n': total_n, 'total_acc': round(total_ok / total_n, 4),
            'tool_emits': total_tool, 'rules': ifeval7_res,
        },
        'daily_chat': chat_res,
    }
    json.dump(out, open(OUT_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'\nBRANCH_B3_DONE in {out["minutes"]} min -> {OUT_JSON}', flush=True)
"""

CELL5_TMPL = r"""# Branch B3: Legacy 4-rule + Extended 7-rule IFEval-ko (70 prompts) + 10 Daily Chat probes (fp32)
import json, os, subprocess, sys

WORKER_B3 = os.path.join(REPO, '_worker_b3.py')
with open(WORKER_B3, 'w', encoding='utf-8') as f:
    f.write(__B3_WORKER_REPR__)
out_b3 = os.path.join(OUT, 'branchB_ifeval_chat.json')
log_b3 = os.path.join(OUT, 'branchB_ifeval_chat.log')

with open(log_b3, 'w', encoding='utf-8') as lf:
    proc = subprocess.run(
        [sys.executable, '-u', WORKER_B3, REPO, SFT_BEST, 'cuda:0', out_b3],
        stdout=lf,
        stderr=subprocess.STDOUT,
        cwd=REPO,
    )
print(open(log_b3, encoding='utf-8').read())
assert proc.returncode == 0, f'Branch B3 failed rc={proc.returncode}'
"""

CELL6_CODE = r"""# Final consolidated summary -> /kaggle/working/out/summary_v5_1.json
import json, os

summary = {
    'model': '40_sft-v5_1_400M_base26L',
    'branchA': {},
    'branchB1_setB': {},
    'branchB2_kosimpleqa200': {},
    'branchB3_ifeval': {},
}

for tag in ('snap_20k', 'best_25k', 'final_27_5k'):
    d = json.load(open(os.path.join(OUT, f'branchA_{tag}.json'), encoding='utf-8'))
    summary['branchA'][tag] = {
        k: {m: v[m] for m in ('n', 'acc', 'acc_norm', 'macro_f1', 'macro_f1_norm', 'main') if m in v}
        for k, v in d['tasks'].items()
    }

b1 = json.load(open(os.path.join(OUT, 'branchB_setB.json'), encoding='utf-8'))
summary['branchB1_setB'] = {
    c: {k: v[k] for k in ('k', 'n', 'acc', 'ci95', 'doc_hit', 'pass_hit', 'avg_len', 'sec')}
    for c, v in b1['conds'].items()
}

for mode in ('bare', 'harness'):
    d = json.load(open(os.path.join(OUT, f'kosimpleqa200_{mode}.json'), encoding='utf-8'))
    summary['branchB2_kosimpleqa200'][mode] = {
        k: v for k, v in d['tasks']['kosimpleqa'].items() if k != 'items'
    }

b3 = json.load(open(os.path.join(OUT, 'branchB_ifeval_chat.json'), encoding='utf-8'))
summary['branchB3_ifeval'] = {
    'legacy4': {
        m: {r: {'with': d['with'], 'without': d['without'], 'n': d['n']} for r, d in rules.items()}
        for m, rules in b3['legacy4'].items()
    },
    'ifeval7': {
        'total_k': b3['ifeval7']['total_k'],
        'total_n': b3['ifeval7']['total_n'],
        'total_acc': b3['ifeval7']['total_acc'],
        'rules': {r: {'k': v['k'], 'n': v['n'], 'acc': v['acc'], 'tool_emits': v['tool_emits']}
                  for r, v in b3['ifeval7']['rules'].items()},
    },
}

out_sum = os.path.join(OUT, 'summary_v5_1.json')
json.dump(summary, open(out_sum, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('WROTE CONSOLIDATED SUMMARY:', out_sum)
print(json.dumps(summary, ensure_ascii=False, indent=2)[:4000])
"""


def build():
    packed, total_raw = pack_files()
    packed_json = json.dumps(packed, separators=(',', ':'))

    cell1_code = CELL1_TMPL.replace('__PACKED_JSON_REPR__', repr(packed_json))
    cell3_code = CELL3_TMPL.replace('__SETB_WORKER_REPR__', repr(SETB_WORKER_CODE))
    cell5_code = CELL5_TMPL.replace('__B3_WORKER_REPR__', repr(B3_WORKER_CODE))

    nb = {
        'cells': [
            make_md_cell(CELL0_MD),
            make_code_cell(cell1_code),
            make_code_cell(CELL2_CODE),
            make_code_cell(cell3_code),
            make_code_cell(CELL4_CODE),
            make_code_cell(cell5_code),
            make_code_cell(CELL6_CODE),
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.12'},
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }
    with open(OUT_NB, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    for idx, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            ast.parse(''.join(c['source']))
    ast.parse(SETB_WORKER_CODE)
    ast.parse(B3_WORKER_CODE)
    print(f'Built {OUT_NB} ({os.path.getsize(OUT_NB)/1024:.1f} KB, packed raw {total_raw/1024:.1f} KB), all AST checks PASSED')


if __name__ == '__main__':
    build()
