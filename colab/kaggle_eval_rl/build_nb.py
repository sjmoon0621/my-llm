"""Build unified Kaggle T4x2 fp32 benchmark notebook for Stage 1 GRPO & Stage 2 RLAIF (R1/R2/R3).

Generates colab/kaggle_eval_rl/eval-rl-400m.ipynb with SHA256-packed current
code/eval assets and verifies AST + Hangul formal/banmal verifier sanity locally.
Does NOT upload or push anything to Kaggle.
"""
import ast
import base64
import hashlib
import importlib.util
import json
import os
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_NB = os.path.join(os.path.dirname(__file__), 'eval-rl-400m.ipynb')

_V51_PATH = os.path.join(ROOT, 'colab', 'kaggle_eval_v5_1', 'build_nb.py')
_SPEC = importlib.util.spec_from_file_location('kaggle_eval_v5_1_build', _V51_PATH)
_V51 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_V51)

make_code_cell = _V51.make_code_cell
make_md_cell = _V51.make_md_cell
SETB_WORKER_CODE = _V51.SETB_WORKER_CODE

PACK_FILES = list(_V51.PACK_FILES) + [
    'src/rl/verifiers.py',
    'runs/40_sft-v5_1_400M_base26L/eval/summary_v5_1.json',
]


def build_b3_worker():
    code = _V51.B3_WORKER_CODE
    old_imp = "sys.path.insert(0, os.path.join(REPO, 'src'))"
    new_imp = old_imp + "\nsys.path.insert(0, os.path.join(REPO, 'src', 'rl'))\nfrom verifiers import ends_hapsyo, ends_polite"
    assert old_imp in code
    code = code.replace(old_imp, new_imp, 1)

    old_ban = 'return all(not BANMAL_BAD_RE.search(s) for s in sents)'
    old_frm = 'return all(bool(HONORIFIC_OK_RE.search(s)) for s in sents)'
    assert old_ban in code and old_frm in code
    code = code.replace(old_ban, 'return all(not ends_polite(s) for s in sents)', 1)
    code = code.replace(old_frm, 'return all(bool(ends_hapsyo(s)) for s in sents)', 1)
    assert 'ends_hapsyo(s)' in code and 'ends_polite(s)' in code
    return code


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


CELL0_MD = r"""# 400M Stage 1 GRPO & Stage 2 RLAIF (R1/R2/R3) Unified Benchmark (T4×2, fp32)

- **Branch A (`eval_bench.py`, fp32, lm-eval 0-shot):** `grpo` · `r1` · `r2` · `r3` across 10 tasks (KoBEST BoolQ/COPA/HellaSwag/SentiNeg + ARC-Easy + HAERAE 5-core)
- **Branch B3 (`IFEval-ko` + `Daily Chat`, fp32):** Legacy 4-rule + Extended 7-rule IFEval-ko (70 prompts, fixed Hangul `ends_hapsyo`/`ends_polite` checker) + 10 Daily Chat probes across `grpo`, `r1`, `r2`, `r3`
- **Branch B1 (`Bench2 Set B 215` RAG, fp32 greedy, KV-cache):** `gold_c` · `gold` · E2E `rerank_c` (`400M Hybrid + 400M ListKL`) on **`grpo`**, **`r2`**, **`r3`** (2-GPU queue)
- **Branch B2 (`KoSimpleQA 200` paired, fp32 greedy):** `bare` vs `harness` on **`grpo`**, **`r2`**, **`r3`** (2-GPU queue) + McNemar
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

CKPTS = {
    tag: find_file('rl-400m-v5-1-ckpts', fn)
    for tag, fn in [('grpo', 'grpo_best.pt'), ('r1', 'r1_best.pt'), ('r2', 'r2_best.pt'), ('r3', 'r3_best.pt')]
}
EMB_CKPT = find_file('embed-400m-pilot', 'best.pt')
EMB_VECS = os.path.dirname(find_file('embed-400m-encode', 'vecs.npy'))
RR_CKPT  = find_file('rerank-400m', 'best.pt')

for label, p in [*CKPTS.items(), ('EMB_CKPT', EMB_CKPT), ('RR_CKPT', RR_CKPT)]:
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
sys.path.insert(0, os.path.join(REPO, 'src', 'rl'))
sys.path.insert(0, os.path.join(REPO, 'harness', 'src'))
import retrieve
assert retrieve.RERANK_N_DOCS == 5 and retrieve.RERANK_PER_DOC == 3 and retrieve.RERANK_RRF_WEIGHT == 3.0, (
    retrieve.RERANK_N_DOCS, retrieve.RERANK_PER_DOC, retrieve.RERANK_RRF_WEIGHT
)
print('Verified retrieve 400M ListKL defaults: nd=5, pd=3, w=3.0')
"""

CELL2_CODE = r"""# Branch A: 0-shot Log-Likelihood (fp32, lm-eval format, NO --fp16) across grpo, r1, r2, r3
import json, os, subprocess, sys, time
import torch

TASKS_A = ','.join([
    'kobest_boolq', 'kobest_copa', 'kobest_hellaswag', 'kobest_sentineg',
    'arc_easy',
    'haerae_general_knowledge', 'haerae_history', 'haerae_loan_words',
    'haerae_rare_words', 'haerae_standard_nomenclature',
])
N_GPU = max(1, torch.cuda.device_count())
TAGS_ALL = ['grpo', 'r1', 'r2', 'r3']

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
jobs = [(tag, CKPTS[tag]) for tag in TAGS_ALL]

if N_GPU >= 2:
    running = [run_eval_bench(*jobs[0], 'cuda:0'), run_eval_bench(*jobs[1], 'cuda:1')]
    remaining = list(jobs[2:])
    while running:
        time.sleep(20)
        el = (time.time() - t0) / 60
        still, status = [], []
        for tag, dev, p, lf, lp, oj in running:
            rc = p.poll()
            with open(lp, encoding='utf-8') as f:
                lines = [l.strip() for l in f if l.strip()]
            status.append(f'{tag}({dev}): {lines[-1] if lines else "(starting)"}')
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

def summarize_tasks(ts):
    hc, hn = 0, 0
    for k, v in ts.items():
        if k.startswith('haerae_'):
            hc += int(round(v['acc'] * v['n']))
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

v51 = json.load(open(os.path.join(REPO, 'runs/40_sft-v5_1_400M_base26L/eval/summary_v5_1.json'), encoding='utf-8'))
resA = {tag: json.load(open(os.path.join(OUT, f'branchA_{tag}.json'), encoding='utf-8')) for tag in TAGS_ALL}

print('\n=== BRANCH A SUMMARY (fp32, lm-eval 0-shot) ===')
hdr = f"{'model':10s} | {'BoolQ(F1)':13s} | {'COPA(F1)':13s} | {'KoHS(F1)':13s} | {'SentiNeg(F1)':13s} | {'ARC-E':6s} | {'HAERAE5':7s} | {'KB3':6s}"
print(hdr)
print('-' * len(hdr))
rows_a = [('sft_v5.1', v51['branchA']['best_25k'])] + [(t, resA[t]['tasks']) for t in TAGS_ALL]
for tag, ts in rows_a:
    s = summarize_tasks(ts)
    print(f"{tag:10s} | {s['boolq_acc']*100:5.1f}%({s['boolq_f1']:.3f}) | "
          f"{s['copa_acc']*100:5.1f}%({s['copa_f1']:.3f}) | "
          f"{s['hs_norm']*100:5.1f}%({s['hs_f1']:.3f}) | "
          f"{s['sent_acc']*100:5.1f}%({s['sent_f1']:.3f}) | "
          f"{s['arc_norm']*100:5.1f}% | {s['haerae5_acc']*100:6.1f}% | {s['kb3_avg']*100:5.1f}%")
"""

CELL3_TMPL = r"""# Branch B3: Legacy 4-rule + Extended 7-rule IFEval-ko (70 prompts, fixed Hangul formal/banmal) + 10 Daily Chat across grpo, r1, r2, r3
import json, os, subprocess, sys, time
import torch

WORKER_B3 = os.path.join(REPO, '_worker_b3.py')
with open(WORKER_B3, 'w', encoding='utf-8') as f:
    f.write(__B3_WORKER_REPR__)

N_GPU = max(1, torch.cuda.device_count())
TAGS_ALL = ['grpo', 'r1', 'r2', 'r3']

def run_b3(tag, ckpt_path, dev):
    out_j = os.path.join(OUT, f'branchB_ifeval_chat_{tag}.json')
    log_p = os.path.join(OUT, f'branchB_ifeval_chat_{tag}.log')
    lf = open(log_p, 'w', encoding='utf-8')
    p = subprocess.Popen([sys.executable, '-u', WORKER_B3, REPO, ckpt_path, dev, out_j],
                         stdout=lf, stderr=subprocess.STDOUT, cwd=REPO)
    return tag, dev, p, lf, log_p, out_j

t0 = time.time()
jobs = [(t, CKPTS[t]) for t in TAGS_ALL]
if N_GPU >= 2:
    running = [run_b3(*jobs[0], 'cuda:0'), run_b3(*jobs[1], 'cuda:1')]
    remaining = list(jobs[2:])
    while running:
        time.sleep(20)
        el = (time.time() - t0) / 60
        still, st = [], []
        for tag, dev, p, lf, lp, oj in running:
            rc = p.poll()
            with open(lp, encoding='utf-8') as f:
                lines = [l.strip() for l in f if l.strip()]
            st.append(f'{tag}({dev}): {lines[-1] if lines else "..."}')
            if rc is not None:
                lf.close()
                assert rc == 0, f'B3 {tag} failed rc={rc}\n' + open(lp, encoding='utf-8').read()[-2000:]
                if remaining:
                    nt, nc = remaining.pop(0)
                    still.append(run_b3(nt, nc, dev))
            else:
                still.append((tag, dev, p, lf, lp, oj))
        print(f'[BranchB3 {el:4.1f}m] ' + ' | '.join(st), flush=True)
        running = still
else:
    for tag, ck in jobs:
        _, _, p, lf, lp, _ = run_b3(tag, ck, 'cuda:0')
        rc = p.wait()
        lf.close()
        assert rc == 0, open(lp, encoding='utf-8').read()[-2000:]

print(f'\n=== BRANCH B3 IFEval-7 SUMMARY ({(time.time()-t0)/60:.1f}m, ends_hapsyo/ends_polite fixed) ===')
rules = ['num_only', 'one_sent', 'three_lines', 'bullets3', 'banmal', 'formal', 'json_kv']
hdr = f"{'model':8s} | {'TOTAL':9s} | " + ' | '.join(f'{r[:7]:7s}' for r in rules)
print(hdr)
print('-' * len(hdr))
for tag in TAGS_ALL:
    b3 = json.load(open(os.path.join(OUT, f'branchB_ifeval_chat_{tag}.json'), encoding='utf-8'))['ifeval7']
    cols = ' | '.join(f"{b3['rules'][r]['k']:2d}/{b3['rules'][r]['n']:2d}  " for r in rules)
    print(f"{tag:8s} | {b3['total_k']:2d}/{b3['total_n']:2d}({b3['total_acc']*100:4.1f}%) | {cols}")
"""

CELL4_TMPL = r"""# Branch B1: Bench2 Set B 215 RAG (fp32 greedy, n_ans=160) on GRPO, RLAIF R2, RLAIF R3 (2-GPU queue)
import json, os, subprocess, sys, time
import torch

WORKER_B1 = os.path.join(REPO, '_worker_setb.py')
with open(WORKER_B1, 'w', encoding='utf-8') as f:
    f.write(__SETB_WORKER_REPR__)

t0 = time.time()
N_GPU = max(1, torch.cuda.device_count())
BASE_CFG = {
    'index_dir': INDEX_DIR,
    'emb_ckpt': EMB_CKPT,
    'emb_vecs': EMB_VECS,
    'rerank_ckpt': RR_CKPT,
    'conds': ['gold_c', 'gold', 'rerank_c'],
}
TARGETS_B1 = [('grpo', CKPTS['grpo']), ('r2', CKPTS['r2']), ('r3', CKPTS['r3'])]

def spawn_b1(tag, ckpt, dev):
    cfg = dict(BASE_CFG, sft_ckpt=ckpt)
    lp = os.path.join(OUT, f'setb_{tag}.log')
    oj = os.path.join(OUT, f'branchB_setB_{tag}.json')
    lf = open(lp, 'w', encoding='utf-8')
    p = subprocess.Popen([sys.executable, '-u', WORKER_B1, json.dumps(cfg), dev, oj, REPO],
                         stdout=lf, stderr=subprocess.STDOUT)
    return tag, dev, p, lf, lp, oj

if N_GPU >= 2:
    running = [spawn_b1(*TARGETS_B1[0], 'cuda:0'), spawn_b1(*TARGETS_B1[1], 'cuda:1')]
    remaining = list(TARGETS_B1[2:])
    while running:
        time.sleep(30)
        el = (time.time() - t0) / 60
        still, st = [], []
        for tag, dev, p, lf, lp, oj in running:
            rc = p.poll()
            lines = [l.strip() for l in open(lp, encoding='utf-8') if l.strip()]
            st.append(f'{tag}({dev}): {lines[-1] if lines else "..."}')
            if rc is not None:
                lf.close()
                assert rc == 0, f'SetB {tag} failed\n' + open(lp, encoding='utf-8').read()[-2000:]
                if remaining:
                    nt, nc = remaining.pop(0)
                    still.append(spawn_b1(nt, nc, dev))
            else:
                still.append((tag, dev, p, lf, lp, oj))
        print(f'[SetB {el:4.1f}m] ' + ' | '.join(st), flush=True)
        running = still
else:
    for tag, ckpt in TARGETS_B1:
        _, _, p, lf, lp, _ = spawn_b1(tag, ckpt, 'cuda:0')
        rc = p.wait()
        lf.close()
        assert rc == 0, open(lp, encoding='utf-8').read()[-2000:]

print(f'\n=== BRANCH B1: Bench2 Set B (n=215, fp32 greedy, {(time.time()-t0)/60:.1f}m) ===')
for tag, _ in TARGETS_B1:
    d = json.load(open(os.path.join(OUT, f'branchB_setB_{tag}.json'), encoding='utf-8'))
    print(f'[{tag}]')
    for cond in ('gold_c', 'gold', 'rerank_c'):
        c = d['conds'][cond]
        lo, hi = c['ci95']
        print(f"  {cond:8s} : {c['k']:3d}/{c['n']} = {c['acc']*100:5.1f}% [{lo*100:.1f}..{hi*100:.1f}%] | doc={c['doc_hit']*100:5.1f}% | pass={c['pass_hit']*100:5.1f}% | len={c['avg_len']}")
"""

CELL5_CODE = r"""# Branch B2: KoSimpleQA 200 paired (bare vs harness, fp32 greedy, NO --fp16) on GRPO, RLAIF R2, RLAIF R3
import json, math, os, subprocess, sys, time
import torch

N_GPU = max(1, torch.cuda.device_count())
DATA_DIR = os.path.join(REPO, 'data', 'bench_pub')
TARGETS_B2 = [('grpo', CKPTS['grpo']), ('r2', CKPTS['r2']), ('r3', CKPTS['r3'])]

def run_ksqa_pair(mode, extra_args):
    t0 = time.time()
    def spawn_ksqa(tag, ckpt, dev):
        oj = os.path.join(OUT, f'kosimpleqa200_{tag}_{mode}.json')
        lp = os.path.join(OUT, f'ksqa_{tag}_{mode}.log')
        cmd = [
            sys.executable, '-u', os.path.join(REPO, 'src', 'eval_pub_gen.py'),
            '--ckpt', ckpt, '--mode', mode, '--tasks', 'kosimpleqa',
            '--data-dir', DATA_DIR, '--limit', '200', '--device', dev,
            '--max-new-qa', '80', '--out', oj, *extra_args,
        ]
        lf = open(lp, 'w', encoding='utf-8')
        return tag, dev, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO), lf, lp

    if N_GPU >= 2:
        running = [spawn_ksqa(*TARGETS_B2[0], 'cuda:0'), spawn_ksqa(*TARGETS_B2[1], 'cuda:1')]
        remaining = list(TARGETS_B2[2:])
        while running:
            time.sleep(25)
            el = (time.time() - t0) / 60
            still, st = [], []
            for tag, dev, p, lf, lp in running:
                rc = p.poll()
                lines = [l.strip() for l in open(lp, encoding='utf-8') if l.strip()]
                st.append(f'{tag}({dev}): {lines[-1] if lines else "..."}')
                if rc is not None:
                    lf.close()
                    assert rc == 0, f'KSQA {tag} {mode} failed\n' + open(lp, encoding='utf-8').read()[-2000:]
                    if remaining:
                        nt, nc = remaining.pop(0)
                        still.append(spawn_ksqa(nt, nc, dev))
                else:
                    still.append((tag, dev, p, lf, lp))
            print(f'[KSQA-{mode} {el:4.1f}m] ' + ' | '.join(st), flush=True)
            running = still
    else:
        for tag, ckpt in TARGETS_B2:
            _, _, p, lf, lp = spawn_ksqa(tag, ckpt, 'cuda:0')
            rc = p.wait()
            lf.close()
            assert rc == 0, open(lp, encoding='utf-8').read()[-2000:]
    print(f'KSQA-{mode} COMPLETE in {(time.time()-t0)/60:.1f}m', flush=True)

run_ksqa_pair('bare', [])
run_ksqa_pair('harness', [
    '--index-dir', INDEX_DIR, '--emb-ckpt', EMB_CKPT,
    '--emb-vecs', EMB_VECS, '--rerank-ckpt', RR_CKPT,
    '--rag-k', '2', '--rag-min', '20.0', '--rag-compress', '3',
])

print('\n=== BRANCH B2: KoSimpleQA 200 Paired Summary (fp32 greedy) ===')
for tag, _ in TARGETS_B2:
    b = json.load(open(os.path.join(OUT, f'kosimpleqa200_{tag}_bare.json'), encoding='utf-8'))['tasks']['kosimpleqa']
    h = json.load(open(os.path.join(OUT, f'kosimpleqa200_{tag}_harness.json'), encoding='utf-8'))['tasks']['kosimpleqa']
    b_rows = [json.loads(l) for l in open(os.path.join(OUT, f'kosimpleqa200_{tag}_bare.jsonl'), encoding='utf-8')]
    h_rows = [json.loads(l) for l in open(os.path.join(OUT, f'kosimpleqa200_{tag}_harness.jsonl'), encoding='utf-8')]
    gain = sum(1 for a, c in zip(b_rows, h_rows) if a['correct'] == 0 and c['correct'] == 1)
    loss = sum(1 for a, c in zip(b_rows, h_rows) if a['correct'] == 1 and c['correct'] == 0)
    nd = gain + loss
    pval = 1.0 if nd == 0 else min(1.0, 2.0 * sum(math.comb(nd, i) for i in range(min(gain, loss) + 1)) / (2 ** nd))
    used_s = sum(1 for r in h_rows if r.get('used_search'))
    print(f"[{tag}] bare inc={b['acc']*100:5.1f}% (em={b['em']*100:4.1f}%) | "
          f"harness inc={h['acc']*100:5.1f}% (em={h['em']*100:4.1f}%) rag={used_s}/200 | "
          f"McNemar +{gain} -{loss} (p={pval:.3e})")
"""

CELL6_CODE = r"""# Final consolidated summary -> /kaggle/working/out/summary_rl.json
import json, os

v51 = json.load(open(os.path.join(REPO, 'runs/40_sft-v5_1_400M_base26L/eval/summary_v5_1.json'), encoding='utf-8'))
summary = {
    'baseline_v5_1': v51,
    'branchA': {},
    'branchB3_ifeval': {},
    'branchB1_setB': {},
    'branchB2_kosimpleqa200': {},
}

for tag in ('grpo', 'r1', 'r2', 'r3'):
    d = json.load(open(os.path.join(OUT, f'branchA_{tag}.json'), encoding='utf-8'))
    summary['branchA'][tag] = {
        k: {m: v[m] for m in ('n', 'acc', 'acc_norm', 'macro_f1', 'macro_f1_norm', 'main') if m in v}
        for k, v in d['tasks'].items()
    }
    b3 = json.load(open(os.path.join(OUT, f'branchB_ifeval_chat_{tag}.json'), encoding='utf-8'))
    summary['branchB3_ifeval'][tag] = {
        'legacy4': {m: {r: {'with': x['with'], 'without': x['without'], 'n': x['n']} for r, x in rs.items()}
                    for m, rs in b3['legacy4'].items()},
        'ifeval7': {
            'total_k': b3['ifeval7']['total_k'],
            'total_n': b3['ifeval7']['total_n'],
            'total_acc': b3['ifeval7']['total_acc'],
            'rules': {r: {'k': v['k'], 'n': v['n'], 'acc': v['acc'], 'tool_emits': v['tool_emits']}
                      for r, v in b3['ifeval7']['rules'].items()},
        },
    }

for tag in ('grpo', 'r2', 'r3'):
    b1 = json.load(open(os.path.join(OUT, f'branchB_setB_{tag}.json'), encoding='utf-8'))
    summary['branchB1_setB'][tag] = {
        c: {k: v[k] for k in ('k', 'n', 'acc', 'ci95', 'doc_hit', 'pass_hit', 'avg_len', 'sec')}
        for c, v in b1['conds'].items()
    }
    summary['branchB2_kosimpleqa200'][tag] = {}
    for mode in ('bare', 'harness'):
        d = json.load(open(os.path.join(OUT, f'kosimpleqa200_{tag}_{mode}.json'), encoding='utf-8'))
        summary['branchB2_kosimpleqa200'][tag][mode] = {
            k: v for k, v in d['tasks']['kosimpleqa'].items() if k != 'items'
        }

out_sum = os.path.join(OUT, 'summary_rl.json')
json.dump(summary, open(out_sum, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('WROTE CONSOLIDATED SUMMARY:', out_sum)
print('=== DELTA vs SFT v5.1 (best_25k) ===')
b_a = v51['branchA']['best_25k']
for tag in ('grpo', 'r2', 'r3'):
    a = summary['branchA'][tag]
    b1 = summary['branchB1_setB'][tag]
    b2 = summary['branchB2_kosimpleqa200'][tag]
    if7 = summary['branchB3_ifeval'][tag]['ifeval7']
    print(f"[{tag}] BoolQ {a['kobest_boolq']['acc']*100:.1f}% (v5.1 {b_a['kobest_boolq']['acc']*100:.1f}%) | "
          f"COPA {a['kobest_copa']['acc']*100:.1f}% ({b_a['kobest_copa']['acc']*100:.1f}%) | "
          f"SentiNeg {a['kobest_sentineg']['acc']*100:.1f}% ({b_a['kobest_sentineg']['acc']*100:.1f}%) | "
          f"ARC {a['arc_easy']['acc_norm']*100:.1f}% ({b_a['arc_easy']['acc_norm']*100:.1f}%) | "
          f"IFEval7 {if7['total_acc']*100:.1f}% | "
          f"SetB rerank_c {b1['rerank_c']['acc']*100:.1f}% (v5.1 {v51['branchB1_setB']['rerank_c']['acc']*100:.1f}%) | "
          f"KSQA har {b2['harness']['acc']*100:.1f}% (v5.1 {v51['branchB2_kosimpleqa200']['harness']['acc']*100:.1f}%)")
"""


def build():
    packed, total_raw = pack_files()
    packed_json = json.dumps(packed, separators=(',', ':'))
    b3_worker_code = build_b3_worker()

    cell1_code = CELL1_TMPL.replace('__PACKED_JSON_REPR__', repr(packed_json))
    cell3_code = CELL3_TMPL.replace('__B3_WORKER_REPR__', repr(b3_worker_code))
    cell4_code = CELL4_TMPL.replace('__SETB_WORKER_REPR__', repr(SETB_WORKER_CODE))

    nb = {
        'cells': [
            make_md_cell(CELL0_MD),
            make_code_cell(cell1_code),
            make_code_cell(CELL2_CODE),
            make_code_cell(cell3_code),
            make_code_cell(cell4_code),
            make_code_cell(CELL5_CODE),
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

    for c in nb['cells']:
        if c['cell_type'] == 'code':
            ast.parse(''.join(c['source']))
    ast.parse(SETB_WORKER_CODE)
    ast.parse(b3_worker_code)
    print(f'Built {OUT_NB} ({os.path.getsize(OUT_NB)/1024:.1f} KB, packed raw {total_raw/1024:.1f} KB), all AST checks PASSED')


if __name__ == '__main__':
    build()
