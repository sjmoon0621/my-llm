"""Build private Kaggle GPU T4x2 full_v6 SFT notebook (`v5_1` + `full_v2_helium` 7/7, Adaptive `<|think|>`, 1.5ep).

Generates `colab/kaggle_sft400_v6_full/sft400-v6-full.ipynb` with SHA256-packed source modules.
Also supports `--dry-run` to AST-check every code cell, unpack into a temp dir, and verify imports.
"""
import argparse
import ast
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_NB = os.path.join(OUT_DIR, 'sft400-v6-full.ipynb')

PACK_FILES = [
    'src/model_v2.py',
    'src/bpe.py',
    'src/progress.py',
    'src/train_gpt.py',
    'src/train_sft.py',
    'src/rl/verifiers.py',
    'src/eval_sft_v6_ab.py',
]


def pack_files():
    packed = {}
    for rel in PACK_FILES:
        raw = open(os.path.join(ROOT, rel), 'rb').read()
        packed[rel] = {
            'sha256': hashlib.sha256(raw).hexdigest(),
            'b64': base64.b64encode(zlib.compress(raw, level=9)).decode('ascii'),
        }
    return packed


def make_md_cell(text):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.rstrip('\n').split('\n')],
    }


def make_code_cell(code):
    lines = code.rstrip('\n').split('\n')
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines else []),
    }


CELL0_MD = r"""# 400M SFT v6 Full — `v5_1 (165.8k, 6 Helium)` + `full_v2_helium (7/7)` (`Adaptive <|think|>`, `1.5ep`)

- **Base:** `base_400M/best.pt` (`26L, C=1024, 16Q/16KV, QK-Norm, SwiGLU`) from private HF `sjmoon21/corpus-v7-20b`
- **Training:** 2×T4 DDP, `block=2048`, `bs=2 × ga=4`, `epochs=1.5`, `lr=2e-5 → 2e-6`, `warmup=200`, `replay stream w=0.2 (shard_00.bin)`, `max-minutes=620`
- **Checkpoints:** `best.pt`, `final.pt`, `snap_*.pt` (`snap_every=5000`), `train.log` → `/kaggle/working/`
- **Eval (4-way, `b3_bridge` 도구 결과 프리필 수정 반영):**
  - `full_auto_greedy` (`auto`, `rep_pen=1.0`)
  - `full_auto_rp112` (`auto`, `rep_pen=1.12`)
  - `full_force_off` (`force_off`, `rep_pen=1.0`)
  - `full_force_on_rp112` (`force_on`, `rep_pen=1.12`)
  → `/kaggle/working/eval_summary.json`
"""


CELL1_HF = r"""import os, subprocess, sys
try:
    import huggingface_hub
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'])
from huggingface_hub import HfApi

hf_token = os.environ.get('HF_TOKEN', '').strip()
if not hf_token:
    from kaggle_secrets import UserSecretsClient
    hf_token = UserSecretsClient().get_secret('HF_TOKEN').strip()
assert hf_token, 'HF_TOKEN Secret을 등록/체크하세요.'
os.environ['HF_TOKEN'] = hf_token

api = HfApi(token=hf_token)
d_info = api.repo_info('sjmoon21/corpus-v7-20b', repo_type='dataset')
assert d_info.private, 'Private repo verification failed!'
print('HF OK | repo=sjmoon21/corpus-v7-20b | private=', d_info.private)
"""


CELL3_DL = r"""import os, subprocess
from huggingface_hub import hf_hub_download

subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=True)
DL = '/tmp/sft_v6_full_data'
os.makedirs(DL, exist_ok=True)
tok = os.environ['HF_TOKEN']
repo = 'sjmoon21/corpus-v7-20b'

for fname in (
    'base_400M/best.pt',
    'bpe_v6_32k.json',
    'shard_00.bin',
    'sft_v6_full/sft_v6_full.jsonl',
    'sft_v6_full/eval_holdout.jsonl',
):
    p = hf_hub_download(repo_id=repo, filename=fname, repo_type='dataset', local_dir=DL, token=tok)
    print('DOWNLOADED:', fname, '->', os.path.getsize(p) / 1e6, 'MB')
"""


CELL4_TRAIN = r"""import glob, os, shutil, subprocess, sys
os.chdir('/tmp/myllm_src')
DL = '/tmp/sft_v6_full_data'
env = {**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'PYTHONUNBUFFERED': '1'}

cmd = [
    sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '2', '--',
    'src/train_sft.py',
    '--init', f'{DL}/base_400M/best.pt',
    '--run', 'sft_v6_full_400m',
    '--data', f'{DL}/sft_v6_full/sft_v6_full.jsonl',
    '--think-mode', 'adaptive',
    '--block-size', '2048', '--batch-size', '2', '--grad-accum', '4',
    '--epochs', '1.5', '--lr', '2e-5', '--min-lr', '2e-6', '--warmup', '200',
    '--replay', f'{DL}/shard_00.bin', '--replay-mode', 'stream',
    '--replay-weight', '0.2', '--replay-batch', '1', '--replay-len', '512',
    '--eval-interval', '1000', '--eval-iters', '50', '--patience', '1000',
    '--snap-every', '5000', '--max-minutes', '620',
    '--device', 'cuda', '--amp', 'on', '--grad-ckpt', '--save-fp16', '--no-save-last',
    '--progress', 'plain',
]
print('=== Arm B Full v6 (v5_1 + full_v2_helium 7/7, 1.5ep) ===', flush=True)
subprocess.run(cmd, env=env, check=True)

run_dir = 'runs/sft_v6_full_400m'
for src in (
    [f'{run_dir}/best.pt', f'{run_dir}/final.pt', f'{run_dir}/train.log']
    + sorted(glob.glob(f'{run_dir}/snap_*.pt'))
):
    if os.path.isfile(src):
        dst = os.path.join('/kaggle/working', os.path.basename(src))
        shutil.copy2(src, dst)
        print('SAVED:', dst, f'{os.path.getsize(dst) / 1e6:.1f} MB', flush=True)
"""


CELL5_EVAL = r"""import json, os, subprocess, sys
os.chdir('/tmp/myllm_src')
DL = '/tmp/sft_v6_full_data'
ev_file = f'{DL}/sft_v6_full/eval_holdout.jsonl'
ckpt = 'runs/sft_v6_full_400m/best.pt'

runs = [
    ('full_auto_greedy', 'auto', '1.0'),
    ('full_auto_rp112', 'auto', '1.12'),
    ('full_force_off', 'force_off', '1.0'),
    ('full_force_on_rp112', 'force_on', '1.12'),
]
results = {}
for tag, mode, rep_pen in runs:
    out_j = f'/kaggle/working/eval_{tag}.json'
    subprocess.run([
        sys.executable, '-u', 'src/eval_sft_v6_ab.py',
        '--ckpt', ckpt, '--eval-file', ev_file, '--mode', mode,
        '--rep-pen', rep_pen, '--max-new-tokens', '384',
        '--device', 'cuda', '--out', out_j,
    ], check=True)
    results[tag] = json.load(open(out_j))

with open('/kaggle/working/eval_summary.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('=== 4-WAY COMPARISON ===')
for tag, d in results.items():
    print(
        f"{tag:20s} | pass={d['pass_rate']*100:5.1f}% "
        f"| th_on={d.get('think_on')} cl={d.get('think_closed')} "
        f"| fail={d.get('fail_classes')}"
    )
"""


def build_notebook():
    packed = pack_files()
    cell2_unpack = (
        "import base64, hashlib, os, zlib\n\n"
        "ROOT_TMP = '/tmp/myllm_src'\n"
        f"PACKED = {json.dumps(packed)}\n"
        "for rel, meta in PACKED.items():\n"
        "    raw = zlib.decompress(base64.b64decode(meta['b64']))\n"
        "    assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel\n"
        "    dst = os.path.join(ROOT_TMP, rel)\n"
        "    os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "    with open(dst, 'wb') as f:\n"
        "        f.write(raw)\n"
        "print('Unpacked modules into', ROOT_TMP, ':', sorted(PACKED.keys()))\n"
    )
    return {
        'cells': [
            make_md_cell(CELL0_MD),
            make_code_cell(CELL1_HF),
            make_code_cell(cell2_unpack),
            make_code_cell(CELL3_DL),
            make_code_cell(CELL4_TRAIN),
            make_code_cell(CELL5_EVAL),
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12.0'},
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    nb = build_notebook()
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
    with open(OUT_NB, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f'Wrote {OUT_NB} ({os.path.getsize(OUT_NB)} bytes)')

    if args.dry_run:
        packed = pack_files()
        with tempfile.TemporaryDirectory() as tmp:
            for rel, meta in packed.items():
                raw = zlib.decompress(base64.b64decode(meta['b64']))
                assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel
                dst = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, 'wb') as f:
                    f.write(raw)
            subprocess.run([
                sys.executable, '-c',
                f"import sys; sys.path.insert(0, {os.path.join(tmp, 'src')!r}); "
                "import model_v2, bpe, train_sft, eval_sft_v6_ab; "
                "print('UNPACK_IMPORTS_OK')",
            ], check=True)
        print('KAGGLE SFT400 V6 FULL NOTEBOOK DRY-RUN OK')


if __name__ == '__main__':
    main()
