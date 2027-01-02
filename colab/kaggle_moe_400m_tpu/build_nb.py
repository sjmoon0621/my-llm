"""Build private Kaggle TPU v5e-8 400M -> 32E Top-4 + MTP MoE CPT notebook.

Generates `colab/kaggle_moe_400m_tpu/moe-400m-tpu.ipynb` with SHA256-packed
source modules (`model_v2`, `model_moe`, `upcycle_moe`, `bpe`, `gguf_tokenizer_check`,
`to_gguf_qwen3`, `to_gguf_qwen3moe`, `train_moe_cpt`, `train_moe_tpu`).

CRITICAL Kaggle TPU rule:
  The main notebook kernel NEVER imports `torch_xla` (importing it locks PJRT
  and breaks child workers). All TPU detection and training run inside child
  subprocesses with `PJRT_DEVICE=TPU`.

Also supports `--dry-run` to AST-check every notebook code cell, unpack modules
into an isolated temp directory, and run `train_moe_tpu.py --tiny --cpu`.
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
OUT_NB = os.path.join(OUT_DIR, 'moe-400m-tpu.ipynb')

PACK_FILES = [
    'src/model_v2.py',
    'src/model_moe.py',
    'src/upcycle_moe.py',
    'src/bpe.py',
    'src/gguf_tokenizer_check.py',
    'src/to_gguf_qwen3.py',
    'src/to_gguf_qwen3moe.py',
    'src/train_moe_cpt.py',
    'src/train_moe_tpu.py',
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


CELL0_MD = r"""# 400M → 32E Top-4 + MTP MoE CPT (Kaggle TPU v5e-8 SPMD)

- **Architecture:** `base_400M` (`26L, C=1024, 16Q/16KV, QK-Norm, SwiGLU`) → Fine-Grained `32E Top-4 (h_exp=768, α=4.0) + MTP (+1 head, λ=0.1)` = `2.155B train / 2.140B infer / 0.422B active`
- **Static XLA Dispatch:** `GShard per-group einsum (S=512, CF=1.25)` with SPMD FSDP sharding (`4 experts/chip` across 8×TPU v5e = `128 GB HBM`, per-module sharded model & pre-sharded AdamW)
- **Cross-Device Handoff (`TPU ↔ molab`):**
  - Data streaming (2 shards cached in `/tmp`): Private HF `sjmoon21/corpus-v7-20b`
  - Weights + stream cursor sync (`latest_weights.pt` 4.3 GB + `train_state.json`): Private HF `sjmoon21/moe-32e-cpt-ckpts`
  - Requires Kaggle Secret `HF_TOKEN` with read/write access to `sjmoon21`.
"""


CELL1_HF = r"""import os
import subprocess
import sys

try:
    import huggingface_hub
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'])

from huggingface_hub import HfApi

hf_token = os.environ.get('HF_TOKEN', '').strip()
if not hf_token:
    try:
        from kaggle_secrets import UserSecretsClient
        hf_token = UserSecretsClient().get_secret('HF_TOKEN').strip()
    except Exception as e:
        raise RuntimeError(f'Kaggle Secret HF_TOKEN 로드 실패: {e}') from e

assert hf_token, 'HF_TOKEN이 비어 있습니다. Kaggle Secrets에 HF_TOKEN을 등록하세요.'
os.environ['HF_TOKEN'] = hf_token

api = HfApi(token=hf_token)
who = api.whoami()
d_info = api.repo_info('sjmoon21/corpus-v7-20b', repo_type='dataset')
m_info = api.repo_info('sjmoon21/moe-32e-cpt-ckpts', repo_type='model')
assert d_info.private and m_info.private, 'Private repo verification failed!'
print(f"HF user={who.get('name')} | data_private={d_info.private} | ckpt_private={m_info.private}")
"""


CELL3_TPU_CHECK = r"""import os
import subprocess
import sys

env = {**os.environ, 'PJRT_DEVICE': 'TPU'}
cmd = [
    sys.executable, '-u', '-c',
    "import torch_xla.runtime as xr; xr.use_spmd(); "
    "print('TPU world:', xr.global_runtime_device_count(), flush=True)",
]
subprocess.run(cmd, env=env, check=True)
"""


CELL4_RUN = r"""import json
import os
import subprocess
import sys

SRC_SCRIPT = '/tmp/myllm_src/src/train_moe_tpu.py'
CACHE_DIR = '/tmp/corpus_v7_hf'
env = {**os.environ, 'PJRT_DEVICE': 'TPU', 'PYTHONUNBUFFERED': '1'}

common_args = [
    '--hf-data-repo', 'sjmoon21/corpus-v7-20b',
    '--hf-cache-dir', CACHE_DIR,
    '--keep-hf-shards', '2',
    '--block-size', '2048',
    '--per-chip-bs', '1',
    '--grad-accum', '16',
    '--capacity-factor', '1.25',
    '--capacity-group-size', '512',
    '--ce-chunk-size', '0',
    '--skip-init-eval',
    '--grad-ckpt',
    '--save-dtype', 'bf16',
    '--total-tokens', '20000000000',
    '--lr', '1.5e-4',
    '--min-lr', '1.5e-5',
    '--warmup', '1000',
    '--re-warmup', '50',
    '--decay-frac', '0.15',
    '--decay-shape', '1-sqrt',
]

# Single-compile ~490 min TPU v5e-8 SPMD session with HF checkpoint auto-resume & 90m periodic sync
train_cmd = [
    sys.executable, '-u', SRC_SCRIPT,
    '--run', '/tmp/run_moe_32e_tpu',
    '--copy-logs-dir', '/kaggle/working',
    '--hf-sync-repo', 'sjmoon21/moe-32e-cpt-ckpts',
    '--auto-resume-hf',
    '--eval-every', '250',
    '--log-every', '10',
    '--sync-every-minutes', '90',
    '--max-minutes', '490',
    *common_args,
]
print('=== Main TPU CPT Training v11 (GShard einsum S=512 CF=1.25 ce_chunk=0 bs1xga16) ===', flush=True)
subprocess.run(train_cmd, env=env, check=True)

state_p = '/kaggle/working/train_state.json'
if os.path.exists(state_p):
    print('=== Final train_state.json ===')
    print(json.dumps(json.load(open(state_p)), indent=2))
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

    nb = {
        'cells': [
            make_md_cell(CELL0_MD),
            make_code_cell(CELL1_HF),
            make_code_cell(cell2_unpack),
            make_code_cell(CELL3_TPU_CHECK),
            make_code_cell(CELL4_RUN),
        ],
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {'name': 'python', 'version': '3.12.0'},
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }
    return nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    nb = build_notebook()
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            src = ''.join(cell['source'])
            ast.parse(src)
            assert 'torch_xla' not in src or 'subprocess.run' in src, (
                f'Cell {i} must not import torch_xla directly in the main process!'
            )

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
                sys.executable, '-u', os.path.join(tmp, 'src', 'train_moe_tpu.py'),
                '--tiny', '--cpu',
                '--run', os.path.join(tmp, 'run_smoke'),
                '--copy-logs-dir', os.path.join(tmp, 'working'),
                '--total-steps', '4', '--eval-every', '2', '--log-every', '2',
            ], cwd=tmp, check=True)
            assert os.path.exists(os.path.join(tmp, 'working', 'train_state.json'))
            assert os.path.exists(os.path.join(tmp, 'run_smoke', 'latest_weights.pt'))
            print('KAGGLE TPU NOTEBOOK DRY-RUN OK')


if __name__ == '__main__':
    main()
