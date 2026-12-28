"""Modal 분할 내보내기(`/rl/export/<name>/`) SHA256 조각 검증 다운로더 및 GPTv2 재로드 검증기.

    .venv/bin/python -u src/rl/pull_modal_export.py --names grpo,r1,r2,r3
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from model_v2 import GPTv2  # noqa: E402

MODAL_BIN = os.path.expanduser('~/.venvs/modal/bin/modal')
VOL_NAME = 'my-llm-run28'
DST_MAP = {
    'grpo': 'runs/41_rlvr_grpo_400m/best.pt',
    'r1': 'runs/42_rlaif_400m/r1_best.pt',
    'r2': 'runs/42_rlaif_400m/r2_best.pt',
    'r3': 'runs/42_rlaif_400m/r3_best.pt',
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def modal_get(vol_path, local_path):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    if os.path.exists(local_path):
        os.remove(local_path)
    cmd = [MODAL_BIN, 'volume', 'get', '--force', VOL_NAME, vol_path, local_path]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f'modal volume get failed (rc={rc}): {vol_path}')


def pull_one(name, max_retries=4):
    dst_rel = DST_MAP[name]
    dst = dst_rel if os.path.isabs(dst_rel) else os.path.join(ROOT, dst_rel)
    stage_dir = f'/tmp/_modal_pull/{name}'
    os.makedirs(stage_dir, exist_ok=True)

    man_local = os.path.join(stage_dir, 'manifest.json')
    modal_get(f'/rl/export/{name}/manifest.json', man_local)
    man = json.load(open(man_local, encoding='utf-8'))

    part_paths = []
    for pinfo in man['parts']:
        fname = pinfo['file']
        p_local = os.path.join(stage_dir, fname)
        vol_p = f'/rl/export/{name}/{fname}'
        ok = False
        for att in range(1, max_retries + 1):
            modal_get(vol_p, p_local)
            sz = os.path.getsize(p_local) if os.path.isfile(p_local) else -1
            sh = sha256_file(p_local) if os.path.isfile(p_local) else ''
            if sz == pinfo['size'] and sh == pinfo['sha256']:
                ok = True
                break
            print(f'  [retry {att}/{max_retries}] {name}/{fname} mismatch: sz={sz}/{pinfo["size"]} sha={sh[:8]}/{pinfo["sha256"][:8]}', flush=True)
        assert ok, f'{name}/{fname} failed SHA256 after {max_retries} attempts'
        part_paths.append(p_local)
        print(f'  [{name}] {fname} OK ({pinfo["size"]/1e6:.1f} MB, {pinfo["sha256"][:10]})', flush=True)

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp_dst = dst + '.tmp'
    with open(tmp_dst, 'wb') as wf:
        for pp in part_paths:
            with open(pp, 'rb') as rf:
                shutil.copyfileobj(rf, wf, length=8 << 20)
    os.replace(tmp_dst, dst)

    assert os.path.getsize(dst) == man['size'], f'{name} size mismatch'
    full_sha = sha256_file(dst)
    assert full_sha == man['sha256'], f'{name} sha256 mismatch: {full_sha} != {man["sha256"]}'
    with zipfile.ZipFile(dst, 'r') as zf:
        bad = zf.testzip()
        assert bad is None, f'{name} zip test failed: {bad}'

    ck = torch.load(dst, map_location='cpu', weights_only=False)
    m = GPTv2(ck['cfg'], drop=0.0)
    m.load_state_dict(ck['model'])
    m.eval()
    with torch.no_grad():
        logits, _ = m(torch.tensor([[1]], dtype=torch.long))
    assert torch.isfinite(logits).all(), f'{name} non-finite forward logits'
    print(f'[PULL_OK] {name:4s} -> {dst_rel} ({os.path.getsize(dst)/1e6:.1f} MB | iter={ck.get("iter")} | sha={full_sha[:12]} | GPTv2 CPU fwd OK)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', default='grpo,r1,r2,r3')
    a = ap.parse_args()
    names = [x.strip() for x in a.names.split(',') if x.strip()]
    for n in names:
        assert n in DST_MAP, f'unknown name: {n}'
    try:
        for n in names:
            pull_one(n)
    finally:
        shutil.rmtree('/tmp/_modal_pull', ignore_errors=True)
    print('ALL_PULLS_VERIFIED')


if __name__ == '__main__':
    main()
