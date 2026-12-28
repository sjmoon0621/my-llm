"""Modal CPU 전용 체크포인트 fp16 경량화·64MiB 분할 내보내기 (GPU 미사용).

    ~/.venvs/modal/bin/modal run colab/export_rl_ckpts.py

modal 1.6.2의 `modal volume get`이 대용량 단일 파일 전송 중 중단된 블록을 0으로 패딩하는
문제를 회피하기 위해, 컨테이너 CPU에서 fp16 변환 + ZIP CRC 검사 후 64 MiB 조각과
SHA256 manifest.json을 `/vol/rl/export/<name>/`에 기록한다.
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CHUNK_BYTES = 64 << 20
TARGETS = [
    ('grpo', '/vol/rl/stage1_grpo/best.pt'),
    ('r1', '/vol/rl/rlaif/round_1/best.pt'),
    ('r2', '/vol/rl/rlaif/round_2/best.pt'),
    ('r3', '/vol/rl/rlaif/round_3/best.pt'),
]

app = modal.App('my-llm-rl-export')
vol = modal.Volume.from_name('my-llm-run28')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch', 'numpy')
    .add_local_dir(os.path.join(ROOT, 'src'), '/root/my-llm/src',
                   ignore=['**/__pycache__/**', 'mlx_engine/**', 'crawler/**', 'sft/**'])
)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@app.function(image=image, volumes={'/vol': vol}, timeout=20 * 60, cpu=2, memory=8192)
def export_all():
    import torch
    sys.path.insert(0, '/root/my-llm/src')
    from model_v2 import GPTv2

    vol.reload()
    summary = {}
    for name, src_path in TARGETS:
        assert os.path.isfile(src_path), f'missing {src_path}'
        ck = torch.load(src_path, map_location='cpu', weights_only=False)
        m = GPTv2(ck['cfg'], drop=0.0)
        m.load_state_dict(ck['model'])
        assert m.freqs_cis.dtype == torch.complex64, m.freqs_cis.dtype
        del m

        sd_fp16 = {}
        for k, v in ck['model'].items():
            t = v.detach().cpu()
            sd_fp16[k] = t.half() if t.is_floating_point() else t
        ck_iter = int(ck.get('iter') or 0)
        ck_val = float(ck.get('val') or 0.0)
        ck_out = {k: v for k, v in ck.items() if k != 'model'}
        ck_out['model'] = sd_fp16
        del ck

        tmp_pt = f'/tmp/{name}.pt'
        torch.save(ck_out, tmp_pt)
        del ck_out, sd_fp16
        with zipfile.ZipFile(tmp_pt, 'r') as zf:
            bad = zf.testzip()
            assert bad is None, f'{name} zip check failed: {bad}'

        total_size = os.path.getsize(tmp_pt)
        full_sha = _sha256_file(tmp_pt)

        out_dir = f'/vol/rl/export/{name}'
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        parts = []
        with open(tmp_pt, 'rb') as rf:
            idx = 0
            while True:
                buf = rf.read(CHUNK_BYTES)
                if not buf:
                    break
                p_name = f'part_{idx:03d}'
                p_tmp = os.path.join(out_dir, p_name + '.tmp')
                p_dst = os.path.join(out_dir, p_name)
                with open(p_tmp, 'wb') as wf:
                    wf.write(buf)
                os.replace(p_tmp, p_dst)
                parts.append({
                    'file': p_name,
                    'size': len(buf),
                    'sha256': hashlib.sha256(buf).hexdigest(),
                })
                idx += 1

        manifest = {
            'name': name,
            'src': src_path,
            'size': total_size,
            'sha256': full_sha,
            'iter': ck_iter,
            'val': ck_val,
            'parts': parts,
        }
        m_tmp = os.path.join(out_dir, 'manifest.json.tmp')
        m_dst = os.path.join(out_dir, 'manifest.json')
        with open(m_tmp, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        os.replace(m_tmp, m_dst)
        vol.commit()
        os.remove(tmp_pt)

        print(f'[export] {name:4s}: {total_size/1e6:.1f} MB | {len(parts)} parts | iter={manifest["iter"]} | sha={full_sha[:12]}', flush=True)
        summary[name] = {k: manifest[k] for k in ('size', 'sha256', 'iter', 'val')}
    return summary


@app.local_entrypoint()
def main():
    res = export_all.remote()
    print('EXPORT_DONE:', json.dumps(res, ensure_ascii=False, indent=2))
