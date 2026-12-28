"""Modal B200 실행기 — Stage 1 RLVR(GRPO) → Stage 2 Iterative On-Policy RLAIF(rollout · SimPO).

    # 0) 1회 준비: SFT v5.1 best.pt를 볼륨 /rl/init/에 올리기 (약 757MB, p1_tok replay는 이미 볼륨에 있음)
    ~/.venvs/modal/bin/modal volume put my-llm-run28 runs/40_sft-v5_1_400M_base26L/best.pt /rl/init/sft_v5_1_best.pt

    # 1) Stage 1: RLVR GRPO (300스텝, 예상 ~35-45분 / ~$4)
    ~/.venvs/modal/bin/modal run --detach colab/rl_modal.py --action grpo --steps 300 --spawn

    # 2) Stage 2 Round 1 (1,500프롬프트 × 3라운드, bs=32 lr=1.5e-6): B200 후보 생성 → 로컬 Flash Eco 심판 → B200 SimPO
    ~/.venvs/modal/bin/modal run colab/rl_modal.py --action rollout --round 1 --init-vol-path /rl/stage1_grpo/best.pt
    ~/.venvs/modal/bin/modal volume get my-llm-run28 /rl/rlaif/candidates_r1.jsonl runs/42_rlaif_400m/candidates_r1.jsonl
    .venv/bin/python -u src/rl/judge_rlaif.py --mode judge --candidates runs/42_rlaif_400m/candidates_r1.jsonl \
        --out runs/42_rlaif_400m/pairs_r1.jsonl --anchors runs/41_rlvr_grpo_400m/rlvr_anchors.jsonl \
        --n-anchors 150 --workers 10 --max-budget 0.60
    ~/.venvs/modal/bin/modal volume put my-llm-run28 runs/42_rlaif_400m/pairs_r1.jsonl /rl/rlaif/pairs_r1.jsonl
    ~/.venvs/modal/bin/modal run colab/rl_modal.py --action simpo --round 1 --init-vol-path /rl/stage1_grpo/best.pt
"""
import os
import shutil
import subprocess
import threading
import time

import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
GPU = os.environ.get('RL_GPU', 'B200')
TIMEOUT_MIN = int(os.environ.get('RL_TIMEOUT_MIN', '120'))

app = modal.App('my-llm-rl')
vol = modal.Volume.from_name('my-llm-run28')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch', 'numpy')
    .add_local_dir(os.path.join(ROOT, 'src'), '/root/my-llm/src',
                   ignore=['**/__pycache__/**', 'mlx_engine/**', 'crawler/**', 'sft/**'])
    .add_local_dir(os.path.join(ROOT, 'data', 'rl'), '/root/my-llm/data/rl')
)


def _prep_replay(w):
    vol.reload()
    dst = os.path.join(w, 'data/cleaned/decay_v6/p1_tok/tokens_train.bin')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy('/vol/decay_v6/p1_tok/tokens_train.bin', dst)
    return 'data/cleaned/decay_v6/p1_tok/tokens_train.bin'


def _vol_path(p):
    return '/vol/' + p.lstrip('/')


def _sync_loop(out_local, vol_out, filenames, stop, synced):
    """로그·앵커·체크포인트를 주기적으로 볼륨에 원자적 복사 후 commit한다."""
    last_seen = {}
    while True:
        final = stop.is_set()
        changed = False
        for fn in filenames:
            p = os.path.join(out_local, fn)
            if not os.path.isfile(p):
                continue
            st = os.stat(p)
            key = (st.st_size, st.st_mtime)
            settled = fn.endswith(('.log', '.jsonl')) or (last_seen.get(fn) == key and time.time() - st.st_mtime > 15)
            if key != synced.get(fn) and (final or settled):
                dst = os.path.join(vol_out, fn)
                tmp = dst + '.tmp'
                shutil.copy(p, tmp)
                os.replace(tmp, dst)
                synced[fn] = key
                changed = True
                print(f'[sync] {dst} ({st.st_size / 1e6:.2f}MB)', flush=True)
            last_seen[fn] = key
        if changed:
            vol.commit()
        if final:
            return
        time.sleep(20)


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=TIMEOUT_MIN * 60, cpu=4, memory=24576)
def run_grpo(init_vol_path: str, steps: int, lr: float, beta_kl: float, replay_w: float):
    w = '/root/my-llm'
    os.chdir(w)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    replay_rel = _prep_replay(w)

    init_local = '/tmp/init_sft.pt'
    shutil.copy(_vol_path(init_vol_path), init_local)
    out_local = os.path.join(w, 'runs/41_rlvr_grpo_400m')
    os.makedirs(out_local, exist_ok=True)
    vol_out = '/vol/rl/stage1_grpo'
    os.makedirs(vol_out, exist_ok=True)

    stop = threading.Event()
    synced = {}
    files = ('best.pt', 'last.pt', 'train.log', 'rlvr_anchors.jsonl')
    th = threading.Thread(target=_sync_loop, args=(out_local, vol_out, files, stop, synced), daemon=True)
    th.start()

    cmd = [
        'python', '-u', 'src/rl/train_grpo.py',
        '--init', init_local,
        '--run', out_local,
        '--train-data', 'data/rl/rlvr_train.jsonl',
        '--val-data', 'data/rl/rlvr_val.jsonl',
        '--replay-data', replay_rel,
        '--replay-weight', str(replay_w),
        '--steps', str(steps),
        '--prompts-per-step', '4',
        '--group-size', '8',
        '--micro-bs', '4',
        '--max-new', '180',
        '--beta-kl', str(beta_kl),
        '--lr', str(lr),
        '--eval-every', '25',
        '--device', 'cuda',
        '--bf16',
    ]
    print('[modal-grpo]', ' '.join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, check=False).returncode
    finally:
        stop.set()
        th.join()
    assert rc == 0, f'train_grpo failed rc={rc}'
    return vol_out


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=TIMEOUT_MIN * 60, cpu=2, memory=8192)
def run_rollout(init_vol_path: str, round_id: int, prompts_file: str, out_name: str, temps: str, shard: str = ''):
    w = '/root/my-llm'
    os.chdir(w)
    vol.reload()

    init_local = '/tmp/rollout_ckpt.pt'
    shutil.copy(_vol_path(init_vol_path), init_local)
    vol_rlaif = '/vol/rl/rlaif'
    os.makedirs(vol_rlaif, exist_ok=True)
    if out_name:
        out_file = out_name
    elif shard:
        k_s, n_s = shard.split('/')
        out_file = f'candidates_r{round_id}_s{k_s}of{n_s}.jsonl'
    else:
        out_file = f'candidates_r{round_id}.jsonl'
    out_local = os.path.join('/tmp', out_file)

    stop = threading.Event()
    synced = {}
    th = threading.Thread(target=_sync_loop, args=('/tmp', vol_rlaif, (out_file,), stop, synced), daemon=True)
    th.start()

    cmd = [
        'python', '-u', 'src/rl/rollout_rlaif.py',
        '--ckpt', init_local,
        '--prompts', prompts_file,
        '--out', out_local,
        '--temps', temps,
        '--max-new', '220',
        '--top-k', '50',
        '--rep', '1.15',
        '--device', 'cuda',
        '--bf16',
    ]
    if shard:
        cmd += ['--shard', shard]
    print('[modal-rollout]', ' '.join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, check=False).returncode
    finally:
        stop.set()
        th.join()
    assert rc == 0, f'rollout_rlaif failed rc={rc}'
    return os.path.join(vol_rlaif, out_file)


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=TIMEOUT_MIN * 60, cpu=4, memory=24576)
def run_simpo(init_vol_path: str, round_id: int, pairs_vol_path: str, lr: float, replay_w: float, beta: float, gamma: float):
    w = '/root/my-llm'
    os.chdir(w)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    replay_rel = _prep_replay(w)

    init_local = '/tmp/simpo_init.pt'
    pairs_local = f'/tmp/pairs_r{round_id}.jsonl'
    shutil.copy(_vol_path(init_vol_path), init_local)
    shutil.copy(_vol_path(pairs_vol_path), pairs_local)

    out_local = os.path.join(w, f'runs/42_rlaif_simpo_r{round_id}')
    os.makedirs(out_local, exist_ok=True)
    vol_out = f'/vol/rl/rlaif/round_{round_id}'
    os.makedirs(vol_out, exist_ok=True)

    stop = threading.Event()
    synced = {}
    th = threading.Thread(target=_sync_loop, args=(out_local, vol_out, ('best.pt', 'last.pt', 'train.log'), stop, synced), daemon=True)
    th.start()

    cmd = [
        'python', '-u', 'src/rl/train_simpo.py',
        '--init', init_local,
        '--run', out_local,
        '--data', pairs_local,
        '--replay-data', replay_rel,
        '--replay-weight', str(replay_w),
        '--beta', str(beta),
        '--gamma', str(gamma),
        '--nll-weight', '0.10',
        '--lr', str(lr),
        '--epochs', '1.0',
        '--micro-bs', '4',
        '--grad-accum', '8',
        '--n-val', '64',
        '--max-len', '1536',
        '--device', 'cuda',
        '--bf16',
    ]
    print('[modal-simpo]', ' '.join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, check=False).returncode
    finally:
        stop.set()
        th.join()
    assert rc == 0, f'train_simpo failed rc={rc}'
    return vol_out


@app.local_entrypoint()
def main(
    action: str,
    init_vol_path: str = '/rl/init/sft_v5_1_best.pt',
    steps: int = 300,
    lr: float = 1.5e-6,
    beta_kl: float = 0.04,
    replay_w: float = -1.0,
    round: int = 1,
    prompts_file: str = '',
    out_name: str = '',
    pairs_vol_path: str = '',
    temps: str = '0.0,0.5,0.7,0.9',
    shard: str = '',
    beta: float = 2.0,
    gamma: float = 0.5,
    spawn: bool = False,
):
    if action == 'grpo':
        rw = 0.10 if replay_w < 0 else replay_w
        if spawn:
            call = run_grpo.spawn(init_vol_path, steps, lr, beta_kl, rw)
            print(f'띄움 · call {call.object_id} · 진행은 modal volume get my-llm-run28 /rl/stage1_grpo/train.log -')
        else:
            res = run_grpo.remote(init_vol_path, steps, lr, beta_kl, rw)
            print('GRPO DONE on volume:', res)
    elif action == 'rollout':
        pf = prompts_file or f'data/rl/rlaif_r{round}.jsonl'
        if spawn:
            call = run_rollout.spawn(init_vol_path, round, pf, out_name, temps, shard)
            print(f'띄움 · call {call.object_id} · 진행은 modal volume ls my-llm-run28 /rl/rlaif/')
        else:
            res = run_rollout.remote(init_vol_path, round, pf, out_name, temps, shard)
            print('ROLLOUT DONE on volume:', res)
    elif action == 'simpo':
        rw = 0.15 if replay_w < 0 else replay_w
        pv = pairs_vol_path or f'/rl/rlaif/pairs_r{round}.jsonl'
        simpo_lr = 1.5e-6 if lr == 1.5e-6 else lr
        if spawn:
            call = run_simpo.spawn(init_vol_path, round, pv, simpo_lr, rw, beta, gamma)
            print(f'띄움 · call {call.object_id} · 진행은 modal volume get my-llm-run28 /rl/rlaif/round_{round}/train.log -')
        else:
            res = run_simpo.remote(init_vol_path, round, pv, simpo_lr, rw, beta, gamma)
            print('SIMPO DONE on volume:', res)
    else:
        raise ValueError(f'Unknown action: {action}')
