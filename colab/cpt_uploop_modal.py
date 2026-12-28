"""400M UpLoop-Local +1.0B Continued Pretraining (Modal B200) + 내장 fp32 Gate Eval.

    # 0) 사전 준비 (1회): 39b_cpt_uploop_local/stable.pt → 볼륨 /cpt/init/39b_local_stable.pt
    #    ~/.venvs/modal/bin/modal volume put my-llm-run28 <경로>/stable.pt /cpt/init/39b_local_stable.pt

    # 1) 소규모 시범 (볼륨에 쓰지 않음)
    ~/.venvs/modal/bin/modal run colab/cpt_uploop_modal.py --probe --steps 20 --minutes 20

    # 2) 본 실행 (+1.000B tok = 3,815스텝 @ 262,144 tok/step, 예상 ~1.9h / ~$12.5)
    ~/.venvs/modal/bin/modal run --detach colab/cpt_uploop_modal.py

    # 3) 로그·결과 내려받기
    ~/.venvs/modal/bin/modal volume get my-llm-run28 /cpt/39b_local_1b/train.log runs/39b_cpt_uploop_local_1b/train.log
    ~/.venvs/modal/bin/modal volume get my-llm-run28 /cpt/39b_local_1b/gate_eval_best.json runs/39b_cpt_uploop_local_1b/gate_eval_best.json

run28_modal.py 규약을 따라 local_entrypoint에서 train.spawn()으로 분리 실행한다(로컬 네트워크 단절 안전).
완료 직후 동일 B200에서 eval_bench.py(fp32, --fp16 미사용)로 KoBEST·ARC·HAERAE 게이트 검증까지 마친다.
"""
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.environ.get('CPT_GPU', 'B200')
TIMEOUT_MIN = int(os.environ.get('CPT_TIMEOUT_MIN', '240'))
VOL_OUT_DIR = '/vol/cpt/39b_local_1b'
GATE_TASKS = (
    'kobest_boolq,kobest_copa,kobest_hellaswag,kobest_sentineg,kobest_wic,'
    'arc_easy,haerae_general_knowledge,haerae_history,haerae_loan_words,'
    'haerae_rare_words,haerae_standard_nomenclature'
)
SYNC_FILES = (
    'stable.pt', 'best.pt', 'final.pt', 'timeout.pt',
    'train.log', 'modal.log', 'gate_eval_best.json', 'gate_eval_final.json',
)

app = modal.App('my-llm-cpt-uploop')
vol = modal.Volume.from_name('my-llm-run28')
image = (
    modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch', 'numpy', 'pandas', 'pyarrow')
    .add_local_dir(
        os.path.join(ROOT, 'src'), '/root/my-llm/src',
        ignore=['**/__pycache__/**', 'mlx_engine/**', 'crawler/**', 'sft/**'],
    )
    .add_local_dir(
        os.path.join(ROOT, 'data', 'bench_pub'), '/root/my-llm/data/bench_pub',
        ignore=['hellaswag_val.parquet', 'haerae_reading_comprehension.jsonl', 'kosimpleqa.jsonl'],
    )
)


def assemble_train(dst):
    """볼륨 /corpus_v6/train_parts/ 1GB 분할본을 로컬 NVMe에 조립하고 sha256을 검증한다."""
    man = json.load(open('/vol/corpus_v6/train_parts/manifest.json'))
    h = hashlib.sha256()
    with open(dst, 'wb') as w:
        for name in man['parts']:
            with open('/vol/corpus_v6/train_parts/' + name, 'rb') as r:
                while True:
                    b = r.read(64 << 20)
                    if not b:
                        break
                    h.update(b)
                    w.write(b)
    size = os.path.getsize(dst)
    assert size == man['size'] and h.hexdigest() == man['sha256'], ('tokens_train.bin 조립 불일치', size, h.hexdigest())
    print('[setup] tokens_train.bin 조립 {}조각 · {:.2f}GB · sha256 일치'.format(len(man['parts']), size / 1e9), flush=True)


def sync_back(out, vol_dir, stop, synced):
    """체크포인트·로그·평가 JSON이 안정되면 볼륨으로 원자적 복사 후 commit한다."""
    last_seen = {}
    while True:
        final = stop.is_set()
        changed = False
        for f in SYNC_FILES:
            p = os.path.join(out, f)
            if not os.path.exists(p):
                continue
            st = os.stat(p)
            key = (st.st_size, st.st_mtime)
            settled = f.endswith(('.log', '.json')) or (last_seen.get(f) == key and time.time() - st.st_mtime > 30)
            if key != synced.get(f) and (final or settled):
                dst = os.path.join(vol_dir, f)
                tmp = dst + '.tmp'
                shutil.copy(p, tmp)
                os.replace(tmp, dst)
                synced[f] = key
                changed = True
                print('[sync] {} ← {:.2f}MB'.format(dst, st.st_size / 1e6), flush=True)
            last_seen[f] = key
        if changed:
            vol.commit()
        if final:
            return
        time.sleep(30)


def _stream_cmd(cmd, log_path):
    """명령을 실행하며 stdout/stderr를 modal.log와 표준출력에 함께 남긴다."""
    keys = ('#', 'STEP', 'EVAL', '저장:', 'CPT_DONE', '시간 한도', 'BENCH', 'Error', 'Traceback', 'CUDA', 'out of memory')
    with open(log_path, 'a', encoding='utf-8') as log:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            log.flush()
            if any(k in line for k in keys):
                print(line.rstrip(), flush=True)
        return p.wait()


def _ckpt_iter(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    it = ck.get('iter')
    del ck
    return it


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=TIMEOUT_MIN * 60, cpu=4, memory=24576)
def run_cpt(steps: int = 3815, minutes: int = 210, probe: bool = False):
    w = '/root/my-llm'
    os.chdir(w)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    t0 = time.time()
    vol.reload()

    os.makedirs('data/cleaned/corpus_v6', exist_ok=True)
    os.makedirs('data/cleaned/decay_v6/p1_tok', exist_ok=True)
    os.makedirs('data/tokenizer', exist_ok=True)
    os.makedirs('data/cpt_init', exist_ok=True)

    for f in ('tokens_val.bin', 'split.json'):
        shutil.copy('/vol/corpus_v6/' + f, 'data/cleaned/corpus_v6/' + f)
    assemble_train('data/cleaned/corpus_v6/tokens_train.bin')
    shutil.copy('/vol/decay_v6/p1_tok/tokens_train.bin', 'data/cleaned/decay_v6/p1_tok/tokens_train.bin')
    shutil.copy('/vol/tokenizer/bpe_v6_32k.json', 'data/tokenizer/bpe_v6_32k.json')
    shutil.copy('/vol/cpt/init/39b_local_stable.pt', 'data/cpt_init/39b_local_stable.pt')

    gpu_info = subprocess.run(
        'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader',
        shell=True, capture_output=True, text=True,
    ).stdout.strip()
    print('[setup] 준비 {:.0f}초 · {}'.format(time.time() - t0, gpu_info), flush=True)

    run_name = '39b_cpt_uploop_local_1b' + ('_probe' if probe else '')
    out = os.path.join(w, 'runs', run_name)
    os.makedirs(out, exist_ok=True)
    modal_log = os.path.join(out, 'modal.log')

    stop = threading.Event()
    synced = {}
    th = None
    if not probe:
        os.makedirs(VOL_OUT_DIR, exist_ok=True)
        th = threading.Thread(target=sync_back, args=(out, VOL_OUT_DIR, stop, synced), daemon=True)
        th.start()

    cmd = (
        f'python -u src/train_cpt_cuda.py '
        f'--init data/cpt_init/39b_local_stable.pt '
        f'--data data/cleaned/corpus_v6/tokens_train.bin '
        f'--val-data data/cleaned/corpus_v6/tokens_val.bin '
        f'--mix-data data/cleaned/decay_v6/p1_tok/tokens_train.bin --mix-ratio 0.5 '
        f'--tokenizer data/tokenizer/bpe_v6_32k.json '
        f'--run {run_name} --block-size 2048 --bs 16 --grad-accum 8 '
        f'--steps {steps} --warmup 50 --decay-frac 0.25 '
        f'--lr 4e-5 --min-lr 1e-6 --gate-lr 2e-3 --z-loss 1e-4 '
        f'--seed 20261212 --step-offset 2720 --tok-offset 356515840 '
        f'--eval-interval 250 --eval-windows 256 --eval-chunk 32 --log 25 '
        f'--minutes {minutes} --compile --save-fp16'
    )
    print('[cmd]', cmd, flush=True)
    rc = _stream_cmd(cmd, modal_log)
    print('[train] 종료 코드 {} · {:.1f}분'.format(rc, (time.time() - t0) / 60), flush=True)

    eval_rc = 0
    if rc == 0:
        best_pt = os.path.join(out, 'best.pt')
        final_pt = os.path.join(out, 'final.pt')
        targets = []
        if os.path.exists(best_pt):
            targets.append((best_pt, os.path.join(out, 'gate_eval_best.json')))
            if os.path.exists(final_pt) and _ckpt_iter(best_pt) != _ckpt_iter(final_pt):
                targets.append((final_pt, os.path.join(out, 'gate_eval_final.json')))
        elif os.path.exists(final_pt):
            targets.append((final_pt, os.path.join(out, 'gate_eval_final.json')))

        for ckpt_p, out_json in targets:
            ecmd = f'python -u src/eval_bench.py --device cuda --ckpt {ckpt_p} --tasks {GATE_TASKS} --out {out_json}'
            print('[eval]', ecmd, flush=True)
            erc = _stream_cmd(ecmd, modal_log)
            if erc != 0:
                eval_rc = erc
                print('[eval] 실패 rc={}'.format(erc), flush=True)

    if th is not None:
        stop.set()
        th.join()
    print('[done] train_rc={} eval_rc={} · 전체 {:.1f}분'.format(rc, eval_rc, (time.time() - t0) / 60), flush=True)
    assert rc == 0, f'train_cpt_cuda failed rc={rc}'
    assert eval_rc == 0, f'eval_bench failed rc={eval_rc}'
    return VOL_OUT_DIR


@app.local_entrypoint()
def main(steps: int = 3815, minutes: int = 210, probe: bool = False):
    assert minutes + 25 <= TIMEOUT_MIN, '--minutes + 25분이 함수 timeout을 넘는다'
    add_b = steps * 2048 * 16 * 8 / 1e9
    print(f'Modal {GPU} · steps={steps:,} (+{add_b:.3f}B tok) · {minutes}분 한도 · {"PROBE" if probe else VOL_OUT_DIR}')
    call = run_cpt.spawn(steps, minutes, probe)
    print(f'띄움 · call {call.object_id} · 진행은 modal volume get my-llm-run28 /cpt/39b_local_1b/train.log -')
