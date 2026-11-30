"""run28 — 400M 사전학습을 Modal GPU에서 이어 간다 (Kaggle 노트북 run28_400m_kaggle.ipynb와 같은 설정).

    # 0) 한 번만: 클라이언트·로그인 (프로젝트 .venv와 분리)
    python3 -m venv ~/.venvs/modal && ~/.venvs/modal/bin/pip install modal && ~/.venvs/modal/bin/modal token new
    # 1) 볼륨(my-llm-run28)에 올리기: /corpus_v6/{tokens_train.bin,tokens_val.bin,split.json} · /tokenizer/bpe_v6_32k.json · /ckpt/{last.pt,best.pt,train.log}
    # 2) 속도 시범 — 별도 런 폴더에서 돌고 결과를 볼륨에 쓰지 않는다
    RUN28_GPU=H100 ~/.venvs/modal/bin/modal run colab/run28_modal.py --probe --minutes 12 --bs 8
    # 3) 본 학습 — /ckpt/last.pt에서 이어 가고, 저장될 때마다 /ckpt로 되돌려 쓴다
    RUN28_GPU=B200 ~/.venvs/modal/bin/modal run --detach colab/run28_modal.py --minutes 200 --bs 16
    #    로컬은 spawn만 하고 곧바로 끝난다. train.remote()로 기다리면 맥 네트워크가 잠깐 끊길 때 로컬이 예외로 죽고,
    #    예외로 끝난 로컬은 --detach여도 앱을 멈춘다 (2026-10-24 21:12, 10,024스텝에서 멈춤). 진행 로그는 /ckpt/modal.log.
    # 4) 받아오기: ~/.venvs/modal/bin/modal volume get my-llm-run28 /ckpt/last.pt <T9 경로>

감쇠(23,400~, notes/35): 1-sqrt로 3e-6까지, 고품질 50%(볼륨 /decay_v6/p1_tok/tokens_train.bin → 로컬 디스크), --stop-at 27790.
27,790부터는 문맥 4096 + p2_tok으로 바꿔야 하므로 여기서 멈춘다(그 구간은 따로 띄운다).
val은 --val-batch-size 2로 고정한다(Kaggle이 배치 2였다). 배치를 따르면 val 창이 달라져 6,500스텝 val이 3.080으로 튀었다(같은 창이면 정상).
설정이 Kaggle과 같은 이유: --grad-accum이 GPU 수와 무관한 전체 기준이라(train_gpt.py DDP 주석) H100 한 장에서도
스텝당 토큰(2048×256=52만)·데이터 순회 포인터·체크포인트 형식이 T4×2와 똑같다. 같은 스텝에서 같은 창을 읽는다.
코퍼스(15GB)는 볼륨에서 컨테이너 로컬 디스크로 먼저 복사한다 — 2048토큰 창을 무작위로 읽는데 네트워크 볼륨은 작은 무작위 읽기가 느리다.
tokens_train.bin(15.2GB)은 한 번에 올리면 `modal volume put`이 시간 초과로 실패해(2026-10-24, 1시간 39분 뒤) 1GB 조각으로 올린다:
/corpus_v6/train_parts/part_000.. + manifest.json(조각 순서·전체 크기·sha256). 컨테이너가 이어 붙이며 sha256을 확인하고, 다르면 학습 전에 멈춘다.
체크포인트 되돌려 쓰기: 학습은 로컬 디스크에 저장하고, 감시 스레드가 크기·수정 시각이 60초 동안 그대로인 파일만
볼륨에 .tmp로 복사 → 이름 바꾸기 → commit 한다. 저장 도중에 끊겨도 볼륨에는 마지막으로 완성된 파일이 남는다.
비용: H100 $0.001097/초(시간당 $3.95), B200 $0.001736/초($6.25) (2026-10-24 가격표).
실측(2026-10-24, 각 12분): H100 배치 8 → 4.0초/스텝, B200 배치 16 → 2.0초/스텝. GPU 비용/스텝 H100 $0.0044 · B200 $0.0035 → B200.
CPU·메모리도 청구된다(8코어·64GB면 시간당 약 $0.9) → 4코어·24GB로 줄였다 (코퍼스는 디스크 memmap이라 메모리를 많이 안 쓴다). 함수 timeout = --minutes + 40분. 크레딧 한도는 Modal 설정의 usage limit($30)·spend limit($0)로 막는다.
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
GPU = os.environ.get('RUN28_GPU', 'H100')
MINUTES = int(os.environ.get('RUN28_TIMEOUT_MIN', '480'))
RUN = '28_400M_pretrain'

app = modal.App('my-llm-run28')
vol = modal.Volume.from_name('my-llm-run28')
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch', 'numpy')
         .add_local_dir(os.path.join(ROOT, 'src'), '/root/my-llm/src',
                        ignore=['**/__pycache__/**', 'mlx_engine/**', 'crawler/**', 'sft/**']))

ARCH = '--arch v2 --n-layer 26 --n-embd 1024 --n-head 16 --block-size 2048 --untie --qk-norm --z-loss 1e-4'
OPT = '--lr 3e-4 --min-lr 3e-6 --decay-shape 1-sqrt --warmup 500 --schedule wsd --decay-frac 0.2 --dropout 0'
DECAY = '--decay-data data/cleaned/decay_v6/p1_tok/tokens_train.bin --decay-mix 0.5 --stop-at 27790'
COMMON = '--data data/cleaned/corpus_v6 {} {} --device cuda --amp on --compile --patience 100000 --progress plain --progress-every 1'.format(ARCH, OPT)
TOKENS_PER_STEP = 2048 * 256


def assemble_train(dst):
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


def sync_back(out, stop, synced):
    last_seen = {}
    while True:
        final = stop.is_set()
        for f in ('last.pt', 'best.pt', 'train.log', 'modal.log'):
            p = os.path.join(out, f)
            if not os.path.exists(p):
                continue
            st = os.stat(p)
            key = (st.st_size, st.st_mtime)
            settled = f.endswith('.log') or (last_seen.get(f) == key and time.time() - st.st_mtime > 60)
            if key != synced.get(f) and (final or settled):
                shutil.copy(p, '/vol/ckpt/{}.tmp'.format(f))
                os.replace('/vol/ckpt/{}.tmp'.format(f), '/vol/ckpt/{}'.format(f))
                vol.commit()
                synced[f] = key
                print('[sync] /ckpt/{} ← {:.2f}GB'.format(f, st.st_size / 1e9), flush=True)
            last_seen[f] = key
        if final:
            return
        time.sleep(30)


@app.function(image=image, gpu=GPU, volumes={'/vol': vol}, timeout=MINUTES * 60, cpu=4, memory=24576)
def train(minutes: int, bs: int, probe: bool):
    w = '/root/my-llm'
    os.chdir(w)
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    t0 = time.time()
    os.makedirs('data/cleaned/corpus_v6', exist_ok=True)
    os.makedirs('data/tokenizer', exist_ok=True)
    for f in ('tokens_val.bin', 'split.json'):
        shutil.copy('/vol/corpus_v6/' + f, 'data/cleaned/corpus_v6/' + f)
    assemble_train('data/cleaned/corpus_v6/tokens_train.bin')
    shutil.copy('/vol/tokenizer/bpe_v6_32k.json', 'data/tokenizer/')
    os.makedirs('data/cleaned/decay_v6/p1_tok', exist_ok=True)
    shutil.copy('/vol/decay_v6/p1_tok/tokens_train.bin', 'data/cleaned/decay_v6/p1_tok/tokens_train.bin')
    run = RUN + ('_modal_probe' if probe else '')
    out = 'runs/' + run
    os.makedirs(out, exist_ok=True)
    for f in ('last.pt', 'best.pt', 'train.log'):
        shutil.copy('/vol/ckpt/' + f, out)
    print('[setup] 복사 {:.0f}초 · {}'.format(time.time() - t0, subprocess.run(
        'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()), flush=True)

    cmd = ('python -u src/train_gpt.py --run {} {} --batch-size {} --grad-accum {} --epochs 2.0 --eval-interval 250 --eval-iters 20 '
           '--snap-interval 5000 --save-minutes 20 --max-minutes {} --resume --val-batch-size 2 {}').format(run, COMMON, bs, TOKENS_PER_STEP // (2048 * bs), minutes, DECAY)
    print('[cmd]', cmd, flush=True)
    stop = threading.Event()
    pulled = {f: (os.stat(os.path.join(out, f)).st_size, os.stat(os.path.join(out, f)).st_mtime) for f in ('last.pt', 'best.pt', 'train.log')}
    th = None if probe else threading.Thread(target=sync_back, args=(out, stop, pulled), daemon=True)
    if th:
        th.start()
    with open(out + '/modal.log', 'a') as log:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            log.flush()
            if any(k in line for k in ('step', '재개', '시간 한도', '감쇠', '--stop-at', 'Error', 'Traceback', 'CUDA', 'out of memory')) or '/29250' in line:
                print(line.rstrip(), flush=True)
        rc = p.wait()
    print('[done] 종료 코드 {} · 전체 {:.1f}분'.format(rc, (time.time() - t0) / 60), flush=True)
    if th:
        stop.set()
        th.join()
    return rc


@app.local_entrypoint()
def main(minutes: int = 12, bs: int = 8, probe: bool = False):
    assert minutes + 40 <= MINUTES, '--minutes + 40분이 함수 timeout(RUN28_TIMEOUT_MIN, 기본 480분)을 넘는다'
    print('GPU {} · bs {} · {}분 · {}'.format(GPU, bs, minutes, '시범(볼륨에 안 씀)' if probe else '본 학습(/ckpt로 되돌려 씀)'))
    call = train.spawn(minutes, bs, probe)
    print('띄움 · call', call.object_id, '· 진행은 /ckpt/modal.log, 끝은 modal app list의 stopped')
