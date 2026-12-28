"""molab (RTX PRO 6000 96GB) / H100 / A100용 400M → 32E Top-4 + MTP 본 학습 런처

클라우드 컨테이너(molab / RunPod 등)는 임시 디스크가 작을 수 있으므로,
  1) 모델은 `base_400M` (`1.58 GB`)만 올려두고 실행 시작 시 메모리에서 즉시 32E (`2.14B`)로 업사이클링
  2) `corpus_v7` (`40 GB`)은 `--hf-data-repo`에서 **한 번에 최대 2샤드(`~4 GB`)씩** 받아 순환 소비
  3) WSD 스케줄로 매 `2.5B`마다 스냅샷을 남기므로 할당량 소진 시 `snap_10.0B.pt` 등에서
     `--decay-only`로 즉시 완결 모델 + GGUF를 뽑을 수 있다.

사용 예:
    # A. 20B 전체 본 학습 (또는 max-minutes로 세션 단위 이어달리기)
    python -u colab/molab_train_moe_400m.py \
      --init-dense base_400M_best.pt \
      --hf-data-repo sjmoon21/corpus-v7-20b \
      --hf-sync-repo sjmoon21/moe-32e-cpt-ckpts \
      --run runs/54_moe_32e_cpt_20b

    # B. 같은 GPU 세션 끊김 후 재개 (옵티마이저 포함)
    python -u colab/molab_train_moe_400m.py \
      --hf-data-repo sjmoon21/corpus-v7-20b \
      --run runs/54_moe_32e_cpt_20b --resume

    # B-2. Kaggle TPU <-> molab 교차 장치 이어달리기 (latest_weights.pt + 커서 자동 복원)
    python -u colab/molab_train_moe_400m.py \
      --init-moe latest_weights.pt --resume-cursor auto --re-warmup 50 \
      --hf-data-repo sjmoon21/corpus-v7-20b \
      --hf-sync-repo sjmoon21/moe-32e-cpt-ckpts \
      --run runs/54_moe_32e_cpt_20b

    # C. Stable 스냅샷(예: 10B)에서 2B Decay + Bias Cooldown만 분기 완결
    python -u colab/molab_train_moe_400m.py \
      --init-moe runs/54_moe_32e_cpt_20b/snap_10.00B.pt \
      --hf-data-repo sjmoon21/corpus-v7-20b \
      --run runs/54_moe_32e_10b_decay --decay-only --total-tokens 2000000000
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
TRAIN_SCRIPT = os.path.join(ROOT, 'src', 'train_moe_cpt.py')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='runs/54_moe_32e_cpt_20b')
    p.add_argument('--init-dense', default='')
    p.add_argument('--init-moe', default='')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--resume-cursor', default='')
    p.add_argument('--re-warmup', type=int, default=50)
    p.add_argument('--data', default='data/cleaned/corpus_v7')
    p.add_argument('--hf-data-repo', default='')
    p.add_argument('--hf-cache-dir', default='/tmp/corpus_v7_hf')
    p.add_argument('--hf-sync-repo', default='')
    p.add_argument('--val-v6', default='')
    p.add_argument('--total-tokens', type=int, default=20_000_000_000)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--min-lr', type=float, default=1.5e-5)
    p.add_argument('--decay-only', action='store_true')
    p.add_argument('--max-minutes', type=float, default=0.0)
    p.add_argument('--adam8bit', action='store_true')
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--dry-run-cmd', action='store_true', help='실행하지 않고 실제 명령만 출력')
    a = p.parse_args()

    cmd = [
        sys.executable, '-u', TRAIN_SCRIPT,
        '--run', a.run,
        '--n-experts', '32', '--top-k', '4', '--h-exp', '768', '--w-down-scale', '4.0',
        '--use-mtp', '--mtp-weight', '0.1', '--aux-coef', '0.02', '--router-z-coef', '1e-3',
        '--block-size', '2048', '--bs', str(a.bs), '--grad-accum', str(a.grad_accum),
        '--total-tokens', str(a.total_tokens), '--lr', str(a.lr), '--min-lr', str(a.min_lr),
        '--warmup', '1000', '--decay-frac', '0.15', '--decay-shape', '1-sqrt',
        '--dtype', 'bf16', '--save-dtype', 'bf16', '--grouped-mm', '--grad-ckpt',
        '--eval-every', '250', '--save-every', '500', '--snap-tokens', '2500000000',
    ]
    if not a.no_compile:
        cmd.append('--compile')
    if a.adam8bit:
        cmd.append('--adam8bit')
    if a.resume:
        cmd.append('--resume')
    elif a.init_dense:
        cmd.extend(['--init-dense', a.init_dense])
    elif a.init_moe:
        cmd.extend(['--init-moe', a.init_moe])
        if a.resume_cursor:
            cmd.extend(['--resume-cursor', a.resume_cursor, '--re-warmup', str(a.re_warmup)])
    else:
        p.error('--init-dense, --init-moe, 또는 --resume 중 하나가 필요합니다')

    if a.decay_only:
        cmd.append('--decay-only')
    if a.hf_data_repo:
        cmd.extend(['--hf-data-repo', a.hf_data_repo, '--hf-cache-dir', a.hf_cache_dir])
    else:
        cmd.extend(['--data', a.data])
    if a.val_v6:
        cmd.extend(['--val-v6', a.val_v6])
    if a.hf_sync_repo:
        cmd.extend(['--hf-sync-repo', a.hf_sync_repo])
    if a.max_minutes > 0:
        cmd.extend(['--max-minutes', str(a.max_minutes)])

    print('Launch cmd:\n ', ' '.join(cmd), flush=True)
    if a.dry_run_cmd:
        return
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
