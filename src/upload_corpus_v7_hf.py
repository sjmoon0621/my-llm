"""corpus_v7 (20B) + base_400M + val_v6 + tokenizer 비공개 Hugging Face 업로드/검증 스크립트.

    # 1. 비공개 저장소 생성 및 25개 파일 순차 업로드 (재개 가능)
    .venv/bin/python -u src/upload_corpus_v7_hf.py

    # 2. 원격 크기 일치 여부만 검증
    .venv/bin/python -u src/upload_corpus_v7_hf.py --verify-only

설계 원칙:
  1. Privacy Gate: 업로드 전 `sjmoon21/corpus-v7-20b` (dataset)와
     `sjmoon21/moe-32e-cpt-ckpts` (model) 두 저장소 모두 `private=True`로 생성하고
     `repo_info(...).private is True`를 강제 검증한다. 비공개가 아니면 즉시 중단한다.
  2. Symlink 안전: `runs/28_400M_pretrain/best.pt`와 `data/cleaned/corpus_v7`가 외장 SSD
     (`/Volumes/T9`) 심볼릭 링크이므로 `os.path.realpath`로 실제 경로를 풀어 업로드한다.
  3. 재개 가능: 이미 원격에 동일 바이트 크기로 존재하는 파일은 건너뛰며(`(cached)`),
     실패 시 지수 백오프(10s→20s→40s→80s→160s)로 최대 5회 재시도한다.
"""
import argparse
import json
import os
import sys
import time

from huggingface_hub import HfApi


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-repo', default='sjmoon21/corpus-v7-20b')
    p.add_argument('--ckpt-repo', default='sjmoon21/moe-32e-cpt-ckpts')
    p.add_argument('--corpus-dir', default='data/cleaned/corpus_v7')
    p.add_argument('--base-ckpt', default='runs/28_400M_pretrain/best.pt')
    p.add_argument('--val-v6', default='data/cleaned/corpus_v6/tokens_val.bin')
    p.add_argument('--tokenizer', default='data/tokenizer/bpe_v6_32k.json')
    p.add_argument('--verify-only', action='store_true')
    return p.parse_args()


def ensure_private_repos(api, data_repo, ckpt_repo):
    """두 저장소를 private=True로 생성하고 실제로 비공개인지 즉시 검증한다."""
    for repo_id, rtype in ((data_repo, 'dataset'), (ckpt_repo, 'model')):
        api.create_repo(repo_id=repo_id, repo_type=rtype, private=True, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type=rtype)
        if getattr(info, 'private', False) is not True:
            raise RuntimeError(f'Privacy Gate 실패: {rtype} {repo_id} 가 private=True가 아닙니다! ({info.private!r})')
        print(f'[PRIVACY_OK] {rtype} {repo_id} private={info.private}', flush=True)


def build_manifest(args):
    """소형 메타/검증 파일 → base_400M → 20개 샤드 순으로 25개 업로드 목록을 만든다."""
    corpus_real = os.path.realpath(args.corpus_dir)
    split_path = os.path.join(corpus_real, 'split.json')
    if not os.path.exists(split_path):
        raise FileNotFoundError(f'split.json을 찾을 수 없습니다: {split_path}')
    meta = json.load(open(split_path, encoding='utf-8'))

    items = [
        ('split.json', split_path),
        (meta['val_file'], os.path.join(corpus_real, meta['val_file'])),
        ('bpe_v6_32k.json', os.path.realpath(args.tokenizer)),
        ('val_v6/tokens_val.bin', os.path.realpath(args.val_v6)),
        ('base_400M/best.pt', os.path.realpath(args.base_ckpt)),
    ]
    for s in meta['shards']:
        items.append((s, os.path.join(corpus_real, s)))

    manifest = []
    for rfilename, local_path in items:
        if not os.path.exists(local_path):
            raise FileNotFoundError(f'업로드 대상 파일 없음: {rfilename} -> {local_path}')
        manifest.append((rfilename, local_path, os.path.getsize(local_path)))
    return manifest


def fetch_remote_sizes(api, data_repo):
    info = api.repo_info(repo_id=data_repo, repo_type='dataset', files_metadata=True)
    sizes = {}
    for sib in (getattr(info, 'siblings', None) or []):
        if getattr(sib, 'size', None) is not None:
            sizes[sib.rfilename] = int(sib.size)
    return sizes


def main():
    args = parse_args()
    api = HfApi()
    who = api.whoami()
    print(f'[HF_AUTH] user={who.get("name", "unknown")}', flush=True)

    ensure_private_repos(api, args.data_repo, args.ckpt_repo)
    manifest = build_manifest(args)
    total_bytes = sum(sz for _, _, sz in manifest)
    print(f'[MANIFEST] {len(manifest)} files, {total_bytes / 1e9:.3f} GB -> {args.data_repo}', flush=True)

    remote_sizes = fetch_remote_sizes(api, args.data_repo)
    if args.verify_only:
        missing_or_mismatch = []
        for rfilename, _, local_size in manifest:
            rsize = remote_sizes.get(rfilename)
            if rsize == local_size:
                print(f'VERIFY_OK {rfilename} {local_size}', flush=True)
            else:
                print(f'VERIFY_MISS {rfilename} local={local_size} remote={rsize}', flush=True)
                missing_or_mismatch.append(rfilename)
        if missing_or_mismatch:
            sys.exit(1)
        print(f'ALL_VERIFIED {len(manifest)}/{len(manifest)}', flush=True)
        return

    uploaded_bytes = 0
    t_all = time.time()
    for idx, (rfilename, local_path, local_size) in enumerate(manifest, 1):
        if remote_sizes.get(rfilename) == local_size:
            uploaded_bytes += local_size
            print(f'UPLOADED_OK {rfilename} {local_size} (cached) [{idx}/{len(manifest)}]', flush=True)
            continue

        last_err = None
        for attempt in range(5):
            t0 = time.time()
            try:
                api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=rfilename,
                    repo_id=args.data_repo,
                    repo_type='dataset',
                    commit_message=f'Upload {rfilename} ({local_size} bytes)',
                )
                dt = max(1e-3, time.time() - t0)
                mbps = (local_size / 1e6) / dt
                uploaded_bytes += local_size
                print(f'UPLOADED_OK {rfilename} {local_size} ({dt:.1f}s, {mbps:.1f} MB/s) [{idx}/{len(manifest)}]', flush=True)
                last_err = None
                break
            except Exception as e:
                last_err = e
                wait_s = 10 * (2 ** attempt)
                print(f'[RETRY {attempt + 1}/5] {rfilename} 실패: {e} -> {wait_s}s 대기', flush=True)
                time.sleep(wait_s)
        if last_err is not None:
            raise RuntimeError(f'{rfilename} 업로드 5회 재시도 실패: {last_err}')

    final_sizes = fetch_remote_sizes(api, args.data_repo)
    for rfilename, _, local_size in manifest:
        rsize = final_sizes.get(rfilename)
        if rsize != local_size:
            raise RuntimeError(f'최종 크기 불일치: {rfilename} local={local_size} remote={rsize}')

    elapsed = time.time() - t_all
    print(f'ALL_VERIFIED {len(manifest)}/{len(manifest)} ({total_bytes / 1e9:.3f} GB in {elapsed / 60:.1f}m)', flush=True)


if __name__ == '__main__':
    main()
