"""모델(q8 GGUF)·색인·Space를 Hugging Face에 올린다. 이미 있는 저장소는 그대로 두고 파일만 갱신한다.
    .venv/bin/python -u harness/space/upload_hf.py model|index|space|embed|rerank|vectors|cards
2026-12-02 주인님 결정: 공개 저장소, sjmoon21 개인 계정, 색인 wiki_ko_20261001(3.2GB), 무료 CPU Space.
"""
import os
import subprocess
import sys
import tempfile

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
USER = 'sjmoon21'
MODEL_REPO, INDEX_REPO, SPACE_REPO = USER + '/sj-ko-400m-v4-gguf', USER + '/sj-ko-wiki-bm25-index', USER + '/sj-ko-harness'
GGUF_DIR = os.path.expanduser('~/ckpt_tmp/sft400_v4/gguf/q8')
INDEX_DIR = os.path.join(ROOT, 'harness', 'data', 'wiki_ko_20261001')
api = HfApi()


def upload_model():
    api.create_repo(MODEL_REPO, repo_type='model', private=False, exist_ok=True)
    ops = [CommitOperationAdd('README.md', os.path.join(HERE, 'MODEL_CARD.md'))]
    ops += [CommitOperationAdd(n, os.path.join(GGUF_DIR, n)) for n in ('sj-400m-v4-q8.gguf', 'sj-400m-v4-q8.meta.json')]
    print(api.create_commit(MODEL_REPO, ops, commit_message='SJ-ko 400M v4 q8_0 GGUF'))


def upload_index():
    api.create_repo(INDEX_REPO, repo_type='dataset', private=False, exist_ok=True)
    ops = [CommitOperationAdd('README.md', os.path.join(HERE, 'INDEX_CARD.md'))]
    ops += [CommitOperationAdd(n, os.path.join(INDEX_DIR, n)) for n in sorted(os.listdir(INDEX_DIR))]
    print(api.create_commit(INDEX_REPO, ops, repo_type='dataset', commit_message='wiki_ko_20261001 BM25 index'))


def upload_space():
    api.create_repo(SPACE_REPO, repo_type='space', space_sdk='docker', private=False, exist_ok=True)
    out = tempfile.mkdtemp(prefix='sj-space-')
    subprocess.run(['bash', os.path.join(HERE, 'stage.sh'), out], check=True)
    print(api.upload_folder(repo_id=SPACE_REPO, repo_type='space', folder_path=out, commit_message='harness + q8 GGUF Space'))


EMBED_REPO, RERANK_REPO, VECS_REPO = USER + '/sj-ko-embed-400m', USER + '/sj-ko-rerank-75m', USER + '/sj-ko-wiki-e400-vectors'


def _upload(repo, repo_type, card, files, msg):
    """(로컬 경로, 저장소 경로) 목록을 큰 파일부터 하나씩 올린다. 카드는 README.md로."""
    api.create_repo(repo, repo_type=repo_type, private=False, exist_ok=True)
    api.upload_file(path_or_fileobj=os.path.join(HERE, card), path_in_repo='README.md', repo_id=repo,
                    repo_type=repo_type, commit_message='README')
    for local, name in files:
        print('upload', repo, name, os.path.getsize(local), flush=True)
        print(api.upload_file(path_or_fileobj=local, path_in_repo=name, repo_id=repo, repo_type=repo_type,
                              commit_message=msg + ': ' + name), flush=True)


def upload_embed():
    _upload(EMBED_REPO, 'model', 'EMBED_CARD.md',
            [(os.path.join(ROOT, 'runs', '35_embed_400M_pilot', 'best.pt'), 'best.pt')], 'SJ-ko embed 400M')


def upload_rerank():
    _upload(RERANK_REPO, 'model', 'RERANK_CARD.md',
            [(os.path.join(ROOT, 'runs', '36_rerank_75M', 'best.pt'), 'best.pt')], 'SJ-ko rerank 75M')


def upload_vectors():
    d = os.path.join(ROOT, 'data', 'wikisum', 'e400')
    _upload(VECS_REPO, 'dataset', 'VECTORS_CARD.md',
            [(os.path.join(d, n), n) for n in ('meta.json', 'ids.npy', 'vecs.npy')], 'e400 document vectors')


def upload_cards():
    """기존 두 저장소의 README만 갱신한다."""
    api.upload_file(path_or_fileobj=os.path.join(HERE, 'MODEL_CARD.md'), path_in_repo='README.md',
                    repo_id=MODEL_REPO, commit_message='README: link retrieval models')
    api.upload_file(path_or_fileobj=os.path.join(HERE, 'INDEX_CARD.md'), path_in_repo='README.md',
                    repo_id=INDEX_REPO, repo_type='dataset', commit_message='README: link dense vectors')


if __name__ == '__main__':
    {'model': upload_model, 'index': upload_index, 'space': upload_space, 'embed': upload_embed,
     'rerank': upload_rerank, 'vectors': upload_vectors, 'cards': upload_cards}[sys.argv[1]]()
