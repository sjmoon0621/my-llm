"""코퍼스 v7 스트리밍 조립기 — 20B 한국어 지식 + 자연스러운 챗봇 CPT 전용 (notes/53)

    # 1. 빠른 10M 토큰 전체 파이프라인 드라이런 (~1분, 9개 원천·필터·중복제거·샤드 셔플 검증)
    .venv/bin/python -u src/build_cpt_v7.py --dry-run --out _workspace/test_cpt_v7 --workers 4

    # 2. 20B 전체 본 수집 (~40GB uint16, 1B × 20샤드, /Volumes/T9 여유 ~93GiB 내 스트리밍 처리)
    .venv/bin/python -u src/build_cpt_v7.py --out data/cleaned/corpus_v7 --workers 4

    # 3. 중단 시 이어달리기 (파일 단위 state.json + 256MB dedup_bloom.bin 자동 복원)
    .venv/bin/python -u src/build_cpt_v7.py --out data/cleaned/corpus_v7 --workers 4 --resume

────────────────────────────────────────────────────────────────
설계 요약 (50% 한국어 합성 / 35% 한국어 웹 / 10% 영어 교과서 / 5% v6 앵커)
────────────────────────────────────────────────────────────────
1. 원천 구성 (총 20.0B, 한국어 90% / 영어 10%, 수학·코드·<think> 추론 태그 제외):
   - 한국어 합성 (50%, 10.0B): FineWeb2-ko-synth (4.0B) · Cosmopedia-ko-synth (2.8B) ·
                               UltraFineWeb-ko-synth (2.2B, 한글≥0.65) · HAERAE-1.5B (1.0B)
   - 한국어 웹   (35%,  7.0B): fineweb-2 kor_Hang/train (chars≥400, score≥0.80, 한글≥0.55)
   - 영어 교과서 (10%,  2.0B): smollm-corpus cosmopedia-v2 (ascii 영문≥0.60)
   - v6 앵커     ( 5%,  1.0B): books_v6 (0.50B) · namu_v6 (0.36B) · wiki_v5 (0.14B)
     (v6 val=%40 문서는 제외해 평가셋 오염을 막고, books/namu는 균등 스트라이드 샘플링)

2. 메모리 256MB 고정 중복 차단 + 디스크 4GB 이내 임시 캐시:
   - corpus_v6 전체 3.93M 문서의 앞 200자(공백 제거) xxhash128 4-probe Bloom 필터(2^31 bits)를
     1회 생성해 `<out>/dedup_bloom.bin`에 저장하고, 신규 문서 및 문서 간 중복을 실시간 차단한다.
   - HF 파일(.parquet / .arrow)은 1개씩 내려받아 PyArrow 배치로 읽고 인코딩 후 즉시 삭제한다.
     (임시 저장소는 `<out>/_tmp`를 사용해 내장 SSD가 아닌 외장 T9 여유 공간을 쓴다.)

3. 1B 균등 샤딩 + 파일 단위 원자적 체크포인트 + 후처리 문서 셔플:
   - 모든 원천의 토큰을 N개 샤드(기본 20개)에 균등 분배한 뒤, 수집 완료 후 eot_id=1 경계로
     2GB 샤드를 메모리 맵 기반 <100MB 버퍼로 문서 단위 셔플해 WSD/중단 시에도 분포를 고르게 유지한다.
   - 소규모 finite 원천(예: HAERAE·wiki)에서 목표치 미달분이 생기면 마지막 top-up 원천
     (fineweb2_ko_synth)으로 자동 이월해 정확히 20.0B를 맞춘다.
"""
import argparse
from dataclasses import dataclass, field
import fnmatch
import json
from multiprocessing import Pool
import os
import re
import shutil
import struct
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE  # noqa: E402

TOK_PATH = 'data/tokenizer/bpe_v6_32k.json'
V6_SPLIT_PATH = 'data/cleaned/corpus_v6/split.json'
BLOOM_BITS = 1 << 31          # 2,147,483,648 bits = 256 MiB
BLOOM_MASK = BLOOM_BITS - 1
BLOOM_BYTES = BLOOM_BITS >> 3

BOILERPLATE_HINTS = (
    '회원가입', '로그인', '개인정보처리방침', 'Copyright',
    'All rights reserved', '메뉴바로가기', '본문바로가기',
)
HANGUL_RE = re.compile(r'[가-힣]')

_w_tok = None
_w_cfg = None


@dataclass
class SourceSpec:
    name: str
    kind: str            # 'hf' | 'local_jsonl'
    ratio: float
    repo_or_path: str
    hf_config: str = None
    file_glob: str = '*'
    min_chars: int = 200
    min_hangul: float = 0.0
    min_lang_score: float = 0.0
    min_ascii_alpha: float = 0.0
    web_clean: bool = False
    stride: int = 1
    bypass_v6_bloom: bool = False
    is_topup: bool = False


# 20.0B 목표 비율 (합계 정확히 1.000): fineweb2_ko_synth를 마지막에 두어 잔여 부족분 자동 보충
SOURCES = [
    SourceSpec(
        name='v6_books', kind='local_jsonl', ratio=0.025,
        repo_or_path='data/cleaned/books_v6/books.jsonl',
        min_chars=200, stride=4, bypass_v6_bloom=True,
    ),
    SourceSpec(
        name='v6_namu', kind='local_jsonl', ratio=0.018,
        repo_or_path='data/cleaned/namu_v6/namu.jsonl',
        min_chars=200, stride=1, bypass_v6_bloom=True,
    ),
    SourceSpec(
        name='v6_wiki', kind='local_jsonl', ratio=0.007,
        repo_or_path='data/cleaned/wiki_v5/wiki_ko.jsonl',
        min_chars=150, stride=1, bypass_v6_bloom=True,
    ),
    SourceSpec(
        name='haerae_synth_ko', kind='hf', ratio=0.050,
        repo_or_path='HAERAE-HUB/KOREAN-SyntheticText-1.5B',
        file_glob='*.parquet', min_chars=200, min_hangul=0.55,
    ),
    SourceSpec(
        name='cosmopedia_ko_synth', kind='hf', ratio=0.140,
        repo_or_path='KORMo-Team/Cosmopedia-ko-synth',
        file_glob='data-*.arrow', min_chars=200, min_hangul=0.50,
    ),
    SourceSpec(
        name='ultrafineweb_ko_synth', kind='hf', ratio=0.110,
        repo_or_path='KORMo-Team/UltraFineWeb-ko-synth',
        file_glob='data-*.arrow', min_chars=200, min_hangul=0.65,
    ),
    SourceSpec(
        name='fineweb2_ko_web', kind='hf', ratio=0.350,
        repo_or_path='HuggingFaceFW/fineweb-2', hf_config='kor_Hang',
        file_glob='data/kor_Hang/train/*.parquet',
        min_chars=400, min_hangul=0.55, min_lang_score=0.80, web_clean=True,
    ),
    SourceSpec(
        name='cosmopedia_en', kind='hf', ratio=0.100,
        repo_or_path='HuggingFaceTB/smollm-corpus', hf_config='cosmopedia-v2',
        file_glob='cosmopedia-v2/*.parquet',
        min_chars=300, min_ascii_alpha=0.60,
    ),
    SourceSpec(
        name='fineweb2_ko_synth', kind='hf', ratio=0.200,
        repo_or_path='KORMo-Team/FineWeb2-ko-synth',
        file_glob='data-*.arrow', min_chars=200, min_hangul=0.55, is_topup=True,
    ),
]


class BloomDedup:
    """256 MiB 고정 크기 4-probe xxhash128 Bloom 필터."""

    def __init__(self, path=None):
        if path and os.path.exists(path):
            with open(path, 'rb') as f:
                buf = bytearray(f.read())
            assert len(buf) == BLOOM_BYTES, f'invalid bloom size: {len(buf)}'
            self.buf = buf
        else:
            self.buf = bytearray(BLOOM_BYTES)

    @staticmethod
    def _key_bytes(text):
        norm = ''.join(text[:600].split())[:200]
        return norm.encode('utf-8', errors='ignore')

    def check_and_add(self, text):
        """이미 존재하면 True(중복)를 반환하고, 새 문서면 4개 비트를 세팅한 뒤 False를 반환."""
        key = self._key_bytes(text)
        if not key:
            return True
        h1, h2 = struct.unpack('<QQ', xxhash.xxh128_digest(key))
        buf = self.buf
        seen = True
        for i in range(4):
            bit = (h1 + i * h2) & BLOOM_MASK
            idx = bit >> 3
            mask = 1 << (bit & 7)
            if not (buf[idx] & mask):
                seen = False
                buf[idx] |= mask
        return seen

    def add_only(self, text):
        key = self._key_bytes(text)
        if not key:
            return
        h1, h2 = struct.unpack('<QQ', xxhash.xxh128_digest(key))
        buf = self.buf
        for i in range(4):
            bit = (h1 + i * h2) & BLOOM_MASK
            buf[bit >> 3] |= (1 << (bit & 7))

    def save(self, path):
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            f.write(self.buf)
        os.replace(tmp, path)


def seed_bloom_from_v6(bloom, v6_split_path=V6_SPLIT_PATH):
    """corpus_v6의 13개 JSONL 원천에서 앞 200자 지문을 추출해 Bloom 필터에 적재."""
    split = json.load(open(v6_split_path, encoding='utf-8'))
    sources = split['sources']
    t0 = time.time()
    n_docs = 0
    for src_path in sources:
        src_docs = 0
        with open(src_path, 'rb') as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = obj.get('text', '')
                if txt:
                    bloom.add_only(txt)
                    src_docs += 1
                    n_docs += 1
                if n_docs % 500_000 == 0:
                    print(f'  [bloom-v6] {n_docs:,} docs ({time.time() - t0:.1f}s)', flush=True)
        print(f'  [bloom-v6] {os.path.basename(src_path):<24} {src_docs:>9,} docs', flush=True)
    print(f'[bloom-v6] 완료: 총 {n_docs:,} 문서 ({time.time() - t0:.1f}s)', flush=True)


def _worker_init(tok_path):
    global _w_tok
    _w_tok = BPE.load(tok_path)


def _passes_quality(text, fcfg):
    """워커 내부에서 4코어 병렬로 수행되는 본문 정제 필터."""
    n = len(text)
    if n < fcfg['min_chars'] or n > 250_000:
        return 'len'
    if '<think>' in text or '</think>' in text or '<|think|>' in text:
        return 'think'

    min_ko = fcfg['min_hangul']
    min_en = fcfg['min_ascii_alpha']
    if min_ko > 0 or min_en > 0:
        # 장문에서도 앞·중간·뒤를 균일하게 표본 검사해 100KB 문서 regex 비용 절감
        if n <= 3000:
            sample = text
        else:
            sample = text[:1000] + text[n // 2 - 500:n // 2 + 500] + text[-1000:]
        non_ws = ''.join(sample.split())
        if not non_ws:
            return 'empty'
        if min_ko > 0:
            ko_cnt = len(HANGUL_RE.findall(non_ws))
            if ko_cnt / len(non_ws) < min_ko:
                return 'hangul'
        if min_en > 0:
            en_cnt = sum(1 for ch in non_ws if ('a' <= ch <= 'z' or 'A' <= ch <= 'Z'))
            if en_cnt / len(non_ws) < min_en:
                return 'ascii'

    if fcfg['web_clean']:
        head = text[:500]
        if sum(1 for kw in BOILERPLATE_HINTS if kw in head) >= 2:
            return 'boilerplate'
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 12:
            uniq = len(set(lines))
            if uniq / len(lines) < 0.65:
                return 'rep_lines'

    return 'ok'


def _encode_batch(task):
    texts, fcfg = task
    eot = np.uint16(_w_tok.eot_id)
    out = []
    drops = {}
    chars = 0
    for txt in texts:
        reason = _passes_quality(txt, fcfg)
        if reason != 'ok':
            drops[reason] = drops.get(reason, 0) + 1
            continue
        ids = np.fromiter(_w_tok.encode(txt), dtype=np.uint16)
        ids = np.append(ids, eot)
        out.append(ids.tobytes())
        chars += len(txt)
    if len(_w_tok._cache) > 200_000:
        _w_tok._cache.clear()
    return out, chars, drops


def iter_hf_file_batches(local_path, spec, batch_size=4096):
    """다운로드된 .parquet 또는 .arrow 파일에서 PyArrow 배치를 yield."""
    cols = ['text']
    if spec.min_lang_score > 0:
        cols.append('language_score')

    if local_path.endswith('.parquet'):
        pf = pq.ParquetFile(local_path)
        avail = set(pf.schema_arrow.names)
        read_cols = [c for c in cols if c in avail]
        for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
            yield batch
    else:
        with open(local_path, 'rb') as f:
            magic = f.read(6)
        mm = pa.memory_map(local_path, 'r')
        try:
            if magic == b'ARROW1':
                reader = pa.ipc.open_file(mm)
                for i in range(reader.num_record_batches):
                    b = reader.get_batch(i)
                    yield b
            else:
                reader = pa.ipc.open_stream(mm)
                for b in reader:
                    yield b
        finally:
            mm.close()


def batch_texts_from_arrow(batch, spec):
    """PyArrow RecordBatch에서 조건부 컬럼 필터(language_score, min_chars)를 통과한 text 목록 반환."""
    names = batch.schema.names
    if 'text' not in names:
        return [], 0
    texts_col = batch.column(names.index('text')).to_pylist()
    scores = None
    if spec.min_lang_score > 0 and 'language_score' in names:
        scores = batch.column(names.index('language_score')).to_pylist()

    kept = []
    pre_dropped = 0
    for i, t in enumerate(texts_col):
        if not isinstance(t, str) or len(t) < spec.min_chars:
            pre_dropped += 1
            continue
        if scores is not None:
            sc = scores[i]
            if sc is None or float(sc) < spec.min_lang_score:
                pre_dropped += 1
                continue
        kept.append(t)
    return kept, pre_dropped


def iter_streaming_batches(spec, batch_size=2048):
    """--dry-run 전용: 대용량 Parquet 전체 다운로드 없이 스트리밍으로 앞부분만 배치 공급."""
    ds = load_dataset(spec.repo_or_path, spec.hf_config, split='train', streaming=True)
    buf = []
    pre_drop = 0
    for row in ds:
        t = row.get('text')
        if not isinstance(t, str) or len(t) < spec.min_chars:
            pre_drop += 1
            continue
        if spec.min_lang_score > 0:
            sc = row.get('language_score')
            if sc is None or float(sc) < spec.min_lang_score:
                pre_drop += 1
                continue
        buf.append(t)
        if len(buf) >= batch_size:
            yield buf, pre_drop
            buf, pre_drop = [], 0
    if buf:
        yield buf, pre_drop


def iter_local_jsonl_batches(spec, batch_size=64, max_batch_chars=250_000):
    """v6 JSONL 앵커 읽기: %40 val 문서 제외(오염 방지) + 균등 stride 샘플링."""
    buf = []
    buf_chars = 0
    pre_drop = 0
    line_idx = 0
    nonval_idx = 0
    with open(spec.repo_or_path, 'rb') as f:
        for line in f:
            if not line.strip():
                continue
            # corpus_v6에서는 k % 40 == 0 문서를 tokens_val.bin으로 보냈음
            if line_idx % 40 == 0:
                line_idx += 1
                continue
            line_idx += 1
            if spec.stride > 1 and (nonval_idx % spec.stride != 0):
                nonval_idx += 1
                continue
            nonval_idx += 1
            t = json.loads(line).get('text', '')
            if not isinstance(t, str) or len(t) < spec.min_chars:
                pre_drop += 1
                continue
            buf.append(t)
            buf_chars += len(t)
            if len(buf) >= batch_size or buf_chars >= max_batch_chars:
                yield buf, pre_drop
                buf, buf_chars, pre_drop = [], 0, 0
    if buf:
        yield buf, pre_drop


def list_hf_files(api, spec):
    all_files = api.list_repo_files(spec.repo_or_path, repo_type='dataset')
    matched = sorted(f for f in all_files if fnmatch.fnmatch(f, spec.file_glob))
    assert matched, f'{spec.name}: {spec.repo_or_path} ({spec.file_glob}) 일치 파일 없음'
    return matched


def atomic_write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def shuffle_shard_docs(shard_path, eot_id, seed):
    """eot_id=1 경계로 2GB uint16 샤드를 메모리 <100MB로 문서 단위 셔플."""
    nbytes = os.path.getsize(shard_path)
    if nbytes == 0:
        return 0
    n_tok = nbytes // 2
    arr = np.memmap(shard_path, dtype=np.uint16, mode='r')
    ends_list = []
    chunk = 50_000_000
    for s in range(0, n_tok, chunk):
        e = min(s + chunk, n_tok)
        hits = np.flatnonzero(arr[s:e] == eot_id)
        if hits.size:
            ends_list.append(hits.astype(np.int64) + s)
    if not ends_list:
        del arr
        return 0
    ends = np.concatenate(ends_list)
    starts = np.empty_like(ends)
    starts[0] = 0
    if ends.size > 1:
        starts[1:] = ends[:-1] + 1

    rng = np.random.default_rng(seed)
    perm = rng.permutation(ends.size)
    tmp_path = shard_path + '.shuf.tmp'
    buf_limit = 8_000_000  # ~16MB buffer
    with open(tmp_path, 'wb') as out:
        chunks = []
        acc = 0
        for idx in perm:
            sl = arr[int(starts[idx]):int(ends[idx]) + 1]
            chunks.append(np.asarray(sl))
            acc += sl.size
            if acc >= buf_limit:
                out.write(np.concatenate(chunks).tobytes())
                chunks.clear()
                acc = 0
        if chunks:
            out.write(np.concatenate(chunks).tobytes())
    del arr
    os.replace(tmp_path, shard_path)
    return int(ends.size)


def make_fcfg(spec):
    return {
        'min_chars': spec.min_chars,
        'min_hangul': spec.min_hangul,
        'min_ascii_alpha': spec.min_ascii_alpha,
        'web_clean': spec.web_clean,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/cleaned/corpus_v7')
    ap.add_argument('--target-b', type=float, default=20.0, help='목표 총 train 토큰 (B 단위)')
    ap.add_argument('--n-shards', type=int, default=20, help='train 샤드 수 (20B -> 샤드당 1B)')
    ap.add_argument('--val-tokens', type=int, default=20_000_000, help='val_v7 목표 토큰 상한')
    ap.add_argument('--val-every', type=int, default=500, help='N편 중 1편 val_v7 할당')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--stream', action='store_true', help='HF 파일 다운로드 대신 streaming=True 사용')
    ap.add_argument('--skip-v6-seed', action='store_true', help='v6 Bloom 초기 적재 건너뛰기')
    ap.add_argument('--no-shuffle', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='10M 토큰 · 2샤드 · 스트리밍 빠른 검증')
    args = ap.parse_args()

    if args.dry_run:
        args.target_b = 0.01
        args.n_shards = 2
        args.val_tokens = 200_000
        args.val_every = 20
        args.stream = True
        args.skip_v6_seed = True

    total_target = int(round(args.target_b * 1_000_000_000))
    os.makedirs(args.out, exist_ok=True)
    tmp_dir = os.path.join(args.out, '_tmp')
    os.makedirs(tmp_dir, exist_ok=True)

    tok = BPE.load(TOK_PATH)
    assert len(tok.vocab) < 65536
    eot_id = tok.eot_id

    bloom_path = os.path.join(args.out, 'dedup_bloom.bin')
    state_path = os.path.join(args.out, 'state.json')
    val_path = os.path.join(args.out, 'val_v7.bin')
    shard_paths = [os.path.join(args.out, f'shard_{i:02d}.bin') for i in range(args.n_shards)]

    if args.resume and os.path.exists(state_path):
        state = json.load(open(state_path, encoding='utf-8'))
        bloom = BloomDedup(bloom_path if os.path.exists(bloom_path) else None)
        # 커밋된 오프셋 이후 잘린 꼬리 바이트 복구
        for i, sp in enumerate(shard_paths):
            with open(sp, 'r+b') as f:
                f.truncate(state['shard_bytes'][i])
        with open(val_path, 'r+b') as f:
            f.truncate(state['val_bytes'])
        print(f"[resume] 누적 train={state['total_train_tok']:,}, val={state['val_tok']:,}", flush=True)
    else:
        bloom = BloomDedup(None)
        if not args.skip_v6_seed:
            print('[init] corpus_v6 중복 제거용 Bloom 필터(256MB) 적재 중...', flush=True)
            seed_bloom_from_v6(bloom)
            bloom.save(bloom_path)
        for sp in shard_paths + [val_path]:
            open(sp, 'wb').close()
        state = {
            'total_train_tok': 0,
            'val_tok': 0,
            'val_docs': 0,
            'shard_bytes': [0] * args.n_shards,
            'val_bytes': 0,
            'next_shard': 0,
            'shortfall': 0,
            'done_sources': [],
            'file_cursor': {},
            'per_source': {},
        }
        atomic_write_json(state_path, state)

    shard_fhs = [open(sp, 'r+b') for sp in shard_paths]
    for i, fh in enumerate(shard_fhs):
        fh.seek(state['shard_bytes'][i])
    val_fh = open(val_path, 'r+b')
    val_fh.seek(state['val_bytes'])

    api = HfApi()
    t0 = time.time()
    next_shard = int(state['next_shard'])

    print(f'[build_cpt_v7] 목표={total_target:,} tok · 샤드={args.n_shards} · 워커={args.workers} · '
          f'모드={"streaming" if args.stream else "hf_hub_download"}', flush=True)

    with Pool(args.workers, initializer=_worker_init, initargs=(TOK_PATH,)) as pool:
        for spec in SOURCES:
            if spec.name in state['done_sources']:
                continue
            src_target = int(round(total_target * spec.ratio))
            src_val_cap = max(1, int(round(args.val_tokens * spec.ratio)))
            if spec.is_topup and state['shortfall'] > 0:
                print(f'  [topup] {spec.name}: 미달 이월 +{state["shortfall"]:,} tok 추가', flush=True)
                src_target += state['shortfall']
                state['shortfall'] = 0

            if spec.kind == 'local_jsonl' or spec.name not in state['per_source']:
                state['per_source'][spec.name] = {
                    'target_tok': src_target, 'train_tok': 0, 'val_tok': 0,
                    'docs': 0, 'chars': 0, 'dup_drops': 0, 'filter_drops': {},
                }
            st = state['per_source'][spec.name]
            st['target_tok'] = src_target
            fcfg = make_fcfg(spec)

            def consume_raw_batches(raw_iter):
                nonlocal next_shard
                # 소규모 작업 단위로 묶어 workers에 병렬 투입
                sub_batches = []
                batch_chunk = 32 if spec.kind == 'local_jsonl' else 128

                def flush_sub_batches():
                    nonlocal next_shard
                    if not sub_batches:
                        return
                    for doc_bytes_list, chars, drops in pool.imap(_encode_batch, sub_batches):
                        st['chars'] += chars
                        for k_d, v_d in drops.items():
                            st['filter_drops'][k_d] = st['filter_drops'].get(k_d, 0) + v_d
                        for b in doc_bytes_list:
                            n_tok_doc = len(b) // 2
                            if st['train_tok'] >= src_target:
                                break
                            st['docs'] += 1
                            if (st['val_tok'] < src_val_cap
                                    and state['val_tok'] < args.val_tokens
                                    and (st['docs'] % args.val_every == 0)):
                                val_fh.write(b)
                                st['val_tok'] += n_tok_doc
                                state['val_tok'] += n_tok_doc
                                state['val_docs'] += 1
                                state['val_bytes'] += len(b)
                            else:
                                shard_fhs[next_shard].write(b)
                                state['shard_bytes'][next_shard] += len(b)
                                next_shard = (next_shard + 1) % args.n_shards
                                st['train_tok'] += n_tok_doc
                                state['total_train_tok'] += n_tok_doc
                    sub_batches.clear()

                for raw_texts, pre_drop in raw_iter:
                    if pre_drop:
                        st['filter_drops']['pre'] = st['filter_drops'].get('pre', 0) + pre_drop
                    unique_texts = []
                    for txt in raw_texts:
                        if spec.bypass_v6_bloom:
                            unique_texts.append(txt)
                        else:
                            if bloom.check_and_add(txt):
                                st['dup_drops'] += 1
                            else:
                                unique_texts.append(txt)
                    for i in range(0, len(unique_texts), batch_chunk):
                        sub_batches.append((unique_texts[i:i + batch_chunk], fcfg))
                        if len(sub_batches) >= args.workers * 2:
                            flush_sub_batches()
                            if st['train_tok'] >= src_target:
                                return
                    flush_sub_batches()
                    if st['train_tok'] >= src_target:
                        return

            print(f'\n==> [{spec.name}] 목표 {src_target:,} tok (ratio={spec.ratio:.3f})', flush=True)
            t_src = time.time()

            if spec.kind == 'local_jsonl':
                consume_raw_batches(iter_local_jsonl_batches(spec))
            elif args.stream:
                consume_raw_batches(iter_streaming_batches(spec))
            else:
                files = list_hf_files(api, spec)
                start_idx = int(state['file_cursor'].get(spec.name, 0))
                for f_idx in range(start_idx, len(files)):
                    if st['train_tok'] >= src_target:
                        break
                    fn = files[f_idx]
                    local_p = hf_hub_download(
                        repo_id=spec.repo_or_path,
                        filename=fn,
                        repo_type='dataset',
                        local_dir=tmp_dir,
                    )
                    try:
                        def _file_iter():
                            for batch in iter_hf_file_batches(local_p, spec):
                                kept, pre_d = batch_texts_from_arrow(batch, spec)
                                if kept or pre_d:
                                    yield kept, pre_d
                        consume_raw_batches(_file_iter())
                    finally:
                        if os.path.exists(local_p):
                            os.remove(local_p)

                    state['file_cursor'][spec.name] = f_idx + 1
                    state['next_shard'] = next_shard
                    for fh in shard_fhs:
                        fh.flush()
                    val_fh.flush()
                    if not args.skip_v6_seed:
                        bloom.save(bloom_path)
                    atomic_write_json(state_path, state)
                    elapsed_s = max(time.time() - t0, 1e-6)
                    print(f'  [{spec.name}] file {f_idx+1}/{len(files)} ({os.path.basename(fn)}) · '
                          f'src={st["train_tok"]:,}/{src_target:,} · 전체={state["total_train_tok"]:,} '
                          f'({state["total_train_tok"]/elapsed_s/1e3:.0f}k tok/s)', flush=True)

            if st['train_tok'] < src_target:
                short = src_target - st['train_tok']
                state['shortfall'] += short
                print(f'  [주의] {spec.name} 목표 대비 -{short:,} 부족 → top-up으로 이월', flush=True)

            state['done_sources'].append(spec.name)
            state['next_shard'] = next_shard
            for fh in shard_fhs:
                fh.flush()
            val_fh.flush()
            atomic_write_json(state_path, state)
            print(f'==> [{spec.name}] 완료: {st["train_tok"]:,} tok ({time.time() - t_src:.1f}s), '
                  f'dup_drop={st["dup_drops"]:,}, filter_drop={st["filter_drops"]}', flush=True)

    for fh in shard_fhs:
        fh.close()
    val_fh.close()
    if not args.skip_v6_seed:
        bloom.save(bloom_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    shard_docs = []
    if not args.no_shuffle:
        print(f'\n[shuffle] {args.n_shards}개 샤드 문서 단위 셔플 시작...', flush=True)
        for i, sp in enumerate(shard_paths):
            nd = shuffle_shard_docs(sp, eot_id, args.seed + i)
            shard_docs.append(nd)
            print(f'  shard_{i:02d}.bin: {nd:,} docs ({os.path.getsize(sp)/1e6:.1f} MB)', flush=True)
    else:
        shard_docs = [0] * args.n_shards

    tot_tr = sum(os.path.getsize(sp) // 2 for sp in shard_paths)
    tot_va = os.path.getsize(val_path) // 2
    tot_chars = sum(v['chars'] for v in state['per_source'].values())
    elapsed = max(time.time() - t0, 1e-6)

    split_meta = {
        'tokenizer': TOK_PATH,
        'vocab_size': len(tok.vocab),
        'format': 'sharded-bin-uint16',
        'n_shards': args.n_shards,
        'shards': [os.path.basename(sp) for sp in shard_paths],
        'shard_tokens': [os.path.getsize(sp) // 2 for sp in shard_paths],
        'shard_docs': shard_docs,
        'val_file': 'val_v7.bin',
        'n_train_tokens': tot_tr,
        'n_val_tokens': tot_va,
        'n_val_docs': state['val_docs'],
        'chars_per_token': tot_chars / max(tot_tr + tot_va, 1),
        'elapsed_sec': round(elapsed, 2),
        'tok_per_sec': round((tot_tr + tot_va) / elapsed, 1),
        'per_source': state['per_source'],
        'special': {t: tok.stoi[t] for t in tok.vocab[-7:]},
    }
    atomic_write_json(os.path.join(args.out, 'split.json'), split_meta)

    print('\n' + '=' * 78)
    print(f'{"원천":<24} {"목표 토큰":>13} {"실제 토큰":>13} {"비중":>7} {"중복제거":>10}')
    for spec in SOURCES:
        st = state['per_source'].get(spec.name, {})
        tr = st.get('train_tok', 0)
        print(f'{spec.name:<24} {st.get("target_tok", 0):>13,} {tr:>13,} '
              f'{(tr / max(tot_tr, 1) * 100):>6.2f}% {st.get("dup_drops", 0):>10,}')
    print('-' * 78)
    print(f'완료: train {tot_tr:,} · val {tot_va:,} · {split_meta["chars_per_token"]:.3f} 자/토큰 · '
          f'{elapsed/60:.2f}분 ({split_meta["tok_per_sec"]/1e3:.0f}k tok/s)')


if __name__ == '__main__':
    main()
