"""MLX 체크포인트 <-> PyTorch 체크포인트

    # MLX로 훈련한 걸 PyTorch로 (GGUF·기존 도구용)
    .venv/bin/python src/mlx_engine/convert.py --to-torch runs/13_mlx/best.npz

    # PyTorch로 훈련한 걸 MLX로 (이어서 훈련하거나 비교용)
    .venv/bin/python src/mlx_engine/convert.py --to-mlx runs/10_.../best.pt

────────────────────────────────────────────────────────────────
왜 이게 필수인가
────────────────────────────────────────────────────────────────
MLX로 훈련해도 **배포 경로는 PyTorch에 묶여 있다**:
    src/gguf_remap.py · src/to_gguf.py   -> state_dict를 받는다
    visualize/pick.py · viz.py · src/sft/test_identity.py -> torch.load

이 변환기가 그 다리다. 없으면 MLX 엔진은 "훈련은 되는데 아무것도 못 하는" 상태가 된다.

파라미터 이름·모양이 양쪽에서 같으므로(model.py 주석 참조) 값 복사가 전부다.
단 두 가지만 다르다:
  1. head.weight — PyTorch에는 tying 중복이 있고 MLX에는 없다
  2. 저장 형식   — .pt (pickle) vs .npz (mlx)
"""
import argparse
import json
import os

import numpy as np

META = ('cfg', 'tokenizer', 'chars_per_token', 'val', 'iter', 'best_val')


def torch_to_mlx(ck):
    """PyTorch 체크포인트 dict -> (파라미터 dict, 메타 dict)"""
    sd = ck['model']
    if 'head.bias' in sd:
        raise SystemExit("head_bias=True 모델은 MLX 엔진이 지원하지 않는다 "
                         "(run 01~07). head_bias=False 런만 변환된다.")
    w = {k: v.detach().cpu().float().numpy() for k, v in sd.items()
         if k != 'head.weight' and 'freqs_cis' not in k and 'tril' not in k}
    return w, {k: ck[k] for k in META if k in ck}


def mlx_to_torch(w, meta):
    """MLX 파라미터 dict -> PyTorch 체크포인트 dict"""
    import torch
    sd = {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in w.items()}
    sd['head.weight'] = sd['tok_emb.weight']            # tying 중복 복원
    out = dict(meta)
    out['model'] = sd
    out.setdefault('cfg', {})['arch'] = 'v2'
    return out


def save_npz(path, w, meta):
    import mlx.core as mx
    mx.save_safetensors(path, {k: mx.array(v) for k, v in w.items()},
                        metadata={'meta': json.dumps(meta, ensure_ascii=False)})


def load_npz(path):
    import mlx.core as mx
    w, md = mx.load(path, return_metadata=True)
    return w, json.loads(md.get('meta', '{}'))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--to-torch', metavar='CKPT.safetensors')
    g.add_argument('--to-mlx', metavar='CKPT.pt')
    p.add_argument('-o', '--out')
    a = p.parse_args()

    if a.to_mlx:
        import torch
        ck = torch.load(a.to_mlx, map_location='cpu', weights_only=False)
        w, meta = torch_to_mlx(ck)
        out = a.out or os.path.splitext(a.to_mlx)[0] + '.safetensors'
        save_npz(out, w, meta)
    else:
        import torch
        w, meta = load_npz(a.to_torch)
        out = a.out or os.path.splitext(a.to_torch)[0] + '.pt'
        torch.save(mlx_to_torch({k: np.array(v) for k, v in w.items()}, meta), out)

    n = sum(int(np.prod(np.asarray(v).shape)) for v in w.values())
    print("{} -> {}".format(a.to_mlx or a.to_torch, out))
    print("텐서 {}개 · 파라미터 {:,}".format(len(w), n))


if __name__ == '__main__':
    main()
