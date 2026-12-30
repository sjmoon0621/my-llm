"""웹 데모 — 브라우저에서 모델과 대화

    .venv/bin/python src/serve.py --ckpt runs/07_260902_sft-identity-v2_6.3M/best.pt
    .venv/bin/python src/serve.py --ckpt runs/08_.../best.pt --base     # 사전학습 모델(이어쓰기)

    -> http://localhost:8000

의존성 없이 표준 라이브러리 `http.server`만 쓴다.
Flask/FastAPI를 넣으면 편하지만, 이 프로젝트는 "블랙박스 우회 금지"가 원칙이고
필요한 게 폼 하나 + 엔드포인트 하나뿐이라 표준 라이브러리로 충분하다.

나중에 텔레그램 봇을 붙일 때 `generate()` 함수를 그대로 재사용하면 된다.
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_moe import GPTv2MoE                                 # noqa: E402
from model_v2 import GPTv2                                    # noqa: E402
from train_gpt import GPT, CharTok                             # noqa: E402

STATE = {}

PAGE = """<!doctype html><meta charset="utf-8">
<title>{name}</title>
<style>
 :root{{--bg:#0f1115;--fg:#e6e6e6;--dim:#8b93a7;--acc:#6ea8fe;--card:#171a21}}
 @media(prefers-color-scheme:light){{:root{{--bg:#fafafa;--fg:#1a1a1a;--dim:#666;--card:#fff}}}}
 *{{box-sizing:border-box}}
 body{{margin:0;background:var(--bg);color:var(--fg);
   font:15px/1.7 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif}}
 .wrap{{max-width:760px;margin:0 auto;padding:32px 20px 80px}}
 h1{{font-size:20px;margin:0 0 4px}} .sub{{color:var(--dim);font-size:13px;margin-bottom:24px}}
 textarea{{width:100%;min-height:80px;padding:12px;border-radius:10px;resize:vertical;
   background:var(--card);color:var(--fg);border:1px solid #2a2f3a;font:inherit}}
 .row{{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:12px 0}}
 label{{font-size:12px;color:var(--dim)}}
 input[type=number]{{width:68px;padding:5px 7px;border-radius:6px;
   background:var(--card);color:var(--fg);border:1px solid #2a2f3a}}
 button{{padding:9px 20px;border:0;border-radius:8px;background:var(--acc);
   color:#08121f;font-weight:600;cursor:pointer;font-size:14px}}
 button:disabled{{opacity:.5;cursor:default}}
 pre{{background:var(--card);padding:16px;border-radius:10px;white-space:pre-wrap;
   word-break:break-word;min-height:60px;margin-top:16px;border:1px solid #2a2f3a}}
 .meta{{color:var(--dim);font-size:12px;margin-top:8px}}
</style>
<div class=wrap>
<h1>{name}</h1>
<div class=sub>{info}</div>
<textarea id=q placeholder="{ph}"></textarea>
<div class=row>
  <label>길이 <input type=number id=n value=250 min=10 max=1000></label>
  <label>temperature <input type=number id=t value=0.7 step=0.1 min=0.1 max=2></label>
  <label>top-k <input type=number id=k value=50 min=0 max=500></label>
  <label>반복억제 <input type=number id=r value=1.2 step=0.1 min=1 max=2></label>
  <button id=go>생성</button>
</div>
<pre id=out></pre>
<div class=meta id=meta></div>
</div>
<script>
const $=id=>document.getElementById(id);
async function run(){{
  const q=$('q').value.trim(); if(!q) return;
  $('go').disabled=true; $('out').textContent='...'; $('meta').textContent='';
  const t0=performance.now();
  try{{
    const r=await fetch('/generate',{{method:'POST',headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{prompt:q,n:+$('n').value,temp:+$('t').value,
                           top_k:+$('k').value,rep:+$('r').value}})}});
    const d=await r.json();
    $('out').textContent=d.text||('오류: '+d.error);
    const s=(performance.now()-t0)/1000;
    $('meta').textContent=`${{d.tokens}}토큰 · ${{s.toFixed(1)}}초 · ${{(d.tokens/s).toFixed(1)}} tok/s`
      +(d.stopped?' · <|endoftext|>에서 정지':'');
  }}catch(e){{ $('out').textContent='요청 실패: '+e; }}
  $('go').disabled=false;
}}
$('go').onclick=run;
$('q').addEventListener('keydown',e=>{{if((e.metaKey||e.ctrlKey)&&e.key==='Enter')run();}});
</script>"""


@torch.no_grad()
def generate(prompt, n=250, temp=0.7, top_k=50, rep=1.2):
    """텔레그램 봇에서도 그대로 쓸 수 있게 순수 함수로 둔다."""
    m, tok, dev, sp, T = (STATE['model'], STATE['tok'], STATE['dev'],
                          STATE['special'], STATE['block'])
    if sp:                                              # SFT 모델: 채팅 템플릿
        ids = [sp['user']] + tok.encode(prompt) + [sp['assistant']]
    else:                                               # 사전학습 모델: 이어쓰기
        ids = tok.encode(prompt) or [tok.eot_id]
    start = len(ids)
    idx = torch.tensor([ids], device=dev)
    stopped = False
    for _ in range(n):
        logits, _ = m(idx[:, -T:])
        lg = logits[:, -1, :]
        if rep != 1.0:
            # CTRL 방식: 음수 logit은 나누면 오히려 올라가므로 부호로 갈라 처리
            # ⚠️ **생성한 토큰만** 깎는다. 프롬프트까지 깎으면 지문에 있는 답을
            #    못 베껴 와서 RAG가 죽는다 (run24 실측: 페널티 1.2에서 "벨모라"를
            #    못 쓰고 "카렌시아"로 비틂). Ollama의 repeat_penalty는 프롬프트도
            #    깎으므로 RAG 용도에서는 1.0으로 둬야 한다.
            for t in set(idx[0, start:].tolist()):
                lg[0, t] = lg[0, t] * rep if lg[0, t] < 0 else lg[0, t] / rep
        lg = lg / max(1e-6, temp)
        unk = STATE.get('unk_ids')
        if unk:
            lg[0, unk] = -float('inf')          # <unk>를 품은 토큰 전부 (notes/17)
        if top_k:
            v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
            lg[lg < v[:, [-1]]] = -float('inf')
        nx = torch.multinomial(F.softmax(lg, -1), 1)
        idx = torch.cat((idx, nx), 1)
        if nx.item() == tok.eot_id:
            stopped = True
            break
    out = tok.decode(idx[0].tolist()[start:]).replace('<|endoftext|>', '')
    return out.strip(), idx.shape[1] - start, stopped


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        b = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype + '; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if urllib.parse.urlparse(self.path).path != '/':
            return self._send(404, '{"error":"not found"}')
        self._send(200, PAGE.format(**STATE['page']), 'text/html')

    def do_POST(self):
        if self.path != '/generate':
            return self._send(404, '{"error":"not found"}')
        try:
            n = int(self.headers.get('Content-Length', 0))
            req = json.loads(self.rfile.read(n) or b'{}')
            t0 = time.time()
            def num(key, default, cast):
                v = req.get(key)
                return default if v is None else cast(v)   # 빈 입력 칸 -> null
            text, ntok, stopped = generate(
                req.get('prompt', ''), num('n', 250, int),
                num('temp', 0.7, float), num('top_k', 50, int),
                num('rep', 1.2, float))
            print("  [{:.1f}s] {!r} -> {}토큰".format(
                time.time() - t0, req.get('prompt', '')[:30], ntok), flush=True)
            self._send(200, json.dumps(
                {"text": text, "tokens": ntok, "stopped": stopped}, ensure_ascii=False))
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False))

    def log_message(self, *a):
        pass                                            # 기본 접근 로그는 끈다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--host', default='127.0.0.1',
                    help='0.0.0.0 이면 같은 네트워크의 폰에서도 접속 가능')
    ap.add_argument('--name', default=None)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps'],
                    help="기본 cpu. 생성은 배치 1 x 토큰 1이라 행렬곱이 작아 "
                         "GPU 이점이 없고, 토큰마다 커널을 띄우는 비용이 더 크다. "
                         "11M 모델 실측: cpu 75 tok/s vs mps 6.5 tok/s "
                         "(훈련이 MPS를 쓰는 중이면 격차가 더 벌어진다)")
    ap.add_argument('--base', action='store_true',
                    help='채팅 템플릿 없이 이어쓰기 (사전학습 모델용)')
    a = ap.parse_args()

    dev = a.device if (a.device == 'cpu' or torch.backends.mps.is_available()) else 'cpu'
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    meta = ck.get('tokenizer')
    if meta is None:
        itos = ck['itos']
        tok = CharTok([itos[i] for i in range(1, len(itos))])
    elif meta['kind'] == 'bpe':
        tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    else:
        tok = CharTok(meta['vocab'][1:])

    # 체크포인트가 아키텍처를 들고 있다 (run 01~09는 키가 없어 v1으로 읽힌다)
    arch = ck['cfg'].get('arch', 'v1')
    if arch == 'v2_moe':
        m_cfg = dict(ck['cfg'])
        m_cfg['use_mtp'] = False
        m_cfg['mtp_weight'] = 0.0
        m_cfg['use_static_capacity'] = False
        model = GPTv2MoE(m_cfg, drop=0.0, init_weights=False).to(dev)
        sd = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in ck['model'].items()
            if not k.startswith('mtp.')
        }
        model.load_state_dict(sd, strict=True)
    else:
        model = (GPTv2 if arch == 'v2' else GPT)(ck['cfg'], drop=0.0).to(dev)
        model.load_state_dict(ck['model'])
    model.eval()

    sp = None if a.base else ck.get('special')
    cfg = ck['cfg']
    P = sum(q.numel() for q in model.parameters())
    name = a.name or os.path.basename(os.path.dirname(a.ckpt))
    unk_ids = tok.unk_ids            # id 0만이 아니라 <unk>를 품은 토큰 전부
    STATE.update(model=model, tok=tok, dev=dev, special=sp, block=cfg['block_size'],
                 unk_ids=unk_ids,
                 page=dict(name=name,
                           info="{:.2f}M · {}층 {}차원 · vocab {:,} · 문맥 {}토큰 · {}".format(
                               P / 1e6, cfg['n_layer'], cfg['n_embd'],
                               cfg['vocab_size'], cfg['block_size'],
                               "대화(SFT)" if sp else "이어쓰기(사전학습)"),
                           ph="질문을 입력하세요 (Cmd/Ctrl+Enter로 전송)" if sp
                              else "이어쓸 문장의 앞부분을 입력하세요"))

    print("{}  ({:.2f}M · {})".format(name, P / 1e6, "SFT" if sp else "base"))
    print("http://{}:{}".format('localhost' if a.host == '127.0.0.1' else a.host, a.port))
    if a.host == '0.0.0.0':
        print("  (같은 네트워크의 다른 기기에서도 접속 가능)")
    print("Ctrl+C 로 종료\n")
    HTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
