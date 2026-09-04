"""토큰 직접 고르기 — 사람이 매 스텝 다음 토큰을 선택한다

    .venv/bin/python visualize/pick.py --ckpt runs/11_260903_sft-identity-v2_6.2M/best.pt
    -> http://localhost:8010

────────────────────────────────────────────────────────────────
왜 이게 의미가 있나 — SFT가 구조적으로 못 하는 일
────────────────────────────────────────────────────────────────
SFT는 **정답 문맥이 주어진 상태**에서만 훈련한다(teacher forcing).
그래서 모델이 생성 중에 `에너지 공급`을 15번 반복하는 그런 상태에 빠졌을 때
**어떻게 빠져나오는지는 배운 적이 없다.** 그 상태가 훈련 데이터에 없기 때문이다.

사람이 토큰을 고르면 **모델이 실제로 방문한 상태에서의 교정**이 데이터가 된다.
이것이 DAgger(Dataset Aggregation) 계열의 핵심이고, 오프라인 SFT로는 원리적으로 안 된다.

────────────────────────────────────────────────────────────────
⚠️ 노동량 (run 11 실측)
────────────────────────────────────────────────────────────────
1위 확률이 0.9 미만인 토큰이 **86%**다. 즉 대부분의 자리에서 모델이 갈팡질팡한다.

  임계 0.5로 느슨하게 잡아도  답변당 112회 선택 · 100개 만들면 9.3시간

우리 SFT 데이터가 33,741쌍이다. 같은 규모를 손으로 만들려면 3,100시간.
-> **대량 학습용이 아니라 진단 도구**로 보는 게 맞다.
   RLHF/DPO가 답변 단위 비교(답변당 1회)를 쓰는 이유가 이것이다.

────────────────────────────────────────────────────────────────
⚠️ 즉시 학습(--allow-train)에 대하여
────────────────────────────────────────────────────────────────
기울기 한 스텝을 바로 적용하는 것은 쉽다. 문제는 효과와 위험이다.

  lr이 낮으면  -> 몇 개 예시로는 아무 변화가 없다
  lr이 높으면  -> 그 몇 문장에 과적합해 나머지 능력이 망가진다 (catastrophic forgetting)
  val이 없으니 -> 좋아졌는지 나빠졌는지 판단할 수가 없다

그래서 **수집이 기본**이고 즉시 학습은 명시적으로 켜야 한다.
학습 직전에 스냅샷을 자동으로 떠서 언제든 되돌릴 수 있게 했다.
"""
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from bpe import BPE                                            # noqa: E402
from train_gpt import GPT, CharTok                             # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

S = {}
IGNORE = -100
SAVE = "data/sft/human_picks.jsonl"

PAGE = """<!doctype html><meta charset="utf-8"><title>토큰 고르기</title>
<style>
:root{--bg:#0f1115;--fg:#e6e6e6;--dim:#8b93a7;--card:#171a21;--line:#2a2f3a;--acc:#6ea8fe;--warn:#f0883e}
@media(prefers-color-scheme:light){:root{--bg:#fafafa;--fg:#1a1a1a;--dim:#666;--card:#fff;--line:#ddd}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:14px/1.6 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo",sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:24px 20px 100px}
h1{font-size:18px;margin:0 0 4px}.sub{color:var(--dim);font-size:12px;margin-bottom:18px}
input,textarea{width:100%;padding:10px;border-radius:8px;background:var(--card);
 color:var(--fg);border:1px solid var(--line);font:inherit}
button{padding:8px 16px;border:0;border-radius:7px;background:var(--acc);color:#08121f;
 font-weight:600;cursor:pointer;font-size:13px}
button.ghost{background:var(--card);color:var(--fg);border:1px solid var(--line);font-weight:400}
button:disabled{opacity:.45;cursor:default}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}
label{font-size:12px;color:var(--dim)}
.out{background:var(--card);border:1px solid var(--line);border-radius:9px;
 padding:14px;min-height:70px;white-space:pre-wrap;word-break:break-word;margin:12px 0}
.cands{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0}
.c{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 11px;
 cursor:pointer;font-family:ui-monospace,monospace;font-size:13px;min-width:74px;text-align:center}
.c:hover{border-color:var(--acc)}
.c .p{display:block;font-size:10px;color:var(--dim);font-family:inherit}
.c .bar{display:block;height:3px;border-radius:2px;background:var(--acc);margin-top:4px}
.c.top{outline:1px solid var(--acc)}
.c.eot{border-color:var(--warn);color:var(--warn)}
.c.eot .bar{background:var(--warn)}
.note{background:var(--card);border-left:3px solid var(--acc);padding:9px 13px;
 border-radius:0 6px 6px 0;font-size:12px;color:var(--dim);margin:10px 0}
.note.w{border-color:var(--warn)}
.stat{color:var(--dim);font-size:12px}
</style>
<div class=wrap>
<h1>토큰 직접 고르기</h1>
<div class=sub id=info></div>

<input id=q placeholder="질문을 입력하고 시작 (Enter)">
<div class=row>
  <button id=go>시작</button>
  <button id=undo class=ghost>← 되돌리기</button>
  <label>후보 <input type=number id=k value=20 step=4 min=4 max=64 style="width:60px"></label>
  <label>확신하면 자동 <input type=number id=th value=0.9 step=0.05 min=0 max=1 style="width:64px"></label>
  <button id=auto class=ghost>임계까지 자동</button>
  <span class=stat id=stat></span>
</div>

<div class=out id=out></div>
<div class=cands id=cands></div>

<div class=row>
  <button id=save class=ghost>이 답변 저장</button>
  <button id=train class=ghost>지금 학습</button>
  <button id=export class=ghost>모델 내보내기</button>
  <span class=stat id=msg></span>
</div>
<div class=note id=hint>후보를 눌러 다음 토큰을 고르세요. 확률이 높을수록 파란 막대가 깁니다.</div>
</div>
<script>
const $=i=>document.getElementById(i);
let busy=false;
async function api(p,b){const r=await fetch(p,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(b||{})});return r.json();}
function render(d){
  if(d.error){$('msg').textContent=d.error;return;}
  $('out').textContent=d.text||'(비어 있음)';
  $('stat').textContent=`${d.n}토큰`+(d.done?' · 종료':'');
  const c=$('cands');c.innerHTML='';
  if(d.done){c.innerHTML='<span class=stat>답변이 끝났습니다 (endoftext). 저장하거나 새 질문을 시작하세요.</span>';return;}
  (d.cands||[]).forEach((x,i)=>{
    const b=document.createElement('div');
    b.className='c'+(i===0?' top':'')+(x.eot?' eot':'');
    const lab=x.eot?'⏹ 끝내기':(x.t.replace(/ /g,'␣').replace(/\\n/g,'⏎')||'·');
    b.title=x.eot?(x.pinned?`상위 ${d.k} 밖 (p=${x.p.toExponential(1)}) — 항상 표시됩니다`
                           :'모델도 여기서 끝내려 합니다'):x.t;
    b.innerHTML=`${lab}<span class=p>${x.p<1e-3?x.p.toExponential(1):x.p.toFixed(3)}</span>`
      +`<span class=bar style="width:${Math.max(3,x.p*100)}%"></span>`;
    b.onclick=async()=>{if(busy)return;busy=true;render(await api('/pick',{i:x.i}));busy=false;};
    c.appendChild(b);
  });
}
$('go').onclick=async()=>{const q=$('q').value.trim();if(!q)return;
  $('msg').textContent='';render(await api('/start',{q}));};
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')$('go').click();});
$('undo').onclick=async()=>render(await api('/undo'));
$('auto').onclick=async()=>{$('auto').disabled=true;
  render(await api('/auto',{th:+$('th').value}));$('auto').disabled=false;};
$('k').onchange=async()=>render(await api('/setk',{k:+$('k').value}));
$('save').onclick=async()=>{const d=await api('/save');$('msg').textContent=d.msg||d.error;};
$('export').onclick=async()=>{$('msg').textContent='저장 중...';
  const d=await api('/export');$('msg').textContent=d.msg||d.error;};
$('train').onclick=async()=>{if(!confirm('현재 답변으로 즉시 학습합니다.\\n모델이 변경되며, 직전 상태는 스냅샷으로 저장됩니다.'))return;
  $('train').disabled=true;$('msg').textContent='학습 중...';
  const d=await api('/train');$('msg').textContent=d.msg||d.error;$('train').disabled=false;};
(async()=>{const d=await api('/info');$('info').textContent=d.info;$('k').value=d.k;
  if(!d.can_train){for(const b of ['train','export']){$(b).disabled=true;
    $(b).title='--allow-train 으로 실행해야 활성화됩니다';}}
  $('hint').innerHTML=d.hint;})();
</script>"""


def build_state():
    """현재 시퀀스에서 다음 토큰 후보를 계산.

    endoftext는 **상위 k에 들지 못해도 항상 마지막에 붙인다.**
    답변을 끝낼 권한은 사람에게 있어야 하기 때문이다. 모델이 루프에 빠지면
    종료 확률이 0.001까지 떨어지는데, 그때가 바로 끊어줘야 하는 순간이다.
    """
    model, tok, T, k, eot = S['model'], S['tok'], S['T'], S['topk'], S['eot']
    idx = torch.tensor([S['ids']], device=S['dev'])
    with torch.no_grad():
        lg, _ = model(idx[:, -T:])
        p = F.softmax(lg[0, -1].float(), -1)
    v, i = p.topk(min(k, p.numel()))
    out = [{"t": tok.vocab[j], "p": float(s), "i": int(j), "eot": j == eot}
           for s, j in zip(v.tolist(), i.tolist())]
    if not any(c['eot'] for c in out):
        out.append({"t": tok.vocab[eot], "p": float(p[eot]), "i": eot,
                    "eot": True, "pinned": True})
    return out


def view(done=False):
    tok = S['tok']
    gen = S['ids'][S['start']:]
    return {"text": tok.decode(gen).replace('<|endoftext|>', ''),
            "n": len(gen), "done": done, "k": S['topk'],
            "cands": [] if done else build_state()}


class H(BaseHTTPRequestHandler):
    def _j(self, o, code=200):
        b = json.dumps(o, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path != '/':
            return self._j({"error": "not found"}, 404)
        b = PAGE.encode()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        req = json.loads(self.rfile.read(n) or b'{}')
        try:
            self._j(getattr(self, 'h_' + self.path.strip('/'))(req))
        except AttributeError:
            self._j({"error": "unknown endpoint"}, 404)
        except Exception as e:
            self._j({"error": str(e)}, 500)

    # ── endpoints
    def h_info(self, r):
        return {"info": S['info'], "can_train": S['allow_train'],
                "hint": S['hint'], "k": S['topk']}

    def h_start(self, r):
        tok, sp = S['tok'], S['special']
        q = r.get('q', '').strip()
        ids = ([sp['user']] + tok.encode(q) + [sp['assistant']]) if sp else tok.encode(q)
        S['q'], S['ids'], S['start'] = q, list(ids), len(ids)
        return view()

    def h_pick(self, r):
        S['ids'].append(int(r['i']))
        return view(done=S['ids'][-1] == S['eot'])

    def h_undo(self, r):
        if len(S['ids']) > S['start']:
            S['ids'].pop()
        return view()

    def h_auto(self, r):
        """1위 확률이 임계 이상인 동안 자동으로 진행. 애매해지면 사람에게 넘긴다."""
        th = float(r.get('th', 0.9))
        for _ in range(400):
            c = build_state()
            if c[0]['p'] < th or c[0]['eot']:
                break        # 끝내는 결정은 자동으로 내리지 않는다
            S['ids'].append(c[0]['i'])
            if S['ids'][-1] == S['eot']:
                return view(done=True)
        return view()

    def h_setk(self, r):
        S['topk'] = max(1, min(64, int(r.get('k', 20))))
        return view(done=bool(S['ids']) and S['ids'][-1] == S['eot'])

    def h_save(self, r):
        gen = S['ids'][S['start']:]
        if not gen:
            return {"error": "고른 토큰이 없습니다"}
        ans = S['tok'].decode(gen).replace('<|endoftext|>', '').strip()
        os.makedirs(os.path.dirname(SAVE), exist_ok=True)
        with open(SAVE, 'a', encoding='utf-8') as f:
            f.write(json.dumps({"source": "human_pick", "question": S['q'],
                                "answer": ans, "n_tokens": len(gen),
                                "ts": time.strftime("%Y-%m-%d %H:%M")},
                               ensure_ascii=False) + "\n")
        n = sum(1 for _ in open(SAVE, encoding='utf-8'))
        return {"msg": "저장됨 · 누적 {}개 ({})".format(n, SAVE)}

    def h_train(self, r):
        if not S['allow_train']:
            return {"error": "--allow-train 으로 실행해야 합니다"}
        gen = S['ids'][S['start']:]
        if len(gen) < 2:
            return {"error": "토큰이 너무 적습니다"}

        # 되돌릴 수 있게 먼저 스냅샷
        if S['snap'] is None:
            S['snap'] = os.path.join(os.path.dirname(S['ckpt']), 'before_pick_train.pt')
            torch.save(S['raw'], S['snap'])

        model = S['model']
        x = torch.tensor([S['ids'][:-1]], device=S['dev'])
        y = torch.full_like(x, IGNORE)
        y[0, S['start'] - 1:] = torch.tensor(gen, device=S['dev'])   # 답변만 loss
        model.train()
        losses = []
        for _ in range(S['train_steps']):
            logits, _ = model(x[:, -S['T']:])
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   y[:, -S['T']:].reshape(-1), ignore_index=IGNORE)
            S['opt'].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            S['opt'].step()
            losses.append(loss.item())
        model.eval()
        S['trained'] += 1
        return {"msg": "학습 {}스텝 · loss {:.3f} -> {:.3f} · 누적 {}회 (스냅샷: {})".format(
            S['train_steps'], losses[0], losses[-1], S['trained'],
            os.path.basename(S['snap']))}

    def h_export(self, r):
        """학습 결과를 **새 파일로** 저장. 원본 체크포인트는 절대 건드리지 않는다."""
        if not S['allow_train']:
            return {"error": "--allow-train 으로 실행해야 합니다"}
        if not S['trained']:
            return {"error": "아직 학습한 적이 없습니다"}
        out = os.path.join(os.path.dirname(S['ckpt']), 'picked.pt')
        ck = dict(S['raw'])
        ck['model'] = {k: v.detach().cpu() for k, v in S['model'].state_dict().items()}
        ck['picked'] = {"n_train": S['trained'], "lr": S['lr'],
                        "steps": S['train_steps'], "from": S['ckpt']}
        torch.save(ck, out)
        return {"msg": "{} 저장 · 학습 {}회 반영 (원본 그대로)".format(out, S['trained'])}

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--port', type=int, default=8010)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('-k', '--topk', type=int, default=20)
    ap.add_argument('--allow-train', action='store_true',
                    help='즉시 학습 활성화 (모델이 변경된다)')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--train-steps', type=int, default=3)
    a = ap.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    raw = torch.load(a.ckpt, map_location=dev, weights_only=False)
    meta = raw.get('tokenizer')
    if meta is None:
        itos = raw['itos']
        tok = CharTok([itos[i] for i in range(1, len(itos))])
    elif meta['kind'] == 'bpe':
        tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    else:
        tok = CharTok(meta['vocab'][1:])
    arch = raw['cfg'].get('arch', 'v1')
    model = (GPTv2 if arch == 'v2' else GPT)(raw['cfg'], drop=0.0).to(dev)
    model.load_state_dict(raw['model'])
    model.eval()

    sp = raw.get('special')
    S.update(model=model, tok=tok, dev=dev, T=raw['cfg']['block_size'],
             special=sp, topk=a.topk, ids=[], start=0, q='',
             eot=sp['eot'] if sp else tok.eot_id,
             ckpt=a.ckpt, raw=raw, snap=None, trained=0,
             allow_train=a.allow_train, train_steps=a.train_steps, lr=a.lr,
             opt=torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95))
             if a.allow_train else None,
             info="{} · {} · {:.2f}M · 문맥 {}토큰".format(
                 os.path.basename(os.path.dirname(a.ckpt)), arch,
                 sum(p.numel() for p in model.parameters()) / 1e6, raw['cfg']['block_size']),
             hint=("후보를 눌러 다음 토큰을 고르세요. "
                   "<b>임계까지 자동</b>은 모델이 확신하는 구간을 건너뜁니다. "
                   "주황색 <b>⏹ 끝내기</b>는 확률이 아무리 낮아도 항상 있습니다 — "
                   "루프에 빠졌을 때 끊는 용도입니다."
                   + ("<br><b>지금 학습</b>이 켜져 있습니다 (lr {}). 모델이 변경되며 "
                      "학습 결과는 <b>메모리에만</b> 있습니다 — 남기려면 "
                      "<b>모델 내보내기</b>를 누르세요 (<code>picked.pt</code>로 저장, 원본은 그대로)."
                      .format(a.lr) if a.allow_train else
                      "<br>즉시 학습은 꺼져 있습니다 — 수집만 합니다 (<code>--allow-train</code>으로 활성화).")))

    print(S['info'])
    print("http://localhost:{}".format(a.port))
    print("수집 -> {}".format(SAVE))
    if a.allow_train:
        print("⚠️  즉시 학습 켜짐 (lr {} · {}스텝/회)".format(a.lr, a.train_steps))
    print("Ctrl+C 로 종료\n")
    HTTPServer((a.host, a.port), H).serve_forever()


if __name__ == '__main__':
    main()
