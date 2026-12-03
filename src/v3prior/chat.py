"""对话控制台：自然语言包装 + 模型记忆。

启动：
  $env:PYTHONPATH="D:\synaptic-ai\src"
  py -3 -m v3prior.chat --port 8770

语言层是规则解析（把名字映射成实体编号），记忆由模型负责。
支持：
  记住 小明 喜欢 咖啡 ／ 小明喜欢什么 ／ 小明 和 小红 什么关系 ／ 看看 ／ 新会话
  也可以直接用编号：记 82 83 ／ 问 82
"""

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from . import data as D
from .config import Config
from .model import S_SLOTS, TinyV3

LOCK = threading.Lock()
MODEL = None
CFG = None
SESS = {}

TAU_MIN = 3.0          # 聊天里给半衰期一个下限，否则学到的 τ≈0.8 会让事实一轮就衰减掉
CONNECT = ["喜欢", "是", "和", "与", "->", "→", "叫", "关系", "阵营"]
STOP = set("的 了 吗 呢 啊 我 你 他 她 它 什么 谁 多少 记住 记下 记 一下 记得 请问".split())


def load(path):
    global MODEL, CFG
    ck = torch.load(path, map_location="cpu")
    CFG = Config()
    for k, v in ck["cfg"].items():
        if hasattr(CFG, k):
            setattr(CFG, k, v)
    MODEL = TinyV3(CFG)
    MODEL.load_state_dict(ck["state"])
    MODEL.eval()


def new_session():
    return dict(mem=MODEL.init_mem(1, "cpu"), facts=[], turns=0,
                name2id={}, id2name={}, nxt=80)


def _tokens(seq):
    ids = torch.full((1, D.SEQ), D.PAD, dtype=torch.long)
    seg = torch.zeros(1, D.SEQ, dtype=torch.long)
    val = torch.zeros(1, D.SEQ, dtype=torch.long)
    for i, (tok, sg) in enumerate(seq):
        ids[0, i] = tok
        seg[0, i] = sg
        val[0, i] = 1
    return ids, seg, val


def _ent(x):
    try:
        i = int(x)
    except Exception:
        return None
    return D.ENT0 + i if 0 <= i < D.N_ENT else None


def _disp(st, tok):
    if tok is None:
        return "?"
    i = int(tok) - D.ENT0
    return st["id2name"].get(i, D.ent_name(i))


def _name_id(st, name):
    """名字 -> 实体编号。新名字按 80..119 顺序分配（与训练的 M 块一致）。"""
    if name in st["name2id"]:
        return st["name2id"][name]
    if st["nxt"] >= D.N_ENT:
        return None
    i = st["nxt"]
    st["nxt"] += 1
    st["name2id"][name] = i
    st["id2name"][i] = name
    return i


def _split_names(text):
    s = text.strip(" 　，,。.?？!！")
    for w in CONNECT:
        s = s.replace(w, "|")
    toks = [x.strip() for x in s.split("|") if x.strip()]
    return [t for t in toks if t not in STOP and len(t) <= 12]


@torch.no_grad()
def do_remember(st, s, o):
    ids, seg, val = _tokens([(D.BOS, 0), (s, 0), (o, 0), (D.DOT, 0), (D.SEP, 0)])
    h, _ = MODEL.forward_turn(ids, seg, val, st["mem"])
    st["mem"] = MODEL.write(st["mem"], torch.tensor([[s]]), torch.tensor([[o]]),
                            torch.tensor([1]), h, torch.tensor([1]))
    st["mem"]["tau"] = st["mem"]["tau"].clamp(min=TAU_MIN)
    st["facts"].append((s, o))
    st["turns"] += 1


@torch.no_grad()
def do_ask(st, s):
    f2 = st["facts"][-1] if st["facts"] else (D.ENT0 + 0, D.ENT0 + 1)
    f1 = st["facts"][-2] if len(st["facts"]) >= 2 else f2
    seq = [(D.BOS, 0), (f1[0], 0), (f1[1], 0), (D.DOT, 0),
           (f2[0], 0), (f2[1], 0), (D.DOT, 0), (D.SEP, 0),
           (D.Q, 1), (s, 1), (D.DOT, 1), (D.EOS, 1)]
    ids, seg, val = _tokens(seq)
    h, alpha = MODEL.forward_turn(ids, seg, val, st["mem"])
    pos = 9
    logits = MODEL.logits(h[:, pos])[0].clone()
    mask = torch.full_like(logits, -1e9)
    mask[D.ENT0:D.ENT0 + D.N_ENT] = logits[D.ENT0:D.ENT0 + D.N_ENT]
    pred = int(mask.argmax())
    conf = float(alpha[0, pos].max())
    return pred, conf, alpha[0, pos]


@torch.no_grad()
def do_rel(st, s, o):
    es = MODEL.emb(torch.tensor([s]))
    eo = MODEL.emb(torch.tensor([o]))
    raw = float(((MODEL.uc(es) * MODEL.vc(eo)).sum(-1) / (CFG.d_pi ** 0.5))[0])
    return raw


def slots_view(st):
    rows = []
    for j in range(S_SLOTS):
        if not bool(st["mem"]["valid"][0, j]):
            continue
        rows.append(dict(slot=j,
                         subj=_disp(st, int(st["mem"]["subj"][0, j])),
                         obj=_disp(st, int(st["mem"]["obj"][0, j])),
                         strength=round(float(st["mem"]["strn"][0, j]), 3),
                         tau=round(float(st["mem"]["tau"][0, j]), 2),
                         used=bool(st["mem"]["used"][0, j])))
    return rows


def reply_slots(st):
    rows = slots_view(st)
    if not rows:
        return "（记忆为空）"
    return "\n".join(f"  {r['subj']} → {r['obj']}  强度 {r['strength']} τ {r['tau']}" for r in rows)


def chat(st, text):
    t = text.strip()
    low = t.lower()
    if low in ("new", "新会话", "清空", "重来", "reset"):
        return "好，开始新会话，记忆清空了。", []
    if low in ("看看", "状态", "记忆", "stat"):
        return "现在记得：\n" + reply_slots(st), slots_view(st)

    nums = [int(x) for x in re.findall(r"\d+", t)]
    # 纯编号路径
    if nums and not _split_names(re.sub(r"\d+", "", t)):
        if len(nums) >= 2 and any(k in t for k in ("关系", "阵营", "rel")):
            raw = do_rel(st, _ent(nums[0]), _ent(nums[1]))
            return ("同阵营（supports）" if raw > 0 else "跨阵营（opposes）"), slots_view(st)
        if len(nums) >= 2:
            s, o = _ent(nums[0]), _ent(nums[1])
            if s is None or o is None:
                return "编号要在 0–119。", slots_view(st)
            do_remember(st, s, o)
            return f"记住 {_disp(st, s)} → {_disp(st, o)}。", slots_view(st)
        s = _ent(nums[0])
        if s is None:
            return "编号要在 0–119。", slots_view(st)
        pred, conf, _ = do_ask(st, s)
        return f"{_disp(st, s)} 对应 {_disp(st, pred)}（置信 {conf:.2f}）。", slots_view(st)

    # 关系
    if any(k in t for k in ("关系", "阵营", "rel")):
        names = _split_names(t.replace("关系", " "))
        if len(names) >= 2:
            a, b = _name_id(st, names[0]), _name_id(st, names[1])
            if a is None or b is None:
                return "名字太多了，先开个新会话吧。", slots_view(st)
            raw = do_rel(st, D.ENT0 + a, D.ENT0 + b)
            return (f"{names[0]} 和 {names[1]}："
                    + ("同阵营" if raw > 0 else "跨阵营")), slots_view(st)

    # 提问
    if any(k in t for k in ("什么", "谁", "多少", "？", "?")) or t.endswith("吗"):
        names = _split_names(t.replace("什么", " ").replace("谁", " ").replace("多少", " "))
        if not names:
            return "你想问谁？例如「小明喜欢什么」。", slots_view(st)
        name = names[0]
        if name not in st["name2id"]:
            return f"我还没记住 {name}。你可以先说「记住 {name} 喜欢 …」。", slots_view(st)
        s = D.ENT0 + st["name2id"][name]
        pred, conf, _ = do_ask(st, s)
        if conf < 0.35:
            return f"关于 {name}，我记得不太清楚（置信 {conf:.2f}）。", slots_view(st)
        return f"{name} 对应的是 {_disp(st, pred)}。", slots_view(st)

    # 陈述
    for cue in ("记住", "记一下", "记下", "记得", "记"):
        if cue in t:
            body = t.split(cue, 1)[1]
            names = _split_names(body)
            if len(names) >= 2:
                a, b = _name_id(st, names[0]), _name_id(st, names[1])
                if a is None or b is None:
                    return "名字太多了，先开个新会话吧。", slots_view(st)
                do_remember(st, D.ENT0 + a, D.ENT0 + b)
                return f"好，记住了：{names[0]} → {names[1]}。", slots_view(st)
            return "要记的是「谁 → 什么」？例如「记住 小明 喜欢 咖啡」。", slots_view(st)

    names = _split_names(t)
    if len(names) >= 2:
        a, b = _name_id(st, names[0]), _name_id(st, names[1])
        if a is not None and b is not None:
            do_remember(st, D.ENT0 + a, D.ENT0 + b)
            return f"好，记住了：{names[0]} → {names[1]}。", slots_view(st)

    return ("我可以记账式地记住东西。试试：\n"
            "  记住 小明 喜欢 咖啡\n"
            "  小明喜欢什么\n"
            "  小明 和 小红 什么关系\n"
            "  看看 / 新会话"), slots_view(st)


def handle(sid, text):
    st = SESS.setdefault(sid, new_session())
    try:
        return chat(st, text)
    except Exception as e:  # noqa
        return f"出错了：{type(e).__name__}: {e}", slots_view(st)


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>v3 记忆</title>
<style>
body{font:14px/1.6 -apple-system,Segoe UI,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}
#wrap{display:flex;height:100vh}
#main{flex:1;display:flex;flex-direction:column;max-width:820px;margin:0 auto}
#log{flex:1;overflow:auto;padding:16px}
.msg{margin:8px 0;padding:8px 12px;border-radius:10px;white-space:pre-wrap;max-width:88%}
.u{background:#1f6feb33;margin-left:auto}
.b{background:#22262e}
#chips{display:flex;gap:6px;flex-wrap:wrap;padding:8px 12px;border-top:1px solid #2a2f38}
.chip{background:#171b21;border:1px solid #2a2f38;color:#c9d1d9;padding:6px 10px;border-radius:999px;cursor:pointer;font-size:12px}
.chip:hover{border-color:#1f6feb}
#bar{display:flex;gap:8px;padding:12px}
input{flex:1;background:#171b21;border:1px solid #2a2f38;color:#e6e6e6;padding:10px;border-radius:8px}
button{background:#1f6feb;color:#fff;border:0;padding:10px 16px;border-radius:8px;cursor:pointer}
#slots{width:300px;border-left:1px solid #2a2f38;padding:12px;background:#12151a;overflow:auto}
#slots h3{margin:6px 0 10px;font-size:13px;color:#9aa4b2}
.slot{background:#171b21;border:1px solid #232833;border-radius:8px;padding:8px;margin-bottom:8px;font-size:12px}
.k{color:#9aa4b2}
</style>
<div id="wrap"><div id="main">
<div id="log"><div class="msg b">直接说话就行：<b>记住 小明 喜欢 咖啡</b>，然后问 <b>小明喜欢什么</b>。<br>
也可以试试 <b>记住 小明 喜欢 茶</b> 再问一次——看它取新的还是旧的。</div></div>
<div id="chips"></div>
<div id="bar"><input id="q" placeholder="记住 小明 喜欢 咖啡" autofocus><button onclick="send()">发送</button></div>
</div><div id="slots"><h3>记忆槽</h3><div id="sl"></div></div></div>
<script>
let sid = localStorage.getItem('v3mem_sid'); if(!sid){ sid = Math.random().toString(36).slice(2); localStorage.setItem('v3mem_sid', sid); }
const log = document.getElementById('log');
const chipDefs = ["记住 小明 喜欢 咖啡","小明喜欢什么","记住 小明 喜欢 茶","小明喜欢什么","记住 小红 喜欢 书","关系 小明 小红","看看","新会话"];
const chipBox = document.getElementById('chips');
chipDefs.forEach(t=>{const b=document.createElement('div');b.className='chip';b.textContent=t;
  b.onclick=()=>{document.getElementById('q').value=t;send();};chipBox.appendChild(b);});
function add(t,c){const d=document.createElement('div');d.className='msg '+c;d.textContent=t;
  log.appendChild(d);log.scrollTop=log.scrollHeight;}
function render(rows){
  const el=document.getElementById('sl'); el.innerHTML='';
  if(!rows||!rows.length){el.innerHTML='<div class="k">（空）</div>';return;}
  rows.forEach(r=>{const d=document.createElement('div');d.className='slot';
    d.innerHTML='<div>'+r.subj+' → '+r.obj+'</div><div class="k">强度 '+r.strength+' ｜ τ '+r.tau+'</div>';el.appendChild(d);});
}
async function send(){
  const inp=document.getElementById('q'); const t=inp.value.trim(); if(!t) return;
  inp.value=''; add(t,'u');
  try{
    const r=await fetch('/api/msg',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({sid:sid,text:t})});
    const j=await r.json(); add(j.reply,'b'); render(j.slots);
  }catch(e){ add('请求失败：'+e,'b'); }
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter')send();});
render([]);
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/msg":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            self.send_error(400)
            return
        with LOCK:
            reply, rows = handle(req.get("sid", "default"), req.get("text", ""))
        body = json.dumps({"reply": reply, "slots": rows}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--model", default="data/artifacts/model.pt")
    args = ap.parse_args(argv)
    load(args.model)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving http://127.0.0.1:{args.port} (model {args.model})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
