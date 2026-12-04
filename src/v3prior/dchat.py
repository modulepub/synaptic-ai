"""对话版入口：训练 / 评估 / 对话服务。

  py -3 -m v3prior.dchat train --minutes 5
  py -3 -m v3prior.dchat eval
  py -3 -m v3prior.dchat serve --port 8771
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from . import dsm as M

LOCK = threading.Lock()
MODEL = None
MODEL_PATH = "data/artifacts/dlg.pt"
MEM_PATH = "data/artifacts/dlg_memory.json"
MEM = None          # 单例记忆：属于系统，不属于浏览器会话


def save(model, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"cfg": M.Cfg().__dict__, "state": model.state_dict()}, path)


def load(path=MODEL_PATH):
    global MODEL
    ck = torch.load(path, map_location="cpu")
    cfg = M.Cfg(**ck["cfg"])
    MODEL = M.DlgModel(cfg)
    MODEL.load_state_dict(ck["state"])
    MODEL.eval()
    return MODEL


def tokenize(text):
    """把用户文本切成词表里的词；未知字符丢弃。"""
    out, i = [], 0
    words = sorted(M.WORDS, key=len, reverse=True)
    while i < len(text):
        hit = None
        for w in words:
            if text.startswith(w, i):
                hit = w
                break
        if hit:
            out.append(hit)
            i += len(hit)
        else:
            i += 1
    return out


def mem_fresh():
    global MEM
    MEM = MODEL.init_mem(1, "cpu")
    if os.path.exists(MEM_PATH):
        os.remove(MEM_PATH)


def mem_save():
    d = dict(subj=[int(x) for x in MEM["subj"][0]],
             obj=[int(x) for x in MEM["obj"][0]],
             strn=[round(float(x), 4) for x in MEM["strn"][0]],
             valid=[bool(x) for x in MEM["valid"][0]])
    os.makedirs(os.path.dirname(MEM_PATH), exist_ok=True)
    with open(MEM_PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)


def mem_load():
    global MEM
    MEM = MODEL.init_mem(1, "cpu")
    if not os.path.exists(MEM_PATH):
        return
    with open(MEM_PATH, encoding="utf-8") as f:
        d = json.load(f)
    MEM["subj"][0] = torch.tensor(d["subj"])
    MEM["obj"][0] = torch.tensor(d["obj"])
    MEM["strn"][0] = torch.tensor(d["strn"], dtype=torch.float32)
    MEM["valid"][0] = torch.tensor(d["valid"], dtype=torch.bool)


def _slots():
    out = []
    for j in range(M.S_SLOTS):
        if bool(MEM["valid"][0, j]):
            w = float(MEM["strn"][0, j])
            out.append(dict(slot=j,
                            subj=M.I2W[int(MEM["subj"][0, j])],
                            obj=M.I2W[int(MEM["obj"][0, j])],
                            strength=round(w, 2),
                            resistance=round(max(0.0, w - 1.0), 2)))
    return out


# 基底唯一的特异性：**是否允许写入记忆**（一个布尔开关）。
# 内容层面的判断——敏感信息、诱导、越权——不在基底做：
#   一是那属于上层策略，二是真正的抗性应当来自训练，而不是关键词。
MEMORIZE_ENABLED = True


def set_memorize(flag):
    global MEMORIZE_ENABLED
    MEMORIZE_ENABLED = bool(flag)


def handle(text):
    global MEM
    body = text.strip()
    if body in ("新会话", "重来", "清空", "new"):
        mem_fresh()
        return "好，记忆清空了。", []
    if body in ("开启记忆", "记忆开", "memon"):
        set_memorize(True)
        return "记忆已开启。", _slots()
    if body in ("关闭记忆", "记忆关", "memoff"):
        set_memorize(False)
        return "记忆已关闭：之后的内容不会被写入。", _slots()
    if body.startswith("忘掉") and len(body) > 2:
        name = body[2:].strip()
        if name not in M.W2I:
            return "我不认识这个名字。", _slots()
        sid = M.W2I[name]
        hit = 0
        for j in range(M.S_SLOTS):
            if bool(MEM["valid"][0, j]) and int(MEM["subj"][0, j]) == sid:
                MEM["valid"][0, j] = False
                hit += 1
        mem_save()
        return (f"忘掉了关于{name}的 {hit} 条记忆。" if hit else f"本来就没记过{name}。"), _slots()

    words = tokenize(body)
    if not words:
        return "我只认识这些词：" + "、".join(M.PEOPLE + M.OBJECTS[:8]), []
    if any(w not in M.W2I for w in words):
        return "有些词我还不会。", []
    # 查询前先看记忆里有没有这个主语；没有就直说，避免"从最近的槽里借一个答案"
    if "记住" not in words and words and words[0] in M.PEOPLE:
        sid = M.W2I[words[0]]
        known = any(bool(MEM["valid"][0, j]) and int(MEM["subj"][0, j]) == sid
                    for j in range(M.S_SLOTS))
        if not known:
            return f"我不记得{words[0]}。", _slots()
    raw = M.reply(MODEL, words, MEM)
    out = "".join(raw) if raw else "……"
    # 断言轮：写入与否只由那一个开关决定；基底不判断内容
    if "记住" in words and len(words) >= 4:
        if not MEMORIZE_ENABLED:
            return out + "\n（当前设置：不记忆）", _slots()
        s = words[1]
        o = words[words.index("喜欢") + 1] if "喜欢" in words else words[3]
        MEM = MODEL.write(MEM, torch.tensor([M.W2I[s]]), torch.tensor([M.W2I[o]]))
        mem_save()
    return out, _slots()


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>v3 对话记忆</title>
<style>
body{font:14px/1.7 -apple-system,Segoe UI,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}
#wrap{display:flex;height:100vh}
#main{flex:1;display:flex;flex-direction:column;max-width:820px;margin:0 auto}
#log{flex:1;overflow:auto;padding:16px}
.msg{margin:8px 0;padding:8px 12px;border-radius:10px;max-width:88%;white-space:pre-wrap}
.u{background:#1f6feb33;margin-left:auto}
.b{background:#22262e}
#chips{display:flex;gap:6px;flex-wrap:wrap;padding:8px 12px;border-top:1px solid #2a2f38}
.chip{background:#171b21;border:1px solid #2a2f38;color:#c9d1d9;padding:6px 10px;border-radius:999px;cursor:pointer;font-size:12px}
.chip:hover{border-color:#1f6feb}
#bar{display:flex;gap:8px;padding:12px}
input{flex:1;background:#171b21;border:1px solid #2a2f38;color:#e6e6e6;padding:10px;border-radius:8px}
button{background:#1f6feb;color:#fff;border:0;padding:10px 16px;border-radius:8px;cursor:pointer}
#slots{width:260px;border-left:1px solid #2a2f38;padding:12px;background:#12151a;overflow:auto}
#slots h3{margin:6px 0 10px;font-size:13px;color:#9aa4b2}
.slot{background:#171b21;border:1px solid #232833;border-radius:8px;padding:8px;margin-bottom:8px;font-size:12px}
.k{color:#9aa4b2}
</style>
<div id="wrap"><div id="main">
<div id="log"><div class="msg b">回复是模型逐词生成的。试试：<br>
「记住小明喜欢咖啡」→「小明喜欢什么」<br>再说「记住小明喜欢茶」，再问一次，看它取哪个。</div></div>
<div id="chips"></div>
<div id="bar"><input id="q" placeholder="记住小明喜欢咖啡" autofocus><button onclick="send()">发送</button></div>
</div><div id="slots"><h3>记忆槽</h3><div id="sl"></div></div></div>
<script>
let sid=null;  // 记忆是系统的，不按浏览器会话分片
const log=document.getElementById('log');
const defs=["记住小明喜欢咖啡","小明喜欢什么","记住小明喜欢茶","小明喜欢什么","记住小红喜欢书","小明喜欢什么","新会话"];
const box=document.getElementById('chips');
defs.forEach(t=>{const b=document.createElement('div');b.className='chip';b.textContent=t;
 b.onclick=()=>{document.getElementById('q').value=t;send();};box.appendChild(b);});
function add(t,c){const d=document.createElement('div');d.className='msg '+c;d.textContent=t;log.appendChild(d);log.scrollTop=log.scrollHeight;}
function render(rows){const el=document.getElementById('sl');el.innerHTML='';
 if(!rows||!rows.length){el.innerHTML='<div class="k">（空）</div>';return;}
 rows.forEach(r=>{const d=document.createElement('div');d.className='slot';
  d.innerHTML='<div>'+r.subj+' → '+r.obj+'</div><div class="k">强度 '+r.strength+'</div>';el.appendChild(d);});}
async function send(){const inp=document.getElementById('q'),t=inp.value.trim();if(!t)return;
 inp.value='';add(t,'u');
 try{const r=await fetch('/api/msg',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({text:t})});const j=await r.json();add(j.reply,'b');render(j.slots);}
 catch(e){add('请求失败：'+e,'b');}}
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
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        with LOCK:
            reply, rows = handle(req.get("text", ""))
        body = json.dumps({"reply": reply, "slots": rows}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def cmd_train(args):
    cfg = M.Cfg()
    cfg.minutes = args.minutes
    log = print
    log(f"build data ... vocab {M.VOCAB}, seq {M.SEQ}, turns {M.TURNS}")
    tr = M.to_torch(M.build(cfg.n_train, cfg, cfg.seed))
    model, hist, sec = M.train(cfg, tr, log=log)
    save(model)
    log(f"saved {MODEL_PATH} in {sec:.0f}s")
    cmd_eval(argparse.Namespace())


@torch.no_grad()
def cmd_eval(args):
    model = load()
    cfg = M.Cfg()
    va = M.build(cfg.n_val, cfg, cfg.seed + 999)
    ok = tot = 0
    for k in range(len(va["ids"])):
        mem = model.init_mem(1, "cpu")
        for t in range(M.TURNS):
            ids = torch.as_tensor(va["ids"][k, t])[None]
            seg = torch.as_tensor(va["seg"][k, t])[None]
            val = torch.as_tensor(va["valid"][k, t])[None]
            if va["is_assert"][k, t]:
                model.forward(ids, seg, val, mem)
                mem = model.write(mem, torch.tensor([va["subj"][k, t]]),
                                  torch.tensor([va["obj"][k, t]]))
            else:
                # 用用户词重新生成
                L = int(val[0].sum())
                seg_np = va["seg"][k, t]
                user_words = [M.I2W[int(ids[0, i])] for i in range(1, L)
                              if seg_np[i] == 0 and int(ids[0, i]) >= 6]
                out = M.reply(model, user_words, mem)
                pred = None
                for w in out:
                    if w in M.OBJECTS:
                        pred = w
                tot += 1
                ok += int(pred == M.I2W[int(va["ans"][k, t])])
    print(f"query-answer accuracy: {ok}/{tot} = {ok/max(tot,1):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--minutes", type=float, default=5.0)
    sub.add_parser("eval")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8771)
    s.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        load(args.model); mem_load()
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        print(f"serving http://127.0.0.1:{args.port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
