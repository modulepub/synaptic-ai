"""对话对撞台的网页界面：同一句问题，两边各答一次。"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .duel import Duel, build

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>突触场 vs Transformer</title>
<style>
 *{box-sizing:border-box}
 body{margin:0;font:15px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
      background:#0f1115;color:#e6e8ee;height:100vh;display:flex;flex-direction:column}
 header{padding:12px 20px;background:#161922;border-bottom:1px solid #242938}
 header b{color:#9ecbff;font-size:17px}
 .meta{color:#7b8394;font-size:12.5px;margin-top:4px}
 .meta span{margin-right:14px}
 form{display:flex;gap:10px;padding:14px 20px;border-bottom:1px solid #242938}
 input{flex:1;height:44px;border-radius:10px;border:1px solid #2b3242;background:#12151d;
       color:#e6e8ee;padding:0 12px;font:inherit;outline:none}
 input:focus{border-color:#3b82f6}
 button{height:44px;padding:0 18px;border:0;border-radius:10px;background:#2563eb;color:#fff;
        font:inherit;cursor:pointer}
 button:disabled{opacity:.5}
 #out{flex:1;overflow-y:auto;display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:16px 20px}
 @media(max-width:820px){#out{grid-template-columns:1fr}}
 article{background:#161922;border:1px solid #242938;border-radius:12px;padding:14px}
 article h2{margin:0 0 2px;font-size:15px}
 article .who{color:#7b8394;font-size:12px;margin-bottom:10px}
 .answer{font-size:17px;line-height:1.6;white-space:pre-wrap;word-break:break-word;min-height:52px}
 .diag{margin-top:10px;padding-top:8px;border-top:1px dashed #2b3242;color:#8b93a7;font-size:12px}
 .tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;margin-right:6px}
 .ok{background:#12321f;color:#5fd08a}.open{background:#3b2a12;color:#f0b357}
 .empty{background:#222632;color:#9aa3b5}
 pre{margin:6px 0 0;padding:8px;background:#12151d;border-radius:8px;font-size:11.5px;
     color:#a8b0c2;overflow-x:auto}
</style></head>
<body>
<header>
  <b>突触场 vs Transformer</b>
  <div class="meta" id="meta">加载中…</div>
</header>
<form id="f"><input id="q" placeholder="问点什么……（Enter 发送）" autocomplete="off">
<button id="send">发问</button></form>
<div id="out">
  <article><h2>突触场</h2><div class="who">层级回退读出：精确 → 后缀 → 字类 → 先验</div>
    <div class="answer" id="a-onto">—</div><div class="diag" id="d-onto"></div></article>
  <article><h2>Transformer</h2><div class="who">字符级 encoder-decoder（2 层，d=64）</div>
    <div class="answer" id="a-nn">—</div><div class="diag" id="d-nn"></div></article>
</div>
<script>
var q=document.getElementById('q'),send=document.getElementById('send');
function setText(id,t){document.getElementById(id).textContent=t}
function diag(node,r){
  if(!r){node.innerHTML='';return}
  var h='';
  if(r.mode){h+='<span class="tag '+(r.mode==='echo'?'open':r.mode)+'">'+r.mode+'</span>'}
  if(r.state){h+='<span class="tag '+r.state+'">'+r.state+'</span>'}
  if(r.freedom!==null&&r.freedom!==undefined){h+='自由度 <b>'+r.freedom+'</b>'}
  if(r.links&&r.links.length){
    var ls=[];
    for(var i=0;i<r.links.length;i++){ls.push(r.links[i].term+'→'+r.links[i].topic+'('+r.links[i].support+')')}
    h+='<div>关联：'+ls.join(' / ')+'</div>'
  }
  if(r.alternatives&&r.alternatives.length){
    h+='<div>备选：'+r.alternatives.join(' / ')+'</div>'
  }
  if(r.trace){h+='<pre>'+r.trace+'</pre>'}
  node.innerHTML=h;
}
function ask(){
  var text=q.value.trim(); if(!text)return;
  send.disabled=true;
  fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:text})})
   .then(function(r){return r.json()}).then(function(d){
     setText('a-onto',d.onto.answer||'（空）');
     setText('a-nn',d.nn.answer||'（空）');
     diag(document.getElementById('d-onto'),d.onto);
     diag(document.getElementById('d-nn'),d.nn);
   }).catch(function(e){setText('a-nn','请求失败：'+e)})
   .finally(function(){send.disabled=false;q.focus()});
}
document.getElementById('f').onsubmit=function(e){e.preventDefault();ask()};
fetch('/api/metrics').then(function(r){return r.json()}).then(function(m){
  document.getElementById('meta').textContent=
    '训练 '+m.train+' 对 · 留出 '+m.held+' 对 | 留出精确命中：突触场 '+
    m.onto_held+' / Transformer '+m.nn_held+' | 必有响应：突触场 '+m.onto_cov+
    ' / Transformer '+m.nn_cov+' | 已记录问话 '+m.records+' 条';
});
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    duel: Duel
    lock = threading.Lock()
    server_version = "uont-duel"

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif self.path.startswith("/api/metrics"):
            d = self.duel
            self._json({"train": len(d.train), "held": len(d.held),
                        "records": len(d.onto.records), **d.metric})
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self) -> None:
        if not self.path.startswith("/api/ask"):
            self._send(404, "text/plain; charset=utf-8", b"not found")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json({"error": "bad json"}, 400)
            return
        q = str(body.get("question", "")).strip()
        if not q:
            self._json({"error": "空问题"}, 400)
            return
        try:
            with self.lock:
                self._json(self.duel.ask(q))
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def log_message(self, *args: Any) -> None:
        return

    def _json(self, payload: dict[str, Any], code: int = 200) -> None:
        self._send(code, "application/json; charset=utf-8",
                   json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def serve(root: Path, host: str = "127.0.0.1", port: int = 8797, steps: int = 300,
          log: Callable[[str], None] = print) -> int:
    log("[duel] 准备数据与模型…")
    duel = build(root, steps=steps, log=log)
    Handler.duel = duel
    httpd = None
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        log(f"端口 {port} 附近都被占用，请用 --port 换一段")
        return 1
    log("")
    log("=" * 62)
    log(f"对撞台已启动：http://{host}:{port}/")
    log(f"留出精确命中：突触场 {duel.metric.get('onto_held')} / "
        f"Transformer {duel.metric.get('nn_held')}")
    log("=" * 62)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("\n已停止。")
    finally:
        httpd.server_close()
    return 0
