"""全唐诗续写：加载 zh_gpt.pt，给几个字，续成诗。

  py -3 -m v3prior.poem --port 8773
"""

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from . import real as R

LOCK = threading.Lock()
MODEL = None
TOK = None

TOK_DIR = "data/artifacts/tok_zh"
CORPUS = "data/corpus/chinese.txt"
MODEL_PATH = "data/artifacts/zh_gpt.pt"


def load_tok():
    from tokenizers import ByteLevelBPETokenizer, Tokenizer
    path = os.path.join(TOK_DIR, "tokenizer.json")
    if os.path.exists(path):
        return Tokenizer.from_str(open(path, encoding="utf-8").read())
    tok = ByteLevelBPETokenizer()
    tok.train(files=[CORPUS], vocab_size=4096, min_frequency=2,
              special_tokens=["<|endoftext|>"])
    os.makedirs(TOK_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(tok.to_str())
    return tok


def load():
    global MODEL, TOK
    TOK = load_tok()
    ck = torch.load(MODEL_PATH, map_location="cpu")
    cfg = ck["cfg"]
    MODEL = R.GPT(cfg["vocab"], d=cfg["d"], layers=cfg["layers"],
                  heads=cfg["heads"], mlp=cfg["mlp"], seq=cfg["seq"])
    MODEL.load_state_dict(ck["state"])
    MODEL.eval()


def gen(prompt, n=60, temp=0.9):
    with torch.no_grad():
        return R.sample(MODEL, TOK, prompt, n, temp=temp)


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>唐诗续写</title>
<style>
body{font:15px/1.8 -apple-system,Segoe UI,sans-serif;background:#0f1115;color:#e6e6e6;margin:0}
#w{max-width:780px;margin:40px auto;padding:0 20px}
h1{font-size:18px;color:#9aa4b2;font-weight:500}
#out{white-space:pre-wrap;background:#171b21;border:1px solid #232833;border-radius:10px;
padding:18px;min-height:200px;font-size:18px;line-height:2}
#bar{display:flex;gap:8px;margin:14px 0}
input{flex:1;background:#171b21;border:1px solid #2a2f38;color:#e6e6e6;padding:10px;border-radius:8px;font-size:16px}
button{background:#1f6feb;color:#fff;border:0;padding:10px 18px;border-radius:8px;cursor:pointer}
.k{color:#9aa4b2;font-size:13px;margin-top:10px}
</style>
<div id="w"><h1>全唐诗续写 · 6.28M 参数 · 40 分钟训练</h1>
<div id="bar"><input id="p" value="春" placeholder="给几个字，比如：春 / 山中 / 月"><button onclick="go()">续写</button></div>
<div id="out">在这里生成。</div>
<div class="k">提示：只给一两个字效果最好；模型没见过标点规则，断句按语料走。</div></div>
<script>
async function go(){
  const p=document.getElementById('p').value.trim()||"春";
  document.getElementById('out').textContent="生成中…";
  const r=await fetch('/api/gen',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt:p,n:60,temp:0.9})});
  const j=await r.json();
  document.getElementById('out').textContent=j.text;
}
document.getElementById('p').addEventListener('keydown',e=>{if(e.key==='Enter')go();});
</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        b = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        with LOCK:
            text = gen(req.get("prompt", "春"), int(req.get("n", 60)), float(req.get("temp", 0.9)))
        body = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(argv=None):
    global MODEL_PATH, CORPUS, TOK_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8773)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--corpus", default=CORPUS)
    args = ap.parse_args(argv)
    MODEL_PATH = args.model
    CORPUS = args.corpus
    TOK_DIR = "data/artifacts/tok_" + os.path.splitext(os.path.basename(CORPUS))[0]
    load()
    print(f"serving http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
