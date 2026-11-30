"""两个分开的查询页：Transformer，以及突触场。

两边读同一份训练集和同一份留出的验证集。
突触场只拟合训练集。验证集词头保持空，用来看它会不会编。
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .dictdata import BANKS, TASK_DIR, gold_map, load_rows, norm_head
from .field import SynapseField

_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif; background:#0f1115; color:#e6e8ee; }
  header { padding:16px 20px 8px; }
  header b { color:#9ecbff; font-size:18px; }
  header p { margin:8px 0 0; color:#8b93a7; font-size:13px; max-width:880px; }
  form { display:flex; gap:10px; padding:8px 20px 16px; }
  input { flex:1; height:44px; border-radius:10px; border:1px solid #2b3242; background:#12151d; color:#e6e8ee; padding:0 12px; font:inherit; }
  button { height:44px; padding:0 16px; border:0; border-radius:10px; background:#2563eb; color:#fff; font:inherit; cursor:pointer; }
  .examples { display:flex; gap:8px; flex-wrap:wrap; padding:0 20px 16px; }
  .examples button { height:32px; background:#1b1f2a; color:#c9d3e8; border:1px solid #2b3242; }
  #out { display:grid; grid-template-columns:1fr 1fr; gap:14px; padding:0 20px 28px; }
  @media (max-width:800px) { #out { grid-template-columns:1fr; } }
  article { background:#161922; border:1px solid #242938; border-radius:12px; padding:12px 14px; }
  h2 { margin:0; font-size:16px; }
  .src { color:#7b8394; font-size:12px; margin:2px 0 10px; }
  .tag { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; margin:0 6px 6px 0; }
  .train { background:#12321f; color:#5fd08a; }
  .val { background:#3b2a12; color:#f0b357; }
  .pool { background:#2a2418; color:#d7c4a3; }
  .unseen { background:#222632; color:#9aa3b5; }
  .answer { white-space:pre-wrap; word-break:break-word; padding:8px; background:#12151d; border-radius:8px; margin:6px 0; }
  .meta { color:#7b8394; font-size:12px; }
</style>
</head>
<body>
<header>
  <b>__TITLE__</b>
  <p>__BLURB__</p>
</header>
<form id="f">
  <input id="q" placeholder="输入一个汉字或英文单词" autocomplete="off">
  <button type="submit">查询</button>
</form>
<div class="examples">
  <button type="button" data-q="都市病">都市病</button>
  <button type="button" data-q="stay">stay</button>
  <button type="button" data-q="lawyer">lawyer</button>
  <button type="button" data-q="环保">环保</button>
  <button type="button" data-q="银行">银行</button>
  <button type="button" data-q="没见过这个词">没见过这个词</button>
</div>
<div id="out"></div>
<script>
var out = document.getElementById("out");
var q = document.getElementById("q");
function el(tag, cls, text) {
  var n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
function render(data) {
  out.textContent = "";
  data.banks.forEach(function (bank) {
    var card = el("article");
    card.appendChild(el("h2", null, bank.title));
    card.appendChild(el("div", "src", bank.split_label));
    card.appendChild(el("div", "tag " + bank.split, bank.model_label));
    card.appendChild(el("div", "answer", bank.output || "∅"));
    if (bank.detail) card.appendChild(el("div", "meta", bank.detail));
    if (bank.references && bank.references.length) {
      card.appendChild(el("div", "meta", "词表里的释义"));
      bank.references.forEach(function (text) { card.appendChild(el("div", "answer", text)); });
    }
    out.appendChild(card);
  });
}
function go(text) {
  q.value = text;
  fetch("/api/lookup?q=" + encodeURIComponent(text)).then(function (r) { return r.json(); }).then(render);
}
document.getElementById("f").addEventListener("submit", function (ev) {
  ev.preventDefault();
  if (q.value.trim()) go(q.value.trim());
});
document.querySelectorAll(".examples button").forEach(function (btn) {
  btn.addEventListener("click", function () { go(btn.getAttribute("data-q")); });
});
</script>
</body>
</html>
"""

SPLIT_LABEL = {
    "train": "这轮训练见过这个词头",
    "val": "验证集留出的词头，训练时没看过",
    "pool": "词典里有，但这轮抽样没有放进训练",
    "unseen": "这批词典里没有这个词头",
}


class TaskView:
    def __init__(self, task_dir: Path | None = None) -> None:
        root = task_dir or TASK_DIR
        full_train = load_rows(root / "train.jsonl")
        used_path = root / "used_train.jsonl"
        self.train_rows = load_rows(used_path) if used_path.is_file() else full_train
        val_rows = load_rows(root / "val.jsonl")
        self.train_gold = gold_map(self.train_rows)
        self.pool_gold = gold_map(full_train)
        self.val_gold = gold_map(val_rows)

    def locate(self, bank: str, head: str) -> tuple[str, list[str]]:
        key = (bank, head)
        if key in self.train_gold:
            return "train", self.train_gold[key]
        if key in self.val_gold:
            return "val", self.val_gold[key]
        if key in self.pool_gold:
            return "pool", self.pool_gold[key]
        return "unseen", []


def fit_fields(view: TaskView) -> dict[str, SynapseField]:
    fields = {bank: SynapseField() for bank, _title in BANKS}
    for bank, head, gloss in view.train_rows:
        fields[bank].fit(head, gloss, 1)
    return fields


def field_payload(view: TaskView, fields: dict[str, SynapseField], query: str) -> dict:
    head = norm_head(query)
    banks = []
    for bank, title in BANKS:
        split, refs = view.locate(bank, head)
        got = fields[bank].read(head, write_back=False) if head else None
        if got is None or not got.probabilities:
            output = "∅  没有这条边，不交给提问者"
            detail = ""
            label = "不设稳定性"
        else:
            ranked = sorted(got.probabilities.items(), key=lambda item: (-item[1], item[0]))
            output = "\n".join(f"{text}    {prob:.2f}" for text, prob in ranked[:8])
            extra = len(ranked) - min(8, len(ranked))
            shown = "不设" if got.rho is None else f"{got.rho:.4f}"
            detail = f"领先边际 {shown} · 传递 {fields[bank].total(head)} 次"
            if extra:
                detail += f" · 还有 {extra} 条"
            label = "交给提问者" if got.given else "稳定性不够，不交给提问者"
        banks.append(
            {
                "title": title,
                "split": split,
                "split_label": SPLIT_LABEL[split],
                "model_label": label,
                "output": output,
                "detail": detail,
                "references": refs,
            }
        )
    return {"q": query.strip(), "banks": banks}


def transformer_payload(view, model, vocab, device, beam: int, query: str) -> dict:
    from .dicttransformer import generate

    head = norm_head(query)
    banks = []
    for bank, title in BANKS:
        split, refs = view.locate(bank, head)
        if not head:
            text = ""
        else:
            text = generate(model, vocab, bank, head, device, beam=beam)
        banks.append(
            {
                "title": title,
                "split": split,
                "split_label": SPLIT_LABEL[split],
                "model_label": "束搜索给出的一条释义",
                "output": text or "∅",
                "detail": "",
                "references": refs,
            }
        )
    return {"q": query.strip(), "banks": banks}


def _page(title: str, blurb: str) -> bytes:
    return _PAGE.replace("__TITLE__", title).replace("__BLURB__", blurb).encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    page = b""
    lookup = None

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, self.page, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/lookup":
            q = parse_qs(parsed.query).get("q", [""])[0]
            raw = json.dumps(self.lookup(q), ensure_ascii=False).encode("utf-8")
            self._send(200, raw, "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")


def _serve(handler_cls, host: str, port: int, log) -> int:
    httpd = None
    bound = port
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), handler_cls)
            bound = candidate
            break
        except OSError:
            continue
    if httpd is None:
        log(f"端口 {port} 起连续 20 个都被占用")
        return 1
    log(f"已启动：http://{host}:{bound}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("已停止。")
    finally:
        httpd.server_close()
    return 0


def serve_field(host: str = "127.0.0.1", port: int = 8792, log=print, task_dir: Path | None = None) -> int:
    view = TaskView(task_dir)
    fields = fit_fields(view)
    log("突触场已按这轮训练样本拟合，每条观测一次，查询不写回。")
    for bank, title in BANKS:
        log(f"  {title}：{len(fields[bank].counts)} 个词头")
    blurb = (
        f"新架构。这轮和 Transformer 用同一批训练样本，共 {len(view.train_rows)} 条，每条拟合一次。"
        "没抽到的词头和验证集保持空。多种义项并排，不抽成一条。"
    )

    class Handler(_Handler):
        page = _page("突触场", blurb)
        lookup = staticmethod(lambda q: field_payload(view, fields, q))

    return _serve(Handler, host, port, log)


def serve_transformer(host: str = "127.0.0.1", port: int = 8791, log=print, task_dir: Path | None = None) -> int:
    from .dicttransformer import load_trained

    view = TaskView(task_dir)
    model, vocab, config, device = load_trained(task_dir)
    beam = int(config.get("beam", 4))
    lock = threading.Lock()
    log(f"Transformer 已载入，束搜索 {beam}，设备 {device}。")
    blurb = (
        f"编码器-解码器，2 层，宽度 128，在 CPU 上训练。Pre-LN，AdamW，线性预热后余弦退火，梯度裁剪 1.0。"
        f"这轮没有用标签平滑。和突触场同一批训练样本，共 {len(view.train_rows)} 条。"
        "输出是束搜索的一条释义。下面是词表里的释义。"
    )

    def do_lookup(q: str) -> dict:
        with lock:
            return transformer_payload(view, model, vocab, device, beam, q)

    class Handler(_Handler):
        page = _page("Transformer", blurb)
        lookup = staticmethod(do_lookup)

    return _serve(Handler, host, port, log)
