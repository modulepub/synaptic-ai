"""中文闲聊：上一句接到下一句。

语料是清华大学 LCCC-base，许可证 MIT。原文按字用空格切开，这里拼回句子。
同一段对话里的相邻话轮才配对，不跨段。验证用官方 valid，不混进训练。
机器是 CPU 版 PyTorch 时，只抽半小时内训得完的那一份，两个模型用同一份。
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

from .dictdata import SPLIT_SEED
from .field import SynapseField

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "dialog"
TASK_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "dialog_task"
UTTER = 32
_EDGE = set("，。！？；、,.!?;~～…")


def norm_utterance(text: str) -> str:
    chars = [char for char in text if not char.isspace()]
    while chars and chars[0] in _EDGE:
        chars.pop(0)
    while chars and chars[-1] in _EDGE:
        chars.pop()
    return "".join(chars)[:UTTER]


def pairs_of(dialog: list[str]) -> list[tuple[str, str]]:
    turns = [piece for turn in dialog if len(piece := norm_utterance(str(turn))) >= 2]
    return [(prev, nxt) for prev, nxt in zip(turns, turns[1:]) if prev != nxt]


def _iter_dialogs(path: Path):
    import zlib

    handle = gzip.open(path, "rt", encoding="utf-8")
    try:
        for line in handle:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                break
            dialog = obj["dialog"] if isinstance(obj, dict) else obj
            if isinstance(dialog, list) and dialog:
                yield dialog
    except (EOFError, OSError, gzip.BadGzipFile, zlib.error):
        return
    finally:
        handle.close()


def _reservoir(path: Path, keep: int, seed: int, log=print) -> list[list[str]]:
    rng = random.Random(seed)
    held: list[list[str]] = []
    seen = 0
    for dialog in _iter_dialogs(path):
        seen += 1
        if len(held) < keep:
            held.append(dialog)
        else:
            slot = rng.randrange(seen)
            if slot < keep:
                held[slot] = dialog
        if seen % 500_000 == 0:
            log(f"已扫过 {seen} 段对话")
    log(f"训练语料共 {seen} 段，抽 {len(held)} 段")
    return held


def _dump(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for head, gloss in rows:
            handle.write(json.dumps({"bank": "zh", "head": head, "gloss": gloss}, ensure_ascii=False))
            handle.write("\n")


def write_dialog_split(
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    train_pairs: int = 150_000,
    train_dialogs: int = 100_000,
    log=print,
) -> dict:
    root = data_dir or DATA_DIR
    dest = out_dir or TASK_DIR
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SPLIT_SEED)
    dialogs = _reservoir(root / "lccc_base_train.jsonl.gz", train_dialogs, SPLIT_SEED, log=log)
    rows: list[tuple[str, str]] = []
    for dialog in dialogs:
        rows.extend(pairs_of(dialog))
    rng.shuffle(rows)
    rows = rows[:train_pairs]
    val_rows: list[tuple[str, str]] = []
    for dialog in _iter_dialogs(root / "lccc_base_valid.jsonl.gz"):
        val_rows.extend(pairs_of(dialog))
    _dump(dest / "train.jsonl", rows)
    _dump(dest / "val.jsonl", val_rows)
    summary = {
        "source": "LCCC-base",
        "license": "MIT",
        "train_pairs": len(rows),
        "val_pairs": len(val_rows),
    }
    (dest / "split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"训练 {len(rows)} 句对，验证 {len(val_rows)} 句对")
    return summary


def fit_field(rows: list[tuple[str, str, str]]) -> SynapseField:
    field = SynapseField()
    for _bank, head, gloss in rows:
        field.fit(head, gloss, 1)
    return field


def field_reply(field: SynapseField, utterance: str) -> dict:
    key = norm_utterance(utterance)
    got = field.read(key, write_back=False) if key else None
    if got is None or not got.probabilities:
        return {"key": key, "state": "high_entropy", "label": "没有这条边，不交给提问者", "lines": []}
    ranked = sorted(got.probabilities.items(), key=lambda item: (-item[1], item[0]))
    if got.given:
        label = "稳定性达到阈值，交给提问者"
    else:
        label = "稳定性不够，不交给提问者"
    return {
        "key": key,
        "state": got.state,
        "label": label,
        "lines": [{"text": text, "p": round(prob, 4)} for text, prob in ranked[:6]],
    }


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>中文对话</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif; background:#0f1115; color:#e6e8ee; }
  header { padding:16px 20px 8px; }
  header b { color:#9ecbff; font-size:18px; }
  header p { margin:8px 0 0; color:#8b93a7; font-size:13px; max-width:920px; }
  .examples { display:flex; gap:8px; flex-wrap:wrap; padding:0 20px 12px; }
  .examples button { height:32px; background:#1b1f2a; color:#c9d3e8; border:1px solid #2b3242; border-radius:10px; padding:0 12px; font:inherit; cursor:pointer; }
  #log { padding:0 20px 12px; display:flex; flex-direction:column; gap:10px; }
  .turn { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  @media (max-width:800px) { .turn { grid-template-columns:1fr; } }
  .user { grid-column:1 / -1; color:#dbe7ff; }
  article { background:#161922; border:1px solid #242938; border-radius:12px; padding:10px 12px; }
  h2 { margin:0 0 6px; font-size:15px; }
  .tag { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; margin-bottom:6px; }
  .open { background:#3b2a12; color:#f0b357; }
  .collapsed { background:#12321f; color:#5fd08a; }
  .empty { background:#222632; color:#9aa3b5; }
  .hit { background:#1b2a3d; color:#9ecbff; }
  .line { margin:4px 0; padding:6px 8px; background:#12151d; border-radius:8px; white-space:pre-wrap; word-break:break-word; }
  .meta { color:#7b8394; font-size:12px; }
  form { display:flex; gap:10px; padding:8px 20px 20px; position:sticky; bottom:0; background:#0f1115; }
  input { flex:1; height:44px; border-radius:10px; border:1px solid #2b3242; background:#12151d; color:#e6e8ee; padding:0 12px; font:inherit; }
  button[type=submit] { height:44px; padding:0 16px; border:0; border-radius:10px; background:#2563eb; color:#fff; font:inherit; cursor:pointer; }
</style>
</head>
<body>
<header>
  <b>中文对话</b>
  <p>__BLURB__</p>
</header>
<div class="examples">
  <button type="button" data-q="你好">你好</button>
  <button type="button" data-q="晚安">晚安</button>
  <button type="button" data-q="早安">早安</button>
  <button type="button" data-q="加油">加油</button>
  <button type="button" data-q="哈哈">哈哈</button>
  <button type="button" data-q="今天天气怎么样">今天天气怎么样</button>
</div>
<div id="log"></div>
<form id="f">
  <input id="q" placeholder="说一句中文" autocomplete="off">
  <button type="submit">发送</button>
</form>
<script>
var log = document.getElementById("log");
var q = document.getElementById("q");
function el(tag, cls, text) {
  var n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
function render(text, data) {
  var wrap = el("div", "turn");
  wrap.appendChild(el("div", "user", "你：" + text));
  var left = el("article");
  left.appendChild(el("h2", null, "突触场"));
  left.appendChild(el("div", "line", data.field.reply || data.field.label));
  var right = el("article");
  right.appendChild(el("h2", null, "Transformer"));
  right.appendChild(el("div", "line", data.transformer || "……"));
  wrap.appendChild(left);
  wrap.appendChild(right);
  log.appendChild(wrap);
  wrap.scrollIntoView({block: "nearest"});
}
var fieldPrior = [];
var tfPrior = [];
var FIELD_WINDOW = 200000;
function trimChars(list, cap) {
  var total = 0;
  var out = [];
  for (var i = list.length - 1; i >= 0; i--) {
    total += list[i].length;
    if (total > cap) break;
    out.push(list[i]);
  }
  out.reverse();
  return out;
}
function go(text) {
  q.value = "";
  fieldPrior = trimChars(fieldPrior, FIELD_WINDOW);
  fetch("/api/reply", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({q: text, c: fieldPrior, h: tfPrior})
  }).then(function (r) { return r.json(); }).then(function (data) {
    render(text, data);
    fieldPrior.push(text);
    if (data.field.reply) fieldPrior.push(data.field.reply);
    tfPrior.push(text);
    if (data.transformer) tfPrior.push(data.transformer);
    fieldPrior = trimChars(fieldPrior, FIELD_WINDOW);
    if (tfPrior.length > 16) tfPrior = tfPrior.slice(-16);
  });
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


def serve(host: str = "127.0.0.1", port: int = 8796, log=print, task_dir: Path | None = None) -> int:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    from .dicttransformer import generate, load_trained
    from .manifest import WINDOW, Manifest

    root = task_dir or TASK_DIR
    manifest = Manifest.load(root / "manifest")
    log(f"结构 {len(manifest.structures)} 个，突触 {len(manifest.synapses.counts)} 条。")
    model, vocab, config, device = load_trained(root)
    beam = int(config.get("beam", 4))
    max_src = int(config.get("max_src", 40))
    max_len = int(config.get("max_tgt", 40))
    lock = threading.Lock()
    blurb = (
        "两边各说一句。突触场只把稳定性达到阈值的结构交给提问者；达不到的不交，也不编一个词。"
        f"突触场看着最近 {WINDOW} 字。结构 {len(manifest.structures)} 个，突触 {len(manifest.synapses.counts)} 条。"
        f"Transformer 看着这段对话的末尾，窗口 {max_src} 字。"
    )
    page = PAGE.replace("__BLURB__", blurb).encode("utf-8")
    log(f"中文对话已载入，设备 {device}。")

    def reply(text: str, context, transcript: str) -> dict:
        if isinstance(context, list):
            history = [str(piece) for piece in context if str(piece).strip()]
        else:
            history = [piece for piece in str(context).split("｜") if piece] if context else []
        field = manifest.conduct(text, history)
        spoken = field.get("emitted") or ""
        field["reply"] = spoken
        field["lines"] = []
        turns = [piece for piece in transcript.split("\n") if piece.strip()] if transcript else []
        turns.append(text.strip())
        source = "\n".join(turns)
        with lock:
            generated = generate(model, vocab, "zh", source, device, beam=beam, max_len=max_len, max_src=max_src) if source else ""
        return {"q": text.strip(), "field": field, "transformer": generated}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
                return
            if parsed.path == "/api/reply":
                q = parse_qs(parsed.query).get("q", [""])[0]
                c = parse_qs(parsed.query).get("c", [""])[0]
                h = parse_qs(parsed.query).get("h", [""])[0]
                body = json.dumps(reply(q, c, h), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/reply":
                self._send(404, b"not found", "text/plain; charset=utf-8")
                return
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                payload = {}
            c = payload.get("c") or []
            h = payload.get("h") or []
            transcript = h if isinstance(h, str) else "\n".join(str(piece) for piece in h if str(piece).strip())
            body = json.dumps(reply(str(payload.get("q") or ""), c, transcript), ensure_ascii=False).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")

    httpd = None
    bound = port
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), Handler)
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
