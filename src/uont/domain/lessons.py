"""义务教育里能公开使用的课文：上一句接到下一句。

收的是公有领域文本：唐诗三百首、论语、三字经、弟子规、千字文，
以及古文观止中和课文同篇的几篇。部编版现代课文仍受著作权保护，不收。
繁体转成简体后再切句。同一个作品的句子要么整篇训练，要么整篇留出。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .dictdata import SPLIT_SEED
from .field import SynapseField

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "lesson"
TASK_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "lesson_task"
CLAUSE_CHARS = 36
_PUNCT = set("，。！？；、：,.!?;\n\r\t “”‘’\"'（）()")
_NOTE = __import__("re").compile(r"[（(][^）)]*[）)]")
_KEEP = {"静夜思", "登鹳雀楼", "春晓", "咏鹅", "三字经", "弟子规", "学而篇", "前出师表", "岳阳楼记", "陋室铭"}
_PROSE = ("曹劌論戰", "鄒忌諷齊王納諫", "前出師表", "桃花源記", "陋室銘", "岳陽樓記", "醉翁亭記", "雜說·馬說")


def load_simplified_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            mapping[parts[0]] = parts[1]
    return mapping


def to_simplified(text: str, mapping: dict[str, str]) -> str:
    return "".join(mapping.get(char, char) for char in text)


def clauses_of(text: str) -> list[str]:
    buffer: list[str] = []
    found: list[str] = []

    def flush() -> None:
        piece = "".join(buffer).strip()
        buffer.clear()
        if len(piece) >= 2:
            found.append(piece[:CLAUSE_CHARS])

    for char in text:
        if char in _PUNCT:
            flush()
        else:
            buffer.append(char)
    flush()
    return found


def _works_in(node, fallback: str):
    if isinstance(node, list):
        for item in node:
            yield from _works_in(item, fallback)
        return
    if not isinstance(node, dict):
        return
    title = str(node.get("chapter") or node.get("title") or fallback)
    paragraphs = node.get("paragraphs")
    if isinstance(paragraphs, list) and paragraphs and all(isinstance(item, str) for item in paragraphs):
        yield title, [str(item) for item in paragraphs]
    for value in node.values():
        if isinstance(value, (dict, list)):
            yield from _works_in(value, title)


def iter_works(data_dir: Path | None = None):
    root = data_dir or DATA_DIR
    mapping = load_simplified_map(root / "TSCharacters.txt")
    files = [
        ("tangshisanbaishou.json", None),
        ("sanzijing.json", None),
        ("dizigui.json", None),
        ("qianziwen.json", None),
        ("lunyu.json", None),
        ("guwenguanzhi.json", _PROSE),
    ]
    for name, allow in files:
        data = json.loads((root / name).read_text(encoding="utf-8"))
        for title, paragraphs in _works_in(data, name):
            if allow is not None and not any(piece in title for piece in allow):
                continue
            simplified = to_simplified(title, mapping).strip()
            lines: list[str] = []
            for paragraph in paragraphs:
                cleaned = _NOTE.sub("", to_simplified(paragraph, mapping))
                lines.extend(clause for clause in clauses_of(cleaned) if clause != "一作")
            if simplified and lines:
                yield simplified, lines


def pairs_of(title: str, lines: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if title and title != lines[0]:
        pairs.append((title[:CLAUSE_CHARS], lines[0]))
    for prev, nxt in zip(lines, lines[1:]):
        if prev != nxt:
            pairs.append((prev, nxt))
    return pairs


def _is_val(title: str) -> bool:
    if title in _KEEP:
        return False
    digest = hashlib.sha256(f"{SPLIT_SEED}:{title}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / 2**32
    return bucket < 0.08


def write_lesson_split(data_dir: Path | None = None, out_dir: Path | None = None, log=print) -> dict:
    dest = out_dir or TASK_DIR
    dest.mkdir(parents=True, exist_ok=True)
    train: list[tuple[str, str]] = []
    val: list[tuple[str, str]] = []
    works = 0
    for title, lines in iter_works(data_dir):
        works += 1
        bucket = val if _is_val(title) else train
        bucket.extend(pairs_of(title, lines))

    def dump(path: Path, rows: list[tuple[str, str]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for head, gloss in rows:
                handle.write(json.dumps({"bank": "zh", "head": head, "gloss": gloss}, ensure_ascii=False))
                handle.write("\n")

    dump(dest / "train.jsonl", train)
    dump(dest / "val.jsonl", val)
    summary = {"works": works, "train_pairs": len(train), "val_pairs": len(val)}
    (dest / "split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"课文 {works} 篇，训练 {len(train)} 句，留出 {len(val)} 句")
    return summary


def norm_utterance(text: str) -> str:
    return "".join(char for char in text.strip() if char not in _PUNCT and not char.isspace())[:CLAUSE_CHARS]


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
<title>课文接句</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.65 "Segoe UI","Microsoft YaHei",sans-serif; background:#0f1115; color:#e6e8ee; }
  header { padding:16px 20px 8px; }
  header b { color:#9ecbff; font-size:18px; }
  header p { margin:8px 0 0; color:#8b93a7; font-size:13px; max-width:880px; }
  form { display:flex; gap:10px; padding:8px 20px 12px; }
  input { flex:1; height:44px; border-radius:10px; border:1px solid #2b3242; background:#12151d; color:#e6e8ee; padding:0 12px; font:inherit; }
  button { height:44px; padding:0 16px; border:0; border-radius:10px; background:#2563eb; color:#fff; font:inherit; cursor:pointer; }
  .examples { display:flex; gap:8px; flex-wrap:wrap; padding:0 20px 16px; }
  .examples button { height:32px; background:#1b1f2a; color:#c9d3e8; border:1px solid #2b3242; }
  #out { display:grid; grid-template-columns:1fr 1fr; gap:14px; padding:0 20px 28px; }
  @media (max-width:800px) { #out { grid-template-columns:1fr; } }
  article { background:#161922; border:1px solid #242938; border-radius:12px; padding:12px 14px; min-height:140px; }
  h2 { margin:0 0 8px; font-size:16px; }
  .tag { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; margin-bottom:8px; }
  .open { background:#3b2a12; color:#f0b357; }
  .collapsed { background:#12321f; color:#5fd08a; }
  .empty { background:#222632; color:#9aa3b5; }
  .hit { background:#1b2a3d; color:#9ecbff; }
  .line { margin:6px 0; padding:8px; background:#12151d; border-radius:8px; white-space:pre-wrap; word-break:break-word; }
  .meta { color:#7b8394; font-size:12px; }
</style>
</head>
<body>
<header>
  <b>用课文接下一句</b>
  <p>__BLURB__</p>
</header>
<form id="f">
  <input id="q" placeholder="输入一句课文，例如：床前明月光" autocomplete="off">
  <button type="submit">接句</button>
</form>
<div class="examples">
  <button type="button" data-q="床前明月光">床前明月光</button>
  <button type="button" data-q="白日依山尽">白日依山尽</button>
  <button type="button" data-q="人之初">人之初</button>
  <button type="button" data-q="学而时习之">学而时习之</button>
  <button type="button" data-q="静夜思">静夜思</button>
  <button type="button" data-q="今天天气怎么样">今天天气怎么样</button>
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
  var left = el("article");
  left.appendChild(el("h2", null, "突触场"));
  var field = data.field;
  var cls = field.state === "stable" || field.state === "collapsed" ? "collapsed" : (field.state === "empty" || !field.lines.length ? "empty" : "open");
  left.appendChild(el("div", "tag " + cls, field.label));
  if (!field.lines.length) left.appendChild(el("div", "line", "∅  没有下一句"));
  field.lines.forEach(function (line) {
    var box = el("div", "line", line.text);
    box.appendChild(el("div", "meta", "概率 " + line.p));
    left.appendChild(box);
  });
  var right = el("article");
  right.appendChild(el("h2", null, "Transformer"));
  right.appendChild(el("div", "tag hit", "逐字生成的下一句"));
  right.appendChild(el("div", "line", data.transformer || "∅"));
  out.appendChild(left);
  out.appendChild(right);
}
function go(text) {
  q.value = text;
  fetch("/api/reply?q=" + encodeURIComponent(text)).then(function (r) { return r.json(); }).then(render);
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


def serve(host: str = "127.0.0.1", port: int = 8795, log=print, task_dir: Path | None = None) -> int:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    from .dictdata import load_rows
    from .dicttransformer import generate, load_trained

    root = task_dir or TASK_DIR
    rows = load_rows(root / "used_train.jsonl")
    field = fit_field(rows)
    model, vocab, config, device = load_trained(root)
    beam = int(config.get("beam", 4))
    max_src = int(config.get("max_src", 24))
    max_len = int(config.get("max_tgt", 40))
    lock = threading.Lock()
    blurb = (
        f"训练句 {len(rows)} 条，Transformer 16 轮、dropout 关掉，训练损失约 3.4。"
        "来源是唐诗三百首、论语、三字经、弟子规、千字文，以及古文观止里和课文同篇的几篇，已转成简体。"
        "部编版现代课文没有收。输入上一句，两边都只接下一句，不是自由问答。"
        "突触场把见过的下一句留在概率里；只见过一次也不标成稳住。Transformer 逐字生成。"
    )
    page = PAGE.replace("__BLURB__", blurb).encode("utf-8")
    log(f"课文接句已载入，训练句 {len(rows)}，设备 {device}。")

    def reply(text: str) -> dict:
        key = norm_utterance(text)
        with lock:
            generated = generate(model, vocab, "zh", key, device, beam=beam, max_len=max_len, max_src=max_src) if key else ""
        return {"q": text.strip(), "field": field_reply(field, text), "transformer": generated}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = page
                kind = "text/html; charset=utf-8"
            elif parsed.path == "/api/reply":
                q = parse_qs(parsed.query).get("q", [""])[0]
                body = json.dumps(reply(q), ensure_ascii=False).encode("utf-8")
                kind = "application/json; charset=utf-8"
            else:
                body = b"not found"
                kind = "text/plain; charset=utf-8"
                self.send_response(404)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
