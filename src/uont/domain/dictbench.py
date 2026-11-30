"""词典对照台。

同一批词条各喂一遍：突触场，以及加一平滑后取最大。
传统这一侧不是 8777 上那个按字符续写的模型。词典任务是词条到释义，
字符模型对不上。未见词条时，传统退回本词典里出现次数最多的释义。
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

from .field import SynapseField

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "dict"
_STOP = frozenset(
    {"a", "an", "the", "to", "of", "and", "or", "for", "in", "on", "at", "by", "with"}
)
_SENSE_CAP = 8
_TEXT_CAP = 360


def _clip(text: str) -> str:
    if len(text) <= _TEXT_CAP:
        return text
    return text[:_TEXT_CAP] + "…"


def norm_head(text: str) -> str:
    return " ".join(text.strip().split()).casefold()


def ec_keys(gloss: str) -> list[str]:
    """英汉索引只收短释义。去掉开头的 to / a / the，单独的虚词不建突触。"""
    g = norm_head(gloss)
    if not g or len(g) > 48:
        return []
    words = g.split(" ")
    if len(words) > 5:
        return []
    out: list[str] = []

    def add(key: str) -> None:
        parts = key.split(" ")
        if not key or key in _STOP or key in out:
            return
        if all(part in _STOP for part in parts):
            return
        out.append(key)

    add(g)
    if len(words) >= 2 and words[0] in {"to", "a", "an", "the"}:
        add(" ".join(words[1:]))
    return out


@dataclass
class TradRead:
    text: str | None
    invented: bool
    tied: int
    count: int


class ArgmaxTable:
    """见过的词条取次数最大的释义。没见过就退回本词典的最高频释义。"""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = {}
        self.unigram: dict[str, int] = {}

    def fit(self, context: str, word: str, times: int = 1) -> None:
        bag = self.counts.setdefault(context, {})
        bag[word] = bag.get(word, 0) + times
        self.unigram[word] = self.unigram.get(word, 0) + times

    def read(self, context: str) -> TradRead:
        bag = self.counts.get(context)
        invented = False
        if not bag:
            bag = self.unigram
            invented = True
        if not bag:
            return TradRead(None, True, 0, 0)
        top = max(bag.values())
        winners = [word for word, count in bag.items() if count == top]
        return TradRead(winners[0], invented, len(winners), top if not invented else 0)


@dataclass
class Bank:
    id: str
    title: str
    source: str
    field_model: SynapseField = field(default_factory=SynapseField)
    trad: ArgmaxTable = field(default_factory=ArgmaxTable)
    pinyin: dict[str, str] = field(default_factory=dict)
    heads: int = 0

    def fit(self, head: str, gloss: str, pinyin: str = "") -> None:
        key = norm_head(head)
        text = " ".join(gloss.split())
        if not key or not text:
            return
        fresh = key not in self.field_model.counts
        self.field_model.fit(key, text, 1)
        self.trad.fit(key, text, 1)
        if fresh:
            self.heads += 1
        if pinyin and key not in self.pinyin:
            self.pinyin[key] = pinyin.strip()


def lookup_bank(bank: Bank, query: str) -> dict:
    key = norm_head(query)
    got = bank.field_model.read(key, write_back=False) if key else None
    trad = bank.trad.read(key) if key else TradRead(None, True, 0, 0)
    if got is None or not got.probabilities:
        field_payload = {
            "state": "high_entropy",
            "label": "没有这条边，不交给提问者",
            "rho": None,
            "transmissions": 0,
            "senses": [],
            "omitted": 0,
        }
    else:
        ranked = sorted(got.probabilities.items(), key=lambda item: (-item[1], item[0]))
        senses = []
        bag = bank.field_model.counts.get(key, {})
        for text, prob in ranked[:_SENSE_CAP]:
            senses.append({"text": _clip(text), "p": round(prob, 4), "n": bag.get(text, 0)})
        total = bank.field_model.total(key)
        if got.given:
            label = "稳定性达到阈值，交给提问者"
        else:
            label = "稳定性不够，不交给提问者"
        field_payload = {
            "state": got.state,
            "label": label,
            "rho": None if got.rho is None else round(got.rho, 4),
            "transmissions": total,
            "senses": senses,
            "omitted": max(0, len(ranked) - len(senses)),
        }
    if trad.text is None:
        trad_payload = {
            "text": "",
            "invented": True,
            "tied": 0,
            "label": "这本词典是空的",
        }
    elif trad.invented:
        trad_payload = {
            "text": _clip(trad.text),
            "invented": True,
            "tied": trad.tied,
            "label": "词条不在这本词典里，退回了本词典出现最多的释义",
        }
    elif trad.tied > 1:
        trad_payload = {
            "text": _clip(trad.text),
            "invented": False,
            "tied": trad.tied,
            "label": f"有 {trad.tied} 条次数相同，只留下先写入的一条",
        }
    else:
        trad_payload = {
            "text": _clip(trad.text),
            "invented": False,
            "tied": 1,
            "label": "取了次数最多的释义",
        }
    return {
        "id": bank.id,
        "title": bank.title,
        "source": bank.source,
        "pinyin": bank.pinyin.get(key, ""),
        "field": field_payload,
        "trad": trad_payload,
    }


@dataclass
class Bench:
    banks: list[Bank]

    def lookup(self, query: str) -> dict:
        q = query.strip()
        return {"q": q, "banks": [lookup_bank(bank, q) for bank in self.banks]}

    def status(self) -> dict:
        return {
            "banks": [
                {"id": bank.id, "title": bank.title, "heads": bank.heads, "source": bank.source}
                for bank in self.banks
            ]
        }


def _load_chinese(path: Path, bank: Bank, log: Callable[[str], None]) -> None:
    log(f"读入汉语词典 {path.name}")
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    for row in rows:
        bank.fit(str(row.get("word", "")), str(row.get("explanation", "")), str(row.get("pinyin", "")))
    log(f"  汉语词条 {bank.heads}")


def _load_wordset(path: Path, bank: Bank) -> None:
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    items = rows.values() if isinstance(rows, dict) else rows
    for row in items:
        word = str(row.get("word", ""))
        for meaning in row.get("meanings") or []:
            defin = str(meaning.get("def", "")).strip()
            if not defin:
                continue
            part = str(meaning.get("speech_part", "")).strip()
            gloss = f"{part}：{defin}" if part else defin
            bank.fit(word, gloss)


def _load_english(root: Path, bank: Bank, log: Callable[[str], None]) -> None:
    files = sorted((root / "wordset").glob("*.json"))
    if files:
        log(f"读入英语词典 wordset（{len(files)} 个文件）")
        for path in files:
            _load_wordset(path, bank)
        log(f"  英语词条 {bank.heads}")
        return
    path = root / "english.json"
    log(f"读入英语词典 {path.name}")
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if isinstance(rows, dict):
        items = rows.items()
    else:
        items = ((row.get("word", ""), row.get("definition", "")) for row in rows)
    for word, defin in items:
        if isinstance(defin, list):
            defin = " ".join(str(part) for part in defin)
        bank.fit(str(word), str(defin))
    log(f"  英语词条 {bank.heads}")


def _load_characters(path: Path, bank: Bank, log: Callable[[str], None]) -> None:
    log(f"读入汉语单字 {path.name}")
    before = bank.heads
    text = path.read_text(encoding="utf-8").strip()
    if not text.startswith("["):
        text = "[" + text
    if not text.endswith("]"):
        text = text + "]"
    rows = json.loads(text)
    for row in rows:
        char = str(row.get("char", ""))
        readings = []
        for item in row.get("pronunciations") or []:
            pinyin = str(item.get("pinyin", "")).strip()
            if pinyin:
                readings.append(pinyin)
            for explanation in item.get("explanations") or []:
                content = " ".join(str(explanation.get("content", "")).split())
                if not content:
                    continue
                gloss = f"{pinyin}：{content}" if pinyin else content
                bank.fit(char, gloss, pinyin)
        if readings:
            bank.pinyin[norm_head(char)] = " / ".join(dict.fromkeys(readings))
    log(f"  单字新词头 {bank.heads - before}")


def _iter_cedict(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            try:
                left, rest = line.split("[", 1)
                pinyin, glosses = rest.split("]", 1)
            except ValueError:
                continue
            parts = left.split()
            if len(parts) < 2:
                continue
            senses = []
            for part in glosses.strip().strip("/").split("/"):
                part = part.strip()
                if not part or part.startswith("CL:"):
                    continue
                senses.append(part)
            if senses:
                yield parts[0], parts[1], pinyin.strip(), senses


def _load_cedict(path: Path, ce: Bank, ec: Bank, log: Callable[[str], None]) -> None:
    log(f"读入英汉词典 {path.name}")
    for trad, simp, pinyin, senses in _iter_cedict(path):
        for sense in senses:
            ce.fit(simp, sense, pinyin)
            if trad != simp:
                ce.fit(trad, sense, pinyin)
            for key in ec_keys(sense):
                ec.fit(key, simp)
    log(f"  汉英词头 {ce.heads}，英汉词头 {ec.heads}")


def load_bench(data_dir: Path | None = None, log: Callable[[str], None] = print) -> Bench:
    root = data_dir or DATA_DIR
    chinese = root / "chinese-word.json"
    cedict = root / "cedict.txt.gz"
    wordset = list((root / "wordset").glob("*.json"))
    english = root / "english.json"
    missing = []
    if not chinese.is_file():
        missing.append(f"汉语 {chinese}")
    if not wordset and not english.is_file():
        missing.append(f"英语 {root / 'wordset'}")
    if not cedict.is_file():
        missing.append(f"英汉 {cedict}")
    if missing:
        raise FileNotFoundError("缺少词典文件：\n" + "\n".join(missing))
    zh = Bank("zh", "汉语词典", "码谱 chinese-dictionary 词表与单字，MIT")
    if wordset:
        en_source = "Wordset 英语词典，CC BY-SA 4.0"
    else:
        en_source = "Webster's Unabridged，公有领域，adambom/dictionary"
    en = Bank("en", "英语词典", en_source)
    ce = Bank("ce", "英汉字典 · 汉字查英文", "CC-CEDICT，CC BY-SA 4.0")
    ec = Bank("ec", "英汉字典 · 英文查汉字", "CC-CEDICT，CC BY-SA 4.0")
    _load_chinese(chinese, zh, log)
    characters = root / "char_detail.json"
    if characters.is_file():
        _load_characters(characters, zh, log)
    _load_english(root, en, log)
    _load_cedict(cedict, ce, ec, log)
    return Bench([zh, en, ce, ec])


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>词典对照 · 突触场 / 传统取最大</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;
         background:#0f1115; color:#e6e8ee; }
  header { padding:16px 20px 8px; }
  header b { color:#9ecbff; font-size:18px; }
  header p { margin:8px 0 0; color:#8b93a7; font-size:13px; max-width:860px; }
  form { display:flex; gap:10px; padding:8px 20px 16px; }
  input { flex:1; height:44px; border-radius:10px; border:1px solid #2b3242;
          background:#12151d; color:#e6e8ee; padding:0 12px; font:inherit; }
  button { height:44px; padding:0 16px; border:0; border-radius:10px;
           background:#2563eb; color:#fff; font:inherit; cursor:pointer; }
  .examples { display:flex; gap:8px; flex-wrap:wrap; padding:0 20px 16px; }
  .examples button { height:32px; background:#1b1f2a; color:#c9d3e8; border:1px solid #2b3242; }
  #out { display:grid; grid-template-columns:1fr 1fr; gap:14px; padding:0 20px 28px; }
  @media (max-width:800px) { #out { grid-template-columns:1fr; } }
  article { background:#161922; border:1px solid #242938; border-radius:12px; padding:12px 14px; }
  article h2 { margin:0; font-size:16px; }
  article .src { color:#7b8394; font-size:12px; margin:2px 0 10px; }
  .col { margin-top:10px; padding-top:8px; border-top:1px dashed #2b3242; }
  .who { font-size:12px; color:#8ab4f8; margin-bottom:4px; }
  .tag { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; margin-bottom:6px; }
  .open { background:#3b2a12; color:#f0b357; }
  .collapsed { background:#12321f; color:#5fd08a; }
  .empty { background:#222632; color:#9aa3b5; }
  .invented { background:#3b1518; color:#f0a0a8; }
  .hit { background:#1b2a3d; color:#9ecbff; }
  .sense { margin:6px 0; padding:6px 8px; background:#12151d; border-radius:8px; }
  .meta { color:#7b8394; font-size:12px; }
  .answer { white-space:pre-wrap; word-break:break-word; }
</style>
</head>
<body>
<header>
  <b>同一批词典，两边各答一次</b>
  <p>新架构是突触场：释义是倾向，概率写在「词头 → 释义」这条突触上。只出现一次的义项不会收成稳定答案，多种义项保持并排。传统是加一平滑后取次数最大的一条；这本词典里没有的词，它会退回本词典里出现最多的释义。它不是 8777 上那个按字符续写的模型。查询不写回。</p>
</header>
<form id="f">
  <input id="q" placeholder="输入一个汉字或英文单词" autocomplete="off">
  <button type="submit">对照</button>
</form>
<div class="examples">
  <button type="button" data-q="自由">自由</button>
  <button type="button" data-q="银行">银行</button>
  <button type="button" data-q="爱">爱</button>
  <button type="button" data-q="love">love</button>
  <button type="button" data-q="bank">bank</button>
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

function tagClass(field, trad) {
  if (field.state === "empty" || !field.senses.length) return "empty";
  if (field.state === "stable" || field.state === "collapsed") return "collapsed";
  return "open";
}

function render(data) {
  out.textContent = "";
  data.banks.forEach(function (bank) {
    var card = el("article");
    card.appendChild(el("h2", null, bank.title));
    var src = bank.source;
    if (bank.pinyin) src += " · " + bank.pinyin;
    card.appendChild(el("div", "src", src));

    var left = el("div", "col");
    left.appendChild(el("div", "who", "突触场"));
    var field = bank.field;
    left.appendChild(el("div", "tag " + tagClass(field), field.label));
    var extra = "传递 " + field.transmissions + " 次";
    if (field.rho != null) extra += " · 领先边际 " + field.rho;
    if (field.omitted) extra += " · 还有 " + field.omitted + " 条未展开";
    left.appendChild(el("div", "meta", extra));
    if (!field.senses.length) {
      left.appendChild(el("div", "answer", "∅  没有这条突触，不编一条释义。"));
    }
    field.senses.forEach(function (sense) {
      var box = el("div", "sense");
      box.appendChild(el("div", "answer", sense.text));
      box.appendChild(el("div", "meta", "概率 " + sense.p + " · 次数 " + sense.n));
      left.appendChild(box);
    });

    var right = el("div", "col");
    right.appendChild(el("div", "who", "传统 · 加一平滑取最大"));
    var trad = bank.trad;
    right.appendChild(el("div", "tag " + (trad.invented ? "invented" : "hit"), trad.label));
    right.appendChild(el("div", "sense answer", trad.text || "（没有输出）"));

    card.appendChild(left);
    card.appendChild(right);
    out.appendChild(card);
  });
}

function go(text) {
  q.value = text;
  fetch("/api/lookup?q=" + encodeURIComponent(text))
    .then(function (r) { return r.json(); })
    .then(render)
    .catch(function (err) {
      out.textContent = "";
      out.appendChild(el("article", null, "查询失败：" + err));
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


class DictHandler(BaseHTTPRequestHandler):
    bench: Bench | None = None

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
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/lookup":
            q = parse_qs(parsed.query).get("q", [""])[0]
            assert self.bench is not None
            raw = json.dumps(self.bench.lookup(q), ensure_ascii=False).encode("utf-8")
            self._send(200, raw, "application/json; charset=utf-8")
            return
        if parsed.path == "/api/status":
            assert self.bench is not None
            raw = json.dumps(self.bench.status(), ensure_ascii=False).encode("utf-8")
            self._send(200, raw, "application/json; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")


def serve(
    host: str = "127.0.0.1",
    port: int = 8788,
    log: Callable[[str], None] = print,
    data_dir: Path | None = None,
) -> int:
    bench = load_bench(data_dir, log=log)
    DictHandler.bench = bench
    httpd = None
    bound = port
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), DictHandler)
            bound = candidate
            break
        except OSError:
            continue
    if httpd is None:
        log(f"端口 {port} 起连续 20 个都被占用")
        return 1
    url = f"http://{host}:{bound}/"
    log("")
    log("=" * 60)
    log(f"词典对照已启动：{url}")
    for bank in bench.banks:
        log(f"  {bank.title}：{bank.heads} 个词头")
    log("查询不写回。Ctrl+C 结束。")
    log("=" * 60)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("已停止。")
    finally:
        httpd.server_close()
    return 0
