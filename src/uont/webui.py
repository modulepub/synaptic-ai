"""本地网页对话界面（只用标准库，无前端构建）。

启动：python run.py web
      python run.py web --port 8777 --host 127.0.0.1

界面上能直接看到框架自己的量：跨度 U、可交换性 E、缺口信号，
以及「不懂 -> 主动提问 -> 当场学会」这条链。
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from .config import Config
from .dialogue.format import normalize_answer, topic_of
from .errors import TeacherError
from .monitor import self_consistency
from .runtime import Runtime, build_runtime

PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>uont · 不确定性本体论对话</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
         background:#0f1115; color:#e6e8ee; height:100vh; display:flex; flex-direction:column; }
  header { padding:10px 18px; background:#161922; border-bottom:1px solid #242938;
           display:flex; gap:16px; align-items:baseline; flex-wrap:wrap; }
  header b { color:#9ecbff; font-weight:600; }
  header span { color:#7b8394; font-size:12.5px; }
  #log { flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:14px; }
  .msg { max-width:min(760px,92%); padding:10px 14px; border-radius:12px; white-space:pre-wrap;
         word-break:break-word; }
  .me { align-self:flex-end; background:#1d4ed8; color:#fff; border-bottom-right-radius:4px; }
  .bot { align-self:flex-start; background:#1b1f2a; border:1px solid #262c3a; border-bottom-left-radius:4px; }
  .bot .who { color:#8ab4f8; font-size:12px; margin-bottom:4px; }
  .diag { margin-top:8px; padding-top:8px; border-top:1px dashed #2b3242; color:#8b93a7; font-size:12px; }
  .diag b { color:#c9d3e8; font-weight:600; }
  details { margin-top:6px; }
  summary { cursor:pointer; color:#7b8394; font-size:12px; }
  pre { margin:6px 0 0; padding:8px; background:#12151d; border-radius:8px; overflow-x:auto;
        font-size:12px; color:#a8b0c2; }
  .tag { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11.5px; margin-right:6px; }
  .ask { background:#3b2a12; color:#f0b357; }
  .learn { background:#12321f; color:#5fd08a; }
  .self { background:#1b2a3d; color:#6fa8dc; }
  footer { padding:12px 18px 16px; background:#161922; border-top:1px solid #242938;
           display:flex; gap:10px; align-items:center; }
  textarea { flex:1; resize:none; height:44px; padding:10px 12px; border-radius:10px;
             border:1px solid #2b3242; background:#0f1115; color:#e6e8ee; font:inherit; outline:none; }
  textarea:focus { border-color:#3b82f6; }
  button { height:44px; padding:0 18px; border-radius:10px; border:0; background:#2563eb;
           color:#fff; font:inherit; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  label { color:#7b8394; font-size:12.5px; display:flex; align-items:center; gap:6px; user-select:none; }
</style>
</head>
<body>
<header>
  <b>uont</b><span id="meta">加载中…</span>
</header>
<div id="log"></div>
<footer>
  <textarea id="q" placeholder="问点什么……（Enter 发送，Shift+Enter 换行）"></textarea>
  <label><input type="checkbox" id="auto" checked> 自动学习</label>
  <button id="send">发送</button>
</footer>
<script>
var log = document.getElementById('log');
var q = document.getElementById('q');
var send = document.getElementById('send');
var auto = document.getElementById('auto');

function add(cls, text, who) {
  var d = document.createElement('div');
  d.className = 'msg ' + cls;
  if (who) { var w = document.createElement('div'); w.className = 'who'; w.textContent = who; d.appendChild(w); }
  var body = document.createElement('div');
  body.textContent = text;
  d.appendChild(body);
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
  return d;
}

function pct(x) { return (Math.round(x * 1000) / 1000).toFixed(3); }

function renderDiag(node, r) {
  var d = document.createElement('div');
  d.className = 'diag';
  var tags = '';
  if (r.asked) tags += '<span class="tag ask">主动提问</span>';
  if (r.learned) tags += '<span class="tag learn">已学会</span>';
  if (!r.asked) tags += '<span class="tag self">自答</span>';
  var html = tags;
  html += 'U=<b>' + pct(r.U) + '</b>（U_hidden ' + pct(r.U_hidden) + ' / U_tv ' + pct(r.U_tv) + '）';
  html += ' · E=<b>' + pct(r.E) + '</b> · 通道=<b>' + r.channel + '</b>';
  html += ' · 惊异度=<b>' + pct(r.surprisal) + '</b> · 缺口评分=<b>' + pct(r.gap) + '</b>';
  if (r.asked && r.U_after !== undefined) html += ' · 学后 U=<b>' + pct(r.U_after) + '</b>';
  d.innerHTML = html;
  node.appendChild(d);

  var det = document.createElement('details');
  var s = document.createElement('summary');
  s.textContent = '看细节';
  det.appendChild(s);
  var pre = document.createElement('pre');
  var lines = [];
  if (r.candidates && r.candidates.length) lines.push('候选凸集：' + r.candidates.slice(0, 5).join(' | '));
  if (r.reasons && r.reasons.length) lines.push('触发原因：\\n  - ' + r.reasons.join('\\n  - '));
  if (r.teacher) lines.push('教师：' + r.teacher);
  if (r.teacher_answer) lines.push('教师答案：' + r.teacher_answer);
  if (r.learn) lines.push('后训练：召回 ' + r.learn.recall_before + ' -> ' + r.learn.recall_after +
    '，损失 ' + r.learn.loss_before + ' -> ' + r.learn.loss_after +
    '，步数 ' + r.learn.steps + '，新增词表 ' + r.learn.new_tokens);
  if (r.teacher_error) lines.push('教师不可用：' + r.teacher_error);
  pre.textContent = lines.join('\\n') || '（无附加信息）';
  det.appendChild(pre);
  node.appendChild(det);
}

function sendMsg() {
  var msg = q.value.trim();
  if (!msg) return;
  add('me', msg, '你');
  q.value = '';
  send.disabled = true;
  fetch('/api/chat', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: msg, auto_learn: auto.checked})
  }).then(function (r) { return r.json(); }).then(function (r) {
    if (r.error) { add('bot', '出错：' + r.error, 'uont'); return; }
    var node = add('bot', r.answer || '（无输出）', 'uont');
    renderDiag(node, r);
    if (r.asked && r.teacher_answer && !r.learned) {
      var extra = document.createElement('div');
      extra.className = 'diag';
      extra.textContent = '教师（' + r.teacher + '）：' + r.teacher_answer;
      node.appendChild(extra);
    }
    refreshMeta();
  }).catch(function (e) {
    add('bot', '请求失败：' + e, 'uont');
  }).finally(function () { send.disabled = false; q.focus(); });
}

function refreshMeta() {
  fetch('/api/status').then(function (r) { return r.json(); }).then(function (s) {
    document.getElementById('meta').textContent =
      '参数 ' + s.model.params.toLocaleString() + ' · 词表 ' + s.model.vocab_size +
      ' · 已学事实 ' + s.n_facts + ' · 对话 ' + s.memory + ' 轮' +
      ' · 约束 ' + (s.constraints.length || 0);
  }).catch(function () {});
}

send.onclick = sendMsg;
q.addEventListener('keydown', function (e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
});
refreshMeta();
q.focus();
</script>
</body>
</html>
"""


class ChatHandler(BaseHTTPRequestHandler):
    runtime: Runtime
    lock = threading.Lock()
    server_version = "uont"

    # ------------------------------------------------------------ HTTP
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif self.path.startswith("/api/status"):
            self._json(self._status())
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self) -> None:
        if not self.path.startswith("/api/chat"):
            self._send(404, "text/plain; charset=utf-8", b"not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._json({"error": "请求体不是合法 JSON"}, code=400)
            return
        try:
            self._json(self._chat(str(body.get("message", "")), bool(body.get("auto_learn", True))))
        except Exception as exc:  # 单次请求失败不该让服务挂掉
            self._json({"error": f"{type(exc).__name__}: {exc}"}, code=500)

    def log_message(self, *args: Any) -> None:  # 静默：只在启动时提示 URL
        return

    # ------------------------------------------------------------ 业务
    def _chat(self, message: str, auto_learn: bool) -> dict[str, Any]:
        q = message.strip()
        if not q:
            return {"error": "空消息"}
        rt = self.runtime
        unk = rt.bundle.tokenizer.unknown_ratio(q)
        mem = rt.memory.retrieval_score(q)
        with self.lock:  # 模型是可变状态，串行化请求
            sc = self_consistency(lambda x: rt.pipeline.answer(x)[0].text, q, n_variants=2)
            ans, pol, l1 = rt.pipeline.answer(
                q, unk_ratio=unk, memory_score=mem, consistency=float(sc["score"])
            )
            out: dict[str, Any] = {
                "answer": ans.text,
                "alternatives": ans.alternatives[:3],
                "U": ans.U,
                "U_hidden": ans.U_hidden,
                "U_tv": ans.U_tv,
                "U_before": ans.U_before,
                "U_after": ans.U_after,
                "mu": ans.mu,
                "E": ans.E,
                "channel": ans.channel,
                "surprisal": ans.surprisal,
                "novelty_z": ans.novelty_z,
                "gap": ans.gap,
                "consistency": float(sc["score"]),
                "candidates": [c.text for c in l1.candidates.top(5)],
                "asked": False,
                "teacher": "",
                "teacher_answer": "",
                "learned": False,
                "learn": None,
                "reasons": list(ans.decision.reasons),
            }
            need = ans.decision.should_ask
            if not need:
                rt.selfmodel.observe(q, ans.text, ans.U, ans.E, learned=False, asked=False)
                rt.memory.record(q, ans.text, provider="self", U=ans.U, E=ans.E)
                return out

            try:
                tans = rt.router.ask(q)
            except TeacherError as exc:
                out["teacher_error"] = str(exc)
                return out

            answer = normalize_answer(tans.text)
            out.update(asked=True, teacher=tans.provider, teacher_answer=answer)
            if not (auto_learn and answer):
                return out

            # replay 只取少量：实测 20 条 × 权重 2.0 会稀释新事实，8 条足够防遗忘
            replay = [p.as_tuple() for p in rt.corpus_pairs()[:8]]
            res = rt.tuner.learn_to_target([(q, answer)], replay_pairs=replay)
            out["learned"] = True
            out["learn"] = res.as_dict()
            rt.memory.record(
                q, answer, provider=tans.provider, tier=tans.tier,
                U=ans.U, E=ans.E, asked_teacher=True, learned=True,
            )
            rt.selfmodel.learn(topic_of(q) or q[:12], answer)
            rt.save()
            rt.selfmodel.observe(q, answer, ans.U, ans.E, learned=True, asked=True)
            ans2, _, _ = rt.pipeline.answer(
                q,
                unk_ratio=rt.bundle.tokenizer.unknown_ratio(q),
                memory_score=rt.memory.retrieval_score(q),
            )
            out["U_after"] = ans2.U
            out["surprisal_after"] = ans2.surprisal
            out["answer_after"] = ans2.text
            return out

    def _status(self) -> dict[str, Any]:
        rt = self.runtime
        rep = rt.selfmodel.report()
        return {
            "model": rt.bundle.backend.describe(),
            "n_facts": len(rep["facts"]),
            "facts": [[k, v["value"]] for k, v in list(rep["facts"].items())[-8:]],
            "memory": len(rt.memory),
            "constraints": rt.pipeline.registry.ids(),
            "modules": rt.gate.snapshot(),
        }

    # ------------------------------------------------------------ 工具
    def _json(self, payload: dict[str, Any], code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(code, "application/json; charset=utf-8", body)

    def _send(self, code: int, ctype: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def serve(
    cfg: Config,
    host: str = "127.0.0.1",
    port: int = 8777,
    log: Callable[[str], None] = print,
) -> int:
    rt = build_runtime(cfg, log=log)
    ChatHandler.runtime = rt

    httpd = None
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, candidate), ChatHandler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        log(f"端口 {port} 起连续 20 个都被占用，请用 --port 换一段")
        return 1

    url = f"http://{host}:{port}/"
    log("")
    log("=" * 60)
    log(f"uont 对话界面已启动：{url}")
    log(f"模型：{rt.bundle.backend.describe()}")
    log("在浏览器打开上面的地址即可；Ctrl+C 结束。")
    log("=" * 60)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("\n已停止。")
    finally:
        httpd.server_close()
    return 0
