"""同数据同指标：精确查表 / 突触场 / 小 Transformer。

三个问题分开测：

1. **一定会有响应吗**（totality）：拿没见过的上下文去问，谁给得出答案。
2. **见过的上下文谁更准**（seen top-1）。
3. **没见过的上下文谁更准**（unseen top-1）——这一项才是「泛化」，
   查表在这一项上按构造恒为 0。

再加一条「语料进入后泛化是否上升」的曲线：训练集比例 25/50/75/100%，
看未见上下文的准确率怎么走。这条正好对应「域内自发显现、结构约束趋于准确」。

所有模型吃同一批样本、同一个切分、同一个指标；Transformer 的窗口比突触场更宽
（8 对 4），是对突触场不利的设置，故意这么留。
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .graded import LEVELS, GradedField

CTX = 8
SPLIT_SEED = 20261102
UNSEEN_RATE = 0.2


@dataclass
class Sample:
    context: str
    word: str


@dataclass
class Result:
    name: str
    totality: float
    seen_top1: float
    unseen_top1: float
    note: str = ""

    def as_row(self) -> dict[str, object]:
        return {
            "模型": self.name,
            "必有响应": f"{self.totality:.3f}",
            "见过准确": f"{self.seen_top1:.3f}",
            "未见准确": f"{self.unseen_top1:.3f}",
            "说明": self.note,
        }


# ------------------------------------------------------------------ 数据
def load_samples(corpus: str, ctx: int = CTX) -> list[Sample]:
    stream = [ch for ch in corpus if not ch.isspace()]
    return [Sample("".join(stream[i - ctx : i]), stream[i]) for i in range(ctx, len(stream))]


def split(samples: Sequence[Sample], rate: float = UNSEEN_RATE) -> tuple[list[Sample], list[Sample]]:
    """按上下文整组切分：同一上下文只出现在一边。"""
    train: list[Sample] = []
    test: list[Sample] = []
    for s in samples:
        h = int(hashlib.sha1(s.context.encode("utf-8")).hexdigest()[:8], 16) % 1000
        (test if h < int(rate * 1000) else train).append(s)
    return train, test


# ------------------------------------------------------------------ 基线
class ExactTable:
    """精确查表基线：只有精确上下文一级，查不到就空。这不是突触场。"""

    def __init__(self) -> None:
        self.bag: dict[str, dict[str, int]] = {}

    def fit(self, context: str, word: str) -> None:
        b = self.bag.setdefault(context, {})
        b[word] = b.get(word, 0) + 1

    def predict(self, context: str) -> str | None:
        b = self.bag.get(context)
        if not b:
            return None
        return max(b.items(), key=lambda kv: kv[1])[0]


def _top1(dist: dict[str, float]) -> str | None:
    return max(dist.items(), key=lambda kv: kv[1])[0] if dist else None


def score(models: dict[str, Callable[[str], str | None]],
          seen: Sequence[Sample], unseen: Sequence[Sample]) -> dict[str, Result]:
    out: dict[str, Result] = {}
    for name, predict in models.items():
        def acc(items: Sequence[Sample]) -> tuple[float, float]:
            hits = 0
            gave = 0
            for s in items:
                got = predict(s.context)
                if got is not None:
                    gave += 1
                    hits += int(got == s.word)
            n = max(len(items), 1)
            return hits / n, gave / n

        seen_acc, seen_cov = acc(seen)
        unseen_acc, unseen_cov = acc(unseen)
        totality = (seen_cov * len(seen) + unseen_cov * len(unseen)) / max(len(seen) + len(unseen), 1)
        out[name] = Result(name, totality, seen_acc, unseen_acc, "")
    return out


# ------------------------------------------------------------------ Transformer
def transformer_model(train: Sequence[Sample], epochs: int = 6, ctx: int = CTX,
                     steps: int | None = None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    vocab = sorted({ch for s in train for ch in s.context} | {s.word for s in train})
    stoi = {c: i for i, c in enumerate(vocab)}
    V = len(vocab)
    ctx = CTX

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, 64)
            # 位置编码不能省：没有它，attention 看到的是无序字符袋
            self.pos = nn.Parameter(torch.zeros(1, ctx, 64))
            layer = nn.TransformerEncoderLayer(64, 4, 128, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, 2)
            self.head = nn.Linear(64, V)

        def forward(self, x):
            h = self.emb(x) + self.pos[:, : x.size(1)]
            h = self.body(h)
            return self.head(h[:, -1])

    model = Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = random.Random(SPLIT_SEED)
    data = [(s.context, s.word) for s in train if all(c in stoi for c in s.context)]
    xs = torch.tensor([[stoi[c] for c in ctx] for ctx, _ in data], dtype=torch.long)
    ys = torch.tensor([stoi[w] for _, w in data], dtype=torch.long)
    n = len(xs)
    if steps is None:
        steps = max(200, min(1200, n // 16))
    model.train()
    for step in range(steps):
        idx = torch.randint(0, n, (64,))
        logits = model(xs[idx])
        loss = F.cross_entropy(logits, ys[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(steps // 4, 1) == 0:
            print(f"    transformer step {step}/{steps} loss={loss.item():.4f}", flush=True)
    model.eval()

    def predict(context: str) -> str | None:
        ids = [stoi.get(c, 0) for c in context]
        with torch.no_grad():
            out = model(torch.tensor([ids], dtype=torch.long))
        return vocab[int(out.argmax(-1))]

    return predict


# ------------------------------------------------------------------ 主流程
def run(corpus: str, fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
        with_transformer: bool = False, log: Callable[[str], None] = print) -> dict[str, object]:
    samples = load_samples(corpus)
    train, unseen = split(samples)
    context_order = list(dict.fromkeys(s.context for s in train))
    by_ctx: dict[str, list[str]] = {}
    for s in train:
        by_ctx.setdefault(s.context, []).append(s.word)

    log(f"[bench] 样本 {len(samples)}，上下文 {len(context_order)} 个，"
        f"留出未见上下文 {len(set(s.context for s in unseen))} 个")

    rows: list[dict[str, object]] = []
    final: dict[str, Result] = {}
    for frac in fractions:
        keep = context_order[: max(1, int(len(context_order) * frac))]
        kept = set(keep)
        sub = [s for s in train if s.context in kept]
        seen = sub

        exact = ExactTable()
        for s in sub:
            exact.fit(s.context, s.word)
        graded = GradedField()
        for s in sub:
            graded.fit(s.context, s.word)

        models: dict[str, Callable[[str], str | None]] = {
            "精确查表": exact.predict,
            "突触场": lambda c: graded.read(c).word,
        }
        res = score(models, seen, unseen)
        for name, r in res.items():
            rows.append({
                "训练比例": f"{frac:.0%}", "模型": name,
                "必有响应": f"{r.totality:.3f}",
                "见过准确": f"{r.seen_top1:.3f}",
                "未见准确": f"{r.unseen_top1:.3f}",
            })
        if frac == 1.0:
            final = dict(res)
            log(f"[bench] 全量：精确查表 未见准确={res['精确查表'].unseen_top1:.3f} "
                f"必有响应={res['精确查表'].totality:.3f}")
            log(f"[bench] 全量：突触场 未见准确={res['突触场'].unseen_top1:.3f} "
                f"必有响应={res['突触场'].totality:.3f}")

    if with_transformer:
        log("[bench] 训练小 Transformer（同数据同指标，窗口 8）…")
        predict = transformer_model(train)
        res = score({"小 Transformer": predict}, train, unseen)
        r = res["小 Transformer"]
        rows.append({
            "训练比例": "100%", "模型": "小 Transformer",
            "必有响应": f"{r.totality:.3f}",
            "见过准确": f"{r.seen_top1:.3f}",
            "未见准确": f"{r.unseen_top1:.3f}",
        })
        final["小 Transformer"] = r
        log(f"[bench] 小 Transformer 未见准确={r.unseen_top1:.3f}")

    # 结构溯源：抽三个未见上下文看推导链
    samples_trace = []
    for s in unseen[:3]:
        read = graded.read(s.context)
        samples_trace.append({
            "上下文": s.context, "正确": s.word, "答": read.word,
            "自由度": round(read.freedom, 3), "状态": read.state, "推导": read.trace(),
        })

    return {"rows": rows, "final": final, "trace": samples_trace,
            "graded_stats": graded.stats()}


def corruption_run(contexts: int = 400, rate: float = 0.1, exposures: int = 8,
                   revise_tries: int = 3, log: Callable[[str], None] = print) -> dict[str, object]:
    """早期高信任 -> 硬化 -> 不可悔。

    设定：懵懂期（来源单一、全盘信任）先吃进一批带错的输入，各重复 exposures 次；
    之后来了正确来源，只给 revise_tries 次机会。看错误能不能被改回来。

    两组只差一个参数：hard_min_sources。
      1 = 现行做法：单一来源写够次数就硬化，之后拒绝改口；
      2 = 信任分级：单一来源只算软结构，硬化需要两个独立来源。
    """
    truth = [f"t{i}" for i in range(contexts)]
    wrong = [f"w{i}" for i in range(contexts)]
    bad = set(range(0, contexts, max(1, int(1 / rate))))

    rows: list[dict[str, object]] = []
    for min_sources in (1, 2):
        field = GradedField(hard_min_sources=min_sources)
        # 懵懂期：全盘信任，来源单一
        for i in range(contexts):
            label = wrong[i] if i in bad else truth[i]
            field.fit(f"c{i}", label, times=exposures, trust=1.0, source="T2")
        hard_locked = sum(1 for i in bad if field.is_hard(f"c{i}"))

        # 只读：新证据只增加计数，不触发改口
        no_revise = sum(1 for i in bad if field.read(f"c{i}").word != truth[i])

        # 纠正协议：新来源可以改口
        rejected = 0
        for i in bad:
            for _ in range(revise_tries):
                if field.revise(f"c{i}", truth[i], source="T1") == "rejected":
                    rejected += 1
                    break
        after_revise = sum(1 for i in bad if field.read(f"c{i}").word != truth[i])
        clean_ok = sum(1 for i in range(contexts) if i not in bad
                       and field.read(f"c{i}").word == truth[i])

        rows.append({
            "硬化门槛": f"{min_sources} 个来源",
            "早期被固化": f"{hard_locked}/{len(bad)}",
            "只读不纠正残留错": f"{no_revise}/{len(bad)}",
            "改口被拒次数": rejected,
            "纠正后残留错": f"{after_revise}/{len(bad)}",
            "干净条目保持": f"{clean_ok}/{contexts - len(bad)}",
        })
        log(f"[trust] 门槛={min_sources}：固化 {hard_locked}，只读残留 {no_revise}，"
            f"纠正后残留 {after_revise}")

    return {"rows": rows, "size": contexts, "rate": rate,
            "exposures": exposures, "revise_tries": revise_tries}


def corruption_markdown(data: dict[str, object]) -> str:
    rows = data.get("rows", [])
    lines = [
        "# 早期信任的代价",
        "",
        f"设定：{data.get('size')} 条，污染率 {data.get('rate'):.0%}，"
        f"懵懂期每条灌 {data.get('exposures')} 次（单一来源、全盘信任），"
        f"之后纠正只给 {data.get('revise_tries')} 次机会。",
        "",
    ]
    if rows:
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)


def drift_run(contexts: int = 60, steps: int = 3600, shift_every: int = 1200,
              reliability_decay: float = 0.05,
              drive_kwargs: dict | None = None,
              log: Callable[[str], None] | None = None) -> dict[str, object]:
    """非平稳流：标签在固定步数之后整体换掉，看谁跟得上。

    三组：
      固定刚性 1.0 —— 饱和：全信记忆，永不改口（现行硬化行为的极端）；
      固定刚性 0.2 —— 一直浅信任：记忆不压粗层，靠结构泛化；
      渴望知识     —— 默认 0.2，对了就增强，混沌了就放松直到结构被更改。
    """
    from .graded import Drive

    configs: dict[str, dict] = {
        "固定刚性 1.0（饱和）": {"fixed_rigidity": 1.0},
        "固定刚性 0.2（一直浅信）": {"fixed_rigidity": 0.2},
        "渴望知识（自适应）": {},
    }
    order: list[tuple[int, int, str]] = []
    for t in range(steps):
        regime = t // shift_every
        ctx = f"c{t % contexts}"
        order.append((t, regime, ctx))

    rows: list[dict[str, object]] = []
    curves: dict[str, list[float]] = {}
    for name, kw in configs.items():
        field = GradedField(drive=Drive(**(drive_kwargs or {})),
                           reliability_decay=reliability_decay, **kw)
        hits: list[int] = []
        rewrites = 0
        for t, regime, ctx in order:
            idx = int(ctx[1:])
            gold = f"r{regime}-{idx}"   # 每一轮标签整体更换，不预设轮数
            got = field.read(ctx).word
            hits.append(1 if got == gold else 0)
            if field.observe(ctx, gold, trust=0.8, source="T1") == "rewrite":
                rewrites += 1
        acc_curve = []
        win = 100
        for i in range(0, len(hits), win):
            chunk = hits[i : i + win]
            acc_curve.append(sum(chunk) / len(chunk))
        per_regime = []
        for k in range(steps // shift_every):
            seg = hits[k * shift_every : (k + 1) * shift_every]
            half = seg[len(seg) // 2 :]
            per_regime.append(sum(half) / max(len(half), 1))
        if log is not None:
            log(f"    {name}: {sum(hits)/len(hits):.3f}（更改 {rewrites}）")
        rows.append({
            "结构": name,
            "总体准确": f"{sum(hits)/len(hits):.3f}",
            **{f"R{k}后半": f"{v:.3f}" for k, v in enumerate(per_regime)},
            "结构被更改": rewrites,
        })
        curves[name] = acc_curve

    return {"rows": rows, "curves": curves, "contexts": contexts,
            "steps": steps, "shift_every": shift_every}


def drift_markdown(data: dict[str, object]) -> str:
    rows = data.get("rows", [])
    lines = [
        "# 渴望知识：非平稳流上的表现",
        "",
        f"设定：{data.get('contexts')} 条上下文，{data.get('steps')} 步，"
        f"每 {data.get('shift_every')} 步标签整体更换一次。",
        "",
    ]
    if rows:
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)


def build_corpus_from_repo(root: Path, limit: int | None = None) -> str:
    """把仓库里可读的文本拼成一条语料：优先中文文档，再补代码。

    规模曲线需要比 22.8k 更大的真实文本；这里不造数据，只用仓库里已有的东西。
    """
    parts: list[str] = []
    # 文档优先，再补源码：总量要够画跨一个数量级的曲线
    for pattern in ("**/*.md", "**/*.txt", "**/*.py"):
        for p in sorted(root.rglob(pattern)):
            if ".git" in str(p) or "artifacts" in str(p) or "node_modules" in str(p):
                continue
            try:
                parts.append(p.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, OSError):
                continue
    seen: set[str] = set()
    unique: list[str] = []
    for text in parts:
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        if h in seen:
            continue
        seen.add(h)
        unique.append(text)
    joined = "\n".join(unique)
    return joined[:limit] if limit else joined


def scale_run(corpus: str, sizes: Sequence[int] = (50_000, 200_000, 450_000),
              max_train: int = 40_000, steps: int = 600,
              log: Callable[[str], None] = print) -> dict[str, object]:
    """规模曲线：同样两模型，语料从 5 万字加到 45 万字，看未见准确率怎么走。

    突触场是计数结构：容量随语料线性增长，泛化靠层级回退覆盖。
    Transformer 是参数结构：容量固定，靠学习共享结构。
    两条曲线的交叉点，才是「谁在什么规模上更强」的答案。
    """
    rows: list[dict[str, object]] = []
    for size in sizes:
        text = corpus[:size]
        samples = load_samples(text)
        train, unseen = split(samples)
        if len(train) > max_train:
            stride = max(1, len(train) // max_train)
            train = train[::stride]

        field = GradedField()
        for s in train:
            field.observe(s.context, s.word, trust=0.8, source="corpus")
        field_acc = sum(1 for s in unseen if field.read(s.context).word == s.word) / max(len(unseen), 1)

        try:
            predict = transformer_model(train, steps=steps)
            nn_acc = sum(1 for s in unseen if predict(s.context) == s.word) / max(len(unseen), 1)
        except Exception as exc:  # torch 缺失或显存不足时不让整条曲线失败
            log(f"    transformer 跳过：{exc}")
            nn_acc = float("nan")

        rows.append({
            "语料字数": f"{size//1000}k",
            "上下文数": len({s.context for s in train}),
            "突触场·未见": f"{field_acc:.3f}",
            "Transformer·未见": f"{nn_acc:.3f}" if nn_acc == nn_acc else "-",
        })
        log(f"    {size//1000}k：突触场 {field_acc:.3f} / Transformer {nn_acc:.3f}")
    return {"rows": rows}


def scale_markdown(data: dict[str, object]) -> str:
    rows = data.get("rows", [])
    lines = ["# 规模曲线（未见上下文的 top-1）", ""]
    if rows:
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    lines += ["", "说明：Transformer 为 CPU 小模型（2 层，d=64，固定步数），"
                  "突触场为单遍在线计数；两者吃同一批样本与同一套切分。"]
    return "\n".join(lines)


def format_markdown(data: dict[str, object]) -> str:
    rows = data.get("rows", [])
    lines = ["# 对照台：精确查表 / 突触场" + ("/ 小 Transformer" if any(
        r.get("模型") == "小 Transformer" for r in rows) else ""), ""]
    if rows:
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    trace = data.get("trace") or []
    if trace:
        lines += ["", "## 未见上下文的推导链", ""]
        keys = list(trace[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in trace:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)
