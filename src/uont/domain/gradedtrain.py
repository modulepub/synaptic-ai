"""在真实语料上在线训练突触场。

语言建模有个便宜之处：**每一步都有下一字作为真值**，所以「肯定 / 错误」的反馈
是免费的——自监督信号本身就是反馈信号。这让「渴望知识」可以在没有人工标注的
情况下跑起来。

训练不是多轮反向传播，是单遍流入：语料按顺序进来，结构自己成形。
这与原文「域内自发显现、出现结构」是同一种动力学，只是被量化了。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .graded import Drive, GradedField
from .gradedbench import CTX, Sample, load_samples, split


@dataclass
class TrainResult:
    name: str
    online_acc: float
    converged_acc: float
    pass_accs: list[float]
    seen_top1: float
    unseen_top1: float
    rewrites: int
    rigidity_mean: float
    levels: dict[str, int]
    curve: list[float]

    def as_row(self) -> dict[str, object]:
        row = {
            "训练方式": self.name,
            "首遍(冷启动)": f"{self.pass_accs[0]:.3f}" if self.pass_accs else "-",
        }
        for i, a in enumerate(self.pass_accs[1:], start=2):
            row[f"第{i}遍"] = f"{a:.3f}"
        row.update({
            "见过": f"{self.seen_top1:.3f}",
            "未见": f"{self.unseen_top1:.3f}",
            "结构更改": self.rewrites,
            "平均刚性": f"{self.rigidity_mean:.3f}",
        })
        return row


def train_stream(
    train: Sequence[Sample],
    unseen: Sequence[Sample],
    name: str,
    fixed_rigidity: float | None = None,
    reliability_decay: float = 0.05,
    window: int = 500,
    passes: int = 3,
    log: Callable[[str], None] | None = None,
) -> TrainResult:
    field = GradedField(fixed_rigidity=fixed_rigidity, reliability_decay=reliability_decay)
    hits: list[int] = []
    pass_accs: list[float] = []
    rewrites = 0
    for p in range(passes):
        hit = 0
        for i, s in enumerate(train):
            got = field.read(s.context).word
            ok = got == s.word
            hits.append(1 if ok else 0)
            hit += int(ok)
            if field.observe(s.context, s.word, trust=0.8, source="corpus") == "rewrite":
                rewrites += 1
        pass_accs.append(hit / max(len(train), 1))
        if log is not None:
            log(f"    {name}: 第 {p+1} 遍 准确 {pass_accs[-1]:.3f}（累计更改 {rewrites}）")

    def acc(items: Sequence[Sample]) -> float:
        if not items:
            return 0.0
        return sum(1 for s in items if field.read(s.context).word == s.word) / len(items)

    curve = []
    for i in range(0, len(hits), window):
        chunk = hits[i : i + window]
        if chunk:
            curve.append(sum(chunk) / len(chunk))
    tail = hits[-max(len(hits) // 4, 1) :]
    stats = field.stats()
    return TrainResult(
        name=name,
        online_acc=sum(hits) / max(len(hits), 1),
        converged_acc=sum(tail) / max(len(tail), 1),
        pass_accs=pass_accs,
        seen_top1=acc(train),
        unseen_top1=acc(unseen),
        rewrites=rewrites,
        rigidity_mean=float(stats.get("rigidity_mean", 0.0)),
        levels=dict(stats.get("levels", {})),
        curve=curve,
    )


def compare(
    corpus: str,
    ctx: int = CTX,
    reliability_decay: float = 0.05,
    passes: int = 3,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, object]:
    samples = load_samples(corpus, ctx=ctx)
    train, unseen = split(samples)
    if limit:
        train = train[:limit]
    log(f"[graded-train] 训练样本 {len(train)}，未见上下文 {len(set(s.context for s in unseen))}")

    configs: dict[str, float | None] = {
        "固定刚性 1.0（只记不改）": 1.0,
        "固定刚性 0.2（只泛化）": 0.2,
        "渴望知识（自适应）": None,
    }
    results: list[TrainResult] = []
    for name, fixed in configs.items():
        log(f"[graded-train] {name} …")
        results.append(
            train_stream(train, unseen, name, fixed_rigidity=fixed,
                         reliability_decay=reliability_decay, passes=passes, log=log)
        )
        r = results[-1]
        log(f"    在线 {r.online_acc:.3f} | 见过 {r.seen_top1:.3f} | 未见 {r.unseen_top1:.3f} "
            f"| 更改 {r.rewrites}")
    return {"rows": [r.as_row() for r in results], "curves": {r.name: r.curve for r in results}}


def markdown(data: dict[str, object]) -> str:
    rows = data.get("rows", [])
    lines = ["# 在线训练：三种可塑性策略", ""]
    if rows:
        keys = list(rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)
