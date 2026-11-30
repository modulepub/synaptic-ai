"""输入侧缺口探测：问题本身在模型里的惊异度。

为什么需要它：一个过拟合到记忆的模型，对任何问题都会给出 U≈0、E≈1 的
「自信」输出。U 度量的是可达集是否被闭合，不是闭合得对不对——一个错误的
约束同样能把 U 压到 0。按 7.5 的语用客观度，闭合得对不对必须由**违反尝试**
来判定，而系统最低成本的一次违反尝试，就是问自己「这句话我建模得住吗」。

于是定义：surprisal(q) = 问题 token 在模型下的平均负对数似然（nats/token）。
已知问题落在语料分布内（约 1.5 nats/token），未知问题会高出量级（约 12–15）。
把它标准化为 z 分数，就是缺口信号；它对应「输入的每个 token 仍有未闭合自由度」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .dialogue.format import render_prompt
from .nn.nplm import NPLM
from .nn.tokenizer import Tokenizer


def prompt_surprisal(model: NPLM, tokenizer: Tokenizer, question: str) -> float:
    """问题（含提示词模板）的平均负对数似然，单位 nats/token。"""
    ids = tokenizer.encode(render_prompt(question))
    if len(ids) <= model.ctx:
        return 0.0
    total, count = 0.0, 0
    for t in range(model.ctx, len(ids)):
        p = model.next_probs(ids[t - model.ctx : t])
        total += -math.log(max(float(p[ids[t]]), 1e-12))
        count += 1
    return total / max(count, 1)


@dataclass
class NoveltyCalibration:
    """在已知问题上标定惊异度分布，用于判定「这个问题我不认识」。"""

    mean: float
    std: float
    p95: float
    n: int

    @classmethod
    def fit(cls, model: NPLM, tokenizer: Tokenizer, questions: Sequence[str]) -> "NoveltyCalibration":
        vals = [prompt_surprisal(model, tokenizer, q) for q in questions if q.strip()]
        if not vals:
            return cls(mean=0.0, std=1.0, p95=0.0, n=0)
        arr = np.asarray(vals, dtype=np.float64)
        return cls(
            mean=float(arr.mean()),
            std=float(max(arr.std(), 1e-6)),
            p95=float(np.percentile(arr, 95)),
            n=int(arr.size),
        )

    def z(self, surprisal: float) -> float:
        return float((surprisal - self.mean) / max(self.std, 1e-6))

    def is_novel(self, surprisal: float, z_threshold: float = 2.0) -> bool:
        return self.z(surprisal) > z_threshold or surprisal > self.p95 * 2.0

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "p95": round(self.p95, 6),
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "NoveltyCalibration | None":
        if not data:
            return None
        return cls(
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
            p95=float(data.get("p95", 0.0)),
            n=int(data.get("n", 0)),
        )
