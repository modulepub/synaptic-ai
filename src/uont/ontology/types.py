"""层间共享的数据类型：候选状态与候选集合。

对应原文：候选状态属于可达状态集 S 的元素；候选集合即层 0 输出的凸集顶点族。
本模块不依赖任何层，以免 ontology 与 layers 循环引用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np


@dataclass
class Candidate:
    """一个候选状态（可达集的一个元素）。

    Attributes
    ----------
    text:
        解码后的文本，用于约束谓词与人类可读输出。
    ids:
        token 序列。
    dist:
        该候选在其生成历程上的下一 token 分布均值，形状 (vocab,)，行和为 1。
        它是概率凸集 P(S) 的一个顶点。
    hidden:
        该候选在表征空间中的位置，形状 (d,)，用于计算直径与跨度 U。
    logprob:
        平均对数似然，用于排序与置信度参考。
    trace:
        生成该候选时使用的温度等元信息。
    """

    text: str
    ids: tuple[int, ...]
    dist: np.ndarray
    hidden: np.ndarray
    logprob: float = 0.0
    trace: dict = field(default_factory=dict)

    def key(self) -> str:
        return self.text

    def __post_init__(self) -> None:
        self.dist = np.asarray(self.dist, dtype=np.float64).ravel()
        self.hidden = np.asarray(self.hidden, dtype=np.float64).ravel()


@dataclass
class CandidateSet:
    """层 0 输出：未裁剪的候选族（凸集的顶点集合）。"""

    prompt: str
    candidates: list[Candidate]
    vocab_size: int
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ 基本
    def __len__(self) -> int:
        return len(self.candidates)

    def texts(self) -> list[str]:
        return [c.text for c in self.candidates]

    def points(self) -> np.ndarray:
        if not self.candidates:
            return np.zeros((0, 0), dtype=np.float64)
        return np.stack([c.hidden for c in self.candidates], axis=0)

    def distributions(self) -> np.ndarray:
        if not self.candidates:
            return np.zeros((0, self.vocab_size), dtype=np.float64)
        return np.stack([c.dist for c in self.candidates], axis=0)

    def mean_dist(self) -> np.ndarray:
        d = self.distributions()
        if d.size == 0:
            return np.full(self.vocab_size, 1.0 / max(self.vocab_size, 1))
        return d.mean(axis=0)

    def mean_logprob(self) -> float:
        if not self.candidates:
            return float("-inf")
        return float(np.mean([c.logprob for c in self.candidates]))

    # ------------------------------------------------------------ 裁剪
    def restrict(self, keep: Sequence[int] | Callable[[Candidate], bool]) -> "CandidateSet":
        """按索引或谓词取子集。这是「修改约束集合」通路的结果容器。"""
        if callable(keep):
            subset = [c for c in self.candidates if keep(c)]
        else:
            idx = sorted(set(int(i) for i in keep))
            subset = [self.candidates[i] for i in idx if 0 <= i < len(self.candidates)]
        return CandidateSet(
            prompt=self.prompt,
            candidates=subset,
            vocab_size=self.vocab_size,
            meta=dict(self.meta),
        )

    def top(self, n: int = 1) -> list[Candidate]:
        return sorted(self.candidates, key=lambda c: c.logprob, reverse=True)[:n]

    def __iter__(self) -> Iterable[Candidate]:
        return iter(self.candidates)

    def __repr__(self) -> str:
        return f"CandidateSet(prompt={self.prompt[:16]!r}, n={len(self.candidates)})"
