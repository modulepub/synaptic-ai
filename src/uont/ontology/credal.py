"""5.3 与不精确概率的接口。

    P(S) = { p : supp(p) ⊆ S }

本实现取更可用的一种同构表达：候选族即凸集的顶点集（extreme points），
因为层 0 的输出本来就是「一组候选分布」——这正是原文 §7 阶段 1 的建议：
「把模型输出的多个候选采样构成凸集 P(S)」。

端点条件（必须满足，是跨度 U 的物理意义所在）：

* S 为点  -> 凸集退化为单点，事件宽度 = 0；
* S = X   -> 全单纯形，完全无知，事件宽度取最大值。

不精确度指标用事件宽度的上确界 sup_A [P̄(A) − P̲(A)] 与总变差直径，
二者都满足上述端点条件，并可对 U 做交叉验证（原文 7.2 操作规则第二条）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CredalSet:
    """有限维概率测度的凸包：P(S) = conv{p_1, ..., p_k}。"""

    vertices: np.ndarray  # (k, V)，每行是概率分布

    def __post_init__(self) -> None:
        v = np.asarray(self.vertices, dtype=np.float64)
        if v.ndim == 1:
            v = v[None, :]
        if v.size and v.shape[0] > 0:
            v = np.clip(v, 0.0, None)
            sums = v.sum(axis=1, keepdims=True)
            sums[sums <= 0] = 1.0
            v = v / sums
        self.vertices = v

    # ------------------------------------------------------------ 构造
    @classmethod
    def point(cls, distribution: np.ndarray) -> "CredalSet":
        """单点凸集：精确概率（物质极，U = 0）。"""
        return cls(vertices=np.asarray(distribution, dtype=np.float64).reshape(1, -1))

    # ------------------------------------------------------------ 基本量
    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_events(self) -> int:
        return int(self.vertices.shape[1]) if self.vertices.size else 0

    def is_singleton(self, tol: float = 1e-9) -> bool:
        if self.n_vertices <= 1:
            return True
        return bool(np.max(self.vertices.max(axis=0) - self.vertices.min(axis=0)) <= tol)

    # ------------------------------------------------------------ 上下概率
    def upper(self, event: np.ndarray | list[int]) -> float:
        """P̄(A) = sup_{p∈P(S)} p(A)。"""
        mask = self._mask(event)
        return float(np.max(self.vertices @ mask.astype(np.float64))) if self.n_vertices else 0.0

    def lower(self, event: np.ndarray | list[int]) -> float:
        """P̲(A) = inf_{p∈P(S)} p(A)。"""
        mask = self._mask(event)
        return float(np.min(self.vertices @ mask.astype(np.float64))) if self.n_vertices else 0.0

    def width(self, event: np.ndarray | list[int]) -> float:
        return self.upper(event) - self.lower(event)

    def sup_width(self, n_events: int = 8) -> float:
        """sup_A [P̄(A) − P̲(A)]，A 取各顶点上的高概率 token。"""
        if self.n_vertices == 0 or self.n_events == 0:
            return 0.0
        mean_p = self.vertices.mean(axis=0)
        idx = np.argsort(mean_p)[::-1][: max(1, min(n_events, self.n_events))]
        best = 0.0
        for i in idx:
            mask = np.zeros(self.n_events, dtype=bool)
            mask[i] = True
            best = max(best, self.width(mask))
        return float(best)

    def total_variation_diameter(self) -> float:
        """凸集在总变差距离下的直径：max_{i,j} ½‖p_i − p_j‖₁。"""
        if self.n_vertices <= 1:
            return 0.0
        best = 0.0
        for i in range(self.n_vertices):
            for j in range(i + 1, self.n_vertices):
                best = max(best, 0.5 * float(np.abs(self.vertices[i] - self.vertices[j]).sum()))
        return best

    def mean(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    # ------------------------------------------------------------ 端点自检
    def endpoint_check(self, tol: float = 1e-9) -> dict[str, object]:
        single = self.is_singleton(tol)
        return {
            "n_vertices": self.n_vertices,
            "is_singleton": single,
            "sup_width": round(self.sup_width(), 6),
            "tv_diameter": round(self.total_variation_diameter(), 6),
            "endpoint_ok": bool((not single) or self.sup_width() <= tol),
        }

    def _mask(self, event: np.ndarray | list[int]) -> np.ndarray:
        if isinstance(event, np.ndarray) and event.dtype == bool and event.shape[0] == self.n_events:
            return event
        mask = np.zeros(self.n_events, dtype=bool)
        for i in event:
            if 0 <= int(i) < self.n_events:
                mask[int(i)] = True
        return mask

    def __repr__(self) -> str:
        return f"CredalSet(k={self.n_vertices}, V={self.n_events})"
