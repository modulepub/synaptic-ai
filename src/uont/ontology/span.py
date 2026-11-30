"""定义 7（跨度 U）与定义 8（物质化程度 μ）。

    U(S) = diam(S) / diam(X)   ∈ [0, 1]
    μ(S) = 1 − U(S)

U → 0：可达集收缩为点，全部维度被闭合，此即物质极；
U → 1：S 未被约束，此即自由极（命题 1：两极是极限，不是两类东西）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .state_space import StateSpace, diameter


@dataclass(frozen=True)
class SpanResult:
    U: float
    mu: float
    diam_s: float
    diam_x: float
    metric: str
    n_s: int
    n_x: int
    # 两种归一化度量（原文 7.2 要求声明度量并交叉验证）：
    u_hidden: float = float("nan")   # 表征空间直径比 diam(S)/diam(X)
    u_tv: float = float("nan")       # 概率空间直径比：凸集在总变差下的直径 / 单纯形直径
    combine: str = "hidden"

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "U": round(self.U, 6),
            "mu": round(self.mu, 6),
            "diam_S": round(self.diam_s, 6),
            "diam_X": round(self.diam_x, 6),
            "metric": self.metric,
            "U_hidden": round(self.u_hidden, 6),
            "U_tv": round(self.u_tv, 6),
            "combine": self.combine,
            "n_S": self.n_s,
            "n_X": self.n_x,
        }

    def __str__(self) -> str:
        return f"U={self.U:.4f} μ={self.mu:.4f} (diam S={self.diam_s:.4f}, diam X={self.diam_x:.4f})"


def span_from_diameters(diam_s: float, diam_x: float) -> float:
    if diam_x <= 1e-12:
        # X 退化为点：可达集必然等于 X，跨度按端点约定处理
        return 0.0
    return float(np.clip(diam_s / diam_x, 0.0, 1.0))


def materialization(U: float) -> float:
    """μ = 1 − U。"""
    return float(np.clip(1.0 - U, 0.0, 1.0))


def measure_span(S: StateSpace | np.ndarray, X: StateSpace | np.ndarray,
                 metric: str = "euclidean", x_max_points: int = 256) -> SpanResult:
    """计算 U 与 μ。S 为可达状态集，X 为状态空间参照。"""
    s = S if isinstance(S, StateSpace) else StateSpace.from_arrays(np.asarray(S))
    x = X if isinstance(X, StateSpace) else StateSpace.from_arrays(np.asarray(X))
    d_s = diameter(s.points, metric)
    d_x = x.reference_diameter(max_points=x_max_points) if len(x) > x_max_points else diameter(x.points, metric)
    U = span_from_diameters(d_s, d_x)
    return SpanResult(
        U=U, mu=materialization(U), diam_s=d_s, diam_x=d_x,
        metric=metric, n_s=len(s), n_x=len(x),
    )
def measure_candidates(cs, x_ref, top_events: int = 8):
    """在候选凸集上计算跨度 U（两种度量 + sup 组合）。

    度量一（表征空间）：diam(S)/diam(X)，S 是候选隐状态集合；
    度量二（概率空间）：凸集在总变差距离下的直径 —— 因为 X 是全单纯形、
    其 TV 直径恰为 1，所以该比值天然落在 [0,1]，端点条件由 5.3 保证。

    组合按原文 7.2 的 A5（独立维度上取 sup）：U = max(U_hidden, U_tv)。
    这样「表征上散开」或「概率上散开」任一成立都算未闭合，不会漏判。
    """
    from .credal import CredalSet
    from .state_space import StateSpace

    n = len(cs)
    if n == 0:
        return SpanResult(U=0.0, mu=1.0, diam_s=0.0, diam_x=0.0,
                         metric=x_ref.metric, n_s=0, n_x=len(x_ref),
                         u_hidden=0.0, u_tv=0.0, combine="sup")

    points = StateSpace.from_arrays(cs.points())
    base = measure_span(points, x_ref)
    credal = CredalSet(cs.distributions())
    u_tv = float(np.clip(credal.total_variation_diameter(), 0.0, 1.0))
    U = float(max(base.U, u_tv))
    return SpanResult(
        U=U,
        mu=materialization(U),
        diam_s=base.diam_s,
        diam_x=base.diam_x,
        metric=base.metric,
        n_s=base.n_s,
        n_x=base.n_x,
        u_hidden=base.U,
        u_tv=u_tv,
        combine="sup",
    )
