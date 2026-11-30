"""定义 2（约束与自由度）、定义 7 的度量 d、以及 7.3 的粗粒化 σ。

U 依赖度量 d（原文 7.2）。本实现按原文的操作规则：

其一，默认使用直径；其二，凡涉及不精确概率，以事件宽度的上确界交叉验证；
其三，两种度量排序一致时结论稳健，不一致时结论只在「相对于该度量」的意义上成立。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


# ------------------------------------------------------------------ 度量
def pairwise_distances(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """欧氏距离矩阵。"""
    a = np.asarray(a, dtype=np.float64)
    b = a if b is None else np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    aa = np.einsum("ij,ij->i", a, a)[:, None]
    bb = np.einsum("ij,ij->i", b, b)[None, :]
    d2 = np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)
    return np.sqrt(d2)


def diameter(points: np.ndarray, metric: str = "euclidean") -> float:
    """diam(S)：集合的直径（最远点对距离）。

    直径满足原文 7.2 的 A1–A5：端点为 0、随包含单调、平移与正交变换不变、
    对 Hausdorff 距离连续、独立维度上取 sup 组合。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("points 必须为 (n, d) 数组")
    if metric != "euclidean":
        raise ValueError(f"未实现的度量：{metric}")
    if pts.shape[0] <= 1:
        return 0.0
    d = pairwise_distances(pts)
    return float(d.max())


@dataclass
class StateSpace:
    """状态空间 X 或可达状态集 S。"""

    points: np.ndarray
    labels: list[str] = field(default_factory=list)
    metric: str = "euclidean"

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.points.ndim != 2:
            raise ValueError("points 必须为 (n, d)")

    @classmethod
    def from_arrays(cls, points: np.ndarray, labels: Sequence[str] | None = None) -> "StateSpace":
        n = np.asarray(points).shape[0]
        lab = list(labels) if labels is not None else [f"p{i}" for i in range(n)]
        return cls(points=np.asarray(points, dtype=np.float64), labels=lab)

    # ------------------------------------------------------------ 视图
    def __len__(self) -> int:
        return int(self.points.shape[0])

    @property
    def dim(self) -> int:
        return int(self.points.shape[1]) if self.points.size else 0

    def diameter(self) -> float:
        return diameter(self.points, self.metric)

    def mean(self) -> np.ndarray:
        if self.points.size == 0:
            return np.zeros(self.dim)
        return self.points.mean(axis=0)

    def subset(self, mask: np.ndarray | Sequence[int]) -> "StateSpace":
        m = np.asarray(mask)
        pts = self.points[m]
        lab = [self.labels[i] for i in range(len(self.labels)) if m[i]] if m.dtype == bool else [
            self.labels[i] for i in m
        ]
        return StateSpace(points=pts, labels=lab, metric=self.metric)

    def subsample(self, n: int, seed: int = 0) -> "StateSpace":
        if len(self) <= n:
            return self
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(self), size=n, replace=False))
        return self.subset(idx)

    def reference_diameter(self, max_points: int = 256, seed: int = 0) -> float:
        """diam(X) 的稳定估计：大 X 上做确定性下采样，避免 O(n²) 爆掉。"""
        return self.subsample(max_points, seed=seed).diameter()


# ------------------------------------------------------------------ 粗粒化
@dataclass(frozen=True)
class GridSigma:
    """粗粒化划分 σ_L：把表征空间按网格分块（7.3「层级即粗粒化」）。

    更细的划分能区分更多状态，故 S 在同一度量下直径不减（命题 6 的实现基础）。
    """

    dims: tuple[int, ...]
    levels: int
    lo: tuple[float, ...]
    hi: tuple[float, ...]

    # ------------------------------------------------------------ 构造
    @staticmethod
    def build(points: np.ndarray, levels: int, dims: Sequence[int] | None = None) -> "GridSigma":
        pts = np.asarray(points, dtype=np.float64)
        if pts.size == 0:
            raise ValueError("无法在空集合上建立粗粒化")
        if dims is None:
            dims = tuple(range(min(4, pts.shape[1])))
        dims = tuple(int(d) for d in dims)
        lo = tuple(float(pts[:, d].min()) for d in dims)
        hi = tuple(float(pts[:, d].max()) for d in dims)
        return GridSigma(dims=dims, levels=int(levels), lo=lo, hi=hi)

    # ------------------------------------------------------------ 映射
    def block_ids(self, points: np.ndarray) -> list[tuple[int, ...]]:
        pts = np.asarray(points, dtype=np.float64)
        out: list[tuple[int, ...]] = []
        span = [max(h - l, 1e-12) for l, h in zip(self.lo, self.hi)]
        for row in pts:
            bid = []
            for d, l, s in zip(self.dims, self.lo, span):
                frac = (float(row[d]) - l) / s
                b = int(np.clip(np.floor(frac * self.levels), 0, self.levels - 1))
                bid.append(b)
            out.append(tuple(bid))
        return out

    def coarsen(self, points: np.ndarray) -> tuple[np.ndarray, list[tuple[int, ...]], list[int]]:
        """返回 (块中心, 每点所属块, 各块计数)。S/σ 即块中心集合。"""
        pts = np.asarray(points, dtype=np.float64)
        ids = self.block_ids(pts)
        groups: dict[tuple[int, ...], list[int]] = {}
        for i, bid in enumerate(ids):
            groups.setdefault(bid, []).append(i)
        centers = np.stack([pts[idx].mean(axis=0) for idx in groups.values()], axis=0)
        counts = [len(idx) for idx in groups.values()]
        return centers, ids, counts

    def finer_than(self, other: "GridSigma") -> bool:
        """σ′ 细于 σ：同一批维度、同一取值范围、层级数更大。"""
        return (
            self.dims == other.dims
            and self.levels > other.levels
            and np.allclose(self.lo, other.lo)
            and np.allclose(self.hi, other.hi)
        )


def level_span(S: StateSpace, X: StateSpace, sigma: GridSigma) -> float:
    """层级跨度 U_σ = U(S/σ_L) = diam(S/σ_L) / diam(X)（7.3）。

    关键：只有 S 被粗粒化，X 保持全分辨率作为分母。写成「分子分母都粗化」
    会让命题 6 失去根据——更细的划分能区分更多状态，指的是 S/σ 的直径随细化
    不减（逼近 diam(S)），这正是原文「更细的划分能区分更多状态，故 S 在同一
    度量下的直径不减」的字面读法。
    """
    s_centers, _, _ = sigma.coarsen(S.points)
    d_s = diameter(s_centers, S.metric)
    d_x = X.reference_diameter() if len(X) > 512 else diameter(X.points, X.metric)
    if d_x <= 1e-12:
        return 0.0
    return float(np.clip(d_s / d_x, 0.0, 1.0))
