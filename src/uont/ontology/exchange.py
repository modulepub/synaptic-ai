"""命题 2：公共性 = 读数集合的重叠度。

    E_ij = |A_i ∩ A_j| / |A_i ∪ A_j|      （Jaccard 重叠）

原文断言：E_ij 随跨度 U 单调不增——S 收缩为点时 E = 1，S 越宽越可能不相交。
这是第四节定理的可算表达，也是本工程里唯一真正可测的公共性指标
（对应评分者一致性、复现率、跨实验室一致度的估计量）。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def exchangeability_matrix(domains: Sequence[set]) -> np.ndarray:
    n = len(domains)
    m = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = jaccard(domains[i], domains[j])
    return m


def mean_exchangeability(domains: Sequence[set]) -> float:
    """可交换性 E 的标量摘要：去掉对角线后的均值。"""
    n = len(domains)
    if n < 2:
        return 1.0
    m = exchangeability_matrix(domains)
    iu = np.triu_indices(n, k=1)
    return float(m[iu].mean())


# ------------------------------------------------------------------ 秩相关
def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    # 处理并列：取平均秩
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman 秩相关（不依赖 scipy）。"""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt((ra @ ra) * (rb @ rb)))
    if denom <= 1e-12:
        return 0.0
    return float((ra @ rb) / denom)


def monotone_nonincreasing(Us: Sequence[float], Es: Sequence[float], tol: float = 0.05) -> dict[str, object]:
    """检验命题 2：E 随 U 单调不增（秩相关为负且不弱于 -tol 视为支持）。"""
    rho = spearman(Us, Es)
    if np.isnan(rho):
        return {"rho": None, "supported": None, "n": len(Us), "note": "样本不足"}
    supported = rho <= 0 or abs(rho) <= tol
    return {
        "rho": round(rho, 4),
        "supported": bool(supported),
        "n": len(Us),
        "note": "支撑命题 2（E 随 U 单调不增）" if supported else "反例：E 随 U 上升，命题 2 受挑战",
    }
