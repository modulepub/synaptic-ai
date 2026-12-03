"""类纠缠基底的相干损失与相位项复核（对应 docs/review/01-复盘-类纠缠关联基底.md §2、§3）。

两个结论：
1. L_coh 的全局最优是代数恒等式（gap = 0），且在最小点上 dL/dw ≡ -1，
   即梯度下降会把每条边的耦合强度推向 1 —— 坍缩不是风险，是全局最优。
2. Re(c) = w·cos(phi) 只用到 1 个实数自由度，而 (w, phi) 提供 2 个：
   每条边有 1 维规范冗余，参数不可识别。

运行：python coh_degeneracy.py
"""
import numpy as np

rng = np.random.default_rng(0)
n = 40
edges = set()
while len(edges) < 120:
    i, j = rng.integers(0, n, 2)
    if i != j:
        edges.add((i, j))
edges = list(edges)
I = np.array([i for i, _ in edges])
J = np.array([j for _, j in edges])
w = rng.uniform(0.2, 0.9, size=len(edges))


def loss(w, phi, th):
    return -np.sum(w * np.cos(phi - (th[I] - th[J])))


# 1) 固定 w，优化 (phi, theta)
phi = rng.uniform(-np.pi, np.pi, len(edges))
th = rng.uniform(-np.pi, np.pi, n)
for _ in range(5000):
    diff = phi - (th[I] - th[J])
    s = w * np.sin(diff)
    g_th = np.zeros(n)
    np.add.at(g_th, I, -s)
    np.add.at(g_th, J, +s)
    phi -= 0.05 * s
    th -= 0.05 * g_th

gap = loss(w, phi, th) + w.sum()
print(f"L_coh(min) = {loss(w, phi, th):.6f}   下界 -sum(w) = {-w.sum():.6f}   gap = {gap:.2e}")
print(f"max |cos 残差| = {np.max(np.abs(np.cos(phi - (th[I] - th[J])))):.6f}")
print(f"dL/dw: mean {(-np.cos(phi-(th[I]-th[J]))).mean():.4f}  "
      f"min {(-np.cos(phi-(th[I]-th[J]))).min():.4f}  max {(-np.cos(phi-(th[I]-th[J]))).max():.4f}"
      "  -> 下降 L 会把每条 w 抬到 1")

# 2) 相位冗余：同一有效权重对应无穷多组 (w, phi)
target = 0.30
print("\n同一有效权重 w*cos(phi) = 0.30 的不同参数化：")
for W in (0.3, 0.5, 0.9, 1.0):
    p = np.arccos(target / W)
    print(f"  w={W:.1f}  phi={p:.4f}  ->  {W*np.cos(p):.6f}")

# 3) 相干度 C(T) 的稀疏上界
n2, k2 = 10 ** 5, 10
print(f"\n稀疏基底 n={n2:.0e}, k={k2}:  C(T) <= k/n = {k2/n2:.1e}")
