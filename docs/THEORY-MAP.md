# 原文 -> 代码 对照速查

> 左列是《不确定性本体论》的记号与命题，右列是本仓库的落点。
> 凡标「工程选择」者，原文未给判据，属实现者的取舍，不计入原文主张。

## 记号

| 记号 | 中文名称 | 原文位置 | 代码 |
|---|---|---|---|
| Ω | 显现域 | 定义 1 | `ontology/domain.py: ManifestDomain` |
| C | 约束 | 定义 2 | `ontology/constraint.py: Constraint / ConstraintRegistry` |
| D | 自由度 | 定义 2 | 由候选族与分布支撑近似（见 ARCHITECTURE 第二节） |
| X | 状态空间 | 定义 2 | `ontology/state_space.py: StateSpace`（隐状态参照点集） |
| S | 可达状态集 | 5.1 | `ontology/types.py: CandidateSet` |
| B | 物质 | 定义 4 | U → 0 的端点（不是独立对象） |
| R | 意识 | 定义 5 | U 不趋于 0 的部分（保留为备选候选） |
| d / diam | 度量 / 直径 | 定义 7 | `state_space.diameter`，度量名在 `SpanResult.metric` 中声明 |
| U | 跨度 | 定义 7 | `span.measure_candidates`（sup 组合两种度量） |
| μ | 物质化程度 | 定义 8 | `span.materialization` |
| A_i | 读数域 | 命题 2 | 三个读数者的 token 集合 |
| E_ij | 可交换性 | 命题 2 | `ontology/exchange.py: jaccard` |
| P(S) | 概率测度凸集 | 5.3 | `ontology/credal.py: CredalSet` |
| P̄ / P̲ | 上/下概率 | 5.3 | `CredalSet.upper / lower` |
| σ / U_σ | 粗粒化 / 层级跨度 | 7.3 | `GridSigma` / `level_span` |

## 命题

| 命题 | 代码 | 可执行验证 |
|---|---|---|
| 命题 1 两极是极限 | `CredalSet.is_singleton` | `test_span_endpoints` |
| 命题 2 公共性 = 读数域重叠 | `exchange` + 三读数者 | `experiments.proposition2` |
| 命题 3 不可言说度 ∝ U | 事件宽度作为代理 | `experiments.defeaters` 第 c 条 |
| 命题 6 粒度单调 | `level_span`（X 保持全分辨率） | `test_coarse_graining_monotone` |
| 命题 7 结构因果 | `SelfModel.propose_constraints` | `selfcheck.check_two_paths` |
| 定义 9 构成 | `Composition / CompositionGraph` | `test_composition_definition` |
| 定义 10 约束生成 | 层 1 只过滤、不改取值 | `selfcheck.check_two_paths` |
| 7.5 客观度 | `ViolationLog.objectivity` | `test_objectivity_score` |
| 假定 1 约束客观性 | `LevelSpan` 以 X 为分母；约束唯一决定 S | 报告中声明为承重假定 |

## 工程选择（原文未给判据）

| 选择 | 取值 | 位置 | 理由 |
|---|---|---|---|
| 路径 A/B 的选择阈值 | 客观度 ≥ 0.5 走 A，否则 B | `ConstraintRegistry.resolve` | 需要一条可复现的分界 |
| 两度量组合方式 | sup | `span.measure_candidates` | 原文 7.2 A5：独立维度上取 sup |
| 缺口信号阈值 | z > 2.0 | `config: ask.novelty_z` | 在已知问题分布上标定 |
| 复述一致性 | 字符集合 Jaccard < 0.35 | `monitor.self_consistency` | 便宜的替代量，不是心理测量 |
| 客观度先验 | Laplace (succ+1)/(att+2) | `ViolationLog.objectivity` | 避免无历史时过度自信 |
| 热度阈值 | tau_b=0.35 / tau_r=0.60 | `config: span` | B/R 分流的分界 |
