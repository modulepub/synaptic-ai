# 架构设计：从论文定义到代码

本文档逐条说明《不确定性本体论》的定义与命题如何变成可执行结构，
以及哪些地方是**工程选择**、哪些是**原文断言**。

---

## 一、分层的硬边界

原文第二节的层级声明是全篇语法基础：

> 本体层只有显现域 Ω；本体层无物质与意识，无时间，无因果。

代码里这件事不是注释，而是两个会抛异常的守卫：

```python
# uont/ontology/domain.py
class ManifestDomain:              # Ω
    __slots__ = ()
    def __setattr__(self, k, v):
        raise DomainMutationError("显现域 Ω 在域内不可改写")

class CompositionGraph:
    def cause(self, src, dst):     # 因果边
        if 任一端是 ONTIC:
            raise CausalLeakError("因果需要时间，而时间只在域内成立")
```

`uont/layers/pipeline.py` 构造的图层：

| 边 | 类型 | 说明 |
|---|---|---|
| Ω → layer0…layer3 | compose | 显现域构成域内，无时间间隔 |
| layer0 → layer1 | cause | 候选集进入约束裁剪 |
| layer1 → layer2 | cause | 裁剪后的可达集进入度量 |
| layer2 → layer3 | cause | U/E 进入自我建模观察 |
| layer3 → layer1 | cause | 命题 7：R 生成/修改约束集合 |

`selfcheck` 会验证：所有 compose 边 `temporal=False`，且 `graph.violations()` 为空。

---

## 二、定义与命题的逐条映射

### 定义 1 显现域 Ω
`ManifestDomain`，单例、`__slots__ = ()`、写入即抛。`has_state is False`。

### 定义 2 约束 C 与自由度 D
自由度在实现里有两处体现：
- 候选数 k 与候选分布的支撑大小（离散意义上的「未排除维度」）；
- 层 0 的候选族即「可达集」的样本化表达。

约束是 `Constraint`：`predicate(Candidate) -> bool`，`C(S) = {x ∈ S : p(x)}`，
纯过滤、单调。`ConstraintRegistry.is_monotone` 用随机子集实测 `A ⊆ B ⇒ C(A) ⊆ C(B)`。

### 定义 4 / 5 物质 B 与意识 R
实现里不做成两个对象，而是一个参数的两个端点（如原文命题 1 修正的那样）：

    U → 0  物质极（凸集收缩为单点）
    U → 1  自由极（凸集宽，读数不重叠）

### 定义 6 自我意识
`SelfModel`：持有对 B 的建模（知识、缺口、轨迹、能力计数）。
按原文澄清，它不是「赋予感受质」，而是一个可验证的表征子系统（T1）。

### 定义 7 / 8 跨度 U 与物质化 μ
```
U = max( diam_hidden(S)/diam(X),  TV_diam(P(S)) )      # 7.2 的 A5：sup 组合
μ = 1 − U
```

两种度量的理由：
- **表征空间**度量最直观，但过拟合模型会把它压到 0；
- **概率空间**度量（凸集在总变差距离下的直径，X 是全单纯形、直径恰为 1）
  端点条件由 5.3 直接给出，且对「分布有多散」更敏感。
两者取 sup 是原文 A5（独立维度上取 sup）的字面应用；`experiments.crosscheck_metric`
测两者排序一致性，并在不一致时把结论标注为「相对该度量」。

### 命题 1 两极是极限
由 `CredalSet.is_singleton()` 判定：单点凸集 ⇔ U = 0 ⇔ 物质极。

### 命题 2 公共性 = 读数域重叠度
```
E_ij = |A_i ∩ A_j| / |A_i ∪ A_j|
```
三个读数者：贪心解码、层 0 最佳采样、层 1 约束后最佳。读数域取其所含 token 集合。
`experiments.proposition2` 用温度扫描制造 U 的变化区间，检验 Spearman ρ(U, E) ≤ 0。

### 命题 6 粒度单调
```
U_σ = diam(S/σ) / diam(X)      # 只有 S 被粗粒化，X 保持全分辨率
```
若分子分母都粗粒化，单调性会失效（实测 levels=4 的比值会高于 levels=8）。
原文「更细的划分能区分更多状态，故 S 的直径不减」只对 S 成立，因此分母保持全分辨率。

### 7.3 层级与自我意识的定位
`GranularityController` 给出 level → U_σ。
自我意识的判据两条：U_σ 足够大 **且** 具备对 B 的建模能力（定义 6）。

### 定义 10 / 命题 7 结构因果
`SelfModel.propose_constraints` 只产 `Constraint`，绝不触碰 `Candidate.text/ids`。
`selfcheck.check_two_paths` 断言：裁剪前后候选对象逐字段不变，只有集合规模变了。
提案是 T3，必须走 `SandboxSession`；`EvidenceGate.require_output` 会拒绝它主导输出。

### 7.5 约束客观度
```
objectivity = 1 − (successes + 1) / (attempts + 2)     # Laplace 平滑
```
每条约束记录违反尝试历史，并携带 `actor_class`（所有约束陈述相对于某类行动者）。

---

## 三、§3 自洽修补的工程落点

`ConstraintRegistry.resolve` 的两条路径：

- **路径 A（收缩）**：保留满足约束加权得分最高的候选，剔除会与缺口冲突的可能性；
- **路径 B（增补）**：当没有任何候选满足任何高客观度约束时，生成临时约束 `C_R`
  （`kind=REPAIR`、`tier=T3`、带 `gap_id`）缝合缺口。

路径选择阈值 `hard_threshold=0.5` 是**工程选择**，论文没有给出判据。
`classify_repair` 实现 §3 的判据：「若移除缺口本身，修补约束即失去存在理由而可消失」，
据此判定 gap_dependent。修补必定留下痕迹（`Resolution.trace` + 沙箱日志），
因为自洽 ≠ 复原。

---

## 四、证据分层控制器

| 模块 | 层级 | 是否沙箱 | 依据 |
|---|---|---|---|
| layer0.candidates | T2 | 否 | 候选凸集是反推结构 |
| layer1.constraints | T2 | 否 | 显式裁剪算子 |
| layer1.repair | T3 | **是** | 应急构造，不承担断言责任 |
| layer2.polarity | T2 | 否 | U/E 是可测量 |
| layer3.granularity | T2 | 否 | 命题 6 可检验 |
| layer3.selfmodel | T1 | 否 | 定义 6（自我建模可验证） |
| layer3.constraint_gen | T3 | **是** | 命题 7 属猜想层 |

`EvidenceGate.register` 拒绝「T3 且不在沙箱」的注册；`require_output` 对任何沙箱模块抛
`TierViolation`。沙箱事件写 `logs/sandbox.jsonl`，永不进入主输出。

---

## 五、缺口判定：为什么需要惊异度

层 2 的 U 度量的是「可达集是否闭合」，**不是「闭合得对不对」**。
一个过拟合模型对未知问题同样给出 U≈0、E≈1。若只用 U 判定缺口，
系统会永远自信地答错——这恰好是原文 7.5 要处理的问题：
约束的客观性靠**违反尝试**检验，而不靠自我感觉。

于是最低成本的一次违反尝试是：问自己「这句话我建模得住吗」。
`novelty.prompt_surprisal` 给出问题 token 的平均负对数似然，在已知问题上标定为
z 分数。实测已知问题 ≈ 1.5 nats/token，未知问题 ≈ 12–19，分离度足够。

**但惊异度不能单独承担判定**：格式对齐把输出压向 one-hot 之后，任何「看起来像问句」
的输入都可能得到很低的惊异度（模型自信地把它接上一个记住的答案）。更可靠的一条是
`Memory.retrieval_score` —— 问题是否落在「已闭合维度」里：

* 索引 = 预训练教过的问题（seed_questions）+ 这轮对话学会的问题（episodes）；
* 打分 = IDF 加权 Jaccard（结构字如「的/是/多少」权重低，话题字权重高）；
* 覆盖度低于阈值 = 这条知识从未闭合过 -> 先问再学。

这不是作弊，而正是定义 6 的用法：系统显式维护「我闭合过什么」的模型。
概率标定（惊异度）是补充证据，覆盖度是主证据。

这也是为什么 SFT 训练时给提问侧一个小的 `prompt_weight`（默认 0.25）：
学会一条事实之后，再看同样的问题，惊异度应当下降——否则学完仍会「觉得陌生」，
系统就会反复问同一个问题。

---

## 六、训练目标

```
预训练：文本语言建模（权重 1）+ 问答格式建模（权重 1，过采样 10×）
       -> 格式对齐阶段：只在问答样本上再训 15 个 epoch
后训练：只在答案位置计损失（权重 1），提问位置权重 0.25
       + replay（旧样本权重 ×2.0）抑制灾难性遗忘
```

新字符触发词表扩张（`Tokenizer.add_tokens` + `NPLM.grow_vocab`），
否则新事实只能落到 `<unk>`，永远学不会。

---

## 七、扩展点

1. **换后端**：实现 `LocalNPBackend` 的五个方法（`encode/decode/next_probs/hidden/generate`），
   指向任意 Transformer 推理服务，层 1–3 不用改。
2. **换度量**：`span.measure_candidates` 里的 TV 直径可换成任意满足 A1–A5 的度量，
   但必须在报告里声明（原文 7.2）。
3. **换教师**：实现 `Teacher` 协议的 `available()` / `ask()` 即可加入 `TeacherRouter`。
4. **加约束类型**：新增 `ConstraintKind` 与谓词即可；务必保持「只过滤、不改取值」。
