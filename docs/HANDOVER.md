# 交接文档

> 读者：接手这台代码库的另一个人 / 另一个 agent。
> 目标：让你在 10 分钟内知道它是什么、怎么跑、哪些结论已经被验证、哪些地方是坑。

---

## 0. 一句话

`ai-model/` 实现了《不确定性本体论》的可计算骨架（约束 C、跨度 U、概率凸集 P(S)、
可交换性 E、粗粒化 σ、证据分层 T1/T2/T3），并在其上跑通一条闭环：

**预训练 → 对话 → 自己判断「不懂」→ 主动问别的 AI → 把答案变成训练数据 → 更新参数 → 复测**。

Python ≥ 3.11，只有 numpy，CPU 单线程，无 GPU、无框架、无网络依赖。

---

## 1. 现在是什么状态

| 项 | 状态 |
|---|---|
| 单元测试 | **31/31 通过**（`python tests/run_tests.py`） |
| 实现清单自检（原文 §8） | **10/10 通过**（`python run.py selfcheck`） |
| 实验与证伪 | 4 个小节全部有结论（`python run.py experiments`） |
| 网页对话 | 可用（`python run.py web`） |
| 终端对话 | 可用（`python run.py chat`） |
| 仓库内检查点 | `artifacts/model.npz`（约 2.8MB）已提交，开箱即可对话 |
| 真实外部 AI | 代码已接（OpenAI 兼容），默认走离线知识库 |

**已验证的能力**（数字来自本机一次完整运行，详见 §6）：

- 种子问答精确命中 **48/52 = 92%**；
- 一条新事实（新字符 + 新词）能在 **20–50 步梯度更新**内学到召回 **1.00**；
- 学完后同一问题的跨度 U 从 **0.31 → 0.00**，惊异度从 **9.00 → 1.52** nats/token；
- 命题 2 秩相关 **ρ(U,E) = −0.973**；命题 6 粒度单调成立；度量交叉验证 ρ = 0.977。

---

## 2. 在新机器上跑起来

```bash
cd ai-model
pip install -r requirements.txt      # 只有 numpy
python run.py web                    # 浏览器打开 http://127.0.0.1:8777/
```

仓库里已经带了预训练检查点，**不需要先训练**。若要从零重训：

```bash
python run.py pretrain --force       # CPU 约 10 分钟
```

全部命令：

| 命令 | 作用 |
|---|---|
| `python run.py pretrain [--force]` | 预训练（语言建模 + 问答格式建模 + 格式对齐） |
| `python run.py web [--port 8777]` | 本地网页对话界面 |
| `python run.py chat` | 终端对话（不懂会自动问、并当场学） |
| `python run.py ask "问题" [--learn]` | 单次问答，可见完整诊断量 |
| `python run.py demo [-n 3]` | 端到端演示：四层链路 + 提问学习 + 自检 |
| `python run.py selftrain [-n N]` | 自我训练闭环，产出 `artifacts/selftrain_report.md` |
| `python run.py experiments` | 命题 2/6、度量交叉验证、三条反驳条件 |
| `python run.py selfcheck` | 原文 §8 实现清单的可执行版本 |
| `python run.py status` | 模型、约束、自我建模、沙箱状态 |
| `python tests/run_tests.py [pattern]` | 测试套件 |

Windows 上可双击 `start-chat.bat`（网页版）或 `start-terminal-chat.bat`（终端版）。

**接真实外部 AI**（默认离线知识库，无密钥也能跑）：

```powershell
$env:UONT_TEACHER_API_KEY="sk-..."
$env:UONT_TEACHER_BASE_URL="https://api.deepseek.com/v1"
$env:UONT_TEACHER_MODEL="deepseek-chat"
python run.py web
```

---

## 3. 目录地图

```
ai-model/
├── run.py                    免安装入口（把 src 塞进 sys.path）
├── start-chat.bat            双击启动网页版（自动找 python）
├── start-terminal-chat.bat   双击启动终端版
├── config/default.toml       全部超参与阈值（唯一配置源）
├── config/demo.toml          演示专用：工件写到 artifacts_demo/，不污染正式检查点
├── data/corpus/              预训练语料（理论原文 + 种子问答 + 留出探针）
├── data/knowledge/           教师知识库（**不进预训练**）+ 自训练课程
├── docs/
│   ├── HANDOVER.md           本文件
│   ├── ARCHITECTURE.md       定义/命题 → 代码 的设计文档
│   ├── EXPERIMENTS.md        实验协议与证伪判据
│   ├── THEORY-MAP.md         记号/命题 → 文件 速查表
│   └── source/               原始理论文档（只读参考）
├── src/uont/
│   ├── ontology/             Ω、构成图、状态空间、约束、跨度、凸集、可交换性
│   ├── nn/                   tokenizer + numpy 神经语言模型（手写反向传播）
│   ├── model/                层 0 候选生成后端（可替换为任意 LLM）
│   ├── layers/               层 0–3 与装配管线
│   ├── dialogue/             对话格式、记忆/知识索引、教师路由
│   ├── training/             预训练、对话后训练、自我训练闭环
│   ├── evidence.py           T1/T2/T3 证据分层与沙箱
│   ├── monitor.py            缺口判定 + 复述一致性
│   ├── novelty.py            惊异度标定
│   ├── webui.py              网页对话（标准库 http.server）
│   ├── selfcheck.py          原文 §8 清单
│   ├── experiments.py        命题 2/6、交叉验证、三条反驳条件
│   └── cli.py / demo.py / runtime.py
├── tests/run_tests.py        31 个测试
└── artifacts/                模型工件（5 个文件已提交；其余为运行时状态，已 gitignore）
```

---

## 4. 关键设计决策（**不要轻易推翻，都是踩坑换来的**）

1. **U 取 sup(表征直径比, 概率 TV 直径)**
   单用表征直径时，过拟合模型会把 U 压到 0；单用概率直径又对长度敏感。按原文 7.2 的
   A5（独立维度上取 sup）组合，两种度量都不漏判。实现：`ontology/span.measure_candidates`。

2. **缺口的主信号是「知识覆盖度」，不是 U，也不是惊异度**
   U 度量「可达集是否闭合」，**不度量闭合得对不对**——一个错的约束同样能把 U 压到 0。
   格式对齐把输出压向 one-hot 之后，惊异度也会失真（任何像问句的输入都可能得到很低的
   惊异度）。最稳的是 `Memory.retrieval_score`：问题是否落在「预训练教过的 + 后来学会的」
   问题集合里。这正是定义 6（对自身 B 状态的建模）。

3. **ctx = 12 是硬要求**
   ctx=6 时上下文盖不住问句主干，种子问答精确命中只有 **0.38**；ctx=12 时 **0.92**。
   相似问题（「什么是跨度」vs「什么是自由度」）会串台。

4. **`learn_to_target` 必须两阶段**：先只学新样本到达标，再做一次低权重 replay。
   一上来就掺 replay（20 条 × 权重 2.0）会把新事实稀释掉——实测 12 个 epoch 后召回仍卡在 0.75。

5. **EOS 权重 3.0**：不加权时模型答完不停，会接着「编」下一段问答，表现为答案对但 U 虚高。

6. **修补约束用完即清理**（`layer1.keep_repairs=false`）：路径 B 生成的 C_R 若留在注册表，
   会把后续所有回答永久钉死在同一个候选上（实验之间的污染就是这么来的）。

7. **`level_span` 的分母用 X 的全分辨率**，只粗化 S。分子分母都粗化会让命题 6 失效
   （实测 levels=4 的比值会高于 levels=8）。

8. **实验的温度网格必须按模型尖锐度标定**（默认 1.0–2.2）。对齐到 loss≈0.0001 的模型
   在 T<1.3 时八次采样给出同一串，U 恒 0，秩相关无定义——此时报告写「无法测量」，
   不许当成「支撑」。

---

## 5. 已踩过的坑（症状 → 根因 → 修法）

| 症状 | 根因 | 修法 |
|---|---|---|
| 不相干的问题被判成「已闭合」，不再提问 | IDF 权重里「索引中未出现的字」默认取 1.0，而这些字恰恰最区分话题 | 默认权重改为 `log(1+N)`（`memory._weighted_jaccard`） |
| 演示第 3 轮答非所问、且跳过提问 | `pretrain --force` 不清 `artifacts/memory.jsonl`，旧对话记录污染了检索 | 重训前删干净；`config/demo.toml` 用独立工件目录 |
| 学完新事实后旧知识被破坏 | replay 从第一步就掺入，且权重过大 | `learn_to_target` 两阶段（见 §4.4） |
| 答案正确但 U=0.7+ | 生成不停止，继续编下一段问答 | EOS 加权 3.0；生成 `stop_ids` 含 EOS 与「问」 |
| 命题 6 在 levels=4 出现反例 | 分子分母都粗粒化 | 只粗化 S（见 §4.7） |
| 实验结论「支撑」但实际是退化 | 模型完全确定，U 恒定，秩相关无定义 | 加 `_degenerate` 守卫，报「无法测量」 |
| 后续所有回答被钉死 | 路径 B 的修补约束残留在注册表 | `keep_repairs=false`，用完即 `prune_repairs` |
| `TypeError: non-default argument follows default` | dataclass 字段顺序被插入破坏 | 带默认值的字段必须放末尾 |
| PowerShell 里中文/反引号报错 | 命令行编码与模板字符串 | 一律写成 `.py` 文件再执行；`$env:PYTHONUTF8=1` |

---

## 6. 已测量的数字（本机一次运行）

**预训练**（CPU 单线程，462 秒）
22,825 字符语料 / 52 个问答对 → 词表 1,174 / 参数 709,590 / ctx 12 / emb 96 / hidden 256。
语言建模损失 4.10（ppl 60.4，验证 4.68）；格式对齐损失 **0.0001**；种子问答精确命中 **48/52**。

**自我训练**（3 轮，从预训练检查点开始；`artifacts/selftrain_report.md`）
平均跨度 U 0.3086 → 0.0000；平均惊异度 7.105 → 0.813 nats/token；
平均召回 0.196 → 1.000；缺口评分 4.30 → 1.00；132 步、新增 16 个词表 token。
3 轮全部触发提问并学会（召回 0.17→1.00 / 0.22→1.00 / 0.20→1.00）。
副作用：留出探针损失 0.0001 → 0.1350（小模型的遗忘，见 §7.2）。

**实验**（`artifacts/experiments_report.md`，可用 `python run.py experiments` 重跑）
命题 2 ρ(U,E) = **−0.973**（n=16）；命题 6 U_σ 0.153→0.153→0.159→0.159（单调）；
度量交叉验证 ρ(U_diam, 事件宽度) = **0.977**；三条反驳条件（9.2）均未被推翻。

> 数字会随模型与阈值漂移，**报告文件为准**；上面只是量级参考。

---

## 7. 已知问题 / 未完成

1. **4 个种子问题仍答错**（长度/相似度原因）：
   「什么是自由度？」「跨度取什么范围？」「两极是极限还是两类东西？」「意识违反热力学第二定律吗？」
2. **小模型会遗忘**：SFT 后留出探针损失会从 0.0001 涨到 0.13–0.19。replay 只能缓解，
   真正的解法是参数隔离（LoRA / 每事实一小块参数）。
3. **没有多轮上下文**：每轮独立成 prompt，不拼接历史。多轮指代（「它是什么」）会失效。
4. **复述一致性很粗**：用字符集合 Jaccard，同义改写会误判。可换句向量。
5. **网页无鉴权、单进程**：只适合本机自用；`ThreadingHTTPServer` + 全局锁串行化模型调用。
6. **未接真实 LLM 后端**：`model/backend.py` 已留五个方法的接口，但没有 HF 实现（环境无 torch）。
7. **词表与参照会漂移**：每轮 SFT 扩张词表、重算 `x_ref`，U 的参照随时间缓慢变化
   （报告里声明了时间点，符合原文 7.2 的要求，但不是长期可比）。
8. **报告需要重跑生成**：`artifacts/` 下的报告是运行时产物（已 gitignore），
   仓库里保留了一份快照在 `docs/reports/experiments_report.md`，可用
   `python run.py experiments` 重新生成并对照。

---

## 8. 下一步建议（按性价比排序）

1. **多轮上下文**：把上一轮问答拼进 prompt（改 `dialogue/format.render_prompt`），
   立刻改善「它/这个」指代。
2. **换后端验证架构**：实现一个 HF/vLLM backend，确认层 1–3 与训练闭环不用改
   ——这是原文 §7 阶段 1 的核心主张。
3. **参数隔离**：新事实只更新一小块参数（或加 adapter），解决 §7.2 的遗忘。
4. **知识检索向量化**：把 `Memory` 的词面匹配换成句向量，缺口判定会更准。
5. **把三条反驳条件做成 CI**：`experiments` 目前要手动跑，应该进 CI 并保留历史。

---

## 9. 接手后的第一条验证命令

```bash
cd ai-model
python tests/run_tests.py      # 期望 31/31 通过
python run.py selfcheck        # 期望 10/10 通过
python run.py web              # 打开 http://127.0.0.1:8777/
```

浏览器里试这两句，能立刻看出系统是否正常：

- 「什么是跨度？」→ 应**自答**「可达集直径与状态空间直径之比。」，U≈0；
- 「黄金的化学符号是什么？」→ 应**主动提问**（教师答 Au。），当场学习后复问能答对。

---

## 10. 生成物与 .gitignore 约定

- 已提交：`artifacts/model.npz`、`model.json`、`tokenizer.json`、`span_ref.npz`、`metrics.json`
  （约 3MB，开箱可跑）。
- 不提交：`logs/`、`artifacts/memory.jsonl`、`artifacts/selfmodel.json`、
  `artifacts_demo/`、`logs_demo/`、`.scratch/`——这些都是运行时状态。
- `config/demo.toml` 故意把工件写到 `artifacts_demo/`，跑演示不会污染正式检查点。
