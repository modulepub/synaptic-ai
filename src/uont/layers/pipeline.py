"""装配：层 0 -> 层 1 -> 层 2 -> 层 3，外加证据分层控制器。

一次推理的完整链路（每一步都留下可复核的量）：

    question
      -> 层0  候选凸集 P(S)（k 个顶点）            U_before
      -> 层1  显式约束裁剪 C(S)（可增删）           U_after
      -> 层2  跨度 U、可交换性 E、B/R 分流           channel
      -> 层3  粗粒化 U_σ、自我建模观察               granularity
      -> 不确定度监测器决定是否主动提问              should_ask

不变量（tests 会验证）：U_after ≤ U_before，即约束闭合降低跨度、抬高公共性。
这就是第四节定理在实现上的可数值复核形式。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..config import Config
from ..dialogue.format import render_prompt
from ..evidence import EvidenceGate, Tier
from ..model.backend import LocalNPBackend
from ..monitor import AskDecision, UncertaintyMonitor
from ..novelty import NoveltyCalibration, prompt_surprisal
from ..nn.tokenizer import EOS
from ..ontology.constraint import ConstraintRegistry
from ..ontology.domain import CompositionGraph, Layer, ManifestDomain
from ..ontology.state_space import StateSpace
from ..ontology.types import CandidateSet
from .layer0_candidates import CandidateGenerator
from .layer1_constraints import ConstraintLayer, Layer1Result
from .layer2_polarity import PolarityLayer, PolarityResult
from .layer3_selfmodel import Layer3, SelfModel


@dataclass
class Answer:
    question: str
    text: str
    alternatives: list[str]
    channel: str
    U: float
    mu: float
    E: float
    width: float
    U_before: float
    U_after: float
    constraint_path: str
    repairs: list[str]
    conflicts: list[list[str]]
    granularity: dict[str, float]
    n_candidates: int
    candidate_texts: list[str]
    decision: AskDecision
    evidence: list[dict[str, object]] = field(default_factory=list)
    U_hidden: float = 0.0
    U_tv: float = 0.0
    surprisal: float = 0.0
    novelty_z: float = 0.0
    gap: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "alternatives": self.alternatives,
            "channel": self.channel,
            "U": round(self.U, 6),
            "mu": round(self.mu, 6),
            "E": round(self.E, 6),
            "width": round(self.width, 6),
            "U_before": round(self.U_before, 6),
            "U_after": round(self.U_after, 6),
            "U_hidden": round(self.U_hidden, 6),
            "U_tv": round(self.U_tv, 6),
            "constraint_path": self.constraint_path,
            "repairs": self.repairs,
            "conflicts": self.conflicts,
            "granularity": self.granularity,
            "n_candidates": self.n_candidates,
            "candidate_texts": self.candidate_texts,
            "surprisal": round(self.surprisal, 4),
            "novelty_z": round(self.novelty_z, 3),
            "gap": round(self.gap, 3),
            "decision": self.decision.as_dict(),
        }

    def summary(self) -> str:
        lines = [
            f"答：{self.text}",
            f"  U={self.U:.3f} = sup(U_hidden={self.U_hidden:.3f}, U_tv={self.U_tv:.3f}) "
            f"| 约束前 {self.U_before:.3f} | μ={self.mu:.3f} | E={self.E:.3f} | 通道={self.channel}",
            f"  候选 {self.n_candidates} 个 | 约束路径={self.constraint_path} | "
            f"事件宽度={self.width:.3f}",
            f"  缺口信号：惊异度={self.surprisal:.2f} nats/token (z={self.novelty_z:+.2f}) "
            f"| 缺口评分={self.gap:.2f}",
        ]
        if self.decision.should_ask:
            lines.append("  需要外部输入：" + "；".join(self.decision.reasons))
        return "\n".join(lines)


def nested_readings(candidates: Sequence[Any], top_k: int = 24) -> dict[str, set[int]]:
    """可达集的三种宽严读法：代表值 / 置信集 / 全候选。

    为什么这样取（工程选择，原文未规定观察者如何实现）：单模型无法真的请三位观察者，
    但同一个可达集允许宽严不同的读法。三者嵌套，因此 E_ij 实际度量
    「许可范围内的读数有多少重叠」：候选越一致（U 小）三者几乎是同一读数 -> E→1；
    候选越发散（U 大）代表值与全候选几乎不相交 -> E→0。这正是命题 2 要的单调关系。
    """
    cands = [c for c in candidates if getattr(c, "ids", ())]
    if not cands:
        return {}
    readings: dict[str, set[int]] = {}

    best = max(cands, key=lambda c: c.logprob)
    readings["读数域:代表值"] = set(list(best.ids)[:top_k])

    lps = np.asarray([c.logprob for c in cands], dtype=np.float64)
    med = float(np.median(lps))
    trusted = [c for c in cands if c.logprob >= med]
    readings["读数域:置信集"] = {int(t) for c in trusted for t in c.ids[:top_k]}
    readings["读数域:全候选"] = {int(t) for c in cands for t in c.ids[:top_k]}
    return readings


class OntologyPipeline:
    MODULES: tuple[tuple[str, Tier, str, bool], ...] = (
        ("layer0.candidates", Tier.T2, "候选凸集生成（X 与 P(S)）", False),
        ("layer1.constraints", Tier.T2, "显式约束裁剪算子 C（可增删）", False),
        ("layer1.repair", Tier.T3, "矛盾驱动的应急修补约束 C_R", True),
        ("layer2.polarity", Tier.T2, "跨度 U / 可交换性 E 度量与 B/R 分流", False),
        ("layer3.granularity", Tier.T2, "粗粒化层级跨度 U_σ", False),
        ("layer3.selfmodel", Tier.T1, "对自身 B 状态的建模（定义 6）", False),
        ("layer3.constraint_gen", Tier.T3, "自我建模提出的约束生成（命题 7）", True),
    )

    def __init__(
        self,
        backend: LocalNPBackend,
        x_ref: StateSpace,
        cfg: Config,
        gate: EvidenceGate | None = None,
        registry: ConstraintRegistry | None = None,
        selfmodel: SelfModel | None = None,
        novelty: NoveltyCalibration | None = None,
    ) -> None:
        self.backend = backend
        self.x_ref = x_ref
        self.cfg = cfg
        self.gate = gate or EvidenceGate()
        for name, tier, note, sandbox in self.MODULES:
            self.gate.register(name, tier, note=note, sandbox=sandbox)

        self.registry = registry or ConstraintRegistry()
        self.layer0 = CandidateGenerator(
            backend,
            k=int(cfg.get("layer0.k", 8)),
            max_new=int(cfg.get("layer0.max_new", 20)),
            temperature=float(cfg.get("layer0.temperature", 0.9)),
            seed=int(cfg.get("model.seed", 0)),
        )
        self.layer1 = ConstraintLayer(
            self.registry, x_ref, self.gate,
            allow_repair=bool(cfg.get("layer1.repair_sandbox", True)),
            keep_repairs=bool(cfg.get("layer1.keep_repairs", False)),
        )
        self.layer2 = PolarityLayer(
            x_ref,
            tau_b=float(cfg.get("span.tau_b", 0.35)),
            tau_r=float(cfg.get("span.tau_r", 0.60)),
            top_events=int(cfg.get("exchange.top_events", 8)),
        )
        self.novelty = novelty
        # 生成停止符：EOS + 「问」（语料是问答块拼接，答案之后常常接着下一段提问，
        # 不截断的话候选会继续编下一段，把 U 抬得虚高）
        ask_id = self.backend.tokenizer.stoi.get("问")
        self._stop_ids = tuple(x for x in (EOS, ask_id) if x is not None)
        self.selfmodel = selfmodel or SelfModel(gate=self.gate)
        self.layer3 = Layer3(self.selfmodel)
        self.monitor = UncertaintyMonitor(
            span_threshold=float(cfg.get("ask.span_threshold", 0.55)),
            exchange_threshold=float(cfg.get("ask.exchange_threshold", 0.35)),
            unk_threshold=float(cfg.get("ask.unk_threshold", 0.02)),
            memory_threshold=float(cfg.get("ask.memory_threshold", 0.25)),
            consistency_threshold=float(cfg.get("ask.consistency_threshold", 0.35)),
            novelty_threshold=float(cfg.get("ask.novelty_z", 2.0)),
        )
        self.domain = ManifestDomain()
        self._graph = self._build_graph()

    # ------------------------------------------------------------ 层级图
    def _build_graph(self) -> CompositionGraph:
        g = CompositionGraph()
        g.add_node("Ω", Layer.ONTIC)
        for name, _, _, _ in self.MODULES:
            g.add_node(name, Layer.IN_DOMAIN)
        # 本体层 -> 域内：只能是构成关系（显现域构成域内）
        for name, _, _, _ in self.MODULES:
            g.compose("Ω", name, note="显现域构成域内，无时间间隔")
        # 域内：状态因果 + 约束生成（结构因果）
        g.cause("layer0.candidates", "layer1.constraints", note="候选集进入约束裁剪")
        g.cause("layer1.constraints", "layer2.polarity", note="裁剪后的可达集进入度量")
        g.cause("layer2.polarity", "layer3.selfmodel", note="U/E 进入自我建模观察")
        g.cause("layer3.selfmodel", "layer1.constraints", note="命题 7：R 生成/修改约束集合")
        return g

    # ------------------------------------------------------------ 主入口
    def answer(
        self,
        question: str,
        unk_ratio: float = 0.0,
        memory_score: float | None = None,
        consistency: float | None = None,
    ) -> tuple[Answer, PolarityResult, Layer1Result]:
        prompt = render_prompt(question)
        cs0 = self.layer0.propose(prompt, stop_ids=self._stop_ids)
        l1 = self.layer1.apply(cs0)
        observers = self._observer_domains(prompt, cs0, l1)
        pol = self.layer2.evaluate(l1.candidates, observers)
        gran = self.layer3.analyze(l1.candidates, self.x_ref)

        surprisal = (
            prompt_surprisal(self.backend.model, self.backend.tokenizer, question)
            if self.novelty is not None
            else 0.0
        )
        novelty_z = self.novelty.z(surprisal) if self.novelty is not None else 0.0
        decision = self.monitor.decide(
            U=pol.U,
            E=pol.E,
            unk_ratio=unk_ratio,
            memory_score=memory_score,
            channel=pol.channel,
            n_candidates=len(l1.candidates),
            consistency=consistency,
            novelty_z=novelty_z,
        )
        ans = Answer(
            question=question,
            text=pol.public_text,
            alternatives=list(pol.alternatives),
            channel=pol.channel,
            U=pol.U,
            mu=pol.mu,
            E=pol.E,
            width=pol.width,
            U_before=l1.span_before.U,
            U_after=l1.span_after.U,
            U_hidden=pol.span.u_hidden,
            U_tv=pol.span.u_tv,
            surprisal=surprisal,
            novelty_z=novelty_z,
            gap=decision.score,
            constraint_path=l1.resolution.path,
            repairs=list(l1.repairs_emitted),
            conflicts=[list(c) for c in l1.resolution.conflicts],
            granularity={str(k): round(v, 4) for k, v in gran.get("spans", {}).items()},
            n_candidates=len(l1.candidates),
            candidate_texts=l1.candidates.texts(),
            decision=decision,
            evidence=self.gate.snapshot(),
        )
        return ans, pol, l1

    # ------------------------------------------------------------ 观察者
    def _observer_domains(
        self, prompt: str, cs0: CandidateSet, l1: Layer1Result, top_k: int = 24
    ) -> dict[str, set[int]]:
        """三个「读数者」：代表值、置信集、全候选。

        为什么这样取（工程选择，原文未规定观察者如何实现）：
        单模型无法真的请三位观察者，但可达集本身允许三种宽严不同的读法——

        * 代表值：只认概率最高的那一个候选（最严）；
        * 置信集：认 logprob 不低于中位数的候选（中等）；
        * 全候选：认整个可达集（最宽）。

        三者是嵌套的，所以 E_ij 实际度量「许可范围内读数有多少重叠」：
        候选越一致（U 小）三者几乎是同一读数 -> E→1；
        候选越发散（U 大）代表值与全候选几乎不相交 -> E→0。
        这正是命题 2 要求的单调关系，也让它可被直接测量。
        """
        # 在「裁剪之后」的可达集 S_c 上读数：约束闭合后 S_c 收缩、读数收敛，E 上升。
        # 若改用层 0 的原始候选集，约束对公共性的作用就被绕过了。
        base = list(l1.candidates.candidates) or list(cs0.candidates)
        return nested_readings(base, top_k=top_k)

    # ------------------------------------------------------------ 参照刷新
    def set_novelty(self, novelty: NoveltyCalibration | None) -> None:
        """重标定缺口信号（参数更新后惊异度分布会漂移）。"""
        self.novelty = novelty

    def set_x_ref(self, x_ref: StateSpace) -> None:
        """参数更新后重建状态空间参照点集，保持 U 的度量声明与模型同步。"""
        self.x_ref = x_ref
        self.layer1.x_ref = x_ref
        self.layer2.x_ref = x_ref

    # ------------------------------------------------------------ 视图
    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend.describe(),
            "tau_b": self.layer2.tau_b,
            "tau_r": self.layer2.tau_r,
            "constraints": self.registry.ids(),
            "domain": self.domain.describe(),
            "graph": self._graph.as_dict(),
            "modules": self.gate.snapshot(),
        }

    @property
    def graph(self) -> CompositionGraph:
        return self._graph
