"""层 3　粗粒化层级 + 自我建模子系统（定义 6）。

* 粗粒化控制器：同一可达集用不同粒度 σ 划分，得到层级跨度 U_σ；
  更细的划分 -> 更大的跨度（命题 6）。
* 自我建模子系统：R 通路内部构建对自身 B 状态（世界、自身、历时约束）的建模，
  并可回传触发层 1 的约束生成器——这是「主观层面影响系统行为」的实现通路（命题 7）。

关键澄清（原文定义 6）：自我建模不是赋予主观感受质（那属 T3，不工程断言），
而是子系统内包含对 B 的表征能力（T1 层级的可验证属性）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..evidence import EvidenceGate, SandboxSession, Tier
from ..ontology.constraint import Constraint, ConstraintKind, learned_fact_constraint
from ..ontology.state_space import GridSigma, StateSpace, level_span
from ..ontology.types import CandidateSet


# ------------------------------------------------------------------ 粗粒化
@dataclass
class GranularityController:
    """粒度控制器：level -> U_σ 的映射。"""

    levels: tuple[int, ...] = (2, 4, 8, 16)
    dims: tuple[int, ...] | None = None

    def spans(self, S: StateSpace, X: StateSpace) -> dict[int, float]:
        out: dict[int, float] = {}
        for lv in self.levels:
            sigma = GridSigma.build(X.points, levels=lv, dims=self.dims)
            out[lv] = level_span(S, X, sigma)
        return out

    def monotone_check(self, S: StateSpace, X: StateSpace, tol: float = 1e-9) -> dict[str, Any]:
        """命题 6：σ′ 细于 σ ⇒ U_σ′ ≥ U_σ（一般地成立）。"""
        spans = self.spans(S, X)
        vals = [spans[lv] for lv in self.levels]
        violations = [i for i in range(1, len(vals)) if vals[i] + tol < vals[i - 1]]
        return {
            "spans": {str(k): round(v, 6) for k, v in spans.items()},
            "monotone": not violations,
            "violations": violations,
        }


# ------------------------------------------------------------------ 自我建模
@dataclass
class KnowledgeEntry:
    key: str
    value: str
    tier: str = Tier.T2.value
    verifications: int = 0
    ts: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key, "value": self.value, "tier": self.tier,
            "verifications": self.verifications, "ts": self.ts,
        }


class SelfModel:
    """对自身 B 状态的建模：能力、已学事实、已知缺口、历时轨迹。"""

    def __init__(self, gate: EvidenceGate | None = None) -> None:
        self.gate = gate
        self.facts: dict[str, KnowledgeEntry] = {}
        self.gaps: list[dict[str, Any]] = []
        self.trajectory: list[dict[str, Any]] = []
        self.constraints_generated: list[dict[str, Any]] = []
        self.capability: dict[str, float] = {
            "questions_seen": 0.0,
            "answered_alone": 0.0,
            "asked_teacher": 0.0,
            "learned": 0.0,
        }

    # ------------------------------------------------------------ 观察
    def observe(
        self,
        question: str,
        answer: str,
        U: float,
        E: float,
        learned: bool = False,
        asked: bool = False,
    ) -> None:
        self.capability["questions_seen"] += 1
        if asked:
            self.capability["asked_teacher"] += 1
        else:
            self.capability["answered_alone"] += 1
        if learned:
            self.capability["learned"] += 1
        if U >= 0.55:
            self.gaps.append(
                {
                    "question": question,
                    "U": round(U, 4),
                    "E": round(E, 4),
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
        self.trajectory.append(
            {
                "question": question,
                "answer": answer[:60],
                "U": round(U, 4),
                "E": round(E, 4),
                "asked": asked,
                "learned": learned,
            }
        )

    # ------------------------------------------------------------ 知识
    def learn(self, key: str, value: str, tier: Tier = Tier.T2) -> KnowledgeEntry:
        entry = self.facts.get(key)
        if entry is None:
            entry = KnowledgeEntry(key=key, value=value, tier=tier.value)
            self.facts[key] = entry
        else:
            entry.value = value
            entry.verifications += 1
            if entry.verifications >= 2:
                # 重复确认把证据等级抬到 T1（可复现的主体间一致性）
                entry.tier = Tier.T1.value
        return entry

    def knows(self, key: str) -> bool:
        return key in self.facts

    # ------------------------------------------------------------ 约束生成
    def propose_constraints(self, question: str, answer: str) -> list[Constraint]:
        """R -> B 的结构因果通路：只生成/修改约束，不直接改写候选取值。

        这些提案属 T3（命题 7），必须经过沙箱与证据门控，
        默认只作为「建议」，不能主导主系统输出。
        """
        proposals: list[Constraint] = []
        topic = self._topic(question)
        if not topic:
            return proposals
        c = learned_fact_constraint(f"proposal:{topic}", topic, tier=Tier.T3)
        c2 = Constraint(
            id=f"proposal:{topic}:style",
            kind=ConstraintKind.STYLE,
            description=f"回答「{topic}」相关问题时保持简短陈述",
            predicate=lambda cand: len(cand.text) <= 80,
            tier=Tier.T3,
            provenance="selfmodel",
        )
        proposals.extend([c, c2])
        if self.gate is not None:
            with SandboxSession(
                gate=self.gate,
                module="layer3.constraint_gen",
                reason="自我建模提出约束（T3）",
            ) as box:
                for p in proposals:
                    box.emit(
                        {"proposal": p.as_dict(), "question": question, "answer": answer[:60]},
                        reason="constraint-proposal",
                    )
        self.constraints_generated.extend(p.as_dict() for p in proposals)
        return proposals

    @staticmethod
    def _topic(question: str) -> str:
        q = question.strip().rstrip("？?。.！!")
        for filler in ("请问", "请解释", "请说明", "请介绍", "告诉我", "你知道", "什么是", "什么叫做"):
            q = q.replace(filler, "")
        q = q.strip("，, 。.「」")
        return q[:12]

    # ------------------------------------------------------------ 视图
    def report(self) -> dict[str, Any]:
        return {
            "capability": {k: int(v) for k, v in self.capability.items()},
            "facts": {k: v.as_dict() for k, v in self.facts.items()},
            "n_gaps": len(self.gaps),
            "gaps_recent": self.gaps[-5:],
            "trajectory_len": len(self.trajectory),
            "constraints_generated": len(self.constraints_generated),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "facts": {k: v.as_dict() for k, v in self.facts.items()},
                    "gaps": self.gaps,
                    "trajectory": self.trajectory[-200:],
                    "capability": self.capability,
                    "constraints_generated": self.constraints_generated[-100:],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.facts = {k: KnowledgeEntry(**v) for k, v in data.get("facts", {}).items()}
        self.gaps = list(data.get("gaps", []))
        self.trajectory = list(data.get("trajectory", []))
        self.capability.update(data.get("capability", {}))
        self.constraints_generated = list(data.get("constraints_generated", []))


# ------------------------------------------------------------------ 层 3
class Layer3:
    """层 3 装配：粗粒化控制器 + 自我建模。"""

    def __init__(self, selfmodel: SelfModel, granularity: GranularityController | None = None) -> None:
        self.selfmodel = selfmodel
        self.granularity = granularity or GranularityController()

    def analyze(self, cs: CandidateSet, x_ref: StateSpace) -> dict[str, Any]:
        if len(cs) == 0:
            return {"spans": {}, "monotone": True, "violations": []}
        S = StateSpace.from_arrays(cs.points())
        return self.granularity.monotone_check(S, x_ref)
