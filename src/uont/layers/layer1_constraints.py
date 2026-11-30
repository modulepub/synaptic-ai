"""层 1　约束组态层 C（本架构的核心创新）。

约束不是固化进权重的隐式偏好，而是显式、可增删、可重配置的裁剪算子库。
注意区分两条独立通路：

* ConstraintRegistry.filter —— 修改约束**集合**（R 极的约束生成）；
* 候选本身的 text/ids —— 修改**状态取值**（传统推理）。

层 1 只允许前者，这正是定义 10 / 命题 7 的工程落点。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..evidence import EvidenceGate, SandboxSession, Tier
from ..ontology.constraint import Constraint, ConstraintRegistry, Resolution
from ..ontology.span import SpanResult, measure_candidates
from ..ontology.state_space import StateSpace
from ..ontology.types import CandidateSet


@dataclass
class Layer1Result:
    candidates: CandidateSet
    resolution: Resolution
    span_before: SpanResult
    span_after: SpanResult
    repairs_emitted: list[str] = field(default_factory=list)

    @property
    def delta_u(self) -> float:
        return self.span_after.U - self.span_before.U

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.resolution.path,
            "U_before": round(self.span_before.U, 6),
            "U_after": round(self.span_after.U, 6),
            "delta_U": round(self.delta_u, 6),
            "repairs": self.repairs_emitted,
            "conflicts": [list(c) for c in self.resolution.conflicts],
        }


class ConstraintLayer:
    """约束裁剪：只改可达集，不改候选取值。"""

    def __init__(
        self,
        registry: ConstraintRegistry,
        x_ref: StateSpace,
        gate: EvidenceGate,
        allow_repair: bool = True,
        keep_repairs: bool = False,
    ) -> None:
        self.registry = registry
        self.x_ref = x_ref
        self.gate = gate
        self.allow_repair = allow_repair
        self.keep_repairs = keep_repairs

    # ------------------------------------------------------------ 主入口
    def apply(self, cs: CandidateSet) -> Layer1Result:
        span_before = self._span_of(cs)
        resolution = self.registry.resolve(cs.candidates, allow_repair=self.allow_repair)
        kept = resolution.kept or cs.candidates   # 全空时退回原始可达集，由层 2 判为 R 极
        out_cs = cs.restrict(lambda c: any(c is k for k in kept))
        if len(out_cs) == 0:
            out_cs = cs
        span_after = self._span_of(out_cs)

        repairs: list[str] = []
        if resolution.path == "B":
            # 修补约束是 T3 应急构造：只进沙箱，绝不主导主系统输出
            with SandboxSession(
                gate=self.gate, module="layer1.repair",
                reason="冲突消解路径 B（增补 C_R 缝合缺口）",
            ) as box:
                for c in resolution.added:
                    box.emit(
                        {
                            "gap_id": c.gap_id,
                            "repair_id": c.id,
                            "trace": resolution.trace,
                            "U_before": round(span_before.U, 6),
                            "U_after": round(span_after.U, 6),
                        },
                        reason="repair-constraint",
                    )
                    repairs.append(c.id)
        if repairs and not self.keep_repairs:
            # 应急构造只服务于本次修补：用完即清理，否则会在长对话里不断累积，
            # 把后续所有回答都钉死在同一个候选上（自洽 ≠ 复原，但也不该变成永久锁死）。
            for c in resolution.added:
                if c.gap_id:
                    self.registry.prune_repairs(c.gap_id)
        return Layer1Result(
            candidates=out_cs,
            resolution=resolution,
            span_before=span_before,
            span_after=span_after,
            repairs_emitted=repairs,
        )

    # ------------------------------------------------------------ 内部
    def _span_of(self, cs: CandidateSet) -> SpanResult:
        return measure_candidates(cs, self.x_ref)

    # ------------------------------------------------------------ 快捷操作
    def add_fact(self, keyword: str, cid: str | None = None, tier: Tier = Tier.T2) -> Constraint:
        from ..ontology.constraint import learned_fact_constraint

        c = learned_fact_constraint(cid or f"fact:{keyword}", keyword, tier=tier)
        self.registry.add(c)
        return c

    def remove(self, cid: str) -> Constraint | None:
        return self.registry.remove(cid)
