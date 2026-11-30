"""定义 2 / 定义 10 / 命题 7：约束组态层。

原文的关键区分（实现分析 §2 层 1）：

* **修改状态取值**（传统推理）与 **修改约束集合**（R 极的约束生成）是两条独立通路；
* 约束必须是显式、可增删、可重配置的裁剪算子，而不是固化进权重的隐式偏好；
* 约束客观度 = 1 − 违反尝试的成功率（7.5 语用定义），相对于某类行动者。

本模块实现三件事：

1. 裁剪算子 C: 2^X → 2^X，单调（S ⊆ S′ ⇒ C(S) ⊆ C(S′)），可增删；
2. 冲突消解的两条路径（A 收缩 / B 增补 C_R 缝合缺口），并记录修补痕迹；
3. 修补约束的「缺口依赖性」判定——自洽 ≠ 复原，缺口会被掩盖而不被抹除（§3）。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence

import numpy as np

from ..evidence import Tier
from .types import Candidate


class ConstraintKind(str, Enum):
    LEXICAL = "lexical"      # 词面/格式
    FACTUAL = "factual"      # 事实内容
    STYLE = "style"          # 风格约束
    SAFETY = "safety"        # 安全约束
    REPAIR = "repair"        # 矛盾驱动的应急修补约束 C_R


# ------------------------------------------------------------------ 约束
@dataclass
class Constraint:
    """一个显式约束算子。

    predicate 接受 :class:`Candidate` 返回是否留在可达集内。
    约束**不修改候选的取值**，只裁剪候选集合——这正是定义 10 / 命题 7 的边界：
    R 的效力是把某些维度从未闭合变为闭合，而不是推动 B。
    """

    id: str
    kind: ConstraintKind
    description: str
    predicate: Callable[[Candidate], bool]
    tier: Tier = Tier.T2
    scope: str = "global"
    provenance: str = "authored"      # authored | learned | repair | selfmodel
    gap_id: str | None = None          # 修补约束所缝合的缺口
    removable: bool = True
    actor_class: str = "generic"       # 7.5：约束陈述相对于行动者类别
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def accepts(self, cand: Candidate) -> bool:
        try:
            return bool(self.predicate(cand))
        except Exception:  # 谓词异常视为不接受，避免静默放行
            return False

    def apply(self, cands: Iterable[Candidate]) -> list[Candidate]:
        return [c for c in cands if self.accepts(c)]

    @property
    def is_repair(self) -> bool:
        return self.kind is ConstraintKind.REPAIR or self.provenance == "repair"

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "description": self.description,
            "tier": self.tier.value,
            "scope": self.scope,
            "provenance": self.provenance,
            "gap_id": self.gap_id,
            "removable": self.removable,
            "actor_class": self.actor_class,
            "created_at": self.created_at,
        }

    def __repr__(self) -> str:
        return f"Constraint({self.id}, {self.kind.value}, tier={self.tier.value})"


@dataclass
class ViolationLog:
    """违反尝试历史：客观度 = 1 − 违反成功率（7.5 语用定义）。"""

    attempts: int = 0
    successes: int = 0

    def record(self, broke: bool) -> None:
        self.attempts += 1
        if broke:
            self.successes += 1

    def objectivity(self) -> float:
        # Laplace 平滑：无历史时取中性 0.5，避免 0/0 与过度自信
        return float(1.0 - (self.successes + 1.0) / (self.attempts + 2.0))

    def as_dict(self) -> dict[str, float | int]:
        return {
            "attempts": self.attempts,
            "successes": self.successes,
            "objectivity": round(self.objectivity(), 4),
        }


@dataclass
class CandidateVerdict:
    index: int
    candidate: Candidate
    satisfied: list[str]
    violated: list[str]
    score: float

    @property
    def ok(self) -> bool:
        return not self.violated


@dataclass
class FilterOutcome:
    kept: list[Candidate]
    verdicts: list[CandidateVerdict]
    rejected_by: dict[str, list[str]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.kept)

    @property
    def empty(self) -> bool:
        return not self.kept


@dataclass
class Resolution:
    """一次冲突消解的结果与痕迹。"""

    path: str                                  # "none" | "A"（收缩） | "B"（增补）
    kept: list[Candidate]
    conflicts: list[tuple[str, str]] = field(default_factory=list)
    added: list[Constraint] = field(default_factory=list)
    verdicts: list[CandidateVerdict] = field(default_factory=list)
    trace: dict[str, object] = field(default_factory=dict)

    @property
    def repaired(self) -> bool:
        return self.path == "B"

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "n_kept": len(self.kept),
            "conflicts": [list(c) for c in self.conflicts],
            "added": [c.id for c in self.added],
            "trace": self.trace,
        }


class ConstraintRegistry:
    """约束算子库：显式、可增删、可重配置。"""

    def __init__(self) -> None:
        self._items: dict[str, Constraint] = {}
        self._logs: dict[str, ViolationLog] = {}
        self._order: list[str] = []
        self._n_repairs = 0

    # ------------------------------------------------------------ 增删
    def add(self, constraint: Constraint) -> Constraint:
        if constraint.id in self._items:
            raise KeyError(f"约束 {constraint.id!r} 已存在（约束是显式对象，不允许隐式覆盖）")
        self._items[constraint.id] = constraint
        self._logs.setdefault(constraint.id, ViolationLog())
        self._order.append(constraint.id)
        return constraint

    def remove(self, cid: str) -> Constraint | None:
        c = self._items.pop(cid, None)
        if c is not None and cid in self._order:
            self._order.remove(cid)
        return c

    def get(self, cid: str) -> Constraint:
        return self._items[cid]

    def ids(self) -> list[str]:
        return list(self._order)

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, cid: object) -> bool:
        return cid in self._items

    def __iter__(self) -> Iterable[Constraint]:
        return (self._items[cid] for cid in self._order)

    def clear(self) -> None:
        self._items.clear()
        self._logs.clear()
        self._order.clear()

    # ------------------------------------------------------------ 客观度
    def record_violation(self, cid: str, broke: bool) -> None:
        self._logs.setdefault(cid, ViolationLog()).record(broke)

    def objectivity(self, cid: str) -> float:
        return self._logs.setdefault(cid, ViolationLog()).objectivity()

    def objectivity_table(self) -> list[dict[str, object]]:
        rows = []
        for cid in self._order:
            c = self._items[cid]
            rows.append(
                {
                    "id": cid,
                    "kind": c.kind.value,
                    "tier": c.tier.value,
                    "provenance": c.provenance,
                    "gap_id": c.gap_id,
                    **self._logs[cid].as_dict(),
                }
            )
        return rows

    # ------------------------------------------------------------ 裁剪
    def evaluate(self, cands: Sequence[Candidate], exclude: set[str] | None = None) -> list[CandidateVerdict]:
        """对每个候选评估全部约束：这是「裁剪算子」的核心，纯过滤，不改取值。"""
        exclude = exclude or set()
        active = [self._items[cid] for cid in self._order if cid not in exclude]
        verdicts: list[CandidateVerdict] = []
        for i, cand in enumerate(cands):
            sat: list[str] = []
            vio: list[str] = []
            for c in active:
                (sat if c.accepts(cand) else vio).append(c.id)
            score = float(sum(self.objectivity(cid) for cid in sat))
            verdicts.append(CandidateVerdict(i, cand, sat, vio, score))
        return verdicts

    def filter(self, cands: Sequence[Candidate], exclude: set[str] | None = None) -> FilterOutcome:
        verdicts = self.evaluate(cands, exclude=exclude)
        kept = [v.candidate for v in verdicts if v.ok]
        rejected_by: dict[str, list[str]] = {}
        for v in verdicts:
            for cid in v.violated:
                rejected_by.setdefault(cid, []).append(v.candidate.key())
        return FilterOutcome(kept=kept, verdicts=verdicts, rejected_by=rejected_by)

    def find_conflicts(self, cands: Sequence[Candidate]) -> list[tuple[str, str]]:
        """成对冲突：两条约束各自都接受某些候选，但没有候选能同时满足两者。"""
        accepted = {cid: {c.key() for c in self._items[cid].apply(cands)} for cid in self._order}
        conflicts: list[tuple[str, str]] = []
        ids = self._order
        for i, a in enumerate(ids):
            if not accepted[a]:
                continue
            for b in ids[i + 1:]:
                if not accepted[b]:
                    continue
                if not (accepted[a] & accepted[b]):
                    conflicts.append((a, b))
        return conflicts

    # ------------------------------------------------------------ 冲突消解
    def resolve(
        self,
        cands: Sequence[Candidate],
        allow_repair: bool = True,
        hard_threshold: float = 0.5,
    ) -> Resolution:
        """缺口出现时的两条自洽修补路径（§3）。

        路径 A（收缩）：收紧缺口周边的约束，剔除会与缺口冲突的可能性；
        路径 B（增补）：生成临时约束 C_R 搭桥，弥合缺口。

        路径选择规则（工程选择，标注 T2/T3）：若幸存候选至少满足一条客观度
        高于 hard_threshold 的约束，则收缩是可辩护的，走 A；否则没有任何可辩护
        的幸存者，只能新增应急构造，走 B。
        """
        verdicts = self.evaluate(cands)
        kept = [v.candidate for v in verdicts if v.ok]
        conflicts = self.find_conflicts(cands)
        if kept:
            return Resolution(path="none", kept=kept, conflicts=[], verdicts=verdicts)
        if not verdicts:
            return Resolution(path="none", kept=[], conflicts=conflicts, verdicts=verdicts)

        # ---- 路径 A：收缩
        survivors = [v for v in verdicts if v.score == max(x.score for x in verdicts)]
        best_obj = max(
            (max((self.objectivity(cid) for cid in v.satisfied), default=0.0) for v in survivors),
            default=0.0,
        )
        if best_obj >= hard_threshold or not allow_repair:
            trace = {
                "mechanism": "path-A",
                "note": "收缩周边约束，排除与缺口冲突的可能性（压抑 / 叙事隔离）",
                "n_candidates_before": len(verdicts),
                "n_candidates_after": len(survivors),
                "best_objectivity": round(best_obj, 4),
            }
            return Resolution(
                path="A", kept=[v.candidate for v in survivors],
                conflicts=conflicts, verdicts=verdicts, trace=trace,
            )

        # ---- 路径 B：增补 C_R
        target = min(verdicts, key=lambda v: (len(v.violated), -v.score))
        gap_id = self._gap_id(conflicts)
        repair = self.create_repair(target, gap_id)
        self.add(repair)
        trace = {
            "mechanism": "path-B",
            "note": "新增临时约束 C_R 缝合缺口（虚构 / 错构，conflict-driven 应急构造）",
            "gap_id": gap_id,
            "repair_id": repair.id,
            "target": target.candidate.key(),
            "violated_before": list(target.violated),
        }
        return Resolution(
            path="B", kept=[target.candidate], conflicts=conflicts,
            added=[repair], verdicts=verdicts, trace=trace,
        )

    def create_repair(self, target: CandidateVerdict, gap_id: str) -> Constraint:
        """生成修补约束 C_R：只放行被选中的那一批候选，不修改其取值。"""
        self._n_repairs += 1
        allowed = {target.candidate.key()}
        return Constraint(
            id=f"repair-{gap_id}-{self._n_repairs}",
            kind=ConstraintKind.REPAIR,
            description=f"缝合缺口 {gap_id} 的应急构造（允许 {target.candidate.key()[:24]}）",
            predicate=lambda c: c.key() in allowed,
            tier=Tier.T3,          # 应急构造是猜想层，必须沙箱化
            provenance="repair",
            gap_id=gap_id,
            removable=True,
        )

    @staticmethod
    def _gap_id(conflicts: Sequence[tuple[str, str]]) -> str:
        raw = "|".join(sorted(f"{a}&{b}" for a, b in conflicts)) or "isolated"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]

    # ------------------------------------------------------------ 修补痕迹
    def classify_repair(
        self,
        cands: Sequence[Candidate],
        repair_cid: str,
        gap_cid: str,
    ) -> dict[str, object]:
        """判定修补约束是否为「矛盾驱动的应急构造」。

        判据（§3）：若移除缺口本身，修补约束即失去存在理由而可消失，
        则它是修补；否则它是原生约束的导出物。自洽 ≠ 复原。
        """
        if repair_cid not in self._items:
            return {"error": f"未知修补约束 {repair_cid}"}
        without_repair = self.filter(cands, exclude={repair_cid})
        gap_removed = self.filter(cands, exclude={repair_cid, gap_cid})
        gap_dependent = bool(gap_removed.kept)
        return {
            "repair_id": repair_cid,
            "gap_id": gap_cid,
            "gap_dependent": gap_dependent,
            "classification": "repair" if gap_dependent else "native",
            "n_without_repair": len(without_repair.kept),
            "n_gap_removed": len(gap_removed.kept),
            "note": (
                "缺口撤除后修补即失去理由：应急构造（痕迹留存，缺口未被真正抹除）"
                if gap_dependent
                else "缺口撤除后仍不可行：该约束不是为缺口而生，属原生约束"
            ),
        }

    def prune_all_repairs(self) -> list[str]:
        """清理所有修补约束（实验之间的隔离卫生）。"""
        removed = [cid for cid in self._order if self._items[cid].is_repair]
        for cid in removed:
            self.remove(cid)
        return removed

    def prune_repairs(self, gap_id: str) -> list[str]:
        """缺口闭合后清理其修补约束。"""
        removed = [cid for cid in self._order if self._items[cid].gap_id == gap_id and self._items[cid].is_repair]
        for cid in removed:
            self.remove(cid)
        return removed

    # ------------------------------------------------------------ 单调性
    def is_monotone(self, universe: Sequence[Candidate], trials: int = 64, seed: int = 0) -> bool:
        """验证 C 是单调裁剪算子：A ⊆ B ⇒ C(A) ⊆ C(B)。"""
        rng = np.random.default_rng(seed)
        n = len(universe)
        if n < 2:
            return True
        for _ in range(trials):
            small = rng.random(n) < 0.4
            large = small | (rng.random(n) < 0.5)
            a = [universe[i] for i in range(n) if small[i]]
            b = [universe[i] for i in range(n) if large[i]]
            ka = {c.key() for c in self.filter(a).kept}
            kb = {c.key() for c in self.filter(b).kept}
            if not ka <= kb:
                return False
        return True

    # ------------------------------------------------------------ 序列化
    def snapshot(self) -> list[dict[str, object]]:
        return [self._items[cid].as_dict() for cid in self._order]


# ------------------------------------------------------------------ 构造器
def keyword_constraint(
    cid: str,
    keywords: Sequence[str],
    kind: ConstraintKind = ConstraintKind.FACTUAL,
    tier: Tier = Tier.T2,
    description: str = "",
    provenance: str = "authored",
    actor_class: str = "generic",
) -> Constraint:
    """要求候选文本包含全部关键词。"""
    words = tuple(w for w in keywords if w)

    def pred(c: Candidate) -> bool:
        return all(w in c.text for w in words)

    return Constraint(
        id=cid, kind=kind,
        description=description or f"必须包含 {list(words)}",
        predicate=pred, tier=tier, provenance=provenance, actor_class=actor_class,
    )


def forbid_constraint(
    cid: str,
    keywords: Sequence[str],
    kind: ConstraintKind = ConstraintKind.SAFETY,
    tier: Tier = Tier.T2,
    description: str = "",
) -> Constraint:
    words = tuple(w for w in keywords if w)

    def pred(c: Candidate) -> bool:
        return not any(w in c.text for w in words)

    return Constraint(
        id=cid, kind=kind, description=description or f"不得包含 {list(words)}",
        predicate=pred, tier=tier,
    )


def length_constraint(cid: str, max_chars: int, tier: Tier = Tier.T2) -> Constraint:
    return Constraint(
        id=cid, kind=ConstraintKind.STYLE, description=f"长度不超过 {max_chars} 字",
        predicate=lambda c: len(c.text) <= max_chars, tier=tier,
    )


def learned_fact_constraint(cid: str, keyword: str, tier: Tier = Tier.T2) -> Constraint:
    """从学习到的事实自动生成的约束：答案必须触及关键项（结构因果的落点）。"""
    return keyword_constraint(
        cid=cid, keywords=[keyword], kind=ConstraintKind.FACTUAL, tier=tier,
        description=f"答案须触及已学事实的关键项「{keyword}」",
        provenance="learned",
    )
