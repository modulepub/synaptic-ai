"""实现正确性自检清单（原文 §8）——把纸面自查变成可执行断言。

每一条都对应文档里的一句硬要求，运行 uont selfcheck 即可复核。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import CausalLeakError, DomainMutationError, TierViolation
from .evidence import EvidenceGate, Tier
from .layers.pipeline import OntologyPipeline
from .ontology.constraint import ConstraintRegistry, keyword_constraint
from .ontology.credal import CredalSet
from .ontology.domain import CompositionGraph, Layer, ManifestDomain
from .ontology.span import measure_span
from .ontology.types import Candidate


@dataclass
class CheckResult:
    item: str
    ok: bool
    detail: str = ""
    source: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"item": self.item, "ok": self.ok, "detail": self.detail, "source": self.source}


def _dummy_candidates(n: int = 6, dim: int = 8, vocab: int = 20, seed: int = 0) -> list[Candidate]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = rng.random(vocab)
        d /= d.sum()
        out.append(
            Candidate(
                text=f"候选{i}的答案",
                ids=(i, i + 1),
                dist=d,
                hidden=rng.normal(0, 1, dim),
                logprob=-float(i),
            )
        )
    return out


# ------------------------------------------------------------------ 各项
def check_domain_readonly() -> CheckResult:
    try:
        domain = ManifestDomain()
        domain.state = 1  # type: ignore[attr-defined]
    except DomainMutationError as exc:
        return CheckResult(
            "本体层 Ω 只读、无状态（实现清单第 1 条）",
            True,
            str(exc)[:40] + "...",
            "定义 1 / 实现分析 §1",
        )
    return CheckResult("本体层 Ω 只读、无状态（实现清单第 1 条）", False, "Ω 被成功写入！", "定义 1")


def check_causal_isolation() -> CheckResult:
    g = CompositionGraph()
    g.add_node("Ω", Layer.ONTIC)
    g.add_node("layer0", Layer.IN_DOMAIN)
    g.compose("Ω", "layer0")
    g.cause("layer0", "layer0")
    leaked = False
    try:
        g.cause("Ω", "layer0")
    except CausalLeakError:
        leaked = True
    ok = leaked and not g.violations()
    return CheckResult(
        "因果只存在于域内；跨层只有构成关系",
        ok,
        f"跨层因果被拒绝={leaked}，图违规={g.violations()}",
        "定义 1 层级声明 / 7.1",
    )


def check_constraints_explicit() -> CheckResult:
    reg = ConstraintRegistry()
    c = keyword_constraint("t1", ["答案"])
    reg.add(c)
    added = len(reg) == 1
    reg.remove("t1")
    removed = len(reg) == 0
    return CheckResult(
        "约束是显式、可增删的裁剪算子",
        added and removed,
        f"add={added} remove={removed}",
        "实现分析 §2 层 1",
    )


def check_two_paths() -> CheckResult:
    """区分「修改状态取值」与「修改约束集合」：裁剪不改变候选本身。"""
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("must", ["候选1"]))
    cands = _dummy_candidates(6)
    before = [(c.text, c.ids, c.hidden.copy()) for c in cands]
    kept = reg.filter(cands).kept
    after = [(c.text, c.ids, c.hidden.copy()) for c in cands]
    unchanged = all(
        b[0] == a[0] and b[1] == a[1] and np.allclose(b[2], a[2]) for b, a in zip(before, after)
    )
    shrunk = len(kept) < len(cands)
    return CheckResult(
        "区分改取值与改约束集合：裁剪不修改候选取值",
        unchanged and shrunk,
        f"候选未被改写={unchanged}，可达集收缩={shrunk}",
        "定义 10 / 命题 7",
    )


def check_span_computable() -> CheckResult:
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (200, 8))
    S = X[:20]
    point = S[:1]
    u_wide = measure_span(S, X).U
    u_point = measure_span(point, X).U
    span = measure_span(S, X)
    ok = (u_point == 0.0) and (0.0 < u_wide <= 1.0) and abs(span.mu + span.U - 1.0) < 1e-9
    return CheckResult(
        "U 可计算、端点条件成立、μ = 1 − U",
        ok,
        f"U(点)={u_point:.3f} U(宽集)={u_wide:.3f} 度量={span.metric}",
        "定义 7 / 定义 8 / 7.2",
    )


def check_credal_endpoints() -> CheckResult:
    rng = np.random.default_rng(2)
    p = rng.random(12)
    p /= p.sum()
    single = CredalSet(p)
    wide = CredalSet(np.stack([p, np.roll(p, 3), np.roll(p, 6)]))
    ok = single.is_singleton() and single.sup_width() == 0.0 and wide.sup_width() > 0.0
    return CheckResult(
        "概率凸集端点：单点凸集宽度为 0，宽凸集宽度为正",
        ok,
        f"单点宽度={single.sup_width():.4f} 宽凸集宽度={wide.sup_width():.4f}",
        "5.3 / 命题 2",
    )


def check_repair_sandboxed() -> CheckResult:
    """修补约束 C_R 是 T3 应急构造，必须带缺口标记且可删除。"""
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("a", ["候选0"]))
    reg.add(keyword_constraint("b", ["候选5"]))
    cands = _dummy_candidates(6)
    res = reg.resolve(cands, allow_repair=True)
    repairs = [c for c in reg if c.is_repair]
    ok = res.path in ("A", "B") and all(c.tier is Tier.T3 and c.gap_id for c in repairs)
    return CheckResult(
        "冲突消解留下可审计痕迹；修补约束标 T3 且带 gap_id",
        bool(ok),
        f"路径={res.path} 修补数={len(repairs)}",
        "§3 / 定义 2",
    )


def check_tier_gate(pipeline: OntologyPipeline | None = None) -> CheckResult:
    gate = pipeline.gate if pipeline is not None else EvidenceGate()
    if pipeline is None:
        gate.register("dummy.t3", Tier.T3, sandbox=True)
    blocked = []
    for spec in list(gate):
        if spec.tier is not Tier.T3:
            continue
        try:
            gate.require_output(spec.name)
        except TierViolation:
            blocked.append(spec.name)
    t3 = [m.name for m in gate if m.tier is Tier.T3]
    ok = len(blocked) == len(t3) and len(t3) >= 1
    return CheckResult(
        "T3 模块沙箱隔离，不主导主系统输出",
        ok,
        f"T3 模块={t3}，被拦截={blocked}",
        "第一节证据分层",
    )


def check_defeaters_declared() -> CheckResult:
    from .experiments import DEFEATERS

    ok = len(DEFEATERS) == 3 and all(d.get("measure") for d in DEFEATERS)
    return CheckResult(
        "三条反驳条件已写入实验协议", ok, f"{[d['id'] for d in DEFEATERS]}", "9.2 / 实现分析 §5"
    )


# ------------------------------------------------------------------ 总入口
def run_all(pipeline: OntologyPipeline | None = None) -> list[CheckResult]:
    checks = [
        check_domain_readonly,
        check_causal_isolation,
        check_constraints_explicit,
        check_two_paths,
        check_span_computable,
        check_credal_endpoints,
        check_defeaters_declared,
        check_repair_sandboxed,
    ]
    results = [fn() for fn in checks]
    results.append(check_tier_gate(pipeline))
    if pipeline is not None:
        results.append(_check_graph(pipeline))
    return results


def _check_graph(pipeline: OntologyPipeline) -> CheckResult:
    v = pipeline.graph.violations()
    composes = [r for r in pipeline.graph if r.kind == "compose"]
    all_compose_untimed = all(not r.temporal for r in composes)
    ok = (not v) and all_compose_untimed and len(composes) > 0
    return CheckResult(
        "层级关系图：跨层只有构成边，无违规因果",
        ok,
        f"构成边={len(composes)} 违规={v}",
        "定义 9 / 7.1",
    )


def format_report(results: list[CheckResult]) -> str:
    lines = ["实现正确性自检（原文 §8）", "=" * 46]
    for r in results:
        mark = "PASS" if r.ok else "FAIL"
        lines.append(f"[{mark}] {r.item}")
        if r.detail:
            lines.append(f"       {r.detail}")
        if r.source:
            lines.append(f"       依据：{r.source}")
    n_ok = sum(1 for r in results if r.ok)
    lines.append("=" * 46)
    lines.append(f"通过 {n_ok}/{len(results)}")
    return "\n".join(lines)
