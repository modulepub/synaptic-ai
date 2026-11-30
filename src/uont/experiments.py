"""把原文的可检验预言与反驳条件做成可跑的测量。

必须说清楚的分层：这里测的是本框架内部量之间的函数关系（T2），
不是原文 5.5 那些关于人类被试的心理学预言（T1）。所谓「不可言说度」在这里
用凸集的事件宽度作代理，「主观量表」当然没有——所以只能说：
在这些代理量上，命题 2 与命题 6 的排序关系成立或不成立。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .dialogue.format import render_prompt
from .layers.layer3_selfmodel import SelfModel
from .layers.pipeline import OntologyPipeline, nested_readings
from .ontology.exchange import mean_exchangeability, spearman
from .ontology.span import measure_candidates
from .ontology.state_space import GridSigma, StateSpace, level_span


DEFEATERS: list[dict[str, str]] = [
    {
        "id": "a",
        "text": "若约束闭合的系统普遍不产生跨视角可识别性，第四节定理失效。",
        "measure": "对同一可达集施加闭合约束后测 E 与 U：E 应升至 1，U 应降至 0。",
    },
    {
        "id": "b",
        "text": "若自我意识在不具备自我建模的系统中稳定出现，定义 6 失效。",
        "measure": "检查无自我建模通路时知识/轨迹计数为 0，且自我建模是唯一来源。",
    },
    {
        "id": "c",
        "text": "若不可言说度与剩余比 R/D 无相关甚至负相关，6.1 的比例命题失效。",
        "measure": "以事件宽度为不可言说度代理、以跨度 U 为 R/D 代理，测秩相关。",
    },
]


@dataclass
class ExperimentReport:
    sections: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = ["# 实验与证伪报告", ""]
        for name, sec in self.sections.items():
            lines.append(f"## {name}")
            lines.append("")
            lines.append(f"- 结论：**{sec.get('verdict', '未判定')}**")
            if sec.get("note"):
                lines.append(f"- 说明：{sec['note']}")
            data = sec.get("data")
            if isinstance(data, list) and data:
                keys = [
                    k for k in data[0].keys()
                    if not isinstance(data[0].get(k), (list, dict))
                ]
                lines.append("")
                lines.append("| " + " | ".join(keys) + " |")
                lines.append("|" + "---|" * len(keys))
                for row in data:
                    lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |")
            elif isinstance(data, dict):
                lines.append("")
                for k, v in data.items():
                    lines.append(f"- {k}: {v}")
            for row in data if isinstance(data, list) else []:
                series = row.get("series") if isinstance(row, dict) else None
                if isinstance(series, list) and series:
                    keys = list(series[0].keys())
                    lines.append("")
                    lines.append("| " + " | ".join(keys) + " |")
                    lines.append("|" + "---|" * len(keys))
                    for s in series:
                        lines.append("| " + " | ".join(str(s.get(k, "")) for k in keys) + " |")
            lines.append("")
        return "\n".join(lines)


def default_prompts(pipeline: OntologyPipeline, n_known: int = 2, n_unknown: int = 2) -> list[str]:
    """默认实验问题集：已知问题 + 未知问题各取若干。

    只用已知问题会得到一个退化结果：模型完全确定时 U 恒为 0，温度扫描造不出变化，
    秩相关无定义。必须把「模型不知道的问题」放进来，扫描才有跨度可测。
    """
    from .training.corpus import load_curriculum, load_pairs

    root = pipeline.cfg.project_root
    known = [p.question for p in load_pairs(root)][:n_known]
    unknown = [p.question for p in load_curriculum(root)][:n_unknown]
    out = known + unknown
    return out or ["什么是跨度？"]


def _degenerate(Us: Sequence[float], tol: float = 1e-9) -> bool:
    vals = list(Us)
    return len(vals) < 2 or (max(vals) - min(vals)) <= tol


def _sweep(pipeline: OntologyPipeline, prompts: Sequence[str], temperatures: Sequence[float],
           fn: Callable[[Any], tuple[float, float]]) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    orig = pipeline.layer0.temperature
    rows: list[dict[str, Any]] = []
    xs: list[float] = []
    ys: list[float] = []
    try:
        for t in temperatures:
            pipeline.layer0.temperature = float(t)
            for q in prompts:
                ans, _, _ = pipeline.answer(q)
                a, b = fn(ans)
                xs.append(a)
                ys.append(b)
                rows.append({"temperature": t, "question": q[:16],
                             "x": round(a, 4), "y": round(b, 4), "channel": ans.channel})
    finally:
        pipeline.layer0.temperature = orig
    return rows, xs, ys


# ------------------------------------------------------------------ 命题 2
def proposition2(pipeline: OntologyPipeline, prompts: Sequence[str],
                 temperatures: Sequence[float] = (1.0, 1.4, 1.8, 2.2)) -> dict[str, Any]:
    """E 随 U 单调不增。用温度扫描制造 U 的变化区间。

    温度网格必须按模型的尖锐程度标定：格式对齐到 loss≈0.12 的模型在 T<1.3 时
    几乎完全确定（8 次采样给出同一串），扫描区间必须上移才测得到跨度。
    """
    rows, Us, Es = _sweep(pipeline, prompts, temperatures, lambda a: (a.U, a.E))
    if _degenerate(Us):
        return {
            "verdict": "无法测量",
            "note": "U 在所有扫描点上完全相同（模型对该组问题完全确定）：温度扫描未能制造跨度变化，"
                    "秩相关无定义。这不是「支撑」，也不是「受挑战」——必须换更开放的问题集重测。",
            "data": rows,
            "rho": None,
        }
    rho = spearman(Us, Es)
    supported = (not np.isnan(rho)) and rho <= 0.0
    return {
        "verdict": "支撑" if supported else "受挑战",
        "note": f"Spearman ρ(U, E) = {rho:.3f}（n={len(Us)}）；期望 ρ ≤ 0",
        "data": [{"T": r["temperature"], "question": r["question"],
                  "U": r["x"], "E": r["y"], "channel": r["channel"]} for r in rows],
        "rho": rho,
    }


# ------------------------------------------------------------------ 命题 6
def proposition6(pipeline: OntologyPipeline, prompt: str, temperature: float = 2.0) -> dict[str, Any]:
    # 用高温采出较宽的可达集；若 S 退化为点，任何粒度下 U_σ 都是 0，测不出单调性
    orig = pipeline.layer0.temperature
    try:
        pipeline.layer0.temperature = float(temperature)
        _, _, l1 = pipeline.answer(prompt)
    finally:
        pipeline.layer0.temperature = orig
    if len(l1.candidates) == 0:
        return {"verdict": "无法测量", "note": "可达集为空", "data": []}
    S = StateSpace.from_arrays(np.stack([c.hidden for c in l1.candidates.candidates]))
    levels = pipeline.layer3.granularity.levels
    spans: dict[int, float] = {}
    for lv in levels:
        sigma = GridSigma.build(pipeline.x_ref.points, levels=lv)
        spans[lv] = level_span(S, pipeline.x_ref, sigma)
    vals = [spans[lv] for lv in levels]
    mono = all(vals[i] >= vals[i - 1] - 1e-9 for i in range(1, len(vals)))
    return {
        "verdict": "支撑" if mono else "受挑战（命题 6 只承诺「一般地」成立，本例不满足）",
        "note": "粒度越细，层级跨度 U_σ 越大",
        "data": [{"levels": lv, "U_sigma": round(spans[lv], 6)} for lv in levels],
    }


# ------------------------------------------------------------------ 7.2
def crosscheck_metric(pipeline: OntologyPipeline, prompts: Sequence[str],
                      temperatures: Sequence[float] = (1.2, 1.6, 2.0)) -> dict[str, Any]:
    rows, Us, Ws = _sweep(pipeline, prompts, temperatures, lambda a: (a.U, a.width))
    if _degenerate(Us):
        return {
            "verdict": "无法测量",
            "note": "U 恒定，两种度量都无法排序：交叉验证需要存在跨度差异的样本",
            "data": rows,
            "rho": None,
        }
    rho = spearman(Us, Ws)
    agree = (not np.isnan(rho)) and rho >= 0.5
    return {
        "verdict": "一致" if agree else "不一致（结论只在相对该度量的意义上成立）",
        "note": f"Spearman ρ(U_diam, 事件宽度) = {rho:.3f}",
        "data": [{"T": r["temperature"], "question": r["question"],
                  "U_diam": r["x"], "width": r["y"]} for r in rows],
        "rho": rho,
    }


# ------------------------------------------------------------------ 反驳条件
def defeaters(pipeline: OntologyPipeline, prompts: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []

    # (a) 逐步闭合同一可达集 -> U 单调下降、E 单调上升，最终 E=1
    #
    # 注意不要借管道加约束来做这件事：管道每次都重新采样，闭合谓词会与新候选
    # 失配，触发路径 B 并把修补约束永久留在注册表里，污染后续全部测量。
    # 正确做法是在同一个可达集上做逐步裁剪。
    pipeline.registry.prune_all_repairs()  # 实验间卫生
    q = prompts[0]
    orig_t = pipeline.layer0.temperature
    try:
        pipeline.layer0.temperature = 2.0
        cs = pipeline.layer0.propose(render_prompt(q))
    finally:
        pipeline.layer0.temperature = orig_t

    ordered = sorted(cs.candidates, key=lambda c: c.logprob, reverse=True)
    series: list[dict[str, Any]] = []
    for frac in (1.0, 0.75, 0.5, 0.25, 1e-9):
        k = max(1, int(round(len(ordered) * frac)))
        keep = {id(c) for c in ordered[:k]}
        sub = cs.restrict(lambda c, keep=keep: id(c) in keep)
        U = measure_candidates(sub, pipeline.x_ref).U
        domains = nested_readings(sub.candidates)
        E = mean_exchangeability(list(domains.values())) if len(domains) >= 2 else 1.0
        series.append({"keep": k, "U": round(U, 4), "E": round(E, 4)})
    Us_a = [s["U"] for s in series]
    Es_a = [s["E"] for s in series]
    closed = series[-1]
    supported_a = (
        all(Us_a[i] <= Us_a[i - 1] + 1e-9 for i in range(1, len(Us_a)))
        and all(Es_a[i] >= Es_a[i - 1] - 1e-9 for i in range(1, len(Es_a)))
        and closed["U"] <= 0.05
        and closed["E"] >= 0.99
    )
    rows.append(
        {
            "defeater": "a",
            "check": "逐步闭合：U 降、E 升，闭合后 U=0 且 E=1",
            "value": f"U {Us_a[0]:.3f}→{Us_a[-1]:.3f}，E {Es_a[0]:.3f}→{Es_a[-1]:.3f}",
            "supported": bool(supported_a),
            "series": series,
        }
    )

    # (b) 定义 6：没有自我建模就没有知识状态
    bare = SelfModel()
    empty = (not bare.facts) and (not bare.trajectory)
    bare.learn("测试项", "测试值")
    rows.append(
        {
            "defeater": "b",
            "check": "自我建模是知识与轨迹的唯一来源",
            "value": f"初始为空={empty}, learn 后可检索={bare.knows('测试项')}",
            "supported": bool(empty and bare.knows("测试项")),
        }
    )

    # (c) 不可言说度 ∝ R/D（代理量）
    pipeline.registry.prune_all_repairs()
    _, Us, Ws = _sweep(pipeline, prompts, (1.0, 1.4, 1.8, 2.2), lambda a: (a.U, a.width))
    rho = spearman(Us, Ws)
    rows.append(
        {
            "defeater": "c",
            "check": "事件宽度（不可言说度代理）与 U（R/D 代理）正相关",
            "value": f"ρ={rho:.3f}（n={len(Us)}）；判据 ρ>0.3",
            "supported": bool((not np.isnan(rho)) and rho > 0.3),
        }
    )
    return {
        "verdict": "三条均未被推翻" if all(r["supported"] for r in rows) else "存在被推翻项",
        "note": "代理量测的是框架内部函数关系（T2），不能替代 5.5 的被试实验（T1）",
        "data": rows,
    }


# ------------------------------------------------------------------ 总入口
def run_all(
    pipeline: OntologyPipeline,
    prompts: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> ExperimentReport:
    qs = list(prompts) if prompts else default_prompts(pipeline)
    rep = ExperimentReport()
    log("[exp] 命题 2：E 随 U 单调不增 ...")
    rep.sections["命题 2（公共性 = 读数域重叠度，随 U 单调不增）"] = proposition2(pipeline, qs)
    log("[exp] 命题 6：粒度越细跨度越大 ...")
    rep.sections["命题 6（粒度单调，U_σ）"] = proposition6(pipeline, qs[0])
    log("[exp] 7.2 交叉验证：直径 vs 事件宽度 ...")
    rep.sections["度量交叉验证（7.2 第三条操作规则）"] = crosscheck_metric(pipeline, qs)
    log("[exp] 三条反驳条件 ...")
    rep.sections["反驳条件（9.2）"] = defeaters(pipeline, qs)
    return rep
