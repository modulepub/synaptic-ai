"""层 2　双极分化层（B/R 分流）。

计算两个全局状态量：跨度 U 与可交换性 E，不直接做输出决策。

* **B 通路**：U 足够低 -> 压缩凸集逼近单点，输出高 E 公共结果；
* **R 通路**：U 维持较高 -> 保留多种兼容可能性，作为内部子系统素材，不强行收敛为单点。

这是传统架构完全缺失的维度：允许系统一部分停留在高 U 的 R 状态。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from ..ontology.credal import CredalSet
from ..ontology.exchange import exchangeability_matrix, mean_exchangeability
from ..ontology.span import SpanResult, measure_candidates
from ..ontology.state_space import StateSpace
from ..ontology.types import CandidateSet


@dataclass
class PolarityResult:
    span: SpanResult
    credal: CredalSet
    width: float
    exchangeability: np.ndarray
    E: float
    observers: dict[str, list[str]]
    channel: str                       # "B" | "R" | "mixed"
    public_text: str
    public_logprob: float
    alternatives: list[str] = field(default_factory=list)

    @property
    def U(self) -> float:
        return self.span.U

    @property
    def mu(self) -> float:
        return self.span.mu

    @property
    def canonical(self) -> bool:
        """凸集是否已收缩为单点（物质极端点条件）。"""
        return self.credal.is_singleton()

    def as_dict(self) -> dict[str, object]:
        return {
            "U": round(self.U, 6),
            "mu": round(self.mu, 6),
            "E": round(self.E, 6),
            "width": round(self.width, 6),
            "channel": self.channel,
            "credal_vertices": self.credal.n_vertices,
            "singleton": self.canonical,
            "observers": self.observers,
        }


class PolarityLayer:
    def __init__(self, x_ref: StateSpace, tau_b: float = 0.35, tau_r: float = 0.60,
                 top_events: int = 8) -> None:
        self.x_ref = x_ref
        self.tau_b = tau_b
        self.tau_r = tau_r
        self.top_events = top_events

    # ------------------------------------------------------------ 主入口
    def evaluate(
        self,
        cs: CandidateSet,
        observers: Mapping[str, Sequence[str]] | None = None,
    ) -> PolarityResult:
        span = measure_candidates(cs, self.x_ref, top_events=self.top_events)

        credal = CredalSet(cs.distributions())
        width = credal.sup_width(self.top_events) if credal.n_vertices else 0.0

        obs = {k: list(v) for k, v in (observers or {}).items()}
        if len(obs) >= 2:
            domains = [set(v) for v in obs.values()]
            emat = exchangeability_matrix(domains)
            E = mean_exchangeability(domains)
        else:
            emat = np.ones((1, 1))
            E = 1.0

        channel = "B" if span.U <= self.tau_b else ("R" if span.U >= self.tau_r else "mixed")
        top = cs.top(3)
        public = top[0] if top else None
        alts = [c.text for c in top[1:]] if channel != "B" else []
        return PolarityResult(
            span=span,
            credal=credal,
            width=width,
            exchangeability=emat,
            E=E,
            observers=obs,
            channel=channel,
            public_text=public.text if public else "",
            public_logprob=public.logprob if public else float("-inf"),
            alternatives=alts,
        )
