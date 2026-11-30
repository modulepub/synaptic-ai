"""本体层与可计算层。

对应关系（原文 -> 代码）：

=====================  ==============================================
Ω  显现域               :class:`uont.ontology.domain.ManifestDomain`
C  约束                 :class:`uont.ontology.constraint.ConstraintRegistry`
X / S 状态空间/可达集    :class:`uont.ontology.state_space.StateSpace`
d  度量 / diam          :func:`uont.ontology.state_space.diameter`
U  跨度 / μ 物质化       :mod:`uont.ontology.span`
P(S) 概率测度凸集        :class:`uont.ontology.credal.CredalSet`
E_ij 可交换性            :mod:`uont.ontology.exchange`
σ  粗粒化 / U_σ          :class:`uont.ontology.state_space.GridSigma`
=====================  ==============================================
"""

from .credal import CredalSet
from .constraint import (
    Constraint,
    ConstraintKind,
    ConstraintRegistry,
    FilterOutcome,
    Resolution,
    ViolationLog,
    forbid_constraint,
    keyword_constraint,
    learned_fact_constraint,
    length_constraint,
)
from .domain import Composition, CompositionGraph, Layer, ManifestDomain
from .exchange import exchangeability_matrix, jaccard, mean_exchangeability, spearman
from .span import SpanResult, materialization, measure_span, span_from_diameters
from .state_space import GridSigma, StateSpace, diameter, level_span, pairwise_distances
from .types import Candidate, CandidateSet

__all__ = [
    "ManifestDomain",
    "Composition",
    "CompositionGraph",
    "Layer",
    "Candidate",
    "CandidateSet",
    "StateSpace",
    "GridSigma",
    "diameter",
    "level_span",
    "pairwise_distances",
    "SpanResult",
    "measure_span",
    "span_from_diameters",
    "materialization",
    "CredalSet",
    "Constraint",
    "ConstraintKind",
    "ConstraintRegistry",
    "FilterOutcome",
    "Resolution",
    "ViolationLog",
    "keyword_constraint",
    "forbid_constraint",
    "length_constraint",
    "learned_fact_constraint",
    "jaccard",
    "exchangeability_matrix",
    "mean_exchangeability",
    "spearman",
]
