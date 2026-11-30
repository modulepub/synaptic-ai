"""四层域内架构（实现分析 §2）。

层 0 原始可达集层   :mod:`uont.layers.layer0_candidates`
层 1 约束组态层 C    :mod:`uont.layers.layer1_constraints`
层 2 双极分化层      :mod:`uont.layers.layer2_polarity`
层 3 粗粒化 + 自建模  :mod:`uont.layers.layer3_selfmodel`
装配                  :mod:`uont.layers.pipeline`
"""

from .layer0_candidates import CandidateGenerator
from .layer1_constraints import ConstraintLayer, Layer1Result
from .layer2_polarity import PolarityLayer, PolarityResult
from .layer3_selfmodel import GranularityController, Layer3, SelfModel
from .pipeline import Answer, OntologyPipeline

__all__ = [
    "CandidateGenerator",
    "ConstraintLayer",
    "Layer1Result",
    "PolarityLayer",
    "PolarityResult",
    "GranularityController",
    "Layer3",
    "SelfModel",
    "Answer",
    "OntologyPipeline",
]
