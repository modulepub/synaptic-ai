"""显现域进程：结构沿突触把拉力传到结构。

不改 ontology 包。这里没有注意力，也没有下一个词预测头。
"""

from .field import PositionRead, ScaleRow, SynapseField, scale_report

__all__ = ["PositionRead", "ScaleRow", "SynapseField", "scale_report"]
