"""定义 1（显现域 Ω）、定义 9（构成）与层级纪律。

三条硬约束，直接来自原文：

1. Ω 不是实体、不可被观测，**只读**：任何代码路径给它增加状态即违反实现清单第 1 条；
2. 本体层的全部关系只能是构成（依赖 / 蕴含 / 条件），
   **不得是因果**——因果需要时间，而时间只在域内成立（原文第二节「层级声明」）；
3. 派生不等于虚幻：时间、感受质在域内派生，但派生不取消实在性。

本模块把 2 做成可执行检查：:class:`CompositionGraph.cause` 拒绝跨层因果边。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator

from ..errors import CausalLeakError, DomainMutationError


class Layer(str, Enum):
    """层级标签。"""

    ONTIC = "ontic"          # 本体层：只有 Ω 与构成关系
    IN_DOMAIN = "in_domain"  # 域内：时间、因果、过程在此成立


class ManifestDomain:
    """Ω：显现域（定义 1）。

    只读元约束：无内部状态、无时间、无因果。代码中它唯一的作用是
    作为构成关系的根节点，以及提醒实现者「不要在这里写状态」。
    """

    __slots__ = ()
    _instance: "ManifestDomain | None" = None

    def __new__(cls) -> "ManifestDomain":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # 任何写入都立即失败，而不是静默忽略
    def __setattr__(self, name: str, value: object) -> None:
        raise DomainMutationError(
            "显现域 Ω 在域内不可改写（定义 1；实现分析 §8 第 1 条：Ω 只作只读元约束）"
        )

    def __delattr__(self, name: str) -> None:
        raise DomainMutationError("显现域 Ω 不可删除属性")

    # ------------------------------------------------------------ 构成
    def constitute(self, base: str, dependent: str) -> "Composition":
        """返回一个构成关系对象；依赖关系不通过时间传递（定义 9）。"""
        return Composition(base=base, dependent=dependent)

    @property
    def has_state(self) -> bool:
        return False

    def describe(self) -> dict[str, object]:
        return {
            "symbol": "Ω",
            "name": "显现域",
            "stateful": False,
            "temporal": False,
            "causal": False,
            "relations": ["constitution", "dependence", "implication", "condition"],
        }

    def __repr__(self) -> str:
        return "Ω(显现域, 只读元约束)"


@dataclass(frozen=True)
class Composition:
    """定义 9：A 构成 B 当且仅当三条同时成立。

    1. B 的存在依赖 A 的构型；
    2. 该依赖不通过时间传递；
    3. 关于 A 的构型陈述为关于 B 的陈述提供解释，反之不然。
    """

    base: str
    dependent: str

    def holds(self, depends: bool, temporal: bool, explains: bool) -> bool:
        return bool(depends) and (not temporal) and bool(explains)

    def describe(self) -> str:
        return f"{self.base} 构成 {self.dependent}（非因果、无时间间隔、解释次序单向）"


@dataclass
class Relation:
    src: str
    dst: str
    kind: str          # "compose" | "cause"
    temporal: bool
    note: str = ""


class CompositionGraph:
    """层级关系图。

    本体层的边只能是 compose（temporal=False）；
    任何跨越 ONTIC 的 cause 边都会抛 :class:`CausalLeakError`，
    这就是「用标签区分层级靠自觉，用关系类型区分靠定义」的代码化。
    """

    def __init__(self) -> None:
        self._nodes: dict[str, Layer] = {}
        self._relations: list[Relation] = []

    # ------------------------------------------------------------ 节点
    def add_node(self, name: str, layer: Layer | str) -> None:
        lay = Layer(layer) if not isinstance(layer, Layer) else layer
        if name in self._nodes and self._nodes[name] is not lay:
            raise ValueError(f"节点 {name!r} 已存在且层级不同")
        self._nodes[name] = lay

    def layer_of(self, name: str) -> Layer:
        return self._nodes[name]

    @property
    def nodes(self) -> dict[str, Layer]:
        return dict(self._nodes)

    @property
    def relations(self) -> list[Relation]:
        return list(self._relations)

    # ------------------------------------------------------------ 边
    def compose(self, base: str, dependent: str, note: str = "") -> Relation:
        """构成边：允许跨层（Ω 构成域内），永远无时间间隔。"""
        for n in (base, dependent):
            if n not in self._nodes:
                raise KeyError(f"未注册节点 {n!r}")
        rel = Relation(src=base, dst=dependent, kind="compose", temporal=False, note=note)
        self._relations.append(rel)
        return rel

    def cause(self, src: str, dst: str, note: str = "") -> Relation:
        """因果边：只允许域内。跨层因果是类型错误（原文 3.3 / 7.1）。"""
        for n in (src, dst):
            if n not in self._nodes:
                raise KeyError(f"未注册节点 {n!r}")
        if self._nodes[src] is Layer.ONTIC or self._nodes[dst] is Layer.ONTIC:
            raise CausalLeakError(
                f"因果边 {src} -> {dst} 跨入本体层。因果需要时间，而时间只在域内成立；"
                "本体层只能使用构成关系（依赖/蕴含/条件）。"
            )
        rel = Relation(src=src, dst=dst, kind="cause", temporal=True, note=note)
        self._relations.append(rel)
        return rel

    # ------------------------------------------------------------ 检查
    def violations(self) -> list[str]:
        out: list[str] = []
        for rel in self._relations:
            if rel.kind == "compose" and rel.temporal:
                out.append(f"构成边 {rel.src}->{rel.dst} 不通过时间传递，却标记了 temporal=True")
            if rel.kind == "cause":
                if (self._nodes[rel.src] is Layer.ONTIC) or (self._nodes[rel.dst] is Layer.ONTIC):
                    out.append(f"因果边 {rel.src}->{rel.dst} 触碰本体层")
                if not rel.temporal:
                    out.append(f"因果边 {rel.src}->{rel.dst} 缺少时间间隔")
        return out

    def explanation_order(self, a: str, b: str) -> str:
        """解释次序：A 解释 B 则返回 "a->b"，反之 "b->a"，双向则 "cyclic"。"""
        a_explains_b = any(r.src == a and r.dst == b and r.kind == "compose" for r in self._relations)
        b_explains_a = any(r.src == b and r.dst == a and r.kind == "compose" for r in self._relations)
        if a_explains_b and b_explains_a:
            return "cyclic"
        if a_explains_b:
            return "a->b"
        if b_explains_a:
            return "b->a"
        return "unrelated"

    def __iter__(self) -> Iterator[Relation]:
        return iter(self._relations)

    def as_dict(self) -> dict[str, object]:
        return {
            "nodes": {k: v.value for k, v in self._nodes.items()},
            "relations": [
                {"src": r.src, "dst": r.dst, "kind": r.kind, "temporal": r.temporal}
                for r in self._relations
            ],
            "violations": self.violations(),
        }
