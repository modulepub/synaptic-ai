"""不确定度监测器：决定「该不该去问别的 AI」。

触发条件全部来自原文的可计算量，不是拍脑袋的启发式：

* 跨度 U 高        -> 可达集未被约束闭合（命题 1 自由极）；
* 可交换性 E 低     -> 读数域不重叠，公共性缺失（命题 2）；
* <unk> 比例高      -> 输入落在状态空间之外，模型没有对应表征；
* 记忆命中低        -> 自身 B 状态里没有可复用的已闭合维度。

任一条件成立即视为缺口 -> 主动提问。这不是「能力不足」，而是框架的正面结果：
R 的定义就是未被闭合的剩余自由度，知道自己不知道是结构性的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class AskDecision:
    should_ask: bool
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {"should_ask": self.should_ask, "reasons": self.reasons, "score": round(self.score, 4)}


class UncertaintyMonitor:
    def __init__(
        self,
        span_threshold: float = 0.55,
        exchange_threshold: float = 0.35,
        unk_threshold: float = 0.02,
        memory_threshold: float = 0.25,
        consistency_threshold: float = 0.35,
        novelty_threshold: float = 2.0,
    ) -> None:
        self.span_threshold = span_threshold
        self.exchange_threshold = exchange_threshold
        self.unk_threshold = unk_threshold
        self.memory_threshold = memory_threshold
        self.consistency_threshold = consistency_threshold
        self.novelty_threshold = novelty_threshold

    def decide(
        self,
        U: float,
        E: float,
        unk_ratio: float,
        memory_score: float | None = None,
        channel: str = "mixed",
        n_candidates: int = 1,
        consistency: float | None = None,
        novelty_z: float | None = None,
    ) -> AskDecision:
        reasons: list[str] = []
        score = 0.0
        covered = memory_score is not None and memory_score >= self.memory_threshold
        if covered:
            # 已记住的问题：已闭合维度可复用，不再重复提问（避免无限问同一个问题）
            reasons.append(f"已完成闭合（记忆命中 {memory_score:.2f} ≥ {self.memory_threshold:.2f}）")
            score -= 1.0
        elif novelty_z is not None and novelty_z > self.novelty_threshold:
            reasons.append(
                f"输入惊异度 z={novelty_z:+.1f} > {self.novelty_threshold:.1f}"
                "（问题落在已闭合维度之外：不认识，先问）"
            )
            score += 1.5
        if U >= self.span_threshold:
            reasons.append(f"跨度 U={U:.3f} ≥ {self.span_threshold:.2f}（可达集未被约束闭合）")
            score += 1.0
        if n_candidates <= 1:
            reasons.append("候选凸集退化为单点且无内部证据兜底")
            score += 0.4
        if E < self.exchange_threshold:
            reasons.append(f"可交换性 E={E:.3f} < {self.exchange_threshold:.2f}（读数域不重叠）")
            score += 1.0
        if unk_ratio > self.unk_threshold:
            reasons.append(f"未知 token 占比 {unk_ratio:.3f} > {self.unk_threshold:.3f}（超出状态空间）")
            score += 1.0
        if memory_score is not None and not covered and memory_score < self.memory_threshold:
            reasons.append(
                f"知识覆盖 {memory_score:.3f} < {self.memory_threshold:.2f}"
                "（这条知识我从未闭合过：先问，再学）"
            )
            score += 1.0
        if channel == "R":
            reasons.append("层 2 判定为 R 通路（保留未闭合维度）")
            score += 0.5
        if consistency is not None and consistency < self.consistency_threshold:
            reasons.append(
                f"复述一致性 {consistency:.3f} < {self.consistency_threshold:.2f}"
                "（换问法后读数不一致：自信但不可复现，视为缺口）"
            )
            score += 1.0
        return AskDecision(should_ask=bool(reasons) and score >= 1.0, reasons=reasons, score=score)


def self_consistency(
    answer_fn: Callable[[str], str],
    question: str,
    n_variants: int = 2,
    min_chars: int = 2,
) -> dict[str, Any]:
    """复述一致性：换问法后答案是否指向同一读数域（推论 3 的可测形式）。

    这是补 U/E 的关键一招。U 低只说明可达集被闭合，不说明闭合到了正确的位置；
    一个「自信地错」的系统 U 可以很低。换问法则要求同一知识在多种语境下可复现，
    复现失败就说明这条约束并不真的客观。这正是 7.5 语用客观度的用法。
    """
    from .dialogue.format import char_overlap, paraphrases

    qs = [question] + paraphrases(question, n=n_variants)
    answers: list[str] = []
    for q in qs:
        try:
            answers.append(str(answer_fn(q) or ""))
        except Exception:
            answers.append("")
    usable = [a for a in answers if len(a) >= min_chars]
    if len(usable) < 2:
        return {"score": 0.0, "answers": answers, "note": "可比较答案过少，按缺口处理"}
    scores = [
        char_overlap(usable[i], usable[j])
        for i in range(len(usable))
        for j in range(i + 1, len(usable))
    ]
    score = float(sum(scores) / len(scores))
    return {"score": score, "answers": answers, "note": "字符集合平均 Jaccard 重叠"}
