"""突触场的读出：让「一定会有响应」与「结构约束」同时成立。

你说的三件事，落到工程上就是三个可测的量：

1. **一定会有响应**：任何上下文都返回一个分布。最粗一级是全域先验，
   绝不返回空。这解决了弃权带来的评测不公平——系统永远给答案，
   只是把不确定度 U 一起报出来。
2. **域内自发出现结构**：重复片段在细层计数，次数够了才收拢。
3. **结构约束趋于准确**：同一上下文的重复次数上升，这一层的权重 n/(n+K)
   随之变大，读出被它主导，准确率单调上升。

做法是把 σ（粗粒化）做成回退链：

    精确上下文 -> 后缀4 -> 后缀2 -> 字类签名 -> 全域先验

每一级是一张独立的计数表。读出时从粗到细逐级插值：粗层保证「一定有响应」，
细层保证「答得准」。某个上下文明明没见过，它的后缀或字类仍然见过，
于是结构把答案递过来——这就是「泛化」在没有神经网络时的最小实现。

每一级都带 key 与命中数，读出时一并返回，所以响应自带推导链（解释）。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable

K_SMOOTH = 2.0
LOCK_COUNT = 3
HARD_COUNT = 8


def char_class(ch: str) -> str:
    """字类签名。只保留类别，不保留具体字符，这才是「结构」而不是「字符串」。"""
    code = ord(ch)
    if 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF:
        return "H"
    if ch.isdigit():
        return "D"
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
        return "L"
    if ch.isspace():
        return "S"
    if code < 128:
        return "P"
    return "O"


def class_signature(context: str, width: int = 4) -> str:
    return "".join(char_class(c) for c in context[-width:])


@dataclass(frozen=True)
class LevelSpec:
    name: str
    key_of: Callable[[str], str]
    note: str = ""


LEVELS: tuple[LevelSpec, ...] = (
    LevelSpec("exact", lambda ctx: ctx, "精确上下文：只记这一句，最准、也最不泛化"),
    LevelSpec("suffix4", lambda ctx: ctx[-4:], "四字后缀：结构的第一层抽象"),
    LevelSpec("suffix2", lambda ctx: ctx[-2:], "两字后缀：更粗的结构"),
    LevelSpec("class", lambda ctx: class_signature(ctx), "字类签名：只见类别不见字"),
    LevelSpec("prior", lambda ctx: "*", "全域先验：本体层的兜底，保证一定有响应"),
)


@dataclass(frozen=True)
class Drive:
    """渴望知识：每条结构自己的可塑性，默认初始就有。

    r（刚性）是这条结构"多不肯改"的程度：
      r 低 = 愿意被输入约束，泛化优先；
      r 高 = 已经收拢，记忆优先。

    三条规则，对应你说的三句话：
      默认初始 r0 低   -> 天生对输入高度信任，愿意吸收；
      得到肯定         -> r += alpha*(1-r)，结构增强；
      错误过多（混沌） -> r -= beta*r，次数够了就清权重，结构被更改。

    为什么这件事有意义：Transformer 只有一个全局学习率，所有参数同步老化。
    这里每条结构各自持有 r，见过一次的和见过一万次的可以有不同的可塑性。
    """

    r0: float = 0.2
    # 非对称可塑性：错了立刻放松，对了**不收紧**。
    # 实测「肯定就增强刚性」在快速漂移下把成绩从 0.798 拉到 0.616——
    # 它让结构在环境变化时更僵、恢复更慢，而稳态下没有任何收益。
    alpha: float = 0.0
    beta: float = 0.35
    chaos: float = 0.5
    window: int = 5
    floor: float = 0.05

    def init(self) -> float:
        return self.r0

    def on_confirm(self, r: float) -> float:
        # 单次肯定不足以加固：只有 corroborated() 才允许收紧
        if self.alpha <= 0.0:
            return r
        return min(1.0, r + self.alpha * (1.0 - r))

    def corroborated(self, r: float, sources: int) -> float:
        """多来源共同确认才允许收紧——这是「肯定」唯一被允许生效的场合。"""
        if sources < 2:
            return r
        return min(1.0, r + max(self.alpha, 0.1) * (1.0 - r))

    def on_error(self, r: float, recent_errors: float) -> float:
        r = max(0.0, r - self.beta * r)
        if recent_errors >= self.chaos:
            r = max(self.floor, r * 0.5)
        return r

    def replace(self, recent_errors: float) -> bool:
        """混沌持续到门限：结构被更改，而不是继续微调。"""
        return recent_errors >= self.chaos


@dataclass(frozen=True)
class LevelRead:
    name: str
    key: str
    hits: int
    weight: float
    top: str


@dataclass(frozen=True)
class GradedRead:
    word: str | None
    probabilities: dict[str, float]
    freedom: float
    state: str
    levels: tuple[LevelRead, ...] = ()

    def trace(self) -> str:
        if not self.levels:
            return "∅"
        parts = [f"{lv.name}({lv.key}:{lv.hits})={lv.weight:.2f}" for lv in self.levels]
        return " → ".join(parts)


@dataclass
class GradedField:
    """多级计数 + 从粗到细插值。每一级独立收拢，互不干扰。"""

    k_smooth: float = K_SMOOTH
    lock_count: int = LOCK_COUNT
    hard_count: int = HARD_COUNT
    hard_min_sources: int = 2
    hard_trust: float = 0.9
    drive: Drive = field(default_factory=Drive)
    fixed_rigidity: float | None = None
    reliability_decay: float = 0.05
    levels: dict[str, dict[str, Counter]] = field(default_factory=dict)
    totals: dict[str, Counter] = field(default_factory=dict)
    evidence: dict[str, dict[str, dict]] = field(default_factory=dict)
    rigidity: dict[str, float] = field(default_factory=dict)
    outcomes: dict[str, list[int]] = field(default_factory=dict)
    reliability: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for spec in LEVELS:
            self.levels.setdefault(spec.name, {})
            self.totals.setdefault(spec.name, Counter())
            self.evidence.setdefault(spec.name, {})

    # ------------------------------------------------------------ 写入
    def fit(self, context: str, word: str, times: int = 1,
            trust: float = 1.0, source: str = "T2") -> None:
        """写入。trust 是这次输入的信任度，source 是证据来源。

        「懵懂时期天生高度信任输入」在实现上就是 trust 高、来源单一。
        信任本身不错——错在把它直接换成**不可悔**。所以信任只影响证据重量，
        能否硬化由来源数把关：单一来源写完 8 次也只算软结构，还能改。
        """
        for spec in LEVELS:
            key = spec.key_of(context)
            bag = self.levels[spec.name].setdefault(key, Counter())
            bag[word] += times
            self.totals[spec.name][key] += times
            ev = self.evidence[spec.name].setdefault(
                key, {"weighted": 0.0, "sources": set(), "trust": 0.0}
            )
            ev["weighted"] += times * float(trust)
            ev["sources"].add(source)
            ev["trust"] = max(ev["trust"], float(trust))

    def fit_pairs(self, pairs: Iterable[tuple[str, str]], times: int = 1) -> int:
        n = 0
        for context, word in pairs:
            self.fit(context, word, times)
            n += 1
        return n

    # ------------------------------------------------------------ 渴望知识
    def rigidity_of(self, context: str) -> float:
        if self.fixed_rigidity is not None:
            return self.fixed_rigidity
        return self.rigidity.get(context, self.drive.init())

    def reliability_of(self, level: str) -> float:
        return self.reliability.get(level, 1.0)

    def _recent_error_rate(self, context: str) -> float:
        hist = self.outcomes.get(context, [])[-self.drive.window :]
        if not hist:
            return 0.0
        return 1.0 - sum(hist) / len(hist)

    def confirm(self, context: str) -> float:
        """得到肯定：结构增强，更不肯改。"""
        r = self.drive.on_confirm(self.rigidity_of(context))
        self.rigidity[context] = r
        return r

    def _decay(self, context: str, label: str | None, r: float) -> None:
        """局部消退：把错的那个读数按刚性打折。刚性越高，越不肯放手。

        这是「错误过多 -> 自由度加大」的局部版本：不去改别人的结构，
        只让这条上下文里错的那一条计数变轻。
        """
        if not label:
            return
        bag = self.levels["exact"].get(context)
        if not bag or label not in bag:
            return
        kept = int(bag[label] * max(0.0, min(1.0, r)))
        if kept <= 0:
            bag.pop(label, None)
        else:
            bag[label] = kept
        self.totals["exact"][context] = sum(bag.values()) or 1

    def _update_reliability(self, used: tuple[LevelRead, ...], truth: str) -> None:
        """每层一个可靠度，按这一层**自己的判断**对不对来调。

        用混合后的对错会连坐：细层对了，粗层也一起加薪。用各层自己的 top
        才是可分离的信号——某层系统性过时，就在这一层整体降权。
        """
        d = max(1e-3, min(0.9, self.reliability_decay))
        for lv in used:
            cur = self.reliability.setdefault(lv.name, 1.0)
            cur = cur * (1.0 - d) + d * (1.0 if lv.top == truth else 0.0)
            self.reliability[lv.name] = max(0.05, cur)

    def punish(self, context: str) -> tuple[float, bool]:
        """错误：先局部消退，再放松刚性；混沌够了就更改结构。"""
        self.outcomes.setdefault(context, []).append(0)
        rate = self._recent_error_rate(context)
        r = self.drive.on_error(self.rigidity_of(context), rate)
        replaced = False
        # 只有「本来有结构」才谈得上被更改；第一次遇到的上下文不算改写
        has_structure = self.totals["exact"].get(context, 0) >= self.lock_count
        if has_structure and self.drive.replace(rate) and r <= self.drive.floor * 4:
            self._rewrite_structure(context)
            r = self.drive.init()
            replaced = True
        self.rigidity[context] = r
        return r, replaced

    def _rewrite_structure(self, context: str) -> None:
        """结构被更改：清掉这一条的计数，让它重新被输入约束。"""
        for spec in LEVELS:
            key = spec.key_of(context)
            if spec.name == "exact":
                self.levels[spec.name].pop(key, None)
                self.totals[spec.name].pop(key, None)
                self.evidence[spec.name].pop(key, None)
        self.outcomes[context] = []

    def observe(self, context: str, truth: str, trust: float = 1.0,
                source: str = "T1") -> str:
        """一次在线反馈：读一次 -> 对就增强、错就消退并放松 -> 写入真值。"""
        read = self.read(context)
        ok = read.word == truth
        result = "confirm" if ok else "punish"
        if ok:
            if self.fixed_rigidity is None:
                self.confirm(context)
        else:
            # 刚性钉死时仍然走消退与改写，只是 r 不随反馈变化——
            # 否则「固定刚性」等于把整套机制关掉，两种配置会退化成同一个。
            self._decay(context, read.word, self.rigidity_of(context))
            _, replaced = self.punish(context)
            if replaced:
                result = "rewrite"
        self._update_reliability(read.levels, truth)
        self.fit(context, truth, times=1, trust=trust, source=source)
        return result

    # ------------------------------------------------------------ 硬化门槛
    def _hard_ready(self, context: str) -> bool:
        ev = self.evidence["exact"].get(context)
        if not ev:
            return False
        return (
            ev["weighted"] >= self.hard_count
            and len(ev["sources"]) >= self.hard_min_sources
            and ev["trust"] >= self.hard_trust
        )

    def is_hard(self, context: str) -> bool:
        if not self._hard_ready(context):
            return False
        dist, _ = self._dist("exact", context)
        return bool(dist) and max(dist.values()) >= 0.999

    def revise(self, context: str, word: str, source: str = "T1") -> str:
        """改口。硬结构拒绝改；软结构允许重写。

        这是「信任」与「不可悔」之间的那道闸：早期被高度信任的错误，
        只有在来源数不足时才是可改的——这正是最小化早期固化代价的办法。
        """
        if context not in self.levels["exact"]:
            return "empty"
        if self.is_hard(context):
            return "rejected"
        bag = self.levels["exact"][context]
        total = sum(bag.values()) or 1
        bag.clear()
        bag[word] = total
        self.totals["exact"][context] = total
        ev = self.evidence["exact"].setdefault(
            context, {"weighted": 0.0, "sources": set(), "trust": 0.0}
        )
        ev["sources"].add(source)
        return "rewritten"

    # ------------------------------------------------------------ 读出
    def _dist(self, level: str, key: str) -> tuple[dict[str, float], int]:
        bag = self.levels[level].get(key)
        if not bag:
            return {}, 0
        total = sum(bag.values())
        if total <= 0:
            return {}, 0
        return {w: c / total for w, c in bag.items()}, total

    def read(self, context: str, write_back: bool = False) -> GradedRead:
        """从粗到细逐级插值。粗层先铺底，细层再覆盖。"""
        probs: dict[str, float] = {}
        used: list[LevelRead] = []
        for spec in reversed(LEVELS):  # prior -> class -> suffix2 -> suffix4 -> exact
            key = spec.key_of(context)
            dist, hits = self._dist(spec.name, key)
            if not dist:
                continue
            # 权重 = 证据量 × 该层最近的可靠性。
            # 刚性不参与读出：刚性管的是「写入时旧计数消得多快」，
            # 否则低刚性的结构永远记不住东西（那正是上一版的自相矛盾）。
            weight = hits / (hits + self.k_smooth) * self.reliability_of(spec.name)
            if not probs:
                probs = dict(dist)
            else:
                merged: dict[str, float] = {}
                for word, p in probs.items():
                    merged[word] = merged.get(word, 0.0) + (1.0 - weight) * p
                for word, p in dist.items():
                    merged[word] = merged.get(word, 0.0) + weight * p
                probs = merged
            top = max(dist.items(), key=lambda kv: kv[1])[0]
            used.append(LevelRead(spec.name, key, hits, weight, top))

        if not probs:
            return GradedRead(None, {}, 1.0, "empty", ())

        total = sum(probs.values())
        probs = {w: p / total for w, p in probs.items()}
        winner, top_p = max(probs.items(), key=lambda kv: kv[1])
        freedom = float(1.0 - top_p)

        exact_hits = self.totals["exact"].get(context, 0)
        if exact_hits >= self.hard_count and top_p >= 0.999 and self._hard_ready(context):
            state = "hard"
        elif exact_hits >= self.lock_count and top_p > 0.5:
            state = "collapsed"
        elif len(used) == 1 and used[0].name == "prior":
            state = "prior"
        else:
            state = "open"

        if write_back and state in ("collapsed", "hard"):
            self.fit(context, winner, 1)
            probs = self._dist("exact", context)[0] or probs
            probs = {w: p / sum(probs.values()) for w, p in probs.items()}
            top_p = max(probs.values())
            freedom = float(1.0 - top_p)

        return GradedRead(winner, probs, freedom, state, tuple(reversed(used)))

    # ------------------------------------------------------------ 诊断
    def freedom(self, context: str) -> float:
        return self.read(context).freedom

    def coverage(self, contexts: Iterable[str]) -> float:
        """有响应的比例。设计上是 1.0；只有完全没训练过才可能低于 1。"""
        items = list(contexts)
        if not items:
            return 1.0
        hit = sum(1 for ctx in items if self.read(ctx).word is not None)
        return hit / len(items)

    def stats(self) -> dict[str, object]:
        hard = sum(1 for ctx in self.levels["exact"] if self.is_hard(ctx))
        rigid = list(self.rigidity.values())
        return {
            "levels": {name: len(bags) for name, bags in self.levels.items()},
            "keys_total": {name: len(c) for name, c in self.totals.items()},
            "hard_keys": hard,
            "rigidity_mean": (
                self.fixed_rigidity
                if self.fixed_rigidity is not None
                else (round(sum(rigid) / len(rigid), 4) if rigid else self.drive.init())
            ),
            "reliability": {k: round(v, 3) for k, v in self.reliability.items()},
        }
