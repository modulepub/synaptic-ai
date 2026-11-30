"""结构之间的传导。

权重 w(a, b) 是正整数，记下 a 与 b 一起显现的次数。边不存在，就是这条搭配还没有建过。
一次显现先定激活集，再把已有入边加总成拉力 π。领先边际只有一套：

    ρ = π(1) / (π(1) + C)

有次席时 C 是次席的拉力；只有一个目标时 C 是残余牵制，至少为在场牵制 λ。
θ = 2/3 表示领先者至少是这份竞争质量的两倍。ρ 在决定交不交出之前算完。
达不到 θ，或没有任何边因而不设 ρ，都不把答案交给提问者。

记不记录和认不认可是两件事。正向训练把边标成正向。实验模型在沟通里也写回，
写回只是记住。大模型的沟通不写。休息时不再写入新的沟通，并把高熵目标的非正向入边乘上衰减系数；
正向边不动，于是相对上升。读法一致率 E 只在事后诊断，不参与读出。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction


def _reaches(leader: int, compete: int, theta: Fraction) -> bool:
    if leader <= 0 or compete < 0:
        return False
    return leader * theta.denominator >= (leader + compete) * theta.numerator


@dataclass(frozen=True)
class PositionRead:
    context: str
    state: str
    word: str | None
    probabilities: dict[str, float]
    freedom: float | None
    wrote_back: bool
    rho: float | None = None
    given: bool = False

    def show(self) -> str:
        if self.given and self.word:
            return self.word
        if not self.probabilities:
            return "∅"
        parts = ",".join(f"{w}:{p:.2f}" for w, p in sorted(self.probabilities.items()))
        return "{" + parts + "}"


@dataclass(frozen=True)
class ScaleRow:
    couplings: int
    repeats: int
    stable_exact: float
    open_kept: float
    unseen_empty: float
    synapses: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "couplings": self.couplings,
            "repeats": self.repeats,
            "stable_exact": round(self.stable_exact, 4),
            "open_kept": round(self.open_kept, 4),
            "unseen_empty": round(self.unseen_empty, 4),
            "synapses": self.synapses,
        }


@dataclass
class SynapseField:
    """局部突触。认可只看 ρ 是否达到 θ，不看自由度有没有落到 0。"""

    theta: Fraction = Fraction(2, 3)
    lam: int = 1
    structure_n: int = 3
    decay: Fraction = Fraction(1, 2)
    mode: str = "experiment"
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    positive: set[tuple[str, str]] = field(default_factory=set)
    high_entropy: set[str] = field(default_factory=set)
    structures: dict[str, int] = field(default_factory=dict)
    minimal: set[str] = field(default_factory=set)
    resting: bool = False
    _larger_seen: dict[str, int] = field(default_factory=dict)
    _larger_edges: dict[tuple[str, str], int] = field(default_factory=dict)
    _manifestations: list[tuple[frozenset[str], str | None]] = field(default_factory=list)

    def fit(self, context: str, word: str, times: int = 1) -> None:
        """正向训练。沟通是否写入不走这里。休息也不挡住正向训练。"""
        if times <= 0 or not context or not word:
            return
        bag = self.counts.setdefault(context, {})
        bag[word] = bag.get(word, 0) + times
        self.positive.add((context, word))
        self.minimal.add(context)
        self.minimal.add(word)

    def fit_chain(self, words: list[str], times: int = 1) -> None:
        prev = ""
        for word in words:
            if prev:
                self.fit(prev, word, times)
            prev = word

    def observe_larger(self, joined: str, reply: str, positive: bool = True) -> None:
        """同一串的共现次数达到 n，才把较大结构记下，并把指向后继的权重写成这串次数。"""
        if not joined or not reply:
            return
        self._larger_seen[joined] = self._larger_seen.get(joined, 0) + 1
        slot = (joined, reply)
        self._larger_edges[slot] = self._larger_edges.get(slot, 0) + 1
        if self._larger_seen[joined] < self.structure_n:
            return
        self.structures[joined] = self._larger_seen[joined]
        bag = self.counts.setdefault(joined, {})
        bag[reply] = self._larger_edges[slot]
        self.minimal.add(joined)
        if positive:
            self.positive.add(slot)

    def distribution(self, context: str) -> dict[str, float]:
        bag = {w: c for w, c in self.counts.get(context, {}).items() if c > 0}
        total = sum(bag.values())
        if total <= 0:
            return {}
        return {w: c / total for w, c in bag.items()}

    def total(self, context: str) -> int:
        return sum(c for c in self.counts.get(context, {}).values() if c > 0)

    def pull(self, activated: list[str]) -> dict[str, int]:
        totals: dict[str, int] = {}
        for source in activated:
            for target, weight in self.counts.get(source, {}).items():
                if weight > 0:
                    totals[target] = totals.get(target, 0) + weight
        return totals

    def competition(self, activated: list[str], pulls: dict[str, int]) -> tuple[str | None, int, float | None]:
        """返回领先目标、竞争质量 C、领先边际 ρ。没有入边时不设 ρ。"""
        if not pulls:
            return None, 0, None
        ranked = sorted(pulls.items(), key=lambda item: (-item[1], item[0]))
        leader, leader_pull = ranked[0]
        if len(ranked) >= 2:
            compete = ranked[1][1]
        else:
            residual = 0
            active = set(activated)
            for source in active:
                for target, weight in self.counts.get(source, {}).items():
                    if target != leader and weight > 0:
                        residual += weight
            others = sum(1 for member in active if member != leader)
            residual += self.lam * others
            compete = max(residual, self.lam)
        if leader_pull + compete <= 0:
            return leader, compete, None
        return leader, compete, leader_pull / (leader_pull + compete)

    def _given(self, leader: str | None, pulls: dict[str, int], compete: int) -> bool:
        if leader is None or leader not in pulls:
            return False
        return _reaches(pulls[leader], compete, self.theta)

    def _remember(self, activated: list[str], pulls: dict[str, int]) -> None:
        for target in pulls:
            touched = False
            for source in activated:
                weight = self.counts.get(source, {}).get(target, 0)
                if weight <= 0:
                    continue
                self.counts[source][target] = weight + 1
                touched = True
            if touched:
                self.high_entropy.add(target)

    def _writes_communication(self, write_back: bool | None) -> bool:
        if self.mode == "large" or self.resting:
            return False
        if write_back is None:
            return self.mode == "experiment"
        return write_back

    def read_activation(
        self,
        activated: list[str],
        write_back: bool | None = None,
        context: str = "",
    ) -> PositionRead:
        pulls = self.pull(activated)
        leader, compete, rho = self.competition(activated, pulls)
        given = self._given(leader, pulls, compete)
        total = sum(pulls.values())
        probabilities = {name: weight / total for name, weight in pulls.items()} if total else {}
        wrote = False
        if self._writes_communication(write_back) and pulls:
            self._remember(activated, pulls)
            wrote = True
        if given and leader is not None:
            self.high_entropy.discard(leader)
            for name in pulls:
                if name != leader:
                    self.high_entropy.add(name)
            state = "stable"
            word: str | None = leader
        else:
            for name in pulls:
                self.high_entropy.add(name)
            state = "high_entropy"
            word = None
        selected = word if given else None
        self._manifestations.append((frozenset(activated), selected))
        if len(self._manifestations) > 512:
            self._manifestations = self._manifestations[-512:]
        shown = context or (activated[-1] if activated else "")
        return PositionRead(shown, state, word, probabilities, None, wrote, rho, given)

    def read(self, context: str, write_back: bool | None = None) -> PositionRead:
        activated = [context] if context else []
        return self.read_activation(activated, write_back, context)

    def rest(self) -> int:
        """停止写入新的沟通，并衰减高熵目标的非正向入边。正向边保持原值。"""
        self.resting = True
        changed = 0
        factor = self.decay
        for target in list(self.high_entropy):
            for source, bag in self.counts.items():
                weight = bag.get(target, 0)
                if weight <= 0 or (source, target) in self.positive:
                    continue
                shrunk = max(1, int(weight * factor.numerator / factor.denominator))
                if shrunk < weight:
                    bag[target] = shrunk
                    changed += 1
        return changed

    def wake(self) -> None:
        self.resting = False

    def agreement(self, alpha: float = 0.5) -> float | None:
        """事后诊断。激活集重合达到 α 的两次显现里，有多少选出了同一个结构。不参与读出。"""
        rows = self._manifestations
        pairs = 0
        same = 0
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                first, second = rows[left][0], rows[right][0]
                if not first or not second:
                    continue
                overlap = len(first & second) / len(first | second)
                if overlap < alpha:
                    continue
                pairs += 1
                chosen_left, chosen_right = rows[left][1], rows[right][1]
                if chosen_left is not None and chosen_left == chosen_right:
                    same += 1
        if pairs == 0:
            return None
        return same / pairs


def scale_report(
    sizes: tuple[int, ...] = (20, 200, 2000),
    repeats: tuple[int, ...] = (1, 3),
) -> list[ScaleRow]:
    """重复次数改变的是权重，看不见的耦合仍然没有边。"""
    rows: list[ScaleRow] = []
    for n in sizes:
        for rep in repeats:
            field = SynapseField()
            for i in range(n):
                field.fit(f"s{i}", f"a{i}", rep)
            ambiguous = max(1, n // 5)
            for i in range(ambiguous):
                for alt in ("x", "y", "z"):
                    field.fit(f"o{i}", alt, 1)
            stable_hit = 0
            for i in range(n):
                got = field.read(f"s{i}", write_back=False)
                if got.given and got.word == f"a{i}":
                    stable_hit += 1
            open_hit = 0
            for i in range(ambiguous):
                got = field.read(f"o{i}", write_back=False)
                if got.state == "high_entropy" and got.word is None and len(got.probabilities) == 3:
                    open_hit += 1
            unseen = max(1, n // 5)
            empty_hit = 0
            for i in range(unseen):
                got = field.read(f"u{i}", write_back=False)
                if got.state == "high_entropy" and got.word is None and got.rho is None:
                    empty_hit += 1
            rows.append(
                ScaleRow(
                    couplings=n,
                    repeats=rep,
                    stable_exact=stable_hit / n,
                    open_kept=open_hit / ambiguous,
                    unseen_empty=empty_hit / unseen,
                    synapses=len(field.counts),
                )
            )
    return rows
