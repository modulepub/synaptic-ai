"""对话记忆：历时约束的可检索存储。

作用有二：

1. 为「是否该问」提供记忆命中分（自身 B 状态里是否有可复用的已闭合维度）；
2. 为后训练提供训练对（prompt/answer），并作为 replay 语料防止灾难性遗忘。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from ..nn.tokenizer import tokenize


@dataclass
class Episode:
    turn: int
    question: str
    answer: str
    provider: str = "self"
    tier: str = "T2"
    U: float = 0.0
    E: float = 0.0
    asked_teacher: bool = False
    learned: bool = False
    ts: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def as_dict(self) -> dict[str, object]:
        return {
            "turn": self.turn,
            "question": self.question,
            "answer": self.answer,
            "provider": self.provider,
            "tier": self.tier,
            "U": round(self.U, 4),
            "E": round(self.E, 4),
            "asked_teacher": self.asked_teacher,
            "learned": self.learned,
            "ts": self.ts,
        }


class Memory:
    """对话记忆 + 已闭合维度索引。

    seed_questions 是「预训练时就教过的问题」。把它们并入检索索引，
    系统才能回答「这个问题我到底有没有闭合过」——这正是定义 6 所说的
    对自身 B 状态的建模，也是缺口判定最可靠的一条证据（比概率标定稳）。
    """

    def __init__(self, path: Path | None = None, seed_questions: Iterable[str] = ()) -> None:
        self.episodes: list[Episode] = []
        self.seed_questions: list[str] = [q for q in seed_questions if q.strip()]
        self.path = path
        if path is not None and path.exists():
            self.load(path)

    # ------------------------------------------------------------ 索引
    def _all_questions(self) -> list[str]:
        return self.seed_questions + [ep.question for ep in self.episodes]

    # ------------------------------------------------------------ 写入
    def add(self, episode: Episode) -> Episode:
        episode.turn = len(self.episodes) + 1
        self.episodes.append(episode)
        return episode

    def record(
        self,
        question: str,
        answer: str,
        provider: str = "self",
        tier: str = "T2",
        U: float = 0.0,
        E: float = 0.0,
        asked_teacher: bool = False,
        learned: bool = False,
    ) -> Episode:
        return self.add(
            Episode(
                turn=0,
                question=question,
                answer=answer,
                provider=provider,
                tier=tier,
                U=U,
                E=E,
                asked_teacher=asked_teacher,
                learned=learned,
            )
        )

    # ------------------------------------------------------------ 检索
    def _idf(self) -> dict[str, float]:
        """按记忆内文档频次构造 IDF。

        中文问题共享大量结构字（的、是、多少、？），朴素 Jaccard 会让
        「光在真空中的速度是多少？」与「地球的平均半径是多少？」判成命中。
        IDF 把结构字的权重压低，把真正指向话题的字权重抬高。
        """
        questions = self._all_questions()
        df: dict[str, int] = {}
        for q in questions:
            for t in set(tokenize(q)):
                df[t] = df.get(t, 0) + 1
        n = max(len(questions), 1)
        return {t: math.log(1.0 + n / (1.0 + c)) for t, c in df.items()}

    def _weighted_jaccard(self, a: set[str], b: set[str], idf: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        # 索引里没出现过的 token 恰恰最能区分话题（如「珠穆朗玛」「海沟」），
        # 默认权重必须取最大值；取 1.0 会让不相干的问题因为共用「是多少」而被判成命中。
        unseen = math.log(1.0 + max(len(self._all_questions()), 1))
        inter = a & b
        union = a | b
        num = sum(idf.get(t, unseen) for t in inter)
        den = sum(idf.get(t, unseen) for t in union)
        return num / den if den > 0 else 0.0

    def retrieval_score(self, question: str) -> float:
        """IDF 加权词面重叠度（0..1）：已闭合维度里有没有可复用的东西。

        同时覆盖「预训练教过的」与「后来学会的」问题，因此它回答的是
        「这条知识我闭合过吗」，而不只是「这轮对话里提过吗」。
        """
        q = set(tokenize(question)) - {" "}
        questions = self._all_questions()
        if not q or not questions:
            return 0.0
        idf = self._idf()
        best = 0.0
        for other in questions:
            e = set(tokenize(other)) - {" "}
            if not e:
                continue
            best = max(best, self._weighted_jaccard(q, e, idf))
        return best

    def find(self, question: str, min_score: float = 0.75) -> Episode | None:
        q = set(tokenize(question)) - {" "}
        if not q or not self.episodes:
            return None
        idf = self._idf()
        best, best_score = None, 0.0
        for ep in reversed(self.episodes):
            e = set(tokenize(ep.question)) - {" "}
            if not e:
                continue
            sc = self._weighted_jaccard(q, e, idf)
            if sc > best_score:
                best, best_score = ep, sc
        return best if best_score >= min_score else None

    # ------------------------------------------------------------ 训练对
    def training_pairs(self) -> list[tuple[str, str]]:
        return [(ep.question, ep.answer) for ep in self.episodes if ep.answer.strip()]

    def learned_pairs(self) -> list[tuple[str, str]]:
        return [(ep.question, ep.answer) for ep in self.episodes if ep.learned and ep.answer.strip()]

    # ------------------------------------------------------------ 持久化
    def save(self, path: Path | None = None) -> None:
        p = path or self.path
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for ep in self.episodes:
                fh.write(json.dumps(ep.as_dict(), ensure_ascii=False) + "\n")

    def load(self, path: Path) -> None:
        self.episodes = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                self.episodes.append(
                    Episode(
                        turn=int(d.get("turn", 0)),
                        question=d["question"],
                        answer=d["answer"],
                        provider=d.get("provider", "self"),
                        tier=d.get("tier", "T2"),
                        U=float(d.get("U", 0.0)),
                        E=float(d.get("E", 0.0)),
                        asked_teacher=bool(d.get("asked_teacher", False)),
                        learned=bool(d.get("learned", False)),
                        ts=d.get("ts", ""),
                    )
                )

    def __len__(self) -> int:
        return len(self.episodes)

    def __iter__(self) -> Iterable[Episode]:
        return iter(self.episodes)
