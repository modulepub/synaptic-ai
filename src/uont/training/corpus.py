"""语料装配。

预训练语料 = 理论文本（学习世界模型与术语分布）+ 种子问答（学习对话格式）。

注意：data/knowledge/ 下的外部教师知识库**不进入预训练语料**，
这是「模型确实不懂 -> 主动提问 -> 学会」这条实验链能够成立的前提。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class QAPair:
    question: str
    answer: str

    def as_tuple(self) -> tuple[str, str]:
        return (self.question, self.answer)


def read_texts(paths: Iterable[Path]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if p.exists():
            out.append(p.read_text(encoding="utf-8"))
    return out


def parse_qa(text: str) -> list[QAPair]:
    """从「问：... / 答：...」格式中抽取问答对。"""
    pairs: list[QAPair] = []
    q: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("问："):
            q = line[2:].strip()
        elif line.startswith("答：") and q is not None:
            a = line[2:].strip()
            if a and q:
                pairs.append(QAPair(question=q, answer=a))
            q = None
    return pairs


def load_pairs(root: Path) -> list[QAPair]:
    corpus_dir = root / "data" / "corpus"
    pairs: list[QAPair] = []
    for p in sorted(corpus_dir.glob("*.txt")):
        pairs.extend(parse_qa(p.read_text(encoding="utf-8")))
    return pairs


def build_corpus(root: Path) -> str:
    corpus_dir = root / "data" / "corpus"
    return "\n".join(read_texts(sorted(corpus_dir.glob("*.txt"))))


def load_probe(root: Path, limit: int = 12) -> list[QAPair]:
    """留出探针：只用于评估，不参与任何训练。"""
    path = root / "data" / "corpus" / "heldout_probe.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [QAPair(question=d["question"], answer=d["answer"]) for d in data][:limit]


def load_curriculum(root: Path) -> list[QAPair]:
    """自训练课程：模型应先答不上来、再通过提问学会的问题。"""
    path = root / "data" / "knowledge" / "questions.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [QAPair(question=d["question"], answer=d.get("answer", "")) for d in data]


def synthetic_variants(pair: QAPair, n: int = 2) -> list[QAPair]:
    """模板化自我增广：把一条知识改写成多个提问方式。

    这是自我训练的数据扩增手段（T2：模板是人为给定的，不是模型自创语义），
    作用是把一条学会的事实提升为「换个问法也答得出」，而不是死记原有提问。
    """
    from ..dialogue.format import paraphrases

    return [QAPair(question=q, answer=pair.answer) for q in paraphrases(pair.question, n=n)]
