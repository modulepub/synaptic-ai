"""字符级 tokenizer（中文单字 + 英文词 + 数字 + 标点）。

选字符级的原因：词表小、无 OOV 灾难、训练稳定，且中文单字本身携带语义；
代价是序列变长，对上下文窗口有要求。真实规模部署可整体替换为 BPE/Unigram，
接口（encode/decode/add_tokens/unknown_ratio）保持不变。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SPECIALS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD, BOS, EOS, UNK = 0, 1, 2, 3

_TOKEN_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"   # CJK 单字
    r"|[A-Za-z]+"                                        # 英文词
    r"|[0-9]+"                                           # 数字串
    r"|[ \t]+"                                          # 空格（合并）
    r"|\n+"                                             # 换行（合并）
    r"|.",                                               # 其余单字符
    re.DOTALL,
)


def tokenize(text: str) -> list[str]:
    """切分为 token 序列（未映射到 id）。"""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text):
        if tok.isspace():
            out.append(" " if "\n" not in tok else "\n")
        else:
            out.append(tok)
    return out


@dataclass
class Tokenizer:
    itos: list[str] = field(default_factory=list)
    stoi: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------ 构造
    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        max_vocab: int = 4000,
        min_freq: int = 1,
    ) -> "Tokenizer":
        counts: dict[str, int] = {}
        for text in texts:
            for tok in tokenize(text):
                counts[tok] = counts.get(tok, 0) + 1
        toks = [t for t, c in counts.items() if c >= min_freq]
        toks.sort(key=lambda t: (-counts[t], t))
        keep = toks[: max(1, max_vocab - len(SPECIALS))]
        itos = list(SPECIALS) + keep
        # 保证空白与换行始终在表内，否则中文语料的换行会被折成 <unk>
        for forced in (" ", "\n"):
            if forced not in itos:
                itos.append(forced)
        stoi = {t: i for i, t in enumerate(itos)}
        return cls(itos=itos, stoi=stoi)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    # ------------------------------------------------------------ 编解码
    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in tokenize(text)]
        if bos:
            ids = [BOS] + ids
        if eos:
            ids = ids + [EOS]
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        parts = []
        for i in ids:
            i = int(i)
            if i < 0 or i >= len(self.itos):
                continue
            tok = self.itos[i]
            if skip_special and tok in SPECIALS:
                continue
            parts.append(tok)
        return "".join(parts)

    # ------------------------------------------------------------ 扩张
    def add_tokens(self, tokens: Iterable[str]) -> list[int]:
        """把新 token 追加进词表，返回新分配的 id。学习新知识时调用。"""
        added: list[int] = []
        for t in tokens:
            if not t or t in self.stoi:
                continue
            idx = len(self.itos)
            self.itos.append(t)
            self.stoi[t] = idx
            added.append(idx)
        return added

    def unknown_tokens(self, text: str) -> list[str]:
        return [t for t in tokenize(text) if t not in self.stoi]

    def unknown_ratio(self, text: str) -> float:
        toks = tokenize(text)
        if not toks:
            return 0.0
        miss = sum(1 for t in toks if t not in self.stoi)
        return miss / len(toks)

    # ------------------------------------------------------------ 持久化
    def to_dict(self) -> dict[str, object]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Tokenizer":
        itos = [str(x) for x in data["itos"]]  # type: ignore[index]
        return cls(itos=itos, stoi={t: i for i, t in enumerate(itos)})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
