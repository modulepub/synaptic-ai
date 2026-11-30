"""数值后端抽象：层 0 只需要「给出下一 token 分布 / 表征 / 采样」三个能力。

真实规模部署可把 :class:`LocalNPBackend` 换成任意 Transformer 推理服务
（实现同样五个方法即可），此时层 1–3 无需改动——这正是原文 §7 阶段 1
「阶段 1 完全可在现有模型上做外层包装」的工程含义。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..nn.nplm import NPLM
from ..nn.tokenizer import Tokenizer


class LocalNPBackend:
    """本地 numpy 模型后端。"""

    name = "local-nplm"

    def __init__(self, model: NPLM, tokenizer: Tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer

    # ------------------------------------------------------------ 词表
    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        return self.tokenizer.encode(text, bos=bos, eos=eos)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids)

    # ------------------------------------------------------------ 推理
    def next_probs(self, ids: Sequence[int], temperature: float = 1.0) -> np.ndarray:
        return self.model.next_probs(ids, temperature=temperature)

    def hidden(self, ids: Sequence[int]) -> np.ndarray:
        return self.model.last_hidden(ids)

    def generate(
        self,
        ids: Sequence[int],
        max_new: int = 20,
        temperature: float = 0.9,
        top_k: int | None = 40,
        rng: np.random.Generator | None = None,
        stop_ids: Sequence[int] = (),
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
        return self.model.generate(
            ids, max_new=max_new, temperature=temperature, top_k=top_k, rng=rng, stop_ids=stop_ids
        )

    def greedy(self, ids: Sequence[int], max_new: int = 20,
               stop_ids: Sequence[int] = ()) -> list[int]:
        return self.model.greedy_generate(ids, max_new=max_new, stop_ids=stop_ids)

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.name,
            "vocab_size": self.vocab_size,
            "params": self.model.num_params(),
            "ctx": self.model.ctx,
            "emb": self.model.cfg.emb,
            "hidden": self.model.hidden,
        }
