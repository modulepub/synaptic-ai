"""层 0　原始可达集层（对应 X 与 P(S)）。

不直接输出单点概率分布，而是维护一组候选状态及其不精确概率凸集 P(S)。
现有大模型（含 MoE 基座）可在此层充当候选生成器，但它不再拥有最终决策权。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..model.backend import LocalNPBackend
from ..ontology.types import Candidate, CandidateSet


class CandidateGenerator:
    """用 k 次随机采样构成凸集顶点族。"""

    def __init__(
        self,
        backend: LocalNPBackend,
        k: int = 8,
        max_new: int = 20,
        temperature: float = 0.9,
        top_k: int | None = 40,
        seed: int = 0,
    ) -> None:
        self.backend = backend
        self.k = k
        self.max_new = max_new
        self.temperature = temperature
        self.top_k = top_k
        self.rng = np.random.default_rng(seed)

    def propose(self, prompt: str, stop_ids: Sequence[int] = (), k: int | None = None) -> CandidateSet:
        prompt_ids = self.backend.encode(prompt)
        n = k or self.k
        cands: list[Candidate] = []
        for _ in range(max(1, n)):
            new_ids, dists, hiddens = self.backend.generate(
                prompt_ids,
                max_new=self.max_new,
                temperature=self.temperature,
                top_k=self.top_k,
                rng=self.rng,
                stop_ids=stop_ids,
            )
            if not new_ids:
                continue
            text = self.backend.decode(new_ids).strip()
            if not text:
                continue
            dist = np.mean(np.stack(dists, axis=0), axis=0)
            hidden = np.mean(np.stack(hiddens, axis=0), axis=0)
            logp = float(np.mean([np.log(max(p[int(t)], 1e-12)) for p, t in zip(dists, new_ids)]))
            cands.append(
                Candidate(
                    text=text,
                    ids=tuple(int(i) for i in new_ids),
                    dist=dist,
                    hidden=hidden,
                    logprob=logp,
                    trace={
                        "temperature": self.temperature,
                        "top_k": self.top_k,
                        "max_new": self.max_new,
                    },
                )
            )
        if not cands:
            # 退化保护：至少给一个空候选，避免上层对空集合炸开
            cands.append(
                Candidate(
                    text="",
                    ids=(),
                    dist=np.full(self.backend.vocab_size, 1.0 / self.backend.vocab_size),
                    hidden=self.backend.hidden(prompt_ids) if prompt_ids else np.zeros(1),
                    logprob=float("-inf"),
                    trace={"degenerate": True},
                )
            )
        return CandidateSet(
            prompt=prompt,
            candidates=cands,
            vocab_size=self.backend.vocab_size,
            meta={"k": n, "temperature": self.temperature},
        )
