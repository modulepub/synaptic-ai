"""对话后训练（SFT）：参数由对话更新。

这是「后训练参数使用对话」的实现。要点：

* 只在**答案**位置计损失（prompt 位置权重 0），学的是「看到问题该怎么答」；
* 新知识里出现的未知字符会触发**词表扩张**（后端一起长出新行），
  否则新事实只能落到 <unk>，永远不会被真正学会；
* replay 混入旧语料，按权重比例混合，抑制灾难性遗忘。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import Config
from ..dialogue.format import render_prompt
from ..model.backend import LocalNPBackend
from ..nn.nplm import build_supervised_arrays
from ..nn.tokenizer import EOS, tokenize


@dataclass
class SFTResult:
    n_examples: int
    epochs: int
    steps: int
    new_tokens: int
    loss_before: float
    loss_after: float
    recall_before: float
    recall_after: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_examples": self.n_examples,
            "epochs": self.epochs,
            "steps": self.steps,
            "new_tokens": self.new_tokens,
            "loss_before": round(self.loss_before, 6),
            "loss_after": round(self.loss_after, 6),
            "recall_before": round(self.recall_before, 4),
            "recall_after": round(self.recall_after, 4),
        }


class DialogueFineTuner:
    def __init__(self, backend: LocalNPBackend, cfg: Config, seed: int = 0) -> None:
        self.backend = backend
        self.cfg = cfg
        self.seed = seed
        self.total_steps = 0

    # ------------------------------------------------------------ 词表
    def ensure_vocab(self, pairs: Sequence[tuple[str, str]]) -> int:
        need: set[str] = set()
        for q, a in pairs:
            need.update(tokenize(q))
            need.update(tokenize(a))
        added = self.backend.tokenizer.add_tokens(sorted(need))
        if added:
            self.backend.model.grow_vocab(len(added), seed=self.seed + len(added))
        return len(added)

    # ------------------------------------------------------------ 数组
    def _arrays(
        self,
        pairs: Sequence[tuple[str, str]],
        prompt_weight: float = 0.0,
        eos_weight: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx = self.backend.model.ctx
        enc = []
        for q, a in pairs:
            prompt_ids = self.backend.encode(render_prompt(q))
            answer_ids = self.backend.encode(a) + [EOS]
            enc.append((prompt_ids, answer_ids))
        return build_supervised_arrays(
            enc, ctx, prompt_weight=prompt_weight, eos_id=EOS, eos_weight=eos_weight
        )

    # ------------------------------------------------------------ 评估
    def evaluate(self, pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
        X, Y, W = self._arrays(pairs)
        if X.size == 0:
            return {"loss": float("nan"), "recall": 0.0, "n": 0}
        loss = self.backend.model.evaluate(X, Y, W)
        preds = []
        for i in range(0, len(X), 256):
            logits, _ = self.backend.model.forward(X[i : i + 256])
            preds.append(np.argmax(logits, axis=1))
        pred = np.concatenate(preds)
        recall = float((pred == Y).mean())
        return {"loss": round(float(loss), 6), "recall": round(recall, 4), "n": int(len(X))}

    # ------------------------------------------------------------ 训练
    def learn(
        self,
        pairs: Sequence[tuple[str, str]],
        replay_pairs: Sequence[tuple[str, str]] = (),
        epochs: int | None = None,
        lr: float | None = None,
        replay_weight: float | None = None,
    ) -> SFTResult:
        pairs = [p for p in pairs if p[0].strip() and p[1].strip()]
        if not pairs:
            raise ValueError("没有可训练的对话样本")
        new_tokens = self.ensure_vocab(pairs)
        if replay_pairs:
            self.ensure_vocab(replay_pairs)

        prompt_weight = float(self.cfg.get("selftrain.prompt_weight", 0.25))
        eos_weight = float(self.cfg.get("selftrain.eos_weight", 3.0))
        X, Y, W = self._arrays(pairs, prompt_weight=prompt_weight, eos_weight=eos_weight)
        before = self.evaluate(pairs)
        parts = [(X, Y, W)]
        rw = float(replay_weight if replay_weight is not None else self.cfg.get("selftrain.replay", 2.0))
        if replay_pairs and rw > 0:
            RX, RY, RW = self._arrays(replay_pairs)
            if RX.size:
                parts.append((RX, RY, RW * rw))
        Xa = np.concatenate([p[0] for p in parts], axis=0)
        Ya = np.concatenate([p[1] for p in parts], axis=0)
        Wa = np.concatenate([p[2] for p in parts], axis=0)

        ep = int(epochs if epochs is not None else self.cfg.get("selftrain.epochs", 3))
        rate = float(lr if lr is not None else self.cfg.get("selftrain.lr", 0.012))
        model = self.backend.model
        start_steps = model.steps_trained
        model.fit_arrays(
            Xa, Ya, Wa,
            epochs=ep,
            batch_size=min(32, max(8, len(Xa))),
            lr=rate,
            clip=float(self.cfg.get("pretrain.clip", 5.0)),
            seed=self.seed + model.steps_trained,
        )
        after = self.evaluate(pairs)
        steps = model.steps_trained - start_steps
        self.total_steps += steps
        return SFTResult(
            n_examples=len(Xa),
            epochs=ep,
            steps=steps,
            new_tokens=new_tokens,
            loss_before=float(before["loss"]),
            loss_after=float(after["loss"]),
            recall_before=float(before["recall"]),
            recall_after=float(after["recall"]),
        )

    # ------------------------------------------------------------ 学会为止
    def learn_to_target(
        self,
        pairs: Sequence[tuple[str, str]],
        replay_pairs: Sequence[tuple[str, str]] = (),
        target_recall: float | None = None,
        max_epochs: int | None = None,
        chunk: int = 2,
    ) -> SFTResult:
        """训练到召回达标为止。

        为什么需要：一条新事实里的字多半是新的，随机初始化的嵌入要靠梯度自己长出来，
        固定 3 个 epoch 常常只学到一半（实测召回 0.125 -> 0.375 就停）。
        「学会」必须由可测指标定义，不能由「跑了几轮」冒充。
        """
        target = float(
            target_recall if target_recall is not None
            else self.cfg.get("selftrain.target_recall", 0.95)
        )
        budget = int(
            max_epochs if max_epochs is not None else self.cfg.get("selftrain.max_epochs", 12)
        )
        # 阶段 1：只学新样本。replay 一旦从第一步就掺进来，会把新样本稀释掉
        #（实测：20 条 replay × 权重 2.0 时，12 个 epoch 后召回仍卡在 0.75）。
        first = self.learn(pairs, epochs=min(chunk, budget))
        total_steps = first.steps
        best = first
        for _ in range(max(0, budget // chunk - 1)):
            if best.recall_after >= target:
                break
            res = self.learn(pairs, epochs=chunk)
            total_steps += res.steps
            best = SFTResult(
                n_examples=res.n_examples,
                epochs=best.epochs + res.epochs,
                steps=total_steps,
                new_tokens=first.new_tokens,
                loss_before=first.loss_before,
                loss_after=res.loss_after,
                recall_before=first.recall_before,
                recall_after=res.recall_after,
            )

        # 阶段 2：一次低权重 replay，把旧知识拉回来（防遗忘，但不喧宾夺主）
        if replay_pairs:
            res = self.learn(pairs, replay_pairs=replay_pairs, epochs=1, replay_weight=0.5)
            total_steps += res.steps
            best = SFTResult(
                n_examples=res.n_examples,
                epochs=best.epochs + 1,
                steps=total_steps,
                new_tokens=first.new_tokens,
                loss_before=first.loss_before,
                loss_after=res.loss_after,
                recall_before=first.recall_before,
                recall_after=res.recall_after,
            )
        return best
