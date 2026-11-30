"""NPLM：n-gram 神经语言模型（Bengio 2003 结构），纯 numpy 手写反向传播。

结构：context(ctx) -> embedding(emb) -> concat -> tanh(hidden) -> softmax(V)

为什么不是 Transformer：本工程要验证的是**不确定性本体论的架构与训练闭环**
（层 0 候选凸集、层 1 约束组态、层 2 双极分流、证据分层），而不是算力规模。
用可完整手推梯度的小模型，能让「训练前后参数确实变了、U 确实降了」成为可复核的事实，
而不是被框架黑箱掩盖。真实规模只需替换层 0 的候选生成器（见 docs/ARCHITECTURE.md）。

梯度已用手写解析式实现，并通过 tests 中的数值梯度校验。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..errors import ModelNotReadyError
from .tokenizer import BOS


@dataclass
class NPLMConfig:
    vocab_size: int
    ctx: int = 6
    emb: int = 32
    hidden: int = 96
    seed: int = 0


class NPLM:
    """n-gram 神经语言模型。"""

    def __init__(self, cfg: NPLMConfig) -> None:
        if cfg.vocab_size < 2:
            raise ValueError("vocab_size 过小")
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        V, ctx, emb, hid = cfg.vocab_size, cfg.ctx, cfg.emb, cfg.hidden
        self.p: dict[str, np.ndarray] = {
            "E": rng.normal(0.0, 0.1, (V, emb)),
            "W1": rng.normal(0.0, np.sqrt(2.0 / (ctx * emb)), (ctx * emb, hid)),
            "b1": np.zeros(hid),
            "W2": rng.normal(0.0, np.sqrt(2.0 / hid), (hid, V)),
            "b2": np.zeros(V),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._t = 0
        self.steps_trained = 0

    # ------------------------------------------------------------ 形状
    @property
    def vocab_size(self) -> int:
        return int(self.p["W2"].shape[1])

    @property
    def ctx(self) -> int:
        return self.cfg.ctx

    @property
    def hidden(self) -> int:
        return self.cfg.hidden

    def num_params(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    # ------------------------------------------------------------ 前向
    def _pad_context(self, ctx_ids: np.ndarray) -> np.ndarray:
        return ctx_ids

    def forward(self, ctx_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (logits, hidden)。ctx_ids: (B, ctx) int。"""
        ctx_ids = np.asarray(ctx_ids, dtype=np.int64)
        x = self.p["E"][ctx_ids].reshape(ctx_ids.shape[0], -1)
        h = np.tanh(x @ self.p["W1"] + self.p["b1"])
        logits = h @ self.p["W2"] + self.p["b2"]
        return logits, h

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------ 反向
    def loss_and_grads(
        self, ctx_ids: np.ndarray, targets: np.ndarray, weights: np.ndarray | None = None
    ) -> tuple[float, dict[str, np.ndarray]]:
        ctx_ids = np.asarray(ctx_ids, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64)
        B = ctx_ids.shape[0]
        if weights is None:
            weights = np.ones(B, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        wsum = float(weights.sum())
        if wsum <= 0:
            wsum = 1.0

        x = self.p["E"][ctx_ids].reshape(B, -1)
        a = x @ self.p["W1"] + self.p["b1"]
        h = np.tanh(a)
        logits = h @ self.p["W2"] + self.p["b2"]
        p = self._softmax(logits)

        rows = np.arange(B)
        nll = -np.log(np.clip(p[rows, targets], 1e-12, None))
        loss = float((nll * weights).sum() / wsum)

        dlogits = p.copy()
        dlogits[rows, targets] -= 1.0
        dlogits *= (weights / wsum)[:, None]

        grads: dict[str, np.ndarray] = {}
        grads["W2"] = h.T @ dlogits
        grads["b2"] = dlogits.sum(axis=0)
        dh = dlogits @ self.p["W2"].T
        da = dh * (1.0 - h * h)
        grads["W1"] = x.T @ da
        grads["b1"] = da.sum(axis=0)
        dx = da @ self.p["W1"].T
        dE = np.zeros_like(self.p["E"])
        np.add.at(dE, ctx_ids, dx.reshape(ctx_ids.shape[0], ctx_ids.shape[1], -1))
        grads["E"] = dE
        return loss, grads

    # ------------------------------------------------------------ 优化
    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, clip: float = 5.0,
                   beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
        scale = min(1.0, clip / (norm + 1e-12))
        self._t += 1
        t = self._t
        for k, g in grads.items():
            g = g * scale
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * g * g
            mhat = self._m[k] / (1.0 - beta1 ** t)
            vhat = self._v[k] / (1.0 - beta2 ** t)
            self.p[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    # ------------------------------------------------------------ 训练
    def fit_arrays(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        W: np.ndarray | None = None,
        *,
        epochs: int = 4,
        batch_size: int = 64,
        lr: float = 0.02,
        clip: float = 5.0,
        seed: int = 0,
        val: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        log: Callable[[dict], None] | None = None,
    ) -> dict[str, object]:
        X = np.asarray(X, dtype=np.int64)
        Y = np.asarray(Y, dtype=np.int64)
        if X.size == 0:
            return {"epochs": 0, "loss": None, "history": []}
        W = np.ones(len(X), dtype=np.float64) if W is None else np.asarray(W, dtype=np.float64)
        rng = np.random.default_rng(seed)
        history: list[dict[str, float | int]] = []
        best: dict[str, object] = {"epochs": 0, "loss": None, "history": history}

        for ep in range(1, epochs + 1):
            order = rng.permutation(len(X))
            tot, cnt = 0.0, 0.0
            for i in range(0, len(order), batch_size):
                idx = order[i : i + batch_size]
                loss, grads = self.loss_and_grads(X[idx], Y[idx], W[idx])
                self._adam_step(grads, lr, clip)
                self.steps_trained += 1
                tot += loss * len(idx)
                cnt += len(idx)
            train_loss = tot / max(cnt, 1.0)
            rec: dict[str, float | int] = {"epoch": ep, "train_loss": round(train_loss, 6),
                                           "perplexity": round(float(np.exp(min(train_loss, 50.0))), 3)}
            if val is not None:
                vx, vy, vw = val
                vl = self.evaluate(vx, vy, vw)
                rec["val_loss"] = round(vl, 6)
                rec["val_perplexity"] = round(float(np.exp(min(vl, 50.0))), 3)
            history.append(rec)
            if log is not None:
                log(rec)
            best = {"epochs": ep, "loss": round(train_loss, 6), "history": history}
        return best

    def evaluate(self, X: np.ndarray, Y: np.ndarray, W: np.ndarray | None = None,
                 batch_size: int = 256) -> float:
        X = np.asarray(X, dtype=np.int64)
        Y = np.asarray(Y, dtype=np.int64)
        if X.size == 0:
            return float("nan")
        W = np.ones(len(X), dtype=np.float64) if W is None else np.asarray(W, dtype=np.float64)
        total, cnt = 0.0, 0.0
        for i in range(0, len(X), batch_size):
            loss, _ = self.loss_and_grads(X[i : i + batch_size], Y[i : i + batch_size],
                                          W[i : i + batch_size])
            total += loss * len(X[i : i + batch_size])
            cnt += len(X[i : i + batch_size])
        return total / max(cnt, 1.0)

    # ------------------------------------------------------------ 推理
    def _context(self, ids: Sequence[int]) -> np.ndarray:
        ctx = list(ids)[-self.ctx:]
        if len(ctx) < self.ctx:
            ctx = [BOS] * (self.ctx - len(ctx)) + ctx
        return np.asarray([ctx], dtype=np.int64)

    def next_probs(self, ids: Sequence[int], temperature: float = 1.0) -> np.ndarray:
        logits, _ = self.forward(self._context(ids))
        logits = logits[0] / max(temperature, 1e-6)
        z = logits - logits.max()
        e = np.exp(z)
        return e / e.sum()

    def last_hidden(self, ids: Sequence[int]) -> np.ndarray:
        _, h = self.forward(self._context(ids))
        return h[0].copy()

    def generate(
        self,
        ids: Sequence[int],
        max_new: int = 20,
        temperature: float = 0.9,
        top_k: int | None = 40,
        rng: np.random.Generator | None = None,
        stop_ids: Sequence[int] = (),
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
        """自回归采样。返回 (新 token, 每步分布, 每步隐状态)。"""
        rng = rng or np.random.default_rng()
        seq = list(ids)
        out: list[int] = []
        dists: list[np.ndarray] = []
        hiddens: list[np.ndarray] = []
        stop = set(int(s) for s in stop_ids)
        for _ in range(max_new):
            logits, h = self.forward(self._context(seq))
            z = logits[0] / max(temperature, 1e-6)
            if top_k is not None and 0 < top_k < z.shape[0]:
                kth = np.sort(z)[-top_k]
                z = np.where(z >= kth, z, -np.inf)
            z = z - z.max()
            e = np.exp(z)
            p = e / e.sum()
            tok = int(rng.choice(len(p), p=p))
            dists.append(p)
            hiddens.append(h[0].copy())
            out.append(tok)
            seq.append(tok)
            if tok in stop:
                break
        return out, dists, hiddens

    def greedy_generate(self, ids: Sequence[int], max_new: int = 20,
                        stop_ids: Sequence[int] = ()) -> list[int]:
        """贪心解码：作为「读数者」之一，用于估计可交换性 E。"""
        seq = list(ids)
        out: list[int] = []
        stop = set(int(s) for s in stop_ids)
        for _ in range(max_new):
            p = self.next_probs(seq)
            tok = int(np.argmax(p))
            out.append(tok)
            seq.append(tok)
            if tok in stop:
                break
        return out

    # ------------------------------------------------------------ 词表扩张
    def grow_vocab(self, n_new: int, seed: int = 0) -> None:
        """新增 n 个 token 的嵌入与输出行。学习新知识时调用。"""
        if n_new <= 0:
            return
        rng = np.random.default_rng(seed)
        V, emb, hid = self.vocab_size, self.cfg.emb, self.cfg.hidden
        self.p["E"] = np.vstack([self.p["E"], rng.normal(0.0, 0.1, (n_new, emb))])
        self.p["W2"] = np.hstack([self.p["W2"], rng.normal(0.0, np.sqrt(2.0 / hid), (hid, n_new))])
        self.p["b2"] = np.concatenate([self.p["b2"], np.zeros(n_new)])
        for buf in (self._m, self._v):
            buf["E"] = np.vstack([buf["E"], np.zeros((n_new, emb))])
            buf["W2"] = np.hstack([buf["W2"], np.zeros((hid, n_new))])
            buf["b2"] = np.concatenate([buf["b2"], np.zeros(n_new)])
        self.cfg.vocab_size = V + n_new

    # ------------------------------------------------------------ 持久化
    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"p_{k}": v.copy() for k, v in self.p.items()}

    def save(self, path: Path, extra: dict[str, object] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.state_dict())
        meta = asdict(self.cfg)
        meta["steps_trained"] = self.steps_trained
        meta["extra"] = extra or {}
        path.with_suffix(".json").write_text(
            __import__("json").dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "NPLM":
        jpath = path.with_suffix(".json")
        if not path.exists() or not jpath.exists():
            raise ModelNotReadyError(f"模型文件缺失：{path} 或 {jpath}")
        import json

        meta = json.loads(jpath.read_text(encoding="utf-8"))
        cfg = NPLMConfig(**{k: meta[k] for k in ("vocab_size", "ctx", "emb", "hidden", "seed")})
        model = cls(cfg)
        with np.load(path) as data:
            for k in list(model.p):
                if f"p_{k}" in data:
                    model.p[k] = np.asarray(data[f"p_{k}"], dtype=np.float64)
        model.steps_trained = int(meta.get("steps_trained", 0))
        return model

    def __repr__(self) -> str:
        return (
            f"NPLM(V={self.vocab_size}, ctx={self.ctx}, emb={self.cfg.emb}, "
            f"hidden={self.hidden}, params={self.num_params():,})"
        )


# ------------------------------------------------------------------ 辅助
def build_supervised_arrays(
    pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    ctx: int,
    prompt_weight: float = 0.0,
    eos_id: int | None = None,
    eos_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 (prompt, answer) 对转成监督样本。

    answer 位置权重 1，prompt 位置权重 prompt_weight（默认 0）——
    这就是对话后训练的目标函数：学会「看到问题后该说什么」。

    prompt_weight > 0 时顺带把提问本身也建模进去：学会一条事实之后，
    再看到同样的问题，模型对「这句话」的惊异度也会下降。缺口信号的
    自洽性依赖这一点，否则学完了问题依然「陌生」。
    """
    X: list[list[int]] = []
    Y: list[int] = []
    W: list[float] = []
    for prompt_ids, answer_ids in pairs:
        stream = list(prompt_ids) + list(answer_ids)
        start = 1 if prompt_weight > 0 else len(prompt_ids)
        for t in range(start, len(stream)):
            lo = t - ctx
            window = stream[max(0, lo) : t]
            if len(window) < ctx:
                window = [BOS] * (ctx - len(window)) + window
            token = int(stream[t])
            w = 1.0 if t >= len(prompt_ids) else float(prompt_weight)
            if eos_id is not None and token == eos_id and t >= len(prompt_ids):
                # 学会「说完就停」：不加权的话模型会在答案后面继续编下一段问答，
                # 表现为答案正确却 U 居高不下（候选长度参差）。
                w *= float(eos_weight)
            X.append(window)
            Y.append(token)
            W.append(w)
    if not X:
        return (
            np.zeros((0, ctx), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
        )
    return (np.asarray(X, dtype=np.int64), np.asarray(Y, dtype=np.int64),
            np.asarray(W, dtype=np.float64))
