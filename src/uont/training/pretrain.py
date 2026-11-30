"""预训练：让系统先具备基本学习能力。

两路数据：

* 理论文本 -> 连续语言建模（学会术语分布与句法）；
* 种子问答 -> 对话格式建模（学会「问：...答：...」的条件分布）。

产出四个工件（artifacts/）：model.npz / model.json / tokenizer.json / span_ref.npz / metrics.json。
其中 span_ref.npz 是状态空间 X 的参照点集——跨度 U = diam(S)/diam(X) 的分子分母都靠它。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config
from ..nn.nplm import NPLM, NPLMConfig, build_supervised_arrays
from ..nn.tokenizer import EOS, Tokenizer
from ..ontology.state_space import StateSpace
from ..model.backend import LocalNPBackend
from .corpus import QAPair, build_corpus, load_pairs


@dataclass
class Bundle:
    backend: LocalNPBackend
    tokenizer: Tokenizer
    x_ref: StateSpace
    metrics: dict


# ------------------------------------------------------------------ 数组
def text_arrays(tokenizer: Tokenizer, text: str, ctx: int,
                max_samples: int = 24000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = tokenizer.encode(text)
    if len(ids) <= ctx:
        return (np.zeros((0, ctx), dtype=np.int64), np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float64))
    X = np.stack([ids[i : i + ctx] for i in range(len(ids) - ctx)])
    Y = np.asarray(ids[ctx:], dtype=np.int64)
    W = np.ones(len(Y), dtype=np.float64)
    if len(X) > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(X), size=max_samples, replace=False))
        X, Y, W = X[idx], Y[idx], W[idx]
    return X, Y, W


def pair_arrays(tokenizer: Tokenizer, pairs: list[QAPair], ctx: int
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ..dialogue.format import render_prompt

    enc = []
    for p in pairs:
        prompt_ids = tokenizer.encode(render_prompt(p.question))
        answer_ids = tokenizer.encode(p.answer) + [EOS]
        enc.append((prompt_ids, answer_ids))
    return build_supervised_arrays(enc, ctx)


# ------------------------------------------------------------------ 参照点
def build_span_reference(tokenizer: Tokenizer, model: NPLM, text: str, ctx: int,
                         n: int = 256, seed: int = 0) -> np.ndarray:
    ids = tokenizer.encode(text)
    rng = np.random.default_rng(seed)
    if len(ids) <= ctx + 1:
        raise ValueError("语料过短，无法建立状态空间参照")
    starts = rng.integers(0, len(ids) - ctx, size=n)
    feats = []
    for s in starts:
        window = ids[int(s) : int(s) + ctx]
        feats.append(model.last_hidden(window))
    return np.stack(feats, axis=0)


# ------------------------------------------------------------------ 训练
def pretrain(cfg: Config, log: Callable[[str], None] = print) -> Bundle:
    t0 = time.perf_counter()
    root = cfg.project_root
    ctx = int(cfg.get("model.ctx", 6))
    text = build_corpus(root)
    pairs = load_pairs(root)
    if not text.strip():
        raise RuntimeError("语料为空：请检查 data/corpus/")

    tokenizer = Tokenizer.fit(
        [text] + [p.question + p.answer for p in pairs],
        max_vocab=int(cfg.get("model.max_vocab", 4000)),
        min_freq=int(cfg.get("model.min_freq", 1)),
    )
    log(f"[pretrain] 语料 {len(text):,} 字符 / {len(pairs)} 问答对 / 词表 {tokenizer.vocab_size}")

    Xt, Yt, Wt = text_arrays(tokenizer, text, ctx, seed=int(cfg.get("model.seed", 0)))

    # 先按「问答对」切分训练/验证，再复制训练对——
    # 反过来的话同一个问答对会同时落进训练集与验证集，验证集就失去意义。
    rng = np.random.default_rng(int(cfg.get("model.seed", 0)))
    idx = rng.permutation(len(pairs))
    n_val = int(len(pairs) * float(cfg.get("pretrain.val_ratio", 0.05))) if len(pairs) >= 20 else 0
    n_val = max(4, n_val) if len(pairs) >= 40 else n_val
    val_pairs = [pairs[i] for i in idx[:n_val]]
    train_pairs = [pairs[i] for i in idx[n_val:]]

    Xp, Yp, Wp = pair_arrays(tokenizer, train_pairs, ctx)
    # 对话格式需要过采样：文本样本量远大于问答样本量
    repeat = int(cfg.get("pretrain.pair_repeat", 10))
    if len(Xp):
        Xp, Yp, Wp = (np.tile(Xp, (repeat, 1)), np.tile(Yp, repeat), np.tile(Wp, repeat))

    n_total = len(Xt) + len(Xp)
    log(f"[pretrain] 监督样本 {n_total:,}（文本 {len(Xt):,} + 问答 {len(Xp):,}）"
        f" | 训练对 {len(train_pairs)} 验证对 {len(val_pairs)}")

    val = pair_arrays(tokenizer, val_pairs, ctx) if val_pairs else None
    if val is not None and len(val[0]) == 0:
        val = None

    X = np.concatenate([Xt, Xp], axis=0) if len(Xp) else Xt
    Y = np.concatenate([Yt, Yp], axis=0) if len(Xp) else Yt
    W = np.concatenate([Wt, Wp], axis=0) if len(Xp) else Wt

    model = NPLM(
        NPLMConfig(
            vocab_size=tokenizer.vocab_size,
            ctx=ctx,
            emb=int(cfg.get("model.emb", 32)),
            hidden=int(cfg.get("model.hidden", 96)),
            seed=int(cfg.get("model.seed", 0)),
        )
    )
    log(f"[pretrain] 模型 {model}")

    def on_epoch(rec: dict) -> None:
        msg = f"[pretrain] epoch {rec['epoch']:>2} train_loss={rec['train_loss']:.4f} ppl={rec['perplexity']:.2f}"
        if "val_loss" in rec:
            msg += f" val_loss={rec['val_loss']:.4f}"
        log(msg)

    hist = model.fit_arrays(
        X, Y, W,
        epochs=int(cfg.get("pretrain.epochs", 12)),
        batch_size=int(cfg.get("pretrain.batch_size", 64)),
        lr=float(cfg.get("pretrain.lr", 0.02)),
        clip=float(cfg.get("pretrain.clip", 5.0)),
        seed=int(cfg.get("model.seed", 0)),
        val=val,
        log=on_epoch,
    )

    # ---- 格式对齐阶段：只在问答样本上继续训练，让「问：..答：..」成为强条件分布
    align_epochs = int(cfg.get("pretrain.align_epochs", 0))
    align_loss = None
    if align_epochs > 0 and len(Xp):
        log(f"[pretrain] 格式对齐：{align_epochs} 个 epoch（仅在问答样本上）")
        align = model.fit_arrays(
            Xp, Yp, Wp,
            epochs=align_epochs,
            batch_size=64,
            lr=float(cfg.get("pretrain.lr", 0.02)) * 0.6,
            clip=float(cfg.get("pretrain.clip", 5.0)),
            seed=int(cfg.get("model.seed", 0)) + 7,
            val=val,
            log=lambda rec: log(
                f"[pretrain] align {rec['epoch']:>2} loss={rec['train_loss']:.4f}"
                + (f" val={rec.get('val_loss'):.4f}" if rec.get("val_loss") is not None else "")
            ),
        )
        align_loss = align.get("loss")

    # 标定「已知问题」的惊异度分布：这是主动提问的缺口信号来源
    from ..novelty import NoveltyCalibration

    calib = NoveltyCalibration.fit(model, tokenizer, [p.question for p in pairs])
    log(f"[pretrain] 惊异度标定：mean={calib.mean:.3f} std={calib.std:.3f} "
        f"p95={calib.p95:.3f}（n={calib.n}）")

    ref = build_span_reference(tokenizer, model, text, ctx,
                               n=int(cfg.get("span.x_reference_size", 256)),
                               seed=int(cfg.get("model.seed", 0)))
    x_ref = StateSpace.from_arrays(ref)
    metrics = {
        "vocab_size": tokenizer.vocab_size,
        "params": model.num_params(),
        "samples": int(n_total),
        "pairs": len(pairs),
        "corpus_chars": len(text),
        "epochs": hist.get("epochs"),
        "final_train_loss": hist.get("loss"),
        "align_loss": align_loss,
        "novelty": calib.as_dict(),
        "history": hist.get("history", []),
        "steps": model.steps_trained,
        "x_ref_points": int(ref.shape[0]),
        "x_ref_diameter": round(x_ref.diameter(), 6),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    bundle = Bundle(backend=LocalNPBackend(model, tokenizer), tokenizer=tokenizer,
                    x_ref=x_ref, metrics=metrics)
    save_bundle(bundle, cfg)
    log(f"[pretrain] 完成：{metrics['duration_sec']}s，模型已写入 {cfg.path('project.artifacts_dir')}")
    return bundle


# ------------------------------------------------------------------ 持久化
def artifact_paths(cfg: Config) -> dict[str, Path]:
    d = cfg.path("project.artifacts_dir")
    return {
        "model": d / "model.npz",
        "tokenizer": d / "tokenizer.json",
        "span_ref": d / "span_ref.npz",
        "metrics": d / "metrics.json",
    }


def save_bundle(bundle: Bundle, cfg: Config) -> None:
    paths = artifact_paths(cfg)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    bundle.backend.model.save(paths["model"])
    bundle.tokenizer.save(paths["tokenizer"])
    np.savez_compressed(paths["span_ref"], points=bundle.x_ref.points)
    paths["metrics"].write_text(
        json.dumps(bundle.metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_bundle(cfg: Config) -> Bundle | None:
    paths = artifact_paths(cfg)
    if not all(p.exists() for p in paths.values()):
        return None
    model = NPLM.load(paths["model"])
    tokenizer = Tokenizer.load(paths["tokenizer"])
    with np.load(paths["span_ref"]) as data:
        points = np.asarray(data["points"], dtype=np.float64)
    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    return Bundle(
        backend=LocalNPBackend(model, tokenizer),
        tokenizer=tokenizer,
        x_ref=StateSpace.from_arrays(points),
        metrics=metrics,
    )


def ensure_bundle(cfg: Config, log: Callable[[str], None] = print, force: bool = False) -> Bundle:
    if not force:
        bundle = load_bundle(cfg)
        if bundle is not None:
            log(f"[pretrain] 复用已有模型（词表 {bundle.tokenizer.vocab_size}，"
                f"{bundle.backend.model.num_params():,} 参数）")
            return bundle
    return pretrain(cfg, log=log)
