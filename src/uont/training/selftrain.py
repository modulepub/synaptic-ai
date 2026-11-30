"""自我训练闭环：不知道 -> 主动去问别的 AI -> 学会 -> 变强。

一轮的形状：

    课程问题 q
      -> 本地回答（层 0..3），得到 U、E、候选凸集
      -> 不确定度监测器判定：需要外部输入
      -> 教师路由提问（OpenAI 兼容接口 / 离线知识库）
      -> 答案入库（T2），并写进自我建模
      -> 对话后训练：参数更新（含模板增广 + replay）
      -> 复测：U 下降、答案召回上升、探针损失下降

这不是「RLHF」，也不需要人类标注：驱动它的是框架自己的不确定度量 U 与 E。
原文意义上，它做的事是**把 R 极的剩余自由度通过约束生成变成 B 极的已闭合维度**。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..config import Config
from ..dialogue.memory import Memory
from ..dialogue.teacher import TeacherRouter
from ..errors import TeacherError
from ..evidence import Tier
from ..layers.layer3_selfmodel import SelfModel
from ..layers.pipeline import OntologyPipeline
from ..monitor import self_consistency
from ..ontology.state_space import StateSpace
from .corpus import QAPair, synthetic_variants
from .pretrain import build_span_reference
from .sft import DialogueFineTuner


@dataclass
class RoundRecord:
    round: int
    question: str
    asked: bool
    provider: str
    answer: str
    U_before: float
    E_before: float
    channel_before: str
    U_after: float
    recall_before: float
    recall_after: float
    loss_before: float
    loss_after: float
    new_tokens: int
    steps: int
    reasons: list[str] = field(default_factory=list)
    error: str = ""
    surprisal_before: float = 0.0
    surprisal_after: float = 0.0
    gap_before: float = 0.0
    gap_after: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "round": self.round,
            "question": self.question,
            "asked": self.asked,
            "provider": self.provider,
            "answer": self.answer,
            "U_before": round(self.U_before, 4),
            "E_before": round(self.E_before, 4),
            "channel_before": self.channel_before,
            "U_after": round(self.U_after, 4),
            "recall_before": round(self.recall_before, 4),
            "recall_after": round(self.recall_after, 4),
            "loss_before": round(self.loss_before, 4),
            "loss_after": round(self.loss_after, 4),
            "new_tokens": self.new_tokens,
            "steps": self.steps,
            "surprisal_before": round(self.surprisal_before, 3),
            "surprisal_after": round(self.surprisal_after, 3),
            "gap_before": round(self.gap_before, 3),
            "gap_after": round(self.gap_after, 3),
            "reasons": self.reasons,
            "error": self.error,
        }


@dataclass
class SelfTrainReport:
    rounds: list[RoundRecord] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------ 视图
    def to_markdown(self) -> str:
        lines = ["# 自我训练报告", ""]
        s = self.summary
        lines += [
            f"- 轮次：{s.get('rounds', 0)}（提问 {s.get('asked', 0)} 次，成功学习 {s.get('learned', 0)} 次）",
            f"- 平均跨度 U：{s.get('U_before_mean', 0):.4f} -> {s.get('U_after_mean', 0):.4f}"
            f"（Δ {s.get('U_delta', 0):+.4f}）",
            f"- 平均惊异度（缺口信号）：{s.get('surprisal_before_mean', 0):.3f} -> "
            f"{s.get('surprisal_after_mean', 0):.3f} nats/token",
            f"- 平均缺口评分：{s.get('gap_before_mean', 0):.2f} -> {s.get('gap_after_mean', 0):.2f}",
            f"- 平均答案召回：{s.get('recall_before_mean', 0):.4f} -> {s.get('recall_after_mean', 0):.4f}",
            f"- 探针损失：{s.get('probe_loss_before', float('nan')):.4f} -> "
            f"{s.get('probe_loss_after', float('nan')):.4f}",
            f"- 参数更新步数：{s.get('steps', 0)}；新增词表 token：{s.get('new_tokens', 0)}",
            "",
            "| # | 问题 | 提问 | 来源 | 惊异度前 | 惊异度后 | 召回前 | 召回后 | 新词 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in self.rounds:
            if r.error:
                lines.append(f"| {r.round} | {r.question[:18]} | 失败 | {r.error[:16]} | - | - | - | - | - |")
                continue
            lines.append(
                f"| {r.round} | {r.question[:18]} | {'是' if r.asked else '否'} | {r.provider[:18]} | "
                f"{r.surprisal_before:.2f} | {r.surprisal_after:.2f} | "
                f"{r.recall_before:.2f} | {r.recall_after:.2f} | {r.new_tokens} |"
            )
        lines += ["", "## 逐轮说明", ""]
        for r in self.rounds:
            if r.error:
                lines.append(f"- 第 {r.round} 轮：{r.question} -> 失败：{r.error}")
                continue
            trig = "；".join(r.reasons) if r.reasons else "（模型自认足够确定）"
            lines.append(f"- 第 {r.round} 轮：{r.question} -> 触发：{trig}")
            lines.append(f"  - 教师（{r.provider}）回答：{r.answer}")
            lines.append(
                f"  - 惊异度 {r.surprisal_before:.2f} -> {r.surprisal_after:.2f} nats/token，"
                f"缺口评分 {r.gap_before:.2f} -> {r.gap_after:.2f}，"
                f"答案召回 {r.recall_before:.2f} -> {r.recall_after:.2f}，"
                f"交叉熵 {r.loss_before:.3f} -> {r.loss_after:.3f}"
            )
        return "\n".join(lines)

    def save(self, out_dir: Path) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        jp = out_dir / "selftrain_report.json"
        mp = out_dir / "selftrain_report.md"
        jp.write_text(
            json.dumps(
                {"rounds": [r.as_dict() for r in self.rounds], "summary": self.summary},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
        mp.write_text(self.to_markdown(), encoding="utf-8")
        return {"json": jp, "md": mp}


class SelfTrainer:
    def __init__(
        self,
        pipeline: OntologyPipeline,
        tuner: DialogueFineTuner,
        router: TeacherRouter,
        memory: Memory,
        selfmodel: SelfModel,
        cfg: Config,
        replay_pairs: Sequence[tuple[str, str]] = (),
        probe: Sequence[QAPair] = (),
        corpus_text: str = "",
        log: Callable[[str], None] = print,
    ) -> None:
        self.pipeline = pipeline
        self.tuner = tuner
        self.router = router
        self.memory = memory
        self.selfmodel = selfmodel
        self.cfg = cfg
        self.replay_pairs = list(replay_pairs)
        self.probe = list(probe)
        self.corpus_text = corpus_text
        self.log = log

    # ------------------------------------------------------------ 单轮
    def _one_round(self, idx: int, qa: QAPair) -> RoundRecord:
        q = qa.question
        unk = self.pipeline.backend.tokenizer.unknown_ratio(q)
        mem = self.memory.retrieval_score(q)
        sc = self_consistency(lambda x: self.pipeline.answer(x)[0].text, q, n_variants=2)
        ans, pol, _ = self.pipeline.answer(
            q, unk_ratio=unk, memory_score=mem, consistency=float(sc["score"])
        )

        rec = RoundRecord(
            round=idx, question=q, asked=False, provider="", answer="",
            U_before=ans.U, E_before=ans.E, channel_before=ans.channel,
            U_after=ans.U, recall_before=0.0, recall_after=0.0,
            loss_before=float("nan"), loss_after=float("nan"),
            new_tokens=0, steps=0, reasons=list(ans.decision.reasons),
            surprisal_before=ans.surprisal, surprisal_after=ans.surprisal,
            gap_before=ans.gap, gap_after=ans.gap,
        )
        self.log(
            f"[selftrain] 轮 {idx} 问：{q}\n"
            f"           本地尝试：{ans.text!r} | U={ans.U:.3f} E={ans.E:.3f} "
            f"惊异度={ans.surprisal:.2f} 缺口评分={ans.gap:.2f} 通道={ans.channel} "
            f"| 需提问={'是' if ans.decision.should_ask else '否'}"
        )

        asked = ans.decision.should_ask or self.memory.find(q) is None
        if asked and not ans.decision.should_ask:
            rec.reasons.append(
                "主动核对：自认确定，但记忆中无该问题的闭合记录（按 7.5 做一次违反尝试）"
            )
        if not asked:
            self.selfmodel.observe(q, ans.text, ans.U, ans.E, learned=False, asked=False)
            self.memory.record(q, ans.text, provider="self", U=ans.U, E=ans.E)
            rec.answer = ans.text
            rec.recall_after = rec.recall_before
            rec.loss_after = rec.loss_before
            self.log("           模型自认可答，跳过提问")
            return rec

        # ---------- 主动提问 ----------
        try:
            tans = self.router.ask(q)
        except TeacherError as exc:
            rec.error = str(exc)
            self.log(f"           教师不可用：{exc}")
            return rec

        from ..dialogue.format import normalize_answer

        answer = normalize_answer(tans.text)
        rec.asked = True
        rec.provider = tans.provider
        rec.answer = answer
        self.log(f"           教师（{tans.provider}）回答：{answer}")

        pair = (q, answer)
        before = self.tuner.evaluate([pair])
        rec.recall_before = float(before["recall"])
        rec.loss_before = float(before["loss"])

        # ---------- 数据增广 + 对话后训练 ----------
        variants = synthetic_variants(qa, n=2)
        train_pairs = [pair] + [v.as_tuple() for v in variants if v.answer]
        res = self.tuner.learn_to_target(train_pairs, replay_pairs=self.replay_pairs)
        rec.new_tokens = res.new_tokens
        rec.steps = res.steps
        after = self.tuner.evaluate([pair])
        rec.recall_after = float(after["recall"])
        rec.loss_after = float(after["loss"])

        # ---------- 复测：U 是否下降 ----------
        unk2 = self.pipeline.backend.tokenizer.unknown_ratio(q)
        ans2, _, _ = self.pipeline.answer(
            q, unk_ratio=unk2, memory_score=self.memory.retrieval_score(q)
        )
        rec.U_after = ans2.U
        rec.surprisal_after = ans2.surprisal
        rec.gap_after = ans2.gap
        self.log(
            f"           学习完成：召回 {rec.recall_before:.2f}->{rec.recall_after:.2f}，"
            f"惊异度 {rec.surprisal_before:.2f}->{rec.surprisal_after:.2f}，"
            f"缺口评分 {rec.gap_before:.2f}->{rec.gap_after:.2f}，"
            f"新增词表 {res.new_tokens}，步数 {res.steps}"
        )

        # ---------- 记忆与自我建模 ----------
        ep = self.memory.record(
            q, answer, provider=tans.provider, tier=tans.tier,
            U=ans.U, E=ans.E, asked_teacher=True, learned=True,
        )
        topic = SelfModel._topic(q)
        if topic:
            self.selfmodel.learn(topic, answer, tier=Tier.T2)
        self.selfmodel.observe(q, answer, ans2.U, ans2.E, learned=True, asked=True)
        # 结构因果通路：自我建模提出约束（T3，只进沙箱）
        self.selfmodel.propose_constraints(q, answer)
        self._last_episode = ep
        return rec

    # ------------------------------------------------------------ 全流程
    def run(self, curriculum: Sequence[QAPair], rounds: int | None = None) -> SelfTrainReport:
        n = int(rounds if rounds is not None else self.cfg.get("selftrain.rounds", 4))
        report = SelfTrainReport()
        t0 = time.perf_counter()
        probe_before = self._probe_metrics()

        queue = list(curriculum)
        if not queue:
            self.log("[selftrain] 课程为空：请检查 data/knowledge/questions.json")

        for i in range(n):
            if not queue:
                break
            qa = queue[i % len(queue)]
            try:
                rec = self._one_round(i + 1, qa)
            except Exception as exc:  # 单轮失败不应中断闭环
                rec = RoundRecord(
                    round=i + 1, question=qa.question, asked=False, provider="", answer="",
                    U_before=0.0, E_before=0.0, channel_before="", U_after=0.0,
                    recall_before=0.0, recall_after=0.0, loss_before=float("nan"),
                    loss_after=float("nan"), new_tokens=0, steps=0, error=f"{type(exc).__name__}: {exc}",
                )
                self.log(f"[selftrain] 第 {i + 1} 轮异常：{exc}")
            report.rounds.append(rec)

        probe_after = self._probe_metrics()
        done = [r for r in report.rounds if not r.error]
        U_b = [r.U_before for r in done]
        U_a = [r.U_after for r in done]
        report.summary = {
            "rounds": len(report.rounds),
            "asked": sum(1 for r in done if r.asked),
            "learned": sum(1 for r in done if r.asked and r.steps > 0),
            "U_before_mean": float(np.mean(U_b)) if U_b else 0.0,
            "U_after_mean": float(np.mean(U_a)) if U_a else 0.0,
            "U_delta": float(np.mean(U_a) - np.mean(U_b)) if U_b else 0.0,
            "surprisal_before_mean": float(np.mean([r.surprisal_before for r in done])) if done else 0.0,
            "surprisal_after_mean": float(np.mean([r.surprisal_after for r in done])) if done else 0.0,
            "gap_before_mean": float(np.mean([r.gap_before for r in done])) if done else 0.0,
            "gap_after_mean": float(np.mean([r.gap_after for r in done])) if done else 0.0,
            "recall_before_mean": float(np.mean([r.recall_before for r in done])) if done else 0.0,
            "recall_after_mean": float(np.mean([r.recall_after for r in done])) if done else 0.0,
            "steps": sum(r.steps for r in report.rounds),
            "new_tokens": sum(r.new_tokens for r in report.rounds),
            "probe_loss_before": probe_before.get("loss", float("nan")),
            "probe_loss_after": probe_after.get("loss", float("nan")),
            "probe_recall_before": probe_before.get("recall", float("nan")),
            "probe_recall_after": probe_after.get("recall", float("nan")),
            "duration_sec": round(time.perf_counter() - t0, 2),
            "teacher_calls": len(self.router.history),
        }
        # 参数更新后重建状态空间参照，让 U 的度量与模型同步
        self._refresh_x_ref()
        return report

    # ------------------------------------------------------------ 内部
    def _probe_metrics(self) -> dict[str, float]:
        if not self.probe:
            return {}
        pairs = [p.as_tuple() for p in self.probe[: int(self.cfg.get("selftrain.probe_size", 12))]]
        return self.tuner.evaluate(pairs)

    def _refresh_x_ref(self) -> None:
        if not self.corpus_text:
            return
        try:
            ref = build_span_reference(
                self.pipeline.backend.tokenizer,
                self.pipeline.backend.model,
                self.corpus_text,
                self.pipeline.backend.model.ctx,
                n=int(self.cfg.get("span.x_reference_size", 256)),
                seed=int(self.cfg.get("model.seed", 0)),
            )
            self.pipeline.set_x_ref(StateSpace.from_arrays(ref))
        except Exception as exc:  # 参照重建失败不阻断闭环
            self.log(f"[selftrain] 参照重建失败（沿用旧参照）：{exc}")
        # 参数更新后惊异度分布漂移，缺口信号需要重标定
        try:
            from ..novelty import NoveltyCalibration

            qs = [q for q, _ in self.replay_pairs] or [p.question for p in self.probe]
            calib = NoveltyCalibration.fit(
                self.pipeline.backend.model, self.pipeline.backend.tokenizer, qs
            )
            self.pipeline.set_novelty(calib)
            self.log(f"[selftrain] 惊异度重标定：mean={calib.mean:.3f} p95={calib.p95:.3f}")
        except Exception as exc:
            self.log(f"[selftrain] 重标定失败（沿用旧标定）：{exc}")
