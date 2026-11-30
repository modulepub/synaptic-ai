"""端到端演示：一条问题走完四层，然后自己发现自己不懂，去问，学会，再变强。

运行：python run.py demo
"""

from __future__ import annotations

from typing import Callable

from .config import Config
from .runtime import build_runtime
from .selfcheck import format_report, run_all as run_selfcheck
from .training.corpus import load_curriculum
from .training.selftrain import SelfTrainer


def _hr(ch: str = "-", n: int = 66) -> str:
    return ch * n


def run_demo(cfg: Config, rounds: int = 2, log: Callable[[str], None] = print) -> int:
    rt = build_runtime(cfg, log)
    pipeline = rt.pipeline

    log(_hr("="))
    log("不确定性本体论 · 可计算实现演示")
    log(_hr("="))
    info = pipeline.describe()["backend"]
    log(f"模型：{info}")
    log(f"词表：{rt.bundle.tokenizer.vocab_size} | 参照点：{rt.bundle.x_ref.points.shape} | "
        f"度量：{rt.cfg.get('span.metric')}")
    log("")

    # ---------------------------------------------------------------- 第一幕
    log(_hr("-"))
    log("第一幕　一次推理的完整链路（层 0 -> 层 1 -> 层 2 -> 层 3）")
    log(_hr("-"))
    curriculum = load_curriculum(cfg.project_root)
    probe_q = curriculum[0].question if curriculum else "什么是跨度？"
    ans, pol, l1 = pipeline.answer(probe_q)
    log(f"问：{probe_q}")
    log(f"层0 候选凸集：{len(l1.candidates)} 个顶点（P(S) 的极点数）")
    for c in l1.candidates.top(4):
        log(f"     · {c.text[:44]!r}  logp={c.logprob:.3f}")
    log(f"层1 约束路径：{l1.resolution.path}（约束 {len(pipeline.registry)} 条）")
    log(f"层2 跨度 U：{ans.U_before:.4f} -> {ans.U_after:.4f}（约束闭合降低跨度）"
        f" | 物质化 μ={ans.mu:.4f} | 可交换性 E={ans.E:.4f}")
    log(f"    事件宽度 sup[P̄−P̲]={ans.width:.4f} | 通道={ans.channel}")
    log(f"层3 层级跨度 U_σ：{ans.granularity}")
    log(f"不确定度判定：{'需要外部输入' if ans.decision.should_ask else '自认足够确定'}")
    for r in ans.decision.reasons:
        log(f"     ! {r}")
    log("")

    # ---------------------------------------------------------------- 第二幕
    log(_hr("-"))
    log("第二幕　不懂就问，然后自我训练")
    log(_hr("-"))
    trainer = SelfTrainer(
        pipeline=pipeline,
        tuner=rt.tuner,
        router=rt.router,
        memory=rt.memory,
        selfmodel=rt.selfmodel,
        cfg=cfg,
        replay_pairs=[p.as_tuple() for p in rt.corpus_pairs()[:40]],
        probe=rt.probe(),
        corpus_text=rt.corpus_text,
        log=log,
    )
    report = trainer.run(curriculum, rounds=rounds)
    paths = report.save(rt.artifacts)
    rt.save()
    log("")
    log(report.to_markdown())
    log("")

    # ---------------------------------------------------------------- 第三幕
    log(_hr("-"))
    log("第三幕　实现正确性自检（原文 §8）")
    log(_hr("-"))
    checks = run_selfcheck(pipeline)
    log(format_report(checks))
    ok = all(c.ok for c in checks)
    log("")
    log(_hr("="))
    log(f"演示完成：自检 {'全部通过' if ok else '存在失败项'}；报告 {paths['md']}")
    log(_hr("="))
    return 0 if ok else 1
