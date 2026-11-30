"""命令行入口。

  uont pretrain [--force]     预训练，建立基本学习能力
  uont ask "问题" [--learn]   单次问答（含主动提问判定）
  uont chat                   交互对话；不确定时自动去问外部 AI 并立刻学会
  uont selftrain [-n N]       自我训练闭环
  uont experiments            跑命题 2/6、度量交叉验证、三条反驳条件
  uont selfcheck              原文 §8 实现清单自检
  uont status                 查看模型、约束、自我建模状态
  uont demo                   端到端演示
  uont dict                   词典对照：突触场和加一平滑取最大
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__
from .config import Config
from .dialogue.format import normalize_answer
from .errors import TeacherError
from .experiments import run_all as run_experiments
from .monitor import self_consistency
from .runtime import build_runtime
from .selfcheck import format_report, run_all as run_selfcheck
from .training.corpus import load_curriculum
from .training.pretrain import pretrain as do_pretrain
from .training.selftrain import SelfTrainer


# ------------------------------------------------------------------ 输出
def hr(char: str = "-", n: int = 64) -> str:
    return char * n


def say(msg: str = "") -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------ 命令
def cmd_pretrain(cfg: Config, args: argparse.Namespace) -> int:
    bundle = do_pretrain(cfg, log=say) if args.force else build_runtime(cfg, say).bundle
    say(hr("="))
    say(f"模型就绪：{bundle.backend.model}")
    say(f"词表 {bundle.tokenizer.vocab_size} | 状态空间参照点 {bundle.x_ref.points.shape}")
    say(f"训练损失 {bundle.metrics.get('final_train_loss')} | 步数 {bundle.metrics.get('steps')}")
    return 0


def cmd_status(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    info = rt.pipeline.describe()
    say(hr("="))
    say(f"uont {__version__}")
    say(f"后端：{info['backend']}")
    say(f"约束：{info['constraints'] or '（空）'}")
    say(f"证据分层：{len(info['modules'])} 个模块")
    for m in info["modules"]:
        mark = "沙箱" if m["sandbox"] else "主输出"
        say(f"  - {m['module']:<24} {m['tier']} {m['tier_label']} [{mark}]")
    say(hr("-"))
    rep = rt.selfmodel.report()
    say(f"自我建模：问题 {rep['capability']['questions_seen']} 次，"
        f"独立回答 {rep['capability']['answered_alone']} 次，"
        f"提问 {rep['capability']['asked_teacher']} 次，已学事实 {len(rep['facts'])}")
    say(f"对话记忆：{len(rt.memory)} 条 | 沙箱事件：{len(rt.gate.sandbox_log)} 条")
    if rep["facts"]:
        say("已学知识：")
        for k, v in list(rep["facts"].items())[:10]:
            say(f"  - {k}: {v['value'][:40]} ({v['tier']}, 确认 {v['verifications']} 次)")
    return 0


def cmd_ask(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    q = args.question
    unk = rt.bundle.tokenizer.unknown_ratio(q)
    mem = rt.memory.retrieval_score(q)
    sc = self_consistency(lambda x: rt.pipeline.answer(x)[0].text, q, n_variants=2)
    ans, pol, l1 = rt.pipeline.answer(
        q, unk_ratio=unk, memory_score=mem, consistency=float(sc["score"])
    )
    say(f"复述一致性 {sc['score']:.3f}（换问法后答案的重叠度）")

    say(hr("="))
    say(f"问：{q}")
    say(hr("-"))
    say(f"候选凸集（{len(l1.candidates)} 个顶点）：")
    for c in l1.candidates.top(5):
        say(f"  · {c.text[:48]!r}  logp={c.logprob:.3f}")
    say(hr("-"))
    say(f"约束路径 {l1.resolution.path} | U {ans.U_before:.3f} -> {ans.U_after:.3f} | "
        f"μ={ans.mu:.3f} | E={ans.E:.3f} | 通道 {ans.channel}")
    say(f"层级跨度 U_σ：{ans.granularity}")
    say(ans.summary())
    say(hr("-"))

    if ans.decision.should_ask:
        say("【主动提问】" + "；".join(ans.decision.reasons))
        try:
            tans = rt.router.ask(q)
        except TeacherError as exc:
            say(f"教师不可用：{exc}")
            return 1
        answer = normalize_answer(tans.text)
        say(f"【教师 {tans.provider}】{answer}")
        if args.learn:
            replay = [p.as_tuple() for p in rt.corpus_pairs()[:8]]
            res = rt.tuner.learn_to_target([(q, answer)], replay_pairs=replay)
            say(f"【后训练】召回 {res.recall_before:.2f} -> {res.recall_after:.2f}，"
                f"损失 {res.loss_before:.3f} -> {res.loss_after:.3f}，步数 {res.steps}")
            rt.memory.record(q, answer, provider=tans.provider, tier=tans.tier,
                             U=ans.U, E=ans.E, asked_teacher=True, learned=True)
            from .dialogue.format import topic_of

            rt.selfmodel.learn(topic_of(q) or q[:12], answer)
            rt.save()
            say("已保存模型与记忆")
    else:
        say("【自答】模型认为可达集已足够闭合，无需外部输入")
    return 0


def cmd_chat(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    say(hr("="))
    say("uont 对话模式。命令：/stats  /self  /teacher <问题>  /auto on|off  /quit")
    say(hr("="))
    auto = True
    while True:
        try:
            line = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            say("\n再见。")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            break
        if line == "/stats":
            say(rt.pipeline.describe()["backend"].__repr__())
            continue
        if line == "/self":
            say(str(rt.selfmodel.report()))
            continue
        if line.startswith("/auto"):
            auto = line.split()[-1].lower() in ("on", "1", "true", "yes")
            say(f"自动学习：{'开' if auto else '关'}")
            continue
        if line.startswith("/teacher"):
            q = line[len("/teacher"):].strip()
            try:
                tans = rt.router.ask(q)
                say(f"【教师 {tans.provider}】{normalize_answer(tans.text)}")
            except TeacherError as exc:
                say(f"教师不可用：{exc}")
            continue

        q = line
        unk = rt.bundle.tokenizer.unknown_ratio(q)
        mem = rt.memory.retrieval_score(q)
        sc = self_consistency(lambda x: rt.pipeline.answer(x)[0].text, q, n_variants=2)
        ans, _, l1 = rt.pipeline.answer(
            q, unk_ratio=unk, memory_score=mem, consistency=float(sc["score"])
        )
        say(hr("-"))
        say(f"uont > {ans.text or '（无输出）'}")
        say(f"       U={ans.U:.3f} E={ans.E:.3f} 通道={ans.channel} 候选={len(l1.candidates)}")
        if not ans.decision.should_ask:
            continue
        say("【主动提问】" + "；".join(ans.decision.reasons))
        try:
            tans = rt.router.ask(q)
        except TeacherError as exc:
            say(f"教师不可用：{exc}")
            continue
        answer = normalize_answer(tans.text)
        say(f"【教师 {tans.provider}】{answer}")
        if auto:
            replay = [p.as_tuple() for p in rt.corpus_pairs()[:8]]
            res = rt.tuner.learn_to_target([(q, answer)], replay_pairs=replay)
            say(f"【已学会】召回 {res.recall_before:.2f} -> {res.recall_after:.2f}"
                f"（步数 {res.steps}，新增词表 {res.new_tokens}）")
            rt.memory.record(q, answer, provider=tans.provider, tier=tans.tier,
                             U=ans.U, E=ans.E, asked_teacher=True, learned=True)
            from .dialogue.format import topic_of

            rt.selfmodel.learn(topic_of(q) or q[:12], answer)
            rt.save()
    rt.save()
    return 0


def cmd_selftrain(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    curriculum = load_curriculum(cfg.project_root)
    if not curriculum:
        say("课程为空：请检查 data/knowledge/questions.json")
        return 1
    trainer = SelfTrainer(
        pipeline=rt.pipeline,
        tuner=rt.tuner,
        router=rt.router,
        memory=rt.memory,
        selfmodel=rt.selfmodel,
        cfg=cfg,
        replay_pairs=[p.as_tuple() for p in rt.corpus_pairs()[:40]],
        probe=rt.probe(),
        corpus_text=rt.corpus_text,
        log=say,
    )
    say(hr("="))
    say(f"自我训练：{args.rounds or cfg.get('selftrain.rounds')} 轮")
    report = trainer.run(curriculum, rounds=args.rounds)
    paths = report.save(rt.artifacts)
    rt.save()
    say(hr("="))
    say(report.to_markdown())
    say(hr("-"))
    say(f"报告已写入 {paths['md']}")
    return 0


def cmd_experiments(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    rep = run_experiments(rt.pipeline, log=say)
    out = rt.artifacts / "experiments_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rep.to_markdown(), encoding="utf-8")
    say(hr("="))
    say(rep.to_markdown())
    say(hr("-"))
    say(f"报告已写入 {out}")
    return 0


def cmd_selfcheck(cfg: Config, args: argparse.Namespace) -> int:
    rt = build_runtime(cfg, say)
    results = run_selfcheck(rt.pipeline)
    say(format_report(results))
    return 0 if all(r.ok for r in results) else 1


def cmd_demo(cfg: Config, args: argparse.Namespace) -> int:
    from .demo import run_demo

    return run_demo(cfg, rounds=args.rounds, log=say)


def cmd_duel(cfg: Config, args: argparse.Namespace) -> int:
    """对话对撞台：同一句问题，突触场与 Transformer 各答一次。"""
    from .domain.duelweb import serve

    return serve(cfg.project_root, host=args.host, port=args.port,
                 steps=args.steps, log=say)


def cmd_graded(cfg: Config, args: argparse.Namespace) -> int:
    """突触场：泛化 / 漂移 / 信任 三组实验，一次跑完并落一份报告。"""
    from .domain.gradedbench import (
        corruption_markdown,
        corruption_run,
        drift_markdown,
        drift_run,
        format_markdown,
        run as bench_run,
    )
    from .domain.gradedbench import build_corpus_from_repo, scale_markdown, scale_run
    from .domain.gradedtrain import compare as train_compare
    from .domain.gradedtrain import markdown as train_markdown

    corpus_dir = cfg.path("project.data_dir", "data") / "corpus"
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(corpus_dir.glob("*.txt")))
    if not corpus.strip():
        say("语料为空：请检查 data/corpus/")
        return 1

    say(hr("="))
    say("[1/4] 泛化对照：精确查表 / 突触场" + (" / 小 Transformer" if args.transformer else ""))
    bench = bench_run(corpus, with_transformer=args.transformer, log=say)
    say(format_markdown(bench))

    say(hr("="))
    say("[2/4] 早期信任的代价：污染输入能否被纠正")
    trust = corruption_run(log=say)
    say(corruption_markdown(trust))

    say(hr("="))
    say("[3/4] 渴望知识：非平稳流")
    drift = drift_run(log=say)
    say(drift_markdown(drift))

    scale = None
    if args.scale:
        say(hr("="))
        say("[5/5] 规模曲线（真实文本，50k → 450k）")
        scale = scale_run(build_corpus_from_repo(cfg.project_root), steps=600, log=say)
        say(scale_markdown(scale))

    trained = None
    if args.train:
        say(hr("="))
        say("[4/4] 在线训练（真实语料，自监督即反馈）")
        trained = train_compare(corpus, passes=args.passes, limit=args.limit, log=say)
        say(train_markdown(trained))
    else:
        say("[4/4] 跳过在线训练（加 --train 开启）")

    out = cfg.path("project.artifacts_dir") / "graded_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "# 突触场实验报告",
        "",
        format_markdown(bench),
        "",
        corruption_markdown(trust),
        "",
        drift_markdown(drift),
    ]
    if scale:
        parts += ["", scale_markdown(scale)]
    if trained:
        parts += ["", train_markdown(trained)]
    out.write_text("\n".join(parts), encoding="utf-8")
    say(hr("-"))
    say(f"报告已写入 {out}")
    return 0


def cmd_web(cfg: Config, args: argparse.Namespace) -> int:
    from .webui import serve

    return serve(cfg, host=args.host, port=args.port, log=say)


def cmd_dict(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dictbench import serve

    return serve(host=args.host, port=args.port, log=say)


def cmd_dict_train(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dictdata import TASK_DIR, write_split
    from .domain.dicttransformer import train

    if args.rebuild or not (TASK_DIR / "train.jsonl").is_file():
        write_split(log=say)
    train(log=say, epochs=args.epochs, batch=args.batch)
    return 0


def cmd_dict_transformer(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dictserve import serve_transformer

    return serve_transformer(host=args.host, port=args.port, log=say)


def cmd_dict_field(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dictserve import serve_field

    return serve_field(host=args.host, port=args.port, log=say)


def cmd_lesson_train(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dicttransformer import train
    from .domain.lessons import TASK_DIR, write_lesson_split

    if args.rebuild or not (TASK_DIR / "train.jsonl").is_file():
        write_lesson_split(log=say)
    train(
        task_dir=TASK_DIR,
        log=say,
        epochs=args.epochs,
        dropout=args.dropout,
        max_src=40,
        max_tgt=40,
    )
    return 0


def cmd_lesson(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.lessons import serve

    return serve(host=args.host, port=args.port, log=say)


def cmd_dialog_train(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dialog import TASK_DIR
    from .domain.dicttransformer import train
    from .domain.manifest import train_file

    train_file(limit=args.limit or None, sample_pairs=args.sample, log=say)
    train(
        task_dir=TASK_DIR,
        log=say,
        epochs=args.epochs,
        batch=64,
        dropout=0.1,
        max_src=64,
        max_tgt=36,
        limit=args.sample,
        max_seconds=args.seconds,
    )
    return 0


def cmd_dialog(cfg: Config, args: argparse.Namespace) -> int:
    from .domain.dialog import serve

    return serve(host=args.host, port=args.port, log=say)


# ------------------------------------------------------------------ 参数
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="uont", description="不确定性本体论的可计算实现")
    p.add_argument("--config", default=None, help="配置文件路径（默认 config/default.toml）")
    p.add_argument("--version", action="version", version=f"uont {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("pretrain", help="预训练基础语言能力")
    sp.add_argument("--force", action="store_true", help="强制重新训练")

    sub.add_parser("status", help="查看模型与自我建模状态")

    sp = sub.add_parser("ask", help="单次问答")
    sp.add_argument("question")
    sp.add_argument("--learn", action="store_true", help="得到教师答案后立即后训练")

    sub.add_parser("chat", help="交互对话")

    sp = sub.add_parser("selftrain", help="自我训练闭环")
    sp.add_argument("-n", "--rounds", type=int, default=None)

    sub.add_parser("experiments", help="跑可检验预言与反驳条件")
    sub.add_parser("selfcheck", help="原文 §8 实现清单自检")

    sp = sub.add_parser("demo", help="端到端演示")
    sp.add_argument("-n", "--rounds", type=int, default=2)

    sp = sub.add_parser("web", help="启动本地网页对话界面")
    sp.add_argument("--port", type=int, default=8777)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("dict", help="词典对照：突触场和加一平滑取最大")
    sp.add_argument("--port", type=int, default=8788)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("dict-train", help="用同一批词典训练 Transformer")
    sp.add_argument("--epochs", type=int, default=None)
    sp.add_argument("--batch", type=int, default=None)
    sp.add_argument("--rebuild", action="store_true", help="重新划分训练集和验证集")

    sp = sub.add_parser("dict-transformer", help="启动 Transformer 词典查询")
    sp.add_argument("--port", type=int, default=8791)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("dict-field", help="启动突触场词典查询")
    sp.add_argument("--port", type=int, default=8792)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("lesson-train", help="用公有领域课文训练接句")
    sp.add_argument("--rebuild", action="store_true")
    sp.add_argument("--epochs", type=int, default=16)
    sp.add_argument("--dropout", type=float, default=0.0)

    sp = sub.add_parser("lesson", help="课文接句：突触场和 Transformer")
    sp.add_argument("--port", type=int, default=8795)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("dialog-train", help="用带上文的对话同时训练突触场和 Transformer")
    sp.add_argument("--limit", type=int, default=0, help="最多用多少段对话，0 表示文件里的全部")
    sp.add_argument("--sample", type=int, default=250_000)
    sp.add_argument("--epochs", type=int, default=4)
    sp.add_argument("--seconds", type=float, default=22 * 60)

    sp = sub.add_parser("dialog", help="中文对话：突触场和 Transformer")
    sp.add_argument("--port", type=int, default=8796)
    sp.add_argument("--host", default="127.0.0.1")

    sp = sub.add_parser("duel", help="对话对撞台：突触场 vs Transformer")
    sp.add_argument("--port", type=int, default=8797)
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--steps", type=int, default=300)

    sp = sub.add_parser("graded", help="突触场：泛化 / 信任 / 漂移 / 在线训练 / 规模曲线")
    sp.add_argument("--transformer", action="store_true", help="加入小 Transformer 对照（需 torch）")
    sp.add_argument("--scale", action="store_true", help="跑规模曲线（50k->450k 字，含 Transformer）")
    sp.add_argument("--train", action="store_true", help="跑真实语料的在线训练对照")
    sp.add_argument("--passes", type=int, default=2)
    sp.add_argument("--limit", type=int, default=9000)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = Config.load(args.config)
    handlers = {
        "pretrain": cmd_pretrain,
        "status": cmd_status,
        "ask": cmd_ask,
        "chat": cmd_chat,
        "selftrain": cmd_selftrain,
        "experiments": cmd_experiments,
        "selfcheck": cmd_selfcheck,
        "demo": cmd_demo,
        "web": cmd_web,
        "dict": cmd_dict,
        "dict-train": cmd_dict_train,
        "dict-transformer": cmd_dict_transformer,
        "dict-field": cmd_dict_field,
        "lesson-train": cmd_lesson_train,
        "lesson": cmd_lesson,
        "dialog-train": cmd_dialog_train,
        "dialog": cmd_dialog,
        "graded": cmd_graded,
        "duel": cmd_duel,
    }
    return handlers[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
