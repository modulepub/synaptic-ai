"""运行时装配：把配置、模型、管线、记忆、自我建模、教师、后训练器装到一起。

CLI 与 demo 共用此模块，避免各自重写一遍接线。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Config
from .dialogue.memory import Memory
from .dialogue.teacher import TeacherRouter, build_teacher_router
from .evidence import EvidenceGate
from .layers.layer3_selfmodel import SelfModel
from .layers.pipeline import OntologyPipeline
from .novelty import NoveltyCalibration
from .training.corpus import QAPair, build_corpus, load_pairs, load_probe
from .training.pretrain import Bundle, ensure_bundle, save_bundle
from .training.sft import DialogueFineTuner


@dataclass
class Runtime:
    cfg: Config
    bundle: Bundle
    pipeline: OntologyPipeline
    memory: Memory
    selfmodel: SelfModel
    tuner: DialogueFineTuner
    router: TeacherRouter
    gate: EvidenceGate
    corpus_text: str

    # ------------------------------------------------------------ 路径
    @property
    def artifacts(self) -> Path:
        return self.cfg.path("project.artifacts_dir")

    @property
    def memory_path(self) -> Path:
        return self.artifacts / "memory.jsonl"

    @property
    def selfmodel_path(self) -> Path:
        return self.artifacts / "selfmodel.json"

    @property
    def teacher_log(self) -> Path:
        return self.cfg.path("project.logs_dir") / "teacher.jsonl"

    # ------------------------------------------------------------ 持久化
    def save(self) -> None:
        if self.pipeline.novelty is not None:
            self.bundle.metrics["novelty"] = self.pipeline.novelty.as_dict()
        save_bundle(self.bundle, self.cfg)
        self.memory.save(self.memory_path)
        self.selfmodel.save(self.selfmodel_path)
        self.gate.dump_sandbox(self.cfg.path("project.logs_dir") / "sandbox.jsonl")

    def corpus_pairs(self) -> list[QAPair]:
        return load_pairs(self.cfg.project_root)

    def probe(self) -> list[QAPair]:
        return load_probe(self.cfg.project_root, limit=int(self.cfg.get("selftrain.probe_size", 12)))


def build_runtime(cfg: Config, log: Callable[[str], None] = print, force_pretrain: bool = False) -> Runtime:
    cfg.ensure_dirs()
    bundle = ensure_bundle(cfg, log=log, force=force_pretrain)
    gate = EvidenceGate()
    selfmodel = SelfModel(gate=gate)
    novelty = NoveltyCalibration.from_dict(bundle.metrics.get("novelty"))
    if novelty is None:
        # 旧工件没有标定信息时，用种子问题即时标定一遍（以免缺口信号失效）
        questions = [p.question for p in load_pairs(cfg.project_root)]
        novelty = NoveltyCalibration.fit(bundle.backend.model, bundle.tokenizer, questions)
        bundle.metrics["novelty"] = novelty.as_dict()
        log(f"[runtime] 即时标定惊异度：mean={novelty.mean:.3f} p95={novelty.p95:.3f}")
    pipeline = OntologyPipeline(
        bundle.backend, bundle.x_ref, cfg, gate=gate, selfmodel=selfmodel, novelty=novelty
    )
    artifacts = cfg.path("project.artifacts_dir")
    memory = Memory(
        artifacts / "memory.jsonl",
        seed_questions=[p.question for p in load_pairs(cfg.project_root)],
    )
    selfmodel_path = artifacts / "selfmodel.json"
    selfmodel.load(selfmodel_path)
    tuner = DialogueFineTuner(bundle.backend, cfg, seed=int(cfg.get("model.seed", 0)))
    router = build_teacher_router(cfg, log_path=cfg.path("project.logs_dir") / "teacher.jsonl")
    return Runtime(
        cfg=cfg,
        bundle=bundle,
        pipeline=pipeline,
        memory=memory,
        selfmodel=selfmodel,
        tuner=tuner,
        router=router,
        gate=gate,
        corpus_text=build_corpus(cfg.project_root),
    )
