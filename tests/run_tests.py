"""uont 测试套件（零依赖，直接运行）。

    python tests/run_tests.py            # 全部
    python tests/run_tests.py span       # 只跑名字含 span 的用例

覆盖三层：本体层纪律、可计算量的数学性质、训练闭环是否真的让参数变好。
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uont.config import Config
from uont.dialogue.format import normalize_answer, render_prompt
from uont.dialogue.memory import Memory
from uont.dialogue.teacher import (
    LocalKnowledgeTeacher,
    MockTeacher,
    OpenAICompatTeacher,
    TeacherRouter,
)
from uont.errors import CausalLeakError, DomainMutationError, TeacherError, TierViolation
from uont.evidence import EvidenceGate, SandboxSession, Tier
from uont.layers.layer3_selfmodel import SelfModel
from uont.layers.pipeline import OntologyPipeline
from uont.model.backend import LocalNPBackend
from uont.nn.nplm import NPLM, NPLMConfig, build_supervised_arrays
from uont.nn.tokenizer import BOS, EOS, Tokenizer
from uont.ontology.constraint import ConstraintRegistry, keyword_constraint
from uont.ontology.credal import CredalSet
from uont.ontology.domain import CompositionGraph, Layer, ManifestDomain
from uont.ontology.exchange import jaccard, mean_exchangeability, monotone_nonincreasing, spearman
from uont.ontology.span import measure_candidates, measure_span
from uont.ontology.state_space import GridSigma, StateSpace, diameter, level_span
from uont.ontology.types import Candidate, CandidateSet
from uont.selfcheck import run_all as run_selfcheck
from uont.domain.field import SynapseField, scale_report
from uont.training.sft import DialogueFineTuner

TESTS: list = []


def test(fn):
    TESTS.append(fn)
    return fn


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ 工具
def tiny_tokenizer() -> Tokenizer:
    texts = ["问：什么是跨度？答：可达集直径与状态空间直径之比。", "答：约束是裁剪算子。"]
    return Tokenizer.fit(texts, max_vocab=64)


def tiny_backend(vocab: int = 64, ctx: int = 4, seed: int = 0) -> LocalNPBackend:
    tok = tiny_tokenizer()
    while tok.vocab_size < vocab:
        tok.add_tokens([f"x{tok.vocab_size}"])
    model = NPLM(NPLMConfig(vocab_size=tok.vocab_size, ctx=ctx, emb=8, hidden=12, seed=seed))
    return LocalNPBackend(model, tok)


def dummy_candidates(n: int = 6, dim: int = 8, vocab: int = 16, spread: float = 1.0,
                     seed: int = 0) -> list[Candidate]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = np.abs(rng.normal(0, 1, vocab))
        d /= d.sum()
        out.append(
            Candidate(text=f"候选{i}", ids=(i,), dist=d,
                      hidden=rng.normal(0, spread, dim), logprob=-float(i))
        )
    return out


def tiny_pipeline(fake_uniform: bool = True) -> OntologyPipeline:
    backend = tiny_backend()
    rng = np.random.default_rng(0)
    x_ref = StateSpace.from_arrays(rng.normal(0, 1, (64, backend.model.hidden)))
    cfg = Config({"layer0": {"k": 3, "max_new": 3, "temperature": 0.9}, "model": {"seed": 0}})
    return OntologyPipeline(backend, x_ref, cfg)


# ------------------------------------------------------------------ 本体层
@test
def test_domain_immutable():
    d = ManifestDomain()
    assert d is ManifestDomain(), "Ω 应当是单例"
    assert d.has_state is False
    try:
        d.anything = 1
    except DomainMutationError:
        pass
    else:
        raise AssertionError("Ω 竟然允许写入")
    try:
        del d.has_state
    except DomainMutationError:
        pass
    else:
        raise AssertionError("Ω 竟然允许删除属性")


@test
def test_composition_and_causal_leak():
    g = CompositionGraph()
    g.add_node("Ω", Layer.ONTIC)
    g.add_node("layer0", Layer.IN_DOMAIN)
    rel = g.compose("Ω", "layer0")
    assert rel.temporal is False
    g.cause("layer0", "layer0")
    try:
        g.cause("Ω", "layer0")
    except CausalLeakError:
        pass
    else:
        raise AssertionError("跨层因果没有被拒绝")
    assert g.violations() == []


@test
def test_composition_definition():
    c = ManifestDomain().constitute("Ω", "domain")
    assert c.holds(depends=True, temporal=False, explains=True)
    assert not c.holds(depends=True, temporal=True, explains=True)
    assert not c.holds(depends=False, temporal=False, explains=True)


# ------------------------------------------------------------------ 约束
@test
def test_constraint_monotone():
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("c1", ["候选1"]))
    reg.add(keyword_constraint("c2", ["候选1", "候选2"]))
    assert reg.is_monotone(dummy_candidates(10), trials=32)


@test
def test_constraint_does_not_mutate_candidates():
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("c", ["候选2"]))
    cands = dummy_candidates(6)
    snapshot = [(c.text, c.ids, c.hidden.copy()) for c in cands]
    kept = reg.filter(cands).kept
    assert len(kept) == 1 and kept[0].text == "候选2"
    for before, after in zip(snapshot, cands):
        assert before[0] == after.text and before[1] == after.ids
        assert np.allclose(before[2], after.hidden)


@test
def test_objectivity_score():
    reg = ConstraintRegistry()
    c = keyword_constraint("c", ["x"])
    reg.add(c)
    neutral = reg.objectivity("c")
    assert approx(neutral, 0.5), neutral
    for _ in range(10):
        reg.record_violation("c", broke=False)
    hard = reg.objectivity("c")
    for _ in range(5):
        reg.record_violation("c", broke=True)
    softer = reg.objectivity("c")
    assert hard > 0.9 > softer, (neutral, hard, softer)


@test
def test_conflict_paths():
    # 路径 A：两条约束互斥，但幸存候选仍满足一条高客观度约束
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("a", ["候选0"]))
    reg.add(keyword_constraint("b", ["候选5"]))
    for _ in range(20):
        reg.record_violation("a", broke=False)
    res = reg.resolve(dummy_candidates(6), allow_repair=True)
    assert res.path in ("A", "B")
    assert res.kept, "冲突消解后可达集不应为空"

    # 路径 B：没有任何候选满足任何约束 -> 只能新增应急构造
    reg2 = ConstraintRegistry()
    reg2.add(keyword_constraint("a", ["不存在的文本"]))
    res2 = reg2.resolve(dummy_candidates(6), allow_repair=True)
    assert res2.path == "B", res2.path
    assert res2.added and res2.added[0].is_repair
    assert res2.added[0].tier is Tier.T3
    assert res2.added[0].gap_id


@test
def test_repair_is_gap_dependent():
    # 单条约束不接受任何候选 -> 缺口出现 -> 路径 B 生成应急构造
    reg = ConstraintRegistry()
    reg.add(keyword_constraint("gap", ["不存在的文本"]))
    cands = dummy_candidates(6)
    res = reg.resolve(cands, allow_repair=True)
    assert res.path == "B", res.path
    repair = res.added[0]
    verdict = reg.classify_repair(cands, repair.id, "gap")
    assert verdict["gap_dependent"] is True, verdict
    assert verdict["classification"] == "repair"
    removed = reg.prune_repairs(repair.gap_id)
    assert repair.id in removed


# ------------------------------------------------------------------ 跨度
@test
def test_span_endpoints():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (100, 6))
    point = measure_span(X[:1], X)
    assert point.U == 0.0 and point.mu == 1.0
    full = measure_span(X, X)
    assert approx(full.U, 1.0, 1e-9), full.U
    half = measure_span(X[:10], X)
    assert 0.0 < half.U < 1.0
    assert approx(half.mu, 1.0 - half.U)


@test
def test_span_monotone_in_inclusion():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (80, 5))
    small = measure_span(X[:5], X).U
    large = measure_span(X[:40], X).U
    assert small <= large + 1e-12, (small, large)


@test
def test_measure_candidates_sup_combines():
    cs = CandidateSet(prompt="p", candidates=dummy_candidates(5, spread=0.01), vocab_size=16)
    span = measure_candidates(cs, StateSpace.from_arrays(np.random.default_rng(0).normal(0, 5, (40, 8))))
    assert span.combine == "sup"
    assert approx(span.U, max(span.u_hidden, span.u_tv)), span.as_dict()
    assert 0.0 <= span.U <= 1.0


@test
def test_coarse_graining_monotone():
    """命题 6：σ' 细于 σ ⇒ U_σ' ≥ U_σ（构造性例子）。

    S 是两个紧簇，二者在 levels=2 时落在同一粗块里（U_σ=0），
    细化后分到不同块，直径恢复，U_σ 随之上升。
    """
    rng = np.random.default_rng(2)
    X = StateSpace.from_arrays(rng.uniform(0, 1, (300, 4)))
    S = StateSpace.from_arrays(
        np.vstack([rng.normal(0.12, 0.01, (8, 4)), rng.normal(0.38, 0.01, (8, 4))])
    )
    spans = [level_span(S, X, GridSigma.build(X.points, levels=lv)) for lv in (2, 4, 8, 16, 32)]
    assert spans[0] == 0.0, spans
    assert all(spans[i] >= spans[i - 1] - 1e-9 for i in range(1, len(spans))), spans
    assert spans[-1] <= 1.0


# ------------------------------------------------------------------ 凸集
@test
def test_credal_bounds():
    p = np.array([0.7, 0.2, 0.1])
    q = np.array([0.1, 0.2, 0.7])
    cs = CredalSet(np.stack([p, q]))
    ev = np.array([True, False, False])
    assert approx(cs.upper(ev), 0.7)
    assert approx(cs.lower(ev), 0.1)
    assert approx(cs.width(ev), 0.6)
    single = CredalSet(p)
    assert single.is_singleton() and single.sup_width() == 0.0
    assert single.total_variation_diameter() == 0.0
    assert approx(cs.total_variation_diameter(), 0.6)
    assert cs.endpoint_check()["endpoint_ok"]


# ------------------------------------------------------------------ 可交换性
@test
def test_exchangeability():
    assert approx(jaccard({1, 2}, {2, 3}), 1 / 3)
    assert jaccard(set(), set()) == 1.0
    same = mean_exchangeability([{1, 2}, {1, 2}, {1, 2}])
    assert approx(same, 1.0)
    diff = mean_exchangeability([{1, 2}, {3, 4}])
    assert approx(diff, 0.0)


@test
def test_spearman_and_monotone_check():
    assert approx(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert approx(spearman([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)
    verdict = monotone_nonincreasing([0.1, 0.4, 0.7, 0.9], [0.95, 0.7, 0.5, 0.2])
    assert verdict["supported"] is True, verdict
    bad = monotone_nonincreasing([0.1, 0.4, 0.7, 0.9], [0.2, 0.4, 0.7, 0.95])
    assert bad["supported"] is False


# ------------------------------------------------------------------ 证据分层
@test
def test_evidence_gate():
    gate = EvidenceGate()
    gate.register("t1.mod", Tier.T1)
    gate.register("t3.mod", Tier.T3)
    assert gate.can_drive_output("t1.mod")
    assert not gate.can_drive_output("t3.mod")
    try:
        gate.require_output("t3.mod")
    except TierViolation:
        pass
    else:
        raise AssertionError("T3 模块竟然可以主导输出")
    try:
        gate.register("bad", Tier.T3, sandbox=False)
    except TierViolation:
        pass
    else:
        raise AssertionError("T3 竟然可以在沙箱外注册")
    with SandboxSession(gate=gate, module="t3.mod") as box:
        box.emit({"x": 1})
    assert gate.sandbox_log


# ------------------------------------------------------------------ 模型
@test
def test_tokenizer_roundtrip():
    tok = tiny_tokenizer()
    text = "问：什么是跨度？"
    assert tok.decode(tok.encode(text)) == text
    assert tok.encode(text)[0] == tok.stoi["问"]
    added = tok.add_tokens(["龘"])
    assert added and tok.decode(tok.encode("龘")) == "龘"
    assert tok.unknown_ratio("测试某不存在的字") >= 0.0


@test
def test_gradients_are_correct():
    tok = tiny_tokenizer()
    m = NPLM(NPLMConfig(vocab_size=tok.vocab_size, ctx=4, emb=6, hidden=7, seed=3))
    rng = np.random.default_rng(0)
    X = rng.integers(0, tok.vocab_size, size=(5, 4))
    Y = rng.integers(0, tok.vocab_size, size=(5,))
    loss, grads = m.loss_and_grads(X, Y)

    def numeric(key, idx, eps=1e-5):
        orig = m.p[key][idx]
        m.p[key][idx] = orig + eps
        lp, _ = m.loss_and_grads(X, Y)
        m.p[key][idx] = orig - eps
        lm, _ = m.loss_and_grads(X, Y)
        m.p[key][idx] = orig
        return (lp - lm) / (2 * eps)

    worst = 0.0
    for key in ("E", "W1", "b1", "W2", "b2"):
        flat = grads[key].ravel()
        for _ in range(3):
            i = int(rng.integers(0, flat.size))
            idx = np.unravel_index(i, grads[key].shape)
            num = numeric(key, idx)
            worst = max(worst, abs(num - flat[i]) / max(1e-8, abs(num) + abs(flat[i])))
    assert worst < 1e-5, worst


@test
def test_training_reduces_loss():
    tok = tiny_tokenizer()
    m = NPLM(NPLMConfig(vocab_size=tok.vocab_size, ctx=4, emb=16, hidden=24, seed=1))
    text = "约束是裁剪算子。" * 20
    ids = tok.encode(text)
    X = np.stack([ids[i : i + 4] for i in range(len(ids) - 4)])
    Y = np.array(ids[4:])
    before = m.evaluate(X, Y)
    m.fit_arrays(X, Y, epochs=6, batch_size=32, lr=0.03, seed=0)
    after = m.evaluate(X, Y)
    assert after < before * 0.7, (before, after)


@test
def test_supervised_mask_only_answers():
    pairs = [([1, 2, 3], [4, 5])]
    X, Y, W = build_supervised_arrays(pairs, ctx=3)
    assert len(Y) == 2, "只应在答案的 2 个位置上产生监督"
    assert np.all(W == 1.0)


@test
def test_sft_learns_new_pair():
    backend = tiny_backend()
    cfg = Config({"selftrain": {"epochs": 12, "lr": 0.03, "replay": 0.0}})
    tuner = DialogueFineTuner(backend, cfg, seed=0)
    pair = ("太阳系有几颗行星？", "8颗。")
    res = tuner.learn([pair], epochs=12, lr=0.03, replay_weight=0.0)
    assert res.loss_after < res.loss_before, (res.loss_before, res.loss_after)
    assert res.steps > 0


# ------------------------------------------------------------------ 教师
@test
def test_local_knowledge_teacher():
    t = LocalKnowledgeTeacher(kb_dir=ROOT / "data" / "knowledge")
    assert t.available()
    ans = t.ask("珠穆朗玛峰的海拔是多少？")
    assert "8848" in ans.text, ans.text
    assert ans.tier == "T2"
    try:
        t.ask("今天天气不错而且我心情很好")
    except TeacherError:
        pass


@test
def test_teacher_router_fallback():
    good = MockTeacher({"跨度": "可达集直径比。"})
    router = TeacherRouter([good])
    ans = router.ask("什么是跨度？")
    assert ans.provider == "mock" and "直径" in ans.text
    empty = TeacherRouter([])
    try:
        empty.ask("任意问题")
    except TeacherError:
        pass
    else:
        raise AssertionError("没有教师时应当报错")


@test
def test_http_teacher():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            _ = json.loads(self.rfile.read(n) or b"{}")
            payload = json.dumps(
                {"choices": [{"message": {"content": "约6371公里。"}}], "usage": {"total_tokens": 9}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        teacher = OpenAICompatTeacher(
            f"http://127.0.0.1:{srv.server_address[1]}", "test-key", "stub", timeout=5
        )
        ans = teacher.ask("地球半径")
        assert "6371" in ans.text and ans.provider.startswith("openai")
    finally:
        srv.shutdown()
    assert not OpenAICompatTeacher("http://x", "", "m").available()


# ------------------------------------------------------------------ 管线
@test
def test_pipeline_invariant():
    pipe = tiny_pipeline()
    pipe.registry.add(keyword_constraint("c", ["a"]))
    ans, pol, l1 = pipe.answer("什么是跨度？")
    assert ans.U_after <= ans.U_before + 1e-9, (ans.U_before, ans.U_after)
    assert 0.0 <= ans.U <= 1.0 and approx(ans.mu, 1.0 - ans.U, 1e-9)
    assert isinstance(ans.decision.should_ask, bool)
    assert ans.evidence, "证据分层快照不应为空"


@test
def test_pipeline_tier_isolation():
    pipe = tiny_pipeline()
    assert pipe.gate.can_drive_output("layer0.candidates")
    assert not pipe.gate.can_drive_output("layer1.repair")
    assert not pipe.gate.can_drive_output("layer3.constraint_gen")
    assert pipe.graph.violations() == []


@test
def test_selfmodel_and_proposals():
    gate = EvidenceGate()
    gate.register("layer3.constraint_gen", Tier.T3, sandbox=True)
    sm = SelfModel(gate=gate)
    sm.observe("什么是跨度？", "可达集直径比。", 0.8, 0.2, asked=True)
    sm.learn("跨度", "可达集直径比。")
    assert sm.knows("跨度")
    props = sm.propose_constraints("什么是跨度？", "可达集直径比。")
    assert props and all(p.tier is Tier.T3 for p in props)
    assert gate.sandbox_log, "T3 提案必须落进沙箱日志"
    rep = sm.report()
    assert rep["capability"]["asked_teacher"] == 1


@test
def test_memory_and_consistency():
    mem = Memory()
    mem.record("什么是跨度？", "可达集直径比。", asked_teacher=True, learned=True)
    assert mem.retrieval_score("什么是跨度？") == 1.0
    assert mem.find("什么是跨度？") is not None
    assert mem.learned_pairs()
    from uont.monitor import self_consistency

    same = self_consistency(lambda q: "可达集直径比。", "什么是跨度？", n_variants=2)
    assert approx(same["score"], 1.0), same
    diff = self_consistency(lambda q: q[-3:], "什么是跨度？", n_variants=2)
    assert diff["score"] < 0.5


@test
def test_selftrain_round_learns():
    backend = tiny_backend()
    rng = np.random.default_rng(0)
    x_ref = StateSpace.from_arrays(rng.normal(0, 1, (64, backend.model.hidden)))
    cfg = Config(
        {
            "layer0": {"k": 2, "max_new": 3, "temperature": 0.9},
            "selftrain": {"epochs": 14, "lr": 0.03, "replay": 0.0},
            "ask": {"span_threshold": 0.01, "exchange_threshold": 0.99,
                    "consistency_threshold": 0.99},
        }
    )
    pipe = OntologyPipeline(backend, x_ref, cfg)
    tuner = DialogueFineTuner(backend, cfg, seed=0)
    router = TeacherRouter([MockTeacher({"行星": "8颗。"})])
    memory = Memory()
    sm = SelfModel(gate=pipe.gate)
    from uont.training.corpus import QAPair
    from uont.training.selftrain import SelfTrainer

    trainer = SelfTrainer(pipe, tuner, router, memory, sm, cfg, replay_pairs=(), probe=())
    report = trainer.run([QAPair("太阳系有几颗行星？", "8颗。")], rounds=1)
    assert report.rounds and not report.rounds[0].error, report.rounds[0]
    r = report.rounds[0]
    assert r.asked, "阈值被压低后应当触发提问"
    assert r.recall_after >= r.recall_before
    assert len(memory) == 1 and memory.learned_pairs()


@test
def test_selfcheck_all_pass():
    results = run_selfcheck(tiny_pipeline())
    failed = [r.item for r in results if not r.ok]
    assert not failed, failed


@test
def test_normalize_answer():
    assert normalize_answer("答：约6371公里。\n问：还有吗？") == "约6371公里。"
    long = "很长的答案。" * 40
    out = normalize_answer(long, max_chars=40)
    assert len(out) <= 41, len(out)
    assert render_prompt("什么是跨度") == "问：什么是跨度？\n答："


# ------------------------------------------------------------------ 突触场
@test
def test_synapse_stable_read_writes_back_without_setting_freedom():
    field = SynapseField()
    field.fit("钢印", "自由", 3)
    before = field.total("钢印")
    got = field.read("钢印")
    assert got.given and got.state == "stable" and got.word == "自由"
    assert got.rho is not None and got.rho >= 2 / 3
    assert got.freedom is None and got.wrote_back
    assert field.total("钢印") == before + 1
    again = field.read("钢印", write_back=False)
    assert again.word == "自由" and again.probabilities["自由"] == 1.0


@test
def test_synapse_rest_lifts_positive_edge():
    field = SynapseField()
    field.fit("问", "稳", 4)
    field.counts["问"]["噪"] = 4
    field.high_entropy.add("噪")
    before = field.read("问", write_back=False)
    assert before.given is False and before.word is None
    field.rest()
    after = field.read("问", write_back=False)
    assert after.given and after.word == "稳"
    assert field.counts["问"]["稳"] == 4
    assert field.counts["问"]["噪"] == 2
    held = field.total("问")
    muted = field.read("问", write_back=True)
    assert field.resting and muted.wrote_back is False
    assert field.total("问") == held


@test
def test_synapse_large_mode_does_not_record_talk():
    field = SynapseField(mode="large")
    field.fit("火", "痛", 3)
    before = field.total("火")
    got = field.read("火", write_back=True)
    assert got.given and got.word == "痛" and got.wrote_back is False
    assert field.counts["火"]["痛"] == before
    field.counts["火"]["愉悦"] = 1
    still = field.read("火", write_back=False)
    assert still.word == "痛" and field.counts["火"]["痛"] == before


@test
def test_synapse_same_word_two_structures():
    field = SynapseField()
    field.fit("钢印", "自由", 3)
    for alt in ("自由", "约束", "开放"):
        field.fit("尚未", alt, 1)
    locked = field.read("钢印", write_back=False)
    opened = field.read("尚未", write_back=False)
    assert locked.given and locked.state == "stable" and locked.freedom is None
    assert opened.state == "high_entropy" and opened.word is None and opened.given is False
    assert opened.rho is not None and locked.rho is not None and locked.rho > opened.rho
    assert set(opened.probabilities) == {"自由", "约束", "开放"}


@test
def test_synapse_high_entropy_is_not_handed_over():
    field = SynapseField()
    for alt in ("甲", "乙", "丙"):
        field.fit("或", alt, 1)
    reads = [field.read("或", write_back=False) for _ in range(5)]
    assert all(item.state == "high_entropy" and item.word is None and not item.wrote_back for item in reads)
    assert field.total("或") == 3
    missing = field.read("没见过", write_back=False)
    assert missing.state == "high_entropy" and missing.rho is None and missing.word is None


@test
def test_synapse_agreement_does_not_change_readout():
    field = SynapseField()
    field.fit("甲", "子", 4)
    field.fit("乙", "丑", 4)
    first = field.read("甲", write_back=False)
    field.read("甲", write_back=False)
    assert first.given and first.word == "子"
    assert field.agreement(0.5) == 1.0
    field.read("乙", write_back=False)
    assert field.agreement(0.5) == 1.0
    assert field.read("甲", write_back=False).word == "子"


@test
def test_dict_split_keeps_one_head_together():
    from uont.domain.dictdata import clip_gloss, group_and_split

    assert len(clip_gloss("甲" * 80)) == 64
    pairs = [("zh", "银行", f"释义{i}") for i in range(8)]
    pairs.append(("en", "bank", "a financial institution"))
    train, val = group_and_split(pairs)
    zh = [row for row in train + val if row[0] == "zh"]
    assert len(zh) == 6
    sides = {id(train) if row in train else id(val) for row in zh}
    assert len(sides) == 1
    assert all(row[1] == "银行" for row in zh)


@test
def test_dict_stratified_sample_keeps_proportions():
    from uont.domain.dictdata import stratified_sample

    rows = [("zh", str(i), "释") for i in range(90)] + [("en", str(i), "def") for i in range(10)]
    picked = stratified_sample(rows, 20, 7)
    assert len(picked) == 20
    assert len({row[0] for row in picked}) == 2
    assert sum(row[0] == "en" for row in picked) >= 1


@test
def test_lesson_clauses_chain_a_couplet():
    from uont.domain.lessons import clauses_of, pairs_of

    lines = clauses_of("床前明月光，疑是地上霜。举头望明月，低头思故乡。")
    assert lines[:2] == ["床前明月光", "疑是地上霜"]
    pairs = pairs_of("静夜思", lines)
    assert ("静夜思", "床前明月光") in pairs
    assert ("床前明月光", "疑是地上霜") in pairs
    from uont.domain.lessons import _NOTE

    cleaned = _NOTE.sub("", "春草明年绿，王孙归不归？(明年 一作：年年)")
    assert "一作" not in "".join(clauses_of(cleaned))


@test
def test_manifest_hands_over_only_stable_conduction():
    from uont.domain.manifest import Manifest

    locked = Manifest()
    locked.train([["晚安", "早安"]] * 3, log=lambda *_args: None)
    got = locked.conduct("晚安", write_back=False)
    assert "晚安" in {item["text"] for item in got["structures"]}
    assert got["state"] == "stable" and got["emitted"] == "早安"
    assert got["rho"] is not None and got["rho"] >= 2 / 3

    opened = Manifest()
    opened.train([["你好", "早安"]] * 3 + [["你好", "晚安"]] * 3, log=lambda *_args: None)
    spread = opened.conduct("你好", write_back=False)
    assert spread["state"] == "high_entropy" and spread["emitted"] == ""
    assert spread["rho"] is not None and spread["rho"] < 2 / 3
    assert {item["text"] for item in spread["lines"]} >= {"早安", "晚安"}
    again = opened.conduct("你好", write_back=False)
    assert again["lines"] == spread["lines"]

    missing = locked.conduct("𠀀", write_back=False)
    assert missing["state"] == "high_entropy" and missing["rho"] is None
    assert missing["emitted"] == "" and missing["lines"] == []
    assert missing["substrate"] == ["𠀀"]

    scoped = Manifest()
    scoped.train([["在吗", "在的", "睡了"]] * 3 + [["吃饭", "在的", "吃了"]] * 3, log=lambda *_args: None)
    sleep = scoped.conduct("在的", history=["在吗"], write_back=False)
    meal = scoped.conduct("在的", history=["吃饭"], write_back=False)
    assert sleep["state"] == "stable" and sleep["emitted"] == "睡了"
    assert meal["state"] == "stable" and meal["emitted"] == "吃了"
    assert "｜" in sleep["context"]
    distant = scoped.conduct("在的", history=["在吗", "哈哈"], write_back=False)
    assert distant["state"] == "stable" and distant["emitted"] == "睡了"
    assert "在吗" in distant["context"]
    recent = scoped.conduct("在的", history=["在吗", "吃饭"], write_back=False)
    assert recent["state"] == "high_entropy" and recent["emitted"] == ""
    scoped.synapses.fit("甲乙｜吃饭｜在的", "醒了", 3)
    deep = scoped.conduct("在的", history=["甲乙", "吃饭"], write_back=False)
    assert deep["state"] == "stable" and deep["emitted"] == "吃了"
    scoped.synapses.fit("哈哈｜在的", "睡了", 1)
    scoped.synapses.fit("哈哈｜在的", "吃了", 1)
    contested = scoped.conduct("在的", history=["在吗", "哈哈"], write_back=False)
    assert contested["emitted"] == "" and contested["state"] == "high_entropy"
    unseen = scoped.conduct("𠀀", history=["在吗", "在的"], write_back=False)
    assert unseen["state"] == "high_entropy" and unseen["rho"] is None and unseen["emitted"] == ""
    wide_prev = "甲" * 30
    wide_cur = "乙" * 30
    scoped.synapses.fit(f"{wide_prev}｜{wide_cur}", "成了", 4)
    wide = scoped.conduct(wide_cur, history=[wide_prev], write_back=False)
    assert wide["state"] == "stable" and wide["emitted"] == "成了"
    assert wide["context"] == f"{wide_prev}｜{wide_cur}"
    piece = Manifest()
    piece.synapses.fit("天气", "晴", 4)
    inner = piece.conduct("今天天气怎么样", write_back=False)
    assert inner["state"] == "stable" and inner["emitted"] == "晴"
    assert inner["context"] == "天气"


def test_dialog_joins_spaced_characters_into_turns():
    from uont.domain.dialog import pairs_of

    pairs = pairs_of(["你 好 呀", "我 很 好", "你 好 呀"])
    assert pairs[0] == ("你好呀", "我很好")
    assert ("我很好", "你好呀") in pairs


@test
def test_dict_compare_keeps_open_and_does_not_invent():
    from uont.domain.dictbench import Bank, ec_keys, lookup_bank

    assert "love" in ec_keys("to love")
    assert ec_keys("the") == []
    assert ec_keys("to") == []
    bank = Bank("ce", "汉英", "test")
    for gloss in ("to love", "affection", "to like"):
        bank.fit("爱", gloss)
    bank.fit("钢印", "自由")
    multi = lookup_bank(bank, "爱")
    assert multi["field"]["state"] == "high_entropy"
    assert len(multi["field"]["senses"]) == 3
    assert multi["trad"]["invented"] is False
    assert multi["trad"]["text"] in {"to love", "affection", "to like"}
    one = lookup_bank(bank, "钢印")
    assert one["field"]["state"] == "high_entropy"
    assert one["field"]["senses"][0]["text"] == "自由"
    assert one["field"]["transmissions"] == 1
    missing = lookup_bank(bank, "没见过")
    assert missing["field"]["state"] == "high_entropy"
    assert missing["field"]["senses"] == []
    assert missing["trad"]["invented"] is True
    assert missing["trad"]["text"]


@test
def test_synapse_scale_unseen_stays_empty():
    rows = scale_report(sizes=(20, 200), repeats=(1, 3))
    once = [row for row in rows if row.repeats == 1]
    thrice = [row for row in rows if row.repeats == 3]
    assert all(row.stable_exact == 0.0 and row.unseen_empty == 1.0 for row in once)
    assert all(row.stable_exact == 1.0 and row.open_kept == 1.0 and row.unseen_empty == 1.0 for row in thrice)
    assert thrice[-1].synapses > thrice[0].synapses


# ------------------------------------------------------------------ 入口
def main(argv: list[str]) -> int:
    pattern = argv[0] if argv else ""
    selected = [fn for fn in TESTS if pattern in fn.__name__]
    if not selected:
        print(f"没有匹配 {pattern!r} 的用例")
        return 2
    failures = 0
    for fn in selected:
        try:
            fn()
        except Exception as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}")
            print("      " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
        else:
            print(f"PASS  {fn.__name__}")
    print("-" * 52)
    print(f"{len(selected) - failures}/{len(selected)} 通过")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
