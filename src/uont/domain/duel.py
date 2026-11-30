"""对话对撞台：突触场 vs Transformer。

数据只有仓库自带的问答对（data/corpus 里的「问：… 答：…」），所以两边吃同一批、
同一套按问句哈希的留出切分。任务规模很小，结论只在这个规模上成立——
但它是**同数据、同留出、同评测**的，比拿两个不同任务各说各的强。

突触场     = 层级回退读出，问句为键、整句答案为一个「词」
Transformer = 字符级 encoder-decoder（2 层、d=64、beam=1 贪心）
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .graded import GradedField

QA_RE = re.compile(r"问：(.*?)\s*\n\s*答：(.*?)(?=\n\s*\n|\Z)", re.S)


@dataclass
class Pair:
    question: str
    answer: str


# 问句里的功能字不算内容：它们构成不了「与什么相邻」
_STOP = set(
    "的是什么呢吗吧啊呀了请解释说一下我你它这那有在和与就都也很会能要个之如何怎么为什么多少几颗"
    "？?，。、：；！! 「」“”‘’()（）"
)


def content_bigrams(question: str, limit: int = 6) -> list[str]:
    """相邻内容字组成的二元词。比单字具体得多：「意识」比「意/识」更能定位结构。"""
    clean = [ch for ch in question if ch not in _STOP and not ch.isspace()]
    out: list[str] = []
    for i in range(len(clean) - 1):
        bg = clean[i] + clean[i + 1]
        if bg not in out:
            out.append(bg)
    return out[:limit]


def content_terms(question: str, limit: int = 6) -> list[str]:
    """内容字，去重保序。结构从这些字长出来，而不是从「的/是/吗」长出来。"""
    out: list[str] = []
    for ch in question:
        if ch in _STOP or ch.isspace():
            continue
        if ch not in out:
            out.append(ch)
    return out[:limit]


def load_pairs(root: Path) -> list[Pair]:
    pairs: list[Pair] = []
    for p in sorted((root / "data" / "corpus").glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        for q, a in QA_RE.findall(text):
            q = q.strip()
            a = a.strip().replace("\n", " ")
            if q and a and len(a) <= 120:
                pairs.append(Pair(q, a))
    return pairs


def split(pairs: Sequence[Pair], rate: float = 0.2) -> tuple[list[Pair], list[Pair]]:
    train: list[Pair] = []
    held: list[Pair] = []
    for p in pairs:
        h = int(hashlib.sha1(p.question.encode("utf-8")).hexdigest()[:8], 16) % 1000
        (held if h < int(rate * 1000) else train).append(p)
    return train, held


# ------------------------------------------------------------------ 突触场
class OntologyModel:
    """突触场。

    两件事必须分开：
      1. **读出**：这一条问话是否已经收拢成结构（exact/backoff）；
      2. **回应**：即使没有结构，也要对这条问话本身作出回应，而不是退回一句全局先验。

    没有结构时的回应叫 echo：它把问话的内容字拿出来，去找这些字在已闭合结构里的
    近邻，把「这条问话与哪些结构相邻」讲清楚，并把这条关联记下来。
    这样每个未知问题的回应都不一样，而且系统会积累问话的关联关系。
    """

    name = "突触场"

    def __init__(self, store: Path | None = None) -> None:
        self.field = GradedField()
        self.term_topics: dict[str, dict[str, int]] = {}
        self.records: list[dict[str, object]] = []
        self.store = store
        if store is not None and store.exists():
            self._load()

    # ------------------------------------------------------------ 训练
    def fit(self, pairs: Sequence[Pair]) -> None:
        for p in pairs:
            # 三次写入让这一条收拢成稳定结构（对应 lock_count）
            self.field.fit(p.question, p.answer, times=3, trust=0.8, source="corpus")
            self._index(p)
        self._save()

    def _index(self, pair: Pair) -> None:
        """记「字 -> 结构」的耦合。问句和答案里的内容字都算，这是关联的来源。"""
        topic = self._topic(pair.answer)
        units: set[str] = set()
        for text, limit in ((pair.question, 12), (pair.answer, 24)):
            units |= set(content_terms(text, limit=limit))
            units |= set(content_bigrams(text, limit=limit))
        for unit in units:
            bag = self.term_topics.setdefault(unit, {})
            bag[topic] = bag.get(topic, 0) + 1

    @staticmethod
    def _topic(answer: str) -> str:
        text = answer.strip().rstrip("。.")
        return text[:18]

    # ------------------------------------------------------------ 读出
    def _links(self, question: str) -> list[dict[str, object]]:
        """先找二元词（具体），找不到再退到单字（宽）。"""
        for units in (content_bigrams(question), content_terms(question)):
            links: list[dict[str, object]] = []
            for unit in units:
                bag = self.term_topics.get(unit)
                if not bag:
                    continue
                for topic, n in sorted(bag.items(), key=lambda kv: kv[1], reverse=True)[:2]:
                    links.append({"term": unit, "topic": topic, "support": n})
            if links:
                links.sort(key=lambda d: int(d["support"]), reverse=True)  # type: ignore[arg-type]
                return links[:4]
        return []

    def ask(self, question: str, record: bool = True) -> dict[str, object]:
        read = self.field.read(question)
        ranked = sorted(read.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
        links = self._links(question)
        loose = read.word is None or read.freedom > 0.5 or read.state in ("open", "prior", "empty")

        asked_before = sum(1 for r in self.records if r.get("question") == question)
        if not loose and read.word:
            text = read.word
            mode = "exact" if read.levels and read.levels[0].name == "exact" else "backoff"
        else:
            text = self._compose(question, links)
            mode = "echo"
        if asked_before:
            # 记录要能看出来：同一条问话再问，痕迹留在回应里
            text = f"（这条你问过 {asked_before} 次）" + text

        if record:
            # 只有真实问话才入表；评测调用不能污染关联记录
            self.records.append({"question": question, "mode": mode, "links": links})
            self._save()
        return {
            "answer": text,
            "mode": mode,
            "freedom": round(read.freedom, 3),
            "state": read.state,
            "trace": read.trace(),
            "levels": [f"{lv.name}:{lv.weight:.2f}" for lv in read.levels],
            "links": links,
            "alternatives": [f"{w}（{p:.2f}）" for w, p in ranked],
            "records": len(self.records),
        }

    def _compose(self, question: str, links: Sequence[dict[str, object]]) -> str:
        """没有闭合结构时，对问话本身的回应。"""
        echoed = "".join(ch for ch in question if ch not in "？?。.！!").strip()
        head = "「" + echoed[:14] + "」" if echoed else "这条问话"
        if not links:
            return (
                f"{head}我还没有闭合的结构，已有的结构里也没有与它相邻的东西。"
                f"先把这条问话记下来——它会成为下次的一条关联。"
            )
        parts = [f"{head}我还没有闭合的结构。"]
        seen: set[str] = set()
        for link in links[:3]:
            topic = str(link["topic"])
            if topic in seen:
                continue
            seen.add(topic)
            parts.append(
                f"由「{link['term']}」连到你已闭合的「{topic}」（共现 {link['support']} 次）。"
            )
        parts.append("已把这条问话与上述结构的关联记下。")
        return "".join(parts)

    # ------------------------------------------------------------ 持久化
    def _save(self) -> None:
        if self.store is None:
            return
        try:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            self.store.write_text(
                json.dumps(
                    {"records": self.records[-500:], "terms": len(self.term_topics)},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _load(self) -> None:
        if self.store is None:
            return
        try:
            data = json.loads(self.store.read_text(encoding="utf-8"))
            self.records = list(data.get("records", []))
        except (OSError, ValueError):
            self.records = []


# ------------------------------------------------------------------ Transformer
class TransformerModel:
    name = "Transformer"

    def __init__(self, pairs: Sequence[Pair], steps: int = 300, seed: int = 0) -> None:
        import torch  # 延迟导入：没有 torch 时只影响这一侧

        self.torch = torch
        chars = sorted({c for p in pairs for c in (p.question + p.answer)})
        self.itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        V = len(self.itos)
        self.max_src = 40
        self.max_tgt = 60
        nn = torch.nn

        class Seq2Seq(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                d = 64
                self.src_emb = nn.Embedding(V, d, padding_idx=0)
                self.tgt_emb = nn.Embedding(V, d, padding_idx=0)
                self.pos_s = nn.Parameter(torch.zeros(1, 48, d))
                self.pos_t = nn.Parameter(torch.zeros(1, 64, d))
                self.tr = nn.Transformer(
                    d_model=d, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
                    dim_feedforward=128, dropout=0.1, batch_first=True,
                )
                self.out = nn.Linear(d, V)

            def forward(self, src, tgt, src_pad, tgt_pad):
                s = self.src_emb(src) + self.pos_s[:, : src.size(1)]
                t = self.tgt_emb(tgt) + self.pos_t[:, : tgt.size(1)]
                h = self.tr(s, t, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
                return self.out(h)

        self.model = Seq2Seq()
        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-3, weight_decay=0.01)
        # 标签平滑：39 条样本上不加平滑，解码会退化成固定输出
        lossf = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
        rng = random.Random(seed)
        enc = [(self._enc(p.question, self.max_src, True), self._enc(p.answer, self.max_tgt, False))
               for p in pairs]
        self.model.train()
        for step in range(steps):
            batch = [rng.choice(enc) for _ in range(min(16, len(enc)))]
            src, tgt = self._pad(batch)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            logits = self.model(src, tgt_in, src == 0, tgt_in == 0)
            loss = lossf(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                print(f"    transformer step {step}/{steps} loss={loss.item():.3f}", flush=True)
        self.model.eval()

    # ------------------------------------------------------------ 内部
    def _enc(self, text: str, limit: int, is_src: bool) -> list[int]:
        ids = [self.stoi.get(c, 3) for c in text[:limit]]
        return ([1] + ids) if is_src else ([1] + ids + [2])

    def _pad(self, pairs):
        torch = self.torch
        ls = max(len(s) for s, _ in pairs)
        lt = max(len(t) for _, t in pairs)
        src = torch.zeros((len(pairs), ls), dtype=torch.long)
        tgt = torch.zeros((len(pairs), lt), dtype=torch.long)
        for i, (s, t) in enumerate(pairs):
            src[i, : len(s)] = torch.tensor(s)
            tgt[i, : len(t)] = torch.tensor(t)
        return src, tgt

    def ask(self, question: str) -> dict[str, object]:
        torch = self.torch
        src = torch.tensor([self._enc(question, self.max_src, True)], dtype=torch.long)
        out = [1]
        with torch.no_grad():
            for _ in range(self.max_tgt):
                tgt = torch.tensor([out], dtype=torch.long)
                logits = self.model(src, tgt, src == 0, torch.zeros_like(tgt, dtype=torch.bool))
                nxt = int(logits[0, -1].argmax())
                if nxt == 2:
                    break
                out.append(nxt)
        text = "".join(self.itos[i] for i in out[1:] if i > 3)
        return {"answer": text, "freedom": None, "state": "generated", "trace": "", "levels": []}


# ------------------------------------------------------------------ 对撞
@dataclass
class Duel:
    onto: OntologyModel
    nn: TransformerModel | None
    train: list[Pair]
    held: list[Pair]
    metric: dict[str, float] = field(default_factory=dict)

    def ask(self, question: str) -> dict[str, object]:
        result: dict[str, object] = {"question": question, "onto": self.onto.ask(question)}
        result["nn"] = self.nn.ask(question) if self.nn else {"answer": "", "state": "unavailable"}
        return result


def build(root: Path, steps: int = 500, with_transformer: bool = True,
          log: Callable[[str], None] = print) -> Duel:
    pairs = load_pairs(root)
    if not pairs:
        raise RuntimeError("data/corpus 里没有「问：… 答：…」形式的问答对")
    train, held = split(pairs)
    log(f"[duel] 问答对 {len(pairs)}（训练 {len(train)} / 留出 {len(held)}）")

    onto = OntologyModel(store=root / "artifacts" / "duel_assoc.json")
    onto.fit(train)

    nn_model = None
    if with_transformer:
        log("[duel] 训练 Transformer（字符级 seq2seq，500 步）…")
        try:
            nn_model = TransformerModel(train, steps=steps)
        except Exception as exc:
            log(f"[duel] Transformer 不可用：{exc}")

    duel = Duel(onto=onto, nn=nn_model, train=train, held=held)
    duel.metric = evaluate(duel)
    return duel


def _norm(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace()).strip("。.")


def evaluate(duel: Duel) -> dict[str, float]:
    def acc(pairs: Sequence[Pair], key: str) -> tuple[float, float]:
        if not pairs:
            return 0.0, 0.0
        hit = gave = 0
        for p in pairs:
            a = (duel.onto.ask(p.question, record=False) if key == "onto"
                 else (duel.nn.ask(p.question) if duel.nn else {"answer": ""}))["answer"]
            if a:
                gave += 1
                hit += int(_norm(a) == _norm(p.answer))
        return hit / len(pairs), gave / len(pairs)

    out: dict[str, float] = {}
    for key in ("onto", "nn"):
        seen_acc, seen_cov = acc(duel.train, key)
        held_acc, held_cov = acc(duel.held, key)
        out[f"{key}_seen"] = round(seen_acc, 3)
        out[f"{key}_held"] = round(held_acc, 3)
        out[f"{key}_cov"] = round((seen_cov * len(duel.train) + held_cov * len(duel.held))
                                  / max(len(duel.train) + len(duel.held), 1), 3)
    return out
