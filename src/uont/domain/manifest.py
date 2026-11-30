"""显现域里的训练。

基底是全部原文，不预分物质极和意识极。
较大结构要同一串共现达到 n 次才记下。突触只记结构与结构之间的权重。
一次显现把当前输入和同在这场、并且成员都落在窗口里的较大结构放进激活集，
拉力加总之后用领先边际决定交不交出。达不到的不交给提问者，也不另编一个词。
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

from .dialog import DATA_DIR, TASK_DIR, _iter_dialogs
from .field import SynapseField

MANIFEST_DIR = TASK_DIR / "manifest"
_DROP = set("，。！？；、,.!?;~～…\"'“”‘’（）()【】[]《》<>:：·—-")
_SEP = "｜"
_TURN = 24
_WIDE = 80
_REPLY = 32
_REPLY_LIMIT = 32
WINDOW = 200_000
CONTEXT_DEPTH = 16


def scrub(text: str) -> str:
    return "".join(char for char in text if not char.isspace() and char not in _DROP)


class Manifest:
    def __init__(self, lock_count: int = 3, hard_count: int = 8, max_span: int = 6, rounds: int = 4) -> None:
        self.max_span = max_span
        self.rounds = rounds
        self.span_limit = _REPLY_LIMIT
        self.synapses = SynapseField(structure_n=lock_count)
        self.structures: dict[str, int] = {}

    def train(self, dialogs: list[list[str]], log=print, rounds: int | None = None, sample_pairs: int = 0) -> dict:
        need = self.synapses.structure_n
        self.synapses = SynapseField(structure_n=need)
        reservoir: list[tuple[str, str]] = []
        seen_pairs = 0
        seen_dialogs = 0
        rng = random.Random(20261031)
        for dialog in dialogs:
            turns = [piece[:_REPLY] for turn in dialog if len(piece := scrub(str(turn))) >= 2]
            if len(turns) < 2:
                continue
            seen_dialogs += 1
            if seen_dialogs % 200_000 == 0:
                log(f"已传导 {seen_dialogs} 段，突触 {len(self.synapses.counts)} 条")
            for index in range(len(turns) - 1):
                current = turns[index][:_TURN]
                reply = turns[index + 1][:_REPLY]
                if len(current) < 2 or len(reply) < 2:
                    continue
                previous = turns[index - 1][:_TURN] if index else ""
                self.synapses.fit(current, reply, 1)
                key = f"{previous}{_SEP}{current}" if previous else current
                if previous:
                    self.synapses.observe_larger(key, reply)
                seen_pairs += 1
                if sample_pairs:
                    if len(reservoir) < sample_pairs:
                        reservoir.append((key, reply))
                    else:
                        slot = rng.randrange(seen_pairs)
                        if slot < sample_pairs:
                            reservoir[slot] = (key, reply)
        structures: dict[str, int] = {}
        locked = 0
        opened = 0
        for source, bag in self.synapses.counts.items():
            total = sum(count for count in bag.values() if count > 0)
            if total <= 0:
                continue
            structures[source] = total
            pulls = {name: count for name, count in bag.items() if count > 0}
            leader, compete, _rho = self.synapses.competition([source], pulls)
            if self.synapses._given(leader, pulls, compete):
                locked += 1
            else:
                opened += 1
        for name, times in self.synapses.structures.items():
            structures[name] = times
        self.structures = structures
        summary = {
            "dialogs": seen_dialogs,
            "structures": len(self.structures),
            "synapses": len(self.synapses.counts),
            "pairs": seen_pairs,
            "locked": locked,
            "open": opened,
            "rounds": 1 if rounds is None else rounds,
            "max_span": _REPLY,
            "lock_count": need,
            "sample": reservoir,
        }
        log(
            f"对话 {seen_dialogs} 段，传导 {seen_pairs} 次，结构 {len(self.structures)} 个，"
            f"突触 {len(self.synapses.counts)} 条，固化 {locked} 条，仍散开 {opened} 条"
        )
        return summary

    def _window_priors(self, history: list[str] | None, current: str) -> list[str]:
        priors: list[str] = []
        if history:
            for item in history:
                piece = scrub(item)
                if piece:
                    priors.append(piece)
        budget = WINDOW - len(current)
        if budget < 2:
            return []
        kept: list[str] = []
        for piece in reversed(priors):
            if len(piece) > budget:
                if budget >= 2:
                    kept.append(piece[-budget:])
                break
            budget -= len(piece)
            kept.append(piece)
        kept.reverse()
        return kept

    def _pair_key(self, previous: str, current: str) -> str:
        if len(previous) < 2 or len(current) < 2:
            return ""
        return f"{previous[:_TURN]}{_SEP}{current[:_TURN]}"

    def _chain_key(self, parts: list[str], clip: int = _TURN) -> str:
        clipped: list[str] = []
        for part in parts:
            piece = part[:clip]
            if len(piece) < 2:
                return ""
            clipped.append(piece)
        if len(clipped) < 2:
            return ""
        return _SEP.join(clipped)

    def _activation(self, full: str, priors: list[str]) -> list[str]:
        """当前输入进入激活集。窗口里成员都在场、并且含有这次输入的较大结构也进入。"""
        found: list[str] = []
        seen: set[str] = set()

        def add(piece: str) -> None:
            if piece and piece not in seen:
                seen.add(piece)
                found.append(piece)

        add(full)
        for size in range(len(full) - 1, 0, -1):
            if size > 32:
                continue
            for start in range(0, len(full) - size + 1):
                piece = full[start : start + size]
                if piece in self.synapses.counts or piece in self.synapses.structures or piece in self.structures:
                    add(piece)
        if priors and len(full) >= 2:
            upper = min(CONTEXT_DEPTH, len(priors))
            for clip in (_WIDE, _TURN):
                for depth in range(upper, 0, -1):
                    key = self._chain_key([*priors[-depth:], full], clip)
                    if key and (key in self.synapses.counts or key in self.synapses.structures):
                        add(key)
            for prev in priors:
                for prev_piece, cur_piece in ((prev[:_WIDE], full), (prev[:_TURN], full[:_TURN])):
                    if len(prev_piece) < 2 or len(cur_piece) < 2:
                        continue
                    key = f"{prev_piece}{_SEP}{cur_piece}"
                    if key in self.synapses.counts or key in self.synapses.structures:
                        add(key)
        return found

    def conduct(self, text: str, history: list[str] | None = None, write_back: bool | None = None) -> dict:
        full = scrub(text)[:_WIDE]
        current = full[:_TURN]
        priors = self._window_priors(history, full)
        immediate = self._pair_key(priors[-1], current) if priors else ""
        activated = self._activation(full, priors)
        got = self.synapses.read_activation(activated, write_back=write_back, context="")
        spans = self._segment(current)
        known = [piece for piece in spans if piece]
        if current in self.structures and current not in known:
            known = [current]
        substrate = self._unformed(current, spans)
        ranked = sorted(got.probabilities.items(), key=lambda item: (-item[1], item[0]))
        sources = [piece for piece in activated if self.synapses.total(piece) > 0]
        if len(sources) == 1:
            context = sources[0]
        else:
            context = "、".join(sources)
        if got.given and got.word:
            state = "stable"
            emitted = got.word
            lines: list[dict[str, float | str]] = []
            label = "稳定性达到阈值，交给提问者" if not priors else "带上文，稳定性达到阈值，交给提问者"
        else:
            state = "high_entropy"
            emitted = ""
            lines = [{"text": word, "p": round(prob, 4)} for word, prob in ranked[:8]]
            if got.rho is None:
                label = "没有边，不设稳定性，不交给提问者"
            elif priors:
                label = "带上文，稳定性不够，不交给提问者"
            else:
                label = "稳定性不够，不交给提问者"
        return {
            "state": state,
            "label": label,
            "rho": None if got.rho is None else round(got.rho, 4),
            "context": context,
            "asked": immediate or current,
            "structures": [{"text": piece, "n": self.structures.get(piece, 0)} for piece in known],
            "substrate": substrate,
            "emitted": emitted,
            "lines": lines,
        }

    def _fit_rounds(self, dialogs: list[list[str]], need: int) -> int:
        promo: dict[tuple[str, str], int] = {}
        for turns in dialogs:
            parsed = [self._parts(turn) for turn in turns]
            for parts in parsed:
                for left, right in zip(parts, parts[1:]):
                    if len(left) + len(right) <= self.span_limit:
                        key = (left, right)
                        promo[key] = promo.get(key, 0) + 1
            for left, right in zip(parsed, parsed[1:]):
                if left and right:
                    self.synapses.fit(left[-1], right[0], 1)
        added = 0
        for (left, right), times in promo.items():
            if times < need:
                continue
            piece = left + right
            if piece not in self.structures:
                added += 1
            current = self.structures.get(piece, 0)
            if times > current:
                self.structures[piece] = times
        return added

    def _parts(self, turn: str) -> list[str]:
        if turn in self.structures:
            return [turn]
        return [piece for piece in self._segment(turn) if piece]

    def save(self, directory: Path | None = None) -> Path:
        root = directory or MANIFEST_DIR
        root.mkdir(parents=True, exist_ok=True)
        self._write_table(root / "structures.tsv.gz", ((span, str(times)) for span, times in self.structures.items()))
        rows = (
            (source, target, str(times))
            for source, bag in self.synapses.counts.items()
            for target, times in bag.items()
            if times > 0
        )
        self._write_table(root / "synapses.tsv.gz", rows)
        return root

    @classmethod
    def load(cls, directory: Path | None = None) -> Manifest:
        root = directory or MANIFEST_DIR
        manifest = cls()
        for span, times in cls._read_table(root / "structures.tsv.gz"):
            manifest.structures[span] = int(times)
        for source, target, times in cls._read_table(root / "synapses.tsv.gz"):
            manifest.synapses.fit(source, target, int(times))
        return manifest

    def _stream(self, dialog: list[str]) -> str:
        return "".join(norm_utterance(str(turn)) for turn in dialog)

    def _accumulate(self, text: str, counts: dict[str, int]) -> None:
        length = len(text)
        span = self.max_span
        for start in range(length):
            upper = min(span, length - start)
            for size in range(1, upper + 1):
                piece = text[start : start + size]
                counts[piece] = counts.get(piece, 0) + 1

    def _couple(self, text: str) -> int:
        wrote = 0
        for cut in range(1, len(text)):
            left = self._longest_ending(text, cut)
            right = self._longest_starting(text, cut)
            if left and right:
                self.synapses.fit(left, right, 1)
                wrote += 1
        return wrote

    def _longest_ending(self, text: str, cut: int) -> str | None:
        upper = min(self.max_span, cut)
        for size in range(upper, 0, -1):
            piece = text[cut - size : cut]
            if piece in self.structures:
                return piece
        return None

    def _longest_starting(self, text: str, cut: int) -> str | None:
        upper = min(self.max_span, len(text) - cut)
        for size in range(upper, 0, -1):
            piece = text[cut : cut + size]
            if piece in self.structures:
                return piece
        return None

    def _segment(self, text: str) -> list[str | None]:
        spans: list[str | None] = []
        index = 0
        length = len(text)
        while index < length:
            upper = min(self.span_limit, length - index)
            take: str | None = None
            for size in range(upper, 0, -1):
                piece = text[index : index + size]
                if piece in self.structures:
                    take = piece
                    break
            if take is None:
                spans.append(None)
                index += 1
            else:
                spans.append(take)
                index += len(take)
        return spans

    def _unformed(self, text: str, spans: list[str | None]) -> list[str]:
        chars: list[str] = []
        index = 0
        for piece in spans:
            if piece is None:
                chars.append(text[index])
                index += 1
            else:
                index += len(piece)
        return chars

    @staticmethod
    def _write_table(path: Path, rows) -> None:
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write("\t".join(row))
                handle.write("\n")

    @staticmethod
    def _read_table(path: Path):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    yield tuple(parts)


_FULL_BYTES = 369_854_377


def _training_source(root: Path) -> Path:
    full = root / "lccc_base_train_full.jsonl.gz"
    if full.is_file() and full.stat().st_size >= _FULL_BYTES:
        return full
    return _snapshot_source(root)


def _snapshot_source(root: Path) -> Path:
    full = root / "lccc_base_train_full.jsonl.gz"
    partial = root / "lccc_base_train.jsonl.gz"
    if not full.is_file() or full.stat().st_size <= partial.stat().st_size:
        return partial
    snap = root / "lccc_snapshot.jsonl.gz"
    size = full.stat().st_size
    with full.open("rb") as src, snap.open("wb") as dest:
        remaining = size
        while remaining:
            chunk = src.read(min(1 << 20, remaining))
            if not chunk:
                break
            dest.write(chunk)
            remaining -= len(chunk)
    return snap


def _write_pairs(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for head, gloss in rows:
            handle.write(json.dumps({"bank": "zh", "head": head, "gloss": gloss}, ensure_ascii=False))
            handle.write("\n")


def _val_pairs(root: Path, limit: int = 4000) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    path = root / "lccc_base_valid.jsonl.gz"
    if not path.is_file():
        return rows
    for dialog in _iter_dialogs(path):
        turns = [piece[:_REPLY] for turn in dialog if len(piece := scrub(str(turn))) >= 2]
        for index in range(len(turns) - 1):
            current = turns[index][:_TURN]
            reply = turns[index + 1][:_REPLY]
            if len(current) < 2 or len(reply) < 2:
                continue
            previous = turns[index - 1][:_TURN] if index else ""
            key = f"{previous}{_SEP}{current}" if previous else current
            rows.append((key, reply))
            if len(rows) >= limit:
                return rows
    return rows


def write_context_rows(out_dir: Path | None = None, max_ctx: int = 4096, log=print) -> dict:
    """把整段对话的末尾写成 Transformer 的上文，下一句是要说的那一句。"""
    root = DATA_DIR
    source = _training_source(root)
    task = out_dir or TASK_DIR
    task.mkdir(parents=True, exist_ok=True)

    def dump(path: Path, dialogs, limit: int | None = None) -> int:
        count = 0
        with path.open("w", encoding="utf-8") as handle:
            for dialog in dialogs:
                turns = [piece[:80] for turn in dialog if len(piece := scrub(str(turn))) >= 2]
                for index in range(len(turns) - 1):
                    ctx = "\n".join(turns[: index + 1])
                    if len(ctx) > max_ctx:
                        ctx = ctx[-max_ctx:]
                    reply = turns[index + 1][:48]
                    if len(reply) < 2:
                        continue
                    handle.write(json.dumps({"bank": "zh", "head": ctx, "gloss": reply}, ensure_ascii=False))
                    handle.write("\n")
                    count += 1
                    if count % 500_000 == 0:
                        log(f"{path.name} {count} 条")
                    if limit is not None and count >= limit:
                        return count
        return count

    train_count = dump(task / "ctx_train.jsonl", _iter_dialogs(source))
    val_count = dump(task / "ctx_val.jsonl", _iter_dialogs(root / "lccc_base_valid.jsonl.gz"), 4000)
    log(f"上下文样本 训练 {train_count} 条，验证 {val_count} 条，窗口 {max_ctx}")
    return {"train": train_count, "val": val_count}


def train_file(
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    limit: int | None = None,
    rounds: int = 1,
    sample_pairs: int = 250_000,
    log=print,
) -> dict:
    root = data_dir or DATA_DIR
    source = _training_source(root)
    log(f"语料 {source.name} {source.stat().st_size} 字节")

    def limited():
        seen = 0
        for dialog in _iter_dialogs(source):
            seen += 1
            if seen % 200_000 == 0:
                log(f"已读入 {seen} 段对话")
            yield dialog
            if limit is not None and seen >= limit:
                break

    log("突触场边读边记传导。")
    manifest = Manifest(rounds=rounds)
    summary = manifest.train(limited(), log=log, rounds=rounds, sample_pairs=sample_pairs)
    target = out_dir or MANIFEST_DIR
    staging = target.parent / f"{target.name}_next"
    if staging.exists():
        import shutil

        shutil.rmtree(staging)
    manifest.save(staging)
    if target.exists():
        import shutil

        shutil.rmtree(target)
    staging.rename(target)
    task = out_dir or TASK_DIR
    sample = summary.pop("sample")
    if sample_pairs:
        _write_pairs(task / "train.jsonl", sample)
        _write_pairs(task / "val.jsonl", _val_pairs(root))
        log(f"已写入 {target}，Transformer 样本 {len(sample)} 条")
    else:
        log(f"已写入 {target}，沿用现有 Transformer 样本")
    summary["sample_pairs"] = len(sample)
    return summary
