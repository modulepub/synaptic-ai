"""把突触场往更长的上文加深。

已有的表保留。新钥匙只在整段上文出现至少 3 次时写入，只出现一次的不加成结构。
计数先落到磁盘再归并，不把整张表再装进内存。
"""

from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import math
import shutil
import time
from pathlib import Path

from .dialog import DATA_DIR, TASK_DIR, _iter_dialogs
from .manifest import (
    CONTEXT_DEPTH,
    MANIFEST_DIR,
    _REPLY,
    _SEP,
    _TURN,
    _WIDE,
    _training_source,
    scrub,
)

_NEED = 3
_BAG_CAP = 48
_KEY_CAP = 400_000
_CHUNK_LINES = 500_000


class _Bloom:
    def __init__(self, capacity: int = 40_000_000, error: float = 0.001) -> None:
        ln2 = math.log(2)
        self.bits = max(1024, int(-capacity * math.log(error) / (ln2 * ln2)))
        self.k = max(1, int(round(self.bits / capacity * ln2)))
        self.raw = bytearray((self.bits + 7) // 8)

    def _indexes(self, text: str):
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
        left = int.from_bytes(digest[:8], "little")
        right = int.from_bytes(digest[8:], "little") or 1
        for step in range(self.k):
            yield (left + step * right) % self.bits

    def add(self, text: str) -> None:
        for index in self._indexes(text):
            self.raw[index // 8] |= 1 << (index % 8)

    def __contains__(self, text: str) -> bool:
        return all(self.raw[index // 8] & (1 << (index % 8)) for index in self._indexes(text))


def _turns(dialog: list) -> list[str]:
    turns: list[str] = []
    for turn in dialog:
        piece = scrub(str(turn))
        if len(piece) >= 2:
            turns.append(piece)
    return turns


def _records_for(dialog: list, kind: str):
    turns = _turns(dialog)
    if len(turns) < 2:
        return
    for index in range(len(turns) - 1):
        reply = turns[index + 1][:_REPLY].replace("\t", "")
        if len(reply) < 2:
            continue
        if kind.startswith("depth-"):
            depth = int(kind.split("-", 1)[1])
            if index < depth:
                continue
            parts = [turns[index - depth + offset][:_TURN].replace("\t", "") for offset in range(depth)]
            parts.append(turns[index][:_TURN].replace("\t", ""))
            if any(len(part) < 2 for part in parts):
                continue
            yield f"{_SEP.join(parts)}\t{reply}\n"
            continue
        if kind.startswith("wide-"):
            depth = int(kind.split("-", 1)[1])
            if index < depth:
                continue
            raw = [turns[index - depth + offset] for offset in range(depth)]
            raw.append(turns[index])
            if all(len(part) <= _TURN for part in raw):
                continue
            parts = [part[:_WIDE].replace("\t", "") for part in raw]
            if any(len(part) < 2 for part in parts):
                continue
            yield f"{_SEP.join(parts)}\t{reply}\n"
            continue
        if kind.startswith("span-"):
            size = int(kind.split("-", 1)[1])
            current = turns[index][:_WIDE].replace("\t", "")
            last = len(current) - size
            for start in range(max(0, last) + 1):
                yield f"{current[start : start + size]}\t{reply}\n"
            continue
        if kind.startswith("bridge-"):
            size = int(kind.split("-", 1)[1])
            if index < 1:
                continue
            prev = turns[index - 1][:_WIDE].replace("\t", "")
            current = turns[index][:_WIDE].replace("\t", "")
            window = prev + current
            boundary = len(prev)
            for start in range(0, len(window) - size + 1):
                if start < boundary < start + size:
                    yield f"{window[start : start + size]}\t{reply}\n"
            continue
        current = turns[index][:_TURN].replace("\t", "")
        for size in range(len(current) - 1, 1, -1):
            yield f"{current[-size:]}\t{reply}\n"


def _flush_chunk(buf: list[str], folder: Path, chunks: list[Path]) -> None:
    if not buf:
        return
    buf.sort()
    path = folder / f"{len(chunks):04d}.tsv"
    path.write_text("".join(buf), encoding="utf-8", newline="\n")
    chunks.append(path)
    buf.clear()


def _open_readers(paths: list[Path]):
    readers = [path.open("r", encoding="utf-8", newline="\n") for path in paths]
    heap: list[tuple[str, int]] = []
    for index, reader in enumerate(readers):
        line = reader.readline()
        if line:
            heapq.heappush(heap, (line, index))
    return readers, heap


def _aggregate(chunks: list[Path], rows_path: Path, structures_path: Path, bloom: _Bloom, log=print) -> dict:
    kept = 0
    locked = 0
    skipped_wide = 0
    skipped_seen = 0
    totals: list[tuple[int, str]] = []
    with gzip.open(rows_path, "wt", encoding="utf-8", newline="\n") as rows, gzip.open(
        structures_path, "wt", encoding="utf-8", newline="\n"
    ) as structures:
        pending = list(chunks)
        while len(pending) > 48:
            folded: list[Path] = []
            for start in range(0, len(pending), 48):
                group = pending[start : start + 48]
                dest = group[0].with_name(group[0].stem + f"-m{start}.tsv")
                readers, heap = _open_readers(group)
                with dest.open("w", encoding="utf-8", newline="\n") as handle:
                    while heap:
                        line, index = heapq.heappop(heap)
                        handle.write(line)
                        nxt = readers[index].readline()
                        if nxt:
                            heapq.heappush(heap, (nxt, index))
                for reader in readers:
                    reader.close()
                for path in group:
                    path.unlink(missing_ok=True)
                folded.append(dest)
            pending = folded
        readers, heap = _open_readers(pending)
        current = ""
        bag: dict[str, int] = {}

        def emit() -> None:
            nonlocal kept, locked, skipped_wide, skipped_seen
            if not current:
                return
            total = sum(bag.values())
            if total < _NEED:
                return
            if len(bag) > _BAG_CAP:
                skipped_wide += 1
                return
            if current in bloom:
                skipped_seen += 1
                return
            top = max(bag.values())
            for reply, count in bag.items():
                rows.write(f"{current}\t{reply}\t{count}\n")
            structures.write(f"{current}\t{total}\n")
            totals.append((total, current))
            bloom.add(current)
            kept += 1
            if top == total:
                locked += 1

        while heap:
            line, index = heapq.heappop(heap)
            key, _, reply = line.rstrip("\r\n").partition("\t")
            if key != current:
                emit()
                current = key
                bag = {}
            if reply:
                bag[reply] = bag.get(reply, 0) + 1
            nxt = readers[index].readline()
            if nxt:
                heapq.heappush(heap, (nxt, index))
        emit()
        for reader in readers:
            reader.close()
        for path in pending:
            path.unlink(missing_ok=True)
    if kept > _KEY_CAP:
        winners = {key for _, key in sorted(totals, reverse=True)[:_KEY_CAP]}
        _filter_gzip(rows_path, winners)
        _filter_gzip(structures_path, winners, structures=True)
        kept = len(winners)
        locked = -1
        log(f"超过上限，保留出现次数最多的 {kept} 把钥匙")
    return {"keys": kept, "locked": locked, "wide": skipped_wide, "seen": skipped_seen}


def _filter_gzip(path: Path, winners: set[str], structures: bool = False) -> None:
    dest = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(path, "rt", encoding="utf-8") as src, gzip.open(dest, "wt", encoding="utf-8", newline="\n") as out:
        for line in src:
            key = line.split("\t", 1)[0]
            if key in winners:
                out.write(line)
    dest.replace(path)


def _run_phase(kind: str, source: Path, work: Path, bloom: _Bloom, limit: int | None, started: float, log=print) -> dict:
    folder = work / kind
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    chunks: list[Path] = []
    buf: list[str] = []
    dialogs = 0
    records = 0
    log(f"开始 {kind}")
    for dialog in _iter_dialogs(source):
        dialogs += 1
        if dialogs % 200_000 == 0:
            log(f"{kind} 已读 {dialogs} 段，暂存 {records} 条，已用 {time.time() - started:.0f} 秒")
        for line in _records_for(dialog, kind):
            buf.append(line)
            records += 1
            if len(buf) >= _CHUNK_LINES:
                _flush_chunk(buf, folder, chunks)
        if limit is not None and dialogs >= limit:
            break
    _flush_chunk(buf, folder, chunks)
    log(f"{kind} 读完 {dialogs} 段，暂存 {records} 条，开始归并")
    if not chunks:
        shutil.rmtree(folder, ignore_errors=True)
        return {"keys": 0, "locked": 0, "wide": 0, "seen": 0}
    summary = _aggregate(chunks, work / f"{kind}.tsv.gz", work / f"{kind}.structures.tsv.gz", bloom, log)
    shutil.rmtree(folder, ignore_errors=True)
    log(
        f"{kind} 新钥匙 {summary['keys']} 把，其中固化 {summary['locked']} 把，"
        f"太散跳过 {summary['wide']}，已有跳过 {summary['seen']}"
    )
    return summary


def _concat(paths: list[Path], dest: Path) -> None:
    with gzip.open(dest, "wt", encoding="utf-8", newline="\n") as out:
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                continue
            with gzip.open(path, "rt", encoding="utf-8") as src:
                for line in src:
                    out.write(line)


def _install(manifest_dir: Path, produced: list[str], work: Path, log=print) -> None:
    synapse_paths = [manifest_dir / "synapses.tsv.gz"]
    structure_paths = [manifest_dir / "structures.tsv.gz"]
    for name in produced:
        rows = work / f"{name}.tsv.gz"
        structures = work / f"{name}.structures.tsv.gz"
        if rows.is_file():
            synapse_paths.append(rows)
        if structures.is_file():
            structure_paths.append(structures)
    if len(synapse_paths) == 1:
        log("没有新钥匙，原表不动。")
        return
    backup_syn = manifest_dir / "synapses_before_deepen.tsv.gz"
    backup_struct = manifest_dir / "structures_before_deepen.tsv.gz"
    if not backup_syn.exists():
        shutil.copy2(manifest_dir / "synapses.tsv.gz", backup_syn)
    if not backup_struct.exists():
        shutil.copy2(manifest_dir / "structures.tsv.gz", backup_struct)
    staging = manifest_dir.parent / "manifest_next"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    log("正在把新钥匙并进突触表。")
    _concat(synapse_paths, staging / "synapses.tsv.gz")
    _concat(structure_paths, staging / "structures.tsv.gz")
    (staging / "synapses.tsv.gz").replace(manifest_dir / "synapses.tsv.gz")
    (staging / "structures.tsv.gz").replace(manifest_dir / "structures.tsv.gz")
    log("突触表已换上加深后的钥匙。")


def deepen(
    max_seconds: float = 9 * 3600,
    limit: int | None = None,
    data_dir: Path | None = None,
    task_dir: Path | None = None,
    manifest_dir: Path | None = None,
    source: Path | None = None,
    apply: bool = True,
    log=print,
) -> dict:
    started = time.time()
    deadline = started + max_seconds
    data = data_dir or DATA_DIR
    task = task_dir or TASK_DIR
    manifest = manifest_dir or MANIFEST_DIR
    source = source or _training_source(data)
    work = task / "deepen"
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / "state.json"
    state = {"done": [], "phases": {}}
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    if "installed" not in state:
        state["installed"] = list(state.get("done", []))
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"语料 {source.name}。已有钥匙先扫一遍，避免重复计数。")
    bloom = _Bloom()
    seen_keys = 0
    synapse_file = manifest / "synapses.tsv.gz"
    if synapse_file.is_file():
        with gzip.open(synapse_file, "rt", encoding="utf-8") as handle:
            for line in handle:
                key = line.split("\t", 1)[0]
                if key and key not in bloom:
                    bloom.add(key)
                    seen_keys += 1
                    if seen_keys % 2_000_000 == 0:
                        log(f"已记下 {seen_keys} 把旧钥匙")
    for name in state.get("done", []):
        if name in state.get("installed", []):
            continue
        rows = work / f"{name}.tsv.gz"
        if not rows.is_file():
            continue
        with gzip.open(rows, "rt", encoding="utf-8") as handle:
            for line in handle:
                key = line.split("\t", 1)[0]
                if key:
                    bloom.add(key)
    log(
        f"旧钥匙 {seen_keys} 把。句子放到 {_WIDE} 字，并记句中片段。"
        f"时限 {max_seconds / 3600:.1f} 小时。"
    )
    phases = [f"depth-{depth}" for depth in range(2, CONTEXT_DEPTH + 1)] + ["suffix"]
    phases += [f"wide-{depth}" for depth in range(1, 9)]
    phases += [f"span-{size}" for size in range(3, 17)]
    phases += [f"bridge-{size}" for size in (4, 6, 8, 12, 16)]
    stop_deeper = False
    for kind in phases:
        if kind in state.get("done", []):
            log(f"{kind} 已经完成，跳过")
            continue
        if kind.startswith("depth-") and stop_deeper:
            continue
        if time.time() >= deadline:
            log("到达这次的时间上限，停止。")
            break
        summary = _run_phase(kind, source, work, bloom, limit, started, log)
        state.setdefault("done", []).append(kind)
        state.setdefault("phases", {})[kind] = summary
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        if kind.startswith("depth-") and summary.get("keys", 0) == 0:
            stop_deeper = True
            log("这一层没有形成新结构，不再往更深处扫。")
    fresh = [
        name
        for name in phases
        if name in state.get("done", []) and name not in state.get("installed", [])
    ]
    if apply and fresh:
        _install(manifest, fresh, work, log)
        state["installed"] = list(dict.fromkeys([*state.get("installed", []), *fresh]))
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.time() - started
    log(f"加深结束，用时 {elapsed / 3600:.2f} 小时。")
    return {"elapsed": elapsed, "phases": state.get("phases", {})}
