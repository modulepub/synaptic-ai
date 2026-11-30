"""词典任务的数据。

词头到释义。汉语、英语、汉英、英汉用同一套切分：
同一个词头的全部义项要么都在训练集，要么都在验证集。
释义只保留整理后的前 64 个字符，每个词头最多 6 条义项。
两边模型吃的是同一批句子，没有谁多看一截。
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .dictbench import DATA_DIR, _iter_cedict, ec_keys, norm_head

GLOSS_CHARS = 64
MAX_SENSES = 6
VAL_RATE = 0.05
SPLIT_SEED = 20261030
TASK_DIR = Path(__file__).resolve().parents[3] / "artifacts" / "dict_task"

BANKS = (
    ("zh", "汉语词典"),
    ("en", "英语词典"),
    ("ce", "英汉字典 · 汉字查英文"),
    ("ec", "英汉字典 · 英文查汉字"),
)


def clip_gloss(text: str, limit: int = GLOSS_CHARS) -> str:
    return " ".join(text.split())[:limit]


def assign_split(bank: str, head: str, val_rate: float = VAL_RATE, seed: int = SPLIT_SEED) -> str:
    payload = f"{seed}:{bank}:{head}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return "val" if (bucket / 2**32) < val_rate else "train"


def group_and_split(pairs) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for bank, head, gloss in pairs:
        key = (bank, norm_head(head))
        text = clip_gloss(gloss)
        if not key[1] or not text:
            continue
        bag = grouped.setdefault(key, [])
        if text not in bag and len(bag) < MAX_SENSES:
            bag.append(text)
    train: list[tuple[str, str, str]] = []
    val: list[tuple[str, str, str]] = []
    for (bank, head), glosses in grouped.items():
        dest = val if assign_split(bank, head) == "val" else train
        for gloss in glosses:
            dest.append((bank, head, gloss))
    return train, val


def stratified_sample(rows: list[tuple[str, str, str]], limit: int, seed: int) -> list[tuple[str, str, str]]:
    """按词典比例抽训练样本。同一条记录不重复。"""
    if limit >= len(rows):
        return list(rows)
    by: dict[str, list[tuple[str, str, str]]] = {}
    for row in rows:
        by.setdefault(row[0], []).append(row)
    rng = random.Random(seed)
    total = len(rows)
    quotas = {bank: int(limit * len(items) / total) for bank, items in by.items()}
    assigned = sum(quotas.values())
    for bank, _items in sorted(by.items(), key=lambda item: (limit * len(item[1]) / total) - quotas[item[0]], reverse=True):
        if assigned >= limit:
            break
        if quotas[bank] < len(by[bank]):
            quotas[bank] += 1
            assigned += 1
    picked: list[tuple[str, str, str]] = []
    for bank, items in by.items():
        rng.shuffle(items)
        picked.extend(items[: quotas[bank]])
    rng.shuffle(picked)
    return picked


def iter_raw_pairs(data_dir: Path | None = None):
    root = data_dir or DATA_DIR
    chinese = root / "chinese-word.json"
    with chinese.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    for row in rows:
        yield "zh", str(row.get("word", "")), clip_gloss(str(row.get("explanation", "")))
    del rows
    characters = root / "char_detail.json"
    if characters.is_file():
        text = characters.read_text(encoding="utf-8").strip()
        if not text.startswith("["):
            text = "[" + text
        if not text.endswith("]"):
            text = text + "]"
        rows = json.loads(text)
        del text
        for row in rows:
            char = str(row.get("char", ""))
            for item in row.get("pronunciations") or []:
                pinyin = str(item.get("pinyin", "")).strip()
                for explanation in item.get("explanations") or []:
                    content = str(explanation.get("content", ""))
                    gloss = f"{pinyin}：{content}" if pinyin else content
                    yield "zh", char, clip_gloss(gloss)
        del rows
    for path in sorted((root / "wordset").glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            rows = json.load(handle)
        items = list(rows.values() if isinstance(rows, dict) else rows)
        del rows
        for row in items:
            word = str(row.get("word", ""))
            for meaning in row.get("meanings") or []:
                defin = str(meaning.get("def", "")).strip()
                if not defin:
                    continue
                part = str(meaning.get("speech_part", "")).strip()
                yield "en", word, clip_gloss(f"{part}：{defin}" if part else defin)
        del items
    cedict_rows = list(_iter_cedict(root / "cedict.txt.gz"))
    for trad, simp, _pinyin, senses in cedict_rows:
        for sense in senses:
            yield "ce", simp, clip_gloss(sense)
            if trad != simp:
                yield "ce", trad, clip_gloss(sense)
            for key in ec_keys(sense):
                yield "ec", key, clip_gloss(simp)
    del cedict_rows


def write_split(data_dir: Path | None = None, out_dir: Path | None = None, log=print) -> dict:
    dest = out_dir or TASK_DIR
    dest.mkdir(parents=True, exist_ok=True)
    log("整理词典词条")
    grouped: dict[tuple[str, str], list[str]] = {}
    raw_n = 0
    for bank, head, gloss in iter_raw_pairs(data_dir):
        raw_n += 1
        key = (bank, norm_head(head))
        text = clip_gloss(gloss)
        if not key[1] or not text:
            continue
        bag = grouped.setdefault(key, [])
        if text not in bag and len(bag) < MAX_SENSES:
            bag.append(text)
    train: list[tuple[str, str, str]] = []
    val: list[tuple[str, str, str]] = []
    for (bank, head), glosses in grouped.items():
        dest_rows = val if assign_split(bank, head) == "val" else train
        for gloss in glosses:
            dest_rows.append((bank, head, gloss))
    del grouped
    log(f"  原始观测 {raw_n}")

    def dump(path: Path, rows: list[tuple[str, str, str]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for bank, head, gloss in rows:
                handle.write(json.dumps({"bank": bank, "head": head, "gloss": gloss}, ensure_ascii=False))
                handle.write("\n")

    dump(dest / "train.jsonl", train)
    dump(dest / "val.jsonl", val)
    summary = {
        "gloss_chars": GLOSS_CHARS,
        "max_senses": MAX_SENSES,
        "val_rate": VAL_RATE,
        "seed": SPLIT_SEED,
        "train_pairs": len(train),
        "val_pairs": len(val),
        "train_heads": len({(bank, head) for bank, head, _gloss in train}),
        "val_heads": len({(bank, head) for bank, head, _gloss in val}),
    }
    (dest / "split.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        f"  训练 {summary['train_pairs']} 条 / {summary['train_heads']} 个词头，"
        f"验证 {summary['val_pairs']} 条 / {summary['val_heads']} 个词头"
    )
    return summary


def load_rows(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append((item["bank"], item["head"], item["gloss"]))
    return rows


def gold_map(rows: list[tuple[str, str, str]]) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for bank, head, gloss in rows:
        grouped.setdefault((bank, head), []).append(gloss)
    return grouped
