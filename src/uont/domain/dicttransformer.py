"""词典上的编码器-解码器 Transformer。

Pre-LN，词嵌入和输出层绑在一起。
AdamW，线性预热后余弦退火，标签平滑 0.1，梯度裁剪 1.0，bfloat16。
验证集按词头整组留出，只用来报告没见过的词，不拿它决定停训。
词典任务要记住见过的词条，停训看训练集损失是否还在降。
"""

from __future__ import annotations

import array
import json
import math
import os
import random
import time
from pathlib import Path

from .dictdata import GLOSS_CHARS, SPLIT_SEED, TASK_DIR, gold_map, load_rows, stratified_sample

PAD, BOS, EOS, UNK = 0, 1, 2, 3
BANK_TO_ID = {"zh": 4, "en": 5, "ce": 6, "ec": 7}
ID_TO_BANK = {value: key for key, value in BANK_TO_ID.items()}


class Vocab:
    def __init__(self) -> None:
        self.itos = ["<pad>", "<bos>", "<eos>", "<unk>", "<zh>", "<en>", "<ce>", "<ec>"]
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def add(self, text: str) -> None:
        for char in text:
            if char not in self.stoi:
                self.stoi[char] = len(self.itos)
                self.itos.append(char)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(char, UNK) for char in text]

    def decode(self, ids: list[int]) -> str:
        chars: list[str] = []
        reserved = set(ID_TO_BANK) | {PAD, BOS, EOS, UNK}
        for idx in ids:
            if idx == EOS:
                break
            if idx in reserved:
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
        return "".join(chars)

    def to_list(self) -> list[str]:
        return list(self.itos)

    @classmethod
    def from_list(cls, items: list[str]) -> Vocab:
        vocab = cls()
        vocab.itos = list(items)
        vocab.stoi = {tok: i for i, tok in enumerate(vocab.itos)}
        return vocab


def build_vocab(rows) -> Vocab:
    vocab = Vocab()
    for _bank, head, gloss in rows:
        vocab.add(head)
        vocab.add(gloss)
    return vocab


class RowFile:
    """大文件只留每行起点，训练时再读那一行。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offsets = array.array("Q")
        with path.open("rb") as handle:
            while True:
                pos = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(pos)
        self._handle = path.open("rb")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, index: int) -> tuple[str, str, str]:
        self._handle.seek(self.offsets[index])
        item = json.loads(self._handle.readline().decode("utf-8"))
        return item["bank"], item["head"], item["gloss"]

    def __iter__(self):
        with self.path.open("rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                yield item["bank"], item["head"], item["gloss"]

    def sample(self, count: int) -> list[tuple[str, str, str]]:
        chosen = random.sample(range(len(self)), min(count, len(self)))
        return [self[index] for index in chosen]


def _tail(vocab: Vocab, text: str, room: int) -> list[int]:
    ids = vocab.encode(text)
    if len(ids) > room:
        ids = ids[-room:]
    return ids


def encode_pair(vocab: Vocab, bank: str, head: str, gloss: str, max_src: int, max_tgt: int) -> tuple[list[int], list[int]]:
    src = [BANK_TO_ID[bank]] + _tail(vocab, head, max_src - 1)
    tgt = [BOS] + vocab.encode(gloss)[: max_tgt - 2] + [EOS]
    return src, tgt


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit("还没有装 PyTorch。先安装带 CUDA 的 torch，再训练。") from exc
    return torch, nn


def build_model(vocab_size: int, config: dict):
    torch, nn = _require_torch()

    class SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 160) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div)
            pe[:, 1::2] = torch.cos(position * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class EncoderDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d_model = config["d_model"]
            self.d_model = d_model
            self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
            nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
            with torch.no_grad():
                self.emb.weight[PAD].zero_()
            span = max(160, int(config.get("max_src", 64)), int(config.get("max_tgt", 64))) + 8
            self.pos = SinusoidalPositionalEncoding(d_model, max_len=span)
            self.checkpoint = bool(config.get("checkpoint"))
            self.drop = nn.Dropout(config["dropout"])
            enc_layer = nn.TransformerEncoderLayer(
                d_model,
                config["nhead"],
                config["dim_ff"],
                config["dropout"],
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            dec_layer = nn.TransformerDecoderLayer(
                d_model,
                config["nhead"],
                config["dim_ff"],
                config["dropout"],
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, config["enc_layers"], enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(dec_layer, config["dec_layers"])

        def embed(self, tokens):
            return self.drop(self.pos(self.emb(tokens) * math.sqrt(self.d_model)))

        def _stack(self, layers, norm, hidden, call):
            if not (self.training and self.checkpoint):
                return None
            from torch.utils.checkpoint import checkpoint

            for layer in layers:
                def run(value, layer=layer):
                    return call(layer, value)

                hidden = checkpoint(run, hidden, use_reentrant=False)
            if norm is not None:
                hidden = norm(hidden)
            return hidden

        def encode(self, src, src_pad):
            hidden = self.embed(src)

            def call(layer, value):
                return layer(value, src_key_padding_mask=src_pad)

            stepped = self._stack(self.encoder.layers, self.encoder.norm, hidden, call)
            if stepped is not None:
                return stepped
            return self.encoder(hidden, src_key_padding_mask=src_pad)

        def decode(self, tgt, memory, src_pad, tgt_pad):
            mask = torch.triu(torch.ones(tgt.size(1), tgt.size(1), device=tgt.device, dtype=torch.bool), diagonal=1)
            hidden = self.embed(tgt)
            if self.training and self.checkpoint:
                from torch.utils.checkpoint import checkpoint

                for layer in self.decoder.layers:
                    def run(value, mem, layer=layer):
                        return layer(
                            value,
                            mem,
                            tgt_mask=mask,
                            tgt_key_padding_mask=tgt_pad,
                            memory_key_padding_mask=src_pad,
                        )

                    hidden = checkpoint(run, hidden, memory, use_reentrant=False)
                if self.decoder.norm is not None:
                    hidden = self.decoder.norm(hidden)
            else:
                hidden = self.decoder(
                    hidden,
                    memory,
                    tgt_mask=mask,
                    tgt_key_padding_mask=tgt_pad,
                    memory_key_padding_mask=src_pad,
                )
            return torch.nn.functional.linear(hidden, self.emb.weight)

        def forward(self, src, tgt_in, src_pad, tgt_pad):
            return self.decode(tgt_in, self.encode(src, src_pad), src_pad, tgt_pad)

    return EncoderDecoder()


def default_config() -> dict:
    return {
        "d_model": 256,
        "nhead": 8,
        "enc_layers": 4,
        "dec_layers": 4,
        "dim_ff": 1024,
        "dropout": 0.1,
        "max_src": 24,
        "max_tgt": GLOSS_CHARS + 2,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "warmup": 800,
        "epochs": 4,
        "batch": 128,
        "label_smoothing": 0.1,
        "grad_clip": 1.0,
        "beam": 4,
        "seed": SPLIT_SEED,
    }


def _pad(torch, rows: list[list[int]], pad: int = PAD):
    width = max(len(row) for row in rows)
    out = torch.full((len(rows), width), pad, dtype=torch.long)
    for i, row in enumerate(rows):
        out[i, : len(row)] = torch.tensor(row, dtype=torch.long)
    return out


def _lr_at(step: int, warmup: int, total: int, base: float) -> float:
    step = max(1, step)
    if step < warmup:
        return base * step / warmup
    if total <= warmup:
        return base
    progress = min(1.0, (step - warmup) / (total - warmup))
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


def _batches(rows, vocab, config, shuffle: bool):
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    batch = config["batch"]
    max_src = config["max_src"]
    max_tgt = config["max_tgt"]
    bucket: list[tuple[list[int], list[int]]] = []
    for index in order:
        bank, head, gloss = rows[index]
        bucket.append(encode_pair(vocab, bank, head, gloss, max_src, max_tgt))
        if len(bucket) == batch:
            yield bucket
            bucket = []
    if bucket:
        yield bucket


def _run_loss(torch, model, batch, device, criterion):
    srcs = [item[0] for item in batch]
    tgts = [item[1] for item in batch]
    src = _pad(torch, srcs).to(device, non_blocking=True)
    tgt = _pad(torch, tgts).to(device, non_blocking=True)
    src_pad = src == PAD
    tgt_in = tgt[:, :-1]
    labels = tgt[:, 1:]
    tgt_pad = tgt_in == PAD
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(src, tgt_in, src_pad, tgt_pad)
    loss = criterion(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1))
    tokens = int((labels != PAD).sum().item())
    return loss, tokens


def generate(model, vocab: Vocab, bank: str, head: str, device, beam: int = 4, max_len: int = 66, max_src: int = 24) -> str:
    torch, _nn = _require_torch()
    model.eval()
    src = _pad(torch, [[BANK_TO_ID[bank]] + _tail(vocab, head, max_src - 1)]).to(device)
    src_pad = src == PAD
    blocked = {PAD, BOS, UNK, *ID_TO_BANK}
    with torch.no_grad():
        memory = model.encode(src, src_pad)
        live = [([BOS], 0.0)]
        finished: list[tuple[list[int], float]] = []
        for _ in range(max_len):
            cand: list[tuple[list[int], float]] = []
            still = [(seq, score) for seq, score in live if seq[-1] != EOS]
            finished.extend((seq, score) for seq, score in live if seq[-1] == EOS)
            if not still:
                break
            tgt = _pad(torch, [seq for seq, _score in still]).to(device)
            tgt_pad = tgt == PAD
            mem = memory.expand(tgt.size(0), -1, -1)
            pad = src_pad.expand(tgt.size(0), -1)
            logits = model.decode(tgt, mem, pad, tgt_pad)[:, -1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
            for idx in blocked:
                logp[:, idx] = -float("inf")
            topv, topi = logp.topk(beam, dim=-1)
            for row, (seq, score) in enumerate(still):
                for value, idx in zip(topv[row].tolist(), topi[row].tolist()):
                    cand.append((seq + [int(idx)], score + float(value)))
            cand.sort(key=lambda item: item[1] / (len(item[0]) ** 0.6), reverse=True)
            live = cand[:beam]
        finished.extend(seq_score for seq_score in live if seq_score[0][-1] != EOS)
        if not finished:
            return ""
        best = max(finished, key=lambda item: item[1] / (len(item[0]) ** 0.6))
    return vocab.decode(best[0])


def _exact(model, vocab, rows, device, beam: int, limit: int, max_src: int = 24, max_len: int = 66) -> float:
    if not rows:
        return 0.0
    gold = gold_map(rows)
    keys = list(gold)
    random.shuffle(keys)
    keys = keys[:limit]
    hit = 0
    for bank, head in keys:
        hyp = generate(model, vocab, bank, head, device, beam=beam, max_len=max_len, max_src=max_src)
        if hyp in gold[(bank, head)]:
            hit += 1
    return hit / len(keys)


def _probe_rate(torch, rows, config, device) -> float:
    vocab = build_vocab(rows[:2000])
    model = build_model(len(vocab.itos), config).to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    count = 0
    started = time.time()
    for batch_rows in _batches(rows[: config["batch"] * 10], vocab, config, shuffle=False):
        opt.zero_grad(set_to_none=True)
        loss, _tokens = _run_loss(torch, model, batch_rows, device, criterion)
        loss.backward()
        opt.step()
        count += 1
        if count >= 8:
            break
    elapsed = max(time.time() - started, 1e-6)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return count / elapsed


def _write_used(path: Path, rows: list[tuple[str, str, str]]) -> None:
    import json

    with path.open("w", encoding="utf-8") as handle:
        for bank, head, gloss in rows:
            handle.write(json.dumps({"bank": bank, "head": head, "gloss": gloss}, ensure_ascii=False))
            handle.write("\n")


def _overfit_gate(torch, device, log) -> None:
    """用 16 条短样本确认掩码和解码能记住，再开始正式训练。"""
    pairs = [("zh", f"词{i}", f"义{i}") for i in range(16)]
    vocab = build_vocab(pairs)
    config = default_config()
    config["dropout"] = 0.0
    model = build_model(len(vocab.itos), config).to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    last = 0.0
    for _step in range(1, 161):
        batch = random.choices(pairs, k=16)
        encoded = [encode_pair(vocab, bank, head, gloss, 24, 16) for bank, head, gloss in batch]
        opt.zero_grad(set_to_none=True)
        loss, _tokens = _run_loss(torch, model, encoded, device, criterion)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = float(loss.item())
    model.eval()
    copied = sum(
        1
        for bank, head, gloss in pairs
        if generate(model, vocab, bank, head, device, beam=2, max_len=8) == gloss
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log(f"过拟合自检：损失 {last:.3f}，16 条记住 {copied} 条")
    if copied < 14:
        raise RuntimeError(f"Transformer 记不住短样本（{copied}/16），掩码或解码有问题，停止正式训练。")


def train(
    task_dir: Path | None = None,
    log=print,
    epochs: int | None = None,
    batch: int | None = None,
    max_src: int | None = None,
    max_tgt: int | None = None,
    dropout: float | None = None,
    limit: int | None = None,
    max_seconds: float | None = None,
    resume: bool = False,
    preset: str | None = None,
    train_name: str = "train.jsonl",
    val_name: str = "val.jsonl",
) -> dict:
    torch, nn = _require_torch()
    root = task_dir or TASK_DIR
    train_path = root / train_name
    if train_path.stat().st_size > 200_000_000:
        train_rows = RowFile(train_path)
        log(f"训练文件按行读取，{len(train_rows)} 条，不整表放进内存。")
    else:
        train_rows = load_rows(train_path)
    val_rows = load_rows(root / val_name)
    config = default_config()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        log(f"GPU {torch.cuda.get_device_name(0)}")
        if preset == "dialog":
            config.update(
                d_model=768,
                nhead=12,
                enc_layers=12,
                dec_layers=12,
                dim_ff=3072,
                batch=4,
                epochs=5,
                warmup=2000,
                label_smoothing=0.0,
                max_src=4096,
                max_tgt=48,
                dropout=0.1,
                checkpoint=True,
            )
            log("对话预设：宽度 768、12 层，上下文 4096，梯度检查点。")
    else:
        threads = int(os.environ.get("UONT_THREADS") or 0) or (os.cpu_count() or 4)
        torch.set_num_threads(threads)
        config.update(
            d_model=128,
            nhead=4,
            enc_layers=2,
            dec_layers=2,
            dim_ff=512,
            batch=32,
            epochs=3,
            warmup=200,
        )
        log("CUDA 版 PyTorch 约 2.7GB，当前网络下不了。这次用 CPU 版，模型改成 2 层、宽度 128。")
        config["epochs"] = 8
        config["warmup"] = 400
        config["label_smoothing"] = 0.0
        cap = 16000 if limit is None else limit
        train_rows = stratified_sample(train_rows, min(len(train_rows), cap), config["seed"])
        log(f"分层抽取 {len(train_rows)} 条，训练预设 {config['epochs']} 轮。")
    if epochs is not None:
        config["epochs"] = epochs
    if batch is not None:
        config["batch"] = batch
    if max_src is not None:
        config["max_src"] = max_src
    if max_tgt is not None:
        config["max_tgt"] = max_tgt
    if dropout is not None:
        config["dropout"] = dropout
    vocab = None
    prior_history: list = []
    prior_best = float("inf")
    if resume and (root / "transformer.pt").is_file():
        try:
            blob = torch.load(root / "transformer.pt", map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(root / "transformer.pt", map_location="cpu")
        saved = blob["config"]
        for key in ("d_model", "nhead", "enc_layers", "dec_layers", "dim_ff", "dropout", "max_src", "max_tgt", "lr", "label_smoothing", "beam"):
            if key in saved:
                config[key] = saved[key]
        if epochs is not None:
            config["epochs"] = epochs
        if batch is not None:
            config["batch"] = batch
        if max_src is not None:
            config["max_src"] = max_src
        if max_tgt is not None:
            config["max_tgt"] = max_tgt
        if dropout is not None:
            config["dropout"] = dropout
        config["warmup"] = 0
        vocab = Vocab.from_list(blob["vocab"])
        prior_history = list(blob.get("history") or [])
        if prior_history:
            prior_best = min(float(item["train_loss"]) for item in prior_history)
        log(f"从已有权重继续，此前最好训练损失 {prior_best:.3f}")
    log(f"本轮 {config['epochs']} 轮，dropout {config['dropout']}，句长上限 {config['max_src']}。")
    if not isinstance(train_rows, RowFile):
        _write_used(root / "used_train.jsonl", train_rows)
    val_monitor = val_rows
    if device.type == "cpu":
        val_monitor = stratified_sample(val_rows, min(2048, len(val_rows)), config["seed"] + 1)
    if vocab is None:
        vocab = build_vocab(train_rows)
    model = build_model(len(vocab.itos), config).to(device)
    if resume and (root / "transformer.pt").is_file():
        model.load_state_dict(blob["model"])
    params = sum(p.numel() for p in model.parameters())
    log(f"参数 {params}，词表 {len(vocab.itos)}，训练 {len(train_rows)} 条，验证 {len(val_rows)} 条")
    if not resume:
        _overfit_gate(torch, device, log)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=config["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"], betas=(0.9, 0.98))
    steps_per_epoch = max(1, math.ceil(len(train_rows) / config["batch"]))
    total_steps = steps_per_epoch * config["epochs"]
    best_train = prior_best
    stale = 0
    step = 0
    history = prior_history
    best_path = root / "transformer.pt"
    started = time.time()
    for epoch in range(1, config["epochs"] + 1):
        if epoch > 1 and max_seconds is not None and (time.time() - started) >= max_seconds:
            log("到达这次的时间上限，停止。")
            break
        model.train()
        seen_loss = 0.0
        seen_tok = 0
        for batch_rows in _batches(train_rows, vocab, config, shuffle=True):
            step += 1
            lr = _lr_at(step, config["warmup"], total_steps, config["lr"])
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss, tokens = _run_loss(torch, model, batch_rows, device, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            opt.step()
            seen_loss += loss.item() * tokens
            seen_tok += tokens
            if step % 200 == 0:
                log(f"  step {step} 本步损失 {loss.item():.3f} 累计 {seen_loss / max(1, seen_tok):.3f} lr {lr:.6f}")
        train_loss = seen_loss / max(1, seen_tok)
        model.eval()
        val_loss_sum = 0.0
        val_tok = 0
        with torch.no_grad():
            for batch_rows in _batches(val_monitor, vocab, config, shuffle=False):
                loss, tokens = _run_loss(torch, model, batch_rows, device, criterion)
                val_loss_sum += loss.item() * tokens
                val_tok += tokens
        val_loss = val_loss_sum / max(1, val_tok)
        probe = 24 if device.type == "cpu" else 64
        train_probe = train_rows.sample(probe) if isinstance(train_rows, RowFile) else train_rows
        exact_train = _exact(
            model, vocab, train_probe, device, beam=1, limit=probe, max_src=config["max_src"], max_len=config["max_tgt"]
        )
        exact_val = _exact(
            model, vocab, val_rows, device, beam=1, limit=probe, max_src=config["max_src"], max_len=config["max_tgt"]
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "exact_train": round(exact_train, 4),
                "exact_val": round(exact_val, 4),
            }
        )
        log(
            f"第 {epoch} 轮 训练损失 {train_loss:.3f} 验证损失 {val_loss:.3f} "
            f"训练精确 {exact_train:.2f} 验证精确 {exact_val:.2f}"
        )
        if train_loss < best_train - 0.01:
            best_train = train_loss
            stale = 0
            torch.save(
                {"model": model.state_dict(), "vocab": vocab.to_list(), "config": config, "history": history},
                best_path,
            )
        else:
            stale += 1
            if stale >= 2:
                log("训练集损失不再明显下降，停止。")
                break
    if not best_path.is_file():
        torch.save(
            {"model": model.state_dict(), "vocab": vocab.to_list(), "config": config, "history": history},
            best_path,
        )
    meta = {
        "params": params,
        "vocab": len(vocab.itos),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "cpu_subset": device.type == "cpu",
        "best_train_loss": None if best_train == float("inf") else round(best_train, 4),
        "history": history,
        "recipe": "Pre-LN 编码器-解码器，AdamW，预热后余弦退火，标签平滑 0.1，梯度裁剪 1.0，bfloat16，束搜索 4",
    }
    (root / "transformer_meta.json").write_text(
        __import__("json").dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log("训练完成")
    return meta


def load_trained(task_dir: Path | None = None):
    torch, _nn = _require_torch()
    root = task_dir or TASK_DIR
    path = root / "transformer.pt"
    if not path.is_file():
        raise FileNotFoundError(f"还没有训练好的权重：{path}")
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    vocab = Vocab.from_list(blob["vocab"])
    config = blob["config"]
    model = build_model(len(vocab.itos), config)
    model.load_state_dict(blob["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, vocab, config, device
