"""原目标的最小可执行版本：无注意力的「关联基底 + 多步流」架构，与同参数 GPT 对照。

设计（对应原理论的三条主张）：
  1. 混合算子不是即时算出的注意力，而是一个**学习得到的低秩全局耦合** W = U Vᵀ；
  2. 推理是多步传播：同一个块迭代 ρ 次，门控残差，而不是堆 L 层；
  3. 输出是传播稳定后的读出。

这个脚本只回答一个问题：同样参数、同样数据、同样算力，它和 GPT 差多少。

  py -3 -m v3prior.substrate --minutes 20 --rho 4 --rank 64
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import real as R

OUT = "data/artifacts/substrate.pt"
CORPUS = "data/corpus/tinystories.txt"


class SubBlock(nn.Module):
    """一块 = 低秩全局耦合 + 门控残差 + MLP；可迭代 ρ 次。"""

    def __init__(self, d, rank, mlp):
        super().__init__()
        self.U = nn.Parameter(torch.randn(d, rank) * (1.0 / d ** 0.5))
        self.V = nn.Parameter(torch.randn(rank, d) * (1.0 / rank ** 0.5))
        self.gate = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))

    def mix(self, x):
        # 全局耦合：与内容无关，只看状态本身（这是与注意力最根本的区别）
        return torch.tanh(x @ self.U @ self.V)

    def forward(self, x, rho):
        for _ in range(rho):
            g = torch.sigmoid(self.gate(self.n1(x)))
            x = x + g * (self.mix(self.n1(x)) - x)
        x = x + self.mlp(self.n2(x))
        return x


class Substrate(nn.Module):
    def __init__(self, vocab, d=256, layers=4, rank=64, mlp=1024, seq=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([SubBlock(d, rank, mlp) for _ in range(layers)])
        self.nf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.seq = seq

    def forward(self, ids, rho):
        T = ids.shape[1]
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        for b in self.blocks:
            x = b(x, rho)
        return self.head(self.nf(x))


def ppl(model, ids, args, dev, rho, n=40):
    model.eval()
    T, N = args.seq, len(ids)
    rng = np.random.default_rng(123)
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for _ in range(n):
            s = int(rng.integers(0, N - T - 1))
            x = torch.as_tensor(ids[s:s + T][None].astype(np.int64), device=dev)
            y = torch.as_tensor(ids[s + 1:s + 1 + T][None].astype(np.int64), device=dev)
            logits = model(x, rho)
            tot += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)))
            cnt += 1
    model.train()
    return float(np.exp(tot / cnt))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=CORPUS)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--rho", type=int, default=4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = R.get_tokenizer(args.corpus, 4096)
    ids_path = os.path.join("data/artifacts", "tokens_" + os.path.basename(args.corpus) + ".npy")
    ids = R.encode(tok, args.corpus, ids_path)
    split = int(len(ids) * 0.99)
    tr, va = ids[:split], ids[split:]
    model = Substrate(tok.get_vocab_size(), d=args.d, layers=args.layers,
                      rank=args.rank, mlp=args.mlp, seq=args.seq).to(dev)
    n = sum(p.numel() for p in model.parameters())
    print(f"tokens {len(ids):,} | params {n:,} | rho {args.rho} rank {args.rank} | {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    T, B, N = args.seq, args.batch, len(tr)
    rng = np.random.default_rng(0)
    t0, step = time.time(), 0
    while time.time() - t0 < args.minutes * 60:
        starts = rng.integers(0, N - T - 1, B)
        x = torch.as_tensor(np.stack([tr[s:s + T] for s in starts]).astype(np.int64), device=dev)
        y = torch.as_tensor(np.stack([tr[s + 1:s + 1 + T] for s in starts]).astype(np.int64), device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            logits = model(x, args.rho)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % args.log_every == 0:
            el = time.time() - t0
            print(f"step {step:5d} {el:6.0f}s loss {float(loss.detach()):.3f} "
                  f"ppl {np.exp(float(loss.detach())):.1f} | {step/el:.2f} step/s", flush=True)
    torch.save({"state": model.state_dict(),
                "cfg": dict(vocab=tok.get_vocab_size(), d=args.d, layers=args.layers,
                            rank=args.rank, mlp=args.mlp, seq=args.seq, rho=args.rho)}, OUT)
    print(f"held-out ppl: {ppl(model, va, args, dev, args.rho):.2f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
