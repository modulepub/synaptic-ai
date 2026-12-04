"""真实语料训练：BPE 分词 + 小型 GPT（不含记忆槽）。

  py -3 -m v3prior.real --corpus data/corpus/tinystories_125m.txt --minutes 20

只做一件事：在标准文本上把语言模型跑起来，看它能不能生成像样的短句。
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = "data/artifacts/real_gpt.pt"
TOK = "data/artifacts/bpe"
IDS = "data/artifacts/tokens.npy"


def get_tokenizer(corpus, vocab_size=4096):
    from tokenizers import ByteLevelBPETokenizer
    # Windows 上 tokenizers 的 save() 偶发 os error 5，这里每次现训（几十秒），不落盘
    tok = ByteLevelBPETokenizer()
    tok.train(files=[corpus], vocab_size=vocab_size, min_frequency=2,
              special_tokens=["<|endoftext|>"])
    return tok


def encode(tok, corpus, ids_path):
    if os.path.exists(ids_path):
        return np.load(ids_path)
    text = open(corpus, encoding="utf-8", errors="ignore").read()
    ids = tok.encode(text).ids
    arr = np.array(ids, dtype=np.uint16)
    np.save(ids_path, arr)
    return arr


class Block(nn.Module):
    def __init__(self, d, h, mlp):
        super().__init__()
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))

    def forward(self, x, mask):
        B, T, d = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv
        att = (q @ k.transpose(-2, -1)) / (self.hd ** 0.5)
        att = att.masked_fill(~mask, -1e4).softmax(-1)
        a = (att @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.out(a)
        x = x + self.mlp(self.n2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab, d=256, layers=4, heads=4, mlp=1024, seq=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([Block(d, heads, mlp) for _ in range(layers)])
        self.nf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.seq = seq

    def forward(self, ids):
        T = ids.shape[1]
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device))[None]
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.nf(x))


def train(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = get_tokenizer(args.corpus, args.vocab)
    ids_path = os.path.join("data/artifacts", "tokens_" + os.path.basename(args.corpus) + ".npy")
    ids = encode(tok, args.corpus, ids_path)
    print(f"corpus {len(ids):,} tokens | vocab {tok.get_vocab_size()} | device {dev}")
    model = GPT(tok.get_vocab_size(), d=args.d, layers=args.layers, heads=args.heads,
                mlp=args.mlp, seq=args.seq).to(dev)
    print(f"params {sum(p.numel() for p in model.parameters()):,}")
    if args.resume and os.path.exists(args.out):
        ck = torch.load(args.out, map_location="cpu")
        if ck["cfg"]["vocab"] == tok.get_vocab_size():
            model.load_state_dict(ck["state"])
            print("resumed from", args.out)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    N, T, B = len(ids), args.seq, args.batch
    rng = np.random.default_rng(0)
    t0, step = time.time(), 0
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    while time.time() - t0 < args.minutes * 60:
        starts = rng.integers(0, N - T - 1, B)
        x = torch.as_tensor(np.stack([ids[s:s + T] for s in starts]).astype(np.int64), device=dev)
        y = torch.as_tensor(np.stack([ids[s + 1:s + 1 + T] for s in starts]).astype(np.int64), device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            logits = model(x)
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
                  f"ppl {np.exp(float(loss.detach())):.1f} | {step/el:.2f} step/s")
    torch.save({"state": model.state_dict(), "cfg": dict(
        vocab=tok.get_vocab_size(), d=args.d, layers=args.layers, heads=args.heads,
        mlp=args.mlp, seq=args.seq)}, args.out)
    print("saved", args.out)
    return model, tok


@torch.no_grad()
def sample(model, tok, prompt, n=120, temp=0.8, topk=40):
    model.eval()
    ids = tok.encode(prompt).ids[-model.seq:]
    x = torch.tensor([ids], device=next(model.parameters()).device)
    out = list(ids)
    for _ in range(n):
        logits = model(x[:, -model.seq:])[0, -1] / temp
        v, _ = torch.topk(logits, topk)
        logits[logits < v[-1]] = -float("inf")
        nxt = int(torch.multinomial(logits.softmax(-1), 1))
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=x.device)], 1)
    return tok.decode(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus/tinystories_125m.txt")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prompt", default="")
    args = ap.parse_args(argv)
    if args.prompt:
        ck = torch.load(args.out, map_location="cpu")
        tok = get_tokenizer(args.corpus, args.vocab)
        m = GPT(ck["cfg"]["vocab"], **{k: ck["cfg"][k] for k in ("d", "layers", "heads", "mlp", "seq")})
        m.load_state_dict(ck["state"])
        print(sample(m, tok, args.prompt))
        return
    model, tok = train(args)
    for p in ["One day, ", "The little girl ", "Tom was "]:
        print("---")
        print(sample(model, tok, p, 100))


if __name__ == "__main__":
    main()
