"""按 v2 设计文档做一次对标实验（不改设计，只补必要细节）。

任务：固定知识图谱上的关系推理（1 跳 / 2 跳复合）。
模型 A：文档里的关联基底 —— 4 个关系通道的复耦合 T={w e^{iφ}}，ρ 步流，L_coh 正则。
模型 B：同任务的 Transformer（读完整事实表 + 查询）。
同数据、同步数，比较准确率与参数量。
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ENT = 40
N_REL = 4
COMPOSE = np.array([[0, 1, 2, 3],
                    [1, 0, 3, 2],
                    [2, 3, 0, 1],
                    [3, 2, 1, 0]])


def make_graph(seed=0, per=3):
    rng = np.random.default_rng(seed)
    edges = []
    for a in range(N_ENT):
        others = [b for b in range(N_ENT) if b != a]
        pick = rng.choice(len(others), size=per, replace=False)
        for i in pick:
            edges.append((a, int(rng.integers(N_REL)), int(others[i])))
    return edges


def make_queries(edges, seed=0):
    rng = np.random.default_rng(seed)
    one, two = {}, {}
    for a, r, b in edges:
        one.setdefault((a, b), r)
    for a, r, b in edges:
        for b2, s, c in edges:
            if b2 == b and c != a:
                two.setdefault((a, c), int(COMPOSE[r, s]))
    items = [("1hop", k, v) for k, v in one.items()] + [("2hop", k, v) for k, v in two.items()]
    rng.shuffle(items)
    cut = int(len(items) * 0.8)
    return items[:cut], items[cut:]


class V2Substrate(nn.Module):
    def __init__(self, d=16, rho=3, lam=0.1):
        super().__init__()
        self.d, self.rho, self.lam = d, rho, lam
        self.w = nn.Parameter(torch.rand(N_REL, N_ENT, N_ENT) * 0.1)
        self.phi = nn.Parameter(torch.randn(N_REL, N_ENT, N_ENT) * 0.1)
        self.theta = nn.Parameter(torch.zeros(N_ENT))
        self.E = nn.Embedding(N_ENT, d)
        self.read = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, N_REL))

    def coh(self, mask):
        w = torch.sigmoid(self.w)
        phi = self.phi - (self.theta[:, None] - self.theta[None, :])[None]
        return -(w * torch.cos(phi) * mask[None]).sum() / mask.sum().clamp_min(1)

    def forward(self, a, c, mask):
        B = a.shape[0]
        x = torch.zeros(B, N_ENT, self.d, device=a.device)
        ar = torch.arange(B, device=a.device)
        x[ar, a] = x[ar, a] + self.E(a)
        x[ar, c] = x[ar, c] + self.E(c)
        w = torch.sigmoid(self.w)
        re = w * torch.cos(self.phi)
        for _ in range(self.rho):
            y = torch.einsum("rij,bjd->brid", re, x).sum(1)
            x = torch.tanh(y + x)
        h = torch.cat([x[ar, a], x[ar, c]], -1)
        return self.read(h)


class TF(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, mlp=128, seq=512):
        super().__init__()
        self.ent = nn.Embedding(N_ENT, d)
        self.rel = nn.Embedding(N_REL, d)
        self.q = nn.Embedding(1, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, mlp, batch_first=True, norm_first=True,
                                       dropout=0.0) for _ in range(layers)])
        self.nf = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_REL)

    def forward(self, toks, ent_mask, rel_mask, qmask):
        T = toks.shape[1]
        x = torch.where(ent_mask.unsqueeze(-1), self.ent(toks.clamp(0, N_ENT - 1)),
                        torch.where(rel_mask.unsqueeze(-1), self.rel(toks.clamp(0, N_REL - 1)),
                                    self.q(torch.zeros_like(toks))))
        x = x + self.pos(torch.arange(T, device=toks.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x[:, -1]))


def encode_facts(edges, a, c, max_len=512):
    toks, ent_m, rel_m, qm = [], [], [], []
    for (s, r, o) in edges:
        toks += [s, r, o]
        ent_m += [1, 0, 1]
        rel_m += [0, 1, 0]
        qm += [0, 0, 0]
    toks += [a, c]
    ent_m += [1, 1]
    rel_m += [0, 0]
    qm += [1, 1]
    pad = max_len - len(toks)
    if pad < 0:
        toks, ent_m, rel_m, qm = toks[:max_len], ent_m[:max_len], rel_m[:max_len], qm[:max_len]
    else:
        toks += [0] * pad
        ent_m += [1] * pad
        rel_m += [0] * pad
        qm += [1] * pad
    return toks, ent_m, rel_m, qm


def run(kind, train_q, test_q, edges, args):
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mask = torch.zeros(N_REL, N_ENT, N_ENT, device=dev)
    for (s, r, o) in edges:
        mask[r, s, o] = 1.0
    if kind == "v2":
        model = V2Substrate(d=args.d, rho=args.rho, lam=args.lam).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    else:
        model = TF(d=args.tfd, layers=args.layers).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_par = sum(p.numel() for p in model.parameters())
    batch = args.batch
    for step in range(args.steps):
        idx = np.random.default_rng(step).integers(0, len(train_q), batch)
        qs = [train_q[i] for i in idx]
        a = torch.tensor([q[1][0] for q in qs], device=dev)
        c = torch.tensor([q[1][1] for q in qs], device=dev)
        y = torch.tensor([q[2] for q in qs], device=dev)
        if kind == "v2":
            logits = model(a, c, mask)
            inv = model.coh(mask)
            loss = F.cross_entropy(logits, y) + args.lam * (-inv)
        else:
            rows = [encode_facts(edges, int(x[1][0]), int(x[1][1])) for x in qs]
            toks = torch.tensor([r[0] for r in rows], device=dev)
            em = torch.tensor([r[1] for r in rows], device=dev, dtype=torch.bool)
            rm = torch.tensor([r[2] for r in rows], device=dev, dtype=torch.bool)
            qm = torch.tensor([r[3] for r in rows], device=dev, dtype=torch.bool)
            logits = model(toks, em, rm, qm)
            loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 200 == 0:
            print(f"{kind} step {step+1} loss {float(loss.detach()):.3f}", flush=True)
    # eval
    res = {}
    with torch.no_grad():
        for hop in ("1hop", "2hop"):
            qs = [q for q in test_q if q[0] == hop]
            if not qs:
                continue
            a = torch.tensor([q[1][0] for q in qs], device=dev)
            c = torch.tensor([q[1][1] for q in qs], device=dev)
            y = torch.tensor([q[2] for q in qs], device=dev)
            if kind == "v2":
                pred = model(a, c, mask).argmax(-1)
            else:
                rows = [encode_facts(edges, int(x[1][0]), int(x[1][1])) for x in qs]
                toks = torch.tensor([r[0] for r in rows], device=dev)
                em = torch.tensor([r[1] for r in rows], device=dev, dtype=torch.bool)
                rm = torch.tensor([r[2] for r in rows], device=dev, dtype=torch.bool)
                qm = torch.tensor([r[3] for r in rows], device=dev, dtype=torch.bool)
                pred = model(toks, em, rm, qm).argmax(-1)
            res[hop] = float((pred == y).float().mean())
    if kind == "v2":
        with torch.no_grad():
            res["mean_w"] = float(torch.sigmoid(model.w).mean())
            res["coh"] = float(model.coh(mask))
    return dict(kind=kind, params=n_par, **res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--rho", type=int, default=3)
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--tfd", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    edges = make_graph(seed=0, per=3)
    tr, te = make_queries(edges, seed=1)
    print(f"edges {len(edges)} | train {len(tr)} | test {len(te)} "
          f"| 2hop test {sum(1 for q in te if q[0]=='2hop')}")
    out = []
    for kind in ("v2", "tf"):
        r = run(kind, tr, te, edges, args)
        print(json.dumps(r, ensure_ascii=False))
        out.append(r)
    json.dump(out, open("data/artifacts/v2bench.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
