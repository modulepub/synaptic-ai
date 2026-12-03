"""诊断：h_A 在实体位置是否携带实体身份与阵营关系（不训练主模型）。

用法：py -3 -m v3prior.diag --n 2000
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .config import Config
from .model import TinyV3
from .train import _auc, to_torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args(argv)
    cfg = Config()
    torch.manual_seed(cfg.seed)

    sp = D.build(args.n, cfg, cfg.seed)
    b = to_torch(sp)
    model = TinyV3(cfg).eval()
    with torch.no_grad():
        hA = model.forward_a(b["a_ids"], b["a_mask"])

    n = hA.shape[0]
    ri, rj = b["rel_i"], b["rel_j"]
    xi = torch.gather(hA, 1, ri.unsqueeze(-1).expand(-1, -1, hA.size(-1))).reshape(-1, hA.size(-1))
    xj = torch.gather(hA, 1, rj.unsqueeze(-1).expand(-1, -1, hA.size(-1))).reshape(-1, hA.size(-1))
    y = b["rel_yt"].reshape(-1).float()
    split = int(0.8 * xi.shape[0])
    Xtr, Xte = torch.cat([xi, xj], -1)[:split], torch.cat([xi, xj], -1)[split:]
    ytr, yte = y[:split], y[split:]

    # 1) 线性探针：关系真值能否从 [h_i; h_j] 读出
    probe = torch.nn.Linear(2 * cfg.d, 1)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(args.steps):
        loss = F.binary_cross_entropy_with_logits(probe(Xtr).squeeze(-1), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        s = probe(Xte).squeeze(-1).numpy()
    auc_rel = _auc(yte.numpy(), s)

    # 2) 实体身份探针：h 能否区分 80 个实体（多分类）
    ent_ids = torch.arange(D.ENT0, D.ENT0 + cfg.n_ent_k)
    h_ent = model.emb.weight[ent_ids].detach()             # 纯嵌入，作为上界
    ent_probe = torch.nn.Linear(cfg.d, cfg.n_ent_k)
    opt2 = torch.optim.Adam(ent_probe.parameters(), lr=1e-2)
    tgt = torch.arange(cfg.n_ent_k)
    for _ in range(args.steps):
        loss = F.cross_entropy(ent_probe(h_ent), tgt)
        opt2.zero_grad(); loss.backward(); opt2.step()
    with torch.no_grad():
        acc_ent = float((ent_probe(h_ent).argmax(-1) == tgt).float().mean())

    # 3) 关系对称性：同阵营对与异阵营对在 h_i*h_j 上的可分性（线性探针已覆盖，这里给统计）
    print(json.dumps({
        "docs": n, "pairs": int(xi.shape[0]),
        "probe_auc_rel": round(float(auc_rel), 4),
        "probe_acc_entity_from_emb": round(acc_ent, 4),
        "h_mean_norm": round(float(hA.norm(dim=-1).mean()), 3),
        "h_std": round(float(hA.std()), 4),
        "pi_like_dot_std": round(float((xi * xj).sum(-1).std()), 4),
        "label_balance": round(float(y.mean()), 3),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
