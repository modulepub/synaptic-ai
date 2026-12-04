"""GPU 版训练：把 dsm 的对话模型放大到显存允许的上限。

  $env:PYTHONPATH="D:\synaptic-ai\src"
  py -3 -m v3prior.dgpu --d 768 --layers 6 --mlp 3072 --minutes 10

会打印参数量、每步耗时、显存峰值；OOM 时自动把 batch 减半重试。
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import dsm as M

OUT = "data/artifacts/dlg_gpu.pt"


def make_cfg(args):
    cfg = M.Cfg()
    cfg.d = args.d
    cfg.n_layers = args.layers
    cfg.n_heads = args.heads
    cfg.d_mlp = args.mlp
    cfg.batch = args.batch
    cfg.lr = args.lr
    cfg.n_train = args.docs
    cfg.seed = args.seed
    return cfg


def step_loss(model, cfg, b, mem):
    loss = 0.0
    V = model.emb.weight.shape[0]
    for t in range(M.TURNS):
        h, _ = model.forward(b["ids"][:, t], b["seg"][:, t], b["valid"][:, t], mem)
        logits = h @ model.emb.weight.T
        tgt = b["ids"][:, t, 1:]
        m = (b["seg"][:, t, 1:] == 1).float() * b["valid"][:, t, 1:].float() * \
            b["valid"][:, t, :-1].float()
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, V), tgt.reshape(-1), reduction="none")
        loss = loss + (ce * m.reshape(-1)).sum() / m.sum().clamp_min(1)
        at = b["is_assert"][:, t].bool()
        if at.any():
            mem = model.write(mem, b["subj"][:, t][at], b["obj"][:, t][at])
    return loss


def run(args):
    dev = "cuda"
    assert torch.cuda.is_available(), "CUDA 不可用"
    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
          f"free {torch.cuda.mem_get_info()[0]/2**20:.0f} MiB")
    cfg = make_cfg(args)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    print(f"build {cfg.n_train} sessions ...")
    data = M.to_torch(M.build(cfg.n_train, cfg, cfg.seed), "cpu")   # 数据留内存，按 batch 上卡
    model = M.DlgModel(cfg).to(dev)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"params {n_p:,} | d={cfg.d} L={cfg.n_layers} mlp={cfg.d_mlp}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    bs, N = cfg.batch, cfg.n_train
    rng = np.random.default_rng(cfg.seed + 1)
    t0, step, hist = time.time(), 0, []
    torch.cuda.reset_peak_memory_stats()
    while time.time() - t0 < args.minutes * 60:
        idx = torch.as_tensor(rng.integers(0, N, bs))
        b = {k: v[idx].to(dev) for k, v in data.items()}
        mem = model.init_mem(bs, dev)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            loss = step_loss(model, cfg, b, mem)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step % args.log_every == 0:
            el = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**20
            hist.append(dict(step=step, sec=round(el, 1), loss=float(loss.detach()),
                             peak_mib=round(peak)))
            print(f"step {step:5d} {el:6.0f}s loss {float(loss.detach()):.3f} "
                  f"peak {peak:.0f} MiB  {step/el:.2f} step/s")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state": model.state_dict()}, OUT)
    meta = dict(params=n_p, cfg=cfg.__dict__, steps=step, seconds=round(time.time() - t0, 1),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20), hist=hist)
    with open("data/artifacts/dlg_gpu.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("saved", OUT)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--mlp", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--docs", type=int, default=40000)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
