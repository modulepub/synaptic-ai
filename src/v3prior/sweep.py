"""显存/速度扫描：在 MX450 上试出能放下的最大模型。

  py -3 -m v3prior.sweep
"""

import time

import torch

from . import dgpu, dsm as M

SIZES = [
    dict(d=384, n_layers=4, n_heads=6, d_mlp=1536),
    dict(d=512, n_layers=6, n_heads=8, d_mlp=2048),
    dict(d=768, n_layers=6, n_heads=8, d_mlp=3072),
    dict(d=768, n_layers=8, n_heads=8, d_mlp=3072),
    dict(d=1024, n_layers=6, n_heads=8, d_mlp=4096),
    dict(d=1024, n_layers=8, n_heads=8, d_mlp=4096),
]


def probe(spec, batch=64, steps=4):
    cfg = M.Cfg()
    for k, v in spec.items():
        setattr(cfg, k, v)
    cfg.batch = batch
    cfg.n_train = 256
    try:
        data = M.to_torch(M.build(256, cfg, 1), "cuda")
        model = M.DlgModel(cfg).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        b = {k: v[:batch] for k, v in data.items()}
        t0 = time.time()
        for _ in range(steps):
            mem = model.init_mem(batch, "cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = dgpu.step_loss(model, cfg, b, mem)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / steps
        peak = torch.cuda.max_memory_allocated() / 2**20
        n = sum(p.numel() for p in model.parameters())
        del model, opt
        torch.cuda.empty_cache()
        return dict(ok=True, params=n, sec=round(dt, 3), peak=round(peak))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return dict(ok=False, params=0, sec=0, peak=0)


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU {torch.cuda.get_device_name(0)} | total {props.total_memory/2**20:.0f} MiB | "
          f"free {torch.cuda.mem_get_info()[0]/2**20:.0f} MiB")
    print(f"{'d':>5} {'L':>3} {'mlp':>5} {'params':>13} {'s/step':>7} {'peakMiB':>8}  ok")
    for spec in SIZES:
        r = probe(spec)
        print(f"{spec['d']:>5} {spec['n_layers']:>3} {spec['d_mlp']:>5} {r['params']:>13,} "
              f"{r['sec']:>7.2f} {r['peak']:>8}  {'Y' if r['ok'] else 'N'}")


if __name__ == "__main__":
    main()
