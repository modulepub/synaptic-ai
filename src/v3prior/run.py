"""入口：生成数据 → 训练（按时长预算）→ 评估 → 落盘。

用法：
  $env:PYTHONPATH="D:\synaptic-ai\src"
  py -3 -m v3prior.run --out data --minutes 20
  py -3 -m v3prior.run --out data --quick
"""

import argparse
import json
import os
import platform
import sys
import time

import torch

from . import data as D
from .config import Config
from .train import evaluate, train


class Logger:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.path = path

    def __call__(self, msg):
        print(msg, flush=True)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    cfg = Config()
    if args.seed is not None:
        cfg.seed = args.seed
    if args.minutes is not None:
        cfg.minutes = args.minutes
    if args.quick:
        cfg.n_train, cfg.n_val, cfg.n_test = 400, 64, 64
        cfg.minutes, cfg.log_every, cfg.batch = 0.3, 5, 16

    for sub in ("corpus", "artifacts"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    log = Logger(os.path.join(args.out, "artifacts", "run.log"))
    t0 = time.time()
    log(f"python {platform.python_version()} | torch {torch.__version__} | {cfg.device} | seed {cfg.seed}")
    log(f"config {json.dumps(cfg.to_dict(), ensure_ascii=False)}")

    log("build sessions ...")
    tr = D.build(cfg.n_train, cfg, cfg.seed)
    va = D.build(cfg.n_val, cfg, cfg.seed + 100_000)
    te = D.build(cfg.n_test, cfg, cfg.seed + 200_000)
    for name, sp in (("train", tr), ("val", va), ("test", te)):
        sp.to_npz(os.path.join(args.out, "corpus", f"{name}.npz"))
    D.sample_jsonl(tr, os.path.join(args.out, "corpus", "sample.jsonl"), n=3)
    manifest = {
        "prototype": "v3prior 0.2.0 (multi-turn)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": platform.python_version(), "torch": torch.__version__,
        "config": cfg.to_dict(), "vocab": D.VOCAB,
        "splits": {n: {"sessions": len(s.ids), "turns": D.TURNS,
                       "tokens": int(s.valid.sum()), "sha256": D.digest(s)}
                   for n, s in (("train", tr), ("val", va), ("test", te))},
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    for n in ("train", "val", "test"):
        m = manifest["splits"][n]
        log(f"  {n}: sessions={m['sessions']} tokens={m['tokens']} sha256={m['sha256'][:16]}")

    log("train ...")
    model, hist, sec = train(cfg, tr, va, log=log)
    log("evaluate ...")
    metrics = dict(manifest=manifest, train_seconds=round(sec, 1),
                   steps=len(hist) * cfg.log_every if hist else 0,
                   history=hist, val=evaluate(cfg, model, va), test=evaluate(cfg, model, te),
                   params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    torch.save({"cfg": cfg.to_dict(), "state": model.state_dict()},
               os.path.join(args.out, "artifacts", "model.pt"))
    json.dump(metrics, open(os.path.join(args.out, "artifacts", "metrics.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    log("")
    log("=== summary ===")
    log(f"params {metrics['params']:,} | trained {sec:.0f}s")
    log(f"test  acc {metrics['test']['acc']:.4f} | lm_q {metrics['test']['lm_q']:.3f} "
        f"| rel {metrics['test']['rel']:.3f} | wr {metrics['test']['wr']:.3f} "
        f"| slots {metrics['test']['slots']:.1f}")
    log(f"val   acc {metrics['val']['acc']:.4f} | slots {metrics['val']['slots']:.1f}")
    log(f"total {time.time()-t0:.0f}s")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
