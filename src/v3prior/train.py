"""多轮会话训练与评估。"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .model import TinyV3

KEYS = ["ids", "seg", "valid", "fact_subj", "fact_obj", "n_facts",
        "q_subj", "q_ans", "n_q", "rel_i", "rel_j", "rel_y", "rel_valid"]


def to_torch(sp, device="cpu"):
    return {k: torch.as_tensor(getattr(sp, k), device=device) for k in KEYS}


def _turn(b, t):
    return {k: v[:, t] for k, v in b.items()}


def _subj_pos(device, F_):
    return torch.arange(F_, device=device) * 3 + 1


def turn_loss(model, cfg, tb, h, alpha, t):
    ids, seg, valid = tb["ids"], tb["seg"], tb["valid"]
    logits = model.logits(h)
    lp = F.log_softmax(logits[:, :-1], -1)
    tgt = ids[:, 1:]
    ok = (valid[:, :-1] * valid[:, 1:]).bool()
    nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    fact_seg = (seg[:, :-1] == 0) & ok
    q_seg = (seg[:, :-1] == 1) & ok
    lm_f = (nll * fact_seg).sum() / fact_seg.sum().clamp_min(1)
    lm_q = (nll * q_seg).sum() / q_seg.sum().clamp_min(1)

    # 关系头：内容通道
    ri, rj = tb["rel_i"], tb["rel_j"]
    ei = torch.gather(model.emb(ids), 1, ri.unsqueeze(-1).expand(-1, -1, cfg.d))
    ej = torch.gather(model.emb(ids), 1, rj.unsqueeze(-1).expand(-1, -1, cfg.d))
    raw = (model.uc(ei) * model.vc(ej)).sum(-1) / math.sqrt(cfg.d_pi)
    logit = model.rel_bias + model.rel_w * raw
    rv = tb["rel_valid"].bool()
    rel = F.binary_cross_entropy_with_logits(logit[rv], tb["rel_y"].float()[rv]) if rv.any() \
        else torch.zeros((), device=ids.device)

    # 查询段稀疏
    qmask = (seg == 1).bool()
    if qmask.any():
        a = alpha[qmask]                                   # [nq, S]
        active = (a > 1e-3).float().sum(-1).mean()
        sp = torch.relu(active - cfg.sp_target)
    else:
        sp = torch.zeros((), device=ids.device)
    return lm_f, lm_q, rel, sp


def rollout(model, cfg, b, train=True):
    B = b["ids"].shape[0]
    mem = model.init_mem(B, b["ids"].device)
    totals = dict(lm_f=0.0, lm_q=0.0, rel=0.0, sp=0.0)
    acc_lm_f, acc_lm_q, acc_rel, acc_sp = 0.0, 0.0, 0.0, 0.0
    n = 0
    accs, qs = [], []
    for t in range(D.TURNS):
        tb = _turn(b, t)
        h, alpha = model.forward_turn(tb["ids"], tb["seg"], tb["valid"], mem)
        lm_f, lm_q, rel, sp = turn_loss(model, cfg, tb, h, alpha, t)
        acc_lm_f = acc_lm_f + lm_f
        acc_lm_q = acc_lm_q + lm_q
        acc_rel = acc_rel + rel
        acc_sp = acc_sp + sp
        n += 1
        # 检索统计与 used 标记
        qm = tb["seg"] == 1
        if qm.any():
            a = alpha[qm]
            used = (a > 0.5).any(0)
            mem["used"] = mem["used"] | used.unsqueeze(0)
            # 答案准确率：查询段里所有 s->o 的相邻实体对；位置由数据给出，不写死
            prev_ids = tb["ids"][:, :-1]
            next_ids = tb["ids"][:, 1:]
            is_ent = lambda x: (x >= D.ENT0) & (x < D.FILL0)
            am = qm[:, :-1] & is_ent(prev_ids) & is_ent(next_ids) & tb["valid"][:, 1:].bool()
            if am.any():
                pred = model.logits(h[:, :-1]).argmax(-1)
                accs.append((pred[am] == next_ids[am]).float())
        mem = model.write(mem, tb["fact_subj"], tb["fact_obj"], tb["n_facts"], h,
                          _subj_pos(b["ids"].device, D.FACTS))
    # 写什么（L_wr）
    vm = mem["valid"]
    if vm.any():
        wr = F.binary_cross_entropy(mem["score"][vm].clamp(1e-4, 1 - 1e-4),
                                    mem["used"][vm].float())
    else:
        wr = torch.zeros((), device=b["ids"].device)
    loss = (acc_lm_f / n + cfg.w_lm_q * acc_lm_q / n
            + cfg.lam_rel * acc_rel / n + cfg.lam_sp * acc_sp / n
            + cfg.lam_wr * wr)
    acc = float(torch.cat(accs).mean()) if accs else 0.0
    slot_use = float(mem["valid"].float().sum(-1).mean())
    parts = dict(lm_f=float(acc_lm_f.detach()) / n, lm_q=float(acc_lm_q.detach()) / n,
                 rel=float(acc_rel.detach()) / n, sp=float(acc_sp.detach()) / n,
                 wr=float(wr.detach()))
    return loss, parts, dict(acc=acc, slots=slot_use, used=float(mem["used"].float().mean()))


def train(cfg, train_sp, val_sp, log=print):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = TinyV3(cfg)
    head_names = {"uc.weight", "uc.bias", "vc.weight", "vc.bias", "rel_bias", "rel_w",
                  "uh.weight", "uh.bias", "vh.weight", "vh.bias"}
    head = [p for n_, p in model.named_parameters() if n_ in head_names]
    rest = [p for n_, p in model.named_parameters() if n_ not in head_names]
    opt = torch.optim.AdamW([
        {"params": head, "lr": cfg.lr_head, "weight_decay": 0.0},
        {"params": [p for p in rest if p.dim() > 1], "weight_decay": cfg.weight_decay},
        {"params": [p for p in rest if p.dim() <= 1], "weight_decay": 0.0},
    ], lr=cfg.lr)
    data = to_torch(train_sp)
    val = to_torch(val_sp)
    N = len(train_sp.ids)
    rng = np.random.default_rng(cfg.seed + 1)
    t0 = time.time()
    step, hist = 0, []
    while time.time() - t0 < cfg.minutes * 60:
        idx = torch.as_tensor(rng.integers(0, N, cfg.batch))
        b = {k: v[idx] for k, v in data.items()}
        loss, parts, st = rollout(model, cfg, b, train=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % cfg.log_every == 0:
            vb = {k: v[:128] for k, v in val.items()}
            with torch.no_grad():
                _, vparts, vst = rollout(model, cfg, vb, train=False)
            hist.append(dict(step=step, sec=round(time.time() - t0, 1), **parts,
                             val_acc=vst["acc"], val_slots=vst["slots"]))
            log(f"step {step:4d} {time.time()-t0:5.0f}s | lmF {parts['lm_f']:.3f} "
                f"lmQ {parts['lm_q']:.3f} rel {parts['rel']:.3f} wr {parts['wr']:.3f} "
                f"| val acc {vst['acc']:.3f} slots {vst['slots']:.1f} "
                f"| train acc {st['acc']:.3f}")
    return model, hist, time.time() - t0


@torch.no_grad()
def evaluate(cfg, model, sp):
    model.eval()
    b = to_torch(sp)
    n = len(sp.ids)
    accs, slots = [], []
    tot = dict(lm_f=0, lm_q=0, rel=0, wr=0)
    for i in range(0, n, 128):
        sub = {k: v[i:i + 128] for k, v in b.items()}
        _, parts, st = rollout(model, cfg, sub, train=False)
        accs.append(st["acc"]); slots.append(st["slots"])
        for k in tot:
            tot[k] += parts[k] * len(sub["ids"])
    model.train()
    return dict(acc=float(np.mean(accs)), slots=float(np.mean(slots)),
                lm_f=tot["lm_f"] / n, lm_q=tot["lm_q"] / n, rel=tot["rel"] / n,
                wr=tot["wr"] / n, n=n)
