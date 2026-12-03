"""v3 完整原型：双通道极性 + 门控残差 + 预算写入记忆。

记忆槽只存**指针与标量**（主语 id、宾语 id、强度、半衰期、写分、是否被用过），
读出时用当前参数重新投影出 key/value。这样跨轮状态更新不会原地修改需要梯度的张量，
同时 wk/wv 仍能通过读出拿到梯度（截断 BPTT，写入本身不反传）。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D

S_SLOTS = 8


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_heads
        self.hd = cfg.d // cfg.n_heads
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.out = nn.Linear(cfg.d, cfg.d)
        self.norm1 = nn.LayerNorm(cfg.d)
        self.norm2 = nn.LayerNorm(cfg.d)
        self.mlp = nn.Sequential(nn.Linear(cfg.d, cfg.d_mlp), nn.GELU(),
                                 nn.Linear(cfg.d_mlp, cfg.d))
        self.wg = nn.Linear(2 * cfg.d, cfg.d)

    def forward(self, x, attn_mask, pi):
        B, T, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = q @ k.transpose(-2, -1) / math.sqrt(self.hd) + pi.unsqueeze(1)
        att = att.masked_fill(~attn_mask.unsqueeze(1), -1e9)
        att = F.softmax(att, dim=-1)
        a = (att @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.out(a)
        h1 = x
        m = self.mlp(self.norm2(h1))
        g = torch.sigmoid(self.wg(torch.cat([h1, m], dim=-1)))
        x = h1 + g * (m - h1)
        return x, g


class TinyV3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(D.VOCAB, cfg.d)
        self.pos = nn.Embedding(D.SEQ, cfg.d)
        # 极性：内容通道（token 表征）+ 上下文通道（隐状态）
        self.uc = nn.Linear(cfg.d, cfg.d_pi, bias=True)
        self.vc = nn.Linear(cfg.d, cfg.d_pi, bias=True)
        self.uh = nn.Linear(cfg.d, cfg.d_pi, bias=True)
        self.vh = nn.Linear(cfg.d, cfg.d_pi, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.rel_bias = nn.Parameter(torch.zeros(1))
        self.rel_w = nn.Parameter(torch.tensor(2.0))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        # 记忆
        self.wk = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wq = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wv = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wp = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wtau = nn.Linear(cfg.d, 1)
        self.wscore = nn.Sequential(nn.Linear(cfg.d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.alpha_s = nn.Parameter(torch.tensor(1.0))
        self.delta = nn.Parameter(torch.tensor(0.1))
        self.last_g = []

    # ---------- 基础 ----------
    def ent_emb(self, ids):
        return self.emb.weight[ids]

    def _mask(self, seg, valid):
        m = (valid[:, None, :] * valid[:, :, None]) > 0
        same = seg[:, :, None] == seg[:, None, :]
        T = seg.shape[1]
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=seg.device))
        eye = torch.eye(T, dtype=torch.bool, device=seg.device)
        return (m & same & causal) | eye

    def content_raw(self, ids):
        e = self.emb(ids)
        return (self.uc(e) @ self.vc(e).transpose(1, 2)) / math.sqrt(self.cfg.d_pi)

    def context_raw(self, x):
        return (self.uh(x) @ self.vh(x).transpose(1, 2)) / math.sqrt(self.cfg.d_pi)

    # ---------- 前向 ----------
    def forward_turn(self, ids, seg, valid, mem):
        B, T = ids.shape
        self.last_g = []          # 每次前向重置，避免长训练时张量堆积
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        am = self._mask(seg, valid)
        rc = self.content_raw(ids)
        for blk in self.blocks:
            pi = self.gamma * torch.tanh(rc + self.context_raw(x))
            x, g = blk(x, am, pi)
            self.last_g.append(g.detach())
        r, alpha = self.read(x, seg, mem)
        return x + r, alpha

    # ---------- 记忆 ----------
    def init_mem(self, B, device):
        s = S_SLOTS
        return dict(subj=torch.zeros(B, s, dtype=torch.long, device=device),
                    obj=torch.zeros(B, s, dtype=torch.long, device=device),
                    strn=torch.zeros(B, s, device=device),
                    tau=torch.full((B, s), 2.0, device=device),
                    valid=torch.zeros(B, s, dtype=torch.bool, device=device),
                    score=torch.zeros(B, s, device=device),
                    used=torch.zeros(B, s, dtype=torch.bool, device=device))

    def slot_vectors(self, mem):
        # 克隆 id：embedding 反传会保存索引张量，槽位更新时不能原地改它
        key = F.normalize(self.wk(self.ent_emb(mem["subj"].clone())), dim=-1)
        val = self.wv(self.ent_emb(mem["obj"].clone()))
        return key, val

    def read(self, h, seg, mem):
        key, val = self.slot_vectors(mem)                        # [B,S,d]
        q = F.normalize(self.wq(h), dim=-1)                      # [B,T,d]
        cos = q @ key.transpose(1, 2)                            # [B,T,S]
        log_s = torch.log(mem["strn"].clamp_min(1e-4))
        sc = self.beta * cos + self.alpha_s * log_s.unsqueeze(1)
        sc = sc.masked_fill(~mem["valid"].unsqueeze(1), -1e9)
        alpha = torch.softmax(sc, dim=-1)
        uq = self.uh(q)
        vk = self.vh(key)
        pi = torch.tanh((uq.unsqueeze(2) * vk.unsqueeze(1)).sum(-1) / math.sqrt(self.cfg.d_pi))
        vals = val.unsqueeze(1) + self.delta * pi.unsqueeze(-1) * self.wp(val).unsqueeze(1)
        r = (alpha.unsqueeze(-1) * vals).sum(2)                  # [B,T,d]
        return r * (seg == 1).float().unsqueeze(-1), alpha

    def write(self, mem, subj, obj, n_facts, h, subj_pos):
        """预算写入。所有状态量都以 detached 值写回，避免跨轮原地改图。"""
        mem = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in mem.items()}
        mem["strn"] = mem["strn"] * torch.exp(-1.0 / mem["tau"].clamp_min(0.5))
        mem["valid"] = mem["valid"] & (mem["strn"] > self.cfg.prune_thr)
        B, F_ = subj.shape
        sp = subj_pos[None].expand(B, -1)
        hs = torch.gather(h.detach(), 1, sp.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        es = self.emb(subj).detach()
        key_new = F.normalize(self.wk(es), dim=-1)                # [B,F,d]
        old_key = F.normalize(self.wk(self.ent_emb(mem["subj"]).detach()), dim=-1)
        novelty = 1.0 - (key_new @ old_key.transpose(1, 2)).masked_fill(
            ~mem["valid"].unsqueeze(1), -2.0).amax(-1)
        score = torch.sigmoid(self.wscore(torch.cat([hs, novelty.unsqueeze(-1)], -1)).squeeze(-1))
        score = score.masked_fill(torch.arange(F_, device=subj.device)[None] >= n_facts[:, None], -1)
        order = torch.argsort(score, dim=1, descending=True)[:, : self.cfg.write_budget]
        val_new = self.wv(self.emb(obj)).detach()
        tau_new = F.softplus(self.wtau(es)).squeeze(-1)
        return self._insert(mem, key_new, val_new, subj, obj, tau_new, score, order, n_facts)

    def _insert(self, mem, key_new, val_new, subj, obj, tau_new, score, order, n_facts):
        B = key_new.shape[0]
        for j in range(order.shape[1]):
            idx = order[:, j]
            ar = torch.arange(B, device=key_new.device)
            ok = idx < n_facts
            k = key_new[ar, idx]
            cur_key = F.normalize(self.wk(self.ent_emb(mem["subj"]).detach()), dim=-1)
            sim = (cur_key * k.unsqueeze(1)).sum(-1).masked_fill(~mem["valid"], -1.0)
            best = sim.argmax(-1)
            best_sim = sim.gather(1, best.unsqueeze(-1)).squeeze(-1)
            same = mem["obj"].gather(1, best.unsqueeze(-1)).squeeze(-1) == obj[ar, idx]
            match = best_sim > 0.92
            cons = ok & match & same
            if cons.any():
                rr = ar[cons]
                sl = best[cons]
                mem["strn"][rr, sl] = torch.clamp(mem["strn"][rr, sl] + 0.5, max=1.0)
                mem["score"][rr, sl] = score[ar, idx][cons]
            newm = ok & (~match | (match & ~same))
            if newm.any():
                free = (~mem["valid"]).float().argmax(-1)
                has_free = (~mem["valid"]).any(-1)
                weakest = mem["strn"].masked_fill(~mem["valid"], 2.0).argmin(-1)
                slot = torch.where(has_free, free, weakest)
                rr = ar[newm]
                sl = slot[newm]
                mem["subj"][rr, sl] = subj[ar, idx][newm]
                mem["obj"][rr, sl] = obj[ar, idx][newm]
                mem["tau"][rr, sl] = tau_new[ar, idx][newm]
                mem["strn"][rr, sl] = score[ar, idx][newm]
                mem["score"][rr, sl] = score[ar, idx][newm]
                mem["valid"][rr, sl] = True
        return mem

    def logits(self, h):
        return h @ self.emb.weight.T
