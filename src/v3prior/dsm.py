"""对话版：中文词表 + 模型自己生成回复。

一"轮"的结构：
  [BOS] 用户词... [SEP] 助手词... [EOS]
助手段只能通过**记忆槽**拿到"宾语"，用户句子里不出现答案 —— 这是记忆起作用的证据。

词表刻意很小（58 个词），5 分钟 CPU 训练即可学到模板级对话。
"""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS, SEP, U, B = range(6)
TEMPLATE = ["记住", "喜欢", "好", "的", "和", "什么", "关系", "同", "阵营", "跨", "不", "知道"]
PEOPLE = ["小明", "小红", "小刚", "小李", "小张", "小王", "小刘", "小陈", "小杨", "小黄",
          "小周", "小吴", "小徐", "小孙", "小马", "小朱", "小胡", "小郭", "小何", "小高"]
OBJECTS = ["咖啡", "茶", "书", "笔", "苹果", "香蕉", "牛奶", "面包", "米饭", "面条",
           "电影", "音乐", "足球", "篮球", "猫", "狗", "花", "树", "车", "房子"]
WORDS = TEMPLATE + PEOPLE + OBJECTS
W2I = {w: i + 6 for i, w in enumerate(WORDS)}
I2W = {i + 6: w for i, w in enumerate(WORDS)}
VOCAB = 6 + len(WORDS)

U_MAX, B_MAX = 5, 5
SEQ = 1 + U_MAX + 1 + B_MAX + 1          # BOS 用户 SEP 助手 EOS = 13
TURNS = 3
S_SLOTS = 8

W_REMEMBER, W_LIKE, W_GOOD, W_DE, W_WHAT = (W2I["记住"], W2I["喜欢"], W2I["好"],
                                           W2I["的"], W2I["什么"])


@dataclass
class Cfg:
    seed: int = 7
    d: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_mlp: int = 512
    d_pi: int = 24
    batch: int = 64
    lr: float = 3e-3
    lr_head: float = 1e-2
    minutes: float = 5.0
    n_train: int = 12000
    n_val: int = 400
    log_every: int = 50
    device: str = "cpu"


def _turn(ids, seg, valid, pos, toks, sg):
    for t in toks:
        ids[pos] = t
        seg[pos] = sg
        valid[pos] = 1
        pos += 1
    return pos


def build(n, cfg, seed):
    rng = np.random.default_rng(seed)
    ids = np.zeros((n, TURNS, SEQ), np.int64)
    seg = np.zeros((n, TURNS, SEQ), np.int64)
    valid = np.zeros((n, TURNS, SEQ), np.int64)
    subj = np.zeros((n, TURNS), np.int64)
    obj = np.zeros((n, TURNS), np.int64)
    is_assert = np.zeros((n, TURNS), np.int64)
    ans = np.zeros((n, TURNS), np.int64)
    for k in range(n):
        p1 = int(rng.integers(len(PEOPLE)))
        o1 = int(rng.integers(len(OBJECTS)))
        f1 = (W2I[PEOPLE[p1]], W2I[OBJECTS[o1]])
        if rng.random() < 0.5:
            p2 = p1
            o2 = int(rng.integers(len(OBJECTS)))
            while o2 == o1:
                o2 = int(rng.integers(len(OBJECTS)))
        else:
            p2 = int(rng.integers(len(PEOPLE)))
            while p2 == p1:
                p2 = int(rng.integers(len(PEOPLE)))
            o2 = int(rng.integers(len(OBJECTS)))
        f2 = (W2I[PEOPLE[p2]], W2I[OBJECTS[o2]])
        q = p1 if rng.random() < 0.5 else p2
        q_ans = f1[1] if q == p1 else f2[1]
        turns = [
            ([W_REMEMBER, f1[0], W_LIKE, f1[1]], [W_GOOD, W_DE], f1, 0, 0),
            ([W_REMEMBER, f2[0], W_LIKE, f2[1]], [W_GOOD, W_DE], f2, 0, 0),
            ([W2I[PEOPLE[q]], W_LIKE, W_WHAT], [W2I[PEOPLE[q]], W_LIKE, q_ans], None, 1, q_ans),
        ]
        for t, (u_toks, b_toks, fact, qflag, a) in enumerate(turns):
            pos = 0
            ids[k, t, pos] = BOS; valid[k, t, pos] = 1; pos += 1
            pos = _turn(ids[k, t], seg[k, t], valid[k, t], pos, u_toks, 0)
            ids[k, t, pos] = SEP; valid[k, t, pos] = 1; pos += 1
            pos = _turn(ids[k, t], seg[k, t], valid[k, t], pos, b_toks, 1)
            ids[k, t, pos] = EOS; valid[k, t, pos] = 1; seg[k, t, pos] = 1
            is_assert[k, t] = 1 - qflag
            ans[k, t] = a
            if fact is not None:
                subj[k, t], obj[k, t] = fact
    return dict(ids=ids, seg=seg, valid=valid, subj=subj, obj=obj,
                is_assert=is_assert, ans=ans)


def to_torch(d, device="cpu"):
    return {k: torch.as_tensor(v, device=device) for k, v in d.items()}


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.hd = cfg.n_heads, cfg.d // cfg.n_heads
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d)
        self.out = nn.Linear(cfg.d, cfg.d)
        self.n1 = nn.LayerNorm(cfg.d)
        self.n2 = nn.LayerNorm(cfg.d)
        self.mlp = nn.Sequential(nn.Linear(cfg.d, cfg.d_mlp), nn.GELU(),
                                 nn.Linear(cfg.d_mlp, cfg.d))
        self.wg = nn.Linear(2 * cfg.d, cfg.d)

    def forward(self, x, mask, pi):
        B, T, d = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv
        att = q @ k.transpose(-2, -1) / math.sqrt(self.hd) + pi.unsqueeze(1)
        att = att.masked_fill(~mask.unsqueeze(1), -1e9)
        a = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.out(a)
        m = self.mlp(self.n2(x))
        g = torch.sigmoid(self.wg(torch.cat([x, m], -1)))
        return x + g * (m - x)


class DlgModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(VOCAB, cfg.d)
        self.pos = nn.Embedding(SEQ, cfg.d)
        self.uc = nn.Linear(cfg.d, cfg.d_pi)
        self.vc = nn.Linear(cfg.d, cfg.d_pi)
        self.uh = nn.Linear(cfg.d, cfg.d_pi)
        self.vh = nn.Linear(cfg.d, cfg.d_pi)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.wk = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wq = nn.Linear(cfg.d, cfg.d, bias=False)
        self.wv = nn.Linear(cfg.d, cfg.d, bias=False)
        self.beta = nn.Parameter(torch.tensor(2.0))
        self.alpha_s = nn.Parameter(torch.tensor(1.0))

    def init_mem(self, n, device):
        return dict(subj=torch.zeros(n, S_SLOTS, dtype=torch.long, device=device),
                    obj=torch.zeros(n, S_SLOTS, dtype=torch.long, device=device),
                    strn=torch.zeros(n, S_SLOTS, device=device),
                    valid=torch.zeros(n, S_SLOTS, dtype=torch.bool, device=device))

    def forward(self, ids, seg, valid, mem):
        B, T = ids.shape
        e = self.emb(ids)
        x = e + self.pos(torch.arange(T, device=ids.device))[None]
        mask = valid.bool()[:, None, :] & valid.bool()[:, :, None] & \
            torch.tril(torch.ones(T, T, dtype=torch.bool, device=ids.device))
        mask = mask | torch.eye(T, dtype=torch.bool, device=ids.device)
        pi = self.gamma * torch.tanh((self.uc(e) @ self.vc(e).transpose(1, 2)) / math.sqrt(self.cfg.d_pi))
        for blk in self.blocks:
            x = blk(x, mask, pi)
        # 读记忆：只在助手段
        key = F.normalize(self.emb(mem["subj"].clone()), dim=-1)
        val = self.wv(self.emb(mem["obj"].clone()))
        q = F.normalize(self.wq(x), dim=-1)
        sc = self.beta * (q @ key.transpose(1, 2)) + self.alpha_s * torch.log(mem["strn"].clamp_min(1e-4)).unsqueeze(1)
        sc = sc.masked_fill(~mem["valid"].unsqueeze(1), -1e9)
        alpha = sc.softmax(-1)
        r = (alpha.unsqueeze(-1) * val.unsqueeze(1)).sum(2)
        x = x + r * (seg == 1).float().unsqueeze(-1)
        return x, alpha

    def write(self, mem, subj, obj):
        mem = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in mem.items()}
        mem["strn"] = mem["strn"] * 0.8
        B = subj.shape[0]
        ar = torch.arange(B, device=subj.device)
        key_new = F.normalize(self.emb(subj), dim=-1)
        key_old = F.normalize(self.emb(mem["subj"]), dim=-1)
        sim = (key_new.unsqueeze(1) * key_old).sum(-1).masked_fill(~mem["valid"], -1.0)
        best = sim.argmax(-1)
        same = mem["obj"].gather(1, best.unsqueeze(-1)).squeeze(-1) == obj
        match = sim.gather(1, best.unsqueeze(-1)).squeeze(-1) > 0.92
        cons = match & same
        if cons.any():
            rr, sl = ar[cons], best[cons]
            mem["strn"][rr, sl] = torch.clamp(mem["strn"][rr, sl] + 0.6, max=1.0)
        new = ~match | (match & ~same)
        if new.any():
            free = (~mem["valid"]).float().argmax(-1)
            has = (~mem["valid"]).any(-1)
            weakest = mem["strn"].masked_fill(~mem["valid"], 2.0).argmin(-1)
            slot = torch.where(has, free, weakest)
            rr, sl = ar[new], slot[new]
            mem["subj"][rr, sl] = subj[new]
            mem["obj"][rr, sl] = obj[new]
            mem["strn"][rr, sl] = 1.0
            mem["valid"][rr, sl] = True
        return mem


def turn_loss(model, b, t):
    ids, seg, valid = b["ids"][:, t], b["seg"][:, t], b["valid"][:, t]
    return ids, seg, valid


def train(cfg, data, log=print):
    torch.manual_seed(cfg.seed)
    model = DlgModel(cfg)
    head, rest = [], []
    for n, p in model.named_parameters():
        (head if n.startswith(("uc", "vc", "uh", "vh")) else rest).append(p)
    decay = [p for p in rest if p.dim() > 1]
    nodecay = [p for p in rest if p.dim() <= 1]
    opt = torch.optim.AdamW([
        {"params": head, "lr": cfg.lr_head, "weight_decay": 0.0},
        {"params": decay, "weight_decay": 0.01},
        {"params": nodecay, "weight_decay": 0.0},
    ], lr=cfg.lr)
    N = data["ids"].shape[0]
    rng = np.random.default_rng(cfg.seed + 1)
    t0, step, hist = time.time(), 0, []
    while time.time() - t0 < cfg.minutes * 60:
        idx = torch.as_tensor(rng.integers(0, N, cfg.batch))
        b = {k: v[idx] for k, v in data.items()}
        mem = model.init_mem(cfg.batch, "cpu")
        loss = 0.0
        for t in range(TURNS):
            h, _ = model.forward(b["ids"][:, t], b["seg"][:, t], b["valid"][:, t], mem)
            logits = h @ model.emb.weight.T
            tgt = b["ids"][:, t, 1:]
            m = (b["seg"][:, t, 1:] == 1).float() * (b["valid"][:, t, 1:].float())
            # 只预测助手段（含 EOS）
            m = m * (b["valid"][:, t, :-1].float())
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), tgt.reshape(-1), reduction="none")
            loss = loss + (ce * m.reshape(-1)).sum() / m.sum().clamp_min(1)
            assert_t = b["is_assert"][:, t].bool()
            if assert_t.any():
                mem = model.write(mem, b["subj"][:, t][assert_t], b["obj"][:, t][assert_t])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % cfg.log_every == 0:
            hist.append((step, round(time.time() - t0, 1), float(loss)))
            log(f"step {step:4d} {time.time()-t0:5.0f}s loss {float(loss):.3f}")
    return model, hist, time.time() - t0


@torch.no_grad()
def reply(model, words, mem):
    toks = [BOS] + [W2I[w] for w in words] + [SEP]
    out = []
    for _ in range(6):
        T = len(toks)
        ids = torch.zeros(1, SEQ, dtype=torch.long)
        seg = torch.zeros(1, SEQ, dtype=torch.long)
        val = torch.zeros(1, SEQ, dtype=torch.long)
        ids[0, :T] = torch.tensor(toks)
        val[0, :T] = 1
        seg[0, len(words) + 2:] = 1
        h, alpha = model.forward(ids, seg, val, mem)
        logits = h[0, T - 1] @ model.emb.weight.T
        logits[[PAD, BOS, SEP, U, B]] = -1e9
        nxt = int(logits.argmax())
        if nxt == EOS:
            break
        out.append(I2W[nxt])
        toks.append(nxt)
    return out
