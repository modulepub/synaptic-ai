"""多轮会话数据：每篇 = 3 轮，轮内事实 + 查询，查询只能靠更早轮次的记忆回答。

隔离方式：同一轮里查询段与事实段用块对角注意力（互相看不见），
查询只能从"上一轮结束时的记忆槽"读答案 —— 这正是要检验的机制。

另外刻意制造**同主语多宾语**的冲突：同一主语在不同轮被写入不同宾语，
查询的真值是**最近一次**的宾语。要答对，读出必须让强度（越新越强）真正参与竞争。
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

# ---- 词表 ----
PAD, BOS, EOS, SEP, Q, NOT, DOT = range(7)
ENT0 = 7
N_ENT = 120
FILL0 = ENT0 + N_ENT          # 127
N_FILL = 8
VOCAB = FILL0 + N_FILL        # 135

SPECIAL_NAMES = ["<pad>", "<bos>", "<eos>", "<sep>", "<q>", "<not>", "."]
FILL_NAMES = ["the", "a", "today", "report", "data", "study", "team", "note"]

# 结构常量
TURNS = 3
FACTS = 4          # 每轮最多 4 条事实
QUERIES = 2        # 每轮最多 2 条查询
STMT = 3           # s o .
QLEN = 4           # Q s o EOS
SEQ = 1 + FACTS * STMT + 1 + QUERIES * QLEN    # 22


def ent_name(i: int) -> str:
    return f"e{i:03d}"


def id_to_str(t: int) -> str:
    if t < ENT0:
        return SPECIAL_NAMES[t]
    if t < FILL0:
        return ent_name(t - ENT0)
    return FILL_NAMES[t - FILL0]


def faction(i: int) -> int:
    return 0 if i < 40 else 1


@dataclass
class Session:
    ids: np.ndarray        # [N, TURNS, SEQ]
    seg: np.ndarray        # [N, TURNS, SEQ]  0=事实段 1=查询段
    valid: np.ndarray      # [N, TURNS, SEQ]
    fact_subj: np.ndarray  # [N, TURNS, FACTS] token id（PAD 表示无）
    fact_obj: np.ndarray
    n_facts: np.ndarray    # [N, TURNS]
    q_subj: np.ndarray     # [N, TURNS, QUERIES]
    q_ans: np.ndarray
    n_q: np.ndarray        # [N, TURNS]
    rel_i: np.ndarray      # [N, TURNS, 2] 位置
    rel_j: np.ndarray
    rel_y: np.ndarray
    rel_valid: np.ndarray

    def to_npz(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @property
    def tokens(self) -> int:
        return int(self.valid.sum())


def _session(rng, cfg):
    ids = np.zeros((TURNS, SEQ), np.int64)
    seg = np.zeros((TURNS, SEQ), np.int64)
    valid = np.zeros((TURNS, SEQ), np.int64)
    fsub = np.zeros((TURNS, FACTS), np.int64)
    fobj = np.zeros((TURNS, FACTS), np.int64)
    nf = np.zeros(TURNS, np.int64)
    qs = np.zeros((TURNS, QUERIES), np.int64)
    qa = np.zeros((TURNS, QUERIES), np.int64)
    nq = np.zeros(TURNS, np.int64)
    ri = np.zeros((TURNS, 2), np.int64)
    rj = np.zeros((TURNS, 2), np.int64)
    ry = np.zeros((TURNS, 2), np.int64)
    rv = np.zeros((TURNS, 2), np.int64)

    latest = {}          # subject token id -> latest object token id
    seen_subjects = []

    for t in range(TURNS):
        prev = dict(latest)          # 进入本轮前的记忆快照：查询只能问它
        k = 1 if t == 0 else int(rng.integers(1, FACTS + 1))     # 首轮 1 条，其余 1–4 条
        k = max(k, 2) if t > 0 else k
        ids[t, 0] = BOS
        valid[t, 0] = 1
        pos = 1
        nk = 0
        for f in range(k):
            if nk < 2 and rng.random() < 0.5:
                s = int(rng.integers(0, cfg.n_ent_k))
                o = int(rng.integers(0, cfg.n_ent_k))
                while o == s:
                    o = int(rng.integers(0, cfg.n_ent_k))
                y = 1 if faction(s) == faction(o) else 0
                if rng.random() < cfg.label_noise:
                    y = 1 - y
                ri[t, nk] = pos
                rj[t, nk] = pos + 1
                ry[t, nk] = y
                rv[t, nk] = 1
                nk += 1
            else:
                s = cfg.n_ent_k + int(rng.integers(cfg.n_ent_m))
                o = cfg.n_ent_k + int(rng.integers(cfg.n_ent_m))
                while o == s:
                    o = cfg.n_ent_k + int(rng.integers(cfg.n_ent_m))
            s_tok, o_tok = ENT0 + s, ENT0 + o
            ids[t, pos:pos + STMT] = [s_tok, o_tok, DOT]
            valid[t, pos:pos + STMT] = 1
            seg[t, pos:pos + STMT] = 0
            fsub[t, f] = s_tok
            fobj[t, f] = o_tok
            latest[s_tok] = o_tok
            seen_subjects.append(s_tok)
            pos += STMT
        nf[t] = k
        ids[t, pos] = SEP
        valid[t, pos] = 1
        pos += 1
        # 查询：只问更早轮次的主语，且本轮没有重新写过（否则同轮事实被掩码挡住，不可答）
        cur = set(int(x) for f in range(k) for x in (fsub[t, f],))
        cand = [s for s in prev if s not in cur]
        nq_t = 0
        if t > 0 and cand:
            m = min(QUERIES, len(cand))
            pick = rng.choice(len(cand), size=m, replace=False)
            for j in pick[:QUERIES]:
                s_tok = cand[int(j)]
                o_tok = latest[s_tok]
                ids[t, pos:pos + QLEN] = [Q, s_tok, o_tok, EOS]
                valid[t, pos:pos + QLEN] = 1
                seg[t, pos:pos + QLEN] = 1
                qs[t, nq_t] = s_tok
                qa[t, nq_t] = o_tok
                nq_t += 1
                pos += QLEN
        nq[t] = nq_t
    return ids, seg, valid, fsub, fobj, nf, qs, qa, nq, ri, rj, ry, rv


def build(n: int, cfg, seed: int) -> Session:
    rng = np.random.default_rng(seed)
    out = [_session(rng, cfg) for _ in range(n)]
    def stack(idx):
        return np.stack([o[idx] for o in out])
    return Session(*(stack(i) for i in range(13)))


def digest(sp: Session) -> str:
    h = hashlib.sha256()
    for name in sp.__dataclass_fields__:
        h.update(name.encode())
        h.update(np.ascontiguousarray(getattr(sp, name)).tobytes())
    return h.hexdigest()


def sample_jsonl(sp: Session, path: str, n: int = 3):
    with open(path, "w", encoding="utf-8") as f:
        for k in range(min(n, len(sp.ids))):
            turns = []
            for t in range(TURNS):
                L = int(sp.valid[k, t].sum())
                turns.append({
                    "A": [id_to_str(int(x)) for x in sp.ids[k, t, :L] if True],
                    "ans": [id_to_str(int(x)) for x in sp.q_ans[k, t, :sp.n_q[k, t]]],
                })
            f.write(json.dumps(turns, ensure_ascii=False) + "\n")
