"""配置：所有影响结果的量集中在此。"""

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # 数据
    seed: int = 20261203
    n_ent_k: int = 80
    n_ent_m: int = 40
    label_noise: float = 0.10
    n_train: int = 20000
    n_val: int = 800
    n_test: int = 800
    # 模型
    d: int = 160
    n_heads: int = 4
    n_layers: int = 2
    d_mlp: int = 640
    d_pi: int = 32
    # 记忆
    write_budget: int = 4
    prune_thr: float = 0.05
    sp_target: float = 3.0
    # 训练
    batch: int = 64
    lr: float = 1.2e-3
    lr_head: float = 1e-2
    weight_decay: float = 0.01
    lam_rel: float = 0.5
    lam_sp: float = 0.01
    lam_wr: float = 0.10
    w_lm_q: float = 3.0
    minutes: float = 20.0
    log_every: int = 25
    device: str = "cpu"

    def to_dict(self):
        return asdict(self)
