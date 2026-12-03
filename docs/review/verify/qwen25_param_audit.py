"""Qwen2.5-7B 参数与算力复核（对应 docs/review/01-复盘-类纠缠关联基底.md §7、§8）。

运行：python qwen25_param_audit.py
"""
import numpy as np

d, dff, L, V = 3584, 18944, 28, 152064
kv_heads, head_dim = 4, 128
d_kv = kv_heads * head_dim                     # 512

attn = d * d + 2 * d * d_kv + d * d            # q, k, v, o（GQA）
ffn = 3 * d * dff
emb = V * d
total = L * (attn + ffn) + 2 * emb             # embedding 与 lm_head 不绑权

print("Qwen2.5-7B 参数复核")
print(f"  每层注意力   {attn:.4e}   合计 {L*attn:.4e}  ({100*L*attn/total:.1f}%)")
print(f"  每层前馈     {ffn:.4e}   合计 {L*ffn:.4e}  ({100*L*ffn/total:.1f}%)")
print(f"  嵌入+输出头  {2*emb:.4e}                ({100*2*emb/total:.1f}%)")
print(f"  总计         {total:.4e}  ({total/1e9:.2f}B)")
print(f"  文档的 4d^2*L = {4*d*d*L:.4e}；文档写的 3.6e8 实际等于 d^2*L = {d*d*L:.4e}")
print()

rho, k = 8, 10
for n in (2048, 32768, 131072):
    a = 2 * n * L * d
    print(f"n={n:6d}  decode 注意力 MAC/token = {a:.4e}")
n = 2048
flow = rho * n * k * d
print(f"\n流传播 n={n},k={k},rho={rho}: {flow:.4e} MAC/token")
print(f"  flow/attn(全部 {L} 层) = {flow/(2*n*L*d):.2f}  （复数 x2 = {2*flow/(2*n*L*d):.2f}）")
print(f"  文档口径 rho*k/n = {rho*k/n:.4f}")
print(f"  正确口径 rho*k/(2L) = {rho*k/(2*L):.3f}")

tot_attn = 3*d*dff*L + 2*n*L*d + V*d
tot_flow = 3*d*dff*L + flow + V*d
print(f"\n每 token 全模型 MAC：attention {tot_attn:.3e}  flow {tot_flow:.3e}  "
      f"(+{100*(tot_flow/tot_attn-1):.1f}%)")
print(f"  复数化 +{100*((3*d*dff*L + 2*flow + V*d)/tot_attn-1):.1f}%")

n2, d2 = 100000, 256
f2 = rho * n2 * k * d2
print(f"\n按 §6.3 基底规模 n=1e5,d=256: {f2:.4e} MAC/token = {2*f2/1e9:.2f} GFLOP/token")
print(f"  状态 fp16 {n2*d2*2/1e6:.1f} MB + 边 {n2*k*2*2/1e6:.1f} MB = "
      f"{(n2*d2*2+n2*k*2*2)/1e6:.1f} MB")
kv_per_tok = 2 * d_kv * 2 * L
print(f"  KV {kv_per_tok} B/token -> 55MB 约等于 {55e6/kv_per_tok:.0f} token；"
      f"128K 上下文 KV = {128000*kv_per_tok/1e9:.1f} GB")
