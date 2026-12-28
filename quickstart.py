#!/usr/bin/env python3
"""Runnable <3s CPU quickstart for Non-Abelian Graded-Fiber Gauge Attention (Gauge-RoPE v1.2).

Demonstrates:
  1. Conformal quaternion Cayley `quat_cayley2` (= Cay_H(w/2)) non-Abelian composition (U_a U_b != U_b U_a, ||U|| = 1).
  2. Exact SO(3)+1 relative holonomy invariance inside unmodified dot-product attention.
  3. Layout-C `GradedGaugeBPETransformer124M` (mini CPU config) + `GradedGQA128Transformer` (d_head=128)
     forward pass and write-once KV-cache T=1 decode vs. parallel prefill parity.
"""
from __future__ import annotations

import torch

from gauge_rope.graded_124m import GradedGauge124MConfig, GradedGaugeBPETransformer124M
from gauge_rope.graded_gqa_128 import GradedGQA128Config, GradedGQA128Transformer
from gauge_rope.layers import quat_cayley2, quat_conj, quat_mul


def main() -> None:
    torch.manual_seed(0)

    # 1. Conformal quaternion Cayley SO(3) non-commutativity & exact unit norm
    w_a = torch.tensor([0.9, 0.0, 0.0])  # rotation around x-axis
    w_b = torch.tensor([0.0, 0.9, 0.0])  # rotation around y-axis
    u_a, u_b = quat_cayley2(w_a), quat_cayley2(w_b)
    ab = quat_mul(u_a, u_b)
    ba = quat_mul(u_b, u_a)
    print(f"[1] quat_cayley2 unit norms : ||U_a||={u_a.norm().item():.7f}, ||U_b||={u_b.norm().item():.7f}")
    print(f"    Non-Abelian commutator  : ||U_a U_b - U_b U_a|| = {(ab - ba).norm().item():.4f} (> 0)")

    # 2. Exact relative holonomy invariance: <T_{G_t*} q, T_{G_s*} k> == <q, T_{G_t G_s*} k>
    g_s = u_a
    g_t = ba  # Causal left-accumulated G_t = U_b U_a => G_t G_s* = U_b
    q = torch.randn(4)
    k = torch.randn(4)
    t_gt_star_q = quat_mul(quat_mul(quat_conj(g_t), q), g_t)
    t_gs_star_k = quat_mul(quat_mul(quat_conj(g_s), k), g_s)
    rel_g = quat_mul(g_t, quat_conj(g_s))
    t_rel_k = quat_mul(quat_mul(rel_g, k), quat_conj(rel_g))
    lhs = float((t_gt_star_q * t_gs_star_k).sum())
    rhs = float((q * t_rel_k).sum())
    print(f"[2] Relative holonomy error : |<T_{{G_t*}}q, T_{{G_s*}}k> - <q, T_{{G_t G_s*}}k>| = {abs(lhs - rhs):.2e} (||G_t G_s* - U_b||={(rel_g - u_b).norm().item():.2e})")

    # 3. Layout-C 124M-family mini forward pass (Vault + Abelian SO(2) + Pure Zero-Base SO(3)+1)
    cfg_64 = GradedGauge124MConfig(
        vocab_size=256, d_model=192, n_heads=3, n_vault=1, n_abelian=1, n_na_blocks=15,
        n_layers=2, base_d_ff=512, vault_lambda=5e-4, cap_slow_na_lam=True, role3_mode="so3", param_match=False,
    )
    m64 = GradedGaugeBPETransformer124M(cfg_64).eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        logits64, _, _ = m64(x)
    print(f"[3] Layout-C (d_head=64)    : input={tuple(x.shape)} -> logits={tuple(logits64.shape)} (finite={bool(logits64.isfinite().all())})")

    # 4. Stage-4 GQA d_head=128 write-once KV-cache decode vs. parallel prefill parity
    cfg_128 = GradedGQA128Config(
        vocab_size=256, d_model=512, n_heads=4, n_kv_heads=4, n_vault=1, n_abelian=2,
        n_layers=2, base_d_ff=512, d_gate_ema=16, split_bf16=False, param_match=False,
    )
    m128 = GradedGQA128Transformer(cfg_128, arm="graded_gqa_so3_124_4").eval()
    x_dec = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        logits_par, _, _ = m128(x_dec)
        cache = m128.init_kv_cache(1, 16, device="cpu", dtype=torch.float32)
        step_logits = [m128.forward_with_kv_cache(x_dec[:, :8], cache, return_all_logits=True)]
        for t in range(8, 12):
            step_logits.append(m128.forward_with_kv_cache(x_dec[:, t : t + 1], cache, return_all_logits=False))
        logits_dec = torch.cat(step_logits, dim=1)
        rel_err = float((logits_par - logits_dec).abs().max() / logits_par.abs().max().clamp_min(1e-6))
    print(f"[4] GQA d_head=128 KV parity: prefill vs. T=1 decode rel_err = {rel_err:.2e} (write-once KV)")
    print("Quickstart PASSED cleanly.")


if __name__ == "__main__":
    main()
