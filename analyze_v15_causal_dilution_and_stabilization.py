#!/usr/bin/env python3
"""v1.5 Causal Attention-Dilution, Same-Network Value-Only Ablation, Full Repeat Coverage,
and Zero-Training L=16-Prototype Drift Stabilization Suite (`V15-M1` & `V15-M2`, $0 CPU).

Implements every pre-registered intervention in `PREREG_V15_DILUTION_AND_GEOMETRY_CLOSURE.md`:
  1. `V15-M1a`: Exact logit-shift START-mass manipulation `Delta z = logit(b) - logit(a)`
     preserving every per-example non-START relative attention weight identically:
     - Long-horizon restoration (`L = 192..4096`, `n = 256` even at `L = 4096` -> 768 total words!)
       crossed across `{live, exact_sub_aligned}` x `{selected_head_final_t, both_so3_final_t, both_so3_all_t}`,
       plus a matched random non-START token control (`rand_nonstart_final_t`).
     - Short-horizon suppression (`L = 16, 48, 96`) down to observed long-context dilution levels
       `b in {0.44, 0.23, 0.13, 0.067, 0.036}` (`selected_head_final_t` and `both_so3_final_t`).
     - Paired per-example contingency counts (`both_right`, `rescued`, `broken`, `both_wrong`)
       and paired true-label logit-margin shifts.
  2. `V15-M1b`: Same-network Value-transport-only ablation inside trained `Gauge-RoPE` holding
     exact Layer-0 attention weights `alpha_{t,s}` and all weights bitwise frozen (`L = 16..192`).
  3. `V15-M2a`: Full constant-generator repeat coverage at `L = 2040` and `L = 4080`
     (ALL 3 order-3 moves -> 180 cases/seed; ALL 2 order-5 moves -> 120 cases/seed),
     plus exact paired `probe_right_and_clf_wrong` counts on `repeat_order3` `L=192` and
     per-seed diffusive log-log power-law exponents.
  4. `V15-M2b`: Zero-training adaptive drift stabilization — periodic geodesic snapping onto the
     60 `L=16`-calibrated Karcher prototypes every `K_snap = 32` moves (coprime to 3 and 5!)
     crossed with `START`-mass restoration across `random` (`L = 192..4096`) and structured
     adversarial repeats (`repeat_order3`, `repeat_order5`, `alt_inverse_g4g5` through `L = 4080/4096`).

All probes, prototypes, target `b = mean(a_{L=16})`, and block selections are calibrated
STRICTLY on `L = 16` (zero OOD data leakage).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from analyze_v13_a5_icosahedral_autopsy import (
    _build_all_faithful_a5_representations,
    _geodesic_angle_deg,
    _quat_to_rotmat,
    _shortest_a5_words,
)
from analyze_v14_causal_readout_and_drift import (
    _batch_size_for_length,
    calibrate_on_l16_only,
    make_structured_a5_batch,
    rotmat_to_quat,
    train_deterministic_v13_model,
)
from gauge_rope import (
    A5_ORDER,
    GaugeCausalTransformer,
    apply_rotary,
    flash_spiral_sdpa,
    generate_a5_batch,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_conj,
    quat_mul,
)

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"


# ---------------------------------------------------------------------------
# 1. Exact O(T)-Memory / Chunked Causal Attention with Logit-Shift & Value-Ablation Hooks
# ---------------------------------------------------------------------------


def _logit(p: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    pc = p.clamp(min=eps, max=1.0 - eps)
    return torch.log(pc) - torch.log(1.0 - pc)


@torch.no_grad()
def periodic_proto_snap_scan(
    u_na0: torch.Tensor,
    proto_quats: Dict[Tuple[int, int], torch.Tensor],
    snap_every: int = 32,
) -> torch.Tensor:
    """Compute causal left-product `G_t = U_t ... U_0` with zero-training periodic geodesic snapping.

    Every `snap_every` steps (`t = snap_every, 2*snap_every, ...`, strictly after START `t=0`),
    for each aligned block `(h, b)` in `proto_quats`:
      - Compute live relative holonomy `G_rel = G_t * G_0^*` (unit quaternion in SU(2)).
      - Find nearest among the 60 `L=16`-calibrated Karcher prototype quaternions `P_0..P_59`
        via `argmax_g |<G_rel, P_g>|` (exact geodesic nearest neighbor in SO(3), since
        `d_SO3(R(q1), R(q2)) = 2 * arccos(|<q1, q2>|)`!).
      - Snap `G_rel -> sign(<G_rel, P_{g*}>) * P_{g*}` and set `G_t = G_rel_snapped * G_0`.
    All non-aligned blocks run exact unmodified `parallel_quat_scan`.
    """
    g_l0 = parallel_quat_scan(u_na0).clone()  # (B, H_na, T, B4, 4)
    if not proto_quats or snap_every <= 0:
        return g_l0

    B, H_na, T, B4, _ = u_na0.shape
    if T <= snap_every:
        return g_l0

    for (h_i, b_i), p_q in proto_quats.items():
        # p_q: (60, 4) float32 unit quaternions
        p_q = p_q.to(device=u_na0.device, dtype=torch.float32)
        u_blk = u_na0[:, h_i, :, b_i, :]  # (B, T, 4)
        g0 = u_blk[:, 0, :]  # (B, 4)
        g0_inv = quat_conj(g0)  # (B, 4)

        out_g = torch.empty_like(u_blk)
        out_g[:, 0, :] = g0
        g_cur = g0

        # Chunk by `snap_every` so intra-chunk scan uses vectorized parallel_quat_scan!
        t_start = 1
        while t_start < T:
            t_end = min(T, t_start + snap_every)
            # Scan chunk locally starting from identity, then right-multiply by g_cur
            chunk_u = u_blk[:, t_start:t_end, :]  # (B, Lc, 4)
            # In layers.py, parallel_quat_scan scans along dim=2 of (B, H, T, B4, 4).
            chunk_scan = parallel_quat_scan(chunk_u.unsqueeze(1).unsqueeze(3))[:, 0, :, 0, :]  # (B, Lc, 4)
            chunk_g = quat_mul(chunk_scan, g_cur.unsqueeze(1))  # (B, Lc, 4)
            out_g[:, t_start:t_end, :] = chunk_g
            g_cur = chunk_g[:, -1, :]

            # Strictly causal periodic snap at every exact multiple `t = k * snap_every` (prefix-invariant!)
            if (t_end - 1) % snap_every == 0:
                g_rel = quat_mul(g_cur, g0_inv)  # (B, 4)
                dots = torch.matmul(g_rel, p_q.T)  # (B, 60)
                abs_dots = dots.abs()
                best_idx = abs_dots.argmax(dim=-1)  # (B,)
                best_dot = dots.gather(1, best_idx.unsqueeze(1))  # (B, 1)
                sgn = torch.where(best_dot >= 0.0, torch.ones_like(best_dot), -torch.ones_like(best_dot))
                g_rel_snap = sgn * p_q[best_idx]  # (B, 4)
                g_cur = quat_mul(g_rel_snap, g0)
                out_g[:, t_end - 1, :] = g_cur

            t_start = t_end

        g_l0[:, h_i, :, b_i, :] = out_g

    return g_l0


@torch.no_grad()
def _head_causal_attn_with_anchor_shift(
    q_h: torch.Tensor,          # (B, T, Dh)
    k_h: torch.Tensor,          # (B, T, Dh)
    v_h: torch.Tensor,          # (B, T, Dh)
    clk_h: torch.Tensor,        # (B, T)
    lam_h: float,
    anchor_mode: str,           # "none" | "start_final_t" | "start_all_t" | "rand_nonstart_final_t" | "rand_nonstart_all_t"
    target_mass: Optional[float],
    rand_anchor_idx: Optional[torch.Tensor] = None,  # (B,) int in [1, T-1] for final_t or None
    chunk_q: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact causal attention for a single head with optional exact logit-shift intervention.

    For target anchor position `s*` at query `t` with observed attention mass `a = p_{t,s*}` and
    desired mass `b = target_mass`, adds `Delta z = logit(b) - logit(a)` ONLY to logit `z_{t,s*}`,
    setting `p'_{t,s*} = b` while preserving every non-anchor relative attention ratio identically!

    Returns:
        out_h: `(B, T, Dh)` attention output (before output un-rotation).
        obs_start_last: `(B,)` observed unmodified START mass at `t = T-1`.
        eff_anchor_last: `(B,)` effective anchor mass at `t = T-1` after intervention.
    """
    B, T, Dh = q_h.shape
    scale = 1.0 / math.sqrt(Dh)

    # Fast exact path when intervening ONLY at final query `t = T-1` (or no intervention):
    # Run standard `flash_spiral_sdpa` for all T positions, then overwrite `t = T-1` via exact O(T) softmax!
    if anchor_mode in ("none", "start_final_t", "rand_nonstart_final_t"):
        out_h = flash_spiral_sdpa(
            q_h.unsqueeze(1),
            k_h.unsqueeze(1),
            v_h.unsqueeze(1),
            clk_h.unsqueeze(1),
            torch.tensor([lam_h], device=q_h.device, dtype=torch.float32),
        )[:, 0]  # (B, T, Dh)

        # Exact O(T) final-query logits & probabilities
        scores_last = torch.matmul(q_h[:, -1:, :], k_h.transpose(-1, -2)).squeeze(1) * scale  # (B, T)
        scores_last = scores_last - lam_h * (clk_h[:, -1:] - clk_h)
        w_last = torch.softmax(scores_last, dim=-1)  # (B, T)
        obs_start_last = w_last[:, 0]

        if anchor_mode == "none" or target_mass is None:
            return out_h, obs_start_last, obs_start_last

        b_t = torch.full((B,), float(target_mass), device=q_h.device, dtype=torch.float32)
        scores_mod = scores_last.clone()
        if anchor_mode == "start_final_t":
            a_t = w_last[:, 0]
            dz = _logit(b_t) - _logit(a_t)
            scores_mod[:, 0] = scores_mod[:, 0] + dz
            w_mod = torch.softmax(scores_mod, dim=-1)
            eff_anchor_last = w_mod[:, 0]
        else:
            assert rand_anchor_idx is not None
            b_idx = torch.arange(B, device=q_h.device)
            a_t = w_last[b_idx, rand_anchor_idx]
            dz = _logit(b_t) - _logit(a_t)
            scores_mod[b_idx, rand_anchor_idx] = scores_mod[b_idx, rand_anchor_idx] + dz
            w_mod = torch.softmax(scores_mod, dim=-1)
            eff_anchor_last = w_mod[b_idx, rand_anchor_idx]

        out_h = out_h.clone()
        out_h[:, -1, :] = torch.matmul(w_mod.unsqueeze(1), v_h).squeeze(1)
        return out_h, obs_start_last, eff_anchor_last

    # Full `all_t` exact chunked causal attention (`t = 1..T-1` shifted; `t = 0` untouched since mass=1.0)
    assert anchor_mode in ("start_all_t", "rand_nonstart_all_t")
    assert target_mass is not None
    out_h = torch.empty_like(v_h)
    obs_start_last = torch.empty((B,), device=q_h.device, dtype=torch.float32)
    eff_anchor_last = torch.empty((B,), device=q_h.device, dtype=torch.float32)

    # Pre-generate deterministic non-START anchor per query position `t >= 1` if needed
    if anchor_mode == "rand_nonstart_all_t":
        # Deterministic per-(batch, t) non-START position in [1, t]
        # At t=1 only s=1 exists; for t>=2 pick pseudo-random s in [1, t]
        t_pos = torch.arange(T, device=q_h.device)
        # hash(b, t) % t + 1 for t >= 1
        b_grid = torch.arange(B, device=q_h.device).unsqueeze(1)
        t_safe = t_pos.clamp(min=1).unsqueeze(0)
        s_rand_all = ((b_grid * 131 + t_pos.unsqueeze(0) * 997 + 17) % t_safe) + 1  # (B, T) in [1, t]
        s_rand_all[:, 0] = 0
        if rand_anchor_idx is not None:
            s_rand_all[:, -1] = rand_anchor_idx

    for q0 in range(0, T, chunk_q):
        q1 = min(T, q0 + chunk_q)
        Lc = q1 - q0
        q_c = q_h[:, q0:q1, :]  # (B, Lc, Dh)
        k_c = k_h[:, :q1, :]    # (B, q1, Dh)
        v_c = v_h[:, :q1, :]    # (B, q1, Dh)

        scores = torch.matmul(q_c, k_c.transpose(-1, -2)) * scale  # (B, Lc, q1)
        scores = scores - lam_h * (clk_h[:, q0:q1].unsqueeze(-1) - clk_h[:, :q1].unsqueeze(1))

        # Causal mask: key index j > query index (q0 + i) -> -inf
        q_idx = torch.arange(q0, q1, device=q_h.device).unsqueeze(1)
        k_idx = torch.arange(0, q1, device=q_h.device).unsqueeze(0)
        scores = scores.masked_fill(k_idx > q_idx, float("-inf"))

        w = torch.softmax(scores, dim=-1)  # (B, Lc, q1)
        if q1 == T:
            obs_start_last = w[:, -1, 0].clone()

        # Apply exact logit shift on queries t >= 1 (t == 0 has only 1 causal key, mass == 1.0)
        t_start_local = 1 if q0 == 0 else 0
        if t_start_local < Lc:
            w_sub = w[:, t_start_local:, :]
            sc_sub = scores[:, t_start_local:, :].clone()
            b_t = torch.full(w_sub.shape[:2], float(target_mass), device=q_h.device, dtype=torch.float32)
            if anchor_mode == "start_all_t":
                a_t = w_sub[:, :, 0]
                dz = _logit(b_t) - _logit(a_t)
                sc_sub[:, :, 0] = sc_sub[:, :, 0] + dz
            else:
                # Gather anchor index per (B, L_sub)
                s_idx = s_rand_all[:, q0 + t_start_local : q1]  # (B, L_sub)
                a_t = w_sub.gather(2, s_idx.unsqueeze(-1)).squeeze(-1)
                dz = _logit(b_t) - _logit(a_t)
                # Scatter-add dz at s_idx
                sc_sub.scatter_add_(2, s_idx.unsqueeze(-1), dz.unsqueeze(-1))

            w_mod_sub = torch.softmax(sc_sub, dim=-1)
            w = torch.cat([w[:, :t_start_local, :], w_mod_sub], dim=1) if t_start_local > 0 else w_mod_sub

        if q1 == T:
            if anchor_mode == "start_all_t":
                eff_anchor_last = w[:, -1, 0].clone()
            else:
                b_idx = torch.arange(B, device=q_h.device)
                eff_anchor_last = w[b_idx, -1, s_rand_all[:, -1]].clone()

        out_h[:, q0:q1, :] = torch.matmul(w, v_c)

    return out_h, obs_start_last, eff_anchor_last


@torch.no_grad()
def _last_layer_final_token_block(blk: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exact O(T) final-token forward for the last `graded_mode == 'head'` block (`x[:, -1, :]` only).

    Mathematically identical to `blk(x)[0][:, -1, :]` (`< 1e-5`), avoiding the thrown-away O(T^2)
    Layer-1 causal attention matrix over `t = 0 .. T-2`.
    """
    B, T, _ = x.shape
    attn = blk.attn
    assert attn.graded_mode == "head"
    H, Dh, B4 = attn.n_heads, attn.d_head, attn.n_blocks
    H_ab, H_na = attn.n_ab_heads, attn.n_na_heads
    scale = 1.0 / math.sqrt(Dh)

    xn = blk.norm1(x)
    qkv = attn.qkv(xn).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    g_ema = attn.ema_gate(xn)
    fog_clock = torch.cumsum(g_ema, dim=-1)
    lambdas = attn.get_lambdas()
    assert lambdas is not None

    # Role 1: Abelian SO(2) heads — final query t = T - 1 only!
    clk_ab = fog_clock[:, :H_ab]
    ang_ab = clk_ab.unsqueeze(-1) * attn.inv_freq.view(1, 1, 1, -1)
    cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
    q_ab_last = apply_rotary(q[:, :H_ab, -1:, :], cos_ab[:, :, -1:, :], sin_ab[:, :, -1:, :])
    k_ab = apply_rotary(k[:, :H_ab], cos_ab, sin_ab)
    v_ab = apply_rotary(v[:, :H_ab], cos_ab, -sin_ab)
    sc_ab = torch.matmul(q_ab_last, k_ab.transpose(-1, -2)).squeeze(2) * scale  # (B, H_ab, T)
    sc_ab = sc_ab - lambdas[:H_ab].view(1, H_ab, 1) * (clk_ab[:, :, -1:] - clk_ab)
    raw_ab_last = torch.matmul(torch.softmax(sc_ab, dim=-1).unsqueeze(2), v_ab)  # (B, H_ab, 1, Dh)
    out_ab_last = apply_rotary(raw_ab_last, cos_ab[:, :, -1:, :], sin_ab[:, :, -1:, :]).squeeze(2)  # (B, H_ab, Dh)

    # Role 2: Non-Abelian SO(3)+1 heads — final query t = T - 1 only!
    eps_na = torch.sigmoid(attn.eps_logit).view(1, H_na, 1)
    g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
    a_na = attn.omega_proj(xn).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
    omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
    g_l = parallel_quat_scan(quat_cayley2(omega_na))
    g_l_inv = quat_conj(g_l)

    q_na_last = quat_act_so3(
        g_l_inv[:, :, -1:, :, :], q[:, H_ab:, -1:, :].reshape(B, H_na, 1, B4, 4)
    ).reshape(B, H_na, 1, Dh)
    k_na = quat_act_so3(g_l_inv, k[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    use_v_rot = not bool(getattr(attn, "_use_so3_qk_only", False))
    if use_v_rot:
        v_na = quat_act_so3(g_l_inv, v[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    else:
        v_na = v[:, H_ab:]

    clk_na = fog_clock[:, H_ab:]
    sc_na = torch.matmul(q_na_last, k_na.transpose(-1, -2)).squeeze(2) * scale  # (B, H_na, T)
    sc_na = sc_na - lambdas[H_ab:].view(1, H_na, 1) * (clk_na[:, :, -1:] - clk_na)
    raw_na_last = torch.matmul(torch.softmax(sc_na, dim=-1).unsqueeze(2), v_na)  # (B, H_na, 1, Dh)
    if use_v_rot:
        out_na_last = quat_act_so3(
            g_l[:, :, -1:, :, :], raw_na_last.reshape(B, H_na, 1, B4, 4)
        ).reshape(B, H_na, Dh)
    else:
        out_na_last = raw_na_last.squeeze(2)

    attn_last = torch.cat([out_ab_last, out_na_last], dim=1).reshape(B, attn.d_model)
    x_last = x[:, -1, :] + attn.o_proj(attn_last)
    x_last = x_last + blk.mlp(blk.norm2(x_last))
    return x_last


@torch.no_grad()
def forward_v15_surgical(
    model: GaugeCausalTransformer,
    idx: torch.Tensor,
    override_u_tables: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    proto_snap_quats: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    snap_every: int = 32,
    # START-mass / anchor intervention on Layer-0 SO(3) heads:
    anchor_mode: str = "none",  # "none" | "start_final_t" | "start_all_t" | "rand_nonstart_final_t" | "rand_nonstart_all_t"
    target_mass_by_head: Optional[Dict[int, float]] = None,  # keys in {0, 1} (Layer-0 SO(3) head index)
    rand_anchor_idx: Optional[torch.Tensor] = None,          # (B,) int in [1, T-1]
    # Same-network Value-transport-only ablation (holds exact Layer-0 attention weights frozen!):
    disable_v_transport_heads: Sequence[int] = (),           # subset of {0, 1}
    # Optional Q/K rotation disable (holding V transport intact, for symmetric completeness):
    disable_qk_rotation_heads: Sequence[int] = (),           # subset of {0, 1}
) -> Dict[str, torch.Tensor]:
    """Exact surgical forward pass for 2-layer Stage-1 `Gauge-RoPE` / `SO(3) Q/K-only` models.

    When all surgical flags are default, matches `model(idx)` to `< 1e-5`.
    """
    B, T = idx.shape
    x = model.tok_emb(idx)

    blk0 = model.blocks[0]
    attn0 = blk0.attn
    assert attn0.graded_mode == "head"
    H, Dh, B4 = attn0.n_heads, attn0.d_head, attn0.n_blocks
    H_ab, H_na = attn0.n_ab_heads, attn0.n_na_heads

    xn0 = blk0.norm1(x)
    qkv0 = attn0.qkv(xn0).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
    q0, k0, v0 = qkv0[0], qkv0[1], qkv0[2]

    g_ema0 = attn0.ema_gate(xn0)
    fog_clock0 = torch.cumsum(g_ema0, dim=-1)
    lambdas0 = attn0.get_lambdas()
    assert lambdas0 is not None

    # Role 1: Abelian SO(2) heads (untouched)
    clk_ab0 = fog_clock0[:, :H_ab]
    ang_ab0 = clk_ab0.unsqueeze(-1) * attn0.inv_freq.view(1, 1, 1, -1)
    cos_ab0, sin_ab0 = torch.cos(ang_ab0), torch.sin(ang_ab0)
    q_ab0 = apply_rotary(q0[:, :H_ab], cos_ab0, sin_ab0)
    k_ab0 = apply_rotary(k0[:, :H_ab], cos_ab0, sin_ab0)
    v_ab0 = apply_rotary(v0[:, :H_ab], cos_ab0, -sin_ab0)
    attn_raw_ab0 = flash_spiral_sdpa(q_ab0, k_ab0, v_ab0, clk_ab0, lambdas0[:H_ab])
    out_ab0 = apply_rotary(attn_raw_ab0, cos_ab0, sin_ab0)

    # Role 2: Non-Abelian SO(3)+1 heads
    eps_na0 = torch.sigmoid(attn0.eps_logit).view(1, H_na, 1)
    g_na0 = eps_na0 + (1.0 - eps_na0) * g_ema0[:, H_ab:]
    a_na0 = attn0.omega_proj(xn0).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
    omega_na0 = g_na0.unsqueeze(-1).unsqueeze(-1) * a_na0
    u_na0 = quat_cayley2(omega_na0)  # (B, H_na, T, B4, 4)

    if override_u_tables is not None:
        u_na0 = u_na0.clone()
        move_toks = idx[:, 1:].clamp(0, 5)
        for (h_i, b_i), u_tab in override_u_tables.items():
            u_na0[:, h_i, 1:, b_i, :] = u_tab[move_toks]

    if proto_snap_quats is not None:
        g_l0 = periodic_proto_snap_scan(u_na0, proto_snap_quats, snap_every=snap_every)
    else:
        g_l0 = parallel_quat_scan(u_na0)

    g_l0_inv = quat_conj(g_l0)
    g_rel_final = quat_mul(g_l0[:, :, -1], quat_conj(g_l0[:, :, 0]))  # (B, H_na, B4, 4)

    model_qk_only = bool(getattr(attn0, "_use_so3_qk_only", False))
    disable_v_set = set(disable_v_transport_heads)
    disable_qk_set = set(disable_qk_rotation_heads)
    clk_na0 = fog_clock0[:, H_ab:]
    lam_na0 = lambdas0[H_ab:]

    out_na_list: List[torch.Tensor] = []
    obs_start_list: List[torch.Tensor] = []
    eff_anchor_list: List[torch.Tensor] = []

    for h_i in range(H_na):
        g_h = g_l0[:, h_i]          # (B, T, B4, 4)
        g_h_inv = g_l0_inv[:, h_i]  # (B, T, B4, 4)
        q_raw = q0[:, H_ab + h_i]   # (B, T, Dh)
        k_raw = k0[:, H_ab + h_i]
        v_raw = v0[:, H_ab + h_i]

        if h_i in disable_qk_set:
            q_h = q_raw
            k_h = k_raw
        else:
            q_h = quat_act_so3(g_h_inv, q_raw.reshape(B, T, B4, 4)).reshape(B, T, Dh)
            k_h = quat_act_so3(g_h_inv, k_raw.reshape(B, T, B4, 4)).reshape(B, T, Dh)

        use_v_rot = (not model_qk_only) and (h_i not in disable_v_set)
        if use_v_rot:
            v_h = quat_act_so3(g_h_inv, v_raw.reshape(B, T, B4, 4)).reshape(B, T, Dh)
        else:
            v_h = v_raw

        h_target = None if target_mass_by_head is None else target_mass_by_head.get(h_i, None)
        h_mode = anchor_mode if h_target is not None else "none"

        raw_out_h, obs_st_h, eff_an_h = _head_causal_attn_with_anchor_shift(
            q_h=q_h,
            k_h=k_h,
            v_h=v_h,
            clk_h=clk_na0[:, h_i],
            lam_h=float(lam_na0[h_i].item()),
            anchor_mode=h_mode,
            target_mass=h_target,
            rand_anchor_idx=rand_anchor_idx,
        )
        obs_start_list.append(obs_st_h)
        eff_anchor_list.append(eff_an_h)

        if use_v_rot:
            out_h = quat_act_so3(g_h, raw_out_h.reshape(B, T, B4, 4)).reshape(B, T, Dh)
        else:
            out_h = raw_out_h
        out_na_list.append(out_h)

    out_na0 = torch.stack(out_na_list, dim=1)  # (B, H_na, T, Dh)
    obs_start_l0 = torch.stack(obs_start_list, dim=1)   # (B, H_na)
    eff_anchor_l0 = torch.stack(eff_anchor_list, dim=1) # (B, H_na)

    attn_out0 = torch.cat([out_ab0, out_na0], dim=1).transpose(1, 2).contiguous().view(B, T, attn0.d_model)
    x = x + attn0.o_proj(attn_out0)
    x = x + blk0.mlp(blk0.norm2(x))

    for blk in model.blocks[1:-1]:
        x, _ = blk(x, return_diagnostics=False)

    if len(model.blocks) >= 2 and getattr(model.blocks[-1].attn, "graded_mode", None) == "head":
        x_final = _last_layer_final_token_block(model.blocks[-1], x)
    elif len(model.blocks) >= 2:
        x_tmp, _ = model.blocks[-1](x, return_diagnostics=False)
        x_final = x_tmp[:, -1, :]
    else:
        x_final = x[:, -1, :]

    logits_final = model.head(model.final_norm(x_final))
    return {
        "logits": logits_final,
        "g_rel_final": g_rel_final,
        "obs_start_l0": obs_start_l0,
        "eff_anchor_l0": eff_anchor_l0,
    }


# ---------------------------------------------------------------------------
# 2. L=16 Calibration Extension (Prototype Quaternions + Per-Head L=16 START Target)
# ---------------------------------------------------------------------------


@torch.no_grad()
def calibrate_v15_l16_extras(
    model: GaugeCausalTransformer,
    cal: Dict[str, Any],
) -> Dict[str, Any]:
    """Using ONLY L=16 calibration data, compute:
      1. Unit-quaternion Karcher prototypes `(60, 4)` for every L=16-aligned block (for `V15-M2b` snapping).
      2. Each Layer-0 SO(3) head's mean L=16 START attention mass `start_mass_l16[h]` (for `V15-M1a` target `b`).
    Zero OOD sequence is touched!
    """
    rng = np.random.default_rng(15151)
    x16, _ = generate_a5_batch(512, n_moves=16, rng=rng, filler_len=0, device="cpu")
    st_list = []
    for i0 in range(0, x16.shape[0], 128):
        res = forward_v15_surgical(model, x16[i0 : i0 + 128])
        st_list.append(res["obs_start_l0"].cpu().numpy())
    st_arr = np.concatenate(st_list, axis=0)  # (512, 2)
    start_l16_mean = [float(st_arr[:, 0].mean()), float(st_arr[:, 1].mean())]

    proto_quats: Dict[Tuple[int, int], torch.Tensor] = {}
    for (h_i, b_i) in cal["aligned_blocks"]:
        protos_r = cal["blocks"][(h_i, b_i)]["protos"]  # (60, 3, 3) float64
        qs = np.stack([rotmat_to_quat(protos_r[g]) for g in range(A5_ORDER)], axis=0)  # (60, 4)
        proto_quats[(h_i, b_i)] = torch.tensor(qs, dtype=torch.float32)

    return {
        "start_l16_mean_by_head": start_l16_mean,
        "proto_quats": proto_quats,
    }


# ---------------------------------------------------------------------------
# 3. Paired Evaluation Helper (Per-Example Correctness + Margin + Probe Coexistence)
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_v15_condition(
    model: GaugeCausalTransformer,
    cal: Dict[str, Any],
    x: torch.Tensor,
    y_true: torch.Tensor,
    batch_size: int = 32,
    baseline_correct: Optional[np.ndarray] = None,
    baseline_margin: Optional[np.ndarray] = None,
    **surgical_kwargs: Any,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate a batch under surgical flags, returning summary stats AND per-example (correct, margin)."""
    model.eval()
    N, T = x.shape
    ph, pb = cal["primary_block"]
    p_blk = cal["blocks"][(ph, pb)]
    lin_p = cal["linear_primary"]
    exact_R_aligned = p_blk["ico_align"]["R_ideal_all60"]  # (60, 3, 3)

    # Deterministic per-example random non-START anchor in [1, T-1] if requested
    anchor_mode = surgical_kwargs.get("anchor_mode", "none")
    rand_idx_all: Optional[torch.Tensor] = None
    if anchor_mode in ("rand_nonstart_final_t", "rand_nonstart_all_t"):
        rng_r = np.random.default_rng(77777 + T)
        rand_idx_all = torch.tensor(rng_r.integers(1, T, size=N), dtype=torch.long)

    corr_list, mrg_list, probe_corr_list, ang_list = [], [], [], []
    obs_st_list, eff_an_list = [], []

    for i0 in range(0, N, batch_size):
        xb = x[i0 : i0 + batch_size]
        yb = y_true[i0 : i0 + batch_size]
        kw = dict(surgical_kwargs)
        if rand_idx_all is not None:
            kw["rand_anchor_idx"] = rand_idx_all[i0 : i0 + batch_size]

        res = forward_v15_surgical(model, xb, **kw)
        logits = res["logits"]
        preds = logits.argmax(dim=-1)
        corr_list.append((preds == yb).cpu().numpy())

        # True-label logit margin
        true_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), float("-inf"))
        max_other = masked.max(dim=-1).values
        mrg_list.append((true_l - max_other).cpu().numpy())

        obs_st_list.append(res["obs_start_l0"].cpu().numpy())
        eff_an_list.append(res["eff_anchor_l0"].cpu().numpy())

        # Primary-block pre-attention linear probe & angular error
        g_rel = res["g_rel_final"].cpu().numpy()  # (B, 2, 4, 4)
        R_p = _quat_to_rotmat(g_rel[:, ph, pb])   # (B, 3, 3)
        y_np = yb.cpu().numpy()
        ang_list.append(
            np.array([_geodesic_angle_deg(R_p[bi], exact_R_aligned[int(y_np[bi])]) for bi in range(len(y_np))], dtype=np.float64)
        )
        lp_logits = lin_p(torch.from_numpy(R_p.reshape(len(y_np), 9).astype(np.float32)))
        probe_corr_list.append((lp_logits.argmax(dim=-1).numpy() == y_np))

    corr = np.concatenate(corr_list).astype(bool)
    mrg = np.concatenate(mrg_list).astype(np.float64)
    p_corr = np.concatenate(probe_corr_list).astype(bool)
    ang = np.concatenate(ang_list).astype(np.float64)
    obs_st = np.concatenate(obs_st_list, axis=0)
    eff_an = np.concatenate(eff_an_list, axis=0)

    rec: Dict[str, Any] = {
        "n": int(N),
        "clf_acc": round(float(corr.mean()), 4),
        "clf_correct_count": int(corr.sum()),
        "preattn_linear_primary_acc": round(float(p_corr.mean()), 4),
        "probe_right_and_clf_wrong": int((p_corr & (~corr)).sum()),
        "probe_wrong_and_clf_right": int(((~p_corr) & corr).sum()),
        "preattn_mean_err_deg": round(float(ang.mean()), 3),
        "preattn_p95_err_deg": round(float(np.percentile(ang, 95)), 3),
        "logit_margin_mean": round(float(mrg.mean()), 3),
        "obs_start_mass_selected": round(float(obs_st[:, ph].mean()), 4),
        "obs_start_mass_both_avg": round(float(obs_st.mean()), 4),
        "eff_anchor_mass_selected": round(float(eff_an[:, ph].mean()), 4),
        "eff_anchor_mass_both_avg": round(float(eff_an.mean()), 4),
    }

    if baseline_correct is not None and baseline_margin is not None:
        both_r = int((baseline_correct & corr).sum())
        rescued = int(((~baseline_correct) & corr).sum())
        broken = int((baseline_correct & (~corr)).sum())
        both_w = int(((~baseline_correct) & (~corr)).sum())
        dm = mrg - baseline_margin
        rec["paired_vs_baseline"] = {
            "both_right": both_r,
            "rescued": rescued,
            "broken": broken,
            "both_wrong": both_w,
            "delta_acc": round(float(corr.mean() - baseline_correct.mean()), 4),
            "delta_margin_mean": round(float(dm.mean()), 3),
            "delta_margin_median": round(float(np.median(dm)), 3),
        }

    return rec, corr, mrg


# ---------------------------------------------------------------------------
# 4. Main Per-Seed Orchestrator & 3-Seed Aggregation
# ---------------------------------------------------------------------------


def _n_eval_v15_random(L: int, quick: bool) -> int:
    if quick:
        return 32
    if L <= 512:
        return 512
    return 256  # Generous 256/seed = 768 total words even at L=2048 and L=4096!


def run_seed_v15(seed: int, steps: int = 2500, quick: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    reps = _build_all_faithful_a5_representations()
    words = _shortest_a5_words()

    # 1. Deterministically reproduce Gauge-RoPE
    model_g, repro_g = train_deterministic_v13_model("graded_so2_so3_cay2_stab", seed=seed, steps=steps)
    cal_g = calibrate_on_l16_only(
        model_g, reps, words, n_fit=512 if quick else 1536, n_val=128 if quick else 512
    )
    ext_g = calibrate_v15_l16_extras(model_g, cal_g)

    ph, pb = cal_g["primary_block"]
    st16_h0, st16_h1 = ext_g["start_l16_mean_by_head"]
    target_sel = {ph: ext_g["start_l16_mean_by_head"][ph]}
    target_both = {0: st16_h0, 1: st16_h1}
    u_exact_aligned = {k: cal_g["blocks"][k]["U_ideal"] for k in cal_g["aligned_blocks"]}
    proto_quats = ext_g["proto_quats"]

    # Verify exact forward parity with model_g(x)
    x_chk, _ = generate_a5_batch(8, n_moves=16, rng=np.random.default_rng(999 + seed), device="cpu")
    with torch.no_grad():
        lg_ref = model_g(x_chk)[0]
        lg_v15 = forward_v15_surgical(model_g, x_chk)["logits"]
        parity_err = float((lg_ref - lg_v15).abs().max().item())
    assert parity_err < 1e-4, f"v15 surgical parity failed: {parity_err}"

    print(
        f"[seed={seed}] Gauge-RoPE repro L192={repro_g['ood_L192']:.4f} | primary=({ph},{pb}) "
        f"| L16 START=({st16_h0:.3f}, {st16_h1:.3f}) | parity={parity_err:.2e}",
        flush=True,
    )

    # --- A. V15-M1a: Long-Horizon START-Mass Restoration (Random Words, L=192..4096) ---
    rest_lens = [192, 512, 1024] if quick else [192, 512, 1024, 2048, 4096]
    restoration_results: Dict[str, Any] = {}
    for L in rest_lens:
        n_ev = _n_eval_v15_random(L, quick)
        rng_ev = np.random.default_rng(150000 + L * 13 + seed)
        xb, yb_all = generate_a5_batch(n_ev, n_moves=L, rng=rng_ev, filler_len=0, device="cpu")
        yb = yb_all[:, -1]
        bs = _batch_size_for_length(L)

        rec_L: Dict[str, Any] = {}
        # Baseline: live unmodified
        live_rec, live_c, live_m = eval_v15_condition(model_g, cal_g, xb, yb, batch_size=bs)
        rec_L["live"] = live_rec

        # Exact generators unmodified
        ex_rec, ex_c, ex_m = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            override_u_tables=u_exact_aligned,
        )
        rec_L["exact_sub"] = ex_rec

        # Restoration interventions on LIVE generators
        rec_L["live_start_restore_sel_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            anchor_mode="start_final_t", target_mass_by_head=target_sel,
        )
        rec_L["live_start_restore_both_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            anchor_mode="start_final_t", target_mass_by_head=target_both,
        )
        rec_L["live_start_restore_both_all_t"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            anchor_mode="start_all_t", target_mass_by_head=target_both,
        )
        # Matched random non-START control (final_t, both heads)
        rec_L["live_rand_nonstart_both_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            anchor_mode="rand_nonstart_final_t", target_mass_by_head=target_both,
        )

        # Restoration interventions on EXACT generators
        rec_L["exact_start_restore_sel_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=ex_c, baseline_margin=ex_m,
            override_u_tables=u_exact_aligned,
            anchor_mode="start_final_t", target_mass_by_head=target_sel,
        )
        rec_L["exact_start_restore_both_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=ex_c, baseline_margin=ex_m,
            override_u_tables=u_exact_aligned,
            anchor_mode="start_final_t", target_mass_by_head=target_both,
        )
        rec_L["exact_start_restore_both_all_t"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=ex_c, baseline_margin=ex_m,
            override_u_tables=u_exact_aligned,
            anchor_mode="start_all_t", target_mass_by_head=target_both,
        )

        # V15-M2b: Periodic L=16-prototype geodesic snap (`K=32`) +/- START restoration on RANDOM words
        rec_L["live_snap32_only"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            proto_snap_quats=proto_quats, snap_every=32,
        )
        rec_L["live_snap32_plus_start_sel_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            proto_snap_quats=proto_quats, snap_every=32,
            anchor_mode="start_final_t", target_mass_by_head=target_sel,
        )
        rec_L["live_snap32_plus_start_both_final"], _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            proto_snap_quats=proto_quats, snap_every=32,
            anchor_mode="start_final_t", target_mass_by_head=target_both,
        )

        restoration_results[f"L{L}"] = rec_L
        print(
            f"  [seed={seed} random L{L:4d}] live={live_rec['clf_acc']:.3f} | "
            f"live+ST(sel)={rec_L['live_start_restore_sel_final']['clf_acc']:.3f} | "
            f"live+ST(both)={rec_L['live_start_restore_both_final']['clf_acc']:.3f} | "
            f"live+ST(all_t)={rec_L['live_start_restore_both_all_t']['clf_acc']:.3f} | "
            f"randCtrl={rec_L['live_rand_nonstart_both_final']['clf_acc']:.3f} | "
            f"exact+ST(both)={rec_L['exact_start_restore_both_final']['clf_acc']:.3f} | "
            f"snap32+ST={rec_L['live_snap32_plus_start_both_final']['clf_acc']:.3f}",
            flush=True,
        )

    # --- B. V15-M1a: Short-Horizon START-Mass Suppression (L = 16, 48, 96) ---
    supp_lens = [16, 48] if quick else [16, 48, 96]
    supp_targets = [0.44, 0.23, 0.13, 0.067, 0.036]
    suppression_results: Dict[str, Any] = {}
    for L in supp_lens:
        n_ev = 64 if quick else 512
        rng_ev = np.random.default_rng(155000 + L * 17 + seed)
        xb, yb_all = generate_a5_batch(n_ev, n_moves=L, rng=rng_ev, filler_len=0, device="cpu")
        yb = yb_all[:, -1]
        bs = 64
        live_rec, live_c, live_m = eval_v15_condition(model_g, cal_g, xb, yb, batch_size=bs)
        rec_s: Dict[str, Any] = {"live": live_rec, "selected_head_final_t": {}, "both_so3_final_t": {}}
        for b_val in supp_targets:
            bk = f"b_{b_val:.3f}"
            rec_s["selected_head_final_t"][bk], _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                anchor_mode="start_final_t", target_mass_by_head={ph: b_val},
            )
            # Scale both heads proportionally so secondary head matches its observed dilution ratio too
            scale_other = min(0.99, b_val * (ext_g["start_l16_mean_by_head"][1 - ph] / max(1e-6, ext_g["start_l16_mean_by_head"][ph])))
            tb_map = {ph: b_val, 1 - ph: max(0.005, scale_other)}
            rec_s["both_so3_final_t"][bk], _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                anchor_mode="start_final_t", target_mass_by_head=tb_map,
            )
        suppression_results[f"L{L}"] = rec_s
        print(
            f"  [seed={seed} suppress L{L:2d}] live={live_rec['clf_acc']:.3f} -> "
            + " ".join(f"b={b}:{rec_s['both_so3_final_t'][f'b_{b:.3f}']['clf_acc']:.3f}" for b in supp_targets),
            flush=True,
        )

    # --- C. V15-M1b: Same-Network Value-Transport-Only Ablation (Exact Attention Matrix Frozen!) ---
    v_abl_lens = [16, 48, 96, 192]
    v_ablation_results: Dict[str, Any] = {}
    for L in v_abl_lens:
        n_ev = 64 if quick else 512
        rng_ev = np.random.default_rng(160000 + L * 19 + seed)
        xb, yb_all = generate_a5_batch(n_ev, n_moves=L, rng=rng_ev, filler_len=0, device="cpu")
        yb = yb_all[:, -1]
        bs = 64
        live_rec, live_c, live_m = eval_v15_condition(model_g, cal_g, xb, yb, batch_size=bs)
        dis_sel, _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            disable_v_transport_heads=(ph,),
        )
        dis_both, _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            disable_v_transport_heads=(0, 1),
        )
        dis_qk_both, _, _ = eval_v15_condition(
            model_g, cal_g, xb, yb, batch_size=bs,
            baseline_correct=live_c, baseline_margin=live_m,
            disable_qk_rotation_heads=(0, 1),
        )
        v_ablation_results[f"L{L}"] = {
            "live": live_rec,
            "disable_v_selected_head": dis_sel,
            "disable_v_both_so3_heads": dis_both,
            "disable_qk_both_so3_heads": dis_qk_both,
        }
    print(
        f"  [seed={seed} same-net V-ablation L16/L192] live=({v_ablation_results['L16']['live']['clf_acc']:.3f}/{v_ablation_results['L192']['live']['clf_acc']:.3f}) | "
        f"noV(both)=({v_ablation_results['L16']['disable_v_both_so3_heads']['clf_acc']:.3f}/{v_ablation_results['L192']['disable_v_both_so3_heads']['clf_acc']:.3f}) | "
        f"noQK(both)=({v_ablation_results['L16']['disable_qk_both_so3_heads']['clf_acc']:.3f}/{v_ablation_results['L192']['disable_qk_both_so3_heads']['clf_acc']:.3f})",
        flush=True,
    )

    # --- D. V15-M2a & V15-M2b: Full Constant-Generator Repeat Coverage + Adaptive Snap32 + START Restoration ---
    struct_grid = (
        {
            "repeat_order3": [192, 510],
            "repeat_order5": [190, 510],
            "alt_inverse_g4g5": [192, 512],
        }
        if quick
        else {
            "repeat_order3": [192, 510, 1020, 2040, 4080],
            "repeat_order5": [190, 510, 1020, 2040, 4080],
            "alt_inverse_g4g5": [192, 512, 1024, 2048, 4096],
        }
    )
    struct_v15: Dict[str, Any] = {}
    for sname, s_lens in struct_grid.items():
        struct_v15[sname] = {}
        for L in s_lens:
            # FULL constant-generator coverage across ALL lengths (zero subsampling at L=2040/4080!)
            if sname == "repeat_order3":
                x_parts, y_parts = zip(*[make_structured_a5_batch(sname, L, words, move_id=m) for m in (1, 2, 3)])
                xb, yb = torch.cat(x_parts, dim=0), torch.cat(y_parts, dim=0)
            elif sname == "repeat_order5":
                x_parts, y_parts = zip(*[make_structured_a5_batch(sname, L, words, move_id=m) for m in (4, 5)])
                xb, yb = torch.cat(x_parts, dim=0), torch.cat(y_parts, dim=0)
            else:
                xb, yb = make_structured_a5_batch(sname, L, words)
            bs = _batch_size_for_length(L)

            live_rec, live_c, live_m = eval_v15_condition(model_g, cal_g, xb, yb, batch_size=bs)
            ex_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                override_u_tables=u_exact_aligned,
            )
            snap_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                proto_snap_quats=proto_quats, snap_every=32,
            )
            st_sel_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                anchor_mode="start_final_t", target_mass_by_head=target_sel,
            )
            st_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                anchor_mode="start_final_t", target_mass_by_head=target_both,
            )
            snap_st_sel_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                proto_snap_quats=proto_quats, snap_every=32,
                anchor_mode="start_final_t", target_mass_by_head=target_sel,
            )
            snap_st_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                proto_snap_quats=proto_quats, snap_every=32,
                anchor_mode="start_final_t", target_mass_by_head=target_both,
            )
            ex_st_sel_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                override_u_tables=u_exact_aligned,
                anchor_mode="start_final_t", target_mass_by_head=target_sel,
            )
            ex_st_rec, _, _ = eval_v15_condition(
                model_g, cal_g, xb, yb, batch_size=bs,
                baseline_correct=live_c, baseline_margin=live_m,
                override_u_tables=u_exact_aligned,
                anchor_mode="start_final_t", target_mass_by_head=target_both,
            )

            struct_v15[sname][f"L{L}"] = {
                "live": live_rec,
                "exact_sub": ex_rec,
                "snap32_only": snap_rec,
                "start_restore_sel_only": st_sel_rec,
                "start_restore_only": st_rec,
                "snap32_plus_start_restore_sel": snap_st_sel_rec,
                "snap32_plus_start_restore": snap_st_rec,
                "exact_plus_start_restore_sel": ex_st_sel_rec,
                "exact_plus_start_restore": ex_st_rec,
            }
            print(
                f"  [seed={seed} {sname:16s} L{L:4d} n={xb.shape[0]:3d}] live={live_rec['clf_acc']:.3f} "
                f"(probe_ok_clf_bad={live_rec['probe_right_and_clf_wrong']:3d}) | exact={ex_rec['clf_acc']:.3f} | "
                f"snap32={snap_rec['clf_acc']:.3f} | snap32+ST(sel/both)={snap_st_sel_rec['clf_acc']:.3f}/{snap_st_rec['clf_acc']:.3f} | "
                f"ex+ST(sel/both)={ex_st_sel_rec['clf_acc']:.3f}/{ex_st_rec['clf_acc']:.3f}",
                flush=True,
            )

    return {
        "seed": seed,
        "wall_sec": round(time.time() - t0, 2),
        "v13_repro_gauge": repro_g,
        "primary_block": [ph, pb],
        "aligned_blocks": [[h, b] for (h, b) in cal_g["aligned_blocks"]],
        "l16_start_mass_by_head": ext_g["start_l16_mean_by_head"],
        "parity_max_abs_err": parity_err,
        "random_restoration": restoration_results,
        "short_suppression": suppression_results,
        "same_network_value_ablation": v_ablation_results,
        "structured_full_coverage_and_stabilization": struct_v15,
    }


def _agg_mean_sd(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "per_seed": [round(float(v), 4) for v in arr],
    }


def build_summary(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "random_restoration": {},
        "short_suppression": {},
        "same_network_value_ablation": {},
        "structured_full_coverage_and_stabilization": {},
    }

    # 1. random_restoration
    for Lk in seed_runs[0]["random_restoration"]:
        summary["random_restoration"][Lk] = {}
        for mode in seed_runs[0]["random_restoration"][Lk]:
            d = {
                "clf_acc": _agg_mean_sd([r["random_restoration"][Lk][mode]["clf_acc"] for r in seed_runs]),
                "logit_margin_mean": _agg_mean_sd([r["random_restoration"][Lk][mode]["logit_margin_mean"] for r in seed_runs]),
                "preattn_mean_err_deg": _agg_mean_sd([r["random_restoration"][Lk][mode]["preattn_mean_err_deg"] for r in seed_runs]),
                "eff_anchor_mass_selected": _agg_mean_sd([r["random_restoration"][Lk][mode]["eff_anchor_mass_selected"] for r in seed_runs]),
            }
            if "paired_vs_baseline" in seed_runs[0]["random_restoration"][Lk][mode]:
                d["paired_totals"] = {
                    k: int(sum(r["random_restoration"][Lk][mode]["paired_vs_baseline"][k] for r in seed_runs))
                    for k in ("both_right", "rescued", "broken", "both_wrong")
                }
                d["delta_acc"] = _agg_mean_sd([r["random_restoration"][Lk][mode]["paired_vs_baseline"]["delta_acc"] for r in seed_runs])
                d["delta_margin_mean"] = _agg_mean_sd([r["random_restoration"][Lk][mode]["paired_vs_baseline"]["delta_margin_mean"] for r in seed_runs])
            summary["random_restoration"][Lk][mode] = d

    # 2. short_suppression
    for Lk in seed_runs[0]["short_suppression"]:
        summary["short_suppression"][Lk] = {
            "live_clf_acc": _agg_mean_sd([r["short_suppression"][Lk]["live"]["clf_acc"] for r in seed_runs]),
            "selected_head_final_t": {},
            "both_so3_final_t": {},
        }
        for scope in ("selected_head_final_t", "both_so3_final_t"):
            for bk in seed_runs[0]["short_suppression"][Lk][scope]:
                summary["short_suppression"][Lk][scope][bk] = {
                    "clf_acc": _agg_mean_sd([r["short_suppression"][Lk][scope][bk]["clf_acc"] for r in seed_runs]),
                    "logit_margin_mean": _agg_mean_sd([r["short_suppression"][Lk][scope][bk]["logit_margin_mean"] for r in seed_runs]),
                    "paired_totals": {
                        k: int(sum(r["short_suppression"][Lk][scope][bk]["paired_vs_baseline"][k] for r in seed_runs))
                        for k in ("both_right", "rescued", "broken", "both_wrong")
                    },
                }

    # 3. same_network_value_ablation
    for Lk in seed_runs[0]["same_network_value_ablation"]:
        summary["same_network_value_ablation"][Lk] = {}
        for mode in seed_runs[0]["same_network_value_ablation"][Lk]:
            summary["same_network_value_ablation"][Lk][mode] = {
                "clf_acc": _agg_mean_sd([r["same_network_value_ablation"][Lk][mode]["clf_acc"] for r in seed_runs]),
                "logit_margin_mean": _agg_mean_sd([r["same_network_value_ablation"][Lk][mode]["logit_margin_mean"] for r in seed_runs]),
                "obs_start_mass_selected": _agg_mean_sd([r["same_network_value_ablation"][Lk][mode]["obs_start_mass_selected"] for r in seed_runs]),
            }

    # 4. structured_full_coverage_and_stabilization
    for sname in seed_runs[0]["structured_full_coverage_and_stabilization"]:
        summary["structured_full_coverage_and_stabilization"][sname] = {}
        for Lk in seed_runs[0]["structured_full_coverage_and_stabilization"][sname]:
            summary["structured_full_coverage_and_stabilization"][sname][Lk] = {}
            for mode in seed_runs[0]["structured_full_coverage_and_stabilization"][sname][Lk]:
                summary["structured_full_coverage_and_stabilization"][sname][Lk][mode] = {
                    "n_per_seed": seed_runs[0]["structured_full_coverage_and_stabilization"][sname][Lk][mode]["n"],
                    "clf_acc": _agg_mean_sd([r["structured_full_coverage_and_stabilization"][sname][Lk][mode]["clf_acc"] for r in seed_runs]),
                    "preattn_linear_primary_acc": _agg_mean_sd([r["structured_full_coverage_and_stabilization"][sname][Lk][mode]["preattn_linear_primary_acc"] for r in seed_runs]),
                    "preattn_mean_err_deg": _agg_mean_sd([r["structured_full_coverage_and_stabilization"][sname][Lk][mode]["preattn_mean_err_deg"] for r in seed_runs]),
                    "probe_right_and_clf_wrong_total": int(sum(r["structured_full_coverage_and_stabilization"][sname][Lk][mode]["probe_right_and_clf_wrong"] for r in seed_runs)),
                }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="v1.5 Causal Dilution, Value-Only Ablation, & Drift Stabilization Suite")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--merge-parts", type=str, default="", help="Comma-separated per-seed JSON paths to merge via build_summary")
    parser.add_argument("--out", type=str, default=str(RESULTS_DIR / "v15_stage1_causal_dilution_and_stabilization.json"))
    args = parser.parse_args()

    if args.merge_parts:
        parts = [json.loads(Path(p.strip()).read_text()) for p in args.merge_parts.split(",") if p.strip()]
        seed_runs = []
        for p in parts:
            seed_runs.extend(p["seeds"])
        seed_runs.sort(key=lambda r: int(r["seed"]))
        payload = {
            "config": {
                "seeds": [int(r["seed"]) for r in seed_runs],
                "steps": parts[0]["config"]["steps"],
                "quick": parts[0]["config"]["quick"],
                "snap_every": 32,
            },
            "total_wall_sec": round(max(float(p["total_wall_sec"]) for p in parts), 2),
            "sum_seed_wall_sec": round(sum(float(r["wall_sec"]) for r in seed_runs), 2),
            "summary": build_summary(seed_runs),
            "seeds": seed_runs,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Merged {len(seed_runs)} seeds -> {out_path}", flush=True)
        return

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    seed_runs = [run_seed_v15(s, steps=args.steps, quick=args.quick) for s in seeds]
    payload = {
        "config": {"seeds": seeds, "steps": args.steps, "quick": args.quick, "snap_every": 32},
        "total_wall_sec": round(time.time() - t0, 2),
        "summary": build_summary(seed_runs),
        "seeds": seed_runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_path} ({payload['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
