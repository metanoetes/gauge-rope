#!/usr/bin/env python3
"""v1.6 Stage-1 Autonomous Readout Stabilization Suite (`V16-M1` / Priority `5a`, $0 CPU).

Implements every pre-registered experiment in Section 1 of `PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`:
  - Compares three parameter-matched 2-layer Stage-1 arms trained strictly on `L in [4, 24]`
    (`2,500` steps, batch 64, seeds `{0, 1, 2}`):
      1. `graded_so2_so3_cay2_stab`   (`Gauge-RoPE` baseline)
      2. `graded_so2_so3_cay2_anchor` (Learned Persistent Content Anchor inside unmodified SDPA;
                                       zero `t == 0` hard-coding, write-once KV cache!)
      3. `graded_so2_so3_cay2_ssmax`  (Learned Query `log(1 + t)` Temperature Scaling / SSMax;
                                       1 learnable scalar/head, unmodified SDPA!)
  - Evaluates **100% AUTONOMOUS** forward passes (ZERO inference-time `START` logit shifts!) across:
      * Random A_5 words `L in {16, 48, 96, 192, 512, 1024, 2048, 4096}` (`n=512` at `L<=512`, `n=256`/seed = `768` total at `L>=1024`),
      * Filler invariance check (`ood_L48_fill96`),
      * Learned anchor parameter X-ray (`anchor_beta`, `k_anchor(START)` vs. `k_anchor(move)` vs. `k_anchor(filler)`, `ssmax_s`),
      * Causal ablation of the learned anchor / SSMax scaling at `L=4,096` (proving the learned mechanism itself rescues `L=4,096`),
      * Autonomous anchor + `L=16`-calibrated `snap32` (ZERO manual `START` shift!) across all 4 suites
        at `L=4,080–4,096` (`random` 768 + `repeat_order3` 540 + `repeat_order5` 360 + `alt_inverse_g4g5` 180 = `1,848` words total!).

Usage:
  PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/python analyze_v16_autonomous_anchor.py --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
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
    _mean_so3,
    _quat_to_rotmat,
    _shortest_a5_words,
)
from analyze_v14_causal_readout_and_drift import (
    _batch_size_for_length,
    align_left_generators_to_ico,
    make_structured_a5_batch,
    rotmat_to_quat,
    train_deterministic_v13_model,
)
from analyze_v15_causal_dilution_and_stabilization import periodic_proto_snap_scan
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
# 1. Exact O(T)-Final-Layer Forward for Baseline, Persistent Anchor, & SSMax
# ---------------------------------------------------------------------------


@torch.no_grad()
def _last_layer_final_token_block_v16(
    blk: torch.nn.Module,
    x: torch.Tensor,
    disable_autonomous_scaling: bool = False,
    force_fixed_sink: bool = False,
) -> torch.Tensor:
    """Exact O(T) final-token forward for Layer-1 `graded_mode == 'head'` blocks,
    supporting `graded_so2_so3_cay2_stab`, `_fixed_sink`, `_anchor`, and `_ssmax` with `< 1e-5` parity."""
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

    # Role 1: Abelian SO(2) heads — final query t = T - 1 only
    clk_ab = fog_clock[:, :H_ab]
    ang_ab = clk_ab.unsqueeze(-1) * attn.inv_freq.view(1, 1, 1, -1)
    cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
    q_ab_last = apply_rotary(q[:, :H_ab, -1:, :], cos_ab[:, :, -1:, :], sin_ab[:, :, -1:, :])
    k_ab = apply_rotary(k[:, :H_ab], cos_ab, sin_ab)
    v_ab = apply_rotary(v[:, :H_ab], cos_ab, -sin_ab)
    sc_ab = torch.matmul(q_ab_last, k_ab.transpose(-1, -2)).squeeze(2) * scale
    sc_ab = sc_ab - lambdas[:H_ab].view(1, H_ab, 1) * (clk_ab[:, :, -1:] - clk_ab)
    raw_ab_last = torch.matmul(torch.softmax(sc_ab, dim=-1).unsqueeze(2), v_ab)
    out_ab_last = apply_rotary(raw_ab_last, cos_ab[:, :, -1:, :], sin_ab[:, :, -1:, :]).squeeze(2)

    # Role 2: Non-Abelian SO(3)+1 heads — final query t = T - 1 only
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
    v_na = quat_act_so3(g_l_inv, v[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)

    if (not disable_autonomous_scaling) and getattr(attn, "_use_ssmax", False):
        log_last = math.log1p(T - 1)
        s_na = F.softplus(attn.ssmax_raw).to(q_na_last.dtype).view(1, H_na, 1, 1)
        q_na_last = q_na_last * (1.0 + s_na * log_last)

    clk_na = fog_clock[:, H_ab:]
    sc_na = torch.matmul(q_na_last, k_na.transpose(-1, -2)).squeeze(2) * scale
    sc_na = sc_na - lambdas[H_ab:].view(1, H_na, 1) * (clk_na[:, :, -1:] - clk_na)

    if (not disable_autonomous_scaling) and (force_fixed_sink or getattr(attn, "_use_fixed_sink", False)):
        sc_na[:, :, 0] = sc_na[:, :, 0] + math.log1p(T - 1)
    elif (not disable_autonomous_scaling) and getattr(attn, "_use_persistent_anchor", False):
        log_last = math.log1p(T - 1)
        beta_na = F.softplus(attn.anchor_beta_raw).to(sc_na.dtype).view(1, H_na, 1)
        k_anc_na = torch.sigmoid(attn.anchor_proj(xn)).transpose(1, 2).to(sc_na.dtype)  # (B, H_na, T)
        sc_na = sc_na + (beta_na * log_last) * k_anc_na

    raw_na_last = torch.matmul(torch.softmax(sc_na, dim=-1).unsqueeze(2), v_na)
    out_na_last = quat_act_so3(
        g_l[:, :, -1:, :, :], raw_na_last.reshape(B, H_na, 1, B4, 4)
    ).reshape(B, H_na, Dh)

    attn_last = torch.cat([out_ab_last, out_na_last], dim=1).reshape(B, attn.d_model)
    x_last = x[:, -1, :] + attn.o_proj(attn_last)
    x_last = x_last + blk.mlp(blk.norm2(x_last))
    return x_last


@torch.no_grad()
def forward_v16_autonomous(
    model: GaugeCausalTransformer,
    idx: torch.Tensor,
    proto_snap_quats: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    snap_every: int = 32,
    disable_autonomous_scaling: bool = False,
    force_fixed_sink: bool = False,
    return_step_u: bool = False,
) -> Dict[str, torch.Tensor]:
    """Exact forward pass for Stage-1 `Gauge-RoPE` / `anchor` / `ssmax` with:
      - Zero inference-time `START` logit shifts (100% autonomous readout!),
      - Optional `L=16`-calibrated periodic geodesic snap (`snap32`) for ballistic drift tests,
      - Optional causal ablation (`disable_autonomous_scaling=True`) turning off ONLY the learned
        anchor / SSMax log-scaling channel while keeping all other weights identical,
      - Exact Layer-0 `START` attention mass, `k_anchor` diagnostics, and `g_rel_final`.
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

    # Role 1: Abelian SO(2) heads
    clk_ab0 = fog_clock0[:, :H_ab]
    ang_ab0 = clk_ab0.unsqueeze(-1) * attn0.inv_freq.view(1, 1, 1, -1)
    cos_ab0, sin_ab0 = torch.cos(ang_ab0), torch.sin(ang_ab0)
    q_ab0 = apply_rotary(q0[:, :H_ab], cos_ab0, sin_ab0)
    k_ab0 = apply_rotary(k0[:, :H_ab], cos_ab0, sin_ab0)
    v_ab0 = apply_rotary(v0[:, :H_ab], cos_ab0, -sin_ab0)

    # Role 2: Non-Abelian SO(3)+1 heads
    eps_na0 = torch.sigmoid(attn0.eps_logit).view(1, H_na, 1)
    g_na0 = eps_na0 + (1.0 - eps_na0) * g_ema0[:, H_ab:]
    a_na0 = attn0.omega_proj(xn0).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
    omega_na0 = g_na0.unsqueeze(-1).unsqueeze(-1) * a_na0
    u_na0 = quat_cayley2(omega_na0)

    if proto_snap_quats is not None:
        g_l0 = periodic_proto_snap_scan(u_na0, proto_snap_quats, snap_every=snap_every)
    else:
        g_l0 = parallel_quat_scan(u_na0)

    g_l0_inv = quat_conj(g_l0)
    g_rel_final = quat_mul(g_l0[:, :, -1], quat_conj(g_l0[:, :, 0]))

    q_na0 = quat_act_so3(g_l0_inv, q0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    k_na0 = quat_act_so3(g_l0_inv, k0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    v_na0 = quat_act_so3(g_l0_inv, v0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)

    q_anc0: Optional[torch.Tensor] = None
    k_anc0: Optional[torch.Tensor] = None
    k_anc_na0: Optional[torch.Tensor] = None
    beta_na0: Optional[torch.Tensor] = None

    use_fixed_sink0 = force_fixed_sink or getattr(attn0, "_use_fixed_sink", False)
    if (not disable_autonomous_scaling) and getattr(attn0, "_use_ssmax", False):
        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na0.dtype)).view(1, 1, T, 1)
        s_na = F.softplus(attn0.ssmax_raw).to(q_na0.dtype).view(1, H_na, 1, 1)
        q_na0 = q_na0 * (1.0 + s_na * log_t)
    elif use_fixed_sink0:
        if not disable_autonomous_scaling:
            log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na0.dtype)).view(1, 1, T, 1)
            q_anc_na0 = log_t.expand(B, H_na, T, 1)
            k_anc_na0 = torch.zeros((B, H_na, T, 1), device=x.device, dtype=k_na0.dtype)
            k_anc_na0[:, :, 0, :] = 1.0
            zeros_ab = torch.zeros((B, H_ab, T, 1), device=x.device, dtype=q_na0.dtype)
            q_anc0 = torch.cat([zeros_ab, q_anc_na0], dim=1)
            k_anc0 = torch.cat([zeros_ab, k_anc_na0], dim=1)
    elif getattr(attn0, "_use_persistent_anchor", False):
        k_anc_na0 = torch.sigmoid(attn0.anchor_proj(xn0)).transpose(1, 2).unsqueeze(-1).to(k_na0.dtype)
        beta_na0 = F.softplus(attn0.anchor_beta_raw).to(q_na0.dtype).view(1, H_na, 1, 1)
        if not disable_autonomous_scaling:
            log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na0.dtype)).view(1, 1, T, 1)
            q_anc_na0 = (beta_na0 * log_t).expand(B, H_na, T, 1)
            zeros_ab = torch.zeros((B, H_ab, T, 1), device=x.device, dtype=q_na0.dtype)
            q_anc0 = torch.cat([zeros_ab, q_anc_na0], dim=1)
            k_anc0 = torch.cat([zeros_ab, k_anc_na0], dim=1)

    # Exact O(T) START attention mass at final query t = T - 1 on Layer-0 SO(3) heads
    clk_na0 = fog_clock0[:, H_ab:]
    lam_na0 = lambdas0[H_ab:].view(1, H_na, 1)
    scores_last = torch.matmul(q_na0[:, :, -1:, :], k_na0.transpose(-1, -2)).squeeze(2) / math.sqrt(Dh)
    scores_last = scores_last - lam_na0 * (clk_na0[:, :, -1:] - clk_na0)
    if (not disable_autonomous_scaling) and use_fixed_sink0:
        scores_last[:, :, 0] = scores_last[:, :, 0] + math.log1p(T - 1)
    elif (not disable_autonomous_scaling) and (k_anc_na0 is not None) and (beta_na0 is not None):
        scores_last = scores_last + (beta_na0.squeeze(-1) * math.log1p(T - 1)) * k_anc_na0.squeeze(-1)
    w_last = torch.softmax(scores_last, dim=-1)
    obs_start_l0 = w_last[:, :, 0]

    # Single unmodified SDPA call across all H heads
    q_t0 = torch.cat([q_ab0, q_na0], dim=1)
    k_t0 = torch.cat([k_ab0, k_na0], dim=1)
    v_t0 = torch.cat([v_ab0, v_na0], dim=1)
    attn_raw0 = flash_spiral_sdpa(
        q_t0, k_t0, v_t0, fog_clock0, lambdas0, q_anchor=q_anc0, k_anchor=k_anc0
    )

    out_ab0 = apply_rotary(attn_raw0[:, :H_ab], cos_ab0, sin_ab0)
    out_na0 = quat_act_so3(g_l0, attn_raw0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    attn_out0 = torch.cat([out_ab0, out_na0], dim=1).transpose(1, 2).contiguous().view(B, T, attn0.d_model)
    x = x + attn0.o_proj(attn_out0)
    x = x + blk0.mlp(blk0.norm2(x))

    for blk in model.blocks[1:-1]:
        x, _ = blk(x, return_diagnostics=False)

    x_final = _last_layer_final_token_block_v16(
        model.blocks[-1],
        x,
        disable_autonomous_scaling=disable_autonomous_scaling,
        force_fixed_sink=force_fixed_sink,
    )
    logits_final = model.head(model.final_norm(x_final))

    out: Dict[str, torch.Tensor] = {
        "logits": logits_final,
        "g_rel_final": g_rel_final,
        "obs_start_l0": obs_start_l0,
    }
    if k_anc_na0 is not None:
        out["k_anc_l0"] = k_anc_na0.squeeze(-1)  # (B, H_na, T)
    if return_step_u:
        out["u_na0"] = u_na0
    return out


# ---------------------------------------------------------------------------
# 2. L=16 Calibration (Prototypes & Aligned Blocks, Identical Protocol to v1.4/v1.5)
# ---------------------------------------------------------------------------


@torch.no_grad()
def calibrate_v16_l16(
    model: GaugeCausalTransformer,
    reps: List[Tuple[str, np.ndarray]],
    words: List[List[int]],
    n_fit: int = 1536,
    n_val: int = 512,
    align_err_thresh_deg: float = 5.0,
) -> Dict[str, Any]:
    """Calibrate L=16 Karcher prototypes & primary/aligned blocks strictly on L=16 (zero OOD contact)."""
    model.eval()
    rng_cal = np.random.default_rng(11111)
    x_fit, y_fit_all = generate_a5_batch(n_fit, n_moves=16, rng=rng_cal, filler_len=0, device="cpu")
    y_fit = y_fit_all[:, -1].numpy()
    x_val, y_val_all = generate_a5_batch(n_val, n_moves=16, rng=rng_cal, filler_len=0, device="cpu")
    y_val = y_val_all[:, -1].numpy()
    x_step, _ = generate_a5_batch(256, n_moves=16, rng=rng_cal, filler_len=8, device="cpu")

    def _collect_rotmats(x_in: torch.Tensor) -> np.ndarray:
        outs = []
        for i0 in range(0, x_in.shape[0], 128):
            outs.append(forward_v16_autonomous(model, x_in[i0 : i0 + 128])["g_rel_final"].cpu().numpy())
        return _quat_to_rotmat(np.concatenate(outs, axis=0))

    R_fit = _collect_rotmats(x_fit)
    R_val = _collect_rotmats(x_val)

    step_res = forward_v16_autonomous(model, x_step, return_step_u=True)
    u_step = step_res["u_na0"].cpu().numpy()
    toks_step = x_step.numpy()

    block_info: Dict[Tuple[int, int], Dict[str, Any]] = {}
    best_key: Optional[Tuple[float, float]] = None
    primary_block: Tuple[int, int] = (0, 0)

    for h in range(2):
        for b in range(4):
            protos = np.empty((A5_ORDER, 3, 3), dtype=np.float64)
            for g in range(A5_ORDER):
                idx_g = np.where(y_fit == g)[0]
                protos[g], _ = _mean_so3(R_fit[idx_g, h, b])

            dots = np.einsum("nij,gij->ng", R_val[:, h, b], protos)
            val_acc = float((dots.argmax(axis=1) == y_val).mean())
            val_err = float(np.mean([_geodesic_angle_deg(R_val[n, h, b], protos[y_val[n]]) for n in range(n_val)]))

            R_moves = np.empty((6, 3, 3), dtype=np.float64)
            for m in range(6):
                qs_m = u_step[:, h, 1:, b, :][toks_step[:, 1:] == m]
                if qs_m.shape[0] > 512:
                    qs_m = qs_m[:512]
                R_moves[m], _ = _mean_so3(_quat_to_rotmat(qs_m))

            ico_align = align_left_generators_to_ico(R_moves, reps, words)
            is_aligned = bool(ico_align["mean_gen_angle_err_deg"] < align_err_thresh_deg)
            block_info[(h, b)] = {
                "h": h,
                "b": b,
                "l16_val_proto_acc": round(val_acc, 4),
                "l16_val_proto_err_deg": round(val_err, 4),
                "mean_gen_angle_err_deg": ico_align["mean_gen_angle_err_deg"],
                "protos": protos,
                "ico_align": ico_align,
                "is_aligned": is_aligned,
            }
            score_key = (val_acc, -val_err)
            if best_key is None or score_key > best_key:
                best_key = score_key
                primary_block = (h, b)

    aligned_blocks = [k for k, v in block_info.items() if v["is_aligned"]]
    # Also compute geometry-free block selection (`l16_val_proto_acc > 0.10`) for full transparency!
    val_selected_blocks = [k for k, v in block_info.items() if v["l16_val_proto_acc"] > 0.10]

    proto_quats: Dict[Tuple[int, int], torch.Tensor] = {}
    for k in val_selected_blocks:
        protos_r = block_info[k]["protos"]
        qs = np.stack([rotmat_to_quat(protos_r[g]) for g in range(A5_ORDER)], axis=0)
        proto_quats[k] = torch.tensor(qs, dtype=torch.float32)

    # Also extract k_anchor diagnostics on L=16 + filler batch if persistent anchor arm
    anchor_xray: Dict[str, Any] = {}
    attn0 = model.blocks[0].attn
    attn1 = model.blocks[1].attn
    if getattr(attn0, "_use_persistent_anchor", False):
        anchor_xray["l0_beta"] = [round(float(v), 4) for v in F.softplus(attn0.anchor_beta_raw).tolist()]
        anchor_xray["l1_beta"] = [round(float(v), 4) for v in F.softplus(attn1.anchor_beta_raw).tolist()]
        k_anc = step_res["k_anc_l0"].cpu().numpy()  # (256, 2, T)
        toks = x_step.numpy()
        # START is tok==6 (pos 0); filler/NOOP is tok==0; active moves are tok in 1..5
        anchor_xray["l0_k_anc_start"] = [round(float(k_anc[:, h, 0].mean()), 4) for h in range(2)]
        anchor_xray["l0_k_anc_moves"] = [
            round(float(k_anc[:, h, 1:][(toks[:, 1:] >= 1) & (toks[:, 1:] <= 5)].mean()), 4) for h in range(2)
        ]
        anchor_xray["l0_k_anc_noop_filler"] = [
            round(float(k_anc[:, h, 1:][toks[:, 1:] == 0].mean()), 4) for h in range(2)
        ]
        anchor_xray["l0_eff_exponent_beta_x_dk"] = [
            round(
                anchor_xray["l0_beta"][h]
                * (anchor_xray["l0_k_anc_start"][h] - anchor_xray["l0_k_anc_moves"][h]),
                4,
            )
            for h in range(2)
        ]
    elif getattr(attn0, "_use_ssmax", False):
        anchor_xray["l0_ssmax_s"] = [round(float(v), 4) for v in F.softplus(attn0.ssmax_raw).tolist()]
        anchor_xray["l1_ssmax_s"] = [round(float(v), 4) for v in F.softplus(attn1.ssmax_raw).tolist()]

    return {
        "primary_block": primary_block,
        "aligned_blocks": aligned_blocks,
        "val_selected_blocks": val_selected_blocks,
        "blocks": block_info,
        "proto_quats": proto_quats,
        "anchor_xray": anchor_xray,
    }


# ---------------------------------------------------------------------------
# 3. Evaluation Helper
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_v16_batch(
    model: GaugeCausalTransformer,
    cal: Dict[str, Any],
    x: torch.Tensor,
    y_true: torch.Tensor,
    batch_size: int = 32,
    proto_snap_quats: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    snap_every: int = 32,
    disable_autonomous_scaling: bool = False,
    force_fixed_sink: bool = False,
) -> Dict[str, Any]:
    model.eval()
    N = x.shape[0]
    ph, pb = cal["primary_block"]
    exact_R_aligned = cal["blocks"][(ph, pb)]["ico_align"]["R_ideal_all60"]

    corr_list, mrg_list, ang_list, obs_st_list = [], [], [], []
    for i0 in range(0, N, batch_size):
        xb = x[i0 : i0 + batch_size]
        yb = y_true[i0 : i0 + batch_size]
        res = forward_v16_autonomous(
            model,
            xb,
            proto_snap_quats=proto_snap_quats,
            snap_every=snap_every,
            disable_autonomous_scaling=disable_autonomous_scaling,
            force_fixed_sink=force_fixed_sink,
        )
        logits = res["logits"]
        corr_list.append((logits.argmax(dim=-1) == yb).cpu().numpy())

        true_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), float("-inf"))
        mrg_list.append((true_l - masked.max(dim=-1).values).cpu().numpy())
        obs_st_list.append(res["obs_start_l0"].cpu().numpy())

        g_rel = res["g_rel_final"].cpu().numpy()
        R_p = _quat_to_rotmat(g_rel[:, ph, pb])
        y_np = yb.cpu().numpy()
        ang_list.append(
            np.array([_geodesic_angle_deg(R_p[bi], exact_R_aligned[int(y_np[bi])]) for bi in range(len(y_np))], dtype=np.float64)
        )

    corr = np.concatenate(corr_list).astype(bool)
    mrg = np.concatenate(mrg_list).astype(np.float64)
    ang = np.concatenate(ang_list).astype(np.float64)
    obs_st = np.concatenate(obs_st_list, axis=0)
    return {
        "n": int(N),
        "clf_acc": round(float(corr.mean()), 4),
        "clf_correct_count": int(corr.sum()),
        "logit_margin_mean": round(float(mrg.mean()), 3),
        "preattn_mean_err_deg": round(float(ang.mean()), 3),
        "obs_start_mass_selected": round(float(obs_st[:, ph].mean()), 4),
        "obs_start_mass_both_avg": round(float(obs_st.mean()), 4),
        "obs_start_mass_h0": round(float(obs_st[:, 0].mean()), 4),
        "obs_start_mass_h1": round(float(obs_st[:, 1].mean()), 4),
    }


# ---------------------------------------------------------------------------
# 4. Per-Seed Runner Across All 3 Arms
# ---------------------------------------------------------------------------


ARMS_V16 = (
    "graded_so2_so3_cay2_stab",
    "graded_so2_so3_cay2_anchor",
    "graded_so2_so3_cay2_ssmax",
)


def run_seed_v16(seed: int, steps: int = 2500, quick: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    reps = _build_all_faithful_a5_representations()
    words = _shortest_a5_words()

    rand_lens = [16, 192, 512, 1024] if quick else [16, 48, 96, 192, 512, 1024, 2048, 4096]
    # Pre-build deterministic random batches shared identically across all 3 arms for exact paired comparison!
    rand_batches: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for L in rand_lens:
        n_ev = 32 if quick else (512 if L <= 512 else 256)
        rng_ev = np.random.default_rng(150000 + L * 13 + seed)
        xb, yb_all = generate_a5_batch(n_ev, n_moves=L, rng=rng_ev, filler_len=0, device="cpu")
        rand_batches[L] = (xb, yb_all[:, -1])

    # Pre-build full-coverage structured batches at longest horizon (L=4080/4096)
    struct_cfg = (
        {"repeat_order3": 510, "repeat_order5": 510, "alt_inverse_g4g5": 512}
        if quick
        else {"repeat_order3": 4080, "repeat_order5": 4080, "alt_inverse_g4g5": 4096}
    )
    struct_batches: Dict[str, Tuple[int, torch.Tensor, torch.Tensor]] = {}
    for sname, sL in struct_cfg.items():
        if sname == "repeat_order3":
            xp, yp = zip(*[make_structured_a5_batch(sname, sL, words, move_id=m) for m in (1, 2, 3)])
            struct_batches[sname] = (sL, torch.cat(xp, dim=0), torch.cat(yp, dim=0))
        elif sname == "repeat_order5":
            xp, yp = zip(*[make_structured_a5_batch(sname, sL, words, move_id=m) for m in (4, 5)])
            struct_batches[sname] = (sL, torch.cat(xp, dim=0), torch.cat(yp, dim=0))
        else:
            xb, yb = make_structured_a5_batch(sname, sL, words)
            struct_batches[sname] = (sL, xb, yb)

    arm_outputs: Dict[str, Any] = {}
    for arm in ARMS_V16:
        ta = time.time()
        model, repro = train_deterministic_v13_model(arm, seed=seed, steps=steps)
        # Mandatory exact parity check vs unmodified model(x)
        x_chk, _ = generate_a5_batch(8, n_moves=16, rng=np.random.default_rng(1600 + seed), device="cpu")
        with torch.no_grad():
            lg_ref = model(x_chk)[0]
            lg_v16 = forward_v16_autonomous(model, x_chk)["logits"]
            parity_err = float((lg_ref - lg_v16).abs().max().item())
        assert parity_err < 1e-4, f"v16 parity failed on {arm} s{seed}: {parity_err}"

        cal = calibrate_v16_l16(
            model, reps, words, n_fit=512 if quick else 1536, n_val=128 if quick else 512
        )
        proto_quats = cal["proto_quats"]  # geometry-free `l16_val_proto_acc > 0.10` blocks!

        # 1. Autonomous random-word sweep (ZERO inference intervention!)
        rand_res: Dict[str, Any] = {}
        for L in rand_lens:
            xb, yb = rand_batches[L]
            bs = _batch_size_for_length(L)
            rand_res[f"L{L}"] = {
                "live": eval_v16_batch(model, cal, xb, yb, batch_size=bs),
            }
            if L == rand_lens[-1]:
                rand_res[f"L{L}"]["live_snap32_autonomous"] = eval_v16_batch(
                    model, cal, xb, yb, batch_size=bs, proto_snap_quats=proto_quats, snap_every=32
                )
                if arm != "graded_so2_so3_cay2_stab":
                    # Causal ablation: turn off ONLY the learned anchor / SSMax channel at L_max!
                    rand_res[f"L{L}"]["ablate_autonomous_scaling"] = eval_v16_batch(
                        model, cal, xb, yb, batch_size=bs, disable_autonomous_scaling=True
                    )

        # 2. Longest-horizon structured suites: live vs. autonomous + snap32 (ZERO manual START shift!)
        struct_res: Dict[str, Any] = {}
        for sname, (sL, xb, yb) in struct_batches.items():
            bs = _batch_size_for_length(sL)
            struct_res[sname] = {
                "L": sL,
                "live": eval_v16_batch(model, cal, xb, yb, batch_size=bs),
                "live_snap32_autonomous": eval_v16_batch(
                    model, cal, xb, yb, batch_size=bs, proto_snap_quats=proto_quats, snap_every=32
                ),
            }

        # Compact calibration summary (no numpy arrays)
        cal_blocks_summary = [
            {k: v for k, v in blk.items() if k not in ("protos", "ico_align")}
            for blk in cal["blocks"].values()
        ]
        Lmax_key = f"L{rand_lens[-1]}"
        print(
            f"[seed={seed} | {arm:27s} | {model.count_parameters():,d}p | {time.time()-ta:.1f}s] "
            f"L192={repro['ood_L192']:.3f} fill96={repro['ood_L48_fill96']:.3f} | "
            f"rand {Lmax_key}: live={rand_res[Lmax_key]['live']['clf_acc']:.4f} "
            f"(ST={rand_res[Lmax_key]['live']['obs_start_mass_selected']:.3f}) "
            f"snap32={rand_res[Lmax_key]['live_snap32_autonomous']['clf_acc']:.4f} | "
            f"ord3/ord5/alt snap32=({struct_res['repeat_order3']['live_snap32_autonomous']['clf_acc']:.3f}/"
            f"{struct_res['repeat_order5']['live_snap32_autonomous']['clf_acc']:.3f}/"
            f"{struct_res['alt_inverse_g4g5']['live_snap32_autonomous']['clf_acc']:.3f}) | "
            f"xray={cal['anchor_xray']}",
            flush=True,
        )
        arm_outputs[arm] = {
            "n_params": model.count_parameters(),
            "d_ff": model.d_ff,
            "parity_max_abs_err": parity_err,
            "repro": repro,
            "primary_block": list(cal["primary_block"]),
            "aligned_blocks": [list(k) for k in cal["aligned_blocks"]],
            "val_selected_blocks": [list(k) for k in cal["val_selected_blocks"]],
            "val_vs_aligned_exact_match": set(cal["aligned_blocks"]) == set(cal["val_selected_blocks"]),
            "anchor_xray": cal["anchor_xray"],
            "l16_blocks": cal_blocks_summary,
            "random_words": rand_res,
            "structured_longest": struct_res,
        }

    return {
        "seed": seed,
        "wall_sec": round(time.time() - t0, 2),
        "arms": arm_outputs,
    }


def _agg(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "per_seed": [round(float(v), 4) for v in arr],
    }


def build_summary(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for arm in ARMS_V16:
        arm_s: Dict[str, Any] = {
            "n_params": seed_runs[0]["arms"][arm]["n_params"],
            "repro": {},
            "random_words": {},
            "structured_longest": {},
            "pooled_longest": {},
        }
        for rk in seed_runs[0]["arms"][arm]["repro"]:
            arm_s["repro"][rk] = _agg([r["arms"][arm]["repro"][rk] for r in seed_runs])

        rand_keys = list(seed_runs[0]["arms"][arm]["random_words"].keys())
        Lmax_key = rand_keys[-1]
        for lk in rand_keys:
            arm_s["random_words"][lk] = {}
            for mode in seed_runs[0]["arms"][arm]["random_words"][lk]:
                tc = sum(r["arms"][arm]["random_words"][lk][mode]["clf_correct_count"] for r in seed_runs)
                tn = sum(r["arms"][arm]["random_words"][lk][mode]["n"] for r in seed_runs)
                arm_s["random_words"][lk][mode] = {
                    "correct_total": int(tc),
                    "n_total": int(tn),
                    "pooled_acc": round(tc / max(1, tn), 4),
                    "clf_acc": _agg([r["arms"][arm]["random_words"][lk][mode]["clf_acc"] for r in seed_runs]),
                    "logit_margin_mean": _agg([r["arms"][arm]["random_words"][lk][mode]["logit_margin_mean"] for r in seed_runs]),
                    "obs_start_mass_selected": _agg([r["arms"][arm]["random_words"][lk][mode]["obs_start_mass_selected"] for r in seed_runs]),
                    "preattn_mean_err_deg": _agg([r["arms"][arm]["random_words"][lk][mode]["preattn_mean_err_deg"] for r in seed_runs]),
                }

        for sname in ("repeat_order3", "repeat_order5", "alt_inverse_g4g5"):
            arm_s["structured_longest"][sname] = {"L": seed_runs[0]["arms"][arm]["structured_longest"][sname]["L"]}
            for mode in ("live", "live_snap32_autonomous"):
                tc = sum(r["arms"][arm]["structured_longest"][sname][mode]["clf_correct_count"] for r in seed_runs)
                tn = sum(r["arms"][arm]["structured_longest"][sname][mode]["n"] for r in seed_runs)
                arm_s["structured_longest"][sname][mode] = {
                    "correct_total": int(tc),
                    "n_total": int(tn),
                    "pooled_acc": round(tc / max(1, tn), 4),
                    "clf_acc": _agg([r["arms"][arm]["structured_longest"][sname][mode]["clf_acc"] for r in seed_runs]),
                    "obs_start_mass_selected": _agg([r["arms"][arm]["structured_longest"][sname][mode]["obs_start_mass_selected"] for r in seed_runs]),
                }

        # Exact pooled integer totals across all 4 longest-horizon suites (random + 3 structured)
        for mode in ("live", "live_snap32_autonomous"):
            tc = arm_s["random_words"][Lmax_key][mode]["correct_total"]
            tn = arm_s["random_words"][Lmax_key][mode]["n_total"]
            for sname in ("repeat_order3", "repeat_order5", "alt_inverse_g4g5"):
                tc += arm_s["structured_longest"][sname][mode]["correct_total"]
                tn += arm_s["structured_longest"][sname][mode]["n_total"]
            arm_s["pooled_longest"][mode] = {
                "correct_total": int(tc),
                "n_total": int(tn),
                "pooled_acc": round(tc / max(1, tn), 4),
            }

        summary[arm] = arm_s
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="v1.6 Autonomous Persistent Attention Anchor Suite (5a)")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=str, default=str(RESULTS_DIR / "v16_stage1_autonomous_anchor.json"))
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    if args.workers > 1 and len(seeds) > 1:
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            futs = [ex.submit(run_seed_v16, s, args.steps, args.quick) for s in seeds]
            seed_runs = [f.result() for f in futs]
    else:
        seed_runs = [run_seed_v16(s, args.steps, args.quick) for s in seeds]
    seed_runs.sort(key=lambda r: int(r["seed"]))

    payload = {
        "config": {"seeds": seeds, "steps": args.steps, "quick": args.quick, "snap_every": 32},
        "total_wall_sec": round(time.time() - t0, 2),
        "summary": build_summary(seed_runs),
        "seeds": seed_runs,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_p} ({payload['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
