"""v1.6 H100 Audit (`V16-C1` / Priority `5b`, ~$0.40): Exact Matched Non-Commuting Perturbation Controls
on Saved 124M `4-Role Hybrid` Checkpoints (`s0, s1, s2`).

Directly addresses Section 6 of the v1.5 independent research review:
  "Projecting rotations onto a single axis simultaneously removes directional information and
   noncommutativity. A matched perturbation preserving noncommutativity would help isolate
   their individual contributions."

Implements TWO exact, zero-noise, non-commuting controls matched to `I2b` (`rank1_normpres`):
  1. `M1_swirl` (`matched_noncomm_swirl`):
       w_tilde = |w_hat · u1| * w + (w x u1)
     Guarantees POINTWISE AT EVERY TOKEN:
       - ||w_tilde|| == ||w|| == ||w_I2b||
       - ||w_tilde - w||_2 == ||w_I2b - w||_2
       - d_SO3(R(w_tilde), R(w)) == d_SO3(R(w_I2b), R(w))
     while preserving 3D effective rank and non-commutativity!
  2. `M2_rigid_so3` (`matched_rigid_so3`):
       w_tilde = R(u1, phi_{l,h,n}) w
     Rigid per-block SO(3) rotation around `u1` with angle `phi_{l,h,n}` solved in closed form on the
     disjoint `train_505M.bin` calibration split so E[||R w - w||^2] == E[||w_I2b - w||^2] per block,
     preserving 3D effective rank `er`, pairwise commutator angle `comm_angle_deg`, holonomy divergence,
     and `w · u1` IDENTICALLY to `< 1e-12` (exact Lie-algebra automorphism)!

Usage:
  # 1. Local CPU self-test (verifies all exact mathematical invariants + parity):
  PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/python modal_v16_matched_perturbation_audit.py --local-self-test

  # 2. Run on Modal H100 (~4-6 min, ~$0.40):
  /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_v16_matched_perturbation_audit.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import quat_cayley2, quat_conj, quat_mul
from modal_autopsy_124m import (
    eval_lambada_batched,
    eval_structured_code_fast,
    precompute_python_stratification_masks,
    prepare_lambada_examples,
    project_omega_rank1,
    uncentered_svd_metrics_from_gram,
)
from modal_gauge_124m import (
    H100_RATE_PER_SEC,
    build_bpe_indentation_tables,
    eval_full_disjoint_shard,
    eval_single_doc_16k,
    load_saved_gauge_checkpoint,
)
from modal_v15_hybrid_geometry_audit import (
    collect_true_geometry_stats,
    compute_holonomy_divergence_deg,
    compute_true_nonabelian_step_metrics,
)


# ---------------------------------------------------------------------------
# 1. Exact Matched Non-Commuting Perturbation Operators
# ---------------------------------------------------------------------------


def perturb_omega_matched_swirl(
    omega_na: torch.Tensor,  # (B, H_gr, N_blk, T, 3)
    u1_layer: torch.Tensor,  # (H_gr, N_blk, 3)
) -> torch.Tensor:
    """Pointwise exact-norm, exact-Euclidean, exact-SO(3)-geodesic non-commuting swirl:
        w_tilde = |w_hat · u1| * w + (w x u1).
    Zero division-by-zero singularities; matches `I2b` pointwise in ||w||, ||dw||_2, and d_SO3!
    """
    u = u1_layer.to(device=omega_na.device, dtype=torch.float32)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp(min=1e-12)
    u = u.view(1, omega_na.shape[1], omega_na.shape[2], 1, 3)
    w = omega_na.float()
    norm = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    cos_delta = ((w * u).sum(dim=-1, keepdim=True) / norm.clamp(min=1e-12)).abs().clamp(0.0, 1.0)
    cross = torch.linalg.cross(w, u.expand_as(w), dim=-1)
    out = cos_delta * w + cross
    # Preserve exact zero vectors cleanly
    return torch.where(norm > 1e-12, out, w).to(omega_na.dtype)


def perturb_omega_rigid_so3(
    omega_na: torch.Tensor,  # (B, H_gr, N_blk, T, 3)
    u1_layer: torch.Tensor,  # (H_gr, N_blk, 3)
    phi_layer: torch.Tensor,  # (H_gr, N_blk) radians
) -> torch.Tensor:
    """Exact Rodrigues rotation R(u1, phi) preserving 3D rank, commutators, holonomy, & (w · u1) to < 1e-12!"""
    u = u1_layer.to(device=omega_na.device, dtype=torch.float32)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp(min=1e-12)
    u = u.view(1, omega_na.shape[1], omega_na.shape[2], 1, 3)
    phi = phi_layer.to(device=omega_na.device, dtype=torch.float32).view(1, omega_na.shape[1], omega_na.shape[2], 1, 1)
    c = torch.cos(phi)
    s = torch.sin(phi)
    w = omega_na.float()
    u_dot_w = (u * w).sum(dim=-1, keepdim=True)
    u_cross_w = torch.linalg.cross(u.expand_as(w), w, dim=-1)
    out = w * c + u_cross_w * s + u * (u_dot_w * (1.0 - c))
    return out.to(omega_na.dtype)


def geodesic_step_distance_deg(omega_a: torch.Tensor, omega_b: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) geodesic distance in degrees between Cayley-2 step rotations R(omega_a) and R(omega_b)."""
    qa = quat_cayley2(omega_a.float()).double()
    qb = quat_cayley2(omega_b.float()).double()
    dot = (qa * qb).sum(dim=-1).abs().clamp(0.0, 1.0)
    return (360.0 / math.pi) * torch.acos(dot)


def apply_perturbation_mode(
    omega_na: torch.Tensor,
    mode: str,
    u1_layer: Optional[torch.Tensor] = None,
    phi_layer: Optional[torch.Tensor] = None,
    target_heads: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    if mode == "none":
        return omega_na
    assert u1_layer is not None
    H_gr = omega_na.shape[1]
    t_heads = list(range(H_gr)) if target_heads is None else list(target_heads)
    if len(t_heads) == 0:
        return omega_na

    def _apply(w_sub: torch.Tensor, u_sub: torch.Tensor, p_sub: Optional[torch.Tensor]) -> torch.Tensor:
        if mode == "rank1_normpres":
            return project_omega_rank1(w_sub, u_sub, preserve_norm=True)
        if mode == "matched_swirl":
            return perturb_omega_matched_swirl(w_sub, u_sub)
        if mode == "matched_rigid_so3":
            assert p_sub is not None
            return perturb_omega_rigid_so3(w_sub, u_sub, p_sub)
        raise ValueError(f"Unknown perturbation mode: {mode!r}")

    if len(t_heads) == H_gr:
        return _apply(omega_na, u1_layer, phi_layer)
    out = omega_na.clone()
    for hi in t_heads:
        p_sub = None if phi_layer is None else phi_layer[hi : hi + 1]
        out[:, hi : hi + 1] = _apply(omega_na[:, hi : hi + 1], u1_layer[hi : hi + 1], p_sub)
    return out


# ---------------------------------------------------------------------------
# 2. Forward Wrapper & Disjoint Calibration of (u1, phi_rigid)
# ---------------------------------------------------------------------------


def _make_v16_wrapped_forward(
    attn: GradedGaugeAttention124M,
    layer_idx: int,
    mode: str = "none",
    u1_layer: Optional[torch.Tensor] = None,
    phi_layer: Optional[torch.Tensor] = None,
    target_heads: Optional[Sequence[int]] = None,
    capture_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
) -> Callable[..., Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]]:
    def _wrapped(x: torch.Tensor, return_diagnostics: bool = False):
        B, T, _ = x.shape
        qkv = attn.qkv_compact(x).view(B, T, attn.n_heads, 184)
        g_clk_full, g_na_spin, _ = attn._compute_clocks(x, prev_ema=None)
        clock = torch.cumsum(g_clk_full, dim=-1)
        omega_raw = attn._compute_omega_na(x, g_na_spin)  # (B, H_gr, N_blk, T, 3) fp32
        omega_mod = apply_perturbation_mode(
            omega_raw, mode=mode, u1_layer=u1_layer, phi_layer=phi_layer, target_heads=target_heads
        )
        if capture_fn is not None:
            capture_fn(layer_idx, omega_raw.detach().float(), omega_mod.detach().float())

        g_l_na = fast_cayley_quat_scan(omega_mod)
        eff_split = bool(attn.split_bf16 and qkv.dtype == torch.bfloat16)
        native_vault_dekker = bool(getattr(attn, "vault_lambda", 0.0) > 0.0)
        rot_na_v = attn.role3_mode != "so3_qk_only"
        n_na_v_heads = 1 if attn.role3_mode == "so3_4role_hybrid" else -1

        q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
            qkv, g_l_na, clock, attn.get_lambdas_full(), attn.inv_freq,
            attn.n_vault, attn.n_abelian, attn.n_na_blocks,
            eff_split, native_vault_dekker, rot_na_v, n_na_v_heads,
        )
        if attn.vault_mscale:
            q_64 = attn._apply_vault_mscale(q_64, start_pos=0)
        attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
        out_btd = _graded_out_64_fwd_op(
            attn_out, g_l_na, clock, attn.inv_freq,
            attn.n_vault, attn.n_abelian, attn.n_na_blocks,
            rot_na_v, n_na_v_heads,
        )
        return attn.o_proj(out_btd), None

    return _wrapped


@contextlib.contextmanager
def v16_perturbation_context(
    model: GradedGaugeBPETransformer124M,
    mode: str = "none",
    u1_axes: Optional[torch.Tensor] = None,
    phi_angles: Optional[torch.Tensor] = None,
    target_heads: Optional[Sequence[int]] = None,
    capture_fn: Optional[Callable[[int, torch.Tensor, torch.Tensor], None]] = None,
) -> Iterator[None]:
    saved = []
    try:
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            had = "forward" in attn.__dict__
            prev = attn.__dict__.get("forward", None)
            saved.append((attn, had, prev))
            u1_l = u1_axes[li] if u1_axes is not None else None
            phi_l = phi_angles[li] if phi_angles is not None else None
            attn.forward = _make_v16_wrapped_forward(  # type: ignore[method-assign]
                attn=attn,
                layer_idx=li,
                mode=mode,
                u1_layer=u1_l,
                phi_layer=phi_l,
                target_heads=target_heads,
                capture_fn=capture_fn,
            )
        yield
    finally:
        for attn, had, prev in saved:
            if had:
                attn.__dict__["forward"] = prev
            else:
                attn.__dict__.pop("forward", None)


@torch.no_grad()
def calibrate_u1_and_rigid_phi(
    model: GradedGaugeBPETransformer124M,
    cal_batches: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Strictly on disjoint calibration batches (`train_505M.bin` tail), fit:
      1. Principal axis `u1` `(L, H_gr, N_blk, 3)` via uncentered 3x3 Gram SVD.
      2. Closed-form rigid SO(3) rotation angle `phi_{l,h,n} in [0, pi]` matching exact blockwise
         `I2b` RMS perturbation energy: E[||R(u1, phi) w - w||^2] == E[||w_I2b - w||^2].
    """
    _, u1_axes = collect_true_geometry_stats(model, cal_batches)  # (L, H_gr, N_blk, 3)
    n_layers, n_gr, n_blk, _ = u1_axes.shape

    i2b_sq_sum = torch.zeros((n_layers, n_gr, n_blk), dtype=torch.float64)
    perp_sq_sum = torch.zeros((n_layers, n_gr, n_blk), dtype=torch.float64)

    def _cap(li: int, w_raw: torch.Tensor, _w_mod: torch.Tensor) -> None:
        w64 = w_raw.double().cpu()
        u = u1_axes[li].double().view(1, n_gr, n_blk, 1, 3)
        w_i2b = project_omega_rank1(w_raw.cpu(), u1_axes[li], preserve_norm=True).double()
        i2b_sq_sum[li] += ((w_i2b - w64) ** 2).sum(dim=(0, 3, 4))
        w_par = (w64 * u).sum(dim=-1, keepdim=True) * u
        w_perp = w64 - w_par
        perp_sq_sum[li] += (w_perp ** 2).sum(dim=(0, 3, 4))

    model.eval()
    with v16_perturbation_context(model, mode="none", capture_fn=_cap):
        for xb in cal_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if xb.is_cuda else contextlib.nullcontext():
                model(xb)

    ratio = i2b_sq_sum / (2.0 * perp_sq_sum.clamp(min=1e-12))
    cos_phi = torch.where(perp_sq_sum > 1e-12, (1.0 - ratio).clamp(-1.0, 1.0), torch.ones_like(ratio))
    phi_angles = torch.acos(cos_phi).float()  # (L, H_gr, N_blk) radians

    phi_deg = phi_angles * (180.0 / math.pi)
    meta = {
        "phi_deg_mean_all": round(float(phi_deg.mean().item()), 3),
        "phi_deg_mean_slow_h0": round(float(phi_deg[:, 0].mean().item()), 3),
        "phi_deg_mean_fast_h1": round(float(phi_deg[:, 1].mean().item()), 3),
        "phi_deg_min": round(float(phi_deg.min().item()), 3),
        "phi_deg_max": round(float(phi_deg.max().item()), 3),
    }
    return u1_axes, phi_angles, meta


@torch.no_grad()
def audit_perturbed_geometry_and_match(
    model: GradedGaugeBPETransformer124M,
    batches: List[torch.Tensor],
    mode: str,
    u1_axes: torch.Tensor,
    phi_angles: torch.Tensor,
) -> Dict[str, Any]:
    """Measure realized 3D geometry (`er`, `comm_angle_deg`, `holonomy_div`) AND exact displacement match
    (Euclidean RMS & SO(3) geodesic step angle) against `I2b` on `batches`."""
    n_layers, n_gr, n_blk, _ = u1_axes.shape
    gram = torch.zeros((n_layers, n_gr, n_blk, 3, 3), dtype=torch.float64)
    cang_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    holo_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    step_cnt = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    pair_cnt = torch.zeros((n_layers, n_gr), dtype=torch.float64)

    l2_mod_sq = torch.zeros((n_gr,), dtype=torch.float64)
    l2_i2b_sq = torch.zeros((n_gr,), dtype=torch.float64)
    geo_mod_sum = torch.zeros((n_gr,), dtype=torch.float64)
    geo_i2b_sum = torch.zeros((n_gr,), dtype=torch.float64)
    geo_cnt = torch.zeros((n_gr,), dtype=torch.float64)

    def _cap(li: int, w_raw: torch.Tensor, w_mod: torch.Tensor) -> None:
        wm64 = w_mod.double().cpu()
        wr64 = w_raw.double().cpu()
        wi64 = project_omega_rank1(w_raw.cpu(), u1_axes[li], preserve_norm=True).double()

        gram[li] += torch.einsum("bhnti,bhntj->hnij", wm64, wm64)
        cm = compute_true_nonabelian_step_metrics(wm64)
        hdiv = compute_holonomy_divergence_deg(w_mod.detach()).cpu()
        B, _, _, T, _ = w_mod.shape
        for hi in range(n_gr):
            cang_sum[li, hi] += float(cm["comm_angle_deg"][:, hi].sum().item())
            holo_sum[li, hi] += float(hdiv[:, hi].sum().item())
            step_cnt[li, hi] += float(B * n_blk * T)
            pair_cnt[li, hi] += float(B * n_blk * (T - 1))

            l2_mod_sq[hi] += float(((wm64[:, hi] - wr64[:, hi]) ** 2).sum().item())
            l2_i2b_sq[hi] += float(((wi64[:, hi] - wr64[:, hi]) ** 2).sum().item())

        # Subsample every 8th token for fast exact SO(3) geodesic step displacement audit
        g_mod = geodesic_step_distance_deg(w_mod[:, :, :, ::8].cpu(), w_raw[:, :, :, ::8].cpu())
        g_i2b = geodesic_step_distance_deg(wi64[:, :, :, ::8].float(), w_raw[:, :, :, ::8].cpu())
        for hi in range(n_gr):
            geo_mod_sum[hi] += float(g_mod[:, hi].sum().item())
            geo_i2b_sum[hi] += float(g_i2b[:, hi].sum().item())
            geo_cnt[hi] += float(g_mod[:, hi].numel())

    model.eval()
    with v16_perturbation_context(model, mode=mode, u1_axes=u1_axes, phi_angles=phi_angles, target_heads=None, capture_fn=_cap):
        for xb in batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if xb.is_cuda else contextlib.nullcontext():
                model(xb)

    er = uncentered_svd_metrics_from_gram(gram)["effective_rank"]
    head_names = ["slow_qkv_h0", "fast_qk_h1"] if n_gr == 2 else [f"head_{h}" for h in range(n_gr)]
    per_head: Dict[str, Any] = {}
    for hi, hname in enumerate(head_names):
        rms_mod = math.sqrt(float(l2_mod_sq[hi].item()) / max(1.0, float(step_cnt[:, hi].sum().item())))
        rms_i2b = math.sqrt(float(l2_i2b_sq[hi].item()) / max(1.0, float(step_cnt[:, hi].sum().item())))
        g_m = float(geo_mod_sum[hi].item()) / max(1.0, float(geo_cnt[hi].item()))
        g_i = float(geo_i2b_sum[hi].item()) / max(1.0, float(geo_cnt[hi].item()))
        per_head[hname] = {
            "effective_rank_mean": round(float(er[:, hi].mean().item()), 4),
            "comm_angle_deg_mean": round(float(cang_sum[:, hi].sum().item() / max(1.0, pair_cnt[:, hi].sum().item())), 3),
            "holonomy_div_deg_mean": round(float(holo_sum[:, hi].sum().item() / max(1.0, step_cnt[:, hi].sum().item())), 3),
            "l2_rms_disp": round(rms_mod, 5),
            "l2_rms_ratio_vs_i2b": round(rms_mod / max(1e-12, rms_i2b), 5),
            "geodesic_step_disp_deg": round(g_m, 3),
            "geodesic_disp_ratio_vs_i2b": round(g_m / max(1e-12, g_i), 5),
        }
    return per_head


# ---------------------------------------------------------------------------
# 3. Local CPU Self-Test (Mandatory Pre-Flight Verification)
# ---------------------------------------------------------------------------


def run_local_self_test() -> None:
    print("Running v1.6 Matched Non-Commuting Perturbation CPU Self-Test...", flush=True)
    torch.manual_seed(1601)
    w = 0.8 * torch.randn(4, 2, 6, 32, 3)
    gram = torch.einsum("bhnti,bhntj->hnij", w.double(), w.double())
    u1 = uncentered_svd_metrics_from_gram(gram)["u1"].float()  # (2, 6, 3)

    w_i2b = project_omega_rank1(w, u1, preserve_norm=True)
    w_swirl = perturb_omega_matched_swirl(w, u1)

    # 1. Exact pointwise norm, Euclidean displacement, and SO(3) geodesic step match for M1_swirl!
    n_raw = torch.linalg.vector_norm(w, dim=-1)
    n_sw = torch.linalg.vector_norm(w_swirl, dim=-1)
    d_i2b = torch.linalg.vector_norm(w_i2b - w, dim=-1)
    d_sw = torch.linalg.vector_norm(w_swirl - w, dim=-1)
    g_i2b = geodesic_step_distance_deg(w_i2b, w)
    g_sw = geodesic_step_distance_deg(w_swirl, w)
    assert float((n_raw - n_sw).abs().max().item()) < 1e-5
    assert float((d_i2b - d_sw).abs().max().item()) < 1e-5
    assert float((g_i2b - g_sw).abs().max().item()) < 1e-3

    # Verify M1_swirl preserves high 3D effective rank and commutator angle while I2b collapses both to 1 / 0!
    er_raw = float(uncentered_svd_metrics_from_gram(gram)["effective_rank"].mean().item())
    er_i2b = float(uncentered_svd_metrics_from_gram(torch.einsum("bhnti,bhntj->hnij", w_i2b.double(), w_i2b.double()))["effective_rank"].mean().item())
    er_sw = float(uncentered_svd_metrics_from_gram(torch.einsum("bhnti,bhntj->hnij", w_swirl.double(), w_swirl.double()))["effective_rank"].mean().item())
    cm_i2b = float(compute_true_nonabelian_step_metrics(w_i2b)["comm_angle_deg"].max().item())
    cm_sw = float(compute_true_nonabelian_step_metrics(w_swirl)["comm_angle_deg"].mean().item())
    assert abs(er_i2b - 1.0) < 1e-5 and cm_i2b < 1e-3
    assert er_sw > 2.5 and cm_sw > 15.0
    print(f"  [PASS 1] M1_swirl exact pointwise match (max |dd|={(d_i2b-d_sw).abs().max():.2e}, max |dg|={(g_i2b-g_sw).abs().max():.2e}°) | er: raw={er_raw:.3f}, I2b={er_i2b:.3f}, swirl={er_sw:.3f}, comm_swirl={cm_sw:.2f}°", flush=True)

    # 2. Exact Lie-algebra automorphism & blockwise RMS match for M2_rigid_so3!
    u_exp = u1.double().view(1, 2, 6, 1, 3)
    w_perp = w.double() - (w.double() * u_exp).sum(dim=-1, keepdim=True) * u_exp
    ratio = ((w_i2b.double() - w.double()) ** 2).sum(dim=(0, 3, 4)) / (2.0 * (w_perp ** 2).sum(dim=(0, 3, 4)))
    phi = torch.acos((1.0 - ratio).clamp(-1.0, 1.0)).float()
    w_rig = perturb_omega_rigid_so3(w, u1, phi)

    rms_i2b = ((w_i2b.double() - w.double()) ** 2).sum(dim=(0, 3, 4)).sqrt()
    rms_rig = ((w_rig.double() - w.double()) ** 2).sum(dim=(0, 3, 4)).sqrt()
    assert float((rms_i2b - rms_rig).abs().max().item()) < 1e-4

    er_rig = float(uncentered_svd_metrics_from_gram(torch.einsum("bhnti,bhntj->hnij", w_rig.double(), w_rig.double()))["effective_rank"].mean().item())
    cm_raw = compute_true_nonabelian_step_metrics(w)["comm_angle_deg"]
    cm_rig = compute_true_nonabelian_step_metrics(w_rig)["comm_angle_deg"]
    assert abs(er_rig - er_raw) < 1e-5
    assert float((cm_raw - cm_rig).abs().max().item()) < 1e-3
    print(f"  [PASS 2] M2_rigid_so3 exact Lie automorphism (max |d_rms|={(rms_i2b-rms_rig).abs().max():.2e}, |d_er|={abs(er_rig-er_raw):.2e}, max |d_comm|={(cm_raw-cm_rig).abs().max():.2e}°)", flush=True)

    # 3. Model wrap parity + head-selective isolation on toy 4-Role Hybrid
    cfg = GradedGauge124MConfig(
        vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=1,
        n_na_blocks=15, n_layers=2, base_d_ff=512,
    )
    m = GradedGaugeBPETransformer124M(cfg, arm="split_4role_so3_hybrid_dekker_60_4").eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        lg_ref, _, _ = m(x)
        with v16_perturbation_context(m, mode="none"):
            lg_w, _, _ = m(x)
        assert float((lg_ref - lg_w).abs().max().item()) < 1e-5
        u1_m, phi_m, meta = calibrate_u1_and_rigid_phi(m, [x])
        stats_sw = audit_perturbed_geometry_and_match(m, [x], "matched_swirl", u1_m, phi_m)
        stats_rg = audit_perturbed_geometry_and_match(m, [x], "matched_rigid_so3", u1_m, phi_m)
        assert abs(stats_sw["slow_qkv_h0"]["l2_rms_ratio_vs_i2b"] - 1.0) < 1e-4
        assert abs(stats_rg["slow_qkv_h0"]["l2_rms_ratio_vs_i2b"] - 1.0) < 1e-3
    print(f"  [PASS 3] 4-Role Hybrid parity & calibration verified (phi_deg={meta['phi_deg_mean_all']}°)", flush=True)


# ---------------------------------------------------------------------------
# 4. Modal H100 Remote Entrypoint (`V16-C1`, ~$0.40)
# ---------------------------------------------------------------------------

try:
    import modal

    app = modal.App("gauge-rope-v16-matched-perturbation")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("gauge_rope", "modal_gauge_124m", "modal_autopsy_124m", "modal_v15_hybrid_geometry_audit")
    )

    @app.function(
        gpu="H100",
        timeout=1800,
        volumes={"/cache": data_vol},
        image=image,
    )
    def run_v16_matched_perturbation_audit(
        seeds: Sequence[int] = (0, 1, 2),
        python_mix_frac: float = 0.15,
        steps: int = 7630,
    ) -> Dict[str, Any]:
        import tiktoken
        from datasets import load_dataset

        torch.set_float32_matmul_precision("high")
        t0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")

        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        py_precomp = precompute_python_stratification_masks(code_mm, indent_tables, seq_len=1024, max_chunks=1800)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lambada_examples = prepare_lambada_examples(enc, lambada_rows)
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        def _make_batches(mm: np.memmap, offset: int, n_chunks: int = 32, T_seq: int = 1024, bs: int = 8) -> List[torch.Tensor]:
            arr = np.stack([mm[offset + c * T_seq : offset + (c + 1) * T_seq] for c in range(n_chunks)]).astype(np.int64)
            return [torch.from_numpy(arr[i : i + bs]).cuda() for i in range(0, len(arr), bs)]

        cal_offset = len(train_mm) - 32 * 1024 - 1
        train_cal_batches = _make_batches(train_mm, cal_offset, n_chunks=32)
        fw_val_batches = _make_batches(val_mm, 0, n_chunks=32)
        py_val_batches = _make_batches(code_mm, 0, n_chunks=32)

        mix_tag = f"_py{int(round(python_mix_frac * 100))}"
        ckpt_dir = Path("/cache/gauge_checkpoints")
        print(f"[Init] GPU={torch.cuda.get_device_name(0)} | Loaded shards in {time.time()-t0:.1f}s", flush=True)

        eval_modes = [
            ("baseline", "none", None),
            ("slow_qkv_I2b", "rank1_normpres", [0]),
            ("slow_qkv_M1_swirl", "matched_swirl", [0]),
            ("slow_qkv_M2_rigid_so3", "matched_rigid_so3", [0]),
            ("fast_qk_I2b", "rank1_normpres", [1]),
            ("fast_qk_M1_swirl", "matched_swirl", [1]),
            ("fast_qk_M2_rigid_so3", "matched_rigid_so3", [1]),
            ("both_so3_I2b", "rank1_normpres", [0, 1]),
            ("both_so3_M1_swirl", "matched_swirl", [0, 1]),
            ("both_so3_M2_rigid_so3", "matched_rigid_so3", [0, 1]),
        ]

        per_seed: List[Dict[str, Any]] = []
        for s in seeds:
            ckpt = ckpt_dir / f"split_4role_so3_hybrid_dekker_60_4_124m{mix_tag}_{steps}steps_s{s}.pt"
            assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
            m = load_saved_gauge_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
            assert isinstance(m, GradedGaugeBPETransformer124M)
            m.set_vault_mscale(False, orig_max_len=1024)
            m.eval()

            # Pre-flight bf16 parity gate
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_chk = fw_val_batches[0][:4, :64]
                lg_ref, _, _ = m(x_chk)
                with v16_perturbation_context(m, mode="none"):
                    lg_w, _, _ = m(x_chk)
                err_w = float((lg_ref.float() - lg_w.float()).norm().item() / max(1e-8, lg_ref.float().norm().item()))
                assert err_w < 1e-4, f"GPU bf16 parity failed s{s}: {err_w}"

            # Calibrate u1 and closed-form rigid phi strictly on disjoint train_505M tail
            u1_cal, phi_cal, phi_meta = calibrate_u1_and_rigid_phi(m, train_cal_batches)

            # Audit realized geometry & perturbation match on disjoint val_5M & val_python
            geo_audit: Dict[str, Any] = {"fineweb": {}, "python": {}}
            for gm in ("none", "rank1_normpres", "matched_swirl", "matched_rigid_so3"):
                geo_audit["fineweb"][gm] = audit_perturbed_geometry_and_match(m, fw_val_batches, gm, u1_cal, phi_cal)
                geo_audit["python"][gm] = audit_perturbed_geometry_and_match(m, py_val_batches, gm, u1_cal, phi_cal)

            # Evaluate all 10 conditions across all 6 benchmarks
            cond_res: Dict[str, Any] = {}
            for cname, pmode, theads in eval_modes:
                with v16_perturbation_context(
                    m, mode=pmode, u1_axes=u1_cal, phi_angles=phi_cal, target_heads=theads
                ):
                    fw5 = eval_full_disjoint_shard(m, val_mm, seq_len=1024, device="cuda")
                    wt = eval_full_disjoint_shard(m, wt_tokens, seq_len=1024, device="cuda")
                    lam = eval_lambada_batched(m, lambada_examples, batch_size=32, device="cuda")
                    py = eval_structured_code_fast(m, py_precomp, device="cuda")
                    m.set_vault_mscale(True, orig_max_len=1024)
                    d16 = eval_single_doc_16k(m, docs16k, device="cuda")
                    m.set_vault_mscale(False, orig_max_len=1024)
                cond_res[cname] = {
                    "fw_5M_nll": round(float(fw5["nll_nats"]), 5),
                    "wt103_ppl": round(float(wt["ppl"]), 3),
                    "lambada_ppl": round(float(lam["lambada_ppl"]), 3),
                    "lambada_acc": round(float(lam["lambada_acc"]), 4),
                    "py_all_nll": round(float(py["code_all_nll"]), 5),
                    "py_indent8_nll": round(float(py["code_first_tok_indent8_nll"]), 5),
                    "py_indent12_nll": round(float(py["code_first_tok_indent12_nll"]), 5),
                    "doc16k_q4_vm_nll": round(float(d16["quarter_means_nats"][3]), 5),
                }

            b = cond_res["baseline"]
            print(
                f"[4-Role Hybrid s{s} | phi={phi_meta['phi_deg_mean_all']}°] "
                f"dFW slow(I2b/M1/M2)=({cond_res['slow_qkv_I2b']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['slow_qkv_M1_swirl']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['slow_qkv_M2_rigid_so3']['fw_5M_nll']-b['fw_5M_nll']:+.4f}) | "
                f"fast(I2b/M1/M2)=({cond_res['fast_qk_I2b']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['fast_qk_M1_swirl']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['fast_qk_M2_rigid_so3']['fw_5M_nll']-b['fw_5M_nll']:+.4f}) | "
                f"both(I2b/M1/M2)=({cond_res['both_so3_I2b']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['both_so3_M1_swirl']['fw_5M_nll']-b['fw_5M_nll']:+.4f}/"
                f"{cond_res['both_so3_M2_rigid_so3']['fw_5M_nll']-b['fw_5M_nll']:+.4f})",
                flush=True,
            )
            per_seed.append({
                "seed": s,
                "parity_bf16_rel_err": err_w,
                "calibration_source": "train_505M.bin tail (32x1024, disjoint from all val/test splits)",
                "rigid_phi_meta": phi_meta,
                "perturbed_geometry_audit": geo_audit,
                "conditions": cond_res,
            })
            del m
            torch.cuda.empty_cache()

        # Build 3-seed delta summary
        metrics = ("fw_5M_nll", "wt103_ppl", "lambada_ppl", "py_all_nll", "py_indent12_nll", "doc16k_q4_vm_nll")
        delta_summary: Dict[str, Any] = {}
        for cname, _, _ in eval_modes:
            if cname == "baseline":
                continue
            delta_summary[cname] = {}
            for mk in metrics:
                ds = [ps["conditions"][cname][mk] - ps["conditions"]["baseline"][mk] for ps in per_seed]
                arr = np.asarray(ds, dtype=np.float64)
                delta_summary[cname][mk] = {
                    "mean": round(float(arr.mean()), 5),
                    "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5),
                    "per_seed": [round(float(v), 5) for v in arr],
                }

        wall = time.time() - t0
        return {
            "wall_sec": round(wall, 2),
            "est_usd": round(wall * H100_RATE_PER_SEC, 3),
            "delta_summary": delta_summary,
            "per_seed": per_seed,
        }

    @app.local_entrypoint()
    def modal_main(seeds: str = "0,1,2", out: str = "results/v16_hybrid_matched_perturbation.json") -> None:
        seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
        res = run_v16_matched_perturbation_audit.remote(seeds=seed_list)
        out_p = _REPO_DIR / out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_p} (${res['est_usd']}, {res['wall_sec']}s)", flush=True)

except ImportError:
    pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-self-test", action="store_true")
    args = ap.parse_args()
    if args.local_self_test:
        run_local_self_test()
    else:
        print("Run with `--local-self-test` locally or via `modal run modal_v16_matched_perturbation_audit.py`.")
