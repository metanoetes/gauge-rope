"""Rank #1: Zero-Retrain Causal SO(3) Autopsy & Vault Knockout on 124M Split-Graded Gauge Checkpoint.

Standalone diagnostic & surgical intervention runner for the already-trained 124M checkpoint:
  `/cache/gauge_checkpoints/split_graded_so2_so3_dekker_60_4_124m_7630steps_s0.pt`

Implements:
  - Part A: True Non-Abelian Geometry (uncentered 3D SVD, effective rank, Cayley-2 step angles,
            consecutive-step axis cross-product & SU(2) group commutator, exact vs. Abelianized
            path-order holonomy divergence in degrees, and learned parameter summaries) across
            FineWeb-Edu, Python, and LAMBADA.
  - Part B: Surgical zero-retrain inference knockouts (`I1_zero_so3`, `I2a_rank1_proj`,
            `I2b_rank1_normpres`, `I3_vault_decay` at `lam=5e-4` & `2e-4`, and `I1+I3` 2x2
            decomposition) via a non-destructive forward wrapper context manager.
  - Part C: Vault-decay test on the 100%-frozen-clock 16k KV overwrite recall probe
            (baseline vs. post-hoc `I3` vs. 400-step probe trained WITH `I3` active).
  - Mandatory `--local-self-test` mode verifying all 5+ mathematical invariants on CPU before Modal.

Usage:
  # 1. Mandatory local CPU unit tests:
  /Users/peterwei/wokshop/state-gated-rope/.venv/bin/python modal_autopsy_124m.py --local-self-test

  # 2. Run full H100 autopsy (~3-5 min, ~$0.25-$0.35):
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_autopsy_124m.py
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
import torch.nn as nn
import torch.nn.functional as F

from gauge_rope.gauge_124m import (
    Q_SCALE_60_TO_64,
    S_BF16_64,
    Z_SCALE_64,
)
from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import (
    quat_cayley2,
    quat_conj,
    quat_mul,
    quat_normalize,
)
from modal_gauge_124m import (
    GAUGE_CLOCK_PARAM_SUBSTRINGS,
    H100_RATE_PER_SEC,
    build_124m_model,
    build_bpe_indentation_tables,
    build_bpe_kv_overwrite_batch,
    eval_full_disjoint_shard,
    eval_lambada_openai,
    eval_per_position_lm_loss,
    eval_single_doc_16k,
    eval_structured_code_stratified,
    evaluate_bpe_long_context_kv,
    evaluate_lm_loss_131m,
    freeze_all_gauge_clock_and_decay_parameters,
    load_saved_gauge_checkpoint,
    run_frozen_clock_probe_and_long_kv_eval,
)


DEFAULT_CKPT_PATH = "/cache/gauge_checkpoints/split_graded_so2_so3_dekker_60_4_124m_7630steps_s0.pt"
DEFAULT_VOL_RESULT_PATH = "/cache/gauge_results/autopsy_split_graded_124m_s0.json"
DEFAULT_LOCAL_RESULT_PATH = _REPO_DIR / "results" / "autopsy_split_graded_124m_s0.json"


# ---------------------------------------------------------------------------
# 1. Non-Destructive Intervention Wrapper / Context Manager
# ---------------------------------------------------------------------------


def apply_vault_dekker_decay_60_4(
    q_64: torch.Tensor,
    k_64: torch.Tensor,
    n_vault: int,
    lam_vault: float,
    eff_split: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inject exact Paper-1 `60+4` Dekker helical damping onto pure-NoPE vault heads (`h = 0..n_vault-1`).

    Uses `clock_v = arange(1, T + 1)` and exact constants (`S_BF16_64`, `Z_SCALE_64`) so that
    `dot(q_64[t, 60:64], k_64[s, 60:64]) / sqrt(64) == -lam_vault * (t - s)`.
    Autograd-safe (allocates fresh clones before writing `60:64` so `_graded_qkv_60_4_fwd_op`
    outputs are never mutated in-place).
    """
    if lam_vault <= 0.0 or n_vault <= 0:
        return q_64, k_64
    T = q_64.shape[2]
    c_v = torch.arange(1, T + 1, device=q_64.device, dtype=torch.float32)
    z_full = (float(lam_vault) * c_v) * Z_SCALE_64
    if eff_split:
        z_hi = z_full.to(torch.bfloat16).float()
        z_lo = (z_full - z_hi).to(torch.bfloat16).float()
    else:
        z_hi = z_full
        z_lo = torch.zeros_like(z_full)
    s_t = torch.full_like(z_hi, S_BF16_64)
    q_dec = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1).to(q_64.dtype).view(1, 1, T, 4)
    k_dec = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1).to(k_64.dtype).view(1, 1, T, 4)
    q_out = q_64.clone()
    k_out = k_64.clone()
    q_out[:, :n_vault, :, 60:64] = q_dec
    k_out[:, :n_vault, :, 60:64] = k_dec
    return q_out, k_out


def project_omega_rank1(
    omega_na: torch.Tensor,
    u1_layer: torch.Tensor,
    preserve_norm: bool = False,
) -> torch.Tensor:
    """Project `omega_na` `(B, H_gr, N_blk, T, 3)` onto fixed per-block unit axis `u1_layer` `(H_gr, N_blk, 3)`.

    - `preserve_norm=False` (`I2a`): `omega -> (omega · u1) * u1`.
    - `preserve_norm=True`  (`I2b`): `omega -> sign(omega · u1) * ||omega|| * u1` (with `sign(0) = +1`).
    """
    u = u1_layer.to(device=omega_na.device, dtype=torch.float32)
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp(min=1e-12)
    u = u.view(1, omega_na.shape[1], omega_na.shape[2], 1, 3)
    proj = (omega_na * u).sum(dim=-1, keepdim=True)
    if not preserve_norm:
        return proj * u
    sgn = torch.where(proj >= 0.0, torch.ones_like(proj), -torch.ones_like(proj))
    norm = torch.linalg.vector_norm(omega_na, dim=-1, keepdim=True)
    return (sgn * norm) * u


def _make_wrapped_attn_forward(
    attn: GradedGaugeAttention124M,
    layer_idx: int,
    so3_mode: str = "none",
    u1_layer: Optional[torch.Tensor] = None,
    lam_vault: float = 0.0,
    capture_omega_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
    capture_gl_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Callable[..., Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]]:
    """Build an exact drop-in replacement forward for `GradedGaugeAttention124M` with optional interventions."""
    if so3_mode not in ("none", "zero", "rank1_proj", "rank1_normpres"):
        raise ValueError(f"Unknown so3_mode={so3_mode!r}")
    if so3_mode in ("rank1_proj", "rank1_normpres") and u1_layer is None:
        raise ValueError(f"so3_mode={so3_mode!r} requires u1_layer")

    def _wrapped_forward(
        x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x.shape
        qkv = attn.qkv_compact(x).view(B, T, attn.n_heads, 184)
        if attn.split_bf16 and (x.dtype == torch.float16 or qkv.dtype == torch.float16):
            raise ValueError("Dekker 60+4 requires bf16 or fp32.")

        g_clk_full, g_na_spin, _ = attn._compute_clocks(x, prev_ema=None)
        clock = torch.cumsum(g_clk_full, dim=-1)  # (B, H, T) fp32

        omega_na = attn._compute_omega_na(x, g_na_spin)  # (B, H_graded, N_NA_BLOCKS, T, 3) fp32
        if so3_mode == "rank1_proj":
            assert u1_layer is not None
            omega_na = project_omega_rank1(omega_na, u1_layer, preserve_norm=False)
        elif so3_mode == "rank1_normpres":
            assert u1_layer is not None
            omega_na = project_omega_rank1(omega_na, u1_layer, preserve_norm=True)

        if capture_omega_fn is not None:
            capture_omega_fn(layer_idx, omega_na.detach().float())

        if so3_mode == "zero":
            g_l_na = torch.zeros(
                (B, attn.n_graded, attn.n_na_blocks, T, 4),
                device=x.device,
                dtype=torch.float32,
            )
            g_l_na[..., 0] = 1.0
        else:
            g_l_na = fast_cayley_quat_scan(omega_na)

        if capture_gl_fn is not None:
            capture_gl_fn(layer_idx, g_l_na.detach().float())

        eff_split = bool(attn.split_bf16 and qkv.dtype == torch.bfloat16)
        native_vault_dekker = bool(getattr(attn, "vault_lambda", 0.0) > 0.0)
        q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
            qkv,
            g_l_na,
            clock,
            attn.get_lambdas_full(),
            attn.inv_freq,
            attn.n_vault,
            attn.n_abelian,
            attn.n_na_blocks,
            eff_split,
            native_vault_dekker,
        )
        if lam_vault > 0.0 and attn.n_vault > 0:
            q_64, k_64 = apply_vault_dekker_decay_60_4(
                q_64, k_64, n_vault=attn.n_vault, lam_vault=lam_vault, eff_split=eff_split
            )
        if attn.vault_mscale:
            q_64 = attn._apply_vault_mscale(q_64, start_pos=0)

        attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
        out_btd = _graded_out_64_fwd_op(
            attn_out,
            g_l_na,
            clock,
            attn.inv_freq,
            attn.n_vault,
            attn.n_abelian,
            attn.n_na_blocks,
        )

        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            n_slow = max(1, attn.n_graded // 2)
            diag = {
                "g": g_clk_full[:, attn.n_vault :].detach(),
                "g_clk": g_clk_full.detach(),
                "g_na_spin": g_na_spin.detach(),
                "clock": clock.detach(),
                "i_axis_mag": omega_na[..., 0].abs().mean().detach(),
                "jk_nonabelian_mag": omega_na[..., 1:3].abs().mean().detach(),
                "i_slow_mag": omega_na[:, :n_slow, :, :, 0].abs().mean().detach(),
                "jk_slow_mag": omega_na[:, :n_slow, :, :, 1:3].abs().mean().detach(),
            }
        return attn.o_proj(out_btd), diag

    return _wrapped_forward


@contextlib.contextmanager
def graded_intervention_context(
    model: GradedGaugeBPETransformer124M,
    so3_mode: str = "none",
    u1_axes: Optional[torch.Tensor] = None,
    lam_vault: float = 0.0,
    capture_omega_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
    capture_gl_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Iterator[None]:
    """Temporarily wrap all 12 `GradedGaugeAttention124M.forward` methods without mutating model weights."""
    saved: List[Tuple[nn.Module, bool, Any]] = []
    try:
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            had_attr = "forward" in attn.__dict__
            prev_val = attn.__dict__.get("forward", None)
            saved.append((attn, had_attr, prev_val))
            u1_l = u1_axes[li] if u1_axes is not None else None
            attn.forward = _make_wrapped_attn_forward(  # type: ignore[method-assign]
                attn=attn,
                layer_idx=li,
                so3_mode=so3_mode,
                u1_layer=u1_l,
                lam_vault=lam_vault,
                capture_omega_fn=capture_omega_fn,
                capture_gl_fn=capture_gl_fn,
            )
        yield
    finally:
        for attn, had_attr, prev_val in saved:
            if had_attr:
                attn.__dict__["forward"] = prev_val
            else:
                attn.__dict__.pop("forward", None)


# ---------------------------------------------------------------------------
# 2. Part A: True Non-Abelian Geometry Math Helpers
# ---------------------------------------------------------------------------


def uncentered_svd_metrics_from_gram(gram_3x3: torch.Tensor) -> Dict[str, Any]:
    """Compute exact uncentered 3D SVD metrics from `M = Omega^T Omega` `(..., 3, 3)` in fp64.

    Returns dict with `rank23_energy`, `effective_rank`, `s2_over_s1`, `s3_over_s1`,
    `u1` (top-1 unit axis `(..., 3)`), and `sigma_sq` `(..., 3)` in descending order.
    """
    m64 = 0.5 * (gram_3x3.double() + gram_3x3.double().transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(m64)  # ascending order
    lam = torch.flip(eigvals.clamp(min=0.0), dims=[-1])  # (..., 3): lam1 >= lam2 >= lam3 >= 0
    u1 = eigvecs[..., :, -1]  # (..., 3) top eigenvector
    # Canonicalize sign of u1 deterministically (largest-magnitude component positive)
    max_idx = u1.abs().argmax(dim=-1, keepdim=True)
    max_val = u1.gather(-1, max_idx)
    u1 = torch.where(max_val < 0.0, -u1, u1)
    u1 = u1 / torch.linalg.vector_norm(u1, dim=-1, keepdim=True).clamp(min=1e-12)

    total = lam.sum(dim=-1).clamp(min=1e-30)
    p = lam / total.unsqueeze(-1)
    rank23_energy = (lam[..., 1] + lam[..., 2]) / total
    entropy = -torch.where(p > 1e-30, p * torch.log(p.clamp(min=1e-30)), torch.zeros_like(p)).sum(dim=-1)
    effective_rank = torch.exp(entropy)

    lam1 = lam[..., 0].clamp(min=1e-30)
    s2_over_s1 = torch.sqrt((lam[..., 1] / lam1).clamp(min=0.0))
    s3_over_s1 = torch.sqrt((lam[..., 2] / lam1).clamp(min=0.0))
    return {
        "rank23_energy": rank23_energy,
        "effective_rank": effective_rank,
        "s2_over_s1": s2_over_s1,
        "s3_over_s1": s3_over_s1,
        "u1": u1.float(),
        "sigma_sq": lam,
    }


def compute_cayley2_step_angles_deg(omega_na: torch.Tensor) -> torch.Tensor:
    """Single-step SO(3) rotation angle in degrees under `quat_cayley2`: `(180/pi) * 4 * arctan(||w|| / 2)`."""
    r = torch.linalg.vector_norm(omega_na.double(), dim=-1)
    return (180.0 / math.pi) * 4.0 * torch.atan(0.5 * r)


def compute_consecutive_commutator_metrics(
    omega_na: torch.Tensor, norm_eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute consecutive-step axis `|sin|` (with mask) and exact unit-quaternion commutator norm.

    Args:
        omega_na: `(..., T, 3)` tensor.
    Returns:
        abs_sin: `(..., T-1)` `||w_t x w_{t-1}|| / (||w_t|| * ||w_{t-1}|| + 1e-8)` (fp64)
        valid_mask: `(..., T-1)` bool where both `||w_t|| >= norm_eps` and `||w_{t-1}|| >= norm_eps`
        quat_comm_norm: `(..., T-1)` `||u_t (*) u_{t-1} (*) u_t* (*) u_{t-1}* - (1,0,0,0)||_2` (fp64)
    """
    w = omega_na.double()
    w_prev = w[..., :-1, :]
    w_curr = w[..., 1:, :]

    n_prev = torch.linalg.vector_norm(w_prev, dim=-1)
    n_curr = torch.linalg.vector_norm(w_curr, dim=-1)
    valid_mask = (n_prev >= norm_eps) & (n_curr >= norm_eps)

    cross = torch.linalg.cross(w_curr, w_prev, dim=-1)
    cross_norm = torch.linalg.vector_norm(cross, dim=-1)
    abs_sin = (cross_norm / (n_curr * n_prev + 1e-8)).clamp(0.0, 1.0)

    u_curr = quat_cayley2(w_curr)
    u_prev = quat_cayley2(w_prev)
    comm = quat_mul(quat_mul(quat_mul(u_curr, u_prev), quat_conj(u_curr)), quat_conj(u_prev))
    ident = torch.zeros_like(comm)
    ident[..., 0] = 1.0
    quat_comm_norm = torch.linalg.vector_norm(comm - ident, dim=-1)
    return abs_sin, valid_mask, quat_comm_norm


def compute_abelianized_holonomy_divergence_deg(
    omega_na: torch.Tensor,
    g_exact: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact vs. Abelianized path-order SO(3) geodesic divergence in degrees on `(..., T, 3)` -> `(..., T)`.

    - Exact causal product: `G_t = fast_cayley_quat_scan(omega_na)` (if `g_exact` not passed).
    - Exact Lie-algebra step axis-angle vector:
        `theta_t = (4 * arctan(||w_t||/2) / ||w_t||) * w_t`
      (smooth Taylor branch `2 - ||w_t||^2 / 6` for `||w_t|| < 1e-4` so `w_t = 0` is exact).
    - Causal Abelian sum `Theta_t = cumsum(theta_t, dim=-2)`, mapped to exact `SU(2)` quaternion:
        `G_t_abel = (cos(||Theta_t|| / 2), sin(||Theta_t|| / 2) * Theta_t / ||Theta_t||)`.
    - Exact `SO(3)` geodesic angle `2 * atan2(||Im(G_t (*) G_t_abel*)||, |Re(G_t (*) G_t_abel*)|) * 180 / pi`,
      which is mathematically identical to `2 * arccos(clamp(|<G_t, G_t_abel>|, 0, 1)) * 180 / pi`
      without `arccos(1 - eps)` precision loss near `0°`.
    """
    if g_exact is None:
        g_exact = fast_cayley_quat_scan(omega_na.float())
    g_ex = quat_normalize(g_exact.double(), eps=1e-12)

    w = omega_na.double()
    r_sq = (w * w).sum(dim=-1, keepdim=True)
    small_w = r_sq < 1e-8
    r_safe = torch.sqrt(torch.where(small_w, torch.ones_like(r_sq), r_sq))
    scale_w = torch.where(
        small_w,
        2.0 - r_sq / 6.0 + (r_sq * r_sq) / 40.0,
        4.0 * torch.atan(0.5 * r_safe) / r_safe,
    )
    theta_t = scale_w * w  # (..., T, 3)
    big_theta = torch.cumsum(theta_t, dim=-2)  # (..., T, 3)

    th_sq = (big_theta * big_theta).sum(dim=-1, keepdim=True)
    small_th = th_sq < 1e-8
    th_safe = torch.sqrt(torch.where(small_th, torch.ones_like(th_sq), th_sq))
    half_th = 0.5 * th_safe
    cos_h = torch.where(small_th, 1.0 - th_sq / 8.0 + (th_sq * th_sq) / 384.0, torch.cos(half_th))
    sinc_h = torch.where(
        small_th,
        0.5 - th_sq / 48.0 + (th_sq * th_sq) / 3840.0,
        torch.sin(half_th) / th_safe,
    )
    g_abel = torch.cat([cos_h, sinc_h * big_theta], dim=-1)
    g_abel = quat_normalize(g_abel, eps=1e-12)

    q_rel = quat_mul(g_ex, quat_conj(g_abel))
    re_abs = q_rel[..., 0].abs()
    im_norm = torch.linalg.vector_norm(q_rel[..., 1:], dim=-1)
    angle_rad = 2.0 * torch.atan2(im_norm, re_abs)
    return angle_rad * (180.0 / math.pi)


def _quantiles_dict(vals: np.ndarray) -> Dict[str, float]:
    q = np.quantile(vals, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "min": round(float(q[0]), 4),
        "p25": round(float(q[1]), 4),
        "median": round(float(q[2]), 4),
        "p75": round(float(q[3]), 4),
        "max": round(float(q[4]), 4),
    }


@torch.no_grad()
def fit_rank1_calibration_axes(
    model: GradedGaugeBPETransformer124M,
    cal_tokens: np.ndarray,
    n_chunks: int = 32,
    seq_len: int = 1024,
    batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Fit uncentered top-1 3D axes `u1` `(n_layers, n_graded, n_na_blocks, 3)` on disjoint FineWeb chunks."""
    model.eval()
    L = model.cfg.n_layers
    H_gr = model.blocks[0].attn.n_graded
    N_blk = model.blocks[0].attn.n_na_blocks
    grams = torch.zeros((L, H_gr, N_blk, 3, 3), dtype=torch.float64, device=device)

    def _cap(li: int, om: torch.Tensor) -> None:
        # om: (B, H_gr, N_blk, T, 3) -> Gram (H_gr, N_blk, 3, 3)
        w = om.double()
        grams[li] += torch.einsum("bhnti,bhntj->hnij", w, w)

    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with graded_intervention_context(model, so3_mode="none", capture_omega_fn=_cap):
        for i in range(0, n_chunks, batch_size):
            b_end = min(n_chunks, i + batch_size)
            xs = np.stack([cal_tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
            x = torch.from_numpy(xs).to(device)
            with amp:
                model(x, last_only=True)

    svd = uncentered_svd_metrics_from_gram(grams.cpu())
    u1_axes = svd["u1"]  # (L, H_gr, N_blk, 3) fp32 on CPU
    meta = {
        "n_chunks": n_chunks,
        "seq_len": seq_len,
        "n_tokens": n_chunks * seq_len,
        "global_rank23_energy": round(float(svd["rank23_energy"].mean().item()), 4),
        "global_effective_rank": round(float(svd["effective_rank"].mean().item()), 4),
    }
    return u1_axes, meta


@torch.no_grad()
def run_part_a_dataset_geometry(
    model: GradedGaugeBPETransformer124M,
    sequences: Sequence[np.ndarray],
    dataset_name: str,
    u1_cal_axes: Optional[torch.Tensor] = None,
    batch_size: int = 8,
    holonomy_steps: Sequence[int] = (16, 64, 256, 1023),
    device: str = "cuda",
) -> Dict[str, Any]:
    """Collect exact Part A non-Abelian geometry across all 12 layers x 4 heads x 5 blocks."""
    model.eval()
    L = model.cfg.n_layers
    H_gr = model.blocks[0].attn.n_graded
    N_blk = model.blocks[0].attn.n_na_blocks
    n_slow = max(1, H_gr // 2)

    grams = torch.zeros((L, H_gr, N_blk, 3, 3), dtype=torch.float64, device=device)
    sin_sum = torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device)
    sin_cnt = torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device)
    pair_cnt = torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device)
    qcomm_sum = torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device)
    angle_chunks: List[List[torch.Tensor]] = [[] for _ in range(L)]

    hol_sums: Dict[int, torch.Tensor] = {
        t: torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device) for t in holonomy_steps
    }
    hol_cnts: Dict[int, int] = {t: 0 for t in holonomy_steps}
    hol_final_sum = torch.zeros((L, H_gr, N_blk), dtype=torch.float64, device=device)
    hol_final_cnt = 0

    # Check if all sequences share identical length (e.g. FineWeb/Python 32x1024)
    seq_lens = [len(s) for s in sequences]
    fixed_len = len(set(seq_lens)) == 1
    active_lengths: List[int] = []

    def _cap(li: int, om: torch.Tensor) -> None:
        # om: (B, H_gr, N_blk, T, 3) fp32 on device
        B_cur, _, _, T_cur, _ = om.shape
        if fixed_len:
            w = om.double()
            grams[li] += torch.einsum("bhnti,bhntj->hnij", w, w)
            ang = compute_cayley2_step_angles_deg(om).float()  # (B, H_gr, N_blk, T)
            angle_chunks[li].append(ang.permute(1, 2, 0, 3).reshape(H_gr, N_blk, -1).cpu())

            abs_sin, vmask, qcomm = compute_consecutive_commutator_metrics(om)
            sin_sum[li] += torch.where(vmask, abs_sin, torch.zeros_like(abs_sin)).sum(dim=(0, 3))
            sin_cnt[li] += vmask.double().sum(dim=(0, 3))
            pair_cnt[li] += float(B_cur * max(0, T_cur - 1))
            qcomm_sum[li] += qcomm.sum(dim=(0, 3))

            hol_deg = compute_abelianized_holonomy_divergence_deg(om)  # (B, H_gr, N_blk, T)
            for t_step in holonomy_steps:
                if t_step < T_cur:
                    hol_sums[t_step][li] += hol_deg[:, :, :, t_step].sum(dim=0)
                    if li == 0:
                        hol_cnts[t_step] += B_cur
            hol_final_sum[li] += hol_deg[:, :, :, T_cur - 1].sum(dim=0)
            if li == 0:
                nonlocal hol_final_cnt
                hol_final_cnt += B_cur
        else:
            # Variable-length sequences (LAMBADA): process each item's exact unpadded prefix `0..L_b`
            for bi, l_b in enumerate(active_lengths):
                om_b = om[bi : bi + 1, :, :, :l_b, :]
                w = om_b.double()
                grams[li] += torch.einsum("bhnti,bhntj->hnij", w, w)
                ang = compute_cayley2_step_angles_deg(om_b).float()
                angle_chunks[li].append(ang.squeeze(0).cpu())  # (H_gr, N_blk, l_b)
                if l_b > 1:
                    abs_sin, vmask, qcomm = compute_consecutive_commutator_metrics(om_b)
                    sin_sum[li] += torch.where(vmask, abs_sin, torch.zeros_like(abs_sin)).sum(dim=(0, 3))
                    sin_cnt[li] += vmask.double().sum(dim=(0, 3))
                    pair_cnt[li] += float(l_b - 1)
                    qcomm_sum[li] += qcomm.sum(dim=(0, 3))
                hol_deg = compute_abelianized_holonomy_divergence_deg(om_b)
                for t_step in holonomy_steps:
                    if t_step < l_b:
                        hol_sums[t_step][li] += hol_deg[0, :, :, t_step]
                        if li == 0:
                            hol_cnts[t_step] += 1
                hol_final_sum[li] += hol_deg[0, :, :, l_b - 1]
                if li == 0:
                    hol_final_cnt += 1

    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with graded_intervention_context(model, so3_mode="none", capture_omega_fn=_cap):
        if fixed_len:
            for i in range(0, len(sequences), batch_size):
                chunk = sequences[i : i + batch_size]
                x = torch.from_numpy(np.stack(chunk).astype(np.int64)).to(device)
                with amp:
                    model(x, last_only=True)
        else:
            # Group variable-length sequences in batches of `batch_size` with right-padding (causal invariant!)
            for i in range(0, len(sequences), batch_size):
                chunk = sequences[i : i + batch_size]
                active_lengths = [len(s) for s in chunk]
                max_l = max(active_lengths)
                x_pad = np.zeros((len(chunk), max_l), dtype=np.int64)
                for bi, s in enumerate(chunk):
                    x_pad[bi, : len(s)] = s
                x = torch.from_numpy(x_pad).to(device)
                with amp:
                    model(x, last_only=True)

    svd = uncentered_svd_metrics_from_gram(grams.cpu())
    rank23 = svd["rank23_energy"].numpy()      # (L, H_gr, N_blk)
    eff_rank = svd["effective_rank"].numpy()   # (L, H_gr, N_blk)
    s2_s1 = svd["s2_over_s1"].numpy()
    s3_s1 = svd["s3_over_s1"].numpy()
    u1_ds = svd["u1"]                          # (L, H_gr, N_blk, 3)

    sin_mean = (sin_sum / sin_cnt.clamp(min=1.0)).cpu().numpy()
    masked_frac = (1.0 - (sin_cnt / pair_cnt.clamp(min=1.0))).cpu().numpy()
    qcomm_mean = (qcomm_sum / pair_cnt.clamp(min=1.0)).cpu().numpy()

    hol_means: Dict[str, Optional[np.ndarray]] = {}
    for t_step in holonomy_steps:
        if hol_cnts[t_step] > 0:
            hol_means[str(t_step)] = (hol_sums[t_step] / float(hol_cnts[t_step])).cpu().numpy()
        else:
            hol_means[str(t_step)] = None
    hol_final_mean = (hol_final_sum / max(1, hol_final_cnt)).cpu().numpy()

    # Step rotation angle statistics (mean, p50, p90) per layer/head/block
    phi_mean = np.zeros((L, H_gr, N_blk), dtype=np.float64)
    phi_p50 = np.zeros((L, H_gr, N_blk), dtype=np.float64)
    phi_p90 = np.zeros((L, H_gr, N_blk), dtype=np.float64)
    layer_phi_all_means: List[float] = []
    layer_phi_all_p50: List[float] = []
    layer_phi_all_p90: List[float] = []
    all_layer_phis: List[torch.Tensor] = []

    for li in range(L):
        # concat along token dim -> (H_gr, N_blk, N_tok)
        a_cat = torch.cat(angle_chunks[li], dim=-1)
        all_layer_phis.append(a_cat.reshape(-1))
        a_np = a_cat.numpy()
        phi_mean[li] = a_np.mean(axis=-1)
        phi_p50[li] = np.quantile(a_np, 0.50, axis=-1)
        phi_p90[li] = np.quantile(a_np, 0.90, axis=-1)
        layer_phi_all_means.append(float(a_np.mean()))
        layer_phi_all_p50.append(float(np.quantile(a_np, 0.50)))
        layer_phi_all_p90.append(float(np.quantile(a_np, 0.90)))

    global_phi_flat = torch.cat(all_layer_phis, dim=0).numpy()

    # Optional axis alignment vs FineWeb calibration u1
    u1_align_abs_cos: Optional[np.ndarray] = None
    if u1_cal_axes is not None:
        u1_align_abs_cos = (u1_ds * u1_cal_axes).sum(dim=-1).abs().numpy()  # (L, H_gr, N_blk)

    def _agg_slice(sl: slice) -> Dict[str, Any]:
        h_out: Dict[str, Any] = {}
        for t_step in holonomy_steps:
            arr = hol_means[str(t_step)]
            h_out[f"t{t_step}"] = round(float(arr[:, sl, :].mean()), 3) if arr is not None else None
        h_out["final_tok"] = round(float(hol_final_mean[:, sl, :].mean()), 3)
        res = {
            "rank23_energy": round(float(rank23[:, sl, :].mean()), 4),
            "effective_rank": round(float(eff_rank[:, sl, :].mean()), 4),
            "s2_over_s1": round(float(s2_s1[:, sl, :].mean()), 4),
            "s3_over_s1": round(float(s3_s1[:, sl, :].mean()), 4),
            "phi_deg_mean": round(float(phi_mean[:, sl, :].mean()), 3),
            "phi_deg_p50_blkmean": round(float(phi_p50[:, sl, :].mean()), 3),
            "phi_deg_p90_blkmean": round(float(phi_p90[:, sl, :].mean()), 3),
            "axis_cross_abs_sin": round(float(sin_mean[:, sl, :].mean()), 4),
            "quat_commutator_norm": round(float(qcomm_mean[:, sl, :].mean()), 5),
            "holonomy_deg": h_out,
        }
        if u1_align_abs_cos is not None:
            res["u1_cal_abs_cos"] = round(float(u1_align_abs_cos[:, sl, :].mean()), 4)
        return res

    per_layer: List[Dict[str, Any]] = []
    for li in range(L):
        h_l: Dict[str, Any] = {}
        for t_step in holonomy_steps:
            arr = hol_means[str(t_step)]
            h_l[f"t{t_step}"] = round(float(arr[li].mean()), 3) if arr is not None else None
        h_l["final_tok"] = round(float(hol_final_mean[li].mean()), 3)

        per_head_l: List[Dict[str, Any]] = []
        for hi in range(H_gr):
            per_head_l.append(
                {
                    "head_graded_idx": hi,
                    "head_model_idx": model.cfg.n_vault + model.cfg.n_abelian + hi,
                    "role": "slow" if hi < n_slow else "fast",
                    "rank23_energy": round(float(rank23[li, hi].mean()), 4),
                    "effective_rank": round(float(eff_rank[li, hi].mean()), 4),
                    "s2_over_s1": round(float(s2_s1[li, hi].mean()), 4),
                    "s3_over_s1": round(float(s3_s1[li, hi].mean()), 4),
                    "phi_deg_mean": round(float(phi_mean[li, hi].mean()), 3),
                    "axis_cross_abs_sin": round(float(sin_mean[li, hi].mean()), 4),
                    "quat_commutator_norm": round(float(qcomm_mean[li, hi].mean()), 5),
                    "holonomy_final_deg": round(float(hol_final_mean[li, hi].mean()), 3),
                    "block_rank23_energy": [round(float(x), 4) for x in rank23[li, hi].tolist()],
                }
            )

        row_l: Dict[str, Any] = {
            "layer": li,
            "clock_mode": model.blocks[li].attn.clock_mode,
            "rank23_energy": round(float(rank23[li].mean()), 4),
            "rank23_energy_slow": round(float(rank23[li, :n_slow].mean()), 4),
            "rank23_energy_fast": round(float(rank23[li, n_slow:].mean()), 4),
            "effective_rank": round(float(eff_rank[li].mean()), 4),
            "s2_over_s1": round(float(s2_s1[li].mean()), 4),
            "s3_over_s1": round(float(s3_s1[li].mean()), 4),
            "phi_deg_mean": round(layer_phi_all_means[li], 3),
            "phi_deg_p50": round(layer_phi_all_p50[li], 3),
            "phi_deg_p90": round(layer_phi_all_p90[li], 3),
            "axis_cross_abs_sin": round(float(sin_mean[li].mean()), 4),
            "axis_cross_masked_frac": round(float(masked_frac[li].mean()), 5),
            "quat_commutator_norm": round(float(qcomm_mean[li].mean()), 5),
            "holonomy_deg": h_l,
            "per_head": per_head_l,
        }
        if u1_align_abs_cos is not None:
            row_l["u1_cal_abs_cos"] = round(float(u1_align_abs_cos[li].mean()), 4)
        per_layer.append(row_l)

    global_summary = _agg_slice(slice(None))
    global_summary["phi_deg_p50_exact"] = round(float(np.quantile(global_phi_flat, 0.50)), 3)
    global_summary["phi_deg_p90_exact"] = round(float(np.quantile(global_phi_flat, 0.90)), 3)
    global_summary["axis_cross_masked_frac"] = round(float(masked_frac.mean()), 5)
    global_summary["rank23_block_quantiles_240"] = _quantiles_dict(rank23.reshape(-1))
    global_summary["effective_rank_block_quantiles_240"] = _quantiles_dict(eff_rank.reshape(-1))
    global_summary["phi_deg_mean_block_quantiles_240"] = _quantiles_dict(phi_mean.reshape(-1))
    global_summary["holonomy_counts"] = {f"t{t}": int(hol_cnts[t]) for t in holonomy_steps}

    return {
        "dataset": dataset_name,
        "n_sequences": len(sequences),
        "total_tokens": int(sum(seq_lens)),
        "min_seq_len": int(min(seq_lens)),
        "max_seq_len": int(max(seq_lens)),
        "global": global_summary,
        "slow_heads_h0_h1": _agg_slice(slice(0, n_slow)),
        "fast_heads_h2_h3": _agg_slice(slice(n_slow, H_gr)),
        "per_layer": per_layer,
    }


@torch.no_grad()
def summarize_learned_parameters(model: GradedGaugeBPETransformer124M) -> List[Dict[str, Any]]:
    """Extract learned lambdas, gammas, kappas, eps_ab, eps_na, u_proj biases, and axis_proj Frobenius norms."""
    rows: List[Dict[str, Any]] = []
    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        lams = attn.get_lambdas_full().detach().cpu().tolist()
        gammas = attn.get_gammas()
        eps_ab, eps_na = attn._get_eps_active()
        # axis_proj.weight: (n_graded * n_na_blocks * 3, d_model)
        w_ax = attn.axis_proj.weight.detach().float().view(attn.n_graded, attn.n_na_blocks, 3, attn.d_model)
        head_frob = torch.linalg.vector_norm(w_ax.reshape(attn.n_graded, -1), dim=-1).cpu().tolist()
        block_frob = torch.linalg.vector_norm(w_ax.reshape(attn.n_graded, attn.n_na_blocks, -1), dim=-1).cpu().tolist()
        total_frob = float(torch.linalg.vector_norm(w_ax).item())
        init_frob = 0.12 * math.sqrt(float(attn.n_graded * attn.n_na_blocks * 3))
        row: Dict[str, Any] = {
            "layer": li,
            "clock_mode": attn.clock_mode,
            "lambdas_all_12": [round(float(x), 6) for x in lams],
            "lambdas_vault": [round(float(x), 6) for x in lams[: attn.n_vault]],
            "lambdas_abelian": [round(float(x), 6) for x in lams[attn.n_vault : attn.n_vault + attn.n_abelian]],
            "lambdas_graded": [round(float(x), 6) for x in lams[attn.n_vault + attn.n_abelian :]],
            "lambdas_abelian_5": [round(float(x), 6) for x in lams[attn.n_vault : attn.n_vault + attn.n_abelian]],
            "lambdas_graded_4": [round(float(x), 6) for x in lams[attn.n_vault + attn.n_abelian :]],
            "gammas": [round(float(x), 4) for x in gammas.detach().cpu().tolist()] if gammas is not None else None,
            "kappas": (
                [round(float(x), 4) for x in F.softplus(attn.alpha.detach().float()).cpu().tolist()]
                if attn.alpha is not None
                else None
            ),
            "u_proj_bias": (
                [round(float(x), 4) for x in attn.u_proj.bias.detach().float().cpu().tolist()]
                if attn.u_proj.bias is not None
                else None
            ),
            "eps_ab": [round(float(x), 4) for x in eps_ab.detach().cpu().tolist()],
            "eps_na": [round(float(x), 4) for x in eps_na.detach().cpu().tolist()],
            "axis_proj_head_frob": [round(float(x), 4) for x in head_frob],
            "axis_proj_head_frob_4": [round(float(x), 4) for x in head_frob],
            "axis_proj_total_frob": round(total_frob, 4),
            "axis_proj_init_frob": round(init_frob, 4),
            "axis_proj_frob_ratio_vs_init": round(total_frob / max(1e-8, init_frob), 3),
            "axis_proj_block_frob": [[round(float(v), 4) for v in hrow] for hrow in block_frob],
            "axis_proj_block_frob_4x5": [[round(float(v), 4) for v in hrow] for hrow in block_frob],
        }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 3. Fast Exact-Parity Eval Helpers (Precomputed Python Masks + Batched LAMBADA)
# ---------------------------------------------------------------------------


def precompute_python_stratification_masks(
    code_tokens: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    seq_len: int = 1024,
    max_chunks: int = 1800,
) -> Dict[str, np.ndarray]:
    """Precompute exact boolean masks matching `stratify_code_losses_numpy` ONCE across all interventions."""
    has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols = tables
    n_chunks = min(max_chunks, (len(code_tokens) - 1) // seq_len)
    xs = np.stack([code_tokens[c * seq_len : (c + 1) * seq_len] for c in range(n_chunks)]).astype(np.int64)
    ys = np.stack([code_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(n_chunks)]).astype(np.int64)

    ind8 = np.zeros((n_chunks, seq_len), dtype=bool)
    ind12 = np.zeros((n_chunks, seq_len), dtype=bool)
    rep4 = np.zeros((n_chunks, seq_len), dtype=bool)
    rep8 = np.zeros((n_chunks, seq_len), dtype=bool)

    for bi in range(n_chunks):
        row = xs[bi]
        yrow = ys[bi]
        at_line_start = False
        line_ws_cols = 0
        run_len = 1
        for t in range(seq_len):
            tid = int(row[t])
            if t > 0 and tid == int(row[t - 1]):
                run_len += 1
            else:
                run_len = 1

            if has_nl[tid]:
                if tail_is_pure_ws[tid]:
                    at_line_start = True
                    line_ws_cols = int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0
            elif at_line_start:
                if tail_is_pure_ws[tid]:
                    line_ws_cols += int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0

            ytid = int(yrow[t])
            if at_line_start and starts_code[ytid]:
                eff_indent = line_ws_cols + int(leading_ws_cols[ytid])
                if eff_indent >= 8:
                    ind8[bi, t] = True
                if eff_indent >= 12:
                    ind12[bi, t] = True
            if run_len >= 4:
                rep4[bi, t] = True
            if run_len >= 8:
                rep8[bi, t] = True

    return {"xs": xs, "ys": ys, "ind8": ind8, "ind12": ind12, "rep4": rep4, "rep8": rep8}


@torch.no_grad()
def eval_structured_code_fast(
    model: GradedGaugeBPETransformer124M,
    precomp: Dict[str, np.ndarray],
    device: str = "cuda",
) -> Dict[str, Any]:
    """Exact bit-for-bit parity with `eval_structured_code_stratified`, reusing precomputed masks."""
    model.eval()
    xs_all = precomp["xs"]
    ys_all = precomp["ys"]
    ind8_m = precomp["ind8"]
    ind12_m = precomp["ind12"]
    rep4_m = precomp["rep4"]
    rep8_m = precomp["rep8"]

    n_chunks, seq_len = xs_all.shape
    bs = 16 if device.startswith("cuda") else 2
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    total_nll = 0.0
    total_cnt = 0
    ind8_sum, ind12_sum, rep4_sum, rep8_sum = 0.0, 0.0, 0.0, 0.0

    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        x = torch.from_numpy(xs_all[i:b_end]).to(device)
        y = torch.from_numpy(ys_all[i:b_end]).to(device)
        with amp:
            logits, _, _ = model(x)
            tok_losses = (
                F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
                .view(b_end - i, seq_len)
                .cpu()
                .numpy()
            )
        total_nll += float(tok_losses.sum())
        total_cnt += int(tok_losses.size)
        ind8_sum += float(tok_losses[ind8_m[i:b_end]].sum())
        ind12_sum += float(tok_losses[ind12_m[i:b_end]].sum())
        rep4_sum += float(tok_losses[rep4_m[i:b_end]].sum())
        rep8_sum += float(tok_losses[rep8_m[i:b_end]].sum())

    ind8_cnt = int(ind8_m.sum())
    ind12_cnt = int(ind12_m.sum())
    rep4_cnt = int(rep4_m.sum())
    rep8_cnt = int(rep8_m.sum())
    all_mean = total_nll / max(1, total_cnt)
    return {
        "code_all_nll": round(all_mean, 4),
        "code_all_ppl": round(math.exp(min(20.0, all_mean)), 3),
        "code_first_tok_indent8_nll": round(ind8_sum / max(1, ind8_cnt), 4),
        "code_first_tok_indent8_tokens": ind8_cnt,
        "code_first_tok_indent12_nll": round(ind12_sum / max(1, ind12_cnt), 4),
        "code_first_tok_indent12_tokens": ind12_cnt,
        "code_after_rep4_bpe_nll": round(rep4_sum / max(1, rep4_cnt), 4),
        "code_after_rep4_bpe_tokens": rep4_cnt,
        "code_after_rep8_bpe_nll": round(rep8_sum / max(1, rep8_cnt), 4),
        "code_after_rep8_bpe_tokens": rep8_cnt,
        "code_total_tokens": total_cnt,
    }


def prepare_lambada_examples(enc: Any, rows: Sequence[str]) -> List[Tuple[List[int], List[int], int]]:
    """Tokenize LAMBADA rows identically to `eval_lambada_openai` -> list of `(x_ids, y_ids, k_len)`."""
    examples: List[Tuple[List[int], List[int], int]] = []
    for text in rows:
        text = text.strip()
        last_space = text.rfind(" ")
        if last_space <= 0:
            continue
        prefix_ids = enc.encode_ordinary(text[:last_space])
        target_ids = enc.encode_ordinary(text[last_space:])
        if not prefix_ids or not target_ids:
            continue
        full_ids = (prefix_ids + target_ids)[-1024:]
        if len(full_ids) <= len(target_ids):
            continue
        examples.append((full_ids[:-1], full_ids[1:], len(target_ids)))
    return examples


@torch.no_grad()
def eval_lambada_batched(
    model: GradedGaugeBPETransformer124M,
    examples: Sequence[Tuple[List[int], List[int], int]],
    batch_size: int = 32,
    device: str = "cuda",
) -> Dict[str, float]:
    """Length-sorted causal right-padded batched LAMBADA evaluator (~15x faster than B=1 loop)."""
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    correct = 0
    total = 0
    nll_sum = 0.0
    tok_count = 0

    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        max_len = max(len(examples[j][0]) for j in idxs)
        x_np = np.zeros((len(idxs), max_len), dtype=np.int64)
        for bi, j in enumerate(idxs):
            x_ids = examples[j][0]
            x_np[bi, : len(x_ids)] = x_ids
        x = torch.from_numpy(x_np).to(device)
        with amp:
            logits, _, _ = model(x)
        for bi, j in enumerate(idxs):
            x_ids, y_ids, k_len = examples[j]
            seq_l = len(x_ids)
            t_logits = logits[bi, seq_l - k_len : seq_l, :].float()
            t_y = torch.tensor(y_ids[-k_len:], dtype=torch.long, device=device)
            nll_sum += F.cross_entropy(t_logits, t_y, reduction="sum").item()
            if torch.equal(t_logits.argmax(dim=-1), t_y):
                correct += 1
            total += 1
            tok_count += k_len

    return {
        "lambada_acc": round(correct / max(1, total), 4),
        "lambada_ppl": round(math.exp(min(20.0, nll_sum / max(1, tok_count))), 3),
        "lambada_n": int(total),
    }


# ---------------------------------------------------------------------------
# 4. Part C: Frozen-Clock Probe WITH Vault-Decay Intervention Active
# ---------------------------------------------------------------------------


def run_frozen_clock_probe_with_vault_decay(
    unprobed_model: GradedGaugeBPETransformer124M,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    lam_vault: float,
    probe_steps: int = 400,
    seq_len: int = 1024,
    micro_batch_size: int = 32,
    eval_seq_lengths: Sequence[int] = (1024, 16384),
    n_eval_kv: int = 128,
    device: str = "cuda",
) -> Tuple[GradedGaugeBPETransformer124M, Dict[str, Any]]:
    """Exact mirror of `run_frozen_clock_probe_and_long_kv_eval` with `I3_vault_decay(lam_vault)` active during BOTH probe training & eval."""
    m_probe = build_124m_model(unprobed_model.arm, unprobed_model.cfg).to(device=device, dtype=torch.float32)
    assert isinstance(m_probe, GradedGaugeBPETransformer124M)
    m_probe.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in unprobed_model.state_dict().items()},
        strict=True,
    )
    freeze_info = freeze_all_gauge_clock_and_decay_parameters(m_probe)
    assert freeze_info["frozen_clock_gauge_params"] > 0
    clock_snap = {
        name: p.detach().clone()
        for name, p in m_probe.named_parameters()
        if any(k in name for k in GAUGE_CLOCK_PARAM_SUBSTRINGS)
    }

    decay_params = [
        p
        for n, p in m_probe.named_parameters()
        if p.requires_grad and p.dim() >= 2 and not n.endswith("omega_base")
    ]
    nodecay_params = [
        p
        for n, p in m_probe.named_parameters()
        if p.requires_grad and (p.dim() < 2 or n.endswith("omega_base"))
    ]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=2e-4,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(7777)
    max_start = max(1, len(train_tokens) - seq_len - 2)
    short_probe_cutoff = int(0.375 * probe_steps)
    m_probe.train()

    with graded_intervention_context(m_probe, so3_mode="none", lam_vault=lam_vault):
        for p_step in range(1, probe_steps + 1):
            opt.zero_grad(set_to_none=True)
            starts = rng.integers(0, max_start, size=max(1, micro_batch_size // 2))
            x_lm = torch.from_numpy(np.stack([train_tokens[s : s + seq_len] for s in starts]).astype(np.int64)).to(
                device
            )
            y_lm = torch.from_numpy(
                np.stack([train_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
            ).to(device)

            f_mode = "prose" if (p_step % 2 == 1) else "boilerplate"
            q_split = "overwritten" if (p_step % 3 != 0) else "untouched"
            if p_step <= short_probe_cutoff and seq_len >= 256:
                p_seq_len, p_updates = 256, 4
            else:
                p_seq_len, p_updates = seq_len, 10

            x_kv, y_kv, _ = build_bpe_kv_overwrite_batch(
                filler_tokens=train_tokens,
                key_tokens=cue_bundle["keys"],
                val_tokens=cue_bundle["vals"],
                cue_prefix=cue_bundle["prefix"],
                cue_assign=cue_bundle["assign"],
                cue_query=cue_bundle["query"],
                batch_size=max(1, micro_batch_size // 2),
                target_seq_len=p_seq_len,
                n_keys=8,
                n_updates=p_updates,
                filler_mode=f_mode,
                query_split=q_split,
                rng=rng,
                device=device,
            )
            with amp:
                _, loss_lm, _ = m_probe(x_lm, targets=y_lm)
                logits_kv, _, _ = m_probe(x_kv, last_only=True)
                loss_kv = F.cross_entropy(logits_kv[:, -1, :], y_kv)
                assert loss_lm is not None
                total_probe_loss = 0.5 * loss_lm + 0.5 * loss_kv
            total_probe_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m_probe.parameters() if p.requires_grad], 1.0)
            opt.step()

    named_p = dict(m_probe.named_parameters())
    for name, snap in clock_snap.items():
        max_drift = float((named_p[name].detach() - snap).abs().max().item())
        assert max_drift == 0.0, f"Frozen parameter {name} drifted by {max_drift}!"

    m_probe.eval()
    if use_bf16:
        m_probe = m_probe.to(dtype=torch.bfloat16)

    with graded_intervention_context(m_probe, so3_mode="none", lam_vault=lam_vault):
        kv_res = evaluate_bpe_long_context_kv(
            m_probe,
            val_tokens=val_tokens,
            cue_bundle=cue_bundle,
            seq_lengths=eval_seq_lengths,
            batch_size=16,
            n_eval=n_eval_kv,
            device=device,
        )
    kv_res.update(freeze_info)
    kv_res["lam_vault_active_during_probe"] = lam_vault
    return m_probe, kv_res


# ---------------------------------------------------------------------------
# 5. Mandatory Local Pre-Flight Unit Tests (`--local-self-test`)
# ---------------------------------------------------------------------------


def run_local_self_tests() -> None:
    """Verify all 5 required mathematical invariants + bonus parity/autograd checks on CPU."""
    print("=== Running Mandatory Local Pre-Flight Unit Tests (CPU) ===", flush=True)
    torch.manual_seed(42)

    # Tiny 2-layer graded model (same d_head=64, 3 vault + 5 abelian + 4 graded, 5 NA blocks)
    cfg = GradedGauge124MConfig(
        vocab_size=256,
        d_model=768,
        n_heads=12,
        n_vault=3,
        n_abelian=5,
        n_na_blocks=5,
        n_layers=2,
        base_d_ff=256,
        d_gate_ema=16,
        param_match=False,
    )
    model = GradedGaugeBPETransformer124M(cfg, arm="split_graded_so2_so3_dekker_60_4").eval()
    # Amplify axis_proj weights so SO(3) rotations are nontrivial during unit test
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn.axis_proj.weight.mul_(15.0)

    x_idx = torch.randint(0, 256, (2, 64))

    # --- Invariant 1: Unmodified wrapper matches GradedGaugeAttention124M.forward to < 1e-6 (fp32) ---
    with torch.no_grad():
        lg_orig, _, _ = model(x_idx)
        with graded_intervention_context(model, so3_mode="none", lam_vault=0.0):
            lg_wrap, _, _ = model(x_idx)
        # Also verify restoration after exiting context
        lg_after, _, _ = model(x_idx)
    diff_wrap = float((lg_orig - lg_wrap).abs().max().item())
    diff_after = float((lg_orig - lg_after).abs().max().item())
    assert diff_wrap < 1e-6, f"Invariant 1 FAIL: wrapper diff={diff_wrap}"
    assert diff_after == 0.0, f"Invariant 1 FAIL: context restore diff={diff_after}"
    print(f"[PASS 1/5] Unmodified wrapper matches native forward: max_diff={diff_wrap:.2e}, restore_diff={diff_after:.1e}")

    # --- Invariant 2: I1_zero_so3 sets g_l_na to exact (1, 0, 0, 0) ---
    captured_gl: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        with graded_intervention_context(
            model, so3_mode="zero", capture_gl_fn=lambda li, g: captured_gl.__setitem__(li, g)
        ):
            lg_i1, _, _ = model(x_idx)
    assert len(captured_gl) == 2
    for li, g in captured_gl.items():
        ident = torch.zeros_like(g)
        ident[..., 0] = 1.0
        err_id = float((g - ident).abs().max().item())
        assert err_id == 0.0, f"Invariant 2 FAIL: layer {li} g_l_na max diff from identity={err_id}"
    # Verify non-zero change vs baseline (since axis_proj was amplified)
    diff_i1_vs_base = float((lg_i1 - lg_orig).abs().max().item())
    assert diff_i1_vs_base > 1e-4, f"Invariant 2 FAIL: I1 had no effect (diff={diff_i1_vs_base})"
    print(f"[PASS 2/5] I1_zero_so3 exact identity (1,0,0,0) across all layers (logit delta vs base={diff_i1_vs_base:.4f})")

    # --- Invariant 3: I2a and I2b yield exact rank23=0, eff_rank=1, commutator=0, holonomy=0.000 deg ---
    # Fit u1 on x_idx, then test both I2a and I2b
    raw_om: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        with graded_intervention_context(
            model, so3_mode="none", capture_omega_fn=lambda li, om: raw_om.__setitem__(li, om)
        ):
            model(x_idx)
    grams = torch.stack([torch.einsum("bhnti,bhntj->hnij", raw_om[li].double(), raw_om[li].double()) for li in range(2)])
    u1_axes = uncentered_svd_metrics_from_gram(grams)["u1"]  # (2, 4, 5, 3)

    for mode_name in ("rank1_proj", "rank1_normpres"):
        proj_om: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            with graded_intervention_context(
                model,
                so3_mode=mode_name,
                u1_axes=u1_axes,
                capture_omega_fn=lambda li, om: proj_om.__setitem__(li, om),
            ):
                model(x_idx)
        for li in range(2):
            om_p = proj_om[li]
            g_p = torch.einsum("bhnti,bhntj->hnij", om_p.double(), om_p.double())
            svd_p = uncentered_svd_metrics_from_gram(g_p)
            r23_max = float(svd_p["rank23_energy"].max().item())
            er_err = float((svd_p["effective_rank"] - 1.0).abs().max().item())
            abs_sin, vmask, qcomm = compute_consecutive_commutator_metrics(om_p)
            sin_max = float(torch.where(vmask, abs_sin, torch.zeros_like(abs_sin)).max().item())
            qcomm_max = float(qcomm.max().item())
            hol_max = float(compute_abelianized_holonomy_divergence_deg(om_p).max().item())

            assert r23_max < 1e-12, f"Invariant 3 ({mode_name}) rank23={r23_max}"
            assert er_err < 1e-11, f"Invariant 3 ({mode_name}) eff_rank err={er_err}"
            assert sin_max < 1e-6, f"Invariant 3 ({mode_name}) |sin|={sin_max}"
            assert qcomm_max < 1e-6, f"Invariant 3 ({mode_name}) quat_comm={qcomm_max}"
            assert hol_max < 1e-3, f"Invariant 3 ({mode_name}) holonomy_deg={hol_max}"
            if mode_name == "rank1_normpres":
                # Directly verify norm preservation on raw_om[li]
                direct_p = project_omega_rank1(raw_om[li], u1_axes[li], preserve_norm=True)
                n_orig = torch.linalg.vector_norm(raw_om[li], dim=-1)
                n_direct = torch.linalg.vector_norm(direct_p, dim=-1)
                norm_err = float((n_orig - n_direct).abs().max().item())
                assert norm_err < 1e-5, f"Invariant 3 (rank1_normpres) direct norm err={norm_err}"
                if li == 0:
                    # Layer 0 receives identical input x as baseline, so captured norm must match raw_om[0]
                    norm_err_l0 = float((n_orig - torch.linalg.vector_norm(om_p, dim=-1)).abs().max().item())
                    assert norm_err_l0 < 1e-5, f"Invariant 3 (rank1_normpres) L0 norm err={norm_err_l0}"

    # Also test a long T=1024 rank-1 Abelian sequence with random positive & negative signs!
    torch.manual_seed(123)
    axis = F.normalize(torch.tensor([0.3, -0.7, 0.65], dtype=torch.float32), dim=0)
    scales = torch.randn(4, 1024) * 1.2
    w_abel_1k = scales.unsqueeze(-1) * axis.view(1, 1, 3)  # (4, 1024, 3)
    hol_abel_1k = float(compute_abelianized_holonomy_divergence_deg(w_abel_1k).max().item())
    assert hol_abel_1k < 1e-2, f"Invariant 3 T=1024 rank-1 holonomy={hol_abel_1k}"
    print(
        f"[PASS 3/5] I2a & I2b exact rank23==0, eff_rank==1, comm==0, |sin|==0, holonomy==0.000° "
        f"(T=1024 rank-1 max holonomy={hol_abel_1k:.6f}°)"
    )

    # --- Invariant 4: Synthetic isotropic 3D Gaussian -> rank23 ≈ 0.667, eff_rank ≈ 3.0, |sin| ≈ 0.785 ---
    torch.manual_seed(999)
    w_iso = torch.randn(8, 10000, 3) * 0.5  # 80,000 tokens
    gram_iso = torch.einsum("bti,btj->ij", w_iso.double(), w_iso.double())
    svd_iso = uncentered_svd_metrics_from_gram(gram_iso)
    # Cross-check Gram eigh vs direct torch.linalg.svdvals
    sv_direct = torch.linalg.svdvals(w_iso.double().reshape(-1, 3))
    r23_direct = float((sv_direct[1] ** 2 + sv_direct[2] ** 2) / (sv_direct ** 2).sum())
    r23_gram = float(svd_iso["rank23_energy"].item())
    er_iso = float(svd_iso["effective_rank"].item())
    abs_sin_iso, vmask_iso, qcomm_iso = compute_consecutive_commutator_metrics(w_iso)
    mean_sin_iso = float(abs_sin_iso[vmask_iso].mean().item())
    assert abs(r23_gram - r23_direct) < 1e-12, f"Gram vs SVD mismatch: {r23_gram} vs {r23_direct}"
    assert abs(r23_gram - (2.0 / 3.0)) < 0.01, f"Invariant 4 rank23={r23_gram}"
    assert abs(er_iso - 3.0) < 0.01, f"Invariant 4 eff_rank={er_iso}"
    assert abs(mean_sin_iso - (math.pi / 4.0)) < 0.01, f"Invariant 4 |sin|={mean_sin_iso}"
    print(
        f"[PASS 4/5] Isotropic 3D Gaussian: rank23={r23_gram:.4f} (target 0.6667), "
        f"eff_rank={er_iso:.4f} (target 3.0000), |sin|={mean_sin_iso:.4f} (target 0.7854), "
        f"Gram-vs-SVD diff={abs(r23_gram - r23_direct):.2e}"
    )

    # --- Invariant 5: I3_vault_decay Dekker 60+4 matches dense causal SDPA with exact bias -lam*(t-s) ---
    attn0 = model.blocks[0].attn
    T_test = 256
    B_test = 2
    torch.manual_seed(555)
    x_h = torch.randn(B_test, T_test, 768)
    for dt_name, dt, tol in (("fp32", torch.float32, 1e-5), ("bf16", torch.bfloat16, 5e-3)):
        for lam_test in (0.0005, 0.05):
            with torch.no_grad():
                x_dt = x_h.to(dt)
                qkv = attn0.qkv_compact(x_dt.float()).to(dt).view(B_test, T_test, 12, 184)
                g_clk, g_na, _ = attn0._compute_clocks(x_dt.float())
                clock = torch.cumsum(g_clk, dim=-1)
                gl_na = fast_cayley_quat_scan(attn0._compute_omega_na(x_dt.float(), g_na))
                eff_split = dt == torch.bfloat16
                q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                    qkv,
                    gl_na,
                    clock,
                    attn0.get_lambdas_full(),
                    attn0.inv_freq,
                    attn0.n_vault,
                    attn0.n_abelian,
                    attn0.n_na_blocks,
                    eff_split,
                )
                q_dec_64, k_dec_64 = apply_vault_dekker_decay_60_4(
                    q_64, k_64, n_vault=attn0.n_vault, lam_vault=lam_test, eff_split=eff_split
                )
                out_dekker = F.scaled_dot_product_attention(q_dec_64, k_dec_64, v_64, is_causal=True)[:, : attn0.n_vault]

                # Explicit dense causal SDPA with exact additive bias -lam_test * (t - s)
                q_v = qkv[..., :60].transpose(1, 2)[:, : attn0.n_vault].float()
                k_v = qkv[..., 60:120].transpose(1, 2)[:, : attn0.n_vault].float()
                v_v = qkv[..., 120:184].transpose(1, 2)[:, : attn0.n_vault].float()
                scores = torch.matmul(q_v, k_v.transpose(-2, -1)) / math.sqrt(60.0)
                idx_t = torch.arange(T_test, dtype=torch.float32)
                dist = idx_t.unsqueeze(1) - idx_t.unsqueeze(0)  # t - s
                scores = scores - lam_test * dist.view(1, 1, T_test, T_test)
                causal_mask = idx_t.unsqueeze(0) > idx_t.unsqueeze(1)  # s > t
                scores = scores.masked_fill(causal_mask.view(1, 1, T_test, T_test), float("-inf"))
                out_ref = torch.matmul(F.softmax(scores, dim=-1), v_v)

                max_diff = float((out_dekker.float() - out_ref).abs().max().item())
                assert max_diff < tol, f"Invariant 5 FAIL ({dt_name}, lam={lam_test}): max_diff={max_diff} >= {tol}"
            print(f"[PASS 5/5] I3_vault_decay ({dt_name}, lam={lam_test}, T={T_test}): max_diff={max_diff:.2e} < {tol:.0e}")

    # --- Bonus Check 6: Autograd backward through I3_vault_decay + zero frozen clock drift ---
    model_tr = GradedGaugeBPETransformer124M(cfg, arm="split_graded_so2_so3_dekker_60_4").train()
    freeze_all_gauge_clock_and_decay_parameters(model_tr)
    snap = {
        n: p.detach().clone()
        for n, p in model_tr.named_parameters()
        if any(k in n for k in GAUGE_CLOCK_PARAM_SUBSTRINGS)
    }
    opt = torch.optim.AdamW([p for p in model_tr.parameters() if p.requires_grad], lr=1e-3)
    with graded_intervention_context(model_tr, so3_mode="none", lam_vault=0.0005):
        opt.zero_grad()
        _, loss, _ = model_tr(x_idx[:, :-1], targets=x_idx[:, 1:])
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        opt.step()
    for n, s0 in snap.items():
        drift = float((dict(model_tr.named_parameters())[n].detach() - s0).abs().max().item())
        assert drift == 0.0, f"Bonus 6 FAIL: frozen param {n} drifted by {drift}"
    print("[PASS Bonus-6] Autograd backward through I3_vault_decay finite & zero frozen clock drift")

    # --- Bonus Check 7: Batched LAMBADA right-padding causal invariance ---
    toy_examples = [
        (torch.randint(1, 250, (L_i,)).tolist(), torch.randint(1, 250, (L_i,)).tolist(), k_i)
        for L_i, k_i in [(17, 1), (43, 2), (29, 1), (61, 3), (12, 1), (55, 2)]
    ]
    with torch.no_grad():
        res_b = eval_lambada_batched(model, toy_examples, batch_size=3, device="cpu")
        # Compare vs unbatched B=1
        nll_u, cnt_u, cor_u = 0.0, 0, 0
        for x_ids, y_ids, k_len in toy_examples:
            lg, _, _ = model(torch.tensor([x_ids], dtype=torch.long))
            tl = lg[0, -k_len:, :].float()
            ty = torch.tensor(y_ids[-k_len:], dtype=torch.long)
            nll_u += F.cross_entropy(tl, ty, reduction="sum").item()
            if torch.equal(tl.argmax(dim=-1), ty):
                cor_u += 1
            cnt_u += k_len
        ppl_u = round(math.exp(min(20.0, nll_u / cnt_u)), 3)
        acc_u = round(cor_u / len(toy_examples), 4)
    assert abs(res_b["lambada_ppl"] - ppl_u) < 1e-2 and res_b["lambada_acc"] == acc_u, (
        f"Bonus 7 FAIL: batched={res_b} vs unbatched=({ppl_u}, {acc_u})"
    )
    print(f"[PASS Bonus-7] Batched LAMBADA matches unbatched B=1 identically (ppl={ppl_u}, acc={acc_u})")

    # --- Bonus Check 8: Precomputed Python stratification matches eval_structured_code_stratified bit-for-bit ---
    import tiktoken

    enc_gpt2 = tiktoken.get_encoding("gpt2")
    tables_gpt2 = build_bpe_indentation_tables(enc_gpt2, enc_gpt2.eot_token)
    sample_py = (
        "def foo(x):\n"
        "    if x > 0:\n"
        "        for i in range(10):\n"
        "            if i % 2 == 0:\n"
        "                print(i)\n"
        "            else:\n"
        "                pass\n"
    ) * 40
    py_ids = np.asarray(enc_gpt2.encode_ordinary(sample_py), dtype=np.uint16) % 256
    # Use a tiny vocab-256 copy of tables where only indices < 256 are queried, OR test with actual gpt2 token IDs on vocab-size check:
    # Actually test mask parity directly using random token losses on REAL gpt2 token IDs!
    real_py_ids = np.asarray(enc_gpt2.encode_ordinary(sample_py), dtype=np.uint16)
    seq_py = 128
    pre_py = precompute_python_stratification_masks(real_py_ids, tables_gpt2, seq_len=seq_py, max_chunks=10)
    rng_py = np.random.default_rng(7)
    fake_losses = rng_py.random(pre_py["xs"].shape).astype(np.float64)
    from modal_gauge_124m import stratify_code_losses_numpy

    ref_strat = stratify_code_losses_numpy(pre_py["xs"], pre_py["ys"], fake_losses, tables_gpt2)
    assert int(pre_py["ind8"].sum()) == int(ref_strat["ind8_cnt"]) and int(pre_py["ind8"].sum()) > 0
    assert int(pre_py["ind12"].sum()) == int(ref_strat["ind12_cnt"]) and int(pre_py["ind12"].sum()) > 0
    assert int(pre_py["rep4"].sum()) == int(ref_strat["rep4_cnt"])
    assert abs(float(fake_losses[pre_py["ind8"]].sum()) - float(ref_strat["ind8_sum"])) < 1e-12
    assert abs(float(fake_losses[pre_py["ind12"]].sum()) - float(ref_strat["ind12_sum"])) < 1e-12
    assert abs(float(fake_losses[pre_py["rep4"]].sum()) - float(ref_strat["rep4_sum"])) < 1e-12
    assert abs(float(fake_losses[pre_py["rep8"]].sum()) - float(ref_strat["rep8_sum"])) < 1e-12
    print(
        f"[PASS Bonus-8] Precomputed Python masks match stratify_code_losses_numpy identically "
        f"(ind8={ref_strat['ind8_cnt']}, ind12={ref_strat['ind12_cnt']}, rep4={ref_strat['rep4_cnt']})"
    )

    # --- Bonus Check 9: End-to-end Part A geometry pipeline on fixed-length & variable-length sequences ---
    fixed_seqs = [np.random.default_rng(i).integers(0, 256, size=32, dtype=np.int64) for i in range(4)]
    var_seqs = [np.random.default_rng(100 + i).integers(0, 256, size=L_i, dtype=np.int64) for i, L_i in enumerate([19, 31, 25, 40])]
    pa_fixed = run_part_a_dataset_geometry(
        model, fixed_seqs, "toy_fixed", u1_cal_axes=u1_axes, batch_size=2, holonomy_steps=(4, 16, 31), device="cpu"
    )
    pa_var = run_part_a_dataset_geometry(
        model, var_seqs, "toy_var", u1_cal_axes=u1_axes, batch_size=2, holonomy_steps=(4, 16, 31, 64), device="cpu"
    )
    assert pa_fixed["global"]["holonomy_deg"]["t31"] is not None
    assert pa_var["global"]["holonomy_deg"]["t64"] is None and pa_var["global"]["holonomy_deg"]["t16"] is not None
    lp = summarize_learned_parameters(model)
    assert len(lp) == 2 and lp[0]["gammas"] is not None and len(lp[0]["axis_proj_head_frob_4"]) == 4
    print("[PASS Bonus-9] End-to-end Part A geometry (fixed & variable length) + learned params summary OK")

    print("=== ALL LOCAL PRE-FLIGHT UNIT TESTS PASSED! ===", flush=True)


# ---------------------------------------------------------------------------
# 6. Modal H100 Autopsy Runner
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("gauge-rope-124m-autopsy")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("gauge_rope", "modal_gauge_124m")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=1800)
    def run_autopsy_124m_h100(
        ckpt_path: str = DEFAULT_CKPT_PATH,
        vol_result_path: str = DEFAULT_VOL_RESULT_PATH,
    ) -> Dict[str, Any]:
        """Execute Rank #1: Part A (Geometry) + Part B (Surgical Knockouts) + Part C (Frozen 16k KV Probe)."""
        import tiktoken
        from datasets import load_dataset

        torch.set_float32_matmul_precision("high")
        t_start = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        data_vol.reload()

        ckpt = Path(ckpt_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found on volume: {ckpt}")

        print(f"[Init] GPU={gpu_name} | Loading checkpoint {ckpt}...", flush=True)
        model = load_saved_gauge_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
        assert isinstance(model, GradedGaugeBPETransformer124M)
        model.set_vault_mscale(False, orig_max_len=1024)

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())

        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lambada_examples = prepare_lambada_examples(enc, lambada_rows)
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        t_pre = time.time()
        py_precomp = precompute_python_stratification_masks(code_mm, indent_tables, seq_len=1024, max_chunks=1800)
        print(
            f"[Init] Loaded datasets + precomputed Python masks ({len(lambada_examples)} LAMBADA rows, "
            f"{len(wt_tokens):,d} WT-103 toks) in {time.time() - t_start:.1f}s (masks {time.time() - t_pre:.1f}s)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # PART A: True Non-Abelian Geometry + Calibration Axes u1
        # ------------------------------------------------------------------
        t_a0 = time.time()
        print("\n[Part A] Fitting disjoint FineWeb calibration u1 axes (32 x 1024 from train_505M tail)...", flush=True)
        cal_offset = len(train_mm) - 32 * 1024 - 1
        cal_slice = np.asarray(train_mm[cal_offset : cal_offset + 32 * 1024], dtype=np.uint16)
        u1_cal_axes, u1_cal_meta = fit_rank1_calibration_axes(
            model, cal_slice, n_chunks=32, seq_len=1024, batch_size=8, device="cuda"
        )
        # Also fit on a second disjoint FineWeb val slice (chunks 32..63) to check u1 axis stability
        val_cal2_slice = np.asarray(val_mm[32 * 1024 : 64 * 1024], dtype=np.uint16)
        u1_val_cal2, _ = fit_rank1_calibration_axes(
            model, val_cal2_slice, n_chunks=32, seq_len=1024, batch_size=8, device="cuda"
        )
        u1_train_vs_val_cos = float((u1_cal_axes * u1_val_cal2).sum(dim=-1).abs().mean().item())
        u1_cal_meta["source"] = "train_505M.bin tail (disjoint from all val/test splits)"
        u1_cal_meta["u1_stability_vs_val_chunks32_63_abs_cos"] = round(u1_train_vs_val_cos, 4)
        print(
            f"  [Cal u1] global rank23={u1_cal_meta['global_rank23_energy']:.4f}, "
            f"eff_rank={u1_cal_meta['global_effective_rank']:.4f}, "
            f"stability |cos(u1_train, u1_val32..63)|={u1_train_vs_val_cos:.4f}",
            flush=True,
        )

        fw_part_a_seqs = [np.asarray(val_mm[c * 1024 : (c + 1) * 1024], dtype=np.int64) for c in range(32)]
        py_part_a_seqs = [np.asarray(code_mm[c * 1024 : (c + 1) * 1024], dtype=np.int64) for c in range(32)]
        lam_part_a_seqs = [np.asarray(ex[0], dtype=np.int64) for ex in lambada_examples[:64]]

        part_a: Dict[str, Any] = {
            "u1_calibration_meta": u1_cal_meta,
            "datasets": {},
            "learned_parameters": summarize_learned_parameters(model),
        }
        for ds_name, seqs in (
            ("fineweb", fw_part_a_seqs),
            ("python", py_part_a_seqs),
            ("lambada", lam_part_a_seqs),
        ):
            ds_res = run_part_a_dataset_geometry(
                model,
                sequences=seqs,
                dataset_name=ds_name,
                u1_cal_axes=u1_cal_axes,
                batch_size=8,
                holonomy_steps=(16, 64, 256, 1023),
                device="cuda",
            )
            part_a["datasets"][ds_name] = ds_res
            g = ds_res["global"]
            q23 = g["rank23_block_quantiles_240"]
            print(
                f"  [Part A: {ds_name:7s}] rank23={g['rank23_energy']:.4f} "
                f"(q=[{q23['min']:.3f}, {q23['p25']:.3f}, {q23['median']:.3f}, {q23['p75']:.3f}, {q23['max']:.3f}]) | "
                f"eff_rank={g['effective_rank']:.3f} | phi_deg={g['phi_deg_mean']:.2f}° (p90={g['phi_deg_p90_exact']:.2f}°) | "
                f"|sin|={g['axis_cross_abs_sin']:.4f} | qcomm={g['quat_commutator_norm']:.5f} | "
                f"hol_deg={g['holonomy_deg']}",
                flush=True,
            )
        part_a["wall_sec"] = round(time.time() - t_a0, 2)
        print(f"[Part A] Complete in {part_a['wall_sec']:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # PART B: Surgical Inference Knockouts on Unprobed s0 Checkpoint
        # ------------------------------------------------------------------
        t_b0 = time.time()
        print("\n[Part B] Running surgical inference knockouts on unprobed s0 checkpoint...", flush=True)
        part_b: Dict[str, Any] = {}

        def _eval_condition(
            name: str,
            so3_mode: str,
            lam_vault: float,
            run_core: bool = True,
            run_python: bool = True,
            run_doc16k: bool = True,
            run_stream16k: bool = True,
            also_unbatched_lambada: bool = False,
        ) -> Dict[str, Any]:
            tc0 = time.time()
            u1_arg = u1_cal_axes if so3_mode in ("rank1_proj", "rank1_normpres") else None
            out_c: Dict[str, Any] = {"so3_mode": so3_mode, "lam_vault": lam_vault}
            with graded_intervention_context(model, so3_mode=so3_mode, u1_axes=u1_arg, lam_vault=lam_vault):
                if run_core:
                    out_c["fineweb_1_31M"] = evaluate_lm_loss_131m(
                        model, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda"
                    )
                    out_c["fineweb_full_5M"] = eval_full_disjoint_shard(model, val_mm, seq_len=1024, device="cuda")
                    out_c["wikitext103"] = eval_full_disjoint_shard(model, wt_tokens, seq_len=1024, device="cuda")
                    out_c["lambada"] = eval_lambada_batched(model, lambada_examples, batch_size=32, device="cuda")
                    if also_unbatched_lambada:
                        out_c["lambada_exact_b1"] = eval_lambada_openai(model, enc, lambada_rows, device="cuda")
                if run_python:
                    out_c["python_code"] = eval_structured_code_fast(model, py_precomp, device="cuda")
                if run_doc16k:
                    out_c["doc16k_n64"] = eval_single_doc_16k(model, docs16k, device="cuda")
                if run_stream16k:
                    st = eval_per_position_lm_loss(
                        model, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda"
                    )
                    out_c["stream16k"] = {
                        "n_stream_seqs": st["n_stream_seqs"],
                        "stream_quarter_means_nats": st["stream_quarter_means_nats"],
                        "n_single_doc_seqs": st.get("n_single_doc_seqs"),
                        "single_doc_quarter_means_nats": st.get("single_doc_quarter_means_nats"),
                    }
            out_c["wall_sec"] = round(time.time() - tc0, 2)

            # Concise progress log
            parts = [f"  [Part B: {name:20s}] ({out_c['wall_sec']:4.1f}s)"]
            if "fineweb_1_31M" in out_c:
                parts.append(f"FW1.31M={out_c['fineweb_1_31M']['val_loss_nats']:.4f}")
                parts.append(f"FW5M={out_c['fineweb_full_5M']['nll_nats']:.4f}")
                parts.append(f"WT103={out_c['wikitext103']['ppl']:.3f}")
                parts.append(
                    f"LAM={out_c['lambada']['lambada_ppl']:.2f}/{out_c['lambada']['lambada_acc']*100:.2f}%"
                )
            if "python_code" in out_c:
                parts.append(
                    f"Py={out_c['python_code']['code_all_ppl']:.2f}(ind12={out_c['python_code']['code_first_tok_indent12_nll']:.3f})"
                )
            if "doc16k_n64" in out_c:
                parts.append(f"doc16kQ4={out_c['doc16k_n64']['quarter_means_nats'][3]:.4f}")
            if "stream16k" in out_c:
                parts.append(f"stm16kQ4={out_c['stream16k']['stream_quarter_means_nats'][3]:.4f}")
            print(" | ".join(parts), flush=True)
            return out_c

        part_b["baseline"] = _eval_condition(
            "baseline", so3_mode="none", lam_vault=0.0, also_unbatched_lambada=False
        )
        part_b["I1_zero_so3"] = _eval_condition("I1_zero_so3", so3_mode="zero", lam_vault=0.0)
        part_b["I2a_rank1_proj"] = _eval_condition("I2a_rank1_proj", so3_mode="rank1_proj", lam_vault=0.0)
        part_b["I2b_rank1_normpres"] = _eval_condition(
            "I2b_rank1_normpres", so3_mode="rank1_normpres", lam_vault=0.0
        )
        has_native_vault = bool(getattr(model.cfg, "vault_lambda", 0.0) > 0.0)
        if not has_native_vault:
            part_b["I3_vault_decay_5e4"] = _eval_condition(
                "I3_vault_decay_5e4", so3_mode="none", lam_vault=0.0005
            )
            part_b["I3_vault_decay_2e4"] = _eval_condition(
                "I3_vault_decay_2e4", so3_mode="none", lam_vault=0.0002
            )
            part_b["I1_plus_I3_5e4"] = _eval_condition(
                "I1_plus_I3_5e4",
                so3_mode="zero",
                lam_vault=0.0005,
                run_core=False,
                run_python=False,
                run_doc16k=True,
                run_stream16k=True,
            )
            part_b["I1_plus_I3_2e4"] = _eval_condition(
                "I1_plus_I3_2e4",
                so3_mode="zero",
                lam_vault=0.0002,
                run_core=False,
                run_python=False,
                run_doc16k=True,
                run_stream16k=True,
            )
        part_b["wall_sec"] = round(time.time() - t_b0, 2)
        print(f"[Part B] Complete in {part_b['wall_sec']:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # PART C: Frozen 16k KV Overwrite Recall (and I2b / I3 tests)
        # ------------------------------------------------------------------
        t_c0 = time.time()
        print("\n[Part C] Running frozen-clock 16k KV overwrite recall probe...", flush=True)

        t_p1 = time.time()
        m_probe_std, kv_base = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=model,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            eval_seq_lengths=(1024, 16384),
            n_eval_kv=128,
            device="cuda",
        )
        print(
            f"  [Part C: std_probe_baseline] ({time.time()-t_p1:.1f}s) "
            f"16k prose={kv_base['T16384_prose_overwritten_acc']:.4f}/{kv_base['T16384_prose_untouched_acc']:.4f} "
            f"(stale={kv_base['T16384_prose_overwritten_stale_err']:.4f}) | "
            f"16k boil={kv_base['T16384_boilerplate_overwritten_acc']:.4f}/{kv_base['T16384_boilerplate_untouched_acc']:.4f} "
            f"(stale={kv_base['T16384_boilerplate_overwritten_stale_err']:.4f})",
            flush=True,
        )

        posthoc_results: Dict[str, Any] = {}
        if has_native_vault:
            # Native vault_lambda already trained in: test I2b rank-1 Abelianization knockout on frozen 16k KV!
            tp = time.time()
            with graded_intervention_context(m_probe_std, so3_mode="rank1_normpres", u1_axes=u1_cal_axes, lam_vault=0.0):
                kv_i2b = evaluate_bpe_long_context_kv(
                    m_probe_std,
                    val_tokens=val_mm,
                    cue_bundle=cues,
                    seq_lengths=(1024, 16384),
                    batch_size=16,
                    n_eval=128,
                    device="cuda",
                )
            kv_i2b["wall_sec"] = round(time.time() - tp, 2)
            posthoc_results["posthoc_I2b_rank1_normpres"] = kv_i2b
            print(
                f"  [Part C: posthoc_I2b_normp ] ({kv_i2b['wall_sec']:.1f}s) "
                f"16k prose={kv_i2b['T16384_prose_overwritten_acc']:.4f}/{kv_i2b['T16384_prose_untouched_acc']:.4f} | "
                f"16k boil={kv_i2b['T16384_boilerplate_overwritten_acc']:.4f}/{kv_i2b['T16384_boilerplate_untouched_acc']:.4f}",
                flush=True,
            )
            del m_probe_std
            torch.cuda.empty_cache()
            part_c = {
                "baseline_native_vault": kv_base,
                "posthoc_I2b_rank1_normpres": kv_i2b,
                "wall_sec": round(time.time() - t_c0, 2),
            }
        else:
            for tag, lam_v in (("posthoc_I3_lam5e4", 0.0005), ("posthoc_I3_lam2e4", 0.0002)):
                tp = time.time()
                with graded_intervention_context(m_probe_std, so3_mode="none", lam_vault=lam_v):
                    kv_ph = evaluate_bpe_long_context_kv(
                        m_probe_std,
                        val_tokens=val_mm,
                        cue_bundle=cues,
                        seq_lengths=(1024, 16384),
                        batch_size=16,
                        n_eval=128,
                        device="cuda",
                    )
                kv_ph["lam_vault"] = lam_v
                kv_ph["wall_sec"] = round(time.time() - tp, 2)
                posthoc_results[tag] = kv_ph
                print(
                    f"  [Part C: {tag:18s}] ({kv_ph['wall_sec']:.1f}s) "
                    f"16k prose={kv_ph['T16384_prose_overwritten_acc']:.4f}/{kv_ph['T16384_prose_untouched_acc']:.4f} "
                    f"(stale={kv_ph['T16384_prose_overwritten_stale_err']:.4f}) | "
                    f"16k boil={kv_ph['T16384_boilerplate_overwritten_acc']:.4f}/{kv_ph['T16384_boilerplate_untouched_acc']:.4f} "
                    f"(stale={kv_ph['T16384_boilerplate_overwritten_stale_err']:.4f})",
                    flush=True,
                )

            del m_probe_std
            torch.cuda.empty_cache()

            t_p2 = time.time()
            m_probe_i3, kv_probe_i3 = run_frozen_clock_probe_with_vault_decay(
                unprobed_model=model,
                train_tokens=train_mm,
                val_tokens=val_mm,
                cue_bundle=cues,
                lam_vault=0.0005,
                probe_steps=400,
                seq_len=1024,
                micro_batch_size=32,
                eval_seq_lengths=(1024, 16384),
                n_eval_kv=128,
                device="cuda",
            )
            kv_probe_i3["wall_sec"] = round(time.time() - t_p2, 2)
            print(
                f"  [Part C: probe_with_I3_5e4 ] ({kv_probe_i3['wall_sec']:.1f}s) "
                f"16k prose={kv_probe_i3['T16384_prose_overwritten_acc']:.4f}/{kv_probe_i3['T16384_prose_untouched_acc']:.4f} "
                f"(stale={kv_probe_i3['T16384_prose_overwritten_stale_err']:.4f}) | "
                f"16k boil={kv_probe_i3['T16384_boilerplate_overwritten_acc']:.4f}/{kv_probe_i3['T16384_boilerplate_untouched_acc']:.4f} "
                f"(stale={kv_probe_i3['T16384_boilerplate_overwritten_stale_err']:.4f})",
                flush=True,
            )
            del m_probe_i3
            torch.cuda.empty_cache()

            part_c = {
                "baseline": kv_base,
                "posthoc_I3_lam5e4": posthoc_results["posthoc_I3_lam5e4"],
                "posthoc_I3_lam2e4": posthoc_results["posthoc_I3_lam2e4"],
                "probe_with_I3_lam5e4": kv_probe_i3,
                "wall_sec": round(time.time() - t_c0, 2),
            }
        print(f"[Part C] Complete in {part_c['wall_sec']:.1f}s", flush=True)

        total_wall = round(time.time() - t_start, 2)
        est_usd = round(total_wall * H100_RATE_PER_SEC, 4)

        result = {
            "meta": {
                "checkpoint": str(ckpt),
                "arm": model.arm,
                "vault_lambda": float(getattr(model.cfg, "vault_lambda", 0.0)),
                "n_vault": model.cfg.n_vault,
                "n_abelian": model.cfg.n_abelian,
                "n_na_blocks": model.cfg.n_na_blocks,
                "params": model.count_parameters(),
                "d_ff": model.d_ff,
                "gpu": gpu_name,
                "total_wall_sec": total_wall,
                "est_usd": est_usd,
            },
            "part_a_geometry": part_a,
            "part_b_knockouts": part_b,
            "part_c_frozen_kv_vault_decay": part_c,
        }

        out_p = Path(vol_result_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2))
        data_vol.commit()
        print(f"\n[Done] Total H100 wall={total_wall:.1f}s (~${est_usd:.4f}) | Saved -> {out_p}", flush=True)
        return result

    @app.local_entrypoint()
    def main(
        ckpt_path: str = DEFAULT_CKPT_PATH,
        vol_result_path: str = DEFAULT_VOL_RESULT_PATH,
        local_result_path: str = "",
        seeds: str = "",
        arm: str = "split_pure_so3_dekker_60_4",
        mix_tag: str = "_py15",
        steps: int = 7630,
    ) -> None:
        if seeds:
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
            jobs = [
                (
                    f"/cache/gauge_checkpoints/{arm}_124m{mix_tag}_{steps}steps_s{s}.pt",
                    f"/cache/gauge_results/autopsy_{arm}_124m{mix_tag}_s{s}.json",
                )
                for s in seed_list
            ]
            print(f"Launching {len(jobs)} parallel Stage-2 Causal SO(3) Autopsy jobs for seeds={seed_list}...", flush=True)
            results = list(run_autopsy_124m_h100.starmap(jobs))
            total_usd = 0.0
            for s, res in zip(seed_list, results):
                out_local = _REPO_DIR / "results" / f"autopsy_{arm}_124m{mix_tag}_s{s}.json"
                out_local.parent.mkdir(parents=True, exist_ok=True)
                out_local.write_text(json.dumps(res, indent=2))
                total_usd += float(res["meta"]["est_usd"])
                print(
                    f"  [Autopsy s{s}] Saved -> {out_local} | wall={res['meta']['total_wall_sec']:.1f}s (${res['meta']['est_usd']:.2f})"
                )
            print(f"Total multi-seed Autopsy H100 cost: ${total_usd:.2f}")
            return

        res = run_autopsy_124m_h100.remote(ckpt_path=ckpt_path, vol_result_path=vol_result_path)
        out_local = Path(local_result_path) if local_result_path else DEFAULT_LOCAL_RESULT_PATH
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(res, indent=2))
        print(f"\nSaved local JSON -> {out_local}")
        print(
            f"Total H100 wall={res['meta']['total_wall_sec']:.1f}s | est_usd=${res['meta']['est_usd']:.4f} | "
            f"GPU={res['meta']['gpu']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="124M SO(3) Autopsy & Vault Knockout")
    parser.add_argument("--local-self-test", action="store_true", help="Run mandatory local CPU pre-flight unit tests")
    args = parser.parse_args()
    if args.local_self_test:
        run_local_self_tests()
    else:
        print("Use --local-self-test for CPU unit tests, or `modal run modal_autopsy_124m.py` for H100 execution.")
