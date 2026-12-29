"""v1.5 H100 Audit (`V15-C1`, <$0.50): True 3D Non-Abelian Geometry, Head-Selective Rank-1 Knockout,
& Unconfounded Frozen-Stream T=64 Operator Audit on the Saved 124M 4-Role Hybrid & Q/K-Only Checkpoints.

Directly closes Section 6 & Cell 14 of the v1.4 independent research review:
  - Part A: True per-head (Slow QKV h=10 vs. Fast Q/K h=11), per-block 3x3 Gram SVD effective rank,
            eigenvalue ratios (s2/s1, s3/s1), consecutive-step axis |sin|, pairwise unit-quaternion
            commutator norms ||U_a U_b U_a* U_b* - 1||_2, geodesic non-commutativity angles
            d_SO3(R_a R_b, R_b R_a) in degrees, and ordered-vs-Abelianized path holonomy divergence.
            Explicitly replaces the confounded coordinate-ratio `jk/i` diagnostic!
  - Part B: Causal head-selective rank-1 knockout (disjoint-fit principal axis `u1`) on `4-Role Hybrid`:
            `baseline`, `slow_qkv_only_I2b`, `fast_qk_only_I2b`, `both_so3_I2b`, and `slow_qkv_only_I2a`
            across FW 5M, WT-103, LAMBADA, Py All, Py >=12-ind, and doc16k Q4 (+vm).
  - Part C: Unconfounded frozen-stream all-layer & single-layer-at-a-time T=64 3-operator diagnostic
            on BOTH `split_4role_so3_hybrid_dekker_60_4` and `split_pure_so3_qk_only_dekker_60_4`
            (FineWeb + Python, 3 seeds).

Usage:
  # 1. Local CPU self-test (verifies reviewer's 1D counterexample, head-selective mask, & exact parity):
  PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/python modal_v15_hybrid_geometry_audit.py --local-self-test

  # 2. Run on Modal H100 (~2-4 min, <$0.40):
  /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_v15_hybrid_geometry_audit.py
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

from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import (
    log_quat_cayley,
    quat_cayley2,
    quat_conj,
    quat_exp,
    quat_mul,
)
from modal_autopsy_124m import (
    compute_cayley2_step_angles_deg,
    eval_lambada_batched,
    eval_structured_code_fast,
    precompute_python_stratification_masks,
    prepare_lambada_examples,
    project_omega_rank1,
    uncentered_svd_metrics_from_gram,
)
from modal_gauge_124m import (
    H100_RATE_PER_SEC,
    build_124m_model,
    build_bpe_indentation_tables,
    eval_full_disjoint_shard,
    eval_single_doc_16k,
    forward_124m_short_operator_diagnostic,
    load_saved_gauge_checkpoint,
)


# ---------------------------------------------------------------------------
# 1. Exact True Non-Abelian Geometry Diagnostics (Per-Head, Per-Block)
# ---------------------------------------------------------------------------


def compute_true_nonabelian_step_metrics(
    omega_na: torch.Tensor,  # (..., T, 3) fp32/fp64
    norm_eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Compute exact consecutive-step non-commutativity metrics in fp64:
      - `abs_sin`: ||w_t x w_{t-1}|| / (||w_t|| ||w_{t-1}||)
      - `quat_comm_norm`: ||U_t U_{t-1} U_t* U_{t-1}* - (1,0,0,0)||_2
      - `comm_angle_deg`: geodesic SO(3) angle d(R(U_t U_{t-1}), R(U_{t-1} U_t)) = 2 * arccos(|Re(U_t U_{t-1} U_t* U_{t-1}*)|) in deg
      - `valid_mask`: both ||w_t|| >= norm_eps and ||w_{t-1}|| >= norm_eps
    Note: On ANY 1D commuting family `omega_t = a_t * v_fixed` (e.g. reviewer's `[1, 1.025, 1.025]`),
    `abs_sin == 0`, `quat_comm_norm == 0`, and `comm_angle_deg == 0` identically to `< 1e-13`!
    """
    w = omega_na.double()
    w_prev = w[..., :-1, :]
    w_curr = w[..., 1:, :]

    n_prev = torch.linalg.vector_norm(w_prev, dim=-1)
    n_curr = torch.linalg.vector_norm(w_curr, dim=-1)
    valid_mask = (n_prev >= norm_eps) & (n_curr >= norm_eps)

    cross = torch.linalg.cross(w_curr, w_prev, dim=-1)
    abs_sin = (torch.linalg.vector_norm(cross, dim=-1) / (n_curr * n_prev + 1e-12)).clamp(0.0, 1.0)

    # Exact fp64 Cayley-2 unit quaternions
    def _cayley2_fp64(v: torch.Tensor) -> torch.Tensor:
        r2 = (v * v).sum(dim=-1, keepdim=True)
        d = 1.0 + 0.25 * r2
        q0 = (1.0 - 0.25 * r2) / d
        qv = v / d
        return torch.cat([q0, qv], dim=-1)

    def _qmul_fp64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a0, a1, a2, a3 = a.unbind(dim=-1)
        b0, b1, b2, b3 = b.unbind(dim=-1)
        return torch.stack(
            [
                a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
            ],
            dim=-1,
        )

    def _qconj_fp64(a: torch.Tensor) -> torch.Tensor:
        return torch.cat([a[..., :1], -a[..., 1:]], dim=-1)

    u_prev = _cayley2_fp64(w_prev)
    u_curr = _cayley2_fp64(w_curr)
    # Group commutator C = U_curr * U_prev * U_curr* * U_prev*
    c_quat = _qmul_fp64(_qmul_fp64(u_curr, u_prev), _qmul_fp64(_qconj_fp64(u_curr), _qconj_fp64(u_prev)))
    # Sign-aligned distance to identity quaternion (+1, 0, 0, 0)
    c0_abs = c_quat[..., 0].abs().clamp(0.0, 1.0)
    c_sign = torch.where(c_quat[..., :1] >= 0.0, torch.ones_like(c_quat[..., :1]), -torch.ones_like(c_quat[..., :1]))
    c_aligned = c_sign * c_quat
    id_q = torch.zeros_like(c_aligned)
    id_q[..., 0] = 1.0
    quat_comm_norm = torch.linalg.vector_norm(c_aligned - id_q, dim=-1)
    # Geodesic SO(3) angle between R(U_curr U_prev) and R(U_prev U_curr) via stable atan2(||Im(C)||, |Re(C)|)
    c_im_norm = torch.linalg.vector_norm(c_quat[..., 1:], dim=-1)
    comm_angle_deg = (360.0 / math.pi) * torch.atan2(c_im_norm, c0_abs)

    return {
        "abs_sin": abs_sin,
        "quat_comm_norm": quat_comm_norm,
        "comm_angle_deg": comm_angle_deg,
        "valid_mask": valid_mask,
    }


def compute_holonomy_divergence_deg(omega_na: torch.Tensor) -> torch.Tensor:
    """Geodesic SO(3) divergence (deg) between ordered `prod U_tau` and Abelianized `exp(sum log U_tau)`."""
    g_ord = fast_cayley_quat_scan(omega_na.float()).double()
    g_add = quat_exp(torch.cumsum(log_quat_cayley(omega_na.float()), dim=3)).double()
    dot = (g_ord * g_add).sum(dim=-1).abs().clamp(0.0, 1.0)
    return (360.0 / math.pi) * torch.acos(dot)


# ---------------------------------------------------------------------------
# 2. Head-Selective Intervention Context Manager (Full Hybrid / QKV / QK Parity)
# ---------------------------------------------------------------------------


def _make_head_selective_wrapped_forward(
    attn: GradedGaugeAttention124M,
    layer_idx: int,
    so3_mode: str = "none",  # "none" | "rank1_proj" | "rank1_normpres"
    u1_layer: Optional[torch.Tensor] = None,  # (H_graded, N_blk, 3)
    target_heads: Optional[Sequence[int]] = None,  # subset of range(attn.n_graded); None => all graded heads
    capture_omega_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Callable[..., Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]]:
    """Exact drop-in forward preserving `rot_na_v` AND `n_na_v_heads` for 4-Role Hybrid / QK-only / Gauge-RoPE."""
    assert so3_mode in ("none", "rank1_proj", "rank1_normpres")
    t_heads = list(range(attn.n_graded)) if target_heads is None else list(target_heads)

    def _wrapped(x: torch.Tensor, return_diagnostics: bool = False):
        B, T, _ = x.shape
        qkv = attn.qkv_compact(x).view(B, T, attn.n_heads, 184)
        g_clk_full, g_na_spin, _ = attn._compute_clocks(x, prev_ema=None)
        clock = torch.cumsum(g_clk_full, dim=-1)
        omega_na = attn._compute_omega_na(x, g_na_spin)  # (B, H_graded, N_blk, T, 3) fp32

        if so3_mode in ("rank1_proj", "rank1_normpres") and len(t_heads) > 0:
            assert u1_layer is not None
            preserve_norm = (so3_mode == "rank1_normpres")
            if len(t_heads) == attn.n_graded:
                omega_na = project_omega_rank1(omega_na, u1_layer, preserve_norm=preserve_norm)
            else:
                omega_na = omega_na.clone()
                for hi in t_heads:
                    omega_na[:, hi : hi + 1] = project_omega_rank1(
                        omega_na[:, hi : hi + 1], u1_layer[hi : hi + 1], preserve_norm=preserve_norm
                    )

        if capture_omega_fn is not None:
            capture_omega_fn(layer_idx, omega_na.detach().float())

        g_l_na = fast_cayley_quat_scan(omega_na)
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
def head_selective_intervention_context(
    model: GradedGaugeBPETransformer124M,
    so3_mode: str = "none",
    u1_axes: Optional[torch.Tensor] = None,
    target_heads: Optional[Sequence[int]] = None,
    capture_omega_fn: Optional[Callable[[int, torch.Tensor], None]] = None,
) -> Iterator[None]:
    saved = []
    try:
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            had = "forward" in attn.__dict__
            prev = attn.__dict__.get("forward", None)
            saved.append((attn, had, prev))
            u1_l = u1_axes[li] if u1_axes is not None else None
            attn.forward = _make_head_selective_wrapped_forward(  # type: ignore[method-assign]
                attn=attn,
                layer_idx=li,
                so3_mode=so3_mode,
                u1_layer=u1_l,
                target_heads=target_heads,
                capture_omega_fn=capture_omega_fn,
            )
        yield
    finally:
        for attn, had, prev in saved:
            if had:
                attn.__dict__["forward"] = prev
            else:
                attn.__dict__.pop("forward", None)


# ---------------------------------------------------------------------------
# 3. Geometry Collector & Disjoint u1 Fit Helper
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_true_geometry_stats(
    model: GradedGaugeBPETransformer124M,
    batches: List[torch.Tensor],
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Collect exact per-head (`h=0`: Slow QKV, `h=1`: Fast Q/K), per-block 3D geometry stats + Gram `u1`."""
    n_layers = len(model.blocks)
    n_gr = model.blocks[0].attn.n_graded
    n_blk = model.blocks[0].attn.n_na_blocks

    gram = torch.zeros((n_layers, n_gr, n_blk, 3, 3), dtype=torch.float64)
    step_ang_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    step_ang_cnt = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    abs_sin_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    abs_sin_cnt = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    qcomm_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    cang_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    cang_p90_samples: Dict[int, List[np.ndarray]] = {h: [] for h in range(n_gr)}
    holo_sum = torch.zeros((n_layers, n_gr), dtype=torch.float64)
    holo_cnt = torch.zeros((n_layers, n_gr), dtype=torch.float64)

    def _cap(li: int, omega: torch.Tensor) -> None:
        # omega: (B, H_gr, N_blk, T, 3)
        w64 = omega.double().cpu()
        # Gram matrix M = sum_{B,T} w w^T -> (H_gr, N_blk, 3, 3)
        gram[li] += torch.einsum("bhnti,bhntj->hnij", w64, w64)
        ang = compute_cayley2_step_angles_deg(w64)  # (B, H_gr, N_blk, T)
        step_ang_sum[li] += ang.sum(dim=(0, 2, 3))
        step_ang_cnt[li] += float(ang.shape[0] * ang.shape[2] * ang.shape[3])

        cm = compute_true_nonabelian_step_metrics(w64)
        vm = cm["valid_mask"]
        for hi in range(n_gr):
            m_h = vm[:, hi]
            n_v = float(m_h.sum().item())
            if n_v > 0:
                abs_sin_sum[li, hi] += float(cm["abs_sin"][:, hi][m_h].sum().item())
                abs_sin_cnt[li, hi] += n_v
            qcomm_sum[li, hi] += float(cm["quat_comm_norm"][:, hi].sum().item())
            cang_sum[li, hi] += float(cm["comm_angle_deg"][:, hi].sum().item())
            # Keep compact subsample for p90/median reporting
            cang_p90_samples[hi].append(cm["comm_angle_deg"][:, hi, :, ::8].reshape(-1).numpy())

        hdiv = compute_holonomy_divergence_deg(omega.detach())  # (B, H_gr, N_blk, T)
        holo_sum[li] += hdiv.cpu().sum(dim=(0, 2, 3))
        holo_cnt[li] += float(hdiv.shape[0] * hdiv.shape[2] * hdiv.shape[3])

    model.eval()
    with head_selective_intervention_context(model, so3_mode="none", capture_omega_fn=_cap):
        for xb in batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if xb.is_cuda else contextlib.nullcontext():
                model(xb)

    svd = uncentered_svd_metrics_from_gram(gram)  # shapes (L, H_gr, N_blk, ...)
    er = svd["effective_rank"]       # (L, H_gr, N_blk)
    r23 = svd["rank23_energy"]       # (L, H_gr, N_blk)
    s21 = svd["s2_over_s1"]          # (L, H_gr, N_blk)
    s31 = svd["s3_over_s1"]          # (L, H_gr, N_blk)
    u1_axes = svd["u1"]              # (L, H_gr, N_blk, 3)

    per_head: Dict[str, Any] = {}
    head_names = ["slow_qkv_h0", "fast_qk_h1"] if n_gr == 2 else [f"head_{h}" for h in range(n_gr)]
    for hi, hname in enumerate(head_names):
        c_all = np.concatenate(cang_p90_samples[hi]) if cang_p90_samples[hi] else np.array([0.0])
        n_pairs_total = float(step_ang_cnt[:, hi].sum().item()) * ((batches[0].shape[1] - 1) / max(1, batches[0].shape[1]))
        per_head[hname] = {
            "effective_rank_mean": round(float(er[:, hi].mean().item()), 4),
            "effective_rank_min_block": round(float(er[:, hi].min().item()), 4),
            "effective_rank_max_block": round(float(er[:, hi].max().item()), 4),
            "effective_rank_by_layer": [round(float(er[li, hi].mean().item()), 4) for li in range(n_layers)],
            "rank23_energy_mean": round(float(r23[:, hi].mean().item()), 4),
            "s2_over_s1_mean": round(float(s21[:, hi].mean().item()), 4),
            "s3_over_s1_mean": round(float(s31[:, hi].mean().item()), 4),
            "step_angle_deg_mean": round(float((step_ang_sum[:, hi].sum() / step_ang_cnt[:, hi].sum().clamp(min=1.0)).item()), 3),
            "consec_abs_sin_mean": round(float((abs_sin_sum[:, hi].sum() / abs_sin_cnt[:, hi].sum().clamp(min=1.0)).item()), 4),
            "quat_comm_norm_mean": round(float(qcomm_sum[:, hi].sum().item() / max(1.0, n_pairs_total)), 5),
            "comm_angle_deg_mean": round(float(cang_sum[:, hi].sum().item() / max(1.0, n_pairs_total)), 3),
            "comm_angle_deg_median": round(float(np.median(c_all)), 3),
            "comm_angle_deg_p90": round(float(np.percentile(c_all, 90)), 3),
            "holonomy_div_deg_mean": round(float((holo_sum[:, hi].sum() / holo_cnt[:, hi].sum().clamp(min=1.0)).item()), 3),
        }

    return {
        "overall_effective_rank_mean": round(float(er.mean().item()), 4),
        "per_head": per_head,
    }, u1_axes


# ---------------------------------------------------------------------------
# 4. Local CPU Self-Test (Mandatory Pre-Flight Verification)
# ---------------------------------------------------------------------------


def run_local_self_test() -> None:
    print("Running v1.5 Hybrid Geometry & Head-Selective Knockout CPU Self-Test...", flush=True)
    # 1. Verify reviewer's exact 1D commuting counterexample: omega_t = a_t * [1, 1.025, 1.025]
    t = torch.linspace(-1.8, 1.8, 91, dtype=torch.float64)
    w_1d = t.unsqueeze(-1) * torch.tensor([1.0, 1.025, 1.025], dtype=torch.float64)
    jk_over_i = float(w_1d[:, 1:].abs().mean() / w_1d[:, 0].abs().mean())
    gram_1d = torch.einsum("ti,tj->ij", w_1d, w_1d)
    svd_1d = uncentered_svd_metrics_from_gram(gram_1d)
    cm_1d = compute_true_nonabelian_step_metrics(w_1d.unsqueeze(0))
    assert abs(jk_over_i - 1.025) < 1e-6
    assert abs(float(svd_1d["effective_rank"].item()) - 1.0) < 1e-6
    assert float(cm_1d["quat_comm_norm"].max().item()) < 1e-13
    assert float(cm_1d["comm_angle_deg"].max().item()) < 1e-11
    print(
        f"  [PASS 1] 1D counterexample: jk/i={jk_over_i:.3f}, er={svd_1d['effective_rank'].item():.6f}, "
        f"max_comm_angle={cm_1d['comm_angle_deg'].max().item():.2e} deg",
        flush=True,
    )

    # 2. Verify isotropic 3D omega produces high effective rank & large commutator angles
    torch.manual_seed(15)
    w_3d = 0.8 * torch.randn(4, 64, 3, dtype=torch.float64)
    gram_3d = torch.einsum("bti,btj->ij", w_3d, w_3d)
    svd_3d = uncentered_svd_metrics_from_gram(gram_3d)
    cm_3d = compute_true_nonabelian_step_metrics(w_3d)
    assert float(svd_3d["effective_rank"].item()) > 2.8
    assert float(cm_3d["comm_angle_deg"].mean().item()) > 10.0
    print(
        f"  [PASS 2] Isotropic 3D: er={svd_3d['effective_rank'].item():.4f}, "
        f"mean_comm_angle={cm_3d['comm_angle_deg'].mean().item():.2f} deg",
        flush=True,
    )

    # 3. Verify exact baseline parity + head-selective I2b isolation + generalized T=64 parity on 4-Role Hybrid
    cfg = GradedGauge124MConfig(
        vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=1,
        n_na_blocks=15, n_layers=2, base_d_ff=512,
    )
    for arm in ("split_4role_so3_hybrid_dekker_60_4", "split_pure_so3_qk_only_dekker_60_4", "split_pure_so3_dekker_60_4"):
        m = GradedGaugeBPETransformer124M(cfg, arm=arm).eval()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            lg_ref, _, _ = m(x)
            with head_selective_intervention_context(m, so3_mode="none"):
                lg_wrap, _, _ = m(x)
            err_wrap = float((lg_ref - lg_wrap).abs().max().item())
            assert err_wrap < 1e-5, f"Wrap parity failed on {arm}: {err_wrap}"

            lg_ord = forward_124m_short_operator_diagnostic(m, x, "ordered")
            err_ord = float((lg_ref - lg_ord).abs().max().item())
            assert err_ord < 1e-5, f"T=64 ordered parity failed on {arm}: {err_ord}"

            # Head-selective I2b: projecting head 0 must leave head 1 omega bitwise identical!
            _, u1 = collect_true_geometry_stats(m, [x])
            cap_base, cap_h0 = {}, {}
            with head_selective_intervention_context(m, so3_mode="none", capture_omega_fn=lambda l, w: cap_base.__setitem__(l, w.clone())):
                m(x)
            with head_selective_intervention_context(m, so3_mode="rank1_normpres", u1_axes=u1, target_heads=[0], capture_omega_fn=lambda l, w: cap_h0.__setitem__(l, w.clone())):
                m(x)
            assert torch.equal(cap_base[0][:, 1], cap_h0[0][:, 1]), f"Head 1 mutated during head-0-only knockout on {arm}"
            assert not torch.allclose(cap_base[0][:, 0], cap_h0[0][:, 0]), f"Head 0 unchanged during head-0 knockout on {arm}"
    print("  [PASS 3] Exact wrap parity, generalized T=64 ordered parity, & head-selective I2b mask verified across all 3 arms!", flush=True)


# ---------------------------------------------------------------------------
# 5. Modal H100 Remote Entrypoint (`V15-C1`, <$0.50)
# ---------------------------------------------------------------------------

try:
    import modal

    app = modal.App("gauge-rope-v15-hybrid-audit")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=False)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("gauge_rope", "modal_gauge_124m", "modal_autopsy_124m")
    )

    @app.function(
        gpu="H100",
        timeout=1800,
        volumes={"/cache": data_vol},
        image=image,
    )
    def run_v15_hybrid_geometry_and_t64_audit(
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

        mix_tag = f"_py{int(round(python_mix_frac * 100))}"
        ckpt_dir = Path("/cache/gauge_checkpoints")

        # Disjoint calibration chunks for fitting u1: tail of train_505M.bin (100% disjoint from all val/test splits!)
        def _make_contiguous_batches(mm: np.memmap, offset: int, n_chunks: int = 32, T_seq: int = 1024, bs: int = 8) -> List[torch.Tensor]:
            arr = np.stack([mm[offset + c * T_seq : offset + (c + 1) * T_seq] for c in range(n_chunks)]).astype(np.int64)
            return [torch.from_numpy(arr[i : i + bs]).cuda() for i in range(0, len(arr), bs)]

        cal_offset = len(train_mm) - 32 * 1024 - 1
        train_cal_batches = _make_contiguous_batches(train_mm, cal_offset, n_chunks=32)
        fw_val_batches = _make_contiguous_batches(val_mm, 0, n_chunks=32)
        py_val_batches = _make_contiguous_batches(code_mm, 0, n_chunks=32)
        lam_val_seqs = [np.asarray(ex[0], dtype=np.int64) for ex in lambada_examples[:64]]
        # Pad/truncate LAMBADA diagnostic batch not needed; we measure FW & Python at full T=1024.
        print(f"[Init] GPU={torch.cuda.get_device_name(0)} | Loaded shards + WT-103 ({len(wt_tokens):,d} tok) + LAMBADA ({len(lambada_examples)}) in {time.time() - t0:.1f}s", flush=True)

        # T=64 batches (identical RNG 202612 to V14-C2 for exact apples-to-apples comparison!)
        rng_d = np.random.default_rng(202612)
        T_diag, n_diag = 64, 256
        fw64_st = rng_d.integers(0, len(val_mm) - T_diag - 2, size=n_diag)
        py64_st = rng_d.integers(0, len(code_mm) - T_diag - 2, size=n_diag)
        fw64_x = torch.from_numpy(np.stack([val_mm[st : st + T_diag] for st in fw64_st]).astype(np.int64)).cuda()
        fw64_y = torch.from_numpy(np.stack([val_mm[st + 1 : st + 1 + T_diag] for st in fw64_st]).astype(np.int64)).cuda()
        py64_x = torch.from_numpy(np.stack([code_mm[st : st + T_diag] for st in py64_st]).astype(np.int64)).cuda()
        py64_y = torch.from_numpy(np.stack([code_mm[st + 1 : st + 1 + T_diag] for st in py64_st]).astype(np.int64)).cuda()

        def _eval_t64_for_model(m: GradedGaugeBPETransformer124M, seed: int) -> Dict[str, Any]:
            n_layers = len(m.blocks)
            rec: Dict[str, Any] = {"seed": seed, "T": T_diag, "n_seqs": n_diag, "n_layers": n_layers}
            for sname, xs_t, ys_t in (("fineweb", fw64_x, fw64_y), ("python", py64_x, py64_y)):
                ord_sum = 0.0
                e2e_sums = {"pairwise_additive": 0.0, "geope_additive": 0.0}
                fzn_sums = {"pairwise_additive": 0.0, "geope_additive": 0.0}
                l_sums = {"pairwise_additive": [0.0] * n_layers, "geope_additive": [0.0] * n_layers}
                tot_tok = 0
                for i0 in range(0, n_diag, 32):
                    xb, yb = xs_t[i0 : i0 + 32], ys_t[i0 : i0 + 32]
                    tot_tok += yb.numel()
                    with torch.no_grad():
                        lg_ord, streams = forward_124m_short_operator_diagnostic(
                            m, xb, "ordered", frozen_streams=None, perturb_layer=None, return_streams=True
                        )
                        ord_sum += float(F.cross_entropy(lg_ord.reshape(-1, lg_ord.shape[-1]), yb.reshape(-1), reduction="sum").item())
                        for op in ("pairwise_additive", "geope_additive"):
                            lg_e = forward_124m_short_operator_diagnostic(m, xb, op, frozen_streams=None, perturb_layer=None)
                            e2e_sums[op] += float(F.cross_entropy(lg_e.reshape(-1, lg_e.shape[-1]), yb.reshape(-1), reduction="sum").item())
                            lg_f = forward_124m_short_operator_diagnostic(m, xb, op, frozen_streams=streams, perturb_layer=None)
                            fzn_sums[op] += float(F.cross_entropy(lg_f.reshape(-1, lg_f.shape[-1]), yb.reshape(-1), reduction="sum").item())
                            for li in range(n_layers):
                                lg_li = forward_124m_short_operator_diagnostic(m, xb, op, frozen_streams=streams, perturb_layer=li)
                                l_sums[op][li] += float(F.cross_entropy(lg_li.reshape(-1, lg_li.shape[-1]), yb.reshape(-1), reduction="sum").item())
                o_n = ord_sum / tot_tok
                def _pack(p_s: float, g_s: float) -> Dict[str, float]:
                    pn, gn = p_s / tot_tok, g_s / tot_tok
                    dpo, dgo = pn - o_n, gn - o_n
                    return {
                        "ordered": round(o_n, 5),
                        "pairwise_additive": round(pn, 5),
                        "geope_additive": round(gn, 5),
                        "delta_pairwise_minus_ordered": round(dpo, 5),
                        "delta_geope_minus_ordered": round(dgo, 5),
                        "delta_geope_minus_pairwise": round(gn - pn, 5),
                        "within_interval_share": round(dpo / dgo if abs(dgo) > 1e-9 else 0.0, 4),
                    }
                l_dpo = [round(l_sums["pairwise_additive"][li] / tot_tok - o_n, 5) for li in range(n_layers)]
                l_dgo = [round(l_sums["geope_additive"][li] / tot_tok - o_n, 5) for li in range(n_layers)]
                s_dpo, s_dgo = sum(l_dpo), sum(l_dgo)
                rec[sname] = {
                    "end_to_end": _pack(e2e_sums["pairwise_additive"], e2e_sums["geope_additive"]),
                    "frozen_stream_all_layers": _pack(fzn_sums["pairwise_additive"], fzn_sums["geope_additive"]),
                    "single_layer_frozen_stream": {
                        "per_layer_delta_pairwise_minus_ordered": l_dpo,
                        "per_layer_delta_geope_minus_ordered": l_dgo,
                        "sum_delta_pairwise_minus_ordered": round(s_dpo, 5),
                        "sum_delta_geope_minus_ordered": round(s_dgo, 5),
                        "sum_delta_geope_minus_pairwise": round(s_dgo - s_dpo, 5),
                        "sum_within_interval_share": round(s_dpo / s_dgo if abs(s_dgo) > 1e-9 else 0.0, 4),
                    },
                }
            return rec

        hybrid_per_seed: List[Dict[str, Any]] = []
        qk_t64_per_seed: List[Dict[str, Any]] = []

        for s in seeds:
            ckpt_hyb = ckpt_dir / f"split_4role_so3_hybrid_dekker_60_4_124m{mix_tag}_{steps}steps_s{s}.pt"
            assert ckpt_hyb.exists(), f"Missing checkpoint: {ckpt_hyb}"
            # Load in bf16 for exact trained-inference parity on Part A & Part B
            m = load_saved_gauge_checkpoint(ckpt_hyb, device="cuda", dtype=torch.bfloat16)
            assert isinstance(m, GradedGaugeBPETransformer124M)
            m.set_vault_mscale(False, orig_max_len=1024)
            m.eval()

            # Pre-flight GPU parity check for wrapper in bf16
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_chk = fw64_x[:4]
                lg_ref, _, _ = m(x_chk)
                with head_selective_intervention_context(m, so3_mode="none"):
                    lg_w, _, _ = m(x_chk)
                err_w = float((lg_ref.float() - lg_w.float()).norm().item() / max(1e-8, lg_ref.float().norm().item()))
                assert err_w < 1e-4, f"GPU bf16 wrap parity failed on hybrid s{s}: w={err_w}"

            # Part A: True 3D Non-Abelian Geometry on disjoint val shards + disjoint train-tail u1 fit
            _, u1_cal = collect_true_geometry_stats(m, train_cal_batches)
            geo_fw_val, u1_fw_val = collect_true_geometry_stats(m, fw_val_batches)
            geo_py_val, u1_py_val = collect_true_geometry_stats(m, py_val_batches)
            u1_cos_fw = float((u1_cal * u1_fw_val).sum(dim=-1).abs().mean().item())
            u1_cos_py = float((u1_cal * u1_py_val).sum(dim=-1).abs().mean().item())
            u1_cos_fw_slow = float((u1_cal[:, 0] * u1_fw_val[:, 0]).sum(dim=-1).abs().mean().item())
            u1_cos_fw_fast = float((u1_cal[:, 1] * u1_fw_val[:, 1]).sum(dim=-1).abs().mean().item())

            # Part B: Causal Head-Selective Rank-1 Knockouts (Slow QKV h=0 vs Fast Q/K h=1 vs Both)
            knockout_modes = [
                ("baseline", "none", None),
                ("slow_qkv_only_I2b", "rank1_normpres", [0]),
                ("fast_qk_only_I2b", "rank1_normpres", [1]),
                ("both_so3_I2b", "rank1_normpres", [0, 1]),
                ("slow_qkv_only_I2a", "rank1_proj", [0]),
            ]
            ko_results: Dict[str, Any] = {}
            for kname, smode, theads in knockout_modes:
                with head_selective_intervention_context(m, so3_mode=smode, u1_axes=u1_cal, target_heads=theads):
                    fw5 = eval_full_disjoint_shard(m, val_mm, seq_len=1024, device="cuda")
                    wt = eval_full_disjoint_shard(m, wt_tokens, seq_len=1024, device="cuda")
                    lam = eval_lambada_batched(m, lambada_examples, batch_size=32, device="cuda")
                    py = eval_structured_code_fast(m, py_precomp, device="cuda")
                    m.set_vault_mscale(True, orig_max_len=1024)
                    d16 = eval_single_doc_16k(m, docs16k, device="cuda")
                    m.set_vault_mscale(False, orig_max_len=1024)
                ko_results[kname] = {
                    "fw_5M_nll": round(float(fw5["nll_nats"]), 5),
                    "wt103_ppl": round(float(wt["ppl"]), 3),
                    "lambada_ppl": round(float(lam["lambada_ppl"]), 3),
                    "lambada_acc": round(float(lam["lambada_acc"]), 4),
                    "py_all_nll": round(float(py["code_all_nll"]), 5),
                    "py_indent8_nll": round(float(py["code_first_tok_indent8_nll"]), 5),
                    "py_indent12_nll": round(float(py["code_first_tok_indent12_nll"]), 5),
                    "doc16k_q4_vm_nll": round(float(d16["quarter_means_nats"][3]), 5),
                }

            del m
            torch.cuda.empty_cache()

            # Part C: Frozen-Stream & Single-Layer T=64 3-Operator Diagnostic on 4-Role Hybrid (fp32, exact V14-C2 parity)
            m32 = load_saved_gauge_checkpoint(ckpt_hyb, device="cuda", dtype=torch.float32)
            assert isinstance(m32, GradedGaugeBPETransformer124M)
            m32.set_vault_mscale(False, orig_max_len=1024)
            m32.eval()
            with torch.no_grad():
                lg_r32, _, _ = m32(fw64_x[:4])
                lg_o32 = forward_124m_short_operator_diagnostic(m32, fw64_x[:4], "ordered")
                err_o = float((lg_r32 - lg_o32).norm().item() / max(1e-8, lg_r32.norm().item()))
                assert err_o < 1e-5, f"GPU fp32 T=64 ordered parity failed on hybrid s{s}: o={err_o}"
            t64_hyb = _eval_t64_for_model(m32, seed=s)
            del m32
            torch.cuda.empty_cache()

            print(
                f"[4-Role Hybrid s{s}] FW er(slow/fast)=({geo_fw_val['per_head']['slow_qkv_h0']['effective_rank_mean']:.3f}/"
                f"{geo_fw_val['per_head']['fast_qk_h1']['effective_rank_mean']:.3f}) | "
                f"comm_ang(slow/fast)=({geo_fw_val['per_head']['slow_qkv_h0']['comm_angle_deg_mean']:.2f}°/"
                f"{geo_fw_val['per_head']['fast_qk_h1']['comm_angle_deg_mean']:.2f}°) | "
                f"dFW(slowI2b/fastI2b/bothI2b)=({ko_results['slow_qkv_only_I2b']['fw_5M_nll']-ko_results['baseline']['fw_5M_nll']:+.4f}/"
                f"{ko_results['fast_qk_only_I2b']['fw_5M_nll']-ko_results['baseline']['fw_5M_nll']:+.4f}/"
                f"{ko_results['both_so3_I2b']['fw_5M_nll']-ko_results['baseline']['fw_5M_nll']:+.4f}) | "
                f"T64 fzn share FW={t64_hyb['fineweb']['frozen_stream_all_layers']['within_interval_share']*100:.1f}% "
                f"Py={t64_hyb['python']['frozen_stream_all_layers']['within_interval_share']*100:.1f}%",
                flush=True,
            )

            hybrid_per_seed.append({
                "seed": s,
                "parity": {"wrap_bf16_rel_err": err_w, "t64_fp32_ord_rel_err": err_o},
                "u1_calibration_source": "train_505M.bin tail (32x1024, disjoint from all val/test splits)",
                "u1_split_cosine": {
                    "fineweb_all": round(u1_cos_fw, 4),
                    "fineweb_slow_qkv": round(u1_cos_fw_slow, 4),
                    "fineweb_fast_qk": round(u1_cos_fw_fast, 4),
                    "python_all": round(u1_cos_py, 4),
                },
                "true_geometry_fineweb": geo_fw_val,
                "true_geometry_python": geo_py_val,
                "head_selective_knockouts": ko_results,
                "t64_unconfounded": t64_hyb,
            })

            # Also run true geometry (bf16) + T=64 (fp32) on saved `SO(3) Q/K-only` checkpoint for direct comparison!
            ckpt_qk = ckpt_dir / f"split_pure_so3_qk_only_dekker_60_4_124m{mix_tag}_{steps}steps_s{s}.pt"
            if ckpt_qk.exists():
                mq_bf = load_saved_gauge_checkpoint(ckpt_qk, device="cuda", dtype=torch.bfloat16)
                assert isinstance(mq_bf, GradedGaugeBPETransformer124M)
                mq_bf.set_vault_mscale(False, orig_max_len=1024)
                mq_bf.eval()
                geo_qk_fw, _ = collect_true_geometry_stats(mq_bf, fw_val_batches)
                geo_qk_py, _ = collect_true_geometry_stats(mq_bf, py_val_batches)
                del mq_bf
                torch.cuda.empty_cache()

                mq32 = load_saved_gauge_checkpoint(ckpt_qk, device="cuda", dtype=torch.float32)
                assert isinstance(mq32, GradedGaugeBPETransformer124M)
                mq32.set_vault_mscale(False, orig_max_len=1024)
                mq32.eval()
                t64_qk = _eval_t64_for_model(mq32, seed=s)
                del mq32
                torch.cuda.empty_cache()

                print(
                    f"[SO(3) Q/K-only s{s}] FW er={geo_qk_fw['overall_effective_rank_mean']:.3f} | "
                    f"T64 fzn share FW={t64_qk['fineweb']['frozen_stream_all_layers']['within_interval_share']*100:.1f}% "
                    f"Py={t64_qk['python']['frozen_stream_all_layers']['within_interval_share']*100:.1f}%",
                    flush=True,
                )
                qk_t64_per_seed.append({
                    "seed": s,
                    "true_geometry_fineweb": geo_qk_fw,
                    "true_geometry_python": geo_qk_py,
                    "t64_unconfounded": t64_qk,
                })

        wall = time.time() - t0
        return {
            "wall_sec": round(wall, 2),
            "est_usd": round(wall * H100_RATE_PER_SEC, 3),
            "hybrid_per_seed": hybrid_per_seed,
            "qk_only_per_seed": qk_t64_per_seed,
        }

    @app.local_entrypoint()
    def modal_main(seeds: str = "0,1,2", out: str = "results/v15_hybrid_true_geometry_and_t64.json") -> None:
        seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
        res = run_v15_hybrid_geometry_and_t64_audit.remote(seeds=seed_list)
        out_p = _REPO_DIR / out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {out_p} (${res['est_usd']}, {res['wall_sec']}s)", flush=True)

except ImportError:
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-self-test", action="store_true")
    args = parser.parse_args()
    if args.local_self_test:
        run_local_self_test()
    else:
        print("Run with `--local-self-test` locally or via `modal run modal_v15_hybrid_geometry_audit.py`.")
