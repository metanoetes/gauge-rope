"""Unit tests for v1.5 causal START-mass logit shift, Value-only ablation, prototype snapping,
and true 3D non-Abelian geometry / head-selective knockout invariants (`PREREG_V15`).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from analyze_v15_causal_dilution_and_stabilization import (
    _head_causal_attn_with_anchor_shift,
    forward_v15_surgical,
    periodic_proto_snap_scan,
)
from gauge_rope.graded_124m import GradedGauge124MConfig, GradedGaugeBPETransformer124M
from gauge_rope import GaugeCausalTransformer, parallel_quat_scan, quat_cayley2
from modal_autopsy_124m import uncentered_svd_metrics_from_gram
from modal_gauge_124m import forward_124m_short_operator_diagnostic
from modal_v15_hybrid_geometry_audit import (
    collect_true_geometry_stats,
    compute_true_nonabelian_step_metrics,
    head_selective_intervention_context,
)


def test_exact_start_logit_shift_preserves_non_anchor_ratios_and_hits_target_mass() -> None:
    """Verify `Delta z = logit(b) - logit(a)` sets anchor mass to `b` identically while
    preserving every non-anchor relative attention weight ratio `p'_s / p'_{s'} == p_s / p_{s'}`!
    """
    torch.manual_seed(1501)
    B, T, Dh = 3, 24, 16
    q = torch.randn(B, T, Dh)
    k = torch.randn(B, T, Dh)
    v = torch.randn(B, T, Dh)
    clk = torch.cumsum(torch.rand(B, T) * 0.5 + 0.1, dim=-1)
    lam = 0.002

    # Reference unmodified final-row probabilities
    scores = torch.matmul(q[:, -1:, :], k.transpose(-1, -2)).squeeze(1) / math.sqrt(Dh)
    scores = scores - lam * (clk[:, -1:] - clk)
    w_base = torch.softmax(scores, dim=-1)

    for target_b in (0.90, 0.23, 0.036):
        out_mod, obs_st, eff_st = _head_causal_attn_with_anchor_shift(
            q, k, v, clk, lam, anchor_mode="start_final_t", target_mass=target_b
        )
        assert torch.allclose(obs_st, w_base[:, 0], atol=1e-6)
        assert torch.allclose(eff_st, torch.full_like(eff_st, target_b), atol=1e-6)
        # Verify exact algebraic output identity: o'_t = b * v_0 + ((1-b)/(1-a)) * (o_t - a * v_0)
        out_base = torch.matmul(w_base.unsqueeze(1), v).squeeze(1)
        a = w_base[:, 0:1]
        expected_out = target_b * v[:, 0, :] + ((1.0 - target_b) / (1.0 - a)) * (out_base - a * v[:, 0, :])
        assert torch.allclose(out_mod[:, -1, :], expected_out, atol=1e-5)

        # Also test `start_all_t` hits exact target_b at final query AND preserves causal invariance
        out_all, obs_all, eff_all = _head_causal_attn_with_anchor_shift(
            q, k, v, clk, lam, anchor_mode="start_all_t", target_mass=target_b, chunk_q=8
        )
        assert torch.allclose(obs_all, w_base[:, 0], atol=1e-6)
        assert torch.allclose(eff_all, torch.full_like(eff_all, target_b), atol=1e-6)
        assert torch.allclose(out_all[:, -1, :], expected_out, atol=1e-5)


def test_same_network_value_ablation_preserves_exact_attention_and_parity() -> None:
    """Verify `forward_v15_surgical` matches `model(x)` to `<1e-5` unmodified, and disabling V
    transport preserves observed Layer-0 attention mass bitwise while altering output logits.
    """
    torch.manual_seed(1502)
    m = GaugeCausalTransformer(
        vocab_size=8, n_classes=60, arm="graded_so2_so3_cay2_stab",
        d_model=64, n_layers=2, n_heads=4, d_ff=116,
    ).eval()
    x = torch.randint(0, 6, (4, 20))
    x[:, 0] = 6  # START token

    with torch.no_grad():
        lg_ref = m(x)[0]
        res_base = forward_v15_surgical(m, x)
        assert float((lg_ref - res_base["logits"]).abs().max().item()) < 1e-5

        res_nov = forward_v15_surgical(m, x, disable_v_transport_heads=(0, 1))
        # Exact attention weights / START mass MUST be bitwise unchanged when only V transport is disabled!
        assert torch.allclose(res_base["obs_start_l0"], res_nov["obs_start_l0"], atol=1e-7)
        assert float((res_base["logits"] - res_nov["logits"]).abs().max().item()) > 1e-3


def test_periodic_proto_snap_is_exact_noop_on_exact_prototypes_and_resets_drift() -> None:
    """Verify periodic geodesic snapping leaves exact prototype trajectories untouched while resetting angular drift."""
    torch.manual_seed(1503)
    # Construct 2-element cyclic group Z_2 along x-axis (identity and 180 deg) as toy prototype set
    p0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    p1 = torch.tensor([0.0, 1.0, 0.0, 0.0])  # 180 deg about x
    protos = {(0, 0): torch.stack([p0, p1], dim=0)}

    # Build 65-step sequence: START = identity, then 64 repetitions of slightly biased 180 deg (178 deg -> 2 deg/step)
    B, H_na, T, B4 = 2, 2, 65, 4
    u = torch.zeros(B, H_na, T, B4, 4)
    u[..., 0] = 1.0
    # Slight bias: rotation angle 178 deg about x => half-angle 89 deg
    ang_rad = math.radians(178.0) / 2.0
    u_biased = torch.tensor([math.cos(ang_rad), math.sin(ang_rad), 0.0, 0.0])
    u[:, 0, 1:, 0, :] = u_biased

    # Unsnapped at t=64: 64 * (-2 deg) = -128 deg drift from identity!
    g_raw = parallel_quat_scan(u)
    dot_raw = g_raw[0, 0, -1, 0, 0].abs().item()
    err_raw_deg = (360.0 / math.pi) * math.acos(min(1.0, dot_raw))
    assert err_raw_deg > 100.0

    # Snapped every 8 moves: after 8 moves drift is 16 deg (< 90 deg midpoint) -> snaps cleanly back to identity!
    g_snap = periodic_proto_snap_scan(u, protos, snap_every=8)
    dot_snap = g_snap[0, 0, -1, 0, 0].abs().item()
    err_snap_deg = (360.0 / math.pi) * math.acos(min(1.0, dot_snap))
    assert err_snap_deg < 1e-4, f"Expected exact snap reset to identity, got {err_snap_deg} deg"


def test_true_3d_geometry_rejects_1d_commuting_counterexample_and_head_selective_knockout() -> None:
    """Directly verify reviewer's 1D counterexample `[1, 1.025, 1.025]` yields `er=1.0`, `comm_angle=0.0`,
    and verify head-selective `I2b` knockout & generalized `T=64` parity on `4-Role Hybrid`.
    """
    t = torch.linspace(-1.8, 1.8, 91, dtype=torch.float64)
    w_1d = t.unsqueeze(-1) * torch.tensor([1.0, 1.025, 1.025], dtype=torch.float64)
    assert abs(float(w_1d[:, 1:].abs().mean() / w_1d[:, 0].abs().mean()) - 1.025) < 1e-6
    svd_1d = uncentered_svd_metrics_from_gram(torch.einsum("ti,tj->ij", w_1d, w_1d))
    cm_1d = compute_true_nonabelian_step_metrics(w_1d.unsqueeze(0))
    assert abs(float(svd_1d["effective_rank"].item()) - 1.0) < 1e-6
    assert float(cm_1d["quat_comm_norm"].max().item()) < 1e-13
    assert float(cm_1d["comm_angle_deg"].max().item()) < 1e-11

    cfg = GradedGauge124MConfig(
        vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=1,
        n_na_blocks=15, n_layers=2, base_d_ff=512,
    )
    m = GradedGaugeBPETransformer124M(cfg, arm="split_4role_so3_hybrid_dekker_60_4").eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        lg_ref, _, _ = m(x)
        with head_selective_intervention_context(m, so3_mode="none"):
            lg_w, _, _ = m(x)
        lg_o = forward_124m_short_operator_diagnostic(m, x, "ordered")
        assert float((lg_ref - lg_w).abs().max().item()) < 1e-5
        assert float((lg_ref - lg_o).abs().max().item()) < 1e-5
        _, u1 = collect_true_geometry_stats(m, [x])
        cap0, cap1 = {}, {}
        with head_selective_intervention_context(m, so3_mode="none", capture_omega_fn=lambda l, w: cap0.__setitem__(l, w.clone())):
            m(x)
        with head_selective_intervention_context(m, so3_mode="rank1_normpres", u1_axes=u1, target_heads=[0], capture_omega_fn=lambda l, w: cap1.__setitem__(l, w.clone())):
            m(x)
        assert torch.equal(cap0[0][:, 1], cap1[0][:, 1])
        assert not torch.allclose(cap0[0][:, 0], cap1[0][:, 0])
