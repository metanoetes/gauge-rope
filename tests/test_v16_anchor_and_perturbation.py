"""Unit tests for v1.6 autonomous persistent attention anchor (`5a`) and exact matched
non-commuting perturbation controls (`5b`) (`PREREG_V16`).
"""

from __future__ import annotations

import math

import torch

from analyze_v16_autonomous_anchor import forward_v16_autonomous
from gauge_rope import GaugeCausalTransformer, flash_spiral_sdpa
from gauge_rope.graded_124m import GradedGauge124MConfig, GradedGaugeBPETransformer124M
from modal_autopsy_124m import project_omega_rank1, uncentered_svd_metrics_from_gram
from modal_v15_hybrid_geometry_audit import compute_true_nonabelian_step_metrics
from modal_v16_matched_perturbation_audit import (
    audit_perturbed_geometry_and_match,
    calibrate_u1_and_rigid_phi,
    geodesic_step_distance_deg,
    perturb_omega_matched_swirl,
    perturb_omega_rigid_so3,
    v16_perturbation_context,
)


def test_flash_spiral_sdpa_anchor_channel_exact_algebraic_identity() -> None:
    """Verify unmodified SDPA with `q_anchor`/`k_anchor` equals explicit causal attention with
    additive logit `+ q_anchor_t * k_anchor_s` to `< 1e-5`!"""
    torch.manual_seed(1610)
    B, H, T, D = 2, 4, 24, 16
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    clk = torch.cumsum(torch.rand(B, H, T) * 0.4 + 0.1, dim=-1)
    lams = torch.tensor([0.001, 0.01, 0.0005, 0.02])
    q_anc = torch.rand(B, H, T, 1) * 2.5
    k_anc = torch.sigmoid(torch.randn(B, H, T, 1))

    out_sdpa = flash_spiral_sdpa(q, k, v, clk, lams, q_anchor=q_anc, k_anchor=k_anc)

    # Explicit reference
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
    scores = scores - lams.view(1, H, 1, 1) * (clk.unsqueeze(-1) - clk.unsqueeze(-2))
    scores = scores + torch.matmul(q_anc, k_anc.transpose(-1, -2))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    out_ref = torch.matmul(torch.softmax(scores, dim=-1), v)
    assert torch.allclose(out_sdpa, out_ref, atol=1e-5, rtol=1e-5)


def test_v16_autonomous_arms_strict_causality_and_fast_forward_parity() -> None:
    """Verify `graded_so2_so3_cay2_fixed_sink`, `_anchor`, and `_ssmax` are strictly causal,
    parameter-matched, and match `forward_v16_autonomous` to `< 1e-5`."""
    torch.manual_seed(1611)
    x = torch.randint(0, 6, (3, 24))
    x[:, 0] = 6
    x_fut = x.clone()
    x_fut[:, 12:] = (x_fut[:, 12:] + 1) % 6

    m_base = GaugeCausalTransformer(vocab_size=8, n_classes=60, arm="graded_so2_so3_cay2_stab", param_match=True).eval()
    p_ref = m_base.count_parameters()
    for arm in ("graded_so2_so3_cay2_fixed_sink", "graded_so2_so3_cay2_anchor", "graded_so2_so3_cay2_ssmax"):
        m = GaugeCausalTransformer(vocab_size=8, n_classes=60, arm=arm, param_match=True).eval()
        if arm == "graded_so2_so3_cay2_fixed_sink":
            assert m.count_parameters() == p_ref, f"fixed_sink must add +0 params: {m.count_parameters()} vs {p_ref}"
        else:
            assert abs(m.count_parameters() - p_ref) <= 256, f"Param mismatch for {arm}: {m.count_parameters()} vs {p_ref}"
        with torch.no_grad():
            lg_all, _ = m(x, return_all_positions=True)
            lg_fut, _ = m(x_fut, return_all_positions=True)
            assert torch.allclose(lg_all[:, :12], lg_fut[:, :12], atol=1e-5), f"Causality leak in {arm}!"

            lg_last = m(x)[0]
            res_v16 = forward_v16_autonomous(m, x)
            assert float((lg_last - res_v16["logits"]).abs().max().item()) < 1e-5

            if arm == "graded_so2_so3_cay2_fixed_sink":
                # Verify inference-only fixed sink on baseline with identical weights matches fixed_sink arm,
                # and disabling fixed sink recovers exact unmodified baseline!
                m_base.load_state_dict(m.state_dict())
                lg_inf = forward_v16_autonomous(m_base, x, force_fixed_sink=True)["logits"]
                assert float((lg_last - lg_inf).abs().max().item()) < 1e-5
                lg_base = m_base(x)[0]
                lg_abl = forward_v16_autonomous(m, x, disable_autonomous_scaling=True)["logits"]
                assert float((lg_base - lg_abl).abs().max().item()) < 1e-5


def test_v16_matched_swirl_and_rigid_so3_exact_invariants() -> None:
    """Verify `M1_swirl` matches `I2b` pointwise in norm, L2 displacement, and SO(3) geodesic step,
    while `M2_rigid_so3` preserves 3D rank & commutators identically and matches blockwise RMS."""
    torch.manual_seed(1612)
    w = 0.75 * torch.randn(3, 2, 6, 32, 3)
    # Include an exact collinear vector along u1 to verify zero-singularity smoothness
    gram = torch.einsum("bhnti,bhntj->hnij", w.double(), w.double())
    u1 = uncentered_svd_metrics_from_gram(gram)["u1"].float()
    w[0, 0, 0, 0] = 1.2 * u1[0, 0]
    w[0, 0, 0, 1] = 0.0

    w_i2b = project_omega_rank1(w, u1, preserve_norm=True)
    w_sw = perturb_omega_matched_swirl(w, u1)
    assert torch.isfinite(w_sw).all()
    assert torch.allclose(w_sw[0, 0, 0, 0], w[0, 0, 0, 0], atol=1e-5)
    assert torch.allclose(w_sw[0, 0, 0, 1], torch.zeros(3), atol=1e-7)
    assert torch.allclose(torch.linalg.vector_norm(w_sw, dim=-1), torch.linalg.vector_norm(w, dim=-1), atol=1e-5)
    assert torch.allclose(
        torch.linalg.vector_norm(w_sw - w, dim=-1),
        torch.linalg.vector_norm(w_i2b - w, dim=-1),
        atol=1e-5,
    )
    assert float((geodesic_step_distance_deg(w_sw, w) - geodesic_step_distance_deg(w_i2b, w)).abs().max().item()) < 1e-3

    # Rigid SO(3) automorphism
    u_exp = u1.double().view(1, 2, 6, 1, 3)
    w_perp = w.double() - (w.double() * u_exp).sum(dim=-1, keepdim=True) * u_exp
    ratio = ((w_i2b.double() - w.double()) ** 2).sum(dim=(0, 3, 4)) / (2.0 * (w_perp ** 2).sum(dim=(0, 3, 4)))
    phi = torch.acos((1.0 - ratio).clamp(-1.0, 1.0)).float()
    w_rig = perturb_omega_rigid_so3(w, u1, phi)

    cm_raw = compute_true_nonabelian_step_metrics(w)["comm_angle_deg"]
    cm_rig = compute_true_nonabelian_step_metrics(w_rig)["comm_angle_deg"]
    assert float((cm_raw - cm_rig).abs().max().item()) < 1e-3

    # End-to-end 4-Role Hybrid parity & geometry audit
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
        u1_m, phi_m, _ = calibrate_u1_and_rigid_phi(m, [x])
        st_sw = audit_perturbed_geometry_and_match(m, [x], "matched_swirl", u1_m, phi_m)
        st_rg = audit_perturbed_geometry_and_match(m, [x], "matched_rigid_so3", u1_m, phi_m)
        assert abs(st_sw["fast_qk_h1"]["l2_rms_ratio_vs_i2b"] - 1.0) < 1e-4
        assert abs(st_rg["fast_qk_h1"]["l2_rms_ratio_vs_i2b"] - 1.0) < 1e-3


def test_v16_dilution_and_drift_fits_reproducible_from_committed_jsons() -> None:
    """Verify `results/v16_dilution_and_drift_fits.json` matches direct recomputation from raw v14/v15 JSONs."""
    import json
    from pathlib import Path
    from analyze_v16_dilution_and_drift_fits import compute_all_fits

    repo = Path(__file__).resolve().parent.parent
    saved = json.loads((repo / "results" / "v16_dilution_and_drift_fits.json").read_text())
    recomp = compute_all_fits()
    assert saved == recomp
    assert abs(saved["dilution_law_v14"]["l16_plugin"]["c"] - 147.9344) < 1e-3
    assert abs(saved["dilution_law_v14"]["l16_plugin"]["unseen_max_abs_err_pp"] - 0.8315) < 1e-3
    assert abs(saved["dilution_law_v15"]["l16_plugin"]["c"] - 151.5393) < 1e-3
    assert saved["v15_longest_horizon_pooled_exact"]["live"]["correct"] == 88
    assert saved["v15_longest_horizon_pooled_exact"]["snap32_only"]["correct"] == 188
    assert saved["v15_longest_horizon_pooled_exact"]["start_restore_only"]["correct"] == 848
    assert saved["v15_longest_horizon_pooled_exact"]["snap32_plus_start_restore"]["correct"] == 1846
    assert saved["v15_longest_horizon_pooled_exact"]["exact_plus_start_restore"]["correct"] == 1847


def test_v16_matched_perturbation_intervals_reproducible_from_committed_json() -> None:
    """Verify `results/v16_matched_perturbation_intervals.json` matches deterministic recomputation."""
    import json
    from pathlib import Path
    from analyze_v16_matched_perturbation_intervals import compute_v16_c1_intervals

    repo = Path(__file__).resolve().parent.parent
    saved = json.loads((repo / "results" / "v16_matched_perturbation_intervals.json").read_text())
    recomp = compute_v16_c1_intervals()
    assert saved == recomp
    fw_m1 = saved["comparisons"]["both_so3"]["fw_5M_nll"]["vs_M1_swirl"]
    assert fw_m1["n_seeds_I2b_gt_ctrl"] == 3
    assert fw_m1["paired_diff"]["t95_excludes_zero"] is True
    assert fw_m1["ratio"]["log_t95_excludes_one"] is True
    slow_lam_m1 = saved["comparisons"]["slow_qkv"]["lambada_ppl"]["vs_M1_swirl"]
    assert slow_lam_m1["paired_diff"]["t95_excludes_zero"] is False
    assert slow_lam_m1["ratio"]["valid"] is False

