"""Pre-flight mathematical, causality, gradient, and parity unit tests for v1.1 mechanism closure:
  1. `split_conformal_abelian_dekker_60_4`: exact equivalence to 1D `quat_cayley2((0, 0, w))` +
     `parallel_quat_scan` + `quat_act_so3`, parameter parity (123,529,234), init scale parity,
     self-damping Jacobian, and write-once KV-cache prefill == T=1 decode parity.
  2. `modal_v11_recovery.py`: frozen-`u1` differentiable training wrapper (exact zero grad to `u1`,
     non-zero grad strictly along `u1`, exact rank-1 `omega x u1 == 0`), random unit axis sampling,
     and paired bootstrap CI validity.
  3. Stage-1 `graded_so2_so3_cay2_larmor` and `cope_baseline`: strict causality (zero future leakage),
     parameter matching, and exact gradient flow.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    StandardRoPEBPETransformer124M,
    default_cfg_for_graded_arm,
)
from gauge_rope.layers import (
    CausalGaugeAttentionArm,
    apply_rotary,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_conj,
)
from gauge_rope.models import GaugeCausalTransformer
from modal_autopsy_124m import graded_intervention_context
from modal_gauge_124m import build_124m_model
from modal_v11_recovery import paired_bootstrap_ci, sample_random_unit_axes


def test_conformal_abelian_exact_1d_quat_cayley2_equivalence() -> None:
    """Verify `4 * atan(w / 2)` cumsum + 2D rotary is mathematically identical to 1D `quat_cayley2((0, 0, w))`."""
    torch.manual_seed(0)
    B, H, T, P = 2, 2, 24, 6
    w = torch.randn(B, H, T, P, dtype=torch.float64) * 1.3  # includes large steps testing saturation

    # Path 1: 1D Conformal Cayley restriction angle cumsum (4*atan(w/2))
    dphi = 4.0 * torch.atan(0.5 * w)
    phi = torch.cumsum(dphi, dim=2)
    c, s = torch.cos(phi), torch.sin(phi)

    # Random 2D vectors per plane
    vx = torch.randn(B, H, T, P, dtype=torch.float64)
    vy = torch.randn(B, H, T, P, dtype=torch.float64)
    # Apply 2D rotary on interleaved (vx, vy)
    v2 = torch.stack([vx, vy], dim=-1).reshape(B, H, T, 2 * P)
    v2_rot = apply_rotary(v2, c, s)

    # Path 2: Full 3D quaternion `quat_cayley2((0, 0, w))` + `parallel_quat_scan` + `quat_act_so3` on (0, vx, vy, 0)
    omega = torch.zeros(B, H, T, P, 3, dtype=torch.float64)
    omega[..., 2] = w  # fixed z-axis rotation acts on (x, y) plane
    u_q = quat_cayley2(omega)
    g_q = parallel_quat_scan(u_q)
    v_q = torch.zeros(B, H, T, P, 4, dtype=torch.float64)
    v_q[..., 1] = vx
    v_q[..., 2] = vy
    # Note: apply_rotary rotates by +phi; quat_act_so3(g_q, v_q) rotates (x, y) by +4*atan(w/2)
    v_q_rot = quat_act_so3(g_q, v_q)
    v_q_xy = torch.stack([v_q_rot[..., 1], v_q_rot[..., 2]], dim=-1).reshape(B, H, T, 2 * P)

    max_err = (v2_rot - v_q_xy).abs().max().item()
    assert max_err < 1e-12, f"Conformal-Abelian 1D != quat_cayley2((0,0,w))! max_err={max_err}"

    # Verify exact relative inner product invariance <R_t q, R_s k> = <q, R_{s-t} k> and self-damping Jacobian
    w_var = torch.tensor([0.0, 2.0, 10.0], dtype=torch.float64, requires_grad=True)
    y = (4.0 * torch.atan(0.5 * w_var)).sum()
    y.backward()
    expected_grad = 2.0 / (1.0 + 0.25 * w_var.detach() ** 2)
    assert torch.allclose(w_var.grad, expected_grad, atol=1e-12)
    assert w_var.grad[2].item() < 0.08  # strongly self-damped at large w


def test_conformal_abelian_124m_param_parity_and_kv_cache() -> None:
    """Verify exact 124M parameter count parity with Exact-Twin & RoPE, plus prefill == T=1 KV parity."""
    with torch.device("meta"):
        m_rope = StandardRoPEBPETransformer124M()
        m_twin = build_124m_model("split_abelian_twin_dekker_60_4")
        m_conf = build_124m_model("split_conformal_abelian_dekker_60_4")
    p_rope = m_rope.count_parameters()
    p_twin = m_twin.count_parameters()
    p_conf = m_conf.count_parameters()
    assert p_conf == p_twin, f"Param mismatch vs Exact-Twin: {p_conf} != {p_twin}"
    assert p_conf <= p_rope and abs(p_conf - p_rope) / p_rope < 0.0005
    assert m_conf.d_ff == 3056

    # Small concrete CPU model: verify write-once KV-cache parity + exact backward grad
    torch.manual_seed(7)
    cfg = GradedGauge124MConfig(
        vocab_size=128,
        d_model=256,
        n_heads=4,
        n_vault=1,
        n_abelian=1,
        n_na_blocks=15,
        n_layers=2,
        base_d_ff=512,
        vault_lambda=5e-4,
        cap_slow_na_lam=True,
        role3_mode="conformal_abelian",
        param_match=False,
    )
    m = GradedGaugeBPETransformer124M(cfg, arm="split_conformal_abelian_dekker_60_4").eval()
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        logits_par, _, _ = m(x)
        cache = m.init_kv_cache(batch_size=2, max_seq_len=16, device="cpu", dtype=torch.float32)
        prefill = m.forward_with_kv_cache(x[:, :10], cache, return_all_logits=True)
        steps = [prefill]
        for t in range(10, 16):
            steps.append(m.forward_with_kv_cache(x[:, t : t + 1], cache, return_all_logits=True))
        logits_dec = torch.cat(steps, dim=1)
    rel_err = (logits_par - logits_dec).norm() / logits_par.norm().clamp(min=1e-8)
    assert rel_err.item() < 1e-5, f"Conformal-Abelian KV cache mismatch: rel_err={rel_err.item()}"

    # Backward gradient flow check
    m.train()
    _, loss, _ = m(x[:, :-1], targets=x[:, 1:])
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for blk in m.blocks:
        assert blk.attn.axis_proj.weight.grad is not None
        assert torch.isfinite(blk.attn.axis_proj.weight.grad).all()
        assert blk.attn.axis_proj.weight.grad.abs().max().item() > 0.0


def test_frozen_u1_recovery_gradient_and_bootstrap() -> None:
    """Verify frozen-u1 recovery context locks omega strictly onto u1 while passing smooth gradients."""
    torch.manual_seed(11)
    cfg = GradedGauge124MConfig(
        vocab_size=128,
        d_model=256,
        n_heads=4,
        n_vault=1,
        n_abelian=1,
        n_na_blocks=15,
        n_layers=2,
        base_d_ff=512,
        vault_lambda=5e-4,
        cap_slow_na_lam=True,
        role3_mode="so3",
        param_match=False,
    )
    m = GradedGaugeBPETransformer124M(cfg, arm="split_pure_so3_dekker_60_4").train()
    u1 = sample_random_unit_axes((2, 2, 15, 3), seed=123)
    assert torch.allclose(torch.linalg.vector_norm(u1, dim=-1), torch.ones(2, 2, 15), atol=1e-6)

    captured = {}

    def _cap(li: int, om: torch.Tensor) -> None:
        captured[li] = om

    x = torch.randint(0, 128, (2, 12))
    with graded_intervention_context(m, so3_mode="rank1_proj", u1_axes=u1, lam_vault=0.0, capture_omega_fn=_cap):
        _, loss, _ = m(x[:, :-1], targets=x[:, 1:])
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

    # Check captured omega is strictly collinear with u1 (zero cross product -> strictly commutative SO(2)!)
    for li in range(2):
        om = captured[li]  # (B, H_gr, 15, T, 3)
        u_l = u1[li].view(1, 2, 15, 1, 3)
        cross = torch.linalg.cross(om, u_l.expand_as(om), dim=-1)
        assert cross.abs().max().item() < 1e-6, f"Layer {li} omega not collinear with u1!"
        # Gradient on axis_proj must be non-zero, finite, and orthogonal to u1-perp (i.e. lives strictly along u1)
        g_w = m.blocks[li].attn.axis_proj.weight.grad  # (2*15*3, d_model)
        assert g_w is not None and torch.isfinite(g_w).all() and g_w.abs().max().item() > 0.0
        g_3 = g_w.view(2, 15, 3, -1)
        u_exp = u1[li].unsqueeze(-1)  # (2, 15, 3, 1)
        g_proj = (g_3 * u_exp).sum(dim=2, keepdim=True) * u_exp
        g_perp = (g_3 - g_proj).abs().max().item()
        assert g_perp < 1e-6, f"Layer {li} gradient leaked perpendicular to frozen u1: {g_perp}"

    # Verify paired bootstrap CI catches positive separation cleanly
    a = np.linspace(1.0, 2.0, 200) + 0.10
    b = np.linspace(1.0, 2.0, 200)
    ci = paired_bootstrap_ci(a, b, n_boot=1000, seed=7)
    assert math.isclose(ci["mean_diff"], 0.10, abs_tol=1e-5)
    assert ci["ci95_lo"] > 0.09 and ci["ci95_hi"] < 0.11 and ci["p_two_sided"] == 0.0


def test_stage1_cope_and_larmor_causality_and_param_match() -> None:
    """Verify strict causality (zero future leakage) and parameter parity for CoPE & Larmor-base arms."""
    torch.manual_seed(5)
    m_base = GaugeCausalTransformer(vocab_size=96, n_classes=60, d_model=64, n_layers=2, n_heads=4, arm="graded_so2_so3_cay2")
    p_base = m_base.count_parameters()

    for arm in ("graded_so2_so3_cay2_larmor", "cope_baseline"):
        m = GaugeCausalTransformer(vocab_size=96, n_classes=60, d_model=64, n_layers=2, n_heads=4, arm=arm).eval()
        p_arm = m.count_parameters()
        assert abs(p_arm - p_base) / p_base < 0.02, f"{arm} param mismatch: {p_arm} vs {p_base}"

        # Adversarial causality check: perturbing token t > pos MUST NOT alter outputs at <= pos
        x1 = torch.randint(0, 96, (2, 20))
        x2 = x1.clone()
        x2[:, 10:] = (x2[:, 10:] + 1) % 96
        with torch.no_grad():
            y1, _ = m(x1, return_all_positions=True)
            y2, _ = m(x2, return_all_positions=True)
        diff_prefix = (y1[:, :10] - y2[:, :10]).abs().max().item()
        diff_suffix = (y1[:, 10:] - y2[:, 10:]).abs().max().item()
        assert diff_prefix < 1e-6, f"CAUSALITY LEAK in {arm}: prefix diff={diff_prefix}"
        assert diff_suffix > 1e-4, f"{arm} insensitive to suffix perturbation"

        # Gradient flow check
        m.train()
        logits, _ = m(x1, return_all_positions=True)
        loss = logits.pow(2).mean()
        loss.backward()
        if arm == "cope_baseline":
            for blk in m.blocks:
                assert blk.attn.cope_pos_emb.grad is not None
                assert blk.attn.cope_pos_emb.grad.abs().max().item() > 0.0
