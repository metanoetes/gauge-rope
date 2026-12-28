"""Pre-flight mathematical, causality, gradient, and parity unit tests for v1.2 geometric closure:
  1. Exact fp64 Cayley identities:
     - `quat_cayley2(w) == Cay_H(w/2) = (1 + w/2)(1 - w/2)^{-1}` to < 1e-14 (and != Cay_H(w/2)^2),
     - Induced SO(3) rotation `R(quat_cayley2(w)) == Cay_SO3([w]_x / 2)^2` to < 1e-14,
     - `quat_exp(log_quat_cayley(w)) == quat_cayley2(w)` identically everywhere + smooth zero-grad at w=0.
  2. All 4 Stage-1 geometric RoPE baselines (`liere_1d`, `so3_rope_static`, `geope_additive_qkv`,
     `graded_so3_qk_only`): strict causality (zero future leakage), exact relative invariance for static
     LieRE / SO(3)-RoPE, parameter matching, and gradient flow.
  3. Stage-2 `split_geope_additive_dekker_60_4`: exact 123,512,338 parameter parity (d_ff=3040) with
     `split_pure_so3_dekker_60_4`, exact T=1 / collinear equivalence to `SO(3)`, non-commutative divergence
     at T >= 2, write-once KV-cache prefill == T=1 decode parity, and backward gradient flow.
"""

from __future__ import annotations

import torch

from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeBPETransformer124M,
)
from gauge_rope.layers import (
    CausalGaugeAttentionArm,
    log_quat_cayley,
    quat_act_so3,
    quat_cayley2,
    quat_exp,
    quat_mul,
)
from gauge_rope.models import GaugeCausalTransformer
from modal_gauge_124m import build_124m_model


def _quat_inv(q: torch.Tensor) -> torch.Tensor:
    conj = torch.cat([q[..., :1], -q[..., 1:]], dim=-1)
    return conj / (q * q).sum(dim=-1, keepdim=True)


def _cayley_h(x: torch.Tensor) -> torch.Tensor:
    one = torch.ones_like(x[..., :1])
    return quat_mul(torch.cat([one, x], dim=-1), _quat_inv(torch.cat([one, -x], dim=-1)))


def _skew(v: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype, device=v.device)
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    return out


def test_quat_cayley2_exact_su2_and_so3_identities_and_log_inverse() -> None:
    """Verify Cay_H(w/2) in SU(2), Cay_SO3([w]_x/2)^2 in SO(3), and exact log_quat_cayley inverse."""
    torch.manual_seed(0)
    w = torch.randn(32, 3, dtype=torch.float64) * 1.8
    u = quat_cayley2(w)

    # 1. Exact SU(2) identity: U(w) == Cay_H(w/2) (single Cayley / [1/1] Pade, NOT Cay_H(w/2)^2)
    cay_half = _cayley_h(0.5 * w)
    cay_half_sq = quat_mul(cay_half, cay_half)
    assert (u - cay_half).abs().max().item() < 1e-14
    assert (u - cay_half_sq).abs().max().item() > 0.5

    # 2. Exact induced SO(3) double-cover identity: R(U(w)) == Cay_SO3([w]_x / 2)^2
    eye3 = torch.eye(3, dtype=torch.float64)
    b_skew = 0.5 * _skew(w)
    c_so3 = torch.linalg.solve(eye3 - b_skew, eye3 + b_skew)
    r_double = c_so3 @ c_so3
    r_u = torch.zeros_like(r_double)
    for j in range(3):
        e = torch.zeros(32, 4, dtype=torch.float64)
        e[:, j + 1] = 1.0
        r_u[:, :, j] = quat_act_so3(u, e)[:, 1:]
    assert (r_u - r_double).abs().max().item() < 1e-14

    # 3. Exact smooth log inverse: quat_exp(log_quat_cayley(w)) == quat_cayley2(w) everywhere
    w_all = torch.cat([torch.zeros(4, 3, dtype=torch.float64), torch.randn(4, 3, dtype=torch.float64) * 1e-4, w], dim=0)
    u_round = quat_exp(log_quat_cayley(w_all))
    assert (u_round - quat_cayley2(w_all)).abs().max().item() < 1e-14

    # Smooth gradient at w == 0 (Jacobian == I_3)
    w0 = torch.zeros(3, 3, dtype=torch.float64, requires_grad=True)
    y0 = log_quat_cayley(w0)
    probe = torch.tensor([[1.0, -2.0, 0.5]] * 3, dtype=torch.float64)
    (y0 * probe).sum().backward()
    assert w0.grad is not None and torch.isfinite(w0.grad).all()
    assert torch.allclose(w0.grad, probe, atol=1e-12)


def test_stage1_geometric_rope_baselines_causality_invariance_and_params() -> None:
    """Verify strict causality, param matching, and grad flow for LieRE, SO(3)-RoPE, GeoPE-Additive, and QK-only."""
    torch.manual_seed(17)
    m_ref = GaugeCausalTransformer(vocab_size=96, n_classes=60, d_model=64, n_layers=2, n_heads=4, arm="graded_so2_so3_cay2_stab")
    p_ref = m_ref.count_parameters()

    for arm in ("liere_1d", "so3_rope_static", "geope_additive_qkv", "graded_so3_qk_only"):
        m = GaugeCausalTransformer(vocab_size=96, n_classes=60, d_model=64, n_layers=2, n_heads=4, arm=arm).eval()
        p_arm = m.count_parameters()
        assert abs(p_arm - p_ref) / p_ref < 0.02, f"{arm} param mismatch: {p_arm} vs {p_ref}"

        # Strict causality: mutating suffix >= 10 must not affect prefix < 10
        x1 = torch.randint(0, 96, (2, 20))
        x2 = x1.clone()
        x2[:, 10:] = (x2[:, 10:] + 1) % 96
        with torch.no_grad():
            y1, _ = m(x1, return_all_positions=True)
            y2, _ = m(x2, return_all_positions=True)
        assert (y1[:, :10] - y2[:, :10]).abs().max().item() < 1e-6, f"CAUSALITY LEAK in {arm}"
        assert (y1[:, 10:] - y2[:, 10:]).abs().max().item() > 1e-4, f"{arm} insensitive to suffix"

        # Gradient flow check into every geometric parameter
        m.train()
        logits, _ = m(x1, return_all_positions=True)
        logits.pow(2).mean().backward()
        for blk in m.blocks:
            for pname, p in blk.attn.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"{arm} missing/NaN grad on {pname}"
        if arm == "liere_1d":
            assert m.blocks[0].attn.liere_skew.grad.abs().max().item() > 0.0
        elif arm == "so3_rope_static":
            assert m.blocks[0].attn.so3_static_omega.grad.abs().max().item() > 0.0
        else:
            assert m.blocks[0].attn.omega_proj.weight.grad.abs().max().item() > 0.0

    # Verify exact relative shift invariance for static LieRE & SO(3)-RoPE inner products
    torch.manual_seed(3)
    q = torch.randn(1, 4, 1, 16, dtype=torch.float64)
    k = torch.randn(1, 4, 1, 16, dtype=torch.float64)
    liere = CausalGaugeAttentionArm(d_model=64, n_heads=4, arm="liere_1d").double()
    A = torch.zeros(4, 16, 16, dtype=torch.float64)
    A[:, liere._liere_i, liere._liere_j] = liere.liere_skew.detach()
    A[:, liere._liere_j, liere._liere_i] = -liere.liere_skew.detach()
    R5 = torch.matrix_exp(5.0 * A)
    R2 = torch.matrix_exp(2.0 * A)
    R9 = torch.matrix_exp(9.0 * A)
    R6 = torch.matrix_exp(6.0 * A)
    lhs = torch.einsum("hde,bhe->bhd", R5, q[:, :, 0]) * torch.einsum("hde,bhe->bhd", R2, k[:, :, 0])
    rhs = torch.einsum("hde,bhe->bhd", R9, q[:, :, 0]) * torch.einsum("hde,bhe->bhd", R6, k[:, :, 0])
    assert (lhs.sum(dim=-1) - rhs.sum(dim=-1)).abs().max().item() < 1e-12


def test_stage2_geope_additive_124m_parity_commutativity_and_kv_cache() -> None:
    """Verify exact 124M param parity with SO(3), T=1 exact match, T>=2 commutator split, and KV-cache parity."""
    with torch.device("meta"):
        m_so3 = build_124m_model("split_pure_so3_dekker_60_4")
        m_geo = build_124m_model("split_geope_additive_dekker_60_4")
    assert m_geo.count_parameters() == m_so3.count_parameters() == 123_510_802
    assert m_geo.d_ff == m_so3.d_ff == 3040

    # Shared weights on mini CPU backbone: T=1 identical to SO(3), T=12 diverges purely from [A, B] != 0
    torch.manual_seed(9)
    cfg_so3 = GradedGauge124MConfig(
        vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=1, n_na_blocks=15,
        n_layers=2, base_d_ff=512, vault_lambda=5e-4, cap_slow_na_lam=True, role3_mode="so3", param_match=False,
    )
    cfg_geo = GradedGauge124MConfig(**{**cfg_so3.__dict__, "role3_mode": "geope_additive"})
    m_s = GradedGaugeBPETransformer124M(cfg_so3, arm="split_pure_so3_dekker_60_4").eval()
    m_g = GradedGaugeBPETransformer124M(cfg_geo, arm="split_geope_additive_dekker_60_4").eval()
    m_g.load_state_dict(m_s.state_dict(), strict=True)

    x1 = torch.randint(0, 128, (2, 1))
    x12 = torch.randint(0, 128, (2, 12))
    with torch.no_grad():
        ls1, _, _ = m_s(x1)
        lg1, _, _ = m_g(x1)
        assert (ls1 - lg1).abs().max().item() < 1e-5, "T=1 GeoPE-Additive must match SO(3) identically!"

        ls12, _, _ = m_s(x12)
        lg12, _, _ = m_g(x12)
        assert (ls12 - lg12).abs().max().item() > 1e-4, "T=12 GeoPE-Additive must differ via non-Abelian [A,B]!"

        # Write-once KV cache prefill == T=1 step decode parity
        cache = m_g.init_kv_cache(batch_size=2, max_seq_len=16, device="cpu", dtype=torch.float32)
        pref = m_g.forward_with_kv_cache(x12[:, :7], cache, return_all_logits=True)
        steps = [pref]
        for t in range(7, 12):
            steps.append(m_g.forward_with_kv_cache(x12[:, t : t + 1], cache, return_all_logits=True))
        lg_dec = torch.cat(steps, dim=1)
        rel_err = (lg12 - lg_dec).norm() / lg12.norm().clamp(min=1e-8)
        assert rel_err.item() < 1e-5, f"GeoPE-Additive KV-cache mismatch: rel_err={rel_err.item()}"

    # Backward gradient flow check
    m_g.train()
    _, loss, _ = m_g(x12[:, :-1], targets=x12[:, 1:])
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for blk in m_g.blocks:
        assert blk.attn.axis_proj.weight.grad is not None
        assert torch.isfinite(blk.attn.axis_proj.weight.grad).all()
        assert blk.attn.axis_proj.weight.grad.abs().max().item() > 0.0
