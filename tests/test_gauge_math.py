"""Adversarial mathematical, causality, nesting, and gradient tests for `gauge-rope`."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope.layers import (
    CausalGaugeAttentionArm,
    apply_rotary,
    parallel_quat_scan,
    quat_act_so3,
    quat_act_so4,
    quat_cayley2,
    quat_conj,
    quat_exp,
    quat_mul,
    sequential_quat_reference,
)
from gauge_rope.models import GaugeCausalTransformer
from gauge_rope.tasks import (
    A5_GENS,
    A5_IDENTITY,
    A5_MQAR_KEY_BASE,
    A5_MQAR_MOVE_BASE,
    A5_MQAR_START_TOK,
    A5_MQAR_VOCAB,
    A5_MUL,
    A5_ORDER,
    CONTENT_VOCAB,
    TOTAL_VOCAB,
    generate_a5_mqar_joint_batch,
    generate_semantic_offset_batch,
)


def test_quat_exp_smooth_zero_grad() -> None:
    omega = torch.zeros(4, 3, dtype=torch.float32, requires_grad=True)
    q = quat_exp(omega)
    assert torch.allclose(q, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4), atol=1e-7)
    loss = (q * torch.tensor([0.3, 1.0, -2.0, 0.5])).sum()
    loss.backward()
    assert omega.grad is not None and torch.isfinite(omega.grad).all()
    # Derivative of sin(t)/t * omega at 0 is identity I_3
    expected = torch.tensor([[1.0, -2.0, 0.5]] * 4)
    assert torch.allclose(omega.grad, expected, atol=1e-6)


def test_quat_cayley2_conformal_and_180_flip() -> None:
    """Verify Double-Cayley unit norm, zero grad, exact 180-deg flip at r=2, and kappa == 1.0."""
    # Smooth zero gradient
    omega0 = torch.zeros(4, 3, dtype=torch.float64, requires_grad=True)
    q0 = quat_cayley2(omega0)
    assert torch.allclose(q0, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float64), atol=1e-12)
    loss = (q0 * torch.tensor([0.3, 1.0, -2.0, 0.5], dtype=torch.float64)).sum()
    loss.backward()
    assert torch.allclose(omega0.grad, torch.tensor([[1.0, -2.0, 0.5]] * 4, dtype=torch.float64), atol=1e-12)

    # Exact unit norm across huge dynamic range
    torch.manual_seed(11)
    omega = torch.randn(64, 3, dtype=torch.float64) * 5.0
    q = quat_cayley2(omega)
    assert (q.norm(dim=-1) - 1.0).abs().max().item() < 1e-14

    # Exact 180-deg rotation at ||omega|| = 2 along z-axis
    g180 = quat_cayley2(torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64))
    assert torch.allclose(g180, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), atol=1e-12)
    v_pole = torch.tensor([0.7, 0.0, 0.0, 1.5], dtype=torch.float64)
    v_eq = torch.tensor([0.7, 1.2, -0.8, 0.0], dtype=torch.float64)
    assert torch.allclose(quat_act_so3(g180, v_pole), v_pole, atol=1e-12)
    assert torch.allclose(quat_act_so3(g180, v_eq), torch.tensor([0.7, -1.2, 0.8, 0.0], dtype=torch.float64), atol=1e-12)

    # Global conformality: all 3 singular values of dPhi/domega equal 1 / (1 + r^2/4) -> kappa == 1.0
    for r_scale in (0.1, 1.0, 2.0, 5.0):
        w = torch.tensor([0.6, -0.8, 1.1], dtype=torch.float64)
        w = w / w.norm() * r_scale
        J = torch.autograd.functional.jacobian(quat_cayley2, w)  # (4, 3)
        sv = torch.linalg.svdvals(J)
        expected_sv = 1.0 / (1.0 + 0.25 * r_scale * r_scale)
        assert (sv - expected_sv).abs().max().item() < 1e-12
        assert (sv.max() / sv.min() - 1.0).abs().item() < 1e-12


def test_parallel_quat_scan_exactness_and_backward() -> None:
    torch.manual_seed(42)
    for T in (1, 2, 7, 16, 65, 193):
        omega = torch.randn(2, 3, T, 4, 3) * 0.7
        u = quat_exp(omega)
        g_par = parallel_quat_scan(u)
        g_seq = sequential_quat_reference(u)
        # Unit norm check
        norms = g_par.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), f"norm drift at T={T}"
        max_diff = (g_par - g_seq).abs().max().item()
        assert max_diff < 2e-5, f"parallel vs sequential mismatch at T={T}: {max_diff}"

    # Verify analytical O(T) Lie backward against sequential autograd, including coherent radial grad!
    for T in (1, 7, 16, 65):
        for radial_mode in (False, True):
            u_base = torch.randn(2, 2, T, 3, 4, dtype=torch.float64)
            u_base = u_base / u_base.norm(dim=-1, keepdim=True) * 1.15  # non-unit inputs test u_norm projection too
            u1 = u_base.clone().requires_grad_(True)
            u2 = u_base.clone().requires_grad_(True)
            g1 = parallel_quat_scan(u1)
            g2 = sequential_quat_reference(u2)
            if radial_mode:
                # Coherent radial gradient along G_t: tests Im(G_s* dG_s) projection directly
                grad_out = g2.detach() * 3.0 + torch.randn_like(g2) * 0.2
            else:
                grad_out = torch.randn_like(g2)
            g1.backward(grad_out)
            g2.backward(grad_out)
            bwd_diff = (u1.grad - u2.grad).abs().max().item()
            assert bwd_diff < 1e-10, f"Scan backward mismatch (T={T}, radial={radial_mode}): {bwd_diff}"


def test_so4_nests_paper1_so2_exact() -> None:
    """Verify SO(4) with j=k=0 reduces identically to Paper 1's SO(2) x SO(2) on (0,1) and (2,3)."""
    torch.manual_seed(7)
    B, H, T, B4 = 2, 3, 12, 4
    v = torch.randn(B, H, T, B4, 4)
    phi_even = torch.randn(B, H, T, B4)
    phi_odd = torch.randn(B, H, T, B4)

    # e^(alpha i) v e^(-beta i): alpha - beta = phi_even, alpha + beta = phi_odd
    alpha = 0.5 * (phi_odd + phi_even)
    beta = 0.5 * (phi_odd - phi_even)
    om_l = torch.zeros(B, H, T, B4, 3)
    om_r = torch.zeros(B, H, T, B4, 3)
    om_l[..., 0] = alpha
    om_r[..., 0] = beta

    g_l = quat_exp(om_l)
    g_r = quat_exp(om_r)
    out_so4 = quat_act_so4(g_l, g_r, v).reshape(B, H, T, B4 * 4)

    # Compare against Paper 1's 2D planar apply_rotary
    phis = torch.stack([phi_even, phi_odd], dim=-1).reshape(B, H, T, B4 * 2)
    out_rope = apply_rotary(v.reshape(B, H, T, B4 * 4), torch.cos(phis), torch.sin(phis))
    assert (out_so4 - out_rope).abs().max().item() < 1e-5


def test_so3_fixed_pole_and_180_flip() -> None:
    """Verify SO(3)+1 leaves channel 0 and the pole axis fixed while flipping equatorial vectors 180 deg."""
    # 180-degree rotation around z-axis -> half-angle = pi/2 along k
    om = torch.tensor([0.0, 0.0, math.pi / 2.0])
    g = quat_exp(om)
    v_pole = torch.tensor([0.7, 0.0, 0.0, 1.5])      # scalar + North Pole (z)
    v_eq = torch.tensor([0.7, 1.2, -0.8, 0.0])       # scalar + Equator (x, y)

    out_pole = quat_act_so3(g, v_pole)
    out_eq = quat_act_so3(g, v_eq)

    assert torch.allclose(out_pole, v_pole, atol=1e-6), f"Pole moved! {out_pole} vs {v_pole}"
    expected_eq = torch.tensor([0.7, -1.2, 0.8, 0.0])
    assert torch.allclose(out_eq, expected_eq, atol=1e-6), f"Equator didn't flip 180! {out_eq}"


def test_nonabelian_relative_holonomy_exact_sdpa() -> None:
    """Verify flash-factorized G_m^-1 Q/K/V + G_m O matches explicit pairwise T_{u_m...u_{n+1}} attention."""
    torch.manual_seed(123)
    B, H, T, B4 = 1, 2, 10, 3
    Dh = B4 * 4
    q = torch.randn(B, H, T, B4, 4)
    k = torch.randn(B, H, T, B4, 4)
    v = torch.randn(B, H, T, B4, 4)
    u_l = quat_exp(torch.randn(B, H, T, B4, 3) * 0.6)
    u_r = quat_exp(torch.randn(B, H, T, B4, 3) * 0.6)
    g_l = parallel_quat_scan(u_l)
    g_r = parallel_quat_scan(u_r)
    g_l_inv = quat_conj(g_l)
    g_r_inv = quat_conj(g_r)

    for mode in ("su2_left", "so3_globe", "so4_twin"):
        if mode == "su2_left":
            qt = quat_mul(g_l_inv, q).reshape(B, H, T, Dh)
            kt = quat_mul(g_l_inv, k).reshape(B, H, T, Dh)
            vt = quat_mul(g_l_inv, v).reshape(B, H, T, Dh)
            raw = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            fast_out = quat_mul(g_l, raw.view(B, H, T, B4, 4))
        elif mode == "so3_globe":
            qt = quat_act_so3(g_l_inv, q).reshape(B, H, T, Dh)
            kt = quat_act_so3(g_l_inv, k).reshape(B, H, T, Dh)
            vt = quat_act_so3(g_l_inv, v).reshape(B, H, T, Dh)
            raw = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            fast_out = quat_act_so3(g_l, raw.view(B, H, T, B4, 4))
        else:
            qt = quat_act_so4(g_l_inv, g_r_inv, q).reshape(B, H, T, Dh)
            kt = quat_act_so4(g_l_inv, g_r_inv, k).reshape(B, H, T, Dh)
            vt = quat_act_so4(g_l_inv, g_r_inv, v).reshape(B, H, T, Dh)
            raw = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            fast_out = quat_act_so4(g_l, g_r, raw.view(B, H, T, B4, 4))

        # Explicit O(T^2) pairwise holonomy T_{u_m ... u_{n+1}}
        ref_out = torch.zeros_like(fast_out)
        for m in range(T):
            logits = []
            trans_vs = []
            for n in range(m + 1):
                # Compute ordered product P_l = u_m (*) ... (*) u_{n+1}
                pl = torch.zeros(B, H, B4, 4)
                pl[..., 0] = 1.0
                pr = pl.clone()
                for s in range(n + 1, m + 1):
                    pl = quat_mul(u_l[:, :, s], pl)
                    pr = quat_mul(u_r[:, :, s], pr)
                if mode == "su2_left":
                    kn_t = quat_mul(pl, k[:, :, n])
                    vn_t = quat_mul(pl, v[:, :, n])
                elif mode == "so3_globe":
                    kn_t = quat_act_so3(pl, k[:, :, n])
                    vn_t = quat_act_so3(pl, v[:, :, n])
                else:
                    kn_t = quat_act_so4(pl, pr, k[:, :, n])
                    vn_t = quat_act_so4(pl, pr, v[:, :, n])
                dot = (q[:, :, m] * kn_t).sum(dim=(-1, -2)) / math.sqrt(Dh)
                logits.append(dot)
                trans_vs.append(vn_t)
            weights = torch.softmax(torch.stack(logits, dim=-1), dim=-1)  # (B, H, m+1)
            acc = torch.zeros(B, H, B4, 4)
            for n in range(m + 1):
                acc = acc + weights[:, :, n].unsqueeze(-1).unsqueeze(-1) * trans_vs[n]
            ref_out[:, :, m] = acc

        diff = (fast_out - ref_out).abs().max().item()
        assert diff < 1e-5, f"{mode} relative holonomy mismatch: {diff}"


def test_graded_and_per_block_so2_exact_pairwise_sdpa() -> None:
    """Verify per_block_so2_qkv and graded_so2_so3_cay2 (H=4 head-graded & H=1 block-graded)
    match explicit O(T^2) pairwise relative-angle / relative-holonomy + spiral damping."""
    torch.manual_seed(321)
    B, T, D = 1, 10, 64
    x = torch.randn(B, T, D)

    for arm, n_heads in (
        ("per_block_so2_qkv", 4),
        ("per_block_so2_qkv", 1),
        ("graded_so2_so3_cay2", 4),
        ("graded_so2_so3_cay2", 1),
    ):
        layer = CausalGaugeAttentionArm(d_model=D, n_heads=n_heads, arm=arm, rope_base=500.0)
        layer.eval()
        with torch.no_grad():
            fast_out, _ = layer(x)

            # Recompute Q, K, V and explicit O(T^2) pairwise attention
            H, Dh, B4 = layer.n_heads, layer.d_head, layer.n_blocks
            qkv = layer.qkv(x).view(B, T, 3, H, Dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            g_ema = layer.ema_gate(x)
            fog_clock = torch.cumsum(g_ema, dim=-1)
            lambdas = F.softplus(layer.spiral_eta)

            ref_attn = torch.zeros_like(q)
            if arm == "per_block_so2_qkv":
                eps = torch.sigmoid(layer.eps_logit).view(1, H, 1)
                g_eff = eps + (1.0 - eps) * g_ema
                a_raw = layer.omega_proj(x).view(B, T, H, layer.n_planes).permute(0, 2, 1, 3)
                dphi = g_eff.unsqueeze(-1) * (layer.omega_base.view(1, H, 1, layer.n_planes) + a_raw)
                for m in range(T):
                    logits, tvs = [], []
                    for n in range(m + 1):
                        delta = dphi[:, :, n + 1 : m + 1].sum(dim=2) if m > n else torch.zeros(B, H, layer.n_planes)
                        c, s = torch.cos(delta), torch.sin(delta)
                        # <R(phi_m) q_m, R(phi_n) k_n> = <q_m, R(-delta) k_n>; R(phi_m) R(-phi_n) v_n = R(+delta) v_n
                        kn_t = apply_rotary(k[:, :, n], c, -s)
                        vn_t = apply_rotary(v[:, :, n], c, s)
                        damp = -lambdas.view(1, H) * (fog_clock[:, :, m] - fog_clock[:, :, n])
                        logits.append((q[:, :, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                        tvs.append(vn_t)
                    w = torch.softmax(torch.stack(logits, dim=-1), dim=-1)
                    ref_attn[:, :, m] = sum(w[:, :, n].unsqueeze(-1) * tvs[n] for n in range(m + 1))

            elif layer.graded_mode == "head":
                H_ab, H_na = layer.n_ab_heads, layer.n_na_heads
                eps_na = torch.sigmoid(layer.eps_logit).view(1, H_na, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
                a_na = layer.omega_proj(x).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
                u_na = quat_cayley2(g_na.unsqueeze(-1).unsqueeze(-1) * a_na)
                for m in range(T):
                    # Abelian heads
                    logits_ab, tvs_ab = [], []
                    for n in range(m + 1):
                        dclk = (fog_clock[:, :H_ab, m] - fog_clock[:, :H_ab, n]).unsqueeze(-1)
                        delta = dclk * layer.inv_freq.view(1, 1, -1)
                        c, s = torch.cos(delta), torch.sin(delta)
                        kn_t = apply_rotary(k[:, :H_ab, n], c, -s)
                        vn_t = apply_rotary(v[:, :H_ab, n], c, s)
                        damp = -lambdas[:H_ab].view(1, H_ab) * (fog_clock[:, :H_ab, m] - fog_clock[:, :H_ab, n])
                        logits_ab.append((q[:, :H_ab, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                        tvs_ab.append(vn_t)
                    w_ab = torch.softmax(torch.stack(logits_ab, dim=-1), dim=-1)
                    ref_attn[:, :H_ab, m] = sum(w_ab[:, :, n].unsqueeze(-1) * tvs_ab[n] for n in range(m + 1))

                    # Non-Abelian heads
                    logits_na, tvs_na = [], []
                    for n in range(m + 1):
                        pl = torch.zeros(B, H_na, B4, 4)
                        pl[..., 0] = 1.0
                        for s_idx in range(n + 1, m + 1):
                            pl = quat_mul(u_na[:, :, s_idx], pl)
                        kn_t = quat_act_so3(pl, k[:, H_ab:, n].reshape(B, H_na, B4, 4)).reshape(B, H_na, Dh)
                        vn_t = quat_act_so3(pl, v[:, H_ab:, n].reshape(B, H_na, B4, 4)).reshape(B, H_na, Dh)
                        damp = -lambdas[H_ab:].view(1, H_na) * (fog_clock[:, H_ab:, m] - fog_clock[:, H_ab:, n])
                        logits_na.append((q[:, H_ab:, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                        tvs_na.append(vn_t)
                    w_na = torch.softmax(torch.stack(logits_na, dim=-1), dim=-1)
                    ref_attn[:, H_ab:, m] = sum(w_na[:, :, n].unsqueeze(-1) * tvs_na[n] for n in range(m + 1))
            else:
                d_ab, b_na = layer.d_ab, layer.b_na
                eps_na = torch.sigmoid(layer.eps_logit).view(1, H, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema
                a_na = layer.omega_proj(x).view(B, T, H, b_na, 3).permute(0, 2, 1, 3, 4)
                u_na = quat_cayley2(g_na.unsqueeze(-1).unsqueeze(-1) * a_na)
                for m in range(T):
                    logits, tvs = [], []
                    for n in range(m + 1):
                        dclk = (fog_clock[:, :, m] - fog_clock[:, :, n]).unsqueeze(-1)
                        delta = dclk * layer.ab_inv_freq.view(1, 1, -1)
                        c, s = torch.cos(delta), torch.sin(delta)
                        kn_ab = apply_rotary(k[:, :, n, :d_ab], c, -s)
                        vn_ab = apply_rotary(v[:, :, n, :d_ab], c, s)

                        pl = torch.zeros(B, H, b_na, 4)
                        pl[..., 0] = 1.0
                        for s_idx in range(n + 1, m + 1):
                            pl = quat_mul(u_na[:, :, s_idx], pl)
                        kn_na = quat_act_so3(pl, k[:, :, n, d_ab:].reshape(B, H, b_na, 4)).reshape(B, H, layer.d_na)
                        vn_na = quat_act_so3(pl, v[:, :, n, d_ab:].reshape(B, H, b_na, 4)).reshape(B, H, layer.d_na)

                        kn_t = torch.cat([kn_ab, kn_na], dim=-1)
                        vn_t = torch.cat([vn_ab, vn_na], dim=-1)
                        damp = -lambdas.view(1, H) * (fog_clock[:, :, m] - fog_clock[:, :, n])
                        logits.append((q[:, :, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                        tvs.append(vn_t)
                    w = torch.softmax(torch.stack(logits, dim=-1), dim=-1)
                    ref_attn[:, :, m] = sum(w[:, :, n].unsqueeze(-1) * tvs[n] for n in range(m + 1))

            ref_out = layer.o_proj(ref_attn.transpose(1, 2).contiguous().view(B, T, D))
            diff = (fast_out - ref_out).abs().max().item()
            assert diff < 1e-5, f"{arm} (H={n_heads}) pairwise SDPA mismatch: {diff}"


def test_strict_causality_and_gradients_all_arms() -> None:
    torch.manual_seed(0)
    for n_heads in (4, 1):
        params = {}
        for arm in CausalGaugeAttentionArm.VALID_ARMS:
            model = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=60, arm=arm, d_model=64, n_heads=n_heads, n_layers=2
            )
            params[arm] = model.count_parameters()
            model.eval()
            x1 = torch.randint(0, TOTAL_VOCAB, (2, 16))
            x2 = x1.clone()
            x2[:, 9:] = (x2[:, 9:] + 1) % TOTAL_VOCAB
            out1, _ = model(x1, return_all_positions=True)
            out2, _ = model(x2, return_all_positions=True)
            leak = (out1[:, :9] - out2[:, :9]).abs().max().item()
            assert leak < 1e-5, f"Causality leak for {arm} (H={n_heads}): {leak}"

            # Backward pass sanity
            model.train()
            out, diag = model(x1, return_all_positions=True, return_diagnostics=True)
            loss = out.pow(2).mean()
            loss.backward()
            for name, p in model.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {arm}.{name}"

        p_min, p_max = min(params.values()), max(params.values())
        spread = (p_max - p_min) / p_min
        assert spread < 0.005, f"Parameter spread too wide (H={n_heads}): {params} ({spread:.4%})"


def test_a5_group_axioms() -> None:
    assert A5_ORDER == 60
    # Non-Abelian check
    g1, g2 = A5_GENS[1], A5_GENS[2]
    assert A5_MUL[g1, g2] != A5_MUL[g2, g1], "Generators must not commute!"
    # Closure & generation of all 60 elements
    seen = {A5_IDENTITY}
    frontier = [A5_IDENTITY]
    while frontier:
        cur = frontier.pop()
        for g in A5_GENS[1:]:
            nxt = int(A5_MUL[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 60, f"Generators only generated {len(seen)}/60 elements!"
    # Associativity spot-check
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, b, c = rng.integers(0, 60, size=3)
        assert A5_MUL[A5_MUL[a, b], c] == A5_MUL[a, A5_MUL[b, c]]


def test_a5_mqar_joint_and_semantic_offset_generators() -> None:
    rng = np.random.default_rng(1234)
    # 1. Semantic offset sanity check
    xs, ys, ks = generate_semantic_offset_batch(32, max_dwell=5, rng=rng)
    assert xs.shape[0] == 32 and ys.shape == (32,) and ks.shape == (32,)
    assert int(ys.min()) >= 0 and int(ys.max()) < CONTENT_VOCAB

    # 2. A5-MQAR joint generator: disjoint vocab, exact state->value lookup, zero prefix leakage
    for n_mv, flen in ((0, 0), (24, 8)):
        x, y_seq, final_y = generate_a5_mqar_joint_batch(64, n_keys=16, n_moves=n_mv, rng=rng, filler_len=flen)
        tot = n_mv + flen
        assert x.shape == (64, 2 * 16 + 2 + tot)
        assert y_seq.shape == x.shape and final_y.shape == (64,)
        assert int(x.min()) >= 0 and int(x.max()) < A5_MQAR_VOCAB
        # Prefix & START positions must NEVER be supervised
        assert (y_seq[:, : 2 * 16 + 1] == -100).all()
        assert (x[:, 2 * 16] == A5_MQAR_START_TOK).all()
        # Final position is always supervised and equals final_y
        assert torch.equal(y_seq[:, -1], final_y)
        # Verify exact A_5 state transitions starting from KEY(s_0) match key->value table
        for b in range(16):
            kv = {}
            for ki in range(16):
                k_state = int(x[b, 2 * ki].item()) - A5_MQAR_KEY_BASE
                val = int(x[b, 2 * ki + 1].item())
                assert 0 <= k_state < A5_ORDER and 0 <= val < CONTENT_VOCAB
                kv[k_state] = val
            assert len(kv) == 16  # 16 distinct keys
            st = int(x[b, 2 * 16 + 1].item()) - A5_MQAR_KEY_BASE
            assert 0 <= st < A5_ORDER
            assert int(y_seq[b, 2 * 16 + 1].item()) == (kv[st] if st in kv else -100)
            for t in range(tot):
                mv = int(x[b, 2 * 16 + 2 + t].item()) - A5_MQAR_MOVE_BASE
                st = int(A5_MUL[A5_GENS[mv], st])
                expected = kv[st] if st in kv else -100
                assert int(y_seq[b, 2 * 16 + 2 + t].item()) == expected
            assert kv[st] == int(final_y[b].item())


if __name__ == "__main__":
    test_quat_exp_smooth_zero_grad()
    test_quat_cayley2_conformal_and_180_flip()
    test_parallel_quat_scan_exactness_and_backward()
    test_so4_nests_paper1_so2_exact()
    test_so3_fixed_pole_and_180_flip()
    test_nonabelian_relative_holonomy_exact_sdpa()
    test_graded_and_per_block_so2_exact_pairwise_sdpa()
    test_strict_causality_and_gradients_all_arms()
    test_a5_group_axioms()
    test_a5_mqar_joint_and_semantic_offset_generators()
    print("ALL GAUGE-ROPE MATHEMATICAL & CAUSALITY TESTS PASSED!")
