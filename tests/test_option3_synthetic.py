"""Adversarial unit tests for Option 3 synthetic arms (`graded_so2_so3_cay2_stab`,
`graded_124m_mixed`, `gated_deltanet`) and non-icosahedral tasks (`s4_swap_mqar`, `s5_swap`).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope.layers import (
    CausalGaugeAttentionArm,
    apply_rotary,
    gated_deltanet_recurrence,
    quat_act_so3,
    quat_cayley2,
    quat_mul,
)
from gauge_rope.models import GaugeCausalTransformer
from gauge_rope.tasks import (
    A5_IDENTITY,
    A5_MQAR_KEY_BASE,
    A5_MQAR_MOVE_BASE,
    A5_MQAR_START_TOK,
    A5_MQAR_VOCAB,
    A5_MUL,
    A5_GENS,
    A5_ORDER,
    CONTENT_VOCAB,
    S4_ELEMS,
    S4_GENS,
    S4_IDENTITY,
    S4_MQAR_KEY_BASE,
    S4_MQAR_MOVE_BASE,
    S4_MQAR_START_TOK,
    S4_MQAR_VOCAB,
    S4_MUL,
    S4_NUM_MOVES,
    S4_ORDER,
    S5_ELEMS,
    S5_GENS,
    S5_IDENTITY,
    S5_MUL,
    S5_NUM_MOVES,
    S5_ORDER,
    START_TOK,
    TOTAL_VOCAB,
    generate_a5_mqar_joint_batch,
    generate_a5_mqar_warmup_batch,
    generate_s4_mqar_joint_batch,
    generate_s4_mqar_warmup_batch,
    generate_s5_batch,
)


def test_s4_group_axioms_and_involutions() -> None:
    assert S4_ORDER == 24 and len(S4_ELEMS) == 24 and S4_MUL.shape == (24, 24)
    assert len(S4_GENS) == S4_NUM_MOVES == 7
    assert S4_GENS[0] == S4_IDENTITY

    # Every non-trivial move is an exact order-2 involution (g * g == id, g != id)
    for g in S4_GENS[1:]:
        assert g != S4_IDENTITY
        assert int(S4_MUL[g, g]) == S4_IDENTITY, f"S4 swap {g} is not order-2!"

    # Non-Abelian check: swaps (0,1) and (0,2) do not commute
    assert int(S4_MUL[S4_GENS[1], S4_GENS[2]]) != int(S4_MUL[S4_GENS[2], S4_GENS[1]])

    # Exact generation of all 24 elements
    seen = {S4_IDENTITY}
    frontier = [S4_IDENTITY]
    while frontier:
        cur = frontier.pop()
        for g in S4_GENS[1:]:
            nxt = int(S4_MUL[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 24, f"S4 swaps only generated {len(seen)}/24 elements!"

    # Associativity across all triples? 24^3 = 13,824 is tiny -> verify exhaustively!
    for a in range(24):
        for b in range(24):
            ab = int(S4_MUL[a, b])
            for c in range(24):
                assert int(S4_MUL[ab, c]) == int(S4_MUL[a, int(S4_MUL[b, c])])


def test_s5_group_axioms_and_involutions() -> None:
    assert S5_ORDER == 120 and len(S5_ELEMS) == 120 and S5_MUL.shape == (120, 120)
    assert len(S5_GENS) == S5_NUM_MOVES == 6
    assert S5_GENS[0] == S5_IDENTITY

    # Every non-trivial move is an exact order-2 involution (g * g == id, g != id)
    for g in S5_GENS[1:]:
        assert g != S5_IDENTITY
        assert int(S5_MUL[g, g]) == S5_IDENTITY, f"S5 swap {g} is not order-2!"

    # Non-Abelian check: swaps (0,1) and (1,2) do not commute
    assert int(S5_MUL[S5_GENS[1], S5_GENS[2]]) != int(S5_MUL[S5_GENS[2], S5_GENS[1]])

    # Exact generation of all 120 elements
    seen = {S5_IDENTITY}
    frontier = [S5_IDENTITY]
    while frontier:
        cur = frontier.pop()
        for g in S5_GENS[1:]:
            nxt = int(S5_MUL[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 120, f"S5 swaps only generated {len(seen)}/120 elements!"

    # Associativity spot-check (1,000 random triples)
    rng = np.random.default_rng(7)
    for _ in range(1000):
        a, b, c = rng.integers(0, 120, size=3)
        assert int(S5_MUL[int(S5_MUL[a, b]), c]) == int(S5_MUL[a, int(S5_MUL[b, c])])


def test_s4_swap_mqar_and_s5_swap_generators_exact() -> None:
    rng = np.random.default_rng(2026)

    # Disjoint vocab bounds for s4_swap_mqar
    assert CONTENT_VOCAB == 64
    assert S4_MQAR_KEY_BASE == 64
    assert S4_MQAR_MOVE_BASE == 88
    assert S4_MQAR_START_TOK == 95
    assert S4_MQAR_VOCAB == 104
    assert CONTENT_VOCAB <= S4_MQAR_KEY_BASE
    assert S4_MQAR_KEY_BASE + S4_ORDER <= S4_MQAR_MOVE_BASE
    assert S4_MQAR_MOVE_BASE + S4_NUM_MOVES <= S4_MQAR_START_TOK < S4_MQAR_VOCAB

    # Warmup generator (L=0 pure MQAR up to K=24)
    xw, yw = generate_s4_mqar_warmup_batch(16, n_keys=24, n_queries=24, rng=rng)
    assert xw.shape == (16, 2 * 24 + 1 + 24)
    assert (yw[:, : 2 * 24 + 1] == -100).all()
    assert (yw[:, 2 * 24 + 1 :] >= 0).all() and (yw[:, 2 * 24 + 1 :] < CONTENT_VOCAB).all()

    # Joint S4 swap + MQAR generator with NOOP filler invariance
    x, y_seq, final_y = generate_s4_mqar_joint_batch(32, n_keys=16, n_moves=20, rng=rng, filler_len=12)
    assert x.shape == (32, 2 * 16 + 1 + 32)
    assert y_seq.shape == x.shape and final_y.shape == (32,)
    assert int(x.min()) >= 0 and int(x.max()) < S4_MQAR_VOCAB
    assert (y_seq[:, : 2 * 16 + 1] == -100).all()
    assert (x[:, 2 * 16] == S4_MQAR_START_TOK).all()
    assert torch.equal(y_seq[:, -1], final_y)

    saw_noop = False
    for b in range(16):
        kv = {}
        for ki in range(16):
            k_state = int(x[b, 2 * ki].item()) - S4_MQAR_KEY_BASE
            val = int(x[b, 2 * ki + 1].item())
            assert 0 <= k_state < S4_ORDER and 0 <= val < CONTENT_VOCAB
            kv[k_state] = val
        assert len(kv) == 16
        st = S4_IDENTITY
        for t in range(32):
            mv = int(x[b, 2 * 16 + 1 + t].item()) - S4_MQAR_MOVE_BASE
            assert 0 <= mv < S4_NUM_MOVES
            prev_st = st
            st = int(S4_MUL[S4_GENS[mv], st])
            if mv == 0:
                saw_noop = True
                assert st == prev_st, "NOOP filler must leave S4 state invariant!"
            expected = kv[st] if st in kv else -100
            assert int(y_seq[b, 2 * 16 + 1 + t].item()) == expected
        assert kv[st] == int(final_y[b].item())
    assert saw_noop

    # S5 swap generator with NOOP filler invariance
    x5, y5 = generate_s5_batch(32, n_moves=24, rng=rng, filler_len=12)
    assert x5.shape == (32, 1 + 36) and y5.shape == (32, 1 + 36)
    assert (x5[:, 0] == START_TOK).all() and (y5[:, 0] == S5_IDENTITY).all()
    assert int(x5[:, 1:].min()) >= 0 and int(x5[:, 1:].max()) < S5_NUM_MOVES < START_TOK < TOTAL_VOCAB
    assert int(y5.min()) >= 0 and int(y5.max()) < S5_ORDER

    saw_noop_5 = False
    for b in range(16):
        st = S5_IDENTITY
        for t in range(36):
            mv = int(x5[b, t + 1].item())
            prev_st = st
            st = int(S5_MUL[S5_GENS[mv], st])
            if mv == 0:
                saw_noop_5 = True
                assert st == prev_st, "NOOP filler must leave S5 state invariant!"
            assert int(y5[b, t + 1].item()) == st
    assert saw_noop_5


def test_gated_deltanet_householder_associative_grads_and_param_match() -> None:
    torch.manual_seed(101)
    B, H, Dh = 2, 4, 16

    # 1. Exact associative write (alpha=1, beta=1, ||k||=1) -> S_t k == v
    #    followed by exact Householder reflection (alpha=1, beta=2, v=0, ||k_r||=1) ->
    #    ||S_t||_F == ||S_{t-1}||_F and S_t k_r == -S_{t-1} k_r!
    # Build orthonormal basis of keys to verify exact write + exact reflection via probe queries q.
    eye = torch.eye(Dh).view(1, 1, Dh, Dh).expand(B, H, Dh, Dh)
    k0 = F.normalize(torch.randn(B, H, Dh), dim=-1)
    v0 = torch.randn(B, H, Dh)
    k1 = F.normalize(torch.randn(B, H, Dh), dim=-1)
    v1 = torch.randn(B, H, Dh)
    kr = F.normalize(torch.randn(B, H, Dh), dim=-1)

    # Step 0: write (k0, v0) with alpha=1, beta=1
    # Step 1: overwrite (k1, v1) with alpha=1, beta=1 -> query k1 must return EXACT v1!
    # Step 2: query kr BEFORE reflection (alpha=1, beta=0, v=0 -> S unchanged)
    # Step 3: apply Householder reflection along kr (alpha=1, beta=2, v=0) and query kr -> must equal -out[2]!
    # Also verify Frobenius norm by probing all Dh basis vectors before & after reflection!
    T_probe = 2 + Dh + 1 + Dh
    k_seq = torch.zeros(B, H, T_probe, Dh)
    v_seq = torch.zeros(B, H, T_probe, Dh)
    q_seq = torch.zeros(B, H, T_probe, Dh)
    a_seq = torch.ones(B, H, T_probe)
    b_seq = torch.zeros(B, H, T_probe)

    # Write 0 & Write 1
    k_seq[:, :, 0], v_seq[:, :, 0], q_seq[:, :, 0], b_seq[:, :, 0] = k0, v0, k0, 1.0
    k_seq[:, :, 1], v_seq[:, :, 1], q_seq[:, :, 1], b_seq[:, :, 1] = k1, v1, k1, 1.0
    # Probe all Dh standard basis columns of S_{pre} (beta=0 keeps S frozen)
    for d in range(Dh):
        q_seq[:, :, 2 + d] = eye[:, :, :, d]
    # Householder step at t = 2 + Dh (alpha=1, beta=2, v=0, k=kr); query kr
    t_hh = 2 + Dh
    k_seq[:, :, t_hh] = kr
    v_seq[:, :, t_hh] = 0.0
    q_seq[:, :, t_hh] = kr
    b_seq[:, :, t_hh] = 2.0
    # Probe all Dh standard basis columns of S_{post} (beta=0 keeps S frozen)
    for d in range(Dh):
        q_seq[:, :, t_hh + 1 + d] = eye[:, :, :, d]

    out = gated_deltanet_recurrence(q_seq, k_seq, v_seq, a_seq, b_seq)

    # Check exact associative writes: S_0 k0 == v0 and S_1 k1 == v1
    assert torch.allclose(out[:, :, 0], v0, atol=1e-6), "Exact associative write at t=0 failed!"
    assert torch.allclose(out[:, :, 1], v1, atol=1e-6), "Exact associative overwrite at t=1 failed!"

    # Reconstruct S_pre and S_post from basis probes (col d = S @ e_d)
    S_pre = out[:, :, 2 : 2 + Dh].transpose(-1, -2)         # (B, H, Dh, Dh)
    S_post = out[:, :, t_hh + 1 : t_hh + 1 + Dh].transpose(-1, -2)

    # Frobenius norm invariance: ||S_post||_F == ||S_pre||_F
    frob_pre = S_pre.norm(dim=(-1, -2))
    frob_post = S_post.norm(dim=(-1, -2))
    assert torch.allclose(frob_post, frob_pre, atol=1e-5), f"Householder norm drift: {frob_pre} vs {frob_post}"

    # Exact reflection sign flip: S_post k_r == -S_pre k_r
    pre_kr = torch.matmul(S_pre, kr.unsqueeze(-1)).squeeze(-1)
    post_kr = out[:, :, t_hh]
    assert torch.allclose(post_kr, -pre_kr, atol=1e-5), "Householder S_t k != -S_{t-1} k!"

    # Check parameter matching (|params - rope_params| <= 2 * d_model per layer -> 2 * d_model * n_layers? Wait: per-block rounding <= d_model!)
    # Check both per-block (n_layers=1) and 2-layer model (|params - rope_params| <= 2 * d_model)
    d_model = 64
    for n_heads in (4, 1):
        m_rope = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        m_gd = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="gated_deltanet", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        diff = abs(m_gd.count_parameters() - m_rope.count_parameters())
        assert diff <= 2 * d_model, f"gated_deltanet param mismatch (H={n_heads}): diff={diff} > {2*d_model}"

        # Finite gradients on all parameters & check initial alpha ~ 0.953, beta = 1.0
        x_in = torch.randint(0, TOTAL_VOCAB, (2, 16))
        logits, diags = m_gd(x_in, return_all_positions=True, return_diagnostics=True)
        logits.pow(2).mean().backward()
        for name, p in m_gd.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on gated_deltanet.{name}"
        assert diags is not None and "alpha_mean" in diags[0] and "beta_mean" in diags[0]
        assert 0.90 < float(diags[0]["alpha_mean"].mean().item()) < 0.99
        assert 0.85 < float(diags[0]["beta_mean"].mean().item()) < 1.15


def test_graded_stab_and_124m_mixed_bounds_roles_pairwise_and_param_match() -> None:
    torch.manual_seed(202)
    d_model = 64
    B, T = 2, 12
    x = torch.randn(B, T, d_model)

    # 1. Exact parameter matching against standard_rope (<= 2 * d_model)
    for n_heads in (4, 1):
        m_rope = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        m_cay = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="graded_so2_so3_cay2", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        for arm in ("graded_so2_so3_cay2_stab", "graded_124m_mixed"):
            m_arm = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=64, arm=arm, d_model=d_model, n_heads=n_heads, n_layers=2
            )
            diff = abs(m_arm.count_parameters() - m_rope.count_parameters())
            assert diff <= 2 * d_model, f"{arm} (H={n_heads}) param diff {diff} > {2*d_model}"
            if arm == "graded_so2_so3_cay2_stab":
                assert m_arm.count_parameters() == m_cay.count_parameters(), "stab must match cay2 param count identically!"

    # 2. Strict lam_slow_na <= 0.002 even when spiral_eta = +100.0
    for arm, slow_idx in (("graded_so2_so3_cay2_stab", 2), ("graded_124m_mixed", 2)):
        layer = CausalGaugeAttentionArm(d_model=d_model, n_heads=4, arm=arm, rope_base=500.0)
        lams_init = layer.get_lambdas()
        assert lams_init is not None
        assert abs(float(lams_init[slow_idx].item()) - 0.0005) < 1e-6, f"{arm} slow lam init != 0.0005: {lams_init}"

        with torch.no_grad():
            layer.spiral_eta.fill_(100.0)
        lams_extreme = layer.get_lambdas()
        assert lams_extreme is not None
        assert float(lams_extreme[slow_idx].item()) <= 0.002 + 1e-9, (
            f"{arm} violated lam_slow_na <= 0.002 at eta=+100: {lams_extreme}"
        )
        if arm == "graded_124m_mixed":
            # Vault head h=0 has EXACT lam=0.0 even when spiral_eta=+100.0!
            assert float(lams_extreme[0].item()) == 0.0

    # Also test single-head fallback for both arms
    for arm in ("graded_so2_so3_cay2_stab", "graded_124m_mixed"):
        layer1 = CausalGaugeAttentionArm(d_model=d_model, n_heads=1, arm=arm, rope_base=500.0)
        with torch.no_grad():
            layer1.spiral_eta.fill_(100.0)
        assert float(layer1.get_lambdas()[0].item()) <= 0.002 + 1e-9

    # 3. Verify graded_124m_mixed roles: h=0 Vault exact Phi=0, lam=0; h=1 Abelian exact eps=0;
    #    and exact match against O(T^2) explicit pairwise SDPA!
    layer_m = CausalGaugeAttentionArm(d_model=d_model, n_heads=4, arm="graded_124m_mixed", rope_base=500.0)
    layer_m.eval()
    with torch.no_grad():
        fast_out, diag = layer_m(x, return_diagnostics=True)
        assert diag is not None
        assert (diag["fog_clock"][:, 0, :] == 0.0).all(), "Vault head h=0 must have exact zero clock!"
        assert float(diag["spiral_lambdas"][0].item()) == 0.0, "Vault head h=0 must have exact lam=0!"
        assert float(diag["eps"][0].item()) == 0.0 and float(diag["eps"][1].item()) == 0.0, "h=0,1 must have exact eps=0!"

        # Explicit O(T^2) pairwise reference check across all 4 heads (Vault, Abelian, 2x Mixed Graded)
        H, Dh, B4 = 4, 16, 4
        qkv = layer_m.qkv(x).view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        g_act = layer_m.ema_gate(x)
        clk_act = torch.cumsum(g_act, dim=-1)
        lambdas = layer_m.get_lambdas()
        eps_na = torch.sigmoid(layer_m.eps_logit).view(1, 2, 1)
        g_na = eps_na + (1.0 - eps_na) * g_act[:, 1:]
        a_na = layer_m.omega_proj(x).view(B, T, 2, 2, 3).permute(0, 2, 1, 3, 4)
        u_na = quat_cayley2(g_na.unsqueeze(-1).unsqueeze(-1) * a_na)

        ref_attn = torch.zeros_like(q)
        # h=0: pure causal NoPE SDPA (zero rotation, zero damping)
        ref_attn[:, :1] = F.scaled_dot_product_attention(q[:, :1], k[:, :1], v[:, :1], is_causal=True)

        # h=1: pure Abelian SO(2) + spiral damping
        for m in range(T):
            logits_ab, tvs_ab = [], []
            for n in range(m + 1):
                dclk = (clk_act[:, :1, m] - clk_act[:, :1, n]).unsqueeze(-1)
                delta = dclk * layer_m.inv_freq.view(1, 1, -1)
                c, s = torch.cos(delta), torch.sin(delta)
                kn_t = apply_rotary(k[:, 1:2, n], c, -s)
                vn_t = apply_rotary(v[:, 1:2, n], c, s)
                damp = -lambdas[1:2].view(1, 1) * (clk_act[:, :1, m] - clk_act[:, :1, n])
                logits_ab.append((q[:, 1:2, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                tvs_ab.append(vn_t)
            w_ab = torch.softmax(torch.stack(logits_ab, dim=-1), dim=-1)
            ref_attn[:, 1:2, m] = sum(w_ab[:, :, n].unsqueeze(-1) * tvs_ab[n] for n in range(m + 1))

        # h=2,3: intra-head mixed 50% SO(2) (ch 0..7) + 50% zero-base SO(3)+1 (ch 8..15)
        for m in range(T):
            logits_gr, tvs_gr = [], []
            for n in range(m + 1):
                dclk = (clk_act[:, 1:, m] - clk_act[:, 1:, n]).unsqueeze(-1)
                delta = dclk * layer_m.inv_freq[:4].view(1, 1, -1)
                c, s = torch.cos(delta), torch.sin(delta)
                kn_ab = apply_rotary(k[:, 2:, n, :8], c, -s)
                vn_ab = apply_rotary(v[:, 2:, n, :8], c, s)

                pl = torch.zeros(B, 2, 2, 4)
                pl[..., 0] = 1.0
                for s_idx in range(n + 1, m + 1):
                    pl = quat_mul(u_na[:, :, s_idx], pl)
                kn_na = quat_act_so3(pl, k[:, 2:, n, 8:].reshape(B, 2, 2, 4)).reshape(B, 2, 8)
                vn_na = quat_act_so3(pl, v[:, 2:, n, 8:].reshape(B, 2, 2, 4)).reshape(B, 2, 8)

                kn_t = torch.cat([kn_ab, kn_na], dim=-1)
                vn_t = torch.cat([vn_ab, vn_na], dim=-1)
                damp = -lambdas[2:].view(1, 2) * (clk_act[:, 1:, m] - clk_act[:, 1:, n])
                logits_gr.append((q[:, 2:, m] * kn_t).sum(dim=-1) / math.sqrt(Dh) + damp)
                tvs_gr.append(vn_t)
            w_gr = torch.softmax(torch.stack(logits_gr, dim=-1), dim=-1)
            ref_attn[:, 2:, m] = sum(w_gr[:, :, n].unsqueeze(-1) * tvs_gr[n] for n in range(m + 1))

        ref_out = layer_m.o_proj(ref_attn.transpose(1, 2).contiguous().view(B, T, d_model))
        diff = (fast_out - ref_out).abs().max().item()
        assert diff < 1e-5, f"graded_124m_mixed pairwise SDPA mismatch: {diff}"

    # 4. Finite gradients on all parameters for graded_so2_so3_cay2_stab & graded_124m_mixed
    for arm in ("graded_so2_so3_cay2_stab", "graded_124m_mixed"):
        layer = CausalGaugeAttentionArm(d_model=d_model, n_heads=4, arm=arm, rope_base=500.0)
        out, _ = layer(x)
        out.pow(2).mean().backward()
        for name, p in layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {arm}.{name}"


def test_gated_deltanet_shortconv_strict_causality_and_a5_k60() -> None:
    torch.manual_seed(303)
    d_model = 64

    # 1. Verify authentic ShortConv1d(4) modules and EXACT 0.0 causality when modifying t=10
    for n_heads in (4, 1):
        layer = CausalGaugeAttentionArm(d_model=d_model, n_heads=n_heads, arm="gated_deltanet")
        for conv_name in ("q_conv", "k_conv", "v_conv"):
            conv = getattr(layer, conv_name)
            assert isinstance(conv, torch.nn.Conv1d)
            assert conv.kernel_size == (4,) and conv.padding == (3,) and conv.groups == d_model

        # Layer-level exact 0.0 causality when perturbing x[:, 10]
        layer.eval()
        x1 = torch.randn(2, 20, d_model)
        x2 = x1.clone()
        x2[:, 10] = x2[:, 10] + 5.0
        with torch.no_grad():
            y1, _ = layer(x1)
            y2, _ = layer(x2)
        max_leak_layer = float((y1[:, :10] - y2[:, :10]).abs().max().item())
        assert max_leak_layer == 0.0, f"ShortConv GDN layer causality leak (H={n_heads}): {max_leak_layer}"
        assert float((y1[:, 10:] - y2[:, 10:]).abs().max().item()) > 1e-4

        # Full 2-layer transformer exact 0.0 causality when modifying input token at t=10
        model = GaugeCausalTransformer(
            vocab_size=A5_MQAR_VOCAB,
            n_classes=CONTENT_VOCAB,
            arm="gated_deltanet",
            d_model=d_model,
            n_heads=n_heads,
            n_layers=2,
        )
        model.eval()
        tok1 = torch.randint(0, A5_MQAR_VOCAB, (2, 20))
        tok2 = tok1.clone()
        tok2[:, 10] = (tok2[:, 10] + 7) % A5_MQAR_VOCAB
        with torch.no_grad():
            out1, _ = model(tok1, return_all_positions=True)
            out2, _ = model(tok2, return_all_positions=True)
        max_leak_model = float((out1[:, :10] - out2[:, :10]).abs().max().item())
        assert max_leak_model == 0.0, f"ShortConv GDN model causality leak (H={n_heads}): {max_leak_model}"
        assert float((out1[:, 10:] - out2[:, 10:]).abs().max().item()) > 1e-4

    # 2. Verify high-K (K=60 = full A5_ORDER) MQAR warmup and joint A5+MQAR generators
    rng = np.random.default_rng(2027)
    xw, yw = generate_a5_mqar_warmup_batch(16, n_keys=60, n_queries=60, rng=rng)
    assert xw.shape == (16, 2 * 60 + 1 + 60)
    assert yw.shape == xw.shape
    assert (yw[:, : 2 * 60 + 1] == -100).all()
    assert (yw[:, 2 * 60 + 1 :] >= 0).all() and (yw[:, 2 * 60 + 1 :] < CONTENT_VOCAB).all()
    for b in range(4):
        keys = [int(xw[b, 2 * ki].item()) - A5_MQAR_KEY_BASE for ki in range(60)]
        assert len(set(keys)) == A5_ORDER

    xj, yj, fy = generate_a5_mqar_joint_batch(16, n_keys=60, n_moves=96, rng=rng, filler_len=0)
    assert xj.shape == (16, 2 * 60 + 1 + 96)
    assert yj.shape == xj.shape and fy.shape == (16,)
    assert int(xj.min()) >= 0 and int(xj.max()) < A5_MQAR_VOCAB
    assert (xj[:, 2 * 60] == A5_MQAR_START_TOK).all()
    assert (yj[:, : 2 * 60 + 1] == -100).all()
    assert (yj[:, 2 * 60 + 1 :] >= 0).all()  # K=60 covers ALL A5 states -> every move hits a key!
    assert torch.equal(yj[:, -1], fy)
    for b in range(4):
        kv = {}
        for ki in range(60):
            k_state = int(xj[b, 2 * ki].item()) - A5_MQAR_KEY_BASE
            val = int(xj[b, 2 * ki + 1].item())
            kv[k_state] = val
        assert len(kv) == A5_ORDER
        st = A5_IDENTITY
        for t in range(96):
            mv = int(xj[b, 2 * 60 + 1 + t].item()) - A5_MQAR_MOVE_BASE
            st = int(A5_MUL[A5_GENS[mv], st])
            assert int(yj[b, 2 * 60 + 1 + t].item()) == kv[st]
        assert kv[st] == int(fy[b].item())
