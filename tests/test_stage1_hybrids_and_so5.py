"""Adversarial unit tests for Stage 1 arms (`gdn_attn_layer_hybrid`, `gdn_attn_head_hybrid`,
`graded_124m_nope_na`, `graded_124m_pure_na`, `graded_so2_so5_cay2`) and `s5_swap_mqar`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gauge_rope.layers import (
    CausalGaugeAttentionArm,
    apply_rotary,
    orth_act_5d_in_8d,
    parallel_orth_scan,
    quat_act_so3,
    quat_cayley2,
    quat_mul,
    sequential_orth_reference,
    so5_cayley2,
)
from gauge_rope.models import GaugeCausalTransformer, resolve_layer_arm
from gauge_rope.tasks import (
    CONTENT_VOCAB,
    S5_GENS,
    S5_IDENTITY,
    S5_MQAR_KEY_BASE,
    S5_MQAR_MOVE_BASE,
    S5_MQAR_START_TOK,
    S5_MQAR_VOCAB,
    S5_MUL,
    S5_NUM_MOVES,
    S5_ORDER,
    TOTAL_VOCAB,
    generate_s5_mqar_joint_batch,
    generate_s5_mqar_warmup_batch,
)


def test_so5_double_cayley_orthogonality_reflection_and_gradcheck() -> None:
    torch.manual_seed(42)

    # 1. Exact orthogonality and det == +1 across zero, moderate, and huge norms
    a = torch.cat(
        [
            torch.zeros(4, 10, dtype=torch.float64),
            torch.randn(16, 10, dtype=torch.float64),
            torch.randn(8, 10, dtype=torch.float64) * 50.0,
        ],
        dim=0,
    )
    U = so5_cayley2(a)
    eye = torch.eye(5, dtype=torch.float64).expand_as(U)
    assert torch.allclose(torch.matmul(U.transpose(-1, -2), U), eye, atol=1e-12)
    assert torch.allclose(torch.linalg.det(U), torch.ones(U.shape[0], dtype=torch.float64), atol=1e-12)
    assert torch.allclose(U[:4], eye[:4], atol=1e-12)

    # 2. Exact 180-deg embedded O(4) reflection diag(-1, 1, 1, 1, -1) at finite norm a[3]=2.0 (pair (0,4))
    a_ref = torch.zeros(10, dtype=torch.float64)
    a_ref[3] = 2.0
    U_ref = so5_cayley2(a_ref)
    target = torch.diag(torch.tensor([-1.0, 1.0, 1.0, 1.0, -1.0], dtype=torch.float64))
    assert torch.allclose(U_ref, target, atol=1e-14), f"180-deg SO(5) reflection mismatch: {U_ref}"

    # 3. Exact parallel vs sequential prefix scan match & float64 gradcheck
    a_seq = torch.randn(1, 2, 7, 1, 10, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        u_seq = so5_cayley2(a_seq)
        g_par = parallel_orth_scan(u_seq)
        g_ref = sequential_orth_reference(u_seq)
        assert (g_par - g_ref).abs().max().item() < 1e-13
    assert torch.autograd.gradcheck(
        lambda x: parallel_orth_scan(so5_cayley2(x)),
        (a_seq,),
        atol=1e-6,
        rtol=1e-5,
    )


def test_graded_so2_so5_cay2_pairwise_sdpa_bounds_and_causality() -> None:
    torch.manual_seed(77)
    d_model = 64
    B, T = 2, 10
    x = torch.randn(B, T, d_model)

    # 1. Exact parameter match & lam_slow_na <= 0.002 cap for H=4 and H=1
    for n_heads in (4, 1):
        m_rope = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        m_so5 = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm="graded_so2_so5_cay2", d_model=d_model, n_heads=n_heads, n_layers=2
        )
        diff = abs(m_so5.count_parameters() - m_rope.count_parameters())
        assert diff <= 2 * d_model, f"graded_so2_so5_cay2 (H={n_heads}) param diff={diff}"

        layer = m_so5.blocks[0].attn
        with torch.no_grad():
            layer.spiral_eta.fill_(100.0)
        lams = layer.get_lambdas()
        assert lams is not None
        slow_idx = 2 if n_heads == 4 else 0
        assert float(lams[slow_idx].item()) <= 0.002 + 1e-9

        # Exact 0.0 causality on 2-layer model
        m_so5.eval()
        tok1 = torch.randint(0, TOTAL_VOCAB, (2, 16))
        tok2 = tok1.clone()
        tok2[:, 8] = (tok2[:, 8] + 3) % TOTAL_VOCAB
        with torch.no_grad():
            o1, _ = m_so5(tok1, return_all_positions=True)
            o2, _ = m_so5(tok2, return_all_positions=True)
        assert float((o1[:, :8] - o2[:, :8]).abs().max().item()) == 0.0
        assert float((o1[:, 8:] - o2[:, 8:]).abs().max().item()) > 1e-4

        # Finite gradients on all parameters
        m_so5.train()
        out_tr, _ = m_so5(tok1, return_all_positions=True)
        out_tr.pow(2).mean().backward()
        for name, p in m_so5.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # 2. Exact O(T^2) pairwise SDPA reference check (H=4)
    layer = CausalGaugeAttentionArm(d_model=d_model, n_heads=4, arm="graded_so2_so5_cay2", rope_base=500.0)
    layer.eval()
    with torch.no_grad():
        fast_out, _ = layer(x)
        H, Dh, B8 = 4, 16, 2
        qkv = layer.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        g_ema = layer.ema_gate(x)
        clk = torch.cumsum(g_ema, dim=-1)
        lams = layer.get_lambdas()
        eps_na = torch.sigmoid(layer.eps_logit).view(1, 2, 1)
        g_na = eps_na + (1.0 - eps_na) * g_ema[:, 2:]
        a_na = layer.omega_proj(x).view(B, T, 2, B8, 10).permute(0, 2, 1, 3, 4)
        u_na = so5_cayley2(g_na.unsqueeze(-1).unsqueeze(-1) * a_na)

        ref_attn = torch.zeros_like(q)
        for m in range(T):
            l_ab, v_ab_list = [], []
            l_na, v_na_list = [], []
            for n in range(m + 1):
                dclk = (clk[:, :2, m] - clk[:, :2, n]).unsqueeze(-1)
                delta = dclk * layer.inv_freq.view(1, 1, -1)
                c, s = torch.cos(delta), torch.sin(delta)
                kn_ab = apply_rotary(k[:, :2, n], c, -s)
                vn_ab = apply_rotary(v[:, :2, n], c, s)
                damp_ab = -lams[:2].view(1, 2) * (clk[:, :2, m] - clk[:, :2, n])
                l_ab.append((q[:, :2, m] * kn_ab).sum(dim=-1) / math.sqrt(Dh) + damp_ab)
                v_ab_list.append(vn_ab)

                P = torch.eye(5).view(1, 1, 1, 5, 5).expand(B, 2, B8, 5, 5).clone()
                for s_idx in range(n + 1, m + 1):
                    P = torch.matmul(u_na[:, :, s_idx], P)
                kn_na = orth_act_5d_in_8d(P, k[:, 2:, n].reshape(B, 2, B8, 8)).reshape(B, 2, Dh)
                vn_na = orth_act_5d_in_8d(P, v[:, 2:, n].reshape(B, 2, B8, 8)).reshape(B, 2, Dh)
                damp_na = -lams[2:].view(1, 2) * (clk[:, 2:, m] - clk[:, 2:, n])
                l_na.append((q[:, 2:, m] * kn_na).sum(dim=-1) / math.sqrt(Dh) + damp_na)
                v_na_list.append(vn_na)

            w_ab = torch.softmax(torch.stack(l_ab, dim=-1), dim=-1)
            ref_attn[:, :2, m] = sum(w_ab[:, :, n].unsqueeze(-1) * v_ab_list[n] for n in range(m + 1))
            w_na = torch.softmax(torch.stack(l_na, dim=-1), dim=-1)
            ref_attn[:, 2:, m] = sum(w_na[:, :, n].unsqueeze(-1) * v_na_list[n] for n in range(m + 1))

        ref_out = layer.o_proj(ref_attn.transpose(1, 2).contiguous().view(B, T, d_model))
        assert (fast_out - ref_out).abs().max().item() < 1e-5


def test_gdn_attn_hybrids_causality_grads_and_param_match() -> None:
    torch.manual_seed(88)
    d_model = 64

    # 1. Layer hybrids (RoPE and NoPE) work for both H=4 and H=1
    assert resolve_layer_arm("gdn_attn_layer_hybrid", 0) == "gated_deltanet"
    assert resolve_layer_arm("gdn_attn_layer_hybrid", 1) == "standard_rope"
    assert resolve_layer_arm("gdn_nope_layer_hybrid", 0) == "gated_deltanet"
    assert resolve_layer_arm("gdn_nope_layer_hybrid", 1) == "standard_nope"
    for layer_arm, l1_expected in (
        ("gdn_attn_layer_hybrid", "standard_rope"),
        ("gdn_nope_layer_hybrid", "standard_nope"),
    ):
        for n_heads in (4, 1):
            m_rope = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=n_heads, n_layers=2
            )
            m_lh = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=64, arm=layer_arm, d_model=d_model, n_heads=n_heads, n_layers=2
            )
            assert abs(m_lh.count_parameters() - m_rope.count_parameters()) <= 2 * d_model
            assert m_lh.blocks[0].attn.arm == "gated_deltanet"
            assert m_lh.blocks[1].attn.arm == l1_expected

            m_lh.eval()
            tok1 = torch.randint(0, TOTAL_VOCAB, (2, 18))
            tok2 = tok1.clone()
            tok2[:, 9] = (tok2[:, 9] + 5) % TOTAL_VOCAB
            with torch.no_grad():
                o1, _ = m_lh(tok1, return_all_positions=True)
                o2, _ = m_lh(tok2, return_all_positions=True)
            assert float((o1[:, :9] - o2[:, :9]).abs().max().item()) == 0.0
            assert float((o1[:, 9:] - o2[:, 9:]).abs().max().item()) > 1e-4

            m_lh.train()
            out_tr, _ = m_lh(tok1, return_all_positions=True)
            out_tr.pow(2).mean().backward()
            for name, p in m_lh.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {layer_arm}.{name}"

    # 2. Head hybrids (RoPE and pure NoPE + ShortConv4 GDN) for H=4 and H=1
    for head_arm in ("gdn_attn_head_hybrid", "gdn_nope_head_hybrid"):
        for n_heads in (4, 1):
            m_rope_h = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=n_heads, n_layers=2
            )
            m_hh = GaugeCausalTransformer(
                vocab_size=TOTAL_VOCAB, n_classes=64, arm=head_arm, d_model=d_model, n_heads=n_heads, n_layers=2
            )
            assert abs(m_hh.count_parameters() - m_rope_h.count_parameters()) <= 2 * d_model
            m_hh.eval()
            tok1 = torch.randint(0, TOTAL_VOCAB, (2, 18))
            tok2 = tok1.clone()
            tok2[:, 9] = (tok2[:, 9] + 5) % TOTAL_VOCAB
            with torch.no_grad():
                o1, _ = m_hh(tok1, return_all_positions=True)
                o2, _ = m_hh(tok2, return_all_positions=True)
            assert float((o1[:, :9] - o2[:, :9]).abs().max().item()) == 0.0
            assert float((o1[:, 9:] - o2[:, 9:]).abs().max().item()) > 1e-4

            m_hh.train()
            out_tr, _ = m_hh(tok1, return_all_positions=True)
            out_tr.pow(2).mean().backward()
            for name, p in m_hh.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {head_arm}.{name}"


def test_graded_124m_head_purity_arms_pairwise_and_param_match() -> None:
    torch.manual_seed(99)
    d_model = 64
    B, T = 2, 10
    x = torch.randn(B, T, d_model)
    m_rope = GaugeCausalTransformer(
        vocab_size=TOTAL_VOCAB, n_classes=64, arm="standard_rope", d_model=d_model, n_heads=4, n_layers=2
    )

    for arm in ("graded_124m_nope_na", "graded_124m_pure_na"):
        m = GaugeCausalTransformer(
            vocab_size=TOTAL_VOCAB, n_classes=64, arm=arm, d_model=d_model, n_heads=4, n_layers=2
        )
        assert abs(m.count_parameters() - m_rope.count_parameters()) <= 2 * d_model

        # Pairwise SDPA equivalence confirming zero SO(2) rotation inside graded heads
        layer = m.blocks[0].attn
        layer.eval()
        with torch.no_grad():
            fast_out, diag = layer(x, return_diagnostics=True)
            assert diag is not None
            assert float(diag["spiral_lambdas"][0].item()) == 0.0
            H, Dh = 4, 16
            qkv = layer.qkv(x).view(B, T, 3, H, Dh)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            g_act = layer.ema_gate(x)
            clk_act = torch.cumsum(g_act, dim=-1)
            lams = layer.get_lambdas()
            eps_na = torch.sigmoid(layer.eps_logit).view(1, 2, 1)
            g_na = eps_na + (1.0 - eps_na) * g_act[:, 1:]
            d_ab, b_na = layer.d_ab, layer.b_na
            a_na = layer.omega_proj(x).view(B, T, 2, b_na, 3).permute(0, 2, 1, 3, 4)
            u_na = quat_cayley2(g_na.unsqueeze(-1).unsqueeze(-1) * a_na)

            ref_attn = torch.zeros_like(q)
            ref_attn[:, :1] = F.scaled_dot_product_attention(q[:, :1], k[:, :1], v[:, :1], is_causal=True)
            for m_pos in range(T):
                l_ab, v_ab_l = [], []
                l_gr, v_gr_l = [], []
                for n_pos in range(m_pos + 1):
                    dclk = (clk_act[:, :1, m_pos] - clk_act[:, :1, n_pos]).unsqueeze(-1)
                    delta = dclk * layer.inv_freq.view(1, 1, -1)
                    c, s = torch.cos(delta), torch.sin(delta)
                    kn_ab = apply_rotary(k[:, 1:2, n_pos], c, -s)
                    vn_ab = apply_rotary(v[:, 1:2, n_pos], c, s)
                    damp_ab = -lams[1:2].view(1, 1) * (clk_act[:, :1, m_pos] - clk_act[:, :1, n_pos])
                    l_ab.append((q[:, 1:2, m_pos] * kn_ab).sum(dim=-1) / math.sqrt(Dh) + damp_ab)
                    v_ab_l.append(vn_ab)

                    pl = torch.zeros(B, 2, b_na, 4)
                    pl[..., 0] = 1.0
                    for s_idx in range(n_pos + 1, m_pos + 1):
                        pl = quat_mul(u_na[:, :, s_idx], pl)
                    kn_na = quat_act_so3(pl, k[:, 2:, n_pos, d_ab:].reshape(B, 2, b_na, 4)).reshape(B, 2, layer.d_na)
                    vn_na = quat_act_so3(pl, v[:, 2:, n_pos, d_ab:].reshape(B, 2, b_na, 4)).reshape(B, 2, layer.d_na)
                    if d_ab > 0:
                        kn_gr = torch.cat([k[:, 2:, n_pos, :d_ab], kn_na], dim=-1)
                        vn_gr = torch.cat([v[:, 2:, n_pos, :d_ab], vn_na], dim=-1)
                    else:
                        kn_gr, vn_gr = kn_na, vn_na
                    damp_gr = -lams[2:].view(1, 2) * (clk_act[:, 1:, m_pos] - clk_act[:, 1:, n_pos])
                    l_gr.append((q[:, 2:, m_pos] * kn_gr).sum(dim=-1) / math.sqrt(Dh) + damp_gr)
                    v_gr_l.append(vn_gr)

                w_ab = torch.softmax(torch.stack(l_ab, dim=-1), dim=-1)
                ref_attn[:, 1:2, m_pos] = sum(w_ab[:, :, n_pos].unsqueeze(-1) * v_ab_l[n_pos] for n_pos in range(m_pos + 1))
                w_gr = torch.softmax(torch.stack(l_gr, dim=-1), dim=-1)
                ref_attn[:, 2:, m_pos] = sum(w_gr[:, :, n_pos].unsqueeze(-1) * v_gr_l[n_pos] for n_pos in range(m_pos + 1))

            ref_out = layer.o_proj(ref_attn.transpose(1, 2).contiguous().view(B, T, d_model))
            assert (fast_out - ref_out).abs().max().item() < 1e-5, f"{arm} pairwise mismatch"


def test_s5_swap_mqar_generators_exact() -> None:
    rng = np.random.default_rng(2028)
    assert CONTENT_VOCAB == 64 and S5_MQAR_KEY_BASE == 64
    assert S5_MQAR_KEY_BASE + S5_ORDER <= S5_MQAR_MOVE_BASE
    assert S5_MQAR_MOVE_BASE + S5_NUM_MOVES <= S5_MQAR_START_TOK < S5_MQAR_VOCAB

    xw, yw = generate_s5_mqar_warmup_batch(8, n_keys=60, n_queries=60, rng=rng)
    assert xw.shape == (8, 2 * 60 + 1 + 60)
    assert (yw[:, : 2 * 60 + 1] == -100).all()
    assert (yw[:, 2 * 60 + 1 :] >= 0).all() and (yw[:, 2 * 60 + 1 :] < CONTENT_VOCAB).all()

    xj, yj, fy = generate_s5_mqar_joint_batch(16, n_keys=60, n_moves=48, rng=rng, filler_len=16)
    assert xj.shape == (16, 2 * 60 + 1 + 64)
    assert (yj[:, : 2 * 60 + 1] == -100).all()
    assert torch.equal(yj[:, -1], fy)
    saw_noop = False
    for b in range(8):
        kv = {}
        for ki in range(60):
            ks = int(xj[b, 2 * ki].item()) - S5_MQAR_KEY_BASE
            val = int(xj[b, 2 * ki + 1].item())
            assert 0 <= ks < S5_ORDER and 0 <= val < CONTENT_VOCAB
            kv[ks] = val
        assert len(kv) == 60
        st = S5_IDENTITY
        for t in range(64):
            mv = int(xj[b, 2 * 60 + 1 + t].item()) - S5_MQAR_MOVE_BASE
            prev = st
            st = int(S5_MUL[S5_GENS[mv], st])
            if mv == 0:
                saw_noop = True
                assert st == prev
            expected = kv[st] if st in kv else -100
            assert int(yj[b, 2 * 60 + 1 + t].item()) == expected
        assert kv[st] == int(fy[b].item())
    assert saw_noop
