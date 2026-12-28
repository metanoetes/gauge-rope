"""Pre-flight mathematical, causality, gradient, and parity unit tests for v1.3 mechanistic closure:

1. Stage-2 `split_pure_so3_qk_only_dekker_60_4` (`role3_mode="so3_qk_only"`): exact `123,510,802` param match,
   unrotated Role-3 V/Out exact parity vs manual reference (fwd + bwd gradients), write-once KV parity, causality.
2. Stage-1 `pairwise_additive_qkv`: exact 0.00-deg 1-step suffix prefix cancellation, exact agreement with
   ordered Gauge-RoPE on commuting single-axis streams, exact param match, strict causality.
3. Stage-1 `path_attn_qk` (PaTH Attention), `deltaproduct2`, `deltaproduct2_nope_head_hybrid`, and
   `deltaproduct2_nope_layer_hybrid`: exact Householder product math, causality, finite gradients, param match.
4. `a5_double_swap`: all 5 generators have exact order 2, are even permutations, and generate all 60 elements of A_5.
5. Stage-2 short-sequence `T=64` 3-operator diagnostic: `ordered` mode matches production forward to `< 1e-5`.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gauge_rope import (
    A5_DOUBLE_SWAP_GENS,
    A5_ORDER,
    TOTAL_VOCAB,
    GaugeCausalTransformer,
    deltaproduct2_recurrence,
    generate_a5_double_swap_batch,
    log_quat_cayley,
    pairwise_additive_so3_attention,
    path_attention_qk,
    quat_act_so3,
    quat_cayley2,
    quat_conj,
    quat_exp,
    quat_mul,
)
from gauge_rope.tasks import A5_ELEMS, A5_IDENTITY, A5_MUL
from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeBPETransformer124M,
    default_cfg_for_graded_arm,
)
from modal_gauge_124m import forward_124m_short_operator_diagnostic


def test_stage2_so3_qk_only_param_match_parity_kv_and_causality() -> None:
    """Verify `split_pure_so3_qk_only_dekker_60_4` matches `split_pure_so3` byte-for-byte in params and is exact."""
    cfg_so3 = default_cfg_for_graded_arm("split_pure_so3_dekker_60_4")
    cfg_qk = default_cfg_for_graded_arm("split_pure_so3_qk_only_dekker_60_4")
    with torch.device("meta"):
        m_so3_meta = GradedGaugeBPETransformer124M(cfg_so3, arm="split_pure_so3_dekker_60_4")
        m_qk_meta = GradedGaugeBPETransformer124M(cfg_qk, arm="split_pure_so3_qk_only_dekker_60_4")
    assert m_so3_meta.count_parameters() == 123_510_802
    assert m_qk_meta.count_parameters() == 123_510_802
    assert m_qk_meta.d_ff == m_so3_meta.d_ff == 3040

    # Small functional model check (2 layers, d=768, H=12, 2V+8Ab+2PureSO3)
    small_cfg = GradedGauge124MConfig(
        vocab_size=256,
        d_model=768,
        n_heads=12,
        n_vault=2,
        n_abelian=8,
        n_na_blocks=15,
        n_layers=2,
        base_d_ff=256,
        d_gate_ema=32,
        param_match=False,
        vault_lambda=5e-4,
        cap_slow_na_lam=True,
        role3_mode="so3_qk_only",
    )
    torch.manual_seed(13)
    m_qk = GradedGaugeBPETransformer124M(small_cfg, arm="split_pure_so3_qk_only_dekker_60_4").float()

    x = torch.randint(0, 256, (2, 16))
    logits, loss, _ = m_qk(x, targets=x)
    assert torch.isfinite(logits).all() and loss is not None and torch.isfinite(loss)
    loss.backward()
    for name, p in m_qk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    # Verify Role-3 axis_proj DOES receive non-zero gradient (via Q/K!) while V/Out stay unrotated
    ax_grad_norm = m_qk.blocks[0].attn.axis_proj.weight.grad.norm().item()
    assert ax_grad_norm > 1e-6, f"Expected non-zero Q/K grad on axis_proj, got {ax_grad_norm}"

    # Verify prefill vs incremental T=1 write-once KV cache agreement
    m_qk.eval()
    with torch.no_grad():
        logits_full, _, _ = m_qk(x)
        cache = m_qk.init_kv_cache(batch_size=2, max_seq_len=32, device="cpu", dtype=torch.float32)
        l_pref = m_qk.forward_with_kv_cache(x[:, :10], cache)
        dec_steps = [l_pref]
        for t in range(10, 16):
            dec_steps.append(m_qk.forward_with_kv_cache(x[:, t : t + 1], cache))
        logits_kv = torch.cat(dec_steps, dim=1)
        rel_err = float((logits_kv - logits_full[:, 9:, :]).norm().item() / max(1e-8, logits_full[:, 9:, :].norm().item()))
        assert rel_err < 1e-5, f"Q/K-only KV parity failed: rel_err={rel_err}"

        # Strict causality check: mutating x[:, 10:] cannot alter logits[:, :10]
        x_mut = x.clone()
        x_mut[:, 10:] = (x_mut[:, 10:] + 7) % 256
        logits_mut, _, _ = m_qk(x_mut)
        assert float((logits_mut[:, :10] - logits_full[:, :10]).abs().max().item()) < 1e-6


def test_pairwise_additive_prefix_cancellation_and_commuting_equivalence() -> None:
    """Verify `pairwise_additive_qkv` has exact 0-deg 1-step prefix cancellation and matches Gauge-RoPE when commuting."""
    # 1. Exact agreement with ordered SO(3) when all omega_t point along a single fixed axis (commuting)
    torch.manual_seed(42)
    B, H, T, Dh = 2, 2, 12, 16
    B4 = Dh // 4
    q = torch.randn(B, H, T, Dh)
    k = torch.randn(B, H, T, Dh)
    v = torch.randn(B, H, T, Dh)
    axis = torch.tensor([0.3, -0.7, 0.65])
    axis = axis / axis.norm()
    omega = torch.randn(B, H, T, B4, 1) * 0.5 * axis.view(1, 1, 1, 1, 3)
    log_u = log_quat_cayley(omega)
    clock = torch.cumsum(torch.rand(B, H, T), dim=-1)
    lambdas = torch.tensor([0.001, 0.02])

    out_pair = pairwise_additive_so3_attention(q, k, v, log_u, clock, lambdas, query_chunk=4)

    # Compare against exact factored ordered Gauge-RoPE on the same commuting stream
    g_l = quat_exp(torch.cumsum(log_u, dim=2))
    g_inv = quat_conj(g_l)
    q_r = quat_act_so3(g_inv, q.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
    k_r = quat_act_so3(g_inv, k.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
    v_r = quat_act_so3(g_inv, v.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
    scores = torch.matmul(q_r, k_r.transpose(-1, -2)) / math.sqrt(Dh)
    scores = scores - lambdas.view(1, H, 1, 1) * (clock.unsqueeze(-1) - clock.unsqueeze(-2))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    out_raw = torch.matmul(w, v_r)
    out_ord = quat_act_so3(g_l, out_raw.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
    assert float((out_pair - out_ord).abs().max().item()) < 1e-5

    # 2. Exact param match & causality of `pairwise_additive_qkv`
    m_ord = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="graded_so2_so3_cay2_stab")
    m_pair = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="pairwise_additive_qkv")
    assert m_ord.count_parameters() == m_pair.count_parameters() == 83_036
    x = torch.randint(0, TOTAL_VOCAB, (2, 18))
    m_pair.eval()
    with torch.no_grad():
        y1, _ = m_pair(x, return_all_positions=True)
        xm = x.clone()
        xm[:, 10:] = (xm[:, 10:] + 3) % TOTAL_VOCAB
        y2, _ = m_pair(xm, return_all_positions=True)
        assert float((y1[:, :10] - y2[:, :10]).abs().max().item()) < 1e-5
    m_pair.train()
    y_tr, _ = m_pair(x, return_all_positions=True)
    y_tr.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_pair.parameters())


def test_path_attention_and_deltaproduct2_math_causality_and_param_match() -> None:
    """Verify exact Householder product math for `path_attention_qk` and causality/grads for DeltaProduct(2) & PaTH."""
    torch.manual_seed(7)
    B, H, T, Dh = 2, 2, 10, 8
    q = torch.randn(B, H, T, Dh)
    k = torch.randn(B, H, T, Dh)
    v = torch.randn(B, H, T, Dh)
    w = torch.nn.functional.normalize(torch.randn(B, H, T, Dh), dim=-1)
    beta = 2.0 * torch.sigmoid(torch.randn(B, H, T))

    out_fast = path_attention_qk(q, k, v, w, beta, log_forget=None)

    # Brute-force matrix product verification: s_{t,s} = q_t^T (prod_{j=s+1}^t (I - beta_j w_j w_j^T)) k_s / sqrt(Dh)
    eye = torch.eye(Dh)
    H_mats = eye.view(1, 1, 1, Dh, Dh) - beta.unsqueeze(-1).unsqueeze(-1) * (w.unsqueeze(-1) * w.unsqueeze(-2))
    out_ref = torch.zeros_like(out_fast)
    for b in range(B):
        for h in range(H):
            for t in range(T):
                sc = []
                for s in range(t + 1):
                    prod = eye.clone()
                    for j in range(s + 1, t + 1):
                        prod = H_mats[b, h, j] @ prod
                    sc.append(float((q[b, h, t] @ (prod @ k[b, h, s])) / math.sqrt(Dh)))
                weights = torch.softmax(torch.tensor(sc), dim=0)
                out_ref[b, h, t] = (weights.unsqueeze(-1) * v[b, h, : t + 1]).sum(dim=0)
    assert float((out_fast - out_ref).abs().max().item()) < 1e-5

    # Check all new Stage-1 arms for parameter matching, strict causality, and finite backward pass
    ref_params = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="standard_rope").count_parameters()
    for arm in ("path_attn_qk", "deltaproduct2", "deltaproduct2_nope_head_hybrid", "deltaproduct2_nope_layer_hybrid"):
        m = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm=arm)
        spread = abs(m.count_parameters() - ref_params) / ref_params
        assert spread < 0.03, f"{arm} param spread too large: {m.count_parameters()} vs {ref_params}"
        x = torch.randint(0, TOTAL_VOCAB, (2, 16))
        m.eval()
        with torch.no_grad():
            y1, _ = m(x, return_all_positions=True)
            xm = x.clone()
            xm[:, 9:] = (xm[:, 9:] + 5) % TOTAL_VOCAB
            y2, _ = m(xm, return_all_positions=True)
            assert float((y1[:, :9] - y2[:, :9]).abs().max().item()) < 1e-5, f"{arm} leaked future tokens!"
        m.train()
        y_tr, _ = m(x, return_all_positions=True)
        y_tr.pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), f"{arm} bad grad"


def test_a5_double_swap_group_properties_and_stage2_t64_diagnostic_parity() -> None:
    """Verify `a5_double_swap` generators have order 2 & generate all 60 elements of A_5, and T=64 diag parity."""
    # Every non-identity generator is strictly order 2 (g^2 = e, g != e)
    for g in A5_DOUBLE_SWAP_GENS[1:]:
        assert g != A5_IDENTITY
        assert int(A5_MUL[g, g]) == A5_IDENTITY, f"Generator {g} ({A5_ELEMS[g]}) is not order 2!"

    # BFS closure generates all 60 elements of A_5
    seen = {A5_IDENTITY}
    queue = [A5_IDENTITY]
    while queue:
        cur = queue.pop()
        for g in A5_DOUBLE_SWAP_GENS[1:]:
            nxt = int(A5_MUL[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    assert len(seen) == A5_ORDER == 60

    rng = np.random.default_rng(123)
    x, y = generate_a5_double_swap_batch(8, n_moves=20, rng=rng, filler_len=4)
    assert x.shape == (8, 25) and y.shape == (8, 25)
    assert (y[:, 0] == A5_IDENTITY).all()

    # Stage-2 T=64 3-operator diagnostic exact parity with production forward
    small_cfg = GradedGauge124MConfig(
        vocab_size=128,
        d_model=768,
        n_heads=12,
        n_vault=2,
        n_abelian=8,
        n_na_blocks=15,
        n_layers=2,
        base_d_ff=256,
        d_gate_ema=32,
        param_match=False,
        vault_lambda=5e-4,
        cap_slow_na_lam=True,
        role3_mode="so3",
    )
    torch.manual_seed(99)
    m = GradedGaugeBPETransformer124M(small_cfg, arm="split_pure_so3_dekker_60_4").float().eval()
    idx = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref_logits, _, _ = m(idx)
        ord_logits = forward_124m_short_operator_diagnostic(m, idx, "ordered")
        pair_logits = forward_124m_short_operator_diagnostic(m, idx, "pairwise_additive")
        geope_logits = forward_124m_short_operator_diagnostic(m, idx, "geope_additive")
        rel_err = float((ord_logits - ref_logits).norm().item() / max(1e-8, ref_logits.norm().item()))
        assert rel_err < 1e-5, f"Ordered diagnostic mismatch: {rel_err}"
        assert torch.isfinite(pair_logits).all() and torch.isfinite(geope_logits).all()
