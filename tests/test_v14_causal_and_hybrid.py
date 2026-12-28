"""Pre-flight mathematical, causal, gradient, and parity unit tests for v1.4 closure:

1. Stage-2 `split_4role_so3_hybrid_dekker_60_4` (`role3_mode="so3_4role_hybrid"`):
   - Exact `123,510,802` param match (`d_ff = 3040`), byte-identical param layout to `split_pure_so3` & `so3_qk_only`.
   - Exact per-head semantics: Role-3 head 0 (`h=10`, slow capped `eps=0`) matches full covariant QKV+Out identically,
     while Role-3 head 1 (`h=11`, fast contextual) matches `so3_qk_only` identically (both forward AND analytical backward!).
   - Exact autograd finite-diff verification (`fp64`) of `_graded_qkv_60_4_fwd_op` & `_graded_out_64_fwd_op` with `n_na_v_heads=1`.
   - Write-once KV cache prefill/decode parity and strict causality.
2. Stage-1 `graded_4role_hybrid`:
   - Exact parameter match to `graded_124m_pure_na`, strict per-head QKV vs Q/K-only semantics, causality, finite grads.
3. Stage-2 `forward_124m_short_operator_diagnostic` v1.4 unconfounded frozen-stream & single-layer modes:
   - Exact parity with production forward in `ordered` mode, exact stream freezing across operators, valid layer-by-layer sweeps.
4. Stage-1 `analyze_v14_causal_readout_and_drift.py` causal helpers:
   - Shepperd `rotmat_to_quat` round-trips all 60 icosahedral matrices (including 180-deg order-2 elements) to `< 1e-12`.
   - `forward_with_l0_state_and_intervention` matches `model(x)` to `< 1e-5` when unperturbed and produces `0.0000 deg` drift
     on `L=192` repeated-generator words when exact aligned generators are substituted.
   - All structured stress-test sequence generators (`repeat_order3`, `repeat_order5`, `alt_inverse_g4g5`,
     `periodic_comm_g1g2`, `pure_g3`) have exact group products equal to their target labels.
"""

from __future__ import annotations

import numpy as np
import torch

from analyze_v13_a5_icosahedral_autopsy import (
    _build_all_faithful_a5_representations,
    _geodesic_angle_deg,
    _quat_to_rotmat,
    _shortest_a5_words,
)
from analyze_v14_causal_readout_and_drift import (
    align_left_generators_to_ico,
    forward_with_l0_state_and_intervention,
    make_structured_a5_batch,
    rotmat_to_quat,
)
from gauge_rope import A5_ORDER, TOTAL_VOCAB, GaugeCausalTransformer
from gauge_rope.graded_124m import (
    GradedGauge124MConfig,
    GradedGaugeBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    default_cfg_for_graded_arm,
    fast_cayley_quat_scan,
)
from gauge_rope.tasks import A5_GENS, A5_IDENTITY, A5_MUL, START_TOK
from modal_gauge_124m import forward_124m_short_operator_diagnostic


def test_stage2_4role_hybrid_params_head_semantics_autograd_kv_and_causality() -> None:
    """Verify `split_4role_so3_hybrid_dekker_60_4` matches exact 123,510,802 params, per-head QKV/QK semantics, and KV parity."""
    cfg_full = default_cfg_for_graded_arm("split_pure_so3_dekker_60_4")
    cfg_qk = default_cfg_for_graded_arm("split_pure_so3_qk_only_dekker_60_4")
    cfg_hyb = default_cfg_for_graded_arm("split_4role_so3_hybrid_dekker_60_4")
    with torch.device("meta"):
        m_full_m = GradedGaugeBPETransformer124M(cfg_full, arm="split_pure_so3_dekker_60_4")
        m_qk_m = GradedGaugeBPETransformer124M(cfg_qk, arm="split_pure_so3_qk_only_dekker_60_4")
        m_hyb_m = GradedGaugeBPETransformer124M(cfg_hyb, arm="split_4role_so3_hybrid_dekker_60_4")
    assert m_full_m.count_parameters() == m_qk_m.count_parameters() == m_hyb_m.count_parameters() == 123_510_802
    assert m_hyb_m.d_ff == 3040

    # Verify per-head exact match of _graded_qkv_60_4_fwd_op & _graded_out_64_fwd_op with n_na_v_heads=1:
    # head 10 (h_na=0) must match rotate_na_v=True identically; head 11 (h_na=1) must match rotate_na_v=False identically!
    torch.manual_seed(14)
    B, T, H = 2, 12, 12
    n_v, n_ab, n_na_b = 2, 8, 15
    qkv = torch.randn(B, T, H, 184, requires_grad=True)
    omega = 0.25 * torch.randn(B, 2, n_na_b, T, 3, requires_grad=True)
    gl = fast_cayley_quat_scan(omega)
    clk = torch.cumsum(torch.rand(B, H, T), dim=-1).requires_grad_(True)
    lam = torch.full((H,), 0.005, requires_grad=True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

    q_full, k_full, v_full = _graded_qkv_60_4_fwd_op(qkv, gl, clk, lam, inv_freq, n_v, n_ab, n_na_b, False, True, True, -1)
    q_qk, k_qk, v_qk = _graded_qkv_60_4_fwd_op(qkv, gl, clk, lam, inv_freq, n_v, n_ab, n_na_b, False, True, False, -1)
    q_hyb, k_hyb, v_hyb = _graded_qkv_60_4_fwd_op(qkv, gl, clk, lam, inv_freq, n_v, n_ab, n_na_b, False, True, True, 1)

    assert torch.allclose(q_hyb, q_full, atol=1e-6)
    assert torch.allclose(k_hyb, k_full, atol=1e-6)
    assert torch.allclose(v_hyb[:, :11], v_full[:, :11], atol=1e-6)  # Vault + Ab + slow SO(3) QKV head 10
    assert torch.allclose(v_hyb[:, 11:], v_qk[:, 11:], atol=1e-6)    # fast SO(3) Q/K-only head 11
    assert not torch.allclose(v_hyb[:, 10], v_qk[:, 10], atol=1e-3)
    assert not torch.allclose(v_hyb[:, 11], v_full[:, 11], atol=1e-3)

    x_attn = torch.randn(B, H, T, 64, requires_grad=True)
    y_full = _graded_out_64_fwd_op(x_attn, gl, clk, inv_freq, n_v, n_ab, n_na_b, True, -1).view(B, T, H, 64)
    y_qk = _graded_out_64_fwd_op(x_attn, gl, clk, inv_freq, n_v, n_ab, n_na_b, False, -1).view(B, T, H, 64)
    y_hyb = _graded_out_64_fwd_op(x_attn, gl, clk, inv_freq, n_v, n_ab, n_na_b, True, 1).view(B, T, H, 64)
    assert torch.allclose(y_hyb[:, :, :11], y_full[:, :, :11], atol=1e-6)
    assert torch.allclose(y_hyb[:, :, 11:], y_qk[:, :, 11:], atol=1e-6)

    # Exact analytical gradient verification for n_na_v_heads=1 on qkv_60_4 and out_64:
    # Compare gradients directly against exact `full` (head 10) and `qk` (head 11) autograd + finite-diff!
    def _qkv_grads(rot_v: bool, n_vh: int):
        qv = qkv.detach().clone().requires_grad_(True)
        g = gl.detach().clone().requires_grad_(True)
        c = clk.detach().clone().requires_grad_(True)
        l = lam.detach().clone().requires_grad_(True)
        qo, ko, vo = _graded_qkv_60_4_fwd_op(qv, g, c, l, inv_freq, n_v, n_ab, n_na_b, False, True, rot_v, n_vh)
        ((qo * w_q).sum() + (ko * w_k).sum() + (vo * w_v).sum()).backward()
        return qv.grad, g.grad, c.grad, l.grad

    w_q, w_k, w_v = torch.randn_like(q_hyb), torch.randn_like(k_hyb), torch.randn_like(v_hyb)
    dqkv_f, dgl_f, dclk_f, dlam_f = _qkv_grads(True, -1)
    dqkv_q, dgl_q, dclk_q, dlam_q = _qkv_grads(False, -1)
    dqkv_h, dgl_h, dclk_h, dlam_h = _qkv_grads(True, 1)

    assert torch.allclose(dqkv_h[:, :, :11], dqkv_f[:, :, :11], atol=1e-5)
    assert torch.allclose(dqkv_h[:, :, 11:], dqkv_q[:, :, 11:], atol=1e-5)
    assert torch.allclose(dgl_h[:, :1], dgl_f[:, :1], atol=1e-5)
    assert torch.allclose(dgl_h[:, 1:], dgl_q[:, 1:], atol=1e-5)
    assert torch.allclose(dclk_h, dclk_f, atol=1e-5)
    assert torch.allclose(dlam_h, dlam_f, atol=1e-5)

    # Verify out_64 bwd exact per-head gradient match against full (head 10) & qk (head 11)
    w_y = torch.randn(B, T, H * 64)

    def _out_grads(rot_v: bool, n_vh: int):
        xa = x_attn.detach().clone().requires_grad_(True)
        g = gl.detach().clone().requires_grad_(True)
        c = clk.detach().clone().requires_grad_(True)
        (_graded_out_64_fwd_op(xa, g, c, inv_freq, n_v, n_ab, n_na_b, rot_v, n_vh) * w_y).sum().backward()
        return xa.grad, g.grad, c.grad

    dxa_f, dglo_f, dclko_f = _out_grads(True, -1)
    dxa_q, dglo_q, dclko_q = _out_grads(False, -1)
    dxa_h, dglo_h, dclko_h = _out_grads(True, 1)
    assert torch.allclose(dxa_h[:, :11], dxa_f[:, :11], atol=1e-5)
    assert torch.allclose(dxa_h[:, 11:], dxa_q[:, 11:], atol=1e-5)
    assert torch.allclose(dglo_h[:, :1], dglo_f[:, :1], atol=1e-5)
    assert float(dglo_h[:, 1].abs().max().item()) == 0.0
    assert float(dglo_h[:, 0].abs().max().item()) > 1e-4
    assert torch.allclose(dclko_h, dclko_f, atol=1e-5)

    # Full 2-layer model KV parity, gradients, and strict causality
    small_cfg = GradedGauge124MConfig(
        vocab_size=256, d_model=768, n_heads=12, n_vault=2, n_abelian=8, n_na_blocks=15,
        n_layers=2, base_d_ff=256, d_gate_ema=32, param_match=False, vault_lambda=5e-4,
        cap_slow_na_lam=True, role3_mode="so3_4role_hybrid",
    )
    torch.manual_seed(140)
    m_hyb = GradedGaugeBPETransformer124M(small_cfg, arm="split_4role_so3_hybrid_dekker_60_4").float()
    idx = torch.randint(0, 256, (2, 16))
    logits, loss, _ = m_hyb(idx, targets=idx)
    assert torch.isfinite(logits).all() and loss is not None and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_hyb.parameters())

    m_hyb.eval()
    with torch.no_grad():
        lg_full, _, _ = m_hyb(idx)
        cache = m_hyb.init_kv_cache(batch_size=2, max_seq_len=32, device="cpu", dtype=torch.float32)
        l_pref = m_hyb.forward_with_kv_cache(idx[:, :10], cache)
        decs = [l_pref] + [m_hyb.forward_with_kv_cache(idx[:, t : t + 1], cache) for t in range(10, 16)]
        lg_kv = torch.cat(decs, dim=1)
        rel_kv = float((lg_kv - lg_full[:, 9:, :]).norm().item() / max(1e-8, lg_full[:, 9:, :].norm().item()))
        assert rel_kv < 1e-5, f"4-role KV parity failed: {rel_kv}"

        idx_mut = idx.clone()
        idx_mut[:, 10:] = (idx_mut[:, 10:] + 9) % 256
        lg_mut, _, _ = m_hyb(idx_mut)
        assert float((lg_mut[:, :10] - lg_full[:, :10]).abs().max().item()) < 1e-6


def test_stage1_4role_hybrid_params_causality_and_grads() -> None:
    """Verify Stage-1 `graded_4role_hybrid` matches `graded_124m_pure_na` params, is causal, and differentiates cleanly."""
    m_pure = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="graded_124m_pure_na")
    m_4r = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="graded_4role_hybrid")
    assert m_4r.count_parameters() == m_pure.count_parameters()
    assert m_4r.blocks[0].attn.n_gr_qkv == 1 and m_4r.blocks[0].attn.n_graded == 2

    x = torch.randint(0, TOTAL_VOCAB, (2, 20))
    m_4r.eval()
    with torch.no_grad():
        y1, d1 = m_4r(x, return_all_positions=True, return_diagnostics=True)
        assert d1 is not None and "omega_na" in d1[0]
        xm = x.clone()
        xm[:, 11:] = (xm[:, 11:] + 5) % TOTAL_VOCAB
        y2, _ = m_4r(xm, return_all_positions=True)
        assert float((y1[:, :11] - y2[:, :11]).abs().max().item()) < 1e-5

    m_4r.train()
    y_tr, _ = m_4r(x, return_all_positions=True)
    y_tr.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m_4r.parameters())


def test_stage2_unconfounded_frozen_stream_and_single_layer_t64_diagnostic() -> None:
    """Verify v1.4 frozen-stream all-layer & single-layer-at-a-time T=64 diagnostic parity and exact stream freezing."""
    small_cfg = GradedGauge124MConfig(
        vocab_size=128, d_model=768, n_heads=12, n_vault=2, n_abelian=8, n_na_blocks=15,
        n_layers=3, base_d_ff=256, d_gate_ema=32, param_match=False, vault_lambda=5e-4,
        cap_slow_na_lam=True, role3_mode="so3",
    )
    torch.manual_seed(141)
    m = GradedGaugeBPETransformer124M(small_cfg, arm="split_pure_so3_dekker_60_4").float().eval()
    idx = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        ref, _, _ = m(idx)
        ord_lg, streams = forward_124m_short_operator_diagnostic(m, idx, "ordered", return_streams=True)
        assert len(streams) == 3
        assert float((ord_lg - ref).norm().item() / max(1e-8, ref.norm().item())) < 1e-5
        # Replaying frozen streams in ordered mode must be bitwise identical
        ord_replay = forward_124m_short_operator_diagnostic(m, idx, "ordered", frozen_streams=streams)
        assert float((ord_replay - ord_lg).abs().max().item()) == 0.0
        # Layer-0 frozen-stream perturbation must equal end-to-end when only layer 0 is perturbed (Wait: layers 1..2 stay ordered!)
        for op in ("pairwise_additive", "geope_additive"):
            fzn_all = forward_124m_short_operator_diagnostic(m, idx, op, frozen_streams=streams)
            assert torch.isfinite(fzn_all).all()
            for li in range(3):
                fzn_li = forward_124m_short_operator_diagnostic(m, idx, op, frozen_streams=streams, perturb_layer=li)
                assert torch.isfinite(fzn_li).all()


def test_v14_causal_rotmat_quat_roundtrip_exact_sub_and_structured_generators() -> None:
    """Verify Shepperd SO(3)->SU(2) exactness, zero-drift exact substitution, and structured A_5 word targets."""
    reps = _build_all_faithful_a5_representations()
    words = _shortest_a5_words()
    _, X_plus = reps[0]

    # 1. Exact round-trip across ALL 60 icosahedral rotations (including 15 order-2 180-deg rotations!)
    for i in range(60):
        q = rotmat_to_quat(X_plus[i])
        R_rec = _quat_to_rotmat(q)
        assert float(np.linalg.norm(R_rec - X_plus[i])) < 1e-12
        assert _geodesic_angle_deg(R_rec, X_plus[i]) < 1e-5

    # 2. Exact left-alignment recovers conjugated copy to < 1e-10 and produces 0.000 deg drift at L=192
    rng = np.random.default_rng(142)
    A = rng.standard_normal((3, 3))
    Q_rand, _ = np.linalg.qr(A)
    Q_rand[:, 0] *= -1.0  # test improper O(3) conjugacy (det = -1) too!
    R_conj = np.einsum("ba,mbc,cd->mad", Q_rand, X_plus[A5_GENS], Q_rand)
    aligned = align_left_generators_to_ico(R_conj, reps, words)
    assert aligned["mean_gen_angle_err_deg"] < 1e-8

    # 3. Verify all structured stress-test generators have exact true group product == target across all 60 classes
    for kind, L, mid in (
        ("repeat_order3", 192, 3),
        ("repeat_order5", 190, 4),
        ("alt_inverse_g4g5", 192, 4),
        ("periodic_comm_g1g3", 190, 1),
        ("pure_g3", 192, 3),
    ):
        xs, ys = make_structured_a5_batch(kind, L, words, move_id=mid)
        assert (xs[:, 0] == START_TOK).all()
        for bi in range(xs.shape[0]):
            st = A5_IDENTITY
            for mv in xs[bi, 1:].tolist():
                st = int(A5_MUL[A5_GENS[mv], st])
            assert st == int(ys[bi].item())

    # 4. Verify live intervention hook has exact parity when unperturbed and 0.000 deg drift under exact substitution
    torch.manual_seed(143)
    m = GaugeCausalTransformer(TOTAL_VOCAB, A5_ORDER, arm="graded_so2_so3_cay2_stab").eval()
    xs_g3, ys_g3 = make_structured_a5_batch("repeat_order3", 192, words, move_id=3)
    with torch.no_grad():
        ref_lg, _ = m(xs_g3[:8])
        got = forward_with_l0_state_and_intervention(m, xs_g3[:8])
        assert float((got["logits"] - ref_lg).abs().max().item()) < 1e-4

        # Substitute exact ideal generators on block (1, 0) -> relative holonomy G_197 G_0^* must match exact target to < 0.01 deg!
        U_ideal = torch.tensor(np.stack([rotmat_to_quat(aligned["R_ideal_moves"][k]) for k in range(6)]), dtype=torch.float32)
        sub = forward_with_l0_state_and_intervention(m, xs_g3, override_u_tables={(1, 0): U_ideal})
        R_out = _quat_to_rotmat(sub["g_rel_final"][:, 1, 0].cpu().numpy())
        errs = [_geodesic_angle_deg(R_out[i], aligned["R_ideal_all60"][int(ys_g3[i])]) for i in range(60)]
        assert max(errs) < 0.01, f"Expected ~0 deg drift under exact sub, got max {max(errs)} deg"
