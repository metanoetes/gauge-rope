"""Adversarial unit, opcheck, compile, KV-cache, FP8, and launch-harness parity tests for `graded_124m.py`."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from gauge_rope.graded_124m import (
    VALID_124M_GRADED_ARMS,
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    _cayley_quat_scan_bwd_op,
    _cayley_quat_scan_fwd_op,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    default_cfg_for_graded_arm,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import apply_rotary, quat_act_so3, quat_cayley2, quat_mul, sequential_quat_reference
from modal_gauge_124m import (
    ALL_VALID_124M_ARMS,
    GAUGE_CLOCK_PARAM_SUBSTRINGS,
    _build_standard_rope_124m,
    build_124m_model,
    check_bf16_kv_agreement,
    freeze_all_gauge_clock_and_decay_parameters,
    load_saved_gauge_checkpoint,
    run_frozen_clock_probe_and_long_kv_eval,
    serialize_gauge_state_dict,
    summarize_12layer_nonabelian_diagnostics,
)


def test_cayley_scan_exactness_and_coherent_radial_backward() -> None:
    torch.manual_seed(7)
    for T in (1, 7, 33, 131):
        for radial in (False, True):
            w_base = torch.randn(2, 2, 3, T, 3, dtype=torch.float64) * 0.9
            w1 = w_base.clone().requires_grad_(True)
            w2 = w_base.clone().requires_grad_(True)

            g1 = fast_cayley_quat_scan(w1)
            g2 = sequential_quat_reference(quat_cayley2(w2).permute(0, 1, 3, 2, 4)).permute(0, 1, 3, 2, 4)

            assert (g1 - g2.float()).abs().max().item() < 2e-5, f"Fwd mismatch at T={T}"

            grad_out = (g2.detach() * 3.0 + torch.randn_like(g2) * 0.2) if radial else torch.randn_like(g2)
            g1.backward(grad_out.float())
            g2.backward(grad_out)

            # 1. Analytical backward formula exactness in pure fp64 (given exact fp64 g2)
            dw_fp64 = _cayley_quat_scan_bwd_op(w_base, g2.detach(), grad_out)
            exact_err = (dw_fp64 - w2.grad).abs().max().item()
            assert exact_err < 1e-11, f"Pure fp64 analytical bwd mismatch (T={T}, radial={radial}): {exact_err}"

            # 2. End-to-end fp32-fwd scan backward vs fp64 sequential autograd (15:1 radial-to-tangent ratio)
            rel = (w1.grad - w2.grad).abs().max().item() / max(1.0, w2.grad.abs().max().item())
            assert rel < 1e-4, f"Bwd rel mismatch (T={T}, radial={radial}): {rel}"


def test_graded_qkv_and_out_exact_autograd_and_pairwise_sdpa() -> None:
    """Verify fused Role-Split Graded QKV/Out ops match exact O(T^2) pairwise attention & pure autograd."""
    torch.manual_seed(19)
    B, T, H = 1, 12, 12
    n_vault, n_abelian, n_na_blocks = 3, 5, 5
    h_na = H - n_vault - n_abelian

    qkv = torch.randn(B, T, H, 184, requires_grad=True)
    omega = (torch.randn(B, h_na, n_na_blocks, T, 3) * 0.6).requires_grad_(True)
    clock = torch.cumsum(torch.rand(B, H, T) * 0.8, dim=-1).detach().requires_grad_(True)
    lambdas = torch.cat([torch.zeros(n_vault), torch.linspace(0.002, 0.04, H - n_vault)]).requires_grad_(True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

    # 1. Custom-op forward + backward
    gl = fast_cayley_quat_scan(omega)
    q, k, v = _graded_qkv_60_4_fwd_op(qkv, gl, clock, lambdas, inv_freq, n_vault, n_abelian, n_na_blocks, False)
    attn_raw = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = _graded_out_64_fwd_op(attn_raw, gl, clock, inv_freq, n_vault, n_abelian, n_na_blocks)

    # 2. Pure O(T^2) pairwise holonomy + Abelian + NoPE reference
    qkv_r = qkv.detach().clone().requires_grad_(True)
    omega_r = omega.detach().clone().requires_grad_(True)
    clock_r = clock.detach().clone().requires_grad_(True)
    lambdas_r = lambdas.detach().clone().requires_grad_(True)

    u_na = quat_cayley2(omega_r)  # (B, h_na, n_na_blocks, T, 4)
    q_in = qkv_r[..., :60].transpose(1, 2)
    k_in = qkv_r[..., 60:120].transpose(1, 2)
    v_in = qkv_r[..., 120:184].transpose(1, 2)

    ref_heads = []
    for h in range(H):
        rows = []
        for m in range(T):
            logits_m, vals_m = [], []
            for n in range(m + 1):
                if h < n_vault:
                    dot = (q_in[:, h, m] * k_in[:, h, n]).sum(dim=-1) / math.sqrt(60.0)
                    vn = v_in[:, h, n]
                elif h < n_vault + n_abelian:
                    dc = clock_r[:, h, m] - clock_r[:, h, n]
                    phi = dc.unsqueeze(-1) * inv_freq.view(1, 32)
                    c_p, s_p = torch.cos(phi), torch.sin(phi)
                    kn = apply_rotary(k_in[:, h, n], c_p[:, :30], -s_p[:, :30])
                    vn = apply_rotary(v_in[:, h, n], c_p, s_p)
                    dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lambdas_r[h] * dc
                else:
                    h_i = h - n_vault - n_abelian
                    dc = clock_r[:, h, m] - clock_r[:, h, n]
                    phi = dc.unsqueeze(-1) * inv_freq.view(1, 32)
                    c_p, s_p = torch.cos(phi), torch.sin(phi)
                    kn_ab = apply_rotary(k_in[:, h, n, :40], c_p[:, :20], -s_p[:, :20])
                    vn_ab = apply_rotary(v_in[:, h, n, :40], c_p[:, :20], s_p[:, :20])
                    vn_tail = apply_rotary(v_in[:, h, n, 60:64], c_p[:, 30:32], s_p[:, 30:32])

                    # Exact ordered product u_m (*) ... (*) u_{n+1}
                    p_rel = torch.zeros(B, n_na_blocks, 4)
                    p_rel[..., 0] = 1.0
                    for s_idx in range(n + 1, m + 1):
                        p_rel = quat_mul(u_na[:, h_i, :, s_idx], p_rel)
                    kn_na = quat_act_so3(p_rel, k_in[:, h, n, 40:60].view(B, n_na_blocks, 4)).view(B, 20)
                    vn_na = quat_act_so3(p_rel, v_in[:, h, n, 40:60].view(B, n_na_blocks, 4)).view(B, 20)

                    kn = torch.cat([kn_ab, kn_na], dim=-1)
                    vn = torch.cat([vn_ab, vn_na, vn_tail], dim=-1)
                    dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lambdas_r[h] * dc
                logits_m.append(dot)
                vals_m.append(vn)
            w = torch.softmax(torch.stack(logits_m, dim=-1), dim=-1)
            rows.append(sum(w[:, n].unsqueeze(-1) * vals_m[n] for n in range(m + 1)))
        ref_heads.append(torch.stack(rows, dim=1))
    ref_out = torch.stack(ref_heads, dim=2).reshape(B, T, H * 64)

    fwd_diff = (out - ref_out).abs().max().item()
    assert fwd_diff < 2e-5, f"Pairwise SDPA forward mismatch: {fwd_diff}"

    # 3. Verify backward gradients match autograd through the pairwise reference!
    dy = torch.randn_like(out)
    out.backward(dy)
    ref_out.backward(dy)

    for name, g_fast, g_ref in (
        ("qkv", qkv.grad, qkv_r.grad),
        ("omega", omega.grad, omega_r.grad),
        ("clock", clock.grad, clock_r.grad),
        ("lambdas", lambdas.grad, lambdas_r.grad),
    ):
        assert g_fast is not None and g_ref is not None
        rel = (g_fast - g_ref).abs().max().item() / max(1.0, g_ref.abs().max().item())
        assert rel < 2e-4, f"Grad mismatch for {name}: rel={rel}"


def test_custom_ops_opcheck_all() -> None:
    """Run strict torch.library.opcheck(test_utils='ALL') on contiguous + non-contiguous + bf16 inputs."""
    torch.manual_seed(3)
    B, T, H = 2, 12, 12
    nv, na, nb = 3, 5, 5
    hg = H - nv - na

    # 1. cayley_quat_scan_fwd (contig + non-contig)
    w_c = torch.randn(B, hg, nb, T, 3, requires_grad=True)
    torch.library.opcheck(_cayley_quat_scan_fwd_op, (w_c,), test_utils="ALL")
    w_nc = torch.randn(B, hg, T, nb, 3).transpose(2, 3).detach().requires_grad_(True)
    torch.library.opcheck(_cayley_quat_scan_fwd_op, (w_nc,), test_utils="ALL")

    # 2. qkv_60_4_fwd (fp32 contig, fp32 non-contig, bf16 split)
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    for dt, split in ((torch.float32, False), (torch.bfloat16, True)):
        qkv = torch.randn(B, T, H, 184, dtype=dt, requires_grad=True)
        gl = quat_cayley2(torch.randn(B, hg, nb, T, 3)).detach().requires_grad_(True)
        clk = torch.cumsum(torch.rand(B, H, T) * 0.5, dim=-1).detach().requires_grad_(True)
        lam = torch.linspace(0.0, 0.04, H).detach().requires_grad_(True)
        torch.library.opcheck(
            _graded_qkv_60_4_fwd_op, (qkv, gl, clk, lam, inv_f, nv, na, nb, split), test_utils="ALL"
        )
        # Non-contiguous qkv
        qkv_nc = torch.randn(B, H, T, 184, dtype=dt).transpose(1, 2).detach().requires_grad_(True)
        torch.library.opcheck(
            _graded_qkv_60_4_fwd_op, (qkv_nc, gl, clk, lam, inv_f, nv, na, nb, split), test_utils="ALL"
        )

    # 3. out_64_fwd (contig + non-contig)
    x_c = torch.randn(B, H, T, 64, requires_grad=True)
    gl = quat_cayley2(torch.randn(B, hg, nb, T, 3)).detach().requires_grad_(True)
    clk = torch.cumsum(torch.rand(B, H, T) * 0.5, dim=-1).detach().requires_grad_(True)
    torch.library.opcheck(_graded_out_64_fwd_op, (x_c, gl, clk, inv_f, nv, na, nb), test_utils="ALL")
    x_nc = torch.randn(B, T, H, 64).transpose(1, 2).detach().requires_grad_(True)
    torch.library.opcheck(_graded_out_64_fwd_op, (x_nc, gl, clk, inv_f, nv, na, nb), test_utils="ALL")


def test_kv_cache_prefill_chunked_and_decode_parity() -> None:
    """Verify exact equivalence across full forward, prefill+T=1 decode, chunked prefill, NaN-poisoned slots, OOB zero-mutation, and vault_mscale."""
    torch.manual_seed(101)
    cfg = GradedGauge124MConfig(vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    for arm in VALID_124M_GRADED_ARMS:
        model = GradedGaugeBPETransformer124M(cfg, arm=arm).eval()
        idx = torch.randint(0, 256, (2, 18))
        targets = torch.randint(0, 256, (2, 18))
        with torch.no_grad():
            ref_logits, ref_loss, _ = model(idx, targets=targets)
            assert ref_loss is not None
            expected_loss = F.cross_entropy(ref_logits.reshape(-1, 256), targets.reshape(-1))
            assert abs(float(ref_loss.item()) - float(expected_loss.item())) < 1e-6

            last_logits, none_loss, _ = model(idx, last_only=True)
            assert none_loss is None
            assert (last_logits - ref_logits[:, -1:, :]).abs().max().item() < 1e-6

            # Prefill 10 + decode 8 x (T=1) with NaN-poisoned unwritten KV slots
            cache = model.init_kv_cache(2, 20, idx.device, torch.float32)
            for li in range(cfg.n_layers):
                cache["k"][li].fill_(float("nan"))
                cache["v"][li].fill_(float("nan"))
            out_pre = model.forward_with_kv_cache(idx[:, :10], cache, return_all_logits=True)
            outs = [out_pre]
            for t in range(10, 18):
                outs.append(model.forward_with_kv_cache(idx[:, t : t + 1], cache, return_all_logits=False))
            dec_logits = torch.cat(outs, dim=1)
            assert torch.isfinite(dec_logits).all(), f"NaN leaked from unwritten KV slots for {arm}"
            assert (ref_logits - dec_logits).abs().max().item() < 2e-4, f"T=1 decode drift for {arm}"
            assert cache["pos"] == 18

            # Out-of-bounds write (pos=18 + T=4 > cap=20) must raise ValueError with ZERO cache mutation!
            pos_snap = cache["pos"]
            clk_snap = [c.clone() for c in cache["clock"]]
            gl_snap = [g.clone() for g in cache["gl"]]
            ema_snap = [e.clone() if e is not None else None for e in cache["ema"]]
            oob_raised = False
            try:
                model.forward_with_kv_cache(idx[:, :4], cache, return_all_logits=True)
            except ValueError:
                oob_raised = True
            assert oob_raised, f"Expected ValueError on OOB KV cache access for {arm}"
            assert cache["pos"] == pos_snap
            for li in range(cfg.n_layers):
                assert torch.equal(cache["clock"][li], clk_snap[li])
                assert torch.equal(cache["gl"][li], gl_snap[li])
                if ema_snap[li] is not None:
                    assert torch.equal(cache["ema"][li], ema_snap[li])

            # Multi-chunk prefill (6 + 6 + 6) reusing the SAME cache after resetting pos=0
            cache["pos"] = 0
            chunks = [
                model.forward_with_kv_cache(idx[:, 0:6], cache, return_all_logits=True),
                model.forward_with_kv_cache(idx[:, 6:12], cache, return_all_logits=True),
                model.forward_with_kv_cache(idx[:, 12:18], cache, return_all_logits=True),
            ]
            chk_logits = torch.cat(chunks, dim=1)
            assert (ref_logits - chk_logits).abs().max().item() < 2e-4, f"Chunked prefill drift for {arm}"

            # vault_mscale=True across orig_max_len boundary (orig_max_len=8, T=18)
            model.set_vault_mscale(True, orig_max_len=8)
            ref_vm, _, _ = model(idx)
            c_vm = model.init_kv_cache(2, 20, idx.device, torch.float32)
            p_vm = model.forward_with_kv_cache(idx[:, :10], c_vm, return_all_logits=True)
            dec_vm = torch.cat(
                [p_vm] + [model.forward_with_kv_cache(idx[:, t : t + 1], c_vm, return_all_logits=False) for t in range(10, 18)],
                dim=1,
            )
            assert (ref_vm - dec_vm).abs().max().item() < 2e-4, f"vault_mscale T=1 decode drift for {arm}"
            c_vm2 = model.init_kv_cache(2, 20, idx.device, torch.float32)
            chk_vm = torch.cat(
                [
                    model.forward_with_kv_cache(idx[:, 0:6], c_vm2, return_all_logits=True),
                    model.forward_with_kv_cache(idx[:, 6:12], c_vm2, return_all_logits=True),
                    model.forward_with_kv_cache(idx[:, 12:18], c_vm2, return_all_logits=True),
                ],
                dim=1,
            )
            assert (ref_vm - chk_vm).abs().max().item() < 2e-4, f"vault_mscale chunked drift for {arm}"
            model.set_vault_mscale(False, orig_max_len=1024)

            # set_vault_mscale must reject invalid orig_max_len (<=0, bool, float)
            for bad_len in (0, -8, True, 2.5):
                bad_raised = False
                try:
                    model.set_vault_mscale(True, orig_max_len=bad_len)  # type: ignore[arg-type]
                except ValueError:
                    bad_raised = True
                assert bad_raised, f"Expected ValueError for orig_max_len={bad_len!r}"

    # Direct custom-op validation: n_na_blocks outside [1, 15] must raise ValueError
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    for bad_nb in (0, 16):
        bad_qkv_raised = False
        try:
            _graded_qkv_60_4_fwd_op(
                torch.randn(1, 4, 4, 184),
                torch.randn(1, 1, max(1, bad_nb), 4, 4),
                torch.zeros(1, 4, 4),
                torch.zeros(4),
                inv_f,
                1,
                2,
                bad_nb,
                False,
            )
        except ValueError:
            bad_qkv_raised = True
        assert bad_qkv_raised, f"Expected ValueError for _graded_qkv_60_4_fwd_op n_na_blocks={bad_nb}"
        bad_out_raised = False
        try:
            _graded_out_64_fwd_op(
                torch.randn(1, 4, 4, 64),
                torch.randn(1, 1, max(1, bad_nb), 4, 4),
                torch.zeros(1, 4, 4),
                inv_f,
                1,
                2,
                bad_nb,
            )
        except ValueError:
            bad_out_raised = True
        assert bad_out_raised, f"Expected ValueError for _graded_out_64_fwd_op n_na_blocks={bad_nb}"


def test_124m_param_parity_fp32_apply_fp16_guard_and_modes() -> None:
    """Verify <0.10% param parity vs Paper 1 (123,587,328), fp32 _apply preservation, fp16/dtype guards, and inference/fake mode safety."""
    p_paper1_rope = 123_587_328
    for arm in VALID_124M_GRADED_ARMS:
        cfg_124 = default_cfg_for_graded_arm(arm)
        with torch.device("meta"):
            m = GradedGaugeBPETransformer124M(cfg_124, arm=arm)
        p_cnt = m.count_parameters()
        assert p_cnt <= p_paper1_rope, f"{arm} exceeded Paper-1 params: {p_cnt} > {p_paper1_rope}"
        rel = (p_paper1_rope - p_cnt) / p_paper1_rope
        max_gap = (
            0.0010
            if arm
            in (
                "split_pure_so3_dekker_60_4",
                "split_pure_so3_qk_only_dekker_60_4",
                "split_4role_so3_hybrid_dekker_60_4",
                "split_geope_additive_dekker_60_4",
                "split_abelian_twin_dekker_60_4",
                "split_conformal_abelian_dekker_60_4",
            )
            else 0.0005
        )
        assert rel < max_gap, f"{arm} param gap too wide: {p_cnt} ({rel:.4%})"

    with torch.device("meta"):
        m_rope = _build_standard_rope_124m()
    assert sum(p.numel() for p in m_rope.parameters()) == p_paper1_rope

    # _apply fp32 preservation (data AND grad) + AdamW step + fp16 guard + inference_mode / FakeTensorMode
    cfg_sm = GradedGauge124MConfig(vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    m = GradedGaugeBPETransformer124M(cfg_sm, arm="split_graded_so2_so3_dekker_60_4")
    idx = torch.randint(0, 128, (2, 16))
    logits, _, _ = m(idx)
    logits.pow(2).mean().backward()

    # Cast model to bf16 AFTER backward -> fp32 freq/clock params & grads MUST remain fp32
    m.bfloat16()
    for blk in m.blocks:
        assert blk.attn.inv_freq.dtype == torch.float32
        assert blk.attn.spiral_eta.dtype == torch.float32
        assert blk.attn.spiral_eta.grad is not None and blk.attn.spiral_eta.grad.dtype == torch.float32
        if blk.attn.gamma_logit is not None:
            assert blk.attn.gamma_logit.dtype == torch.float32
            assert blk.attn.gamma_logit.grad.dtype == torch.float32
        if blk.attn.eps_ab_logit is not None:
            assert blk.attn.eps_ab_logit.dtype == torch.float32
            assert blk.attn.eps_ab_logit.grad.dtype == torch.float32
        if blk.attn.eps_na_logit is not None:
            assert blk.attn.eps_na_logit.dtype == torch.float32
            assert blk.attn.eps_na_logit.grad.dtype == torch.float32
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt.step()

    # fp16 guard must reject fp16 inputs even under autocast (both forward & forward_with_kv_cache)
    try:
        m.float()
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            m(idx)
        assert False, "Expected ValueError under float16 autocast"
    except ValueError:
        pass

    c_fp16 = m.init_kv_cache(2, 16, device="cpu", dtype=torch.float16)
    try:
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            m.forward_with_kv_cache(idx[:, :4], c_fp16)
        assert False, "Expected ValueError under float16 autocast in forward_with_kv_cache"
    except ValueError:
        pass
    assert c_fp16["pos"] == 0, "fp16 guard mutated cache pos!"

    # fp16 or mismatched-dtype KV cache must raise ValueError with ZERO mutation to cache/recurrent state
    for bad_dt in (torch.float16, torch.bfloat16):
        c_bad = m.init_kv_cache(2, 16, device="cpu", dtype=bad_dt)
        clk0 = [c.clone() for c in c_bad["clock"]]
        gl0 = [g.clone() for g in c_bad["gl"]]
        ema0 = [e.clone() if e is not None else None for e in c_bad["ema"]]
        k0 = [k.clone() for k in c_bad["k"]]
        v0 = [v.clone() for v in c_bad["v"]]
        bad_raised = False
        try:
            m.forward_with_kv_cache(idx[:, :4], c_bad)
        except ValueError:
            bad_raised = True
        assert bad_raised, f"Expected ValueError for fp32 model with {bad_dt} KV cache"
        assert c_bad["pos"] == 0
        for li in range(cfg_sm.n_layers):
            assert torch.equal(c_bad["clock"][li], clk0[li])
            assert torch.equal(c_bad["gl"][li], gl0[li])
            assert torch.equal(c_bad["k"][li], k0[li])
            assert torch.equal(c_bad["v"][li], v0[li])
            if ema0[li] is not None:
                assert torch.equal(c_bad["ema"][li], ema0[li])

    # inference_mode + FakeTensorMode must not poison subsequent training backward
    m.float()
    with torch.inference_mode():
        _ = m(idx)
    with FakeTensorMode(allow_non_fake_inputs=True):
        _ = m(torch.empty_like(idx))
    m.zero_grad()
    out, _, _ = m(idx)
    out.pow(2).mean().backward()
    assert m.blocks[0].attn.axis_proj.weight.grad is not None


def test_modal_harness_integration_ckpt_freeze_probe_and_diagnostics() -> None:
    """Verify modal_gauge_124m factory, bitwise fp32 ckpt roundtrip, 100% clock freeze, probe zero-drift, and diagnostics."""
    torch.manual_seed(2026)
    cfg_sm = GradedGauge124MConfig(vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)

    # 1. Factory covers all canonical 124M arms
    for arm in ALL_VALID_124M_ARMS:
        with torch.device("meta"):
            m_meta = build_124m_model(arm)
        assert m_meta.arm == arm and m_meta.count_parameters() <= 123_587_328

    for arm in VALID_124M_GRADED_ARMS:
        m_fp32 = build_124m_model(arm, cfg_sm).eval()
        with torch.no_grad():
            for blk in m_fp32.blocks:
                for pname in ("gamma_logit", "alpha", "eps_ab_logit", "eps_na_logit", "spiral_eta"):
                    p = getattr(blk.attn, pname, None)
                    if p is not None:
                        p.add_(1.234567e-4)

        orig_fp32 = []
        for blk in m_fp32.blocks:
            d_blk = {"inv_freq": blk.attn.inv_freq.detach().clone()}
            for pname in ("gamma_logit", "alpha", "eps_ab_logit", "eps_na_logit", "spiral_eta"):
                p = getattr(blk.attn, pname, None)
                if p is not None:
                    d_blk[pname] = p.detach().clone()
            orig_fp32.append(d_blk)

        # 2. Lossless fp32 checkpoint save/reload in bf16 + CPU check_bf16_kv_agreement on bf16 & fp32 models
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / f"{arm}.pt"
            torch.save({"arm": arm, "cfg": cfg_sm.__dict__, "state_dict": serialize_gauge_state_dict(m_fp32)}, ck)
            m_bf16 = load_saved_gauge_checkpoint(ck, device="cpu", dtype=torch.bfloat16)

        assert isinstance(m_bf16, GradedGaugeBPETransformer124M)
        assert m_bf16.blocks[0].attn.qkv_compact.weight.dtype == torch.bfloat16
        cpu_val = np.random.default_rng(11).integers(0, 200, size=300, dtype=np.uint16)
        kv_bf16 = check_bf16_kv_agreement(m_bf16, cpu_val, device="cpu")
        kv_fp32 = check_bf16_kv_agreement(m_fp32, cpu_val, device="cpu")
        assert kv_bf16["bf16_top1_token_agreement"] >= 0.90 and kv_fp32["bf16_top1_token_agreement"] >= 0.99
        for li, blk in enumerate(m_bf16.blocks):
            for pname, orig_t in orig_fp32[li].items():
                got = getattr(blk.attn, pname)
                assert got.dtype == torch.float32, f"{arm} L{li}.{pname} downcast to {got.dtype}"
                assert float((got - orig_t).abs().max().item()) == 0.0, f"{arm} L{li}.{pname} drifted on ckpt reload"

        # 3. Freeze check: EVERY non-QKV/O parameter inside blk.attn MUST be frozen!
        info = freeze_all_gauge_clock_and_decay_parameters(m_bf16)
        assert info["frozen_clock_gauge_params"] > 0
        for li, blk in enumerate(m_bf16.blocks):
            for n, p in blk.attn.named_parameters():
                if n in ("qkv_compact.weight", "o_proj.weight"):
                    assert p.requires_grad, f"{arm} L{li}.attn.{n} should stay trainable"
                else:
                    assert not p.requires_grad, f"{arm} L{li}.attn.{n} leaked past GAUGE_CLOCK_PARAM_SUBSTRINGS={GAUGE_CLOCK_PARAM_SUBSTRINGS}!"

    # 4. End-to-end mini frozen-clock probe + diagnostics on split_graded_so2_so3_dekker_60_4
    m_probe_src = build_124m_model("split_graded_so2_so3_dekker_60_4", cfg_sm).eval()
    rng = np.random.default_rng(7)
    fake_toks = rng.integers(0, 200, size=1024 * 8 + 32, dtype=np.uint16)
    rows = summarize_12layer_nonabelian_diagnostics(m_probe_src, fake_toks, boundary_tokens=[1, 2, 3], device="cpu")
    assert len(rows) == cfg_sm.n_layers
    for r in rows:
        assert 0.0 <= r["mean_g_at_boundary"] <= 1.0
        assert 0.0 <= r["mean_g_inside_span"] <= 1.0
        assert "mean_g_na_spin" in r and 0.0 <= r["mean_g_na_spin"] <= 1.0
        assert math.isfinite(r["jk_to_i_ratio"]) and math.isfinite(r["slow_jk_to_i_ratio"])

    cues = {
        "keys": list(range(200, 216)),
        "vals": list(range(216, 232)),
        "prefix": [232],
        "assign": [233],
        "query": [234],
        "boundary_tokens": [1, 2, 3],
    }
    _, kv_res = run_frozen_clock_probe_and_long_kv_eval(
        unprobed_model=m_probe_src,
        train_tokens=fake_toks,
        val_tokens=fake_toks,
        cue_bundle=cues,
        probe_steps=2,
        seq_len=128,
        micro_batch_size=4,
        eval_seq_lengths=(128,),
        n_eval_kv=4,
        device="cpu",
    )
    assert kv_res["frozen_clock_gauge_params"] > 0
    assert "T128_prose_overwritten_acc" in kv_res and "T128_boilerplate_untouched_acc" in kv_res


def test_torch_compile_fullgraph_and_fp8_kv_sanity() -> None:
    """Verify fullgraph torch.compile fwd+bwd and bounded-S3 FP8 KV-cache quantization stability."""
    torch.manual_seed(55)
    cfg_sm = GradedGauge124MConfig(vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    m = GradedGaugeBPETransformer124M(cfg_sm, arm="split_graded_so2_so3_dekker_60_4")
    idx = torch.randint(0, 128, (2, 24))
    tgt = torch.randint(0, 128, (2, 24))

    compiled = torch.compile(m, fullgraph=True, dynamic=True)
    _, loss, _ = compiled(idx, targets=tgt)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert m.blocks[0].attn.axis_proj.weight.grad is not None

    # FP8 E4M3 quantization sanity on non-Abelian SO(3) rotated keys/values vs unit norm preservation
    if hasattr(torch, "float8_e4m3fn"):
        attn = m.blocks[0].attn.eval()
        with torch.no_grad():
            x = torch.randn(1, 64, 256)
            qkv = attn.qkv_compact(x).view(1, 64, 4, 184)
            g_clk, g_na, _ = attn._compute_clocks(x)
            clk = torch.cumsum(g_clk, dim=-1)
            gl = fast_cayley_quat_scan(attn._compute_omega_na(x, g_na))
            q, k, v = _graded_qkv_60_4_fwd_op(
                qkv, gl, clk, attn.get_lambdas_full(), attn.inv_freq, attn.n_vault, attn.n_abelian, attn.n_na_blocks, False
            )
            k_fp8 = k.to(torch.float8_e4m3fn).float()
            v_fp8 = v.to(torch.float8_e4m3fn).float()
            out_fp32 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out_fp8 = F.scaled_dot_product_attention(q, k_fp8, v_fp8, is_causal=True)
            cos = F.cosine_similarity(out_fp32.reshape(-1, 64), out_fp8.reshape(-1, 64), dim=-1).mean().item()
            assert cos > 0.99, f"Unexpectedly low FP8 KV cosine: {cos}"


if __name__ == "__main__":
    test_cayley_scan_exactness_and_coherent_radial_backward()
    test_graded_qkv_and_out_exact_autograd_and_pairwise_sdpa()
    test_custom_ops_opcheck_all()
    test_kv_cache_prefill_chunked_and_decode_parity()
    test_124m_param_parity_fp32_apply_fp16_guard_and_modes()
    test_modal_harness_integration_ckpt_freeze_probe_and_diagnostics()
    test_torch_compile_fullgraph_and_fp8_kv_sanity()
    print("ALL GRADED-124M TESTS PASSED!")
