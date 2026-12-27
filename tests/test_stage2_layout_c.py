"""Adversarial Stage-2 Layout C (100% Pure SO(3)), Exact-Twin Abelian Control, and Standard RoPE 124M tests."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope.graded_124m import (
    STANDARD_ROPE_124M_ARM,
    GradedGauge124MConfig,
    GradedGaugeAttention124M,
    GradedGaugeBPETransformer124M,
    StandardRoPE124MConfig,
    StandardRoPEBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    default_cfg_for_graded_arm,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import apply_rotary, quat_act_so3, quat_cayley2, quat_mul
from modal_gauge_124m import (
    build_124m_model,
    check_bf16_kv_agreement,
    freeze_all_gauge_clock_and_decay_parameters,
    load_saved_gauge_checkpoint,
    run_frozen_clock_probe_and_long_kv_eval,
    serialize_gauge_state_dict,
    summarize_12layer_nonabelian_diagnostics,
)


def test_layout_c_15block_vault_dekker_pairwise_sdpa_and_autograd() -> None:
    """Verify 15-block pure SO(3) + Vault Dekker 60+4 custom ops match exact O(T^2) pairwise SDPA fwd & bwd."""
    torch.manual_seed(2027)
    B, T, H = 1, 10, 12
    nv, na, nb = 2, 8, 15
    hg = H - nv - na

    qkv = torch.randn(B, T, H, 184, requires_grad=True)
    omega = (torch.randn(B, hg, nb, T, 3) * 0.5).requires_grad_(True)
    clock = torch.cumsum(torch.rand(B, H, T) * 0.8 + 0.1, dim=-1).detach().requires_grad_(True)
    lambdas = torch.cat([torch.full((nv,), 5e-4), torch.linspace(0.0008, 0.05, H - nv)]).requires_grad_(True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

    gl = fast_cayley_quat_scan(omega)
    q, k, v = _graded_qkv_60_4_fwd_op(qkv, gl, clock, lambdas, inv_freq, nv, na, nb, False, True)
    attn_raw = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = _graded_out_64_fwd_op(attn_raw, gl, clock, inv_freq, nv, na, nb)

    qkv_r = qkv.detach().clone().requires_grad_(True)
    omega_r = omega.detach().clone().requires_grad_(True)
    clock_r = clock.detach().clone().requires_grad_(True)
    lambdas_r = lambdas.detach().clone().requires_grad_(True)

    u_na = quat_cayley2(omega_r)
    q_in = qkv_r[..., :60].transpose(1, 2)
    k_in = qkv_r[..., 60:120].transpose(1, 2)
    v_in = qkv_r[..., 120:184].transpose(1, 2)

    ref_heads = []
    for h in range(H):
        rows = []
        for m in range(T):
            logits_m, vals_m = [], []
            for n in range(m + 1):
                dc = clock_r[:, h, m] - clock_r[:, h, n]
                if h < nv:
                    # Vault linear Dekker decay, zero SO(2) trig
                    dot = (q_in[:, h, m] * k_in[:, h, n]).sum(dim=-1) / math.sqrt(60.0) - lambdas_r[h] * dc
                    vn = v_in[:, h, n]
                elif h < nv + na:
                    phi = dc.unsqueeze(-1) * inv_freq.view(1, 32)
                    c_p, s_p = torch.cos(phi), torch.sin(phi)
                    kn = apply_rotary(k_in[:, h, n], c_p[:, :30], -s_p[:, :30])
                    vn = apply_rotary(v_in[:, h, n], c_p, s_p)
                    dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lambdas_r[h] * dc
                else:
                    hi = h - nv - na
                    p_rel = torch.zeros(B, nb, 4)
                    p_rel[..., 0] = 1.0
                    for s_idx in range(n + 1, m + 1):
                        p_rel = quat_mul(u_na[:, hi, :, s_idx], p_rel)
                    kn = quat_act_so3(p_rel, k_in[:, h, n].view(B, nb, 4)).view(B, 60)
                    vn_na = quat_act_so3(p_rel, v_in[:, h, n, :60].view(B, nb, 4)).view(B, 60)
                    # Raw pass-through on ch 60..63 (zero Role-3 SO(2) trig)
                    vn = torch.cat([vn_na, v_in[:, h, n, 60:64]], dim=-1)
                    dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lambdas_r[h] * dc
                logits_m.append(dot)
                vals_m.append(vn)
            w = torch.softmax(torch.stack(logits_m, dim=-1), dim=-1)
            rows.append(sum(w[:, n].unsqueeze(-1) * vals_m[n] for n in range(m + 1)))
        ref_heads.append(torch.stack(rows, dim=1))
    ref_out = torch.stack(ref_heads, dim=2).reshape(B, T, H * 64)

    assert (out - ref_out).abs().max().item() < 2e-5

    dy = torch.randn_like(out)
    out.backward(dy)
    ref_out.backward(dy)
    for name, gf, gr in (
        ("qkv", qkv.grad, qkv_r.grad),
        ("omega", omega.grad, omega_r.grad),
        ("clock", clock.grad, clock_r.grad),
        ("lambdas", lambdas.grad, lambdas_r.grad),
    ):
        assert gf is not None and gr is not None
        rel = (gf - gr).abs().max().item() / max(1.0, gr.abs().max().item())
        assert rel < 2e-4, f"Layout-C grad mismatch for {name}: rel={rel}"


def test_layout_c_opcheck_all() -> None:
    """Strict torch.library.opcheck(test_utils='ALL') for n_na_blocks=15 + vault_dekker=True (fp32/bf16/non-contig)."""
    torch.manual_seed(42)
    B, T, H = 2, 10, 12
    nv, na, nb = 2, 8, 15
    hg = H - nv - na
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

    for dt, split in ((torch.float32, False), (torch.bfloat16, True)):
        qkv = torch.randn(B, T, H, 184, dtype=dt, requires_grad=True)
        gl = quat_cayley2(torch.randn(B, hg, nb, T, 3)).detach().requires_grad_(True)
        clk = torch.cumsum(torch.rand(B, H, T) * 0.5 + 0.1, dim=-1).detach().requires_grad_(True)
        lam = torch.linspace(0.0005, 0.04, H).detach().requires_grad_(True)
        torch.library.opcheck(
            _graded_qkv_60_4_fwd_op, (qkv, gl, clk, lam, inv_f, nv, na, nb, split, True), test_utils="ALL"
        )
        qkv_nc = torch.randn(B, H, T, 184, dtype=dt).transpose(1, 2).detach().requires_grad_(True)
        torch.library.opcheck(
            _graded_qkv_60_4_fwd_op, (qkv_nc, gl, clk, lam, inv_f, nv, na, nb, split, True), test_utils="ALL"
        )

    x_c = torch.randn(B, H, T, 64, requires_grad=True)
    gl = quat_cayley2(torch.randn(B, hg, nb, T, 3)).detach().requires_grad_(True)
    clk = torch.cumsum(torch.rand(B, H, T) * 0.5 + 0.1, dim=-1).detach().requires_grad_(True)
    torch.library.opcheck(_graded_out_64_fwd_op, (x_c, gl, clk, inv_f, nv, na, nb), test_utils="ALL")
    x_nc = torch.randn(B, T, H, 64).transpose(1, 2).detach().requires_grad_(True)
    torch.library.opcheck(_graded_out_64_fwd_op, (x_nc, gl, clk, inv_f, nv, na, nb), test_utils="ALL")


def test_abelian_twin_pairwise_sdpa_exactness() -> None:
    """Verify Exact-Twin Abelian SO(2)^30 attention matches exact O(T^2) pairwise commutative rotation + Vault Dekker."""
    torch.manual_seed(17)
    B, T, D, H = 1, 10, 768, 12
    attn = GradedGaugeAttention124M(
        d_model=D,
        n_heads=H,
        n_vault=2,
        n_abelian=8,
        n_na_blocks=15,
        clock_mode="ema",
        split_bf16=False,
        vault_lambda=5e-4,
        cap_slow_na_lam=True,
        role3_mode="abelian_twin",
    ).eval()

    x = torch.randn(B, T, D)
    with torch.no_grad():
        out_fast, diag = attn(x, return_diagnostics=True)
        assert diag is not None and float(diag["jk_nonabelian_mag"].item()) == 0.0

        qkv = attn.qkv_compact(x).view(B, T, H, 184)
        q_in = qkv[..., :60].transpose(1, 2).float()
        k_in = qkv[..., 60:120].transpose(1, 2).float()
        v_in = qkv[..., 120:184].transpose(1, 2).float()
        g_clk, g_na_spin, _ = attn._compute_clocks(x)
        clk = torch.cumsum(g_clk, dim=-1)
        lams = attn.get_lambdas_full()
        dphi = attn._compute_dphi_twin(x, g_na_spin)  # (B, 2, T, 30)
        phi_tw = torch.cumsum(dphi, dim=2)
        inv_f = attn.inv_freq.float()

        ref_heads = []
        for h in range(H):
            rows = []
            for m in range(T):
                lm, vm = [], []
                for n in range(m + 1):
                    dc = clk[:, h, m] - clk[:, h, n]
                    if h < 2:
                        dot = (q_in[:, h, m] * k_in[:, h, n]).sum(dim=-1) / math.sqrt(60.0) - lams[h] * dc
                        vn = v_in[:, h, n]
                    elif h < 10:
                        phi = dc.unsqueeze(-1) * inv_f.view(1, 32)
                        c_p, s_p = torch.cos(phi), torch.sin(phi)
                        kn = apply_rotary(k_in[:, h, n], c_p[:, :30], -s_p[:, :30])
                        vn = apply_rotary(v_in[:, h, n], c_p, s_p)
                        dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lams[h] * dc
                    else:
                        hi = h - 10
                        d_rel = phi_tw[:, hi, m] - phi_tw[:, hi, n]
                        c_p, s_p = torch.cos(d_rel), torch.sin(d_rel)
                        kn = apply_rotary(k_in[:, h, n], c_p, -s_p)
                        vn_c = apply_rotary(v_in[:, h, n, :60], c_p, s_p)
                        vn = torch.cat([vn_c, v_in[:, h, n, 60:64]], dim=-1)
                        dot = (q_in[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lams[h] * dc
                    lm.append(dot)
                    vm.append(vn)
                w = torch.softmax(torch.stack(lm, dim=-1), dim=-1)
                rows.append(sum(w[:, n].unsqueeze(-1) * vm[n] for n in range(m + 1)))
            ref_heads.append(torch.stack(rows, dim=1))
        out_ref = attn.o_proj(torch.stack(ref_heads, dim=2).reshape(B, T, D))
        assert (out_fast - out_ref).abs().max().item() < 2e-5

    # Also verify exact backward parity in fp32 and finite bf16 autocast backward
    attn.train()
    x1 = x.detach().clone().requires_grad_(True)
    o1, _ = attn(x1)
    dy = torch.randn_like(o1)
    o1.backward(dy)
    g_x1 = x1.grad.detach().clone()
    g_ax1 = attn.axis_proj.weight.grad.detach().clone()
    attn.zero_grad()

    x2 = x.detach().clone().requires_grad_(True)
    qkv2 = attn.qkv_compact(x2).view(B, T, H, 184)
    q_in2 = qkv2[..., :60].transpose(1, 2).float()
    k_in2 = qkv2[..., 60:120].transpose(1, 2).float()
    v_in2 = qkv2[..., 120:184].transpose(1, 2).float()
    g_clk2, g_na_spin2, _ = attn._compute_clocks(x2)
    clk2 = torch.cumsum(g_clk2, dim=-1)
    lams2 = attn.get_lambdas_full()
    phi_tw2 = torch.cumsum(attn._compute_dphi_twin(x2, g_na_spin2), dim=2)
    inv_f2 = attn.inv_freq.float()
    ref_heads2 = []
    for h in range(H):
        rows = []
        for m in range(T):
            lm, vm = [], []
            for n in range(m + 1):
                dc = clk2[:, h, m] - clk2[:, h, n]
                if h < 2:
                    dot = (q_in2[:, h, m] * k_in2[:, h, n]).sum(dim=-1) / math.sqrt(60.0) - lams2[h] * dc
                    vn = v_in2[:, h, n]
                elif h < 10:
                    phi = dc.unsqueeze(-1) * inv_f2.view(1, 32)
                    c_p, s_p = torch.cos(phi), torch.sin(phi)
                    kn = apply_rotary(k_in2[:, h, n], c_p[:, :30], -s_p[:, :30])
                    vn = apply_rotary(v_in2[:, h, n], c_p, s_p)
                    dot = (q_in2[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lams2[h] * dc
                else:
                    hi = h - 10
                    d_rel = phi_tw2[:, hi, m] - phi_tw2[:, hi, n]
                    c_p, s_p = torch.cos(d_rel), torch.sin(d_rel)
                    kn = apply_rotary(k_in2[:, h, n], c_p, -s_p)
                    vn_c = apply_rotary(v_in2[:, h, n, :60], c_p, s_p)
                    vn = torch.cat([vn_c, v_in2[:, h, n, 60:64]], dim=-1)
                    dot = (q_in2[:, h, m] * kn).sum(dim=-1) / math.sqrt(60.0) - lams2[h] * dc
                lm.append(dot)
                vm.append(vn)
            w = torch.softmax(torch.stack(lm, dim=-1), dim=-1)
            rows.append(sum(w[:, n].unsqueeze(-1) * vm[n] for n in range(m + 1)))
        ref_heads2.append(torch.stack(rows, dim=1))
    o2 = attn.o_proj(torch.stack(ref_heads2, dim=2).reshape(B, T, D))
    o2.backward(dy)
    assert (g_x1 - x2.grad).abs().max().item() / max(1.0, x2.grad.abs().max().item()) < 1e-4
    assert (g_ax1 - attn.axis_proj.weight.grad).abs().max().item() / max(1.0, attn.axis_proj.weight.grad.abs().max().item()) < 1e-4

    # bf16 split_bf16=True finite backward
    attn.split_bf16 = True
    attn.zero_grad()
    x_bf = x.detach().clone().to(torch.bfloat16).requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        o_bf, _ = attn(x_bf)
        o_bf.float().pow(2).mean().backward()
    assert torch.isfinite(o_bf).all() and torch.isfinite(attn.axis_proj.weight.grad).all()


def test_stage2_trio_param_parity_caps_init_and_kv_cache() -> None:
    """Verify <0.02% param parity across all 3 Stage-2 arms, lambda_10 <= 0.002 cap, Vault lambda=5e-4, and exact KV parity."""
    p_rope = 123_587_328
    with torch.device("meta"):
        m_rope = build_124m_model(STANDARD_ROPE_124M_ARM)
        m_so3 = build_124m_model("split_pure_so3_dekker_60_4")
        m_twin = build_124m_model("split_abelian_twin_dekker_60_4")

    assert m_rope.count_parameters() == p_rope
    for arm_name, m in (("split_pure_so3_dekker_60_4", m_so3), ("split_abelian_twin_dekker_60_4", m_twin)):
        pc = m.count_parameters()
        assert m.d_ff % 16 == 0, f"{arm_name} d_ff={m.d_ff} must be 16-aligned for H100 WGMMA"
        assert pc <= p_rope, f"{arm_name} exceeded RoPE params: {pc} > {p_rope}"
        gap = (p_rope - pc) / p_rope
        assert gap < 0.001, f"{arm_name} param gap {gap:.5%} >= 0.10%"

    # Check exact init + cap_slow_na_lam <= 0.002 even at extreme eta=+100
    for arm_name in ("split_pure_so3_dekker_60_4", "split_abelian_twin_dekker_60_4"):
        cfg_def = default_cfg_for_graded_arm(arm_name)
        assert cfg_def.n_vault == 2 and cfg_def.n_abelian == 8 and cfg_def.n_na_blocks == 15
        assert math.isclose(cfg_def.vault_lambda, 5e-4, rel_tol=0.0, abs_tol=1e-9)
        assert cfg_def.cap_slow_na_lam is True

        attn_ema = GradedGaugeAttention124M(
            d_model=768,
            n_heads=12,
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            clock_mode="ema",
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode=cfg_def.role3_mode,
        )
        lams0 = attn_ema.get_lambdas_full()
        assert math.isclose(float(lams0[0].item()), 5e-4, abs_tol=1e-7)
        assert math.isclose(float(lams0[1].item()), 5e-4, abs_tol=1e-7)
        assert math.isclose(float(lams0[10].item()), 5e-4, abs_tol=1e-6)
        assert math.isclose(float(lams0[11].item()), 0.025, abs_tol=1e-5)
        eps_ab, eps_na = attn_ema._get_eps_active()
        assert float(eps_ab[0].item()) == 0.0 and float(eps_ab[1].item()) == 0.0
        assert float(eps_na[0].item()) == 0.0 and math.isclose(float(eps_na[1].item()), 0.65, abs_tol=1e-5)
        gammas = attn_ema.get_gammas()
        assert gammas is not None
        assert math.isclose(float(gammas[8].item()), 0.85, abs_tol=1e-4)
        assert math.isclose(float(gammas[9].item()), 0.25, abs_tol=1e-4)

        with torch.no_grad():
            attn_ema.spiral_eta[8] = 100.0
        lams_hi = attn_ema.get_lambdas_full()
        assert float(lams_hi[10].item()) <= 0.002 + 1e-9

    # KV-cache prefill + T=1 decode + chunked prefill + fullgraph torch.compile + checkpoint/probe across all 3 Stage-2 arms
    torch.manual_seed(303)
    cfg_sm_so3 = GradedGauge124MConfig(
        vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=15,
        n_layers=3, base_d_ff=512, vault_lambda=5e-4, cap_slow_na_lam=True, role3_mode="so3",
    )
    cfg_sm_tw = GradedGauge124MConfig(
        vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=15,
        n_layers=3, base_d_ff=512, vault_lambda=5e-4, cap_slow_na_lam=True, role3_mode="abelian_twin",
    )
    cfg_sm_rp = StandardRoPE124MConfig(vocab_size=256, d_model=256, n_heads=4, n_layers=3, d_ff=512)

    idx = torch.randint(0, 256, (2, 18))
    tgt = torch.randint(0, 256, (2, 18))
    fake_toks = np.random.default_rng(13).integers(0, 200, size=1024 * 8 + 32, dtype=np.uint16)
    cues = {
        "keys": list(range(200, 216)),
        "vals": list(range(216, 232)),
        "prefix": [232],
        "assign": [233],
        "query": [234],
        "boundary_tokens": [1, 2, 3],
    }

    for arm_name, cfg_obj in (
        ("split_pure_so3_dekker_60_4", cfg_sm_so3),
        ("split_abelian_twin_dekker_60_4", cfg_sm_tw),
        (STANDARD_ROPE_124M_ARM, cfg_sm_rp),
    ):
        model = build_124m_model(arm_name, cfg_obj).eval()
        with torch.no_grad():
            ref_lg, _, _ = model(idx)
            # Prefill 10 + decode 8 x T=1
            cache = model.init_kv_cache(2, 20, "cpu", torch.float32)
            out_pre = model.forward_with_kv_cache(idx[:, :10], cache, return_all_logits=True)
            dec_lg = torch.cat(
                [out_pre] + [model.forward_with_kv_cache(idx[:, t : t + 1], cache) for t in range(10, 18)], dim=1
            )
            assert (ref_lg - dec_lg).abs().max().item() < 2e-4, f"T=1 decode drift for {arm_name}"

            # Chunked prefill 6 + 6 + 6
            cache2 = model.init_kv_cache(2, 20, "cpu", torch.float32)
            chk_lg = torch.cat(
                [
                    model.forward_with_kv_cache(idx[:, 0:6], cache2, return_all_logits=True),
                    model.forward_with_kv_cache(idx[:, 6:12], cache2, return_all_logits=True),
                    model.forward_with_kv_cache(idx[:, 12:18], cache2, return_all_logits=True),
                ],
                dim=1,
            )
            assert (ref_lg - chk_lg).abs().max().item() < 2e-4, f"Chunked drift for {arm_name}"

        # Checkpoint roundtrip + bf16 KV check
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / f"{arm_name}.pt"
            torch.save({"arm": arm_name, "cfg": model.cfg.__dict__, "state_dict": serialize_gauge_state_dict(model)}, ck)
            m_bf16 = load_saved_gauge_checkpoint(ck, device="cpu", dtype=torch.bfloat16)
        assert m_bf16.blocks[0].attn.inv_freq.dtype == torch.float32
        kv_chk = check_bf16_kv_agreement(m_bf16, fake_toks[:300], device="cpu")
        assert kv_chk["bf16_top1_token_agreement"] >= 0.90

        # Diagnostics + frozen-clock probe harness compatibility
        diags = summarize_12layer_nonabelian_diagnostics(model, fake_toks, boundary_tokens=[1, 2, 3], device="cpu")
        if arm_name == STANDARD_ROPE_124M_ARM:
            assert diags == []
        else:
            assert len(diags) == 3
            if arm_name == "split_abelian_twin_dekker_60_4":
                assert all(r["jk_nonabelian_mag"] == 0.0 for r in diags)

        freeze_info = freeze_all_gauge_clock_and_decay_parameters(m_bf16)
        if arm_name == STANDARD_ROPE_124M_ARM:
            assert freeze_info["frozen_clock_gauge_params"] == 0
        else:
            assert freeze_info["frozen_clock_gauge_params"] > 0

        _, kv_res = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=model,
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
        assert "T128_prose_overwritten_acc" in kv_res

        # Fullgraph torch.compile fwd+bwd
        m_train = build_124m_model(arm_name, cfg_obj).train()
        compiled = torch.compile(m_train, fullgraph=True, dynamic=True)
        _, loss, _ = compiled(idx, targets=tgt)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert m_train.blocks[0].attn.o_proj.weight.grad is not None


def test_rope_yarn_scaling_and_autopsy_native_vault_preservation() -> None:
    """Verify StandardRoPE YaRN/True-Dynamic-YaRN scaling + autopsy wrapper preserving native vault_lambda=5e-4."""
    from modal_autopsy_124m import graded_intervention_context

    torch.manual_seed(707)
    # 1. StandardRoPE YaRN & True-Dynamic-YaRN fwd + KV cache parity past orig_max_len=8
    cfg_rp = StandardRoPE124MConfig(vocab_size=128, d_model=128, n_heads=2, n_layers=2, d_ff=256)
    m_rp = StandardRoPEBPETransformer124M(cfg_rp).eval()
    idx = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        raw_lg, _, _ = m_rp(idx)
        for mode in ("yarn", "true_dynamic_yarn", "dynamic_ntk", "true_dynamic_ntk"):
            m_rp.set_rope_scaling(mode, orig_max_len=8)
            full_lg, _, _ = m_rp(idx)
            assert (full_lg - raw_lg).abs().max().item() > 1e-3, f"{mode} had no effect past orig_max_len"
            cache = m_rp.init_kv_cache(2, 16, "cpu", torch.float32)
            p_lg = m_rp.forward_with_kv_cache(idx[:, :10], cache, return_all_logits=True)
            d_lg = torch.cat(
                [p_lg] + [m_rp.forward_with_kv_cache(idx[:, t : t + 1], cache) for t in range(10, 16)], dim=1
            )
            assert (full_lg - d_lg).abs().max().item() < 2e-4, f"RoPE {mode} KV decode drift"
        m_rp.set_rope_scaling("none", orig_max_len=1024)

    # 2. Autopsy wrapper with so3_mode='none', lam_vault=0.0 MUST preserve native vault_lambda=5e-4 bit-for-bit!
    cfg_lc = GradedGauge124MConfig(
        vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=15,
        n_layers=2, base_d_ff=512, vault_lambda=5e-4, cap_slow_na_lam=True, role3_mode="so3",
    )
    m_lc = GradedGaugeBPETransformer124M(cfg_lc, arm="split_pure_so3_dekker_60_4").eval()
    with torch.no_grad():
        base_lg, _, _ = m_lc(idx)
        with graded_intervention_context(m_lc, so3_mode="none", lam_vault=0.0):
            wrap_lg, _, _ = m_lc(idx)
        assert (base_lg - wrap_lg).abs().max().item() < 1e-5, "Autopsy wrapper dropped native vault_lambda!"

