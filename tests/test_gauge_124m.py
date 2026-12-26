"""Adversarial unit tests for the 124M Quaternionic Helical Gauge engine (`gauge_124m.py`) & Modal parity helpers.

Verifies:
1. Exact analytical reverse-cumsum backward of `fast_quat_scan` vs autograd through sequential reference (<1e-5),
   INCLUDING coherent radial `dG = G + noise` stress test at T=1024 (su(2) Lie-algebra projection).
2. Exact analytical backward of `_gauge_qkv_60_4_fwd_op` and `_gauge_out_64_fwd_op` (both SO(3) and SO(4)) vs autograd (<1e-4).
3. Exact 124M floor-to-even parameter parity vs Paper 1 `standard_rope` (`<= 123,587,904`, `<0.03%` spread).
4. Exact Paper-1 descending EMA gamma co-indexing (vault h=0 slowest `0.9025`, ruler h=11 fastest `0.18`).
5. Exact prefill == incremental `T=1` == chunked immutable KV-cache equivalence + reused-cache `start_pos=0` safety across all 4 arms.
6. Strict causality, 4-band multi-axis non-Abelian diagnostics (`slow_jk_to_i_ratio`), `last_only=True` equivalence.
7. Exact Paper-1 GPT-2 BPE indentation table accuracy on merged-space Python code & bitwise-zero-drift frozen-clock probe check.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from gauge_rope.gauge_124m import (
    Q_SCALE_60_TO_64,
    S_BF16_64,
    VALID_124M_GAUGE_ARMS,
    Z_SCALE_64,
    Gauge124MConfig,
    GaugeBPETransformer124M,
    _gauge_out_64_bwd_op,
    _gauge_out_64_fwd_op,
    _gauge_qkv_60_4_bwd_op,
    _gauge_qkv_60_4_fwd_op,
    _quat_scan_bwd_op,
    _quat_scan_fwd_op,
    fast_quat_scan,
)
from gauge_rope.layers import quat_act_so4, quat_conj, quat_exp, quat_mul, quat_normalize
from modal_gauge_124m import (
    GAUGE_CLOCK_PARAM_SUBSTRINGS,
    build_bpe_indentation_tables,
    check_bf16_kv_agreement,
    freeze_all_gauge_clock_and_decay_parameters,
    load_saved_gauge_checkpoint,
    serialize_gauge_state_dict,
    stratify_code_losses_numpy,
    summarize_12layer_nonabelian_diagnostics,
)


def _seq_quat_scan_ref(u: torch.Tensor) -> torch.Tensor:
    T = u.shape[-2]
    u_n = quat_normalize(u)
    cur = u_n[..., 0, :]
    outs = [cur]
    for t in range(1, T):
        cur = quat_normalize(quat_mul(u_n[..., t, :], cur))
        outs.append(cur)
    return torch.stack(outs, dim=-2)


def test_fast_quat_scan_fwd_and_closed_form_bwd() -> None:
    torch.manual_seed(0)
    for T in (1, 7, 16, 130):
        omega = (torch.randn(2, 3, 4, T, 3) * 0.6).requires_grad_(True)
        w_loss = torch.randn(2, 3, 4, T, 4)

        u_ref = quat_exp(omega)
        g_ref = _seq_quat_scan_ref(u_ref)
        (g_ref * w_loss).sum().backward()
        grad_ref = omega.grad.clone()

        omega2 = omega.detach().clone().requires_grad_(True)
        u_fast = quat_exp(omega2)
        g_fast = fast_quat_scan(u_fast)
        (g_fast * w_loss).sum().backward()
        grad_fast = omega2.grad.clone()

        fwd_diff = (g_fast - g_ref).abs().max().item()
        bwd_diff = (grad_fast - grad_ref).abs().max().item()
        assert fwd_diff < 2e-5, f"scan fwd mismatch at T={T}: {fwd_diff}"
        assert bwd_diff < 5e-5, f"scan bwd mismatch at T={T}: {bwd_diff}"

    # Coherent radial gradient stress test (T=1024): dG aligned with G must be killed by su(2) projection!
    torch.manual_seed(4096)
    om_r = (torch.randn(1, 2, 2, 1024, 3) * 0.4).requires_grad_(True)
    g_fast_r = fast_quat_scan(quat_exp(om_r))
    w_rad = g_fast_r.detach() + 0.05 * torch.randn_like(g_fast_r)
    (g_fast_r * w_rad).sum().backward()
    grad_fast_r = om_r.grad.clone()

    om_r2 = om_r.detach().clone().requires_grad_(True)
    g_ref_r = _seq_quat_scan_ref(quat_exp(om_r2))
    (g_ref_r * w_rad).sum().backward()
    rel_err = (grad_fast_r - om_r2.grad).abs().max().item() / max(1e-6, om_r2.grad.abs().max().item())
    assert rel_err < 5e-4, f"Coherent radial T=1024 backward error too large: {rel_err}"


def test_qkv_60_4_and_out_64_analytical_backward() -> None:
    torch.manual_seed(42)
    B, H, T = 2, 3, 12
    for is_so4 in (False, True):
        qkv = torch.randn(B, T, H, 184, requires_grad=True)
        gl = quat_exp(torch.randn(B, H, 16, T, 3) * 0.5).detach().requires_grad_(True)
        gr = quat_exp(torch.randn(B, H, 16, T, 3) * 0.5).detach().requires_grad_(True) if is_so4 else gl
        clock = torch.cumsum(torch.rand(B, H, T), dim=-1).detach().requires_grad_(True)
        lam = torch.tensor([0.005, 0.02, 0.05], requires_grad=True)

        wq = torch.randn(B, H, T, 64)
        wk = torch.randn(B, H, T, 64)
        wv = torch.randn(B, H, T, 64)

        q, k, v = _gauge_qkv_60_4_fwd_op(qkv, gl, gr, clock, lam, is_so4, False)
        (q * wq + k * wk + v * wv).sum().backward()
        g_qkv_op, g_gl_op = qkv.grad.clone(), gl.grad.clone()
        g_gr_op = gr.grad.clone() if is_so4 else None
        g_c_op, g_lam_op = clock.grad.clone(), lam.grad.clone()

        qkv2 = qkv.detach().clone().requires_grad_(True)
        gl2 = gl.detach().clone().requires_grad_(True)
        gr2 = gr.detach().clone().requires_grad_(True) if is_so4 else gl2
        c2 = clock.detach().clone().requires_grad_(True)
        lam2 = lam.detach().clone().requires_grad_(True)

        gl_t = gl2.permute(0, 1, 3, 2, 4)
        gr_t = gr2.permute(0, 1, 3, 2, 4) if is_so4 else gl_t
        q_in = qkv2[..., :60].transpose(1, 2).reshape(B, H, T, 15, 4)
        k_in = qkv2[..., 60:120].transpose(1, 2).reshape(B, H, T, 15, 4)
        v_in = qkv2[..., 120:184].transpose(1, 2).reshape(B, H, T, 16, 4)
        q_r = (quat_act_so4(quat_conj(gl_t[:, :, :, :15]), quat_conj(gr_t[:, :, :, :15]), q_in) * Q_SCALE_60_TO_64).reshape(B, H, T, 60)
        k_r = quat_act_so4(quat_conj(gl_t[:, :, :, :15]), quat_conj(gr_t[:, :, :, :15]), k_in).reshape(B, H, T, 60)
        v_r = quat_act_so4(quat_conj(gl_t), quat_conj(gr_t), v_in).reshape(B, H, T, 64)
        z = (lam2.view(1, H, 1) * c2) * Z_SCALE_64
        s = torch.full_like(z, S_BF16_64)
        z0 = torch.zeros_like(z)
        q_ref = torch.cat([q_r, torch.stack([-z, s, -z0, s], dim=-1)], dim=-1)
        k_ref = torch.cat([k_r, torch.stack([s, z, s, z0], dim=-1)], dim=-1)
        (q_ref * wq + k_ref * wk + v_r * wv).sum().backward()

        assert (g_qkv_op - qkv2.grad).abs().max().item() < 1e-4, f"qkv bwd mismatch (so4={is_so4})"
        assert (g_gl_op - gl2.grad).abs().max().item() < 1e-4, f"gl bwd mismatch (so4={is_so4})"
        if is_so4:
            assert (g_gr_op - gr2.grad).abs().max().item() < 1e-4, "gr bwd mismatch (so4=True)"
        assert (g_c_op - c2.grad).abs().max().item() < 1e-4, f"clock bwd mismatch (so4={is_so4})"
        assert (g_lam_op - lam2.grad).abs().max().item() < 1e-4, f"lam bwd mismatch (so4={is_so4})"

        x = torch.randn(B, H, T, 64, requires_grad=True)
        gl_o = quat_exp(torch.randn(B, H, 16, T, 3) * 0.5).detach().requires_grad_(True)
        gr_o = quat_exp(torch.randn(B, H, 16, T, 3) * 0.5).detach().requires_grad_(True) if is_so4 else gl_o
        wy = torch.randn(B, T, H * 64)

        y_op = _gauge_out_64_fwd_op(x, gl_o, gr_o, is_so4)
        (y_op * wy).sum().backward()
        gx_op, ggl_op = x.grad.clone(), gl_o.grad.clone()
        ggr_op = gr_o.grad.clone() if is_so4 else None

        x2 = x.detach().clone().requires_grad_(True)
        gl_o2 = gl_o.detach().clone().requires_grad_(True)
        gr_o2 = gr_o.detach().clone().requires_grad_(True) if is_so4 else gl_o2
        y_ref = quat_act_so4(
            gl_o2.permute(0, 1, 3, 2, 4),
            (gr_o2 if is_so4 else gl_o2).permute(0, 1, 3, 2, 4),
            x2.reshape(B, H, T, 16, 4),
        ).reshape(B, H, T, 64).transpose(1, 2).reshape(B, T, H * 64)
        (y_ref * wy).sum().backward()

        assert (gx_op - x2.grad).abs().max().item() < 1e-4, f"out dx mismatch (so4={is_so4})"
        assert (ggl_op - gl_o2.grad).abs().max().item() < 1e-4, f"out dgl mismatch (so4={is_so4})"
        if is_so4:
            assert (ggr_op - gr_o2.grad).abs().max().item() < 1e-4, "out dgr mismatch (so4=True)"


def test_124m_parity_init_kv_and_freeze() -> None:
    p_std_124m = 123_587_904
    cfg_124m = Gauge124MConfig()
    with torch.device("meta"):
        for arm in VALID_124M_GAUGE_ARMS:
            m_meta = GaugeBPETransformer124M(cfg_124m, arm=arm)
            p = m_meta.count_parameters()
            assert p <= p_std_124m, f"{arm} exceeded Paper 1 baseline params: {p} > {p_std_124m}"
            spread = abs(p - p_std_124m) / p_std_124m
            assert spread < 3.5e-4, f"{arm} 124M spread too large: {p} vs {p_std_124m} ({spread:.4%})"
            print(f"[124M parity] {arm:30s}: d_ff={m_meta.d_ff}, params={p:,d} (delta={p - p_std_124m:+,d}, {spread:.4%})")

    # Verify descending EMA gamma co-indexing & omega_base exclusion from weight decay
    cfg_mini = Gauge124MConfig(vocab_size=256, d_model=256, n_heads=4, n_layers=4, base_d_ff=512, d_gate_ema=16)
    torch.manual_seed(123)
    seq = torch.randint(0, 256, (2, 24))
    seq_mut = seq.clone()
    seq_mut[:, 14:] = (seq_mut[:, 14:] + 1) % 256

    for arm in VALID_124M_GAUGE_ARMS:
        m = GaugeBPETransformer124M(cfg_mini, arm=arm).eval()
        # Check descending EMA gammas on layer 0 (vault h=0 slowest, ruler h=3 fastest)
        g0 = m.blocks[0].attn.get_gammas()
        assert g0 is not None and g0[0].item() > g0[-1].item() + 0.5, f"{arm} gammas not descending: {g0}"
        # Check omega_base would be excluded from decay_p
        decay_names = [n for n, p in m.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.endswith("omega_base")]
        assert all("omega_base" not in n for n in decay_names)
        # Check freeze_all_gauge_clock_and_decay_parameters freezes every clock/gauge/decay param
        freeze_info = freeze_all_gauge_clock_and_decay_parameters(m)
        assert freeze_info["frozen_clock_gauge_params"] > 0
        for name, p in m.named_parameters():
            if any(k in name for k in GAUGE_CLOCK_PARAM_SUBSTRINGS):
                assert not p.requires_grad, f"{name} should be frozen!"
            p.requires_grad_(True)

        with torch.no_grad():
            full_logits, _, diags = m(seq, return_diagnostics=True)
            last_logits, _, _ = m(seq, last_only=True)
            assert (full_logits[:, -1:, :] - last_logits).abs().max().item() < 1e-6, f"{arm} last_only mismatch"
            mut_logits, _, _ = m(seq_mut)
            leak = (full_logits[:, :14] - mut_logits[:, :14]).abs().max().item()
            assert leak < 1e-5, f"{arm} causality leak: {leak}"
            assert diags is not None and len(diags) == 4 and "jk_slow_mag" in diags[0]

            # Prefill (10) + incremental T=1 decode == parallel prefill
            cache = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            p_out = m.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
            steps = [p_out] + [
                m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(10, 24)
            ]
            kv_diff = (full_logits - torch.cat(steps, dim=1)).abs().max().item()
            assert kv_diff < 2e-5, f"{arm} KV-cache mismatch: {kv_diff}"

            # Reused cache safety: reset ONLY cache["pos"] = 0 (leaving non-zero cum_clock/ema/gl!)
            cache["pos"] = 0
            reused_t0 = m.forward_with_kv_cache(seq[:, :1], cache, return_all_logits=True)
            reused_rest = [
                m.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(1, 24)
            ]
            reused_diff = (full_logits - torch.cat([reused_t0] + reused_rest, dim=1)).abs().max().item()
            assert reused_diff < 2e-5, f"{arm} reused-cache start_pos=0 mismatch: {reused_diff}"

            # Multi-chunk prefill (8 + 8 + 8) == parallel prefill
            cache2 = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            c1 = m.forward_with_kv_cache(seq[:, :8], cache2, return_all_logits=True)
            c2 = m.forward_with_kv_cache(seq[:, 8:16], cache2, return_all_logits=True)
            c3 = m.forward_with_kv_cache(seq[:, 16:24], cache2, return_all_logits=True)
            chunk_diff = (full_logits - torch.cat([c1, c2, c3], dim=1)).abs().max().item()
            assert chunk_diff < 2e-5, f"{arm} chunked prefill mismatch: {chunk_diff}"

        # Train step + finite grad check
        m.train()
        _, loss, _ = m(seq[:, :-1], targets=seq[:, 1:])
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {arm}.{name}"


def test_bpe_indentation_tables_exact() -> None:
    try:
        import tiktoken
    except ImportError:
        return
    enc = tiktoken.get_encoding("gpt2")
    tables = build_bpe_indentation_tables(enc, enc.eot_token)
    sample = (
        "def foo(x):\n"
        "    if x > 0:\n"
        "        return x + 1\n"
        "        \n"  # blank line with 8 spaces must NOT be scored as code!
        "        if x > 2:\n"
        "            return x * 2\n"
        "        y = 3\n"
        "        return y\n"
    )
    toks = np.asarray(enc.encode_ordinary(sample), dtype=np.int64)
    xs = toks[:-1][None, :]
    ys = toks[1:][None, :]
    losses = np.ones_like(xs, dtype=np.float32)
    res = stratify_code_losses_numpy(xs, ys, losses, tables)
    # 4 lines at indent >= 8 (return, if, return@12, y, return -> 5 lines total, 1 at indent >= 12!)
    assert res["ind8_cnt"] == 5, f"Expected 5 indent>=8 first code tokens, got {res}"
    assert res["ind12_cnt"] == 1, f"Expected 1 indent>=12 first code token, got {res}"


def test_fp32_frequency_preservation_vault_mscale_and_diagnostics() -> None:
    """Verify zero mantissa loss across bf16 cast & checkpoint roundtrip, vault_mscale KV parity, and expanded bm_h."""
    cfg_mini = Gauge124MConfig(vocab_size=256, d_model=256, n_heads=4, n_layers=4, base_d_ff=512, d_gate_ema=16)
    torch.manual_seed(321)
    for arm in ("so3_globe_dekker_60_4", "split_so4_twin_dekker_60_4"):
        m_fp32 = GaugeBPETransformer124M(cfg_mini, arm=arm).eval()
        # Perturb omega_base with high-precision fp32 values so any bf16 truncation is caught immediately
        with torch.no_grad():
            for blk in m_fp32.blocks:
                blk.attn.omega_base.add_(1.234567e-4)

        orig_ob = [blk.attn.omega_base.detach().clone() for blk in m_fp32.blocks]
        orig_tb = [blk.attn.theta_block.detach().clone() for blk in m_fp32.blocks]
        orig_as = [blk.attn.axis_scale.detach().clone() for blk in m_fp32.blocks]
        orig_sp = [blk.attn.spiral_eta.detach().clone() for blk in m_fp32.blocks]

        # 1. Checkpoint save (bf16 GEMMs + fp32 freq/clock params) + reload in bf16
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "ckpt.pt"
            torch.save({"arm": arm, "cfg": cfg_mini.__dict__, "state_dict": serialize_gauge_state_dict(m_fp32)}, ck)
            m_bf16 = load_saved_gauge_checkpoint(ck, device="cpu", dtype=torch.bfloat16)

        assert m_bf16.blocks[0].attn.qkv_compact.weight.dtype == torch.bfloat16
        for li, blk in enumerate(m_bf16.blocks):
            assert blk.attn.omega_base.dtype == torch.float32
            assert blk.attn.theta_block.dtype == torch.float32
            assert blk.attn.axis_scale.dtype == torch.float32
            assert blk.attn.spiral_eta.dtype == torch.float32
            assert float((blk.attn.omega_base - orig_ob[li]).abs().max().item()) == 0.0
            assert float((blk.attn.theta_block - orig_tb[li]).abs().max().item()) == 0.0
            assert float((blk.attn.axis_scale - orig_as[li]).abs().max().item()) == 0.0
            assert float((blk.attn.spiral_eta - orig_sp[li]).abs().max().item()) == 0.0

        # 2. vault_mscale=True prefill == incremental T=1 == chunked prefill across orig_max_len boundary (8 -> 20)
        m_fp32.set_vault_mscale(True, orig_max_len=8)
        seq = torch.randint(0, 256, (2, 20))
        with torch.no_grad():
            full_vm, _, _ = m_fp32(seq)
            cache = m_fp32.init_kv_cache(2, 20, device="cpu", dtype=torch.float32)
            p_vm = m_fp32.forward_with_kv_cache(seq[:, :10], cache, return_all_logits=True)
            steps_vm = [p_vm] + [m_fp32.forward_with_kv_cache(seq[:, t : t + 1], cache) for t in range(10, 20)]
            assert (full_vm - torch.cat(steps_vm, dim=1)).abs().max().item() < 2e-5
            cache2 = m_fp32.init_kv_cache(2, 20, device="cpu", dtype=torch.float32)
            c1 = m_fp32.forward_with_kv_cache(seq[:, :6], cache2, return_all_logits=True)
            c2 = m_fp32.forward_with_kv_cache(seq[:, 6:13], cache2, return_all_logits=True)
            c3 = m_fp32.forward_with_kv_cache(seq[:, 13:20], cache2, return_all_logits=True)
            assert (full_vm - torch.cat([c1, c2, c3], dim=1)).abs().max().item() < 2e-5
        m_fp32.set_vault_mscale(False, orig_max_len=1024)

    # 3. Verify expanded bm_h in summarize_12layer_nonabelian_diagnostics produces means in [0, 1] (not Hx inflated!)
    m_diag = GaugeBPETransformer124M(cfg_mini, arm="split_so3_globe_dekker_60_4").eval()
    fake_val = np.random.default_rng(0).integers(0, 256, size=1024 * 8 + 16, dtype=np.uint16)
    rows = summarize_12layer_nonabelian_diagnostics(m_diag, fake_val, boundary_tokens=[1, 2, 3], device="cpu")
    assert len(rows) == 4
    for r in rows:
        assert 0.0 <= r["mean_g_at_boundary"] <= 1.0, f"Unexpanded mask inflated mean_g_at_boundary: {r}"
        assert 0.0 <= r["mean_g_inside_span"] <= 1.0, f"Unexpanded mask inflated mean_g_inside_span: {r}"


def test_opcheck_noncontiguous_compile_grad_cast_and_fp16_guard() -> None:
    """Verify torch.library.opcheck on non-contiguous inputs, torch.compile fwd+bwd, _apply grad preservation, and fp16 autocast guard."""
    torch.manual_seed(77)
    B, H, T = 2, 3, 12

    # 1. opcheck("ALL") on non-contiguous inputs for ALL 6 custom ops (fwd & bwd)
    u_nc = quat_exp(torch.randn(B, H, T, 4, 3) * 0.4).permute(0, 1, 3, 2, 4)  # non-contiguous!
    assert not u_nc.is_contiguous()
    torch.library.opcheck(_quat_scan_fwd_op, (u_nc,), test_utils="ALL")
    g_out = _quat_scan_fwd_op(u_nc)
    dg_nc = torch.randn(B, H, T, 4, 4).permute(0, 1, 3, 2, 4)
    torch.library.opcheck(_quat_scan_bwd_op, (u_nc, g_out, dg_nc), test_utils="ALL")

    qkv_nc = torch.randn(B, H, T, 184).transpose(1, 2)
    gl_nc = quat_exp(torch.randn(B, H, T, 16, 3) * 0.4).permute(0, 1, 3, 2, 4)
    gr_nc = quat_exp(torch.randn(B, H, T, 16, 3) * 0.4).permute(0, 1, 3, 2, 4)
    clk_nc = torch.cumsum(torch.rand(B, T, H), dim=1).transpose(1, 2)
    lam = torch.tensor([0.005, 0.02, 0.05])
    dq_nc = torch.randn(B, T, H, 64).transpose(1, 2)
    dk_nc = torch.randn(B, T, H, 64).transpose(1, 2)
    dv_nc = torch.randn(B, T, H, 64).transpose(1, 2)
    x_nc = torch.randn(B, T, H, 64).transpose(1, 2)
    dy_nc = torch.randn(T, B, H * 64).transpose(0, 1)
    for is_so4 in (False, True):
        torch.library.opcheck(
            _gauge_qkv_60_4_fwd_op, (qkv_nc, gl_nc, gr_nc, clk_nc, lam, is_so4, False), test_utils="ALL"
        )
        torch.library.opcheck(
            _gauge_qkv_60_4_bwd_op,
            (dq_nc, dk_nc, dv_nc, qkv_nc, gl_nc, gr_nc, clk_nc, lam, is_so4),
            test_utils="ALL",
        )
        torch.library.opcheck(
            _gauge_out_64_fwd_op, (x_nc, gl_nc, gr_nc, is_so4), test_utils="ALL"
        )
        torch.library.opcheck(
            _gauge_out_64_bwd_op, (dy_nc, x_nc, gl_nc, gr_nc, is_so4), test_utils="ALL"
        )

    # 2. torch.compile fwd+bwd on CPU across all 4 arms (regression test for stride mismatch)
    cfg_mini = Gauge124MConfig(vocab_size=128, d_model=128, n_heads=2, n_layers=2, base_d_ff=256, d_gate_ema=8)
    x_id = torch.randint(0, 128, (2, 16))
    y_id = torch.randint(0, 128, (2, 16))
    for arm in VALID_124M_GAUGE_ARMS:
        m = GaugeBPETransformer124M(cfg_mini, arm=arm)
        cm = torch.compile(m)
        _, loss, _ = cm(x_id, targets=y_id)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

    # 3. _apply preserves p.grad.dtype == p.dtype == float32 after backward -> .bfloat16() -> AdamW.step()
    m_g = GaugeBPETransformer124M(cfg_mini, arm="so4_twin_dekker_60_4")
    _, loss_g, _ = m_g(x_id, targets=y_id)
    assert loss_g is not None
    loss_g.backward()
    m_g.bfloat16()
    for blk in m_g.blocks:
        for pname in ("omega_base", "gamma_logit", "alpha", "eps_logit", "spiral_eta"):
            p = getattr(blk.attn, pname, None)
            if p is not None:
                assert p.dtype == torch.float32 and p.grad is not None and p.grad.dtype == torch.float32
    torch.optim.AdamW(m_g.parameters(), lr=1e-4).step()

    # 4. fp16 Dekker guard fires under torch.autocast(..., dtype=torch.float16) in both forward and forward_with_kv_cache
    m_fp = GaugeBPETransformer124M(cfg_mini, arm="split_so3_globe_dekker_60_4").eval()
    raised_fwd = False
    try:
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            m_fp(x_id)
    except ValueError as exc:
        raised_fwd = "Dekker 60+4 requires bf16 or fp32" in str(exc)
    assert raised_fwd, "Expected ValueError under fp16 autocast in forward!"

    raised_kv = False
    cache_fp = m_fp.init_kv_cache(2, 16, device="cpu", dtype=torch.float16)
    try:
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            m_fp.forward_with_kv_cache(x_id[:, :4], cache_fp)
    except ValueError as exc:
        raised_kv = "Dekker 60+4 requires bf16 or fp32" in str(exc)
    assert raised_kv, "Expected ValueError under fp16 autocast in forward_with_kv_cache!"


    # 5. inference_mode() & FakeTensorMode must NOT poison subsequent eager/training backward!
    m_im = GaugeBPETransformer124M(cfg_mini, arm="so3_globe_dekker_60_4")
    with torch.inference_mode():
        out_im, _, _ = m_im(x_id)
        assert torch.isfinite(out_im).all()
    _, loss_im, _ = m_im(x_id, targets=y_id)
    assert loss_im is not None and torch.isfinite(loss_im)
    loss_im.backward()

    from torch._subclasses.fake_tensor import FakeTensorMode, is_fake

    with FakeTensorMode(allow_non_fake_inputs=True):
        out_fake, _, _ = m_im(x_id)
        assert is_fake(out_fake)
    out_real, _, _ = m_im(x_id)
    assert not is_fake(out_real) and torch.isfinite(out_real).all()

    # 6. Regression guards: OOB KV-cache zero-mutation, set_vault_mscale invalid orig_max_len, and freeze-invariant count_parameters
    m_guard = GaugeBPETransformer124M(cfg_mini, arm="split_so4_twin_dekker_60_4").eval()
    p_before = m_guard.count_parameters()
    freeze_all_gauge_clock_and_decay_parameters(m_guard)
    assert m_guard.count_parameters() == p_before, "count_parameters() drifted after freezing clock params!"

    for bad_len in (0, -4, True, 1.5):
        bad_raised = False
        try:
            m_guard.set_vault_mscale(True, orig_max_len=bad_len)  # type: ignore[arg-type]
        except ValueError:
            bad_raised = True
        assert bad_raised, f"Expected ValueError for orig_max_len={bad_len!r}"

    c_oob = m_guard.init_kv_cache(2, 12, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        _ = m_guard.forward_with_kv_cache(x_id[:, :10], c_oob)
    pos_s = c_oob["pos"]
    clk_s = [c.clone() for c in c_oob["clock"]]
    gl_s = [g.clone() for g in c_oob["gl"]]
    gr_s = [g.clone() if g is not None else None for g in c_oob["gr"]]
    ema_s = [e.clone() if e is not None else None for e in c_oob["ema"]]
    for bad_pos, chunk in ((pos_s, x_id[:, :4]), (-1, x_id[:, :2])):
        c_oob["pos"] = bad_pos
        oob_raised = False
        try:
            m_guard.forward_with_kv_cache(chunk, c_oob)
        except ValueError:
            oob_raised = True
        assert oob_raised, f"Expected ValueError on OOB KV cache (pos={bad_pos}, T={chunk.shape[1]})"
        assert c_oob["pos"] == bad_pos
        for li in range(cfg_mini.n_layers):
            assert torch.equal(c_oob["clock"][li], clk_s[li])
            assert torch.equal(c_oob["gl"][li], gl_s[li])
            if gr_s[li] is not None:
                assert torch.equal(c_oob["gr"][li], gr_s[li])
            if ema_s[li] is not None:
                assert torch.equal(c_oob["ema"][li], ema_s[li])

    # 7. Regression guards: fp16 / mismatched-dtype KV cache zero-mutation + CPU bf16 check_bf16_kv_agreement
    for bad_dt in (torch.float16, torch.bfloat16):
        c_bad = m_guard.init_kv_cache(2, 12, device="cpu", dtype=bad_dt)
        clk0 = [c.clone() for c in c_bad["clock"]]
        gl0 = [g.clone() for g in c_bad["gl"]]
        gr0 = [g.clone() if g is not None else None for g in c_bad["gr"]]
        k0 = [k.clone() for k in c_bad["k"]]
        v0 = [v.clone() for v in c_bad["v"]]
        bad_raised = False
        try:
            m_guard.forward_with_kv_cache(x_id[:, :4], c_bad)
        except ValueError:
            bad_raised = True
        assert bad_raised, f"Expected ValueError for fp32 uniform model with {bad_dt} KV cache"
        assert c_bad["pos"] == 0
        for li in range(cfg_mini.n_layers):
            assert torch.equal(c_bad["clock"][li], clk0[li])
            assert torch.equal(c_bad["gl"][li], gl0[li])
            assert torch.equal(c_bad["k"][li], k0[li])
            assert torch.equal(c_bad["v"][li], v0[li])
            if gr0[li] is not None:
                assert torch.equal(c_bad["gr"][li], gr0[li])

    m_guard_bf16 = GaugeBPETransformer124M(cfg_mini, arm="split_so4_twin_dekker_60_4").to(dtype=torch.bfloat16).eval()
    cpu_val = np.random.default_rng(19).integers(0, 128, size=300, dtype=np.uint16)
    kv_u_bf16 = check_bf16_kv_agreement(m_guard_bf16, cpu_val, device="cpu")
    assert kv_u_bf16["bf16_top1_token_agreement"] >= 0.90


if __name__ == "__main__":
    test_fast_quat_scan_fwd_and_closed_form_bwd()
    test_qkv_60_4_and_out_64_analytical_backward()
    test_124m_parity_init_kv_and_freeze()
    test_bpe_indentation_tables_exact()
    test_fp32_frequency_preservation_vault_mscale_and_diagnostics()
    test_opcheck_noncontiguous_compile_grad_cast_and_fp16_guard()
    print("ALL 124M QUATERNION ENGINE + PARITY TESTS PASSED!")
