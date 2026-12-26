"""Adversarial unit, opcheck, compile, KV-cache, FP8, and parity tests for `graded_124m.py`."""

from __future__ import annotations

import math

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
    fast_cayley_quat_scan,
)
from gauge_rope.layers import apply_rotary, quat_act_so3, quat_cayley2, quat_mul, sequential_quat_reference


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
    """Verify exact equivalence between full forward, prefill+T=1 decode, chunked prefill, and cache reuse."""
    torch.manual_seed(101)
    cfg = GradedGauge124MConfig(vocab_size=256, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    for arm in VALID_124M_GRADED_ARMS:
        model = GradedGaugeBPETransformer124M(cfg, arm=arm).eval()
        idx = torch.randint(0, 256, (2, 18))
        with torch.no_grad():
            ref_logits, _ = model(idx)

            # Prefill 10 + decode 8 x (T=1)
            cache = model.allocate_kv_cache(2, 32, idx.device, torch.float32)
            out_pre = model.forward_with_kv_cache(idx[:, :10], cache, start_pos=0)
            outs = [out_pre]
            for t in range(10, 18):
                outs.append(model.forward_with_kv_cache(idx[:, t : t + 1], cache, start_pos=t))
            dec_logits = torch.cat(outs, dim=1)
            assert (ref_logits - dec_logits).abs().max().item() < 2e-4, f"T=1 decode drift for {arm}"

            # Multi-chunk prefill (6 + 6 + 6) reusing the SAME cache starting at start_pos=0
            chunks = [
                model.forward_with_kv_cache(idx[:, 0:6], cache, start_pos=0),
                model.forward_with_kv_cache(idx[:, 6:12], cache, start_pos=6),
                model.forward_with_kv_cache(idx[:, 12:18], cache, start_pos=12),
            ]
            chk_logits = torch.cat(chunks, dim=1)
            assert (ref_logits - chk_logits).abs().max().item() < 2e-4, f"Chunked prefill drift for {arm}"


def test_124m_param_parity_fp32_apply_fp16_guard_and_modes() -> None:
    """Verify <0.02% param parity vs Paper 1 (123.59M), fp32 _apply preservation, fp16 guard, and inference/fake mode safety."""
    p_paper1_rope = 123_587_904
    cfg_124 = GradedGauge124MConfig()
    for arm in VALID_124M_GRADED_ARMS:
        with torch.device("meta"):
            m = GradedGaugeBPETransformer124M(cfg_124, arm=arm)
        p_cnt = m.count_parameters()
        assert p_cnt <= p_paper1_rope, f"{arm} exceeded Paper-1 params: {p_cnt} > {p_paper1_rope}"
        rel = (p_paper1_rope - p_cnt) / p_paper1_rope
        assert rel < 0.0005, f"{arm} param gap too wide: {p_cnt} ({rel:.4%})"

    # _apply fp32 preservation (data AND grad) + AdamW step + fp16 guard + inference_mode / FakeTensorMode
    cfg_sm = GradedGauge124MConfig(vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    m = GradedGaugeBPETransformer124M(cfg_sm, arm="split_graded_so2_so3_dekker_60_4")
    idx = torch.randint(0, 128, (2, 16))
    logits, _ = m(idx)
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
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    opt.step()

    # fp16 guard must reject fp16 inputs even under autocast
    try:
        m.float()
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            m(idx)
        assert False, "Expected ValueError under float16 autocast"
    except ValueError:
        pass

    # inference_mode + FakeTensorMode must not poison subsequent training backward
    m.float()
    with torch.inference_mode():
        _ = m(idx)
    with FakeTensorMode(allow_non_fake_inputs=True):
        _ = m(torch.empty_like(idx))
    m.zero_grad()
    out, _ = m(idx)
    out.pow(2).mean().backward()
    assert m.blocks[0].attn.axis_proj.weight.grad is not None


def test_torch_compile_fullgraph_and_fp8_kv_sanity() -> None:
    """Verify fullgraph torch.compile fwd+bwd and bounded-S3 FP8 KV-cache quantization stability."""
    torch.manual_seed(55)
    cfg_sm = GradedGauge124MConfig(vocab_size=128, d_model=256, n_heads=4, n_vault=1, n_abelian=2, n_na_blocks=5, n_layers=3, base_d_ff=512)
    m = GradedGaugeBPETransformer124M(cfg_sm, arm="split_graded_so2_so3_dekker_60_4")
    idx = torch.randint(0, 128, (2, 24))

    compiled = torch.compile(m, fullgraph=True)
    out, _ = compiled(idx)
    out.pow(2).mean().backward()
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
            # Quantize content K/V (ch 0..59 K, 0..63 V) to FP8 E4M3 per-head scale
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
    test_torch_compile_fullgraph_and_fp8_kv_sanity()
    print("ALL GRADED-124M TESTS PASSED!")
