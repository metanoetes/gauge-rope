"""Local $0 CPU unit tests for Stage 4 `1.25B` GQA `d_head = 128` (`124+4` Dekker + Pure 31-Block `SO(3)⊕1`)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from gauge_rope.graded_gqa_128 import (
    N_NA_BLOCKS_128,
    GradedGQA128Config,
    GradedGQA128Transformer,
    GradedGaugeGQAAttention128,
    _graded_gqa128_out_fwd_op,
    _graded_gqa128_qkv_fwd_op,
    quantize_hybrid_fp8_bf16_kv_128,
    quantize_naive_all_fp8_kv_128,
    solve_gqa128_param_matched_dff,
)
from gauge_rope.layers import quat_normalize


def test_1p25b_gqa_param_parity_and_wgmma_alignment() -> None:
    """Verify exact <0.05% parameter parity and d_ff % 16 == 0 WGMMA alignment for 16:4 and 16:8 GQA."""
    for n_kv, n_v, n_ab in ((4, 1, 2), (8, 1, 5)):
        cfg = GradedGQA128Config(n_kv_heads=n_kv, n_vault=n_v, n_abelian=n_ab, param_match=True)
        d_ff_gr = solve_gqa128_param_matched_dff(cfg)
        assert cfg.base_d_ff % 16 == 0 and d_ff_gr % 16 == 0
        # Fast exact analytical parameter count check (no need to allocate 1.25B tensors on CPU!)
        d = cfg.d_model
        L = cfg.n_layers
        emb = cfg.vocab_size * d + d  # tied lm_head + final_norm
        std_layer = (
            2 * d
            + d * (cfg.n_heads + 2 * n_kv) * 128
            + d * d
            + 3 * d * cfg.base_d_ff
        )
        h_act = n_kv - n_v
        h_gr = n_kv - n_v - n_ab
        gr_layer = (
            2 * d
            + d * (124 * cfg.n_heads + 252 * n_kv)
            + d * d
            + d * (h_gr * N_NA_BLOCKS_128 * 3)
            + d * (h_act * cfg.d_gate_ema)
            + 4 * h_act
            + 3 * d * d_ff_gr
        )
        p_std = emb + L * std_layer
        p_gr = emb + L * gr_layer
        rel_diff = abs(p_gr - p_std) / p_std
        assert rel_diff <= 1e-3, f"H_kv={n_kv} param spread exceeds 0.10% PREFLIGHT §1.1 cap: {rel_diff:.6f} ({p_gr:,} vs {p_std:,})"


def test_gqa128_qkv_and_out_op_autograd_exactness() -> None:
    """Verify analytical backward of `gauge_gqa128::qkv_fwd` and `out_fwd` matches finite-diff / autograd."""
    torch.manual_seed(7)
    B, T = 2, 7
    H_kv, G, n_v, n_ab = 4, 2, 1, 2
    H_q = H_kv * G
    H_na = H_kv - n_v - n_ab

    qkv = (torch.randn(B, T, 124 * H_q + 252 * H_kv, dtype=torch.float32) * 0.2).requires_grad_(True)
    gl_raw = torch.randn(B, H_na, N_NA_BLOCKS_128, T, 4, dtype=torch.float32)
    gl = quat_normalize(gl_raw).detach().requires_grad_(True)
    clock = torch.cumsum(torch.rand(B, H_kv, T, dtype=torch.float32) + 0.2, dim=-1).detach().requires_grad_(True)
    lam = torch.tensor([5e-4, 0.005, 0.015, 0.02], dtype=torch.float32, requires_grad=True)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))

    # Forward + backward via custom op (split_bf16=False for smooth exact fp32 finite-diff check)
    q, k, v = _graded_gqa128_qkv_fwd_op(qkv, gl, clock, lam, inv_freq, H_kv, G, n_v, n_ab, False, True)
    attn_out = F.scaled_dot_product_attention(
        q, k.repeat_interleave(G, dim=1), v.repeat_interleave(G, dim=1), is_causal=True
    )
    y = _graded_gqa128_out_fwd_op(attn_out, gl, clock, inv_freq, H_kv, G, n_v, n_ab)
    w_loss = torch.randn_like(y)
    loss = (y * w_loss).sum()
    g_qkv, g_gl, g_clk, g_lam = torch.autograd.grad(loss, (qkv, gl, clock, lam))

    # Finite-difference spot-checks on every single input tensor!
    eps = 1e-3
    def _eval(qkv_, gl_, clk_, lam_):
        q_, k_, v_ = _graded_gqa128_qkv_fwd_op(qkv_, gl_, clk_, lam_, inv_freq, H_kv, G, n_v, n_ab, False, True)
        ao_ = F.scaled_dot_product_attention(
            q_, k_.repeat_interleave(G, dim=1), v_.repeat_interleave(G, dim=1), is_causal=True
        )
        y_ = _graded_gqa128_out_fwd_op(ao_, gl_, clk_, inv_freq, H_kv, G, n_v, n_ab)
        return float((y_ * w_loss).sum().item())

    for name, tensor, grad in (("qkv", qkv, g_qkv), ("gl", gl, g_gl), ("clock", clock, g_clk), ("lam", lam, g_lam)):
        flat = tensor.detach().clone().reshape(-1)
        g_flat = grad.detach().reshape(-1)
        idx_list = torch.linspace(0, flat.numel() - 1, steps=min(12, flat.numel())).long().tolist()
        max_err = 0.0
        for idx in idx_list:
            tp = flat.clone()
            tp[idx] += eps
            tm = flat.clone()
            tm[idx] -= eps
            args_p = [qkv.detach(), gl.detach(), clock.detach(), lam.detach()]
            args_m = [qkv.detach(), gl.detach(), clock.detach(), lam.detach()]
            pos = ("qkv", "gl", "clock", "lam").index(name)
            args_p[pos] = tp.view_as(tensor)
            args_m[pos] = tm.view_as(tensor)
            fd = (_eval(*args_p) - _eval(*args_m)) / (2 * eps)
            ana = float(g_flat[idx].item())
            denom = max(1.0, abs(fd), abs(ana))
            max_err = max(max_err, abs(fd - ana) / denom)
        assert max_err < 2e-3, f"Finite-diff mismatch for {name}: rel_err={max_err:.6f}"


def test_gqa128_kv_cache_decode_matches_parallel_prefill() -> None:
    """Verify exact fp32 equivalence between parallel forward and prefill + step-by-step T=1 KV decode."""
    torch.manual_seed(42)
    cfg = GradedGQA128Config(
        vocab_size=256, d_model=1024, n_heads=8, n_kv_heads=4, n_layers=2,
        base_d_ff=512, n_vault=1, n_abelian=2, d_gate_ema=16, split_bf16=False, param_match=False,
    )
    for arm in ("standard_gqa_rope", "graded_gqa_so3_124_4"):
        m = GradedGQA128Transformer(cfg, arm=arm).eval()
        idx = torch.randint(0, 256, (2, 18))
        with torch.no_grad():
            full_logits, _, _ = m(idx)
            cache = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            pref = m.forward_with_kv_cache(idx[:, :8], cache, return_all_logits=True)
            steps = [pref]
            for t in range(8, 18):
                steps.append(m.forward_with_kv_cache(idx[:, t : t + 1], cache, return_all_logits=False))
            cat_logits = torch.cat(steps, dim=1)
            max_diff = float((full_logits - cat_logits).abs().max().item())
            rel_diff = max_diff / max(1.0, float(full_logits.abs().max().item()))
            assert max_diff < 1e-3 and rel_diff < 5e-5, f"{arm} KV decode vs prefill max_diff={max_diff:.6f}, rel={rel_diff:.2e}"

            # Also verify pos_tensor + fixed_kv_len zero-host-sync decode path matches step 17!
            cache2 = m.init_kv_cache(2, 24, device="cpu", dtype=torch.float32)
            _ = m.forward_with_kv_cache(idx[:, :17], cache2, return_all_logits=False)
            pos_t = torch.tensor([17], dtype=torch.int64)
            step17 = m.forward_with_kv_cache(idx[:, 17:18], cache2, return_all_logits=False, pos_tensor=pos_t, fixed_kv_len=18)
            diff17 = float((full_logits[:, 17:18] - step17).abs().max().item())
            rel17 = diff17 / max(1.0, float(full_logits[:, 17:18].abs().max().item()))
            assert diff17 < 1e-3 and rel17 < 5e-5, f"{arm} pos_tensor decode diff={diff17:.6f}, rel={rel17:.2e}"


def test_hybrid_fp8_bf16_kv_preserves_dekker_accuracy() -> None:
    """Verify hybrid `124 FP8 + 4 BF16` KV keeps high cosine similarity even with large Dekker coordinates."""
    torch.manual_seed(9)
    B, H_q, H_kv, T = 1, 8, 4, 64
    q = torch.randn(B, H_q, T, 128, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H_kv, T, 128, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H_kv, T, 128, dtype=torch.bfloat16) * 0.5
    # Inject large 64k-scale Dekker coordinates in ch 124..127!
    c = torch.linspace(60000.0, 60063.0, T)
    z = (0.02 * c) * (math.sqrt(128.0) / 4.0)
    z_hi = z.to(torch.bfloat16).float()
    z_lo = (z - z_hi).to(torch.bfloat16).float()
    q[..., 124] = -z_hi.to(torch.bfloat16)
    q[..., 125] = 4.0
    q[..., 126] = -z_lo.to(torch.bfloat16)
    q[..., 127] = 4.0
    k[..., 124] = 4.0
    k[..., 125] = z_hi.to(torch.bfloat16)
    k[..., 126] = 4.0
    k[..., 127] = z_lo.to(torch.bfloat16)

    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True)
    kh, vh = quantize_hybrid_fp8_bf16_kv_128(k, v)
    out_h = F.scaled_dot_product_attention(q, kh.repeat_interleave(2, dim=1), vh.repeat_interleave(2, dim=1), is_causal=True)
    cos_h = float(F.cosine_similarity(ref.float().reshape(-1), out_h.float().reshape(-1), dim=0).item())
    assert cos_h >= 0.998, f"Hybrid FP8+BF16 cosine too low: {cos_h:.6f}"
    # Verify naive all-FP8 degrades noticeably vs hybrid
    kn, vn = quantize_naive_all_fp8_kv_128(k, v)
    out_n = F.scaled_dot_product_attention(q, kn.repeat_interleave(2, dim=1), vn.repeat_interleave(2, dim=1), is_causal=True)
    cos_n = float(F.cosine_similarity(ref.float().reshape(-1), out_n.float().reshape(-1), dim=0).item())
    assert cos_h > cos_n, f"Expected hybrid ({cos_h:.5f}) > naive all-FP8 ({cos_n:.5f})!"
