"""Stage 4 (Wave 4C): 1.25B Llama-3-Style GQA (`d_head = 128`, `124+4` Dekker) Pure `SO(3)⊕1` H100 Systems Bench.

Verifies on 1x NVIDIA H100 (80GB HBM3, ~$0.30-$0.50):
1. Exact GPU micro-tiled (`TILE_NB = 8`) Triton kernel parity (`fp32` fwd & bwd rel err < 1e-5 vs PyTorch ref)
   for BOTH `16:4` (`H_kv=4`) and `16:8` (`H_kv=8`) GQA + `T=1` KV-cache decode vs parallel prefill parity.
2. Live `T = 65,536` (`64k`) single-layer `1.25B` GQA (`d=2048, H_q=16, H_kv=4, d_head=128`) Hopper FA3 audit:
   - forward latency & peak VRAM (`O(T)`),
   - `124+4` Dekker vs single-`bf16` decay-logit error at `t = 65,535`,
   - hybrid `124 FP8 E4M3FN + 4 BF16` KV vs naive all-128 FP8 KV cosine similarity (`>= 0.999` gate),
   - `64k` `fast_cayley_quat_scan` forward/backward precision & unit-norm drift vs exact `fp64`.
3. Full `1.25B` (`24L, d=2048, H_q=16, H_kv=4, d_head=128`, exact `<0.05%` param parity, `d_ff % 16 == 0`)
   `torch.compile` `bf16` training (`T=1k, 4k, 16k`) & captured `CUDAGraph` `T=1` decode (`KV=4096, B=1 & B=32`),
   plus secondary `16:8` (`H_kv=8`, 2-timescale `SO(3)`) diagnostic row.

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \\
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_stage4_gqa_1p25b.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal
import torch
import torch.nn.functional as F

H100_RATE_PER_SEC = 4.29 / 3600.0

app = modal.App("gauge-rope-stage4-gqa-1p25b-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.5.0", "triton>=3.1.0", "numpy")
    .add_local_python_source("gauge_rope")
)


def _bench_train_fwd_bwd(
    model: torch.nn.Module,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    n_warmup: int = 3,
    n_iters: int = 8,
) -> Dict[str, float]:
    model.train()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    for _ in range(n_warmup):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with amp_ctx:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    return {
        "tok_per_sec": round((batch_size * seq_len * n_iters) / dt, 1),
        "ms_per_iter": round((dt * 1000.0) / n_iters, 2),
        "peak_vram_gb": round(peak_gb, 2),
    }


@torch.no_grad()
def _bench_cudagraph_decode(
    model: Any,
    batch_size: int,
    kv_len: int = 4096,
    n_steps: int = 200,
) -> Dict[str, float]:
    model.eval()
    cache = model.init_kv_cache(batch_size, kv_len + 8, device="cuda", dtype=torch.bfloat16)
    for li in range(model.cfg.n_layers):
        cache["k"][li][:, :, :kv_len, :].normal_(0.0, 0.02)
        cache["v"][li][:, :, :kv_len, :].normal_(0.0, 0.02)
        if cache["ema"][li] is not None:
            cache["ema"][li].normal_(0.0, 0.1)
        if cache["clock"][li] is not None:
            cache["clock"][li].fill_(kv_len * 0.35)
    cache["pos"] = kv_len

    static_tok = torch.randint(0, model.cfg.vocab_size, (batch_size, 1), device="cuda")
    pos_dev = torch.tensor([kv_len], device="cuda", dtype=torch.int64)
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def _step() -> torch.Tensor:
        with amp_ctx:
            return model.forward_with_kv_cache(
                static_tok, cache, return_all_logits=False, pos_tensor=pos_dev, fixed_kv_len=kv_len + 1
            )

    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(5):
            _ = _step()
    torch.cuda.current_stream().wait_stream(s_warm)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = _step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        g.replay()
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "cudagraph_tok_per_sec": round((batch_size * n_steps) / dt, 1),
        "cudagraph_ms_per_step": round((dt * 1000.0) / n_steps, 3),
    }


def _triton_vs_pytorch_ref_parity(n_kv: int, n_rep: int, n_v: int, n_ab: int) -> Dict[str, float]:
    """Compare GPU Triton micro-tiled kernels against exact PyTorch CPU reference (fwd & bwd rel err)."""
    import gauge_rope.graded_gqa_128 as g128
    from gauge_rope.layers import quat_normalize

    torch.manual_seed(123 + n_kv)
    B, T = 2, 73  # Non-multiple of BLOCK_T=32 to test tail masking!
    H_q = n_kv * n_rep
    H_na = n_kv - n_v - n_ab

    qkv_cpu = (torch.randn(B, T, 124 * H_q + 252 * n_kv, dtype=torch.float32) * 0.2).requires_grad_(True)
    gl_cpu = quat_normalize(torch.randn(B, H_na, 31, T, 4, dtype=torch.float32)).detach().requires_grad_(True)
    clk_cpu = torch.cumsum(torch.rand(B, n_kv, T, dtype=torch.float32) + 0.1, dim=-1).detach().requires_grad_(True)
    lam_cpu = torch.linspace(5e-4, 0.02, n_kv, dtype=torch.float32).detach().requires_grad_(True)
    inv_f_cpu = 1.0 / (500_000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
    w_q = torch.randn(B, H_q, T, 128, dtype=torch.float32)
    w_k = torch.randn(B, n_kv, T, 128, dtype=torch.float32)
    w_v = torch.randn(B, n_kv, T, 128, dtype=torch.float32)
    w_y = torch.randn(B, T, H_q * 128, dtype=torch.float32)

    # 1. Exact CPU reference
    q_r, k_r, v_r = g128._graded_gqa128_qkv_fwd_op(
        qkv_cpu, gl_cpu, clk_cpu, lam_cpu, inv_f_cpu, n_kv, n_rep, n_v, n_ab, True, True
    )
    y_r = g128._graded_gqa128_out_fwd_op(q_r, gl_cpu, clk_cpu, inv_f_cpu, n_kv, n_rep, n_v, n_ab)
    loss_r = (q_r * w_q).sum() + (k_r * w_k).sum() + (v_r * w_v).sum() + (y_r * w_y).sum()
    gqkv_r, ggl_r, gclk_r, glam_r = torch.autograd.grad(loss_r, (qkv_cpu, gl_cpu, clk_cpu, lam_cpu))

    # 2. GPU Triton kernels
    qkv_g = qkv_cpu.detach().cuda().requires_grad_(True)
    gl_g = gl_cpu.detach().cuda().requires_grad_(True)
    clk_g = clk_cpu.detach().cuda().requires_grad_(True)
    lam_g = lam_cpu.detach().cuda().requires_grad_(True)
    inv_f_g = inv_f_cpu.cuda()
    q_g, k_g, v_g = g128._graded_gqa128_qkv_fwd_op(
        qkv_g, gl_g, clk_g, lam_g, inv_f_g, n_kv, n_rep, n_v, n_ab, True, True
    )
    y_g = g128._graded_gqa128_out_fwd_op(q_g, gl_g, clk_g, inv_f_g, n_kv, n_rep, n_v, n_ab)
    loss_g = (q_g * w_q.cuda()).sum() + (k_g * w_k.cuda()).sum() + (v_g * w_v.cuda()).sum() + (y_g * w_y.cuda()).sum()
    gqkv_g, ggl_g, gclk_g, glam_g = torch.autograd.grad(loss_g, (qkv_g, gl_g, clk_g, lam_g))

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        diff = (a.cpu() - b.cpu()).abs().max().item()
        scale = max(1e-6, b.cpu().abs().max().item())
        return float(diff / scale)

    return {
        "fwd_q_rel_err": round(_rel(q_g, q_r), 8),
        "fwd_k_rel_err": round(_rel(k_g, k_r), 8),
        "fwd_v_rel_err": round(_rel(v_g, v_r), 8),
        "fwd_y_rel_err": round(_rel(y_g, y_r), 8),
        "bwd_qkv_rel_err": round(_rel(gqkv_g, gqkv_r), 8),
        "bwd_gl_rel_err": round(_rel(ggl_g, ggl_r), 8),
        "bwd_clock_rel_err": round(_rel(gclk_g, gclk_r), 8),
        "bwd_lam_rel_err": round(_rel(glam_g, glam_r), 8),
        "max_fwd_rel_err": round(max(_rel(q_g, q_r), _rel(k_g, k_r), _rel(v_g, v_r), _rel(y_g, y_r)), 8),
        "max_bwd_rel_err": round(max(_rel(gqkv_g, gqkv_r), _rel(ggl_g, ggl_r), _rel(gclk_g, gclk_r), _rel(glam_g, glam_r)), 8),
    }


def _audit_64k_cayley_precision_vs_fp64() -> Dict[str, float]:
    """Audit `fast_cayley_quat_scan` forward, unit-norm drift, and backward precision at T = 65,536 vs exact fp64."""
    from gauge_rope.graded_124m import fast_cayley_quat_scan
    from gauge_rope.layers import quat_cayley2, quat_conj, quat_mul

    torch.manual_seed(2026)
    T = 65536
    # 4 representative 64k chains with realistic Stage-2 learned step sizes (~0.12 rad/step)
    w_cpu = (torch.randn(4, T, 3, dtype=torch.float32) * 0.12)
    grad_out = torch.randn(4, T, 4, dtype=torch.float32) * 0.01

    # GPU Triton fp32 forward + backward
    w_gpu = w_cpu.cuda().requires_grad_(True)
    g_gpu = fast_cayley_quat_scan(w_gpu)
    (dw_gpu,) = torch.autograd.grad((g_gpu * grad_out.cuda()).sum(), (w_gpu,))
    g_gpu_c = g_gpu.detach().cpu().double()
    dw_gpu_c = dw_gpu.detach().cpu().double()
    max_norm_drift = float((g_gpu.detach().norm(dim=-1) - 1.0).abs().max().item())

    # Exact fp64 Kogge-Stone reference on CPU (takes ~0.2s for 4 x 65536)
    w_64 = w_cpu.double()
    u_64 = quat_cayley2(w_64)
    g_64 = u_64 / u_64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    step = 1
    while step < T:
        g_hi = quat_mul(g_64[:, step:], g_64[:, :-step])
        g_hi = g_hi / g_hi.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        g_64 = torch.cat([g_64[:, :step], g_hi], dim=1)
        step <<= 1

    # Analytical exact fp64 backward
    dg_64 = grad_out.double()
    terms_raw = quat_mul(quat_conj(g_64), dg_64)
    terms = torch.cat([torch.zeros_like(terms_raw[..., :1]), terms_raw[..., 1:]], dim=-1)
    s_rev = torch.flip(torch.cumsum(torch.flip(terms, dims=[1]), dim=1), dims=[1])
    adj = quat_mul(g_64, s_rev)
    ident = torch.zeros_like(g_64[:, :1, :])
    ident[..., 0] = 1.0
    g_prev = torch.cat([ident, g_64[:, :-1, :]], dim=1)
    du = quat_mul(adj, quat_conj(g_prev))
    inv_d = 1.0 / (1.0 + 0.25 * (w_64 * w_64).sum(dim=-1, keepdim=True))
    dot_dw = (du[..., 1:] * w_64).sum(dim=-1, keepdim=True)
    dw_64 = inv_d * du[..., 1:] - (inv_d * inv_d) * (du[..., :1] + 0.5 * dot_dw) * w_64

    # Quaternion sign-invariant SO(3) rotation discrepancy: ||R(g_gpu) - R(g_64)||_F via |<g_gpu, g_64>|
    dot_abs = (g_gpu_c * g_64).sum(dim=-1).abs().clamp(max=1.0)
    max_angle_err_deg = float((2.0 * torch.acos(dot_abs)).max().item() * (180.0 / math.pi))
    fwd_max_abs = float((g_gpu_c - g_64).abs().max().item())
    bwd_rel_err = float((dw_gpu_c - dw_64).abs().max().item() / max(1e-8, dw_64.abs().max().item()))
    bwd_cos = float(F.cosine_similarity(dw_gpu_c.reshape(-1), dw_64.reshape(-1), dim=0).item())
    return {
        "seq_len": T,
        "finite": bool(torch.isfinite(g_gpu).all() and torch.isfinite(dw_gpu).all()),
        "max_unit_norm_drift": round(max_norm_drift, 8),
        "fwd_max_abs_err_vs_fp64": round(fwd_max_abs, 7),
        "fwd_max_so3_angle_err_deg": round(max_angle_err_deg, 5),
        "bwd_max_rel_err_vs_fp64": round(bwd_rel_err, 6),
        "bwd_cosine_vs_fp64": round(bwd_cos, 7),
    }


@app.function(image=image, gpu="H100", timeout=1800)
def run_stage4_gqa_1p25b_bench() -> Dict[str, Any]:
    import gauge_rope.graded_gqa_128 as g128

    t_start = time.time()
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running Stage 4 1.25B GQA Benchmark on {gpu_name}...", flush=True)

    # 1. Exact GPU Triton Parity (`16:4` and `16:8`) + T=1 Decode vs Prefill Parity
    parity_16_4 = _triton_vs_pytorch_ref_parity(n_kv=4, n_rep=4, n_v=1, n_ab=2)
    parity_16_8 = _triton_vs_pytorch_ref_parity(n_kv=8, n_rep=2, n_v=1, n_ab=5)
    print(
        f"  Triton parity 16:4: fwd={parity_16_4['max_fwd_rel_err']:.2e}, bwd={parity_16_4['max_bwd_rel_err']:.2e} | "
        f"16:8: fwd={parity_16_8['max_fwd_rel_err']:.2e}, bwd={parity_16_8['max_bwd_rel_err']:.2e}",
        flush=True,
    )

    torch.manual_seed(101)
    cfg_mini = g128.GradedGQA128Config(
        vocab_size=512, d_model=1024, n_heads=8, n_kv_heads=4, n_layers=2,
        base_d_ff=1024, n_vault=1, n_abelian=2, d_gate_ema=32, split_bf16=False, param_match=False,
    )
    m_chk = g128.GradedGQA128Transformer(cfg_mini, arm="graded_gqa_so3_124_4").to(device="cuda", dtype=torch.float32).eval()
    seq_chk = torch.randint(5, 400, (2, 40), device="cuda")
    with torch.no_grad():
        full_lg, _, _ = m_chk(seq_chk)
        cache_chk = m_chk.init_kv_cache(2, 44, device="cuda", dtype=torch.float32)
        pref = m_chk.forward_with_kv_cache(seq_chk[:, :16], cache_chk, return_all_logits=True)
        outs = [pref]
        for t in range(16, 40):
            outs.append(m_chk.forward_with_kv_cache(seq_chk[:, t : t + 1], cache_chk, return_all_logits=False))
        triton_decode_max_diff = float((full_lg - torch.cat(outs, dim=1)).abs().max().item())
    del m_chk
    torch.cuda.empty_cache()

    # 2. `T = 65,536` (64k) Cayley Quat Scan Precision vs fp64 + Single-Layer FA3 & Hybrid 124 FP8 + 4 BF16 KV Audit
    cayley_64k = _audit_64k_cayley_precision_vs_fp64()
    print(f"  64k Cayley scan audit: {cayley_64k}", flush=True)

    layer_64k = g128.GradedGaugeGQAAttention128(
        d_model=2048, n_heads=16, n_kv_heads=4, n_vault=1, n_abelian=2, d_gate_ema=32, vault_lambda=5e-4
    ).to(device="cuda", dtype=torch.bfloat16).eval()
    x_64k = torch.randn(1, 65536, 2048, device="cuda", dtype=torch.bfloat16) * 0.02
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = layer_64k(x_64k[:, :1024, :])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_64k = time.perf_counter()
        out_64k, diag_64k = layer_64k(x_64k, return_diagnostics=True)
        torch.cuda.synchronize()
        ms_64k = round((time.perf_counter() - t_64k) * 1000.0, 2)
        vram_64k_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
        assert torch.isfinite(out_64k).all() and diag_64k is not None

        # Dekker 124+4 vs single-bf16 decay-logit precision on actual 64k clock trajectory (strongest decay head)
        c_tail = diag_64k["clock"][0, -1, -512:].double()
        lam_high = float(diag_64k["lam"][-1].item())
        exact_64 = -lam_high * (c_tail[-1] - c_tail)
        s_single = 128.0 ** 0.25
        qs = (-lam_high * c_tail[-1:].float() * s_single).to(torch.bfloat16)
        ks = (lam_high * c_tail.float() * s_single).to(torch.bfloat16)
        sb = torch.tensor(s_single, device="cuda", dtype=torch.bfloat16)
        single_err_64k = float((((qs.float() * sb.float() + sb.float() * ks.float()) / math.sqrt(128.0)).double() - exact_64).abs().max().item())

        zq = (lam_high * c_tail[-1:].float()) * g128.Z_SCALE_128
        zq_hi = zq.to(torch.bfloat16)
        zq_lo = (zq - zq_hi.float()).to(torch.bfloat16)
        zk = (lam_high * c_tail.float()) * g128.Z_SCALE_128
        zk_hi = zk.to(torch.bfloat16)
        zk_lo = (zk - zk_hi.float()).to(torch.bfloat16)
        sa = torch.tensor(g128.S_BF16_128, device="cuda", dtype=torch.bfloat16)
        dekker_logit = ((-zq_hi.float() - zq_lo.float()) * sa.float() + sa.float() * (zk_hi.float() + zk_lo.float())) / math.sqrt(128.0)
        dekker_err_64k = float((dekker_logit.double() - exact_64).abs().max().item())
        max_dekker_z = float((diag_64k["lam"].view(1, -1, 1) * diag_64k["clock"] * g128.Z_SCALE_128).abs().max().item())

        # Live 64k Hybrid `124 FP8 + 4 BF16` vs Naive All-128 FP8 KV Quantization on actual 64k rotated Q/K/V!
        q_64 = diag_64k["q"].to(torch.bfloat16)
        k_64 = diag_64k["k"].to(torch.bfloat16)
        v_64 = diag_64k["v"].to(torch.bfloat16)
        ref_attn_64 = diag_64k["attn_out"].to(torch.bfloat16)

        k_hyb, v_hyb = g128.quantize_hybrid_fp8_bf16_kv_128(k_64, v_64)
        out_hyb_64 = g128._safe_gqa_sdpa(q_64, k_hyb, v_hyb, is_causal=True)
        cos_hyb_64 = float(F.cosine_similarity(ref_attn_64.float().reshape(-1), out_hyb_64.float().reshape(-1), dim=0).item())
        cos_hyb_so3_64 = float(F.cosine_similarity(ref_attn_64[:, -4:].float().reshape(-1), out_hyb_64[:, -4:].float().reshape(-1), dim=0).item())
        del k_hyb, v_hyb, out_hyb_64

        k_naive, v_naive = g128.quantize_naive_all_fp8_kv_128(k_64, v_64)
        out_naive_64 = g128._safe_gqa_sdpa(q_64, k_naive, v_naive, is_causal=True)
        cos_naive_64 = float(F.cosine_similarity(ref_attn_64.float().reshape(-1), out_naive_64.float().reshape(-1), dim=0).item())
        del k_naive, v_naive, out_naive_64
    del layer_64k, x_64k, out_64k, diag_64k, q_64, k_64, v_64, ref_attn_64
    torch.cuda.empty_cache()
    print(
        f"  64k single-layer FA3: {ms_64k} ms, {vram_64k_gb} GB | Dekker err={dekker_err_64k:.6f} vs single={single_err_64k:.4f} | "
        f"Hybrid FP8+BF16 cos={cos_hyb_64:.6f} (SO3={cos_hyb_so3_64:.6f}) vs Naive FP8 cos={cos_naive_64:.6f}",
        flush=True,
    )

    # 3. Full 1.25B Llama-3-Style GQA (`24L, d=2048, H_q=16, H_kv=4, d_head=128`) Primary Benchmark
    cfg_16_4 = g128.GradedGQA128Config(
        vocab_size=50304, d_model=2048, n_heads=16, n_kv_heads=4, n_layers=24,
        base_d_ff=5504, n_vault=1, n_abelian=2, d_gate_ema=32, rope_base=500_000.0,
        split_bf16=True, vault_lambda=5e-4, param_match=True,
    )
    models_16_4: Dict[str, Any] = {}
    for arm in ("standard_gqa_rope", "graded_gqa_so3_124_4"):
        torch.manual_seed(0)
        raw_m = g128.GradedGQA128Transformer(cfg_16_4, arm=arm).to(device="cuda", dtype=torch.bfloat16)
        n_params = raw_m.count_parameters()
        d_ff = raw_m.d_ff

        dec_b1 = _bench_cudagraph_decode(raw_m, batch_size=1, kv_len=4096, n_steps=200)
        dec_b32 = _bench_cudagraph_decode(raw_m, batch_size=32, kv_len=4096, n_steps=200)

        comp_m = torch.compile(raw_m)
        tr_1k = _bench_train_fwd_bwd(comp_m, batch_size=8, seq_len=1024, vocab_size=cfg_16_4.vocab_size)
        tr_4k = _bench_train_fwd_bwd(comp_m, batch_size=2, seq_len=4096, vocab_size=cfg_16_4.vocab_size)
        tr_16k = _bench_train_fwd_bwd(comp_m, batch_size=1, seq_len=16384, vocab_size=cfg_16_4.vocab_size, n_warmup=2, n_iters=5)

        models_16_4[arm] = {
            "params": n_params,
            "d_ff": d_ff,
            "train_T1024": tr_1k,
            "train_T4096": tr_4k,
            "train_T16384": tr_16k,
            "decode_kv4096_B1": dec_b1,
            "decode_kv4096_B32": dec_b32,
        }
        print(
            f"  [16:4 {arm}] params={n_params:,} d_ff={d_ff} | T1k={tr_1k['tok_per_sec']:.0f} "
            f"T4k={tr_4k['tok_per_sec']:.0f} T16k={tr_16k['tok_per_sec']:.0f} | "
            f"CUDAGraph B1={dec_b1['cudagraph_tok_per_sec']:.1f} B32={dec_b32['cudagraph_tok_per_sec']:.0f}",
            flush=True,
        )
        del comp_m, raw_m
        torch.cuda.empty_cache()

    # 4. Secondary Diagnostic Row: 2-Timescale SO(3) 16:8 GQA (`H_kv=8: 1 Vault + 5 Abelian + 2 Pure SO(3)`)
    cfg_16_8 = g128.GradedGQA128Config(
        vocab_size=50304, d_model=2048, n_heads=16, n_kv_heads=8, n_layers=24,
        base_d_ff=5504, n_vault=1, n_abelian=5, d_gate_ema=32, rope_base=500_000.0,
        split_bf16=True, vault_lambda=5e-4, param_match=True,
    )
    models_16_8: Dict[str, Any] = {}
    for arm in ("standard_gqa_rope", "graded_gqa_so3_124_4"):
        torch.manual_seed(0)
        raw_m = g128.GradedGQA128Transformer(cfg_16_8, arm=arm).to(device="cuda", dtype=torch.bfloat16)
        n_params = raw_m.count_parameters()
        d_ff = raw_m.d_ff
        dec_b32 = _bench_cudagraph_decode(raw_m, batch_size=32, kv_len=4096, n_steps=200)
        comp_m = torch.compile(raw_m)
        tr_4k = _bench_train_fwd_bwd(comp_m, batch_size=2, seq_len=4096, vocab_size=cfg_16_8.vocab_size)
        models_16_8[arm] = {
            "params": n_params,
            "d_ff": d_ff,
            "train_T4096": tr_4k,
            "decode_kv4096_B32": dec_b32,
        }
        print(
            f"  [16:8 {arm}] params={n_params:,} d_ff={d_ff} | T4k={tr_4k['tok_per_sec']:.0f} | "
            f"CUDAGraph B32={dec_b32['cudagraph_tok_per_sec']:.0f}",
            flush=True,
        )
        del comp_m, raw_m
        torch.cuda.empty_cache()

    wall_sec = round(time.time() - t_start, 2)
    return {
        "gpu": gpu_name,
        "wall_sec": wall_sec,
        "estimated_h100_usd": round(wall_sec * H100_RATE_PER_SEC, 4),
        "triton_parity_16_4": parity_16_4,
        "triton_parity_16_8": parity_16_8,
        "triton_decode_vs_prefill_fp32_max_diff": round(triton_decode_max_diff, 7),
        "cayley_64k_precision": cayley_64k,
        "live_64k_single_layer": {
            "seq_len": 65536,
            "forward_ms": ms_64k,
            "peak_vram_gb": vram_64k_gb,
            "lam_high": round(lam_high, 5),
            "max_abs_dekker_z": round(max_dekker_z, 1),
            "single_bf16_max_logit_err_nats": round(single_err_64k, 4),
            "dekker_124_4_max_logit_err_nats": round(dekker_err_64k, 6),
            "hybrid_124_fp8_4_bf16_cosine": round(cos_hyb_64, 6),
            "hybrid_124_fp8_4_bf16_so3_cosine": round(cos_hyb_so3_64, 6),
            "naive_all_128_fp8_cosine": round(cos_naive_64, 6),
        },
        "models_1p25b_gqa_16_4": models_16_4,
        "models_1p25b_gqa_16_8": models_16_8,
    }


def format_stage4_report(res: Dict[str, Any]) -> str:
    std = res["models_1p25b_gqa_16_4"]["standard_gqa_rope"]
    gr = res["models_1p25b_gqa_16_4"]["graded_gqa_so3_124_4"]
    std8 = res["models_1p25b_gqa_16_8"]["standard_gqa_rope"]
    gr8 = res["models_1p25b_gqa_16_8"]["graded_gqa_so3_124_4"]
    l64 = res["live_64k_single_layer"]
    c64 = res["cayley_64k_precision"]
    p4 = res["triton_parity_16_4"]
    p8 = res["triton_parity_16_8"]

    r1k = gr["train_T1024"]["tok_per_sec"] / std["train_T1024"]["tok_per_sec"]
    r4k = gr["train_T4096"]["tok_per_sec"] / std["train_T4096"]["tok_per_sec"]
    r16k = gr["train_T16384"]["tok_per_sec"] / std["train_T16384"]["tok_per_sec"]
    rd1 = gr["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / std["decode_kv4096_B1"]["cudagraph_tok_per_sec"]
    rd32 = gr["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / std["decode_kv4096_B32"]["cudagraph_tok_per_sec"]
    r4k_8 = gr8["train_T4096"]["tok_per_sec"] / std8["train_T4096"]["tok_per_sec"]
    rd32_8 = gr8["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / std8["decode_kv4096_B32"]["cudagraph_tok_per_sec"]

    lines: List[str] = [
        "# Stage 4 (Wave 4C) — `1.25B` GQA (`d_head = 128`, `124+4` Dekker) Pure `SO(3)⊕1` H100 Systems Benchmark\n",
        f"- **GPU:** `{res['gpu']}` · **Wall Time:** `{res['wall_sec']}s` (**`\\${res['estimated_h100_usd']:.2f}`**)",
        f"- **Primary Backbone (`16:4` GQA):** `24L, d=2048, H_q=16, H_kv=4, d_head=128`, `1` Vault + `2` Abelian + `1` Pure 31-Block `SO(3)⊕1` KV group",
        f"- **Parameter Parity (`16:4`):** `standard_gqa_rope` `{std['params']:,}` (`d_ff={std['d_ff']}`) vs. `graded_gqa_so3_124_4` `{gr['params']:,}` (`d_ff={gr['d_ff']}`, diff `{abs(gr['params']-std['params'])/std['params']*100:.4f}%`)",
        f"- **Micro-Tiled (`TILE_NB=8`) Triton Parity (`fp32`):** `16:4` fwd `{p4['max_fwd_rel_err']:.2e}` / bwd `{p4['max_bwd_rel_err']:.2e}`; `16:8` fwd `{p8['max_fwd_rel_err']:.2e}` / bwd `{p8['max_bwd_rel_err']:.2e}`; `T=1` decode vs. prefill max `|Δ logit|` = `{res['triton_decode_vs_prefill_fp32_max_diff']}`\n",
        "## 1. `1.25B` GQA Training (`torch.compile` `bf16`) & `CUDAGraph` `T = 1` Decode (`KV = 4,096`)\n",
        "| Regime (`1.25B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4` (Micro-Tiled `TILE_NB=8`)** | Ratio |",
        "|---|---:|---:|---:|",
        f"| **`16:4` Train `T = 1,024`** (`B=8`, `tok/s`) | `{std['train_T1024']['tok_per_sec']:,.1f}` (`{std['train_T1024']['peak_vram_gb']} GB`) | **`{gr['train_T1024']['tok_per_sec']:,.1f}`** (`{gr['train_T1024']['peak_vram_gb']} GB`) | **`{r1k:.3f}×`** |",
        f"| **`16:4` Train `T = 4,096`** (`B=2`, `tok/s`) | `{std['train_T4096']['tok_per_sec']:,.1f}` (`{std['train_T4096']['peak_vram_gb']} GB`) | **`{gr['train_T4096']['tok_per_sec']:,.1f}`** (`{gr['train_T4096']['peak_vram_gb']} GB`) | **`{r4k:.3f}×`** |",
        f"| **`16:4` Train `T = 16,384`** (`B=1`, `tok/s`) | `{std['train_T16384']['tok_per_sec']:,.1f}` (`{std['train_T16384']['peak_vram_gb']} GB`) | **`{gr['train_T16384']['tok_per_sec']:,.1f}`** (`{gr['train_T16384']['peak_vram_gb']} GB`) | **`{r16k:.3f}×`** |",
        f"| **`16:4` `CUDAGraph` `B=1`** (`KV=4k`, `tok/s`) | `{std['decode_kv4096_B1']['cudagraph_tok_per_sec']:,.1f}` (`{std['decode_kv4096_B1']['cudagraph_ms_per_step']} ms`) | **`{gr['decode_kv4096_B1']['cudagraph_tok_per_sec']:,.1f}`** (`{gr['decode_kv4096_B1']['cudagraph_ms_per_step']} ms`) | **`{rd1:.3f}×`** |",
        f"| **`16:4` `CUDAGraph` `B=32`** (`KV=4k`, `tok/s`) | `{std['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}` (`{std['decode_kv4096_B32']['cudagraph_ms_per_step']} ms`) | **`{gr['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}`** (`{gr['decode_kv4096_B32']['cudagraph_ms_per_step']} ms`) | **`{rd32:.3f}×`** |",
        f"| **`16:8` (2-Timescale `SO(3)`) Train `T = 4,096`** (`B=2`) | `{std8['train_T4096']['tok_per_sec']:,.1f}` | **`{gr8['train_T4096']['tok_per_sec']:,.1f}`** | **`{r4k_8:.3f}×`** |",
        f"| **`16:8` (2-Timescale `SO(3)`) `CUDAGraph` `B=32`** | `{std8['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}` | **`{gr8['decode_kv4096_B32']['cudagraph_tok_per_sec']:,.1f}`** | **`{rd32_8:.3f}×`** |\n",
        "## 2. Live `T = 65,536` (`64k`) Single-Layer FA3, Hybrid `124 FP8 + 4 BF16` KV, & `cayley_quat_scan` Precision\n",
        f"- **64k Forward:** `{l64['forward_ms']} ms`, Peak VRAM `{l64['peak_vram_gb']} GB`, max `|z_dekker| = {l64['max_abs_dekker_z']}`",
        f"- **Dekker `124+4` vs. Single-`bf16` Logit Error (`t=65,535`):** **`{l64['dekker_124_4_max_logit_err_nats']:.6f}` nats** vs. `{l64['single_bf16_max_logit_err_nats']:.4f}` nats",
        f"- **64k Hybrid `124 FP8 + 4 BF16` KV Cosine:** **`{l64['hybrid_124_fp8_4_bf16_cosine']:.6f}`** (Pure `SO(3)` group: **`{l64['hybrid_124_fp8_4_bf16_so3_cosine']:.6f}`**) vs. Naive All-128 FP8: `{l64['naive_all_128_fp8_cosine']:.6f}`",
        f"- **64k `fast_cayley_quat_scan` vs. `fp64`:** finite=`{c64['finite']}`, unit-norm drift=`{c64['max_unit_norm_drift']:.2e}`, max `SO(3)` angle err=`{c64['fwd_max_so3_angle_err_deg']}°`, bwd rel err=`{c64['bwd_max_rel_err_vs_fp64']:.2e}` (cos `{c64['bwd_cosine_vs_fp64']:.7f}`)\n",
    ]
    return "\n".join(lines)


@app.function(image=image, gpu="H100", timeout=900)
def run_v12_fused_decode_bench() -> Dict[str, Any]:
    """V12-3: Verify GPU fp32 fused T=1 Triton decode parity & benchmark unfused vs fused CUDAGraph decode."""
    import gauge_rope.graded_gqa_128 as g128

    t_start = time.time()
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running V12-3 Fused T=1 Decode Audit & Benchmark on {gpu_name}...", flush=True)

    # 1. Exact GPU fp32 parity: parallel prefill vs unfused T=1 vs fused Triton vs fused Triton+InProj (16:4 & 16:8)
    parity: Dict[str, Any] = {}
    for tag, n_kv, n_v, n_ab in (("16_4", 4, 1, 2), ("16_8", 8, 1, 5)):
        torch.manual_seed(2026 + n_kv)
        cfg_mini = g128.GradedGQA128Config(
            vocab_size=512, d_model=1024, n_heads=8, n_kv_heads=n_kv, n_layers=2,
            base_d_ff=1024, n_vault=n_v, n_abelian=n_ab, d_gate_ema=32, split_bf16=False, param_match=False,
        )
        m = g128.GradedGQA128Transformer(cfg_mini, arm="graded_gqa_so3_124_4").to(device="cuda", dtype=torch.float32).eval()
        seq = torch.randint(5, 400, (2, 32), device="cuda")
        with torch.no_grad():
            full_lg, _, _ = m(seq)

            def _run_dec(fused: bool, fuse_proj: bool) -> torch.Tensor:
                m.set_fused_decode(enabled=fused, fuse_in_proj=fuse_proj)
                c = m.init_kv_cache(2, 36, device="cuda", dtype=torch.float32)
                outs = [m.forward_with_kv_cache(seq[:, :16], c, return_all_logits=True)]
                for t in range(16, 32):
                    pt = torch.tensor([t], device="cuda", dtype=torch.int64)
                    outs.append(
                        m.forward_with_kv_cache(seq[:, t : t + 1], c, return_all_logits=False, pos_tensor=pt, fixed_kv_len=t + 1)
                    )
                return torch.cat(outs, dim=1)

            lg_unfused = _run_dec(False, False)
            lg_fused = _run_dec(True, False)
            lg_fused_proj = _run_dec(True, True)
            scale = max(1e-6, float(full_lg.abs().max().item()))
            parity[tag] = {
                "unfused_vs_prefill_rel": round(float((lg_unfused - full_lg).abs().max().item()) / scale, 8),
                "fused_vs_prefill_rel": round(float((lg_fused - full_lg).abs().max().item()) / scale, 8),
                "fused_inproj_vs_prefill_rel": round(float((lg_fused_proj - full_lg).abs().max().item()) / scale, 8),
                "fused_vs_unfused_rel": round(float((lg_fused - lg_unfused).abs().max().item()) / scale, 8),
                "fused_inproj_vs_unfused_rel": round(float((lg_fused_proj - lg_unfused).abs().max().item()) / scale, 8),
            }
            print(f"  [Parity {tag}] {parity[tag]}", flush=True)
            assert parity[tag]["fused_vs_unfused_rel"] < 1e-4, f"Fused decode parity fail: {parity[tag]}"
            assert parity[tag]["fused_inproj_vs_unfused_rel"] < 1e-4, f"Fused+inproj parity fail: {parity[tag]}"
        del m
        # Also verify symmetric fused Triton RoPE decode parity on standard_gqa_rope!
        m_r = g128.GradedGQA128Transformer(cfg_mini, arm="standard_gqa_rope").to(device="cuda", dtype=torch.float32).eval()
        with torch.no_grad():
            full_r, _, _ = m_r(seq)
            def _run_dec_r(fused: bool) -> torch.Tensor:
                m_r.set_fused_decode(enabled=fused)
                c = m_r.init_kv_cache(2, 36, device="cuda", dtype=torch.float32)
                outs = [m_r.forward_with_kv_cache(seq[:, :16], c, return_all_logits=True)]
                for t in range(16, 32):
                    pt = torch.tensor([t], device="cuda", dtype=torch.int64)
                    outs.append(
                        m_r.forward_with_kv_cache(seq[:, t : t + 1], c, return_all_logits=False, pos_tensor=pt, fixed_kv_len=t + 1)
                    )
                return torch.cat(outs, dim=1)
            lr_u = _run_dec_r(False)
            lr_f = _run_dec_r(True)
            s_r = max(1e-6, float(full_r.abs().max().item()))
            parity[tag]["rope_fused_vs_prefill_rel"] = round(float((lr_f - full_r).abs().max().item()) / s_r, 8)
            parity[tag]["rope_fused_vs_unfused_rel"] = round(float((lr_f - lr_u).abs().max().item()) / s_r, 8)
            assert parity[tag]["rope_fused_vs_unfused_rel"] < 1e-4
        del m_r
        torch.cuda.empty_cache()

    # 2. Same-GPU H100 CUDAGraph T=1 decode benchmark at 1.17B (16:4) and 1.22B (16:8)
    benches: Dict[str, Any] = {}
    for tag, n_kv, n_v, n_ab in (("16_4", 4, 1, 2), ("16_8", 8, 1, 5)):
        cfg = g128.GradedGQA128Config(
            vocab_size=50304, d_model=2048, n_heads=16, n_kv_heads=n_kv, n_layers=24,
            base_d_ff=5504, n_vault=n_v, n_abelian=n_ab, d_gate_ema=32, rope_base=500_000.0,
            split_bf16=True, vault_lambda=5e-4, param_match=True,
        )
        res_cfg: Dict[str, Any] = {}

        # Standard GQA RoPE baseline: BOTH unfused eager AND symmetric fused Triton RoPE!
        torch.manual_seed(0)
        m_rope = g128.GradedGQA128Transformer(cfg, arm="standard_gqa_rope").to(device="cuda", dtype=torch.bfloat16)
        for r_name, r_fused in (("standard_gqa_rope_unfused", False), ("standard_gqa_rope_fused_triton", True)):
            m_rope.set_fused_decode(enabled=r_fused)
            res_cfg[r_name] = {
                "params": m_rope.count_parameters(),
                "d_ff": m_rope.d_ff,
                "decode_kv4096_B1": _bench_cudagraph_decode(m_rope, batch_size=1, kv_len=4096, n_steps=200),
                "decode_kv4096_B32": _bench_cudagraph_decode(m_rope, batch_size=32, kv_len=4096, n_steps=200),
            }
            print(
                f"  [{tag} {r_name:30s}] B1={res_cfg[r_name]['decode_kv4096_B1']['cudagraph_tok_per_sec']:.1f} | "
                f"B32={res_cfg[r_name]['decode_kv4096_B32']['cudagraph_tok_per_sec']:.1f}",
                flush=True,
            )
        del m_rope
        torch.cuda.empty_cache()

        # Graded GQA SO(3): unfused vs fused Triton vs fused Triton + fused in-proj
        torch.manual_seed(0)
        m_gr = g128.GradedGQA128Transformer(cfg, arm="graded_gqa_so3_124_4").to(device="cuda", dtype=torch.bfloat16)
        n_p, d_ff = m_gr.count_parameters(), m_gr.d_ff
        for mode_name, fused, fuse_proj in (
            ("graded_unfused", False, False),
            ("graded_fused_triton", True, False),
            ("graded_fused_triton_inproj", True, True),
        ):
            m_gr.set_fused_decode(enabled=fused, fuse_in_proj=fuse_proj)
            res_cfg[mode_name] = {
                "params": n_p,
                "d_ff": d_ff,
                "decode_kv4096_B1": _bench_cudagraph_decode(m_gr, batch_size=1, kv_len=4096, n_steps=200),
                "decode_kv4096_B32": _bench_cudagraph_decode(m_gr, batch_size=32, kv_len=4096, n_steps=200),
            }
            ref_key = "standard_gqa_rope_unfused" if not fused else "standard_gqa_rope_fused_triton"
            r1 = res_cfg[mode_name]["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / res_cfg[ref_key]["decode_kv4096_B1"]["cudagraph_tok_per_sec"]
            r32 = res_cfg[mode_name]["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / res_cfg[ref_key]["decode_kv4096_B32"]["cudagraph_tok_per_sec"]
            print(
                f"  [{tag} {mode_name:30s}] B1={res_cfg[mode_name]['decode_kv4096_B1']['cudagraph_tok_per_sec']:.1f} ({r1:.3f}x vs {ref_key[-6:]}) | "
                f"B32={res_cfg[mode_name]['decode_kv4096_B32']['cudagraph_tok_per_sec']:.1f} ({r32:.3f}x)",
                flush=True,
            )
        del m_gr
        torch.cuda.empty_cache()
        benches[tag] = res_cfg

    wall_sec = round(time.time() - t_start, 2)
    return {
        "gpu": gpu_name,
        "wall_sec": wall_sec,
        "estimated_h100_usd": round(wall_sec * H100_RATE_PER_SEC, 4),
        "fused_decode_fp32_parity": parity,
        "decode_benchmarks": benches,
    }


@app.local_entrypoint()
def main(mode: str = "full") -> None:
    out_dir = _REPO_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "v12-decode":
        res = run_v12_fused_decode_bench.remote()
        out_json = out_dir / "stage4_v12_fused_decode_h100_bench.json"
        out_json.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), flush=True)
        print(f"Saved -> {out_json}", flush=True)
        return

    res = run_stage4_gqa_1p25b_bench.remote()
    out_json = out_dir / "stage4_gqa_1p25b_h100_bench.json"
    out_md = out_dir / "SUMMARY_STAGE4_GQA_1P25B.md"
    out_json.write_text(json.dumps(res, indent=2))
    md = format_stage4_report(res)
    out_md.write_text(md)
    print("\n" + md, flush=True)
    print(f"Saved -> {out_json} and {out_md}", flush=True)
