"""H100 Verification, Throughput (`>= 0.85x` RoPE Kill-Gate), & FP8 KV-Cache Audit for Role-Split Graded Fiber 124M.

Benchmarks on the EXACT same H100 container:
  1. Triton kernel precision (`cayley_quat_scan`, `graded_qkv_60_4`, `graded_out_64`) vs pure autograd
     across `T = 128, 300, 1024`, coherent-radial `T = 4096` vs fp64, and `T = 16,384` finite check.
  2. Live `124M` compiled `bf16` training throughput (`T = 1024`, `T = 4096`) and `CUDAGraph` `T = 1`
     decode (`B = 1`, `B = 32`, `KV = 1024`) head-to-head against `standard_rope` on the SAME H100!
  3. **FP8 (`float8_e4m3fn`) KV-Cache Survival Audit** across `T = 1k, 4k, 16k` comparing:
     - Content channels (NoPE Vault vs Abelian `SO(2)` vs Bounded-$S^3$ `SO(3)+1` gauge blocks), and
     - Dekker `60+4` monotonic damping channels (unscaled FP8 vs per-head scaled FP8 vs `bf16`).

Usage:
  modal run modal_graded_124m.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal

H100_RATE_PER_SEC = 4.29 / 3600.0

app = modal.App("gauge-rope-graded-124m-bench")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "triton", "numpy")
    .add_local_python_source("gauge_rope")
)


def _build_standard_rope_124m():
    """Exact 123.59M Paper-1 standard_rope baseline on the same H100 for zero-drift speed ratios."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from gauge_rope.gauge_124m import BPERMSNorm

    class StdRoPEAttn(nn.Module):
        def __init__(self, d_model: int = 768, n_heads: int = 12, rope_base: float = 10000.0):
            super().__init__()
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            H, Dh = self.n_heads, self.d_head
            qkv = self.qkv(x).view(B, T, 3, H, Dh)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            ang = pos * self.inv_freq.float().view(1, 1, 1, -1)
            cos, sin = torch.cos(ang).to(q.dtype), torch.sin(ang).to(q.dtype)
            q0, q1 = q[..., 0::2], q[..., 1::2]
            k0, k1 = k[..., 0::2], k[..., 1::2]
            q = torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).flatten(-2)
            k = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))

    class StdBlock(nn.Module):
        def __init__(self, d_model: int = 768, n_heads: int = 12, d_ff: int = 3072):
            super().__init__()
            self.norm1 = BPERMSNorm(d_model)
            self.attn = StdRoPEAttn(d_model, n_heads)
            self.norm2 = BPERMSNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_ff, bias=False),
                nn.GELU(approximate="tanh"),
                nn.Linear(d_ff, d_model, bias=False),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class StdRoPE124M(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok_emb = nn.Embedding(50304, 768)
            self.blocks = nn.ModuleList([StdBlock() for _ in range(12)])
            self.final_norm = BPERMSNorm(768)
            self.lm_head = nn.Linear(768, 50304, bias=False)
            self.lm_head.weight = self.tok_emb.weight

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            x = self.tok_emb(idx)
            for blk in self.blocks:
                x = blk(x)
            return self.lm_head(self.final_norm(x))

    return StdRoPE124M()


@app.function(image=image, gpu="H100", timeout=900)
def run_graded_h100_smoke_and_bench() -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from gauge_rope.graded_124m import (
        VALID_124M_GRADED_ARMS,
        GradedGauge124MConfig,
        GradedGaugeBPETransformer124M,
        _graded_out_64_fwd_op,
        _graded_qkv_60_4_fwd_op,
        fast_cayley_quat_scan,
    )
    from gauge_rope.layers import apply_rotary, quat_act_so3, quat_cayley2, quat_conj, sequential_quat_reference

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.time()
    device = torch.device("cuda")
    out: Dict[str, Any] = {"gpu": torch.cuda.get_device_name(0)}

    # =========================================================================
    # Stage 1: Triton Cayley-Quaternion Scan Fwd/Bwd + Coherent-Radial T=4096
    # =========================================================================
    print("[Stage 1] Verifying fused Triton cayley_quat_scan fwd/bwd...", flush=True)
    scan_errs: Dict[str, Any] = {}
    torch.manual_seed(0)
    for T in (128, 300, 1024):
        w_base = torch.randn(2, 4, 5, T, 3, device=device, dtype=torch.float32) * 0.7
        w1 = w_base.clone().requires_grad_(True)
        w2 = w_base.double().clone().requires_grad_(True)
        g1 = fast_cayley_quat_scan(w1)
        g2 = sequential_quat_reference(quat_cayley2(w2).permute(0, 1, 3, 2, 4)).permute(0, 1, 3, 2, 4)
        dg = torch.randn_like(g1)
        g1.backward(dg)
        g2.backward(dg.double())
        fwd_diff = (g1 - g2.float()).abs().max().item()
        bwd_diff = (w1.grad - w2.grad.float()).abs().max().item()
        bwd_rel = bwd_diff / max(1.0, w2.grad.float().abs().max().item())
        scan_errs[f"T{T}"] = {
            "fwd_max_diff": round(fwd_diff, 8),
            "bwd_max_diff": round(bwd_diff, 7),
            "bwd_rel_diff": round(bwd_rel, 8),
        }
        assert fwd_diff < 5e-5 and bwd_rel < 5e-5, f"Scan error too high at T={T}: {scan_errs[f'T{T}']}"

    # Coherent radial gradient stress test at T=4096 vs fp64 sequential
    w_r = torch.randn(1, 4, 5, 4096, 3, device=device, dtype=torch.float32) * 0.5
    w1 = w_r.clone().requires_grad_(True)
    w2 = w_r.double().clone().requires_grad_(True)
    g1 = fast_cayley_quat_scan(w1)
    g2 = sequential_quat_reference(quat_cayley2(w2).permute(0, 1, 3, 2, 4)).permute(0, 1, 3, 2, 4)
    dg_rad = g2.detach() * 3.0 + torch.randn_like(g2) * 0.1
    g1.backward(dg_rad.float())
    g2.backward(dg_rad)
    rad_fwd = (g1 - g2.float()).abs().max().item()
    rad_rel = (w1.grad - w2.grad.float()).abs().max().item() / max(1.0, w2.grad.float().abs().max().item())
    scan_errs["T4096_coherent_radial_vs_fp64"] = {"fwd_max_diff": round(rad_fwd, 7), "bwd_rel_diff": round(rad_rel, 7)}
    assert rad_fwd < 2e-4 and rad_rel < 5e-3, f"Coherent radial drift at T=4096: {rad_fwd}, {rad_rel}"
    out["scan_errs"] = scan_errs
    print("  Stage 1 PASS:", json.dumps(scan_errs), flush=True)

    # =========================================================================
    # Stage 2: Triton Role-Split QKV (60+4) & Out (64) Fwd/Bwd vs Autograd
    # =========================================================================
    print("[Stage 2] Verifying Triton graded QKV & Out kernels vs autograd...", flush=True)
    B, T, H, nv, na, nb = 2, 137, 12, 3, 5, 5
    hg = H - nv - na
    qkv = torch.randn(B, T, H, 184, device=device, dtype=torch.float32, requires_grad=True)
    gl = quat_cayley2(torch.randn(B, hg, nb, T, 3, device=device)).detach().requires_grad_(True)
    clk = torch.cumsum(torch.rand(B, H, T, device=device) * 0.8, dim=-1).detach().requires_grad_(True)
    lam = torch.cat([torch.zeros(nv, device=device), torch.linspace(0.002, 0.05, H - nv, device=device)]).detach().requires_grad_(True)
    inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))

    q_t, k_t, v_t = _graded_qkv_60_4_fwd_op(qkv, gl, clk, lam, inv_f, nv, na, nb, False)
    dq, dk, dv = torch.randn_like(q_t), torch.randn_like(k_t), torch.randn_like(v_t)
    (q_t * dq + k_t * dk + v_t * dv).sum().backward()

    # Pure PyTorch reference on GPU (via CPU-style autograd ops)
    qkv_r = qkv.detach().clone().requires_grad_(True)
    gl_r = gl.detach().clone().requires_grad_(True)
    clk_r = clk.detach().clone().requires_grad_(True)
    lam_r = lam.detach().clone().requires_grad_(True)

    q_in = qkv_r[..., :60].transpose(1, 2)
    k_in = qkv_r[..., 60:120].transpose(1, 2)
    v_in = qkv_r[..., 120:184].transpose(1, 2)
    qs, ks, vs = [], [], []
    sc_q = math.sqrt(64.0 / 60.0)
    s_bf = 181.0 / 64.0
    z_sc = 8.0 / s_bf
    for h in range(H):
        if h < nv:
            qs.append(F.pad(q_in[:, h] * sc_q, (0, 4)))
            ks.append(F.pad(k_in[:, h], (0, 4)))
            vs.append(v_in[:, h])
        else:
            zf = lam_r[h] * clk_r[:, h] * z_sc
            s_t = torch.full_like(zf, s_bf)
            z0 = torch.zeros_like(zf)
            qdec = torch.stack([-zf, s_t, z0, s_t], dim=-1)
            kdec = torch.stack([s_t, zf, s_t, z0], dim=-1)
            phi = clk_r[:, h].unsqueeze(-1) * inv_f.view(1, 1, 32)
            cp, sp = torch.cos(phi), torch.sin(phi)
            if h < nv + na:
                qs.append(torch.cat([apply_rotary(q_in[:, h], cp[..., :30], sp[..., :30]) * sc_q, qdec], dim=-1))
                ks.append(torch.cat([apply_rotary(k_in[:, h], cp[..., :30], sp[..., :30]), kdec], dim=-1))
                vs.append(apply_rotary(v_in[:, h], cp, -sp))
            else:
                hi = h - nv - na
                gl_inv = quat_conj(gl_r[:, hi].permute(0, 2, 1, 3))
                q_ab = apply_rotary(q_in[:, h, :, :40], cp[..., :20], sp[..., :20]) * sc_q
                k_ab = apply_rotary(k_in[:, h, :, :40], cp[..., :20], sp[..., :20])
                v_ab = apply_rotary(v_in[:, h, :, :40], cp[..., :20], -sp[..., :20])
                v_tl = apply_rotary(v_in[:, h, :, 60:64], cp[..., 30:32], -sp[..., 30:32])
                q_na = (quat_act_so3(gl_inv, q_in[:, h, :, 40:60].reshape(B, T, nb, 4)) * sc_q).reshape(B, T, 20)
                k_na = quat_act_so3(gl_inv, k_in[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                v_na = quat_act_so3(gl_inv, v_in[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                qs.append(torch.cat([q_ab, q_na, qdec], dim=-1))
                ks.append(torch.cat([k_ab, k_na, kdec], dim=-1))
                vs.append(torch.cat([v_ab, v_na, v_tl], dim=-1))
    q_r, k_r, v_r = torch.stack(qs, dim=1), torch.stack(ks, dim=1), torch.stack(vs, dim=1)
    (q_r * dq + k_r * dk + v_r * dv).sum().backward()

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return round((a - b).abs().max().item() / max(1.0, b.abs().max().item()), 7)

    out["qkv_errs"] = {
        "fwd_q_rel": _rel(q_t, q_r),
        "fwd_k_rel": _rel(k_t, k_r),
        "fwd_v_rel": _rel(v_t, v_r),
        "bwd_qkv_rel": _rel(qkv.grad, qkv_r.grad),
        "bwd_gl_rel": _rel(gl.grad, gl_r.grad),
        "bwd_c_rel": _rel(clk.grad, clk_r.grad),
        "bwd_lam_rel": _rel(lam.grad, lam_r.grad),
    }
    assert all(v < 2e-5 for v in out["qkv_errs"].values()), f"QKV kernel err: {out['qkv_errs']}"

    # Out kernel check
    x_o = torch.randn(B, H, T, 64, device=device, requires_grad=True)
    gl_o = quat_cayley2(torch.randn(B, hg, nb, T, 3, device=device)).detach().requires_grad_(True)
    clk_o = torch.cumsum(torch.rand(B, H, T, device=device) * 0.8, dim=-1).detach().requires_grad_(True)
    y_t = _graded_out_64_fwd_op(x_o, gl_o, clk_o, inv_f, nv, na, nb)
    dy = torch.randn_like(y_t)
    (y_t * dy).sum().backward()

    x_or = x_o.detach().clone().requires_grad_(True)
    gl_or = gl_o.detach().clone().requires_grad_(True)
    clk_or = clk_o.detach().clone().requires_grad_(True)
    ys = []
    for h in range(H):
        if h < nv:
            ys.append(x_or[:, h])
        else:
            phi = clk_or[:, h].unsqueeze(-1) * inv_f.view(1, 1, 32)
            cp, sp = torch.cos(phi), torch.sin(phi)
            if h < nv + na:
                ys.append(apply_rotary(x_or[:, h], cp, sp))
            else:
                hi = h - nv - na
                gl_t = gl_or[:, hi].permute(0, 2, 1, 3)
                y_ab = apply_rotary(x_or[:, h, :, :40], cp[..., :20], sp[..., :20])
                y_na = quat_act_so3(gl_t, x_or[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                y_tl = apply_rotary(x_or[:, h, :, 60:64], cp[..., 30:32], sp[..., 30:32])
                ys.append(torch.cat([y_ab, y_na, y_tl], dim=-1))
    y_r = torch.stack(ys, dim=2).reshape(B, T, H * 64)
    (y_r * dy).sum().backward()
    out["out_errs"] = {
        "fwd_y_rel": _rel(y_t, y_r),
        "bwd_x_rel": _rel(x_o.grad, x_or.grad),
        "bwd_gl_rel": _rel(gl_o.grad, gl_or.grad),
        "bwd_c_rel": _rel(clk_o.grad, clk_or.grad),
    }
    assert all(v < 2e-5 for v in out["out_errs"].values()), f"Out kernel err: {out['out_errs']}"
    print("  Stage 2 PASS:", json.dumps({"qkv": out["qkv_errs"], "out": out["out_errs"]}), flush=True)

    # =========================================================================
    # Stage 3: T=16,384 Finite Check + BF16 & FP8 (E4M3) KV-Cache Survival Audit
    # =========================================================================
    print("[Stage 3] Running T=16,384 stability + BF16 & FP8 KV-cache survival audit...", flush=True)
    cfg = GradedGauge124MConfig()
    m_audit = GradedGaugeBPETransformer124M(cfg, arm="split_graded_so2_so3_dekker_60_4").to(device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        idx_16k = torch.randint(0, 50304, (1, 16384), device=device)
        x_16k = m_audit.tok_emb(idx_16k)
        y_16k, _ = m_audit.blocks[0](x_16k)
        t16k_ok = bool(torch.isfinite(y_16k).all().item())
        assert t16k_ok

        # Compare fp32 vs bf16 vs fp8_e4m3fn KV caches across T = 1024, 4096, 16384 on layer 0
        attn0 = m_audit.blocks[0].attn
        fp8_audit: Dict[str, Any] = {}
        for T_kv in (1024, 4096, 16384):
            x_kv = m_audit.blocks[0].norm1(m_audit.tok_emb(torch.randint(0, 50304, (1, T_kv), device=device)))
            qkv_bf = attn0.qkv_compact(x_kv).view(1, T_kv, 12, 184)
            g_clk, g_na, _ = attn0._compute_clocks(x_kv)
            clk_kv = torch.cumsum(g_clk, dim=-1)
            gl_kv = fast_cayley_quat_scan(attn0._compute_omega_na(x_kv, g_na))

            # fp32 unsplit reference
            q32, k32, v32 = _graded_qkv_60_4_fwd_op(
                qkv_bf.float(), gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 3, 5, 5, False
            )
            # bf16 Dekker split
            q16, k16, v16 = _graded_qkv_60_4_fwd_op(
                qkv_bf, gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 3, 5, 5, True
            )

            # Attention output reference on final 64 queries (fast + exact across full 16k KV cache!)
            q32_q = q32[:, :, -64:, :]
            q16_q = q16[:, :, -64:, :].float()
            # Build causal mask for last 64 positions attending to 0..T_kv-1
            qi = torch.arange(T_kv - 64, T_kv, device=device).view(64, 1)
            ki = torch.arange(0, T_kv, device=device).view(1, T_kv)
            cmask = ki <= qi

            o_ref = F.scaled_dot_product_attention(q32_q, k32, v32, attn_mask=cmask)
            o_bf16 = F.scaled_dot_product_attention(q16_q, k16.float(), v16.float(), attn_mask=cmask)

            # FP8 quantization Mode A: naive unscaled E4M3 on full K/V (exposes Dekker dynamic-range sensitivity!)
            k_fp8_raw = k32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            v_fp8_raw = v32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            o_fp8_raw = F.scaled_dot_product_attention(q32_q, k_fp8_raw, v_fp8_raw, attn_mask=cmask)

            # FP8 quantization Mode B: hybrid FP8 content (ch 0..59 K, 0..63 V) + bf16 4-float Dekker tail
            # Tests bounded-S3 SO(3) + SO(2) + NoPE content channels in FP8 while keeping 6.25% Dekker tail in bf16
            k_fp8_hyb = k16.float().clone()
            k_fp8_hyb[..., :60] = k32[..., :60].clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            o_fp8_hyb = F.scaled_dot_product_attention(q16_q, k_fp8_hyb, v_fp8_raw, attn_mask=cmask)

            def _role_cos(o_test: torch.Tensor) -> Dict[str, float]:
                return {
                    "vault_nope": round(F.cosine_similarity(o_ref[:, :3], o_test[:, :3], dim=-1).mean().item(), 6),
                    "abelian_so2": round(F.cosine_similarity(o_ref[:, 3:8], o_test[:, 3:8], dim=-1).mean().item(), 6),
                    "graded_so3_blocks": round(
                        F.cosine_similarity(o_ref[:, 8:, :, 40:60], o_test[:, 8:, :, 40:60], dim=-1).mean().item(), 6
                    ),
                    "all_heads": round(F.cosine_similarity(o_ref, o_test, dim=-1).mean().item(), 6),
                }

            fp8_audit[f"T{T_kv}"] = {
                "max_abs_dekker_z": round(float(k32[:, 3:, :, 61].abs().max().item()), 2),
                "bf16_dekker_cos": _role_cos(o_bf16),
                "fp8_raw_all_cos": _role_cos(o_fp8_raw),
                "fp8_content_bf16_dekker_cos": _role_cos(o_fp8_hyb),
            }
    out["t16k_finite"] = t16k_ok
    out["fp8_kv_audit"] = fp8_audit
    print("  Stage 3 PASS (FP8 audit):", json.dumps(fp8_audit), flush=True)
    del m_audit
    torch.cuda.empty_cache()

    # =========================================================================
    # Stage 4: Live H100 124M Compiled Training Speed & CUDAGraph Decode Bench
    # =========================================================================
    print("[Stage 4] Benchmarking 124M compiled training & CUDAGraph decode vs standard_rope...", flush=True)

    def _bench_train(model: torch.nn.Module, B_sz: int, T_sz: int, n_warm: int = 8, n_iter: int = 25) -> float:
        x_in = torch.randint(0, 50304, (B_sz, T_sz), device=device)
        y_tg = torch.randint(0, 50304, (B_sz, T_sz), device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
        for _ in range(n_warm):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                res = model(x_in)
                logits = res[0] if isinstance(res, tuple) else res
                loss = F.cross_entropy(logits.view(-1, 50304), y_tg.view(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_iter):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                res = model(x_in)
                logits = res[0] if isinstance(res, tuple) else res
                loss = F.cross_entropy(logits.view(-1, 50304), y_tg.view(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        return round((B_sz * T_sz * n_iter) / dt, 1)

    def _bench_cudagraph_decode(model: GradedGaugeBPETransformer124M, B_sz: int, kv_len: int = 1024) -> float:
        model.eval()
        with torch.no_grad():
            cache = model.allocate_kv_cache(B_sz, kv_len + 8, device, torch.bfloat16)
            pre = torch.randint(0, 50304, (B_sz, kv_len), device=device)
            _ = model.forward_with_kv_cache(pre, cache, start_pos=0)
            tok = torch.randint(0, 50304, (B_sz, 1), device=device)
            # Warmup
            for _ in range(5):
                _ = model.forward_with_kv_cache(tok, cache, start_pos=kv_len)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = model.forward_with_kv_cache(tok, cache, start_pos=kv_len)
            torch.cuda.synchronize()
            n_steps = 100
            t0 = time.time()
            for _ in range(n_steps):
                g.replay()
            torch.cuda.synchronize()
            dt = time.time() - t0
            return round((B_sz * n_steps) / dt, 1)

    bench: Dict[str, Any] = {}

    # 4a. Same-GPU standard_rope reference (B=32, T=1024 and B=8, T=4096)
    m_rope = _build_standard_rope_124m().to(device=device, dtype=torch.bfloat16)
    rope_params = sum(p.numel() for p in m_rope.parameters())
    m_rope_c = torch.compile(m_rope)
    rope_t1k = _bench_train(m_rope_c, B_sz=32, T_sz=1024)
    rope_t4k = _bench_train(m_rope_c, B_sz=8, T_sz=4096)
    bench["standard_rope_ref"] = {
        "params": rope_params,
        "compiled_tok_s_T1024": rope_t1k,
        "compiled_tok_s_T4096": rope_t4k,
    }
    print(f"  standard_rope_ref: T1k={rope_t1k:.1f} tok/s, T4k={rope_t4k:.1f} tok/s", flush=True)
    del m_rope, m_rope_c
    torch.cuda.empty_cache()

    # 4b. Both Role-Split Graded Fiber 124M arms
    for arm in VALID_124M_GRADED_ARMS:
        m = GradedGaugeBPETransformer124M(cfg, arm=arm).to(device=device, dtype=torch.bfloat16)
        params = m.count_parameters()
        d_ff = m.d_ff
        cg_b1 = _bench_cudagraph_decode(m, B_sz=1, kv_len=1024)
        cg_b32 = _bench_cudagraph_decode(m, B_sz=32, kv_len=1024)
        m.train()
        m_c = torch.compile(m)
        tok_1k = _bench_train(m_c, B_sz=32, T_sz=1024)
        tok_4k = _bench_train(m_c, B_sz=8, T_sz=4096)
        bench[arm] = {
            "params": params,
            "d_ff": d_ff,
            "quat_chains_per_layer": cfg.n_na_blocks * (cfg.n_heads - cfg.n_vault - cfg.n_abelian),
            "compiled_tok_s_T1024": tok_1k,
            "compiled_tok_s_T4096": tok_4k,
            "ratio_vs_same_gpu_rope_T1024": round(tok_1k / rope_t1k, 4),
            "ratio_vs_same_gpu_rope_T4096": round(tok_4k / rope_t4k, 4),
            "cudagraph_B1_tok_s": cg_b1,
            "cudagraph_B32_tok_s": cg_b32,
        }
        print(f"  {arm}: {json.dumps(bench[arm])}", flush=True)
        del m, m_c
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t_start, 2)
    out["h100_124m_bench"] = bench
    out["elapsed_sec"] = elapsed
    out["est_usd"] = round(elapsed * H100_RATE_PER_SEC, 4)
    return out


@app.local_entrypoint()
def main(out: str = "results/h100_graded_124m_bench.json") -> None:
    res = run_graded_h100_smoke_and_bench.remote()
    out_path = _REPO_DIR / out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\n[Modal H100] Saved -> {out_path} (elapsed={res['elapsed_sec']}s, est=${res['est_usd']})")
    print(json.dumps(res, indent=2))
