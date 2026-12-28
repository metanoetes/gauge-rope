"""124M-Scale (`12L, d=768, H=12, d_head=64`) Role-Split Graded Fiber Gauge Transformer (`60+4` Dekker FA3).

Solves both the Gate-G4 bandpass collapse and the `0.62x` H100 throughput bottleneck of uniform 192-chain
`gauge_124m.py` while preserving 100% unmodified Hopper cuDNN FlashAttention-3 (`is_causal=True`) and
write-once immutable KV caches:

1. **Role-Split Head & Block Fiber Partition (`H = 12`, `d_head = 64`, `9.6x` Fewer Quaternion Chains):**
   - **Vault Heads (`h = 0..2`, `N_VAULT = 3`):** Pure NoPE (`Phi = 0`, `lambda = 0`, zero scans, zero drift;
     recovers Paper 1 Audio Arm-8 long-range untouched recall & supports `vault_mscale` temperature scaling).
   - **Abelian Helical Heads (`h = 3..7`, `N_ABELIAN = 5`):** Pure Paper-1 `SO(2)` rotary + `60+4` Dekker
     double-`bf16` helical damping (`0` quaternion scans, hard-zero `eps = 0` on `h = 3..4` for exact G4 bandpass,
     discourse + syntactic rulers on `h = 5..7`).
   - **Non-Abelian Graded Heads (`h = 8..11`, `N_GRADED = 4`):**
     - Blocks `0..9` (`ch 0..39`, `20` pairs) & V/Out block `15` (`ch 60..63`): pure Paper-1 `SO(2)` rotary.
     - Blocks `10..14` (`ch 40..59`, `5` 4D blocks): **Pure Zero-Base `SO(3)+1`** (`omega_base == 0`,
       zero Larmor precession, zero `theta_b` commutator collapse) with **conformal `quat_cayley2`** fused
       directly into the Triton associative scan load & backward apply (`192 -> 20` chains/layer, ~10 MB L2-resident).
     - Q/K block `15` (`ch 60..63`): `60+4` Dekker double-`bf16` helical damping.

2. **Fused Triton Kernels & Engineering Hardening (Preserving All Pass #1-#6 Fixes):**
   - `gauge_graded::cayley_quat_scan_fwd` / `bwd`: fuses `quat_cayley2(omega)` and its exact 5-op analytical VJP
     straight into the 2-level `tl.associative_scan` kernel (zero trig, zero `rsqrt`, never materializes `u` in HBM!).
   - `gauge_graded::qkv_60_4_fwd` / `bwd` & `out_64_fwd` / `bwd`: single-pass CTA-uniform head dispatch
     (`Vault` copy / `Abelian` 2D rotary / `Graded` 20-pair `SO(2)` + 5-block `SO(3)+1`), sequential Q->K->V
     backward stages to eliminate LLVM register spilling, contiguous backward `register_fake` + CPU fallbacks
     for `torch.library.opcheck(..., test_utils="ALL")` and `torch.compile(fullgraph=True)`.
   - Lossless `fp32` preservation of `inv_freq` and clock/damping parameters (`p.data` + `p.grad.data`) across
     `_apply`, inline EMA grids (zero global cache mode-poisoning), and `fp16` autocast guard after `qkv_compact`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge_124m import (
    BPERMSNorm,
    Q_SCALE_60_TO_64,
    S_BF16_64,
    Z_SCALE_64,
    chunked_ema_prev_scan_124m,
)
from .layers import (
    apply_rotary,
    log_quat_cayley,
    quat_act_so3,
    quat_cayley2,
    quat_conj,
    quat_exp,
    quat_mul,
    quat_normalize,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Fused Conformal Quaternion Cayley (`quat_cayley2`) + Parallel Quaternion Scan
# ---------------------------------------------------------------------------


def _parallel_quat_scan_unit(u_nct4: torch.Tensor) -> torch.Tensor:
    """Exact Kogge-Stone scan on flattened `(N_CHAINS, T, 4)` unit quaternions."""
    T = u_nct4.shape[1]
    g = quat_normalize(u_nct4.float())
    step = 1
    while step < T:
        g_hi = quat_normalize(quat_mul(g[:, step:], g[:, :-step]))
        g = torch.cat([g[:, :step], g_hi], dim=1)
        step <<= 1
    return g


if HAS_TRITON:

    @triton.jit
    def _qmul_combine_rev(a0, a1, a2, a3, b0, b1, b2, b3):
        """Left-product combine: combine(older=a, newer=b) = b (*) a, renormalized to unit length."""
        r0 = b0 * a0 - b1 * a1 - b2 * a2 - b3 * a3
        r1 = b0 * a1 + b1 * a0 + b2 * a3 - b3 * a2
        r2 = b0 * a2 - b1 * a3 + b2 * a0 + b3 * a1
        r3 = b0 * a3 + b1 * a2 - b2 * a1 + b3 * a0
        inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
        return r0 * inv_n, r1 * inv_n, r2 * inv_n, r3 * inv_n

    @triton.jit
    def _add3_combine(a1, a2, a3, b1, b2, b3):
        return a1 + b1, a2 + b2, a3 + b3

    @triton.jit
    def _qmul_inline(a0, a1, a2, a3, b0, b1, b2, b3):
        return (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        )

    @triton.jit
    def _qact_so3_inline(g0, g1, g2, g3, v0, v1, v2, v3):
        """Evaluate g (*) v (*) g* in registers (SO(3)+1 action)."""
        t0, t1, t2, t3 = _qmul_inline(g0, g1, g2, g3, v0, v1, v2, v3)
        return _qmul_inline(t0, t1, t2, t3, g0, -g1, -g2, -g3)

    @triton.jit
    def _cayley_chunk_scan_fwd_kernel(
        W_ptr,
        P_ptr,
        M_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Stage 1: Fused `quat_cayley2(omega)` + intra-chunk associative quaternion prefix scan.

        W_ptr: `(N_CHAINS, T, 3)` fp32 Lie-algebra increments (never materializes `u` in HBM!).
        Writes intra-chunk prefix `P` `(N_CHAINS, T, 4)` and chunk totals `M` `(N_CHAINS, N_CHUNKS, 4)`.
        """
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base3 = (chain * T + offs_t) * 3
        base4 = (chain * T + offs_t) * 4

        w1 = tl.load(W_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)

        # Conformal Quaternion Cayley Cay_H(w/2): u = ((1 - r^2/4)/(1 + r^2/4), w/(1 + r^2/4)) -> exact unit norm!
        # For masked positions (w=0), yields identity (1, 0, 0, 0).
        r2_q = 0.25 * (w1 * w1 + w2 * w2 + w3 * w3)
        inv_d = 1.0 / (1.0 + r2_q)
        u0 = (1.0 - r2_q) * inv_d
        u1 = w1 * inv_d
        u2 = w2 * inv_d
        u3 = w3 * inv_d

        p0, p1, p2, p3 = tl.associative_scan((u0, u1, u2, u3), axis=0, combine_fn=_qmul_combine_rev)

        tl.store(P_ptr + base4 + 0, p0, mask=mask)
        tl.store(P_ptr + base4 + 1, p1, mask=mask)
        tl.store(P_ptr + base4 + 2, p2, mask=mask)
        tl.store(P_ptr + base4 + 3, p3, mask=mask)

        is_last = tl.arange(0, BLOCK_T) == (BLOCK_T - 1)
        m_off = (chain * N_CHUNKS + chunk) * 4
        tl.store(M_ptr + m_off + 0, tl.sum(tl.where(is_last, p0, 0.0), axis=0))
        tl.store(M_ptr + m_off + 1, tl.sum(tl.where(is_last, p1, 0.0), axis=0))
        tl.store(M_ptr + m_off + 2, tl.sum(tl.where(is_last, p2, 0.0), axis=0))
        tl.store(M_ptr + m_off + 3, tl.sum(tl.where(is_last, p3, 0.0), axis=0))

    @triton.jit
    def _cayley_inter_chunk_apply_kernel(
        P_ptr,
        E_ptr,
        G_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Stage 3: Apply exclusive chunk entry orientation E_{chunk-1} to intra-chunk prefix P."""
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4

        p0 = tl.load(P_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        p1 = tl.load(P_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        p2 = tl.load(P_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        p3 = tl.load(P_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        if chunk == 0:
            g0, g1, g2, g3 = p0, p1, p2, p3
        else:
            e_off = (chain * N_CHUNKS + (chunk - 1)) * 4
            e0 = tl.load(E_ptr + e_off + 0).to(tl.float32)
            e1 = tl.load(E_ptr + e_off + 1).to(tl.float32)
            e2 = tl.load(E_ptr + e_off + 2).to(tl.float32)
            e3 = tl.load(E_ptr + e_off + 3).to(tl.float32)
            r0, r1, r2, r3 = _qmul_inline(p0, p1, p2, p3, e0, e1, e2, e3)
            inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
            g0, g1, g2, g3 = r0 * inv_n, r1 * inv_n, r2 * inv_n, r3 * inv_n

        tl.store(G_ptr + base4 + 0, g0, mask=mask)
        tl.store(G_ptr + base4 + 1, g1, mask=mask)
        tl.store(G_ptr + base4 + 2, g2, mask=mask)
        tl.store(G_ptr + base4 + 3, g3, mask=mask)

    @triton.jit
    def _cayley_bwd_chunk_revsum_kernel(
        G_ptr,
        DG_ptr,
        R_ptr,
        M_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Backward Stage 1: Intra-chunk reverse cumsum of exact su(2)-projected Im(G* (*) dG)."""
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4
        base3 = (chain * T + offs_t) * 3

        g0 = tl.load(G_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        dg0 = tl.load(DG_ptr + base4 + 0, mask=mask, other=0.0).to(tl.float32)
        dg1 = tl.load(DG_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        dg2 = tl.load(DG_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        dg3 = tl.load(DG_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        t1 = tl.where(mask, g0 * dg1 - g1 * dg0 - g2 * dg3 + g3 * dg2, 0.0)
        t2 = tl.where(mask, g0 * dg2 + g1 * dg3 - g2 * dg0 - g3 * dg1, 0.0)
        t3 = tl.where(mask, g0 * dg3 - g1 * dg2 + g2 * dg1 - g3 * dg0, 0.0)

        r1, r2, r3 = tl.associative_scan((t1, t2, t3), axis=0, combine_fn=_add3_combine, reverse=True)
        tl.store(R_ptr + base3 + 0, r1, mask=mask)
        tl.store(R_ptr + base3 + 1, r2, mask=mask)
        tl.store(R_ptr + base3 + 2, r3, mask=mask)

        m_off = (chain * N_CHUNKS + chunk) * 3
        tl.store(M_ptr + m_off + 0, tl.sum(t1, axis=0))
        tl.store(M_ptr + m_off + 1, tl.sum(t2, axis=0))
        tl.store(M_ptr + m_off + 2, tl.sum(t3, axis=0))

    @triton.jit
    def _cayley_bwd_apply_kernel(
        W_ptr,
        G_ptr,
        R_ptr,
        SUF_ptr,
        DW_ptr,
        T,
        N_CHUNKS,
        HAS_SUFFIX: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Backward Stage 3: Combine suffix + exact Lie-group adjoint + fused `quat_cayley2` VJP."""
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = (chunk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        mask = offs_t < T
        base4 = (chain * T + offs_t) * 4
        base3 = (chain * T + offs_t) * 3

        s1 = tl.load(R_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(R_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(R_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)
        if HAS_SUFFIX:
            suf_off = (chain * N_CHUNKS + chunk) * 3
            s1 = s1 + tl.load(SUF_ptr + suf_off + 0).to(tl.float32)
            s2 = s2 + tl.load(SUF_ptr + suf_off + 1).to(tl.float32)
            s3 = s3 + tl.load(SUF_ptr + suf_off + 2).to(tl.float32)

        g0 = tl.load(G_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        g1 = tl.load(G_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)

        # adj = G_t (*) (0, s1, s2, s3)
        a0 = -g1 * s1 - g2 * s2 - g3 * s3
        a1 = g0 * s1 + g2 * s3 - g3 * s2
        a2 = g0 * s2 - g1 * s3 + g3 * s1
        a3 = g0 * s3 + g1 * s2 - g2 * s1

        offs_prev = tl.maximum(offs_t - 1, 0)
        mask_prev = (offs_t > 0) & mask
        prev4 = (chain * T + offs_prev) * 4
        gp0 = tl.load(G_ptr + prev4 + 0, mask=mask_prev, other=1.0).to(tl.float32)
        gp1 = tl.load(G_ptr + prev4 + 1, mask=mask_prev, other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + prev4 + 2, mask=mask_prev, other=0.0).to(tl.float32)
        gp3 = tl.load(G_ptr + prev4 + 3, mask=mask_prev, other=0.0).to(tl.float32)

        # du = adj (*) G_{t-1}*
        du0 = a0 * gp0 + a1 * gp1 + a2 * gp2 + a3 * gp3
        du1 = -a0 * gp1 + a1 * gp0 - a2 * gp3 + a3 * gp2
        du2 = -a0 * gp2 + a1 * gp3 + a2 * gp0 - a3 * gp1
        du3 = -a0 * gp3 - a1 * gp2 + a2 * gp1 + a3 * gp0

        # Fused exact quat_cayley2 VJP:
        # domega_k = inv_d * du_k - inv_d^2 * (du0 + 0.5 * <du_{1:3}, w>) * w_k
        w1 = tl.load(W_ptr + base3 + 0, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + base3 + 1, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + base3 + 2, mask=mask, other=0.0).to(tl.float32)
        inv_d = 1.0 / (1.0 + 0.25 * (w1 * w1 + w2 * w2 + w3 * w3))
        coeff = inv_d * inv_d * (du0 + 0.5 * (du1 * w1 + du2 * w2 + du3 * w3))

        tl.store(DW_ptr + base3 + 0, inv_d * du1 - coeff * w1, mask=mask)
        tl.store(DW_ptr + base3 + 1, inv_d * du2 - coeff * w2, mask=mask)
        tl.store(DW_ptr + base3 + 2, inv_d * du3 - coeff * w3, mask=mask)


@torch.library.custom_op("gauge_graded::cayley_quat_scan_fwd", mutates_args=())
def _cayley_quat_scan_fwd_op(omega_bht3: torch.Tensor) -> torch.Tensor:
    """Fused `quat_cayley2(omega)` + causal unit-quaternion left-product scan on `(..., T, 3)` -> `(..., T, 4)`."""
    orig_shape = omega_bht3.shape
    T = orig_shape[-2]
    out_shape = orig_shape[:-1] + (4,)
    w_flat = omega_bht3.float().contiguous().view(-1, T, 3)
    N = w_flat.shape[0]

    if HAS_TRITON and w_flat.is_cuda and T >= 32:
        BLOCK_T = 128
        n_chunks = (T + BLOCK_T - 1) // BLOCK_T
        p_buf = torch.empty((N, T, 4), dtype=torch.float32, device=w_flat.device)
        m_buf = torch.empty((N, n_chunks, 4), dtype=torch.float32, device=w_flat.device)
        _cayley_chunk_scan_fwd_kernel[(N, n_chunks)](
            w_flat, p_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        if n_chunks == 1:
            return p_buf.view(out_shape)
        e_buf = _parallel_quat_scan_unit(m_buf).contiguous()
        g_out = torch.empty_like(p_buf)
        _cayley_inter_chunk_apply_kernel[(N, n_chunks)](
            p_buf, e_buf, g_out, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        return g_out.view(out_shape)

    u_flat = quat_cayley2(w_flat)
    return _parallel_quat_scan_unit(u_flat).view(out_shape).contiguous()


@_cayley_quat_scan_fwd_op.register_fake
def _(omega_bht3: torch.Tensor) -> torch.Tensor:
    return omega_bht3.new_empty(omega_bht3.shape[:-1] + (4,), dtype=torch.float32)


@torch.library.custom_op("gauge_graded::cayley_quat_scan_bwd", mutates_args=())
def _cayley_quat_scan_bwd_op(
    omega_in: torch.Tensor, g: torch.Tensor, grad_g: torch.Tensor
) -> torch.Tensor:
    """Exact O(T) Lie-group reverse-cumsum + fused `quat_cayley2` VJP backward."""
    orig_shape = omega_in.shape
    T = orig_shape[-2]
    if HAS_TRITON and omega_in.is_cuda and T >= 32:
        w_flat = omega_in.float().contiguous().view(-1, T, 3)
        g_flat = g.float().contiguous().view(-1, T, 4)
        dg_flat = grad_g.float().contiguous().view(-1, T, 4)
        N = w_flat.shape[0]
        BLOCK_T = 128
        n_chunks = (T + BLOCK_T - 1) // BLOCK_T
        r_buf = torch.empty((N, T, 3), dtype=torch.float32, device=w_flat.device)
        m_buf = torch.empty((N, n_chunks, 3), dtype=torch.float32, device=w_flat.device)
        _cayley_bwd_chunk_revsum_kernel[(N, n_chunks)](
            g_flat, dg_flat, r_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        if n_chunks > 1:
            m_shift = torch.cat([m_buf[:, 1:, :], torch.zeros_like(m_buf[:, :1, :])], dim=1)
            suf_buf = torch.flip(torch.cumsum(torch.flip(m_shift, dims=[1]), dim=1), dims=[1]).contiguous()
            has_suf = True
        else:
            suf_buf = m_buf
            has_suf = False
        dw_flat = torch.empty_like(w_flat)
        _cayley_bwd_apply_kernel[(N, n_chunks)](
            w_flat, g_flat, r_buf, suf_buf, dw_flat, T=T, N_CHUNKS=n_chunks, HAS_SUFFIX=has_suf, BLOCK_T=BLOCK_T
        )
        return dw_flat.view(orig_shape).to(omega_in.dtype).contiguous()

    # Exact fp32/fp64 analytical CPU fallback
    work_dt = torch.float64 if omega_in.dtype == torch.float64 else torch.float32
    w_f = omega_in.to(work_dt)
    g_f = g.to(work_dt)
    dg_f = grad_g.to(work_dt)

    terms_raw = quat_mul(quat_conj(g_f), dg_f)
    terms = torch.cat([torch.zeros_like(terms_raw[..., :1]), terms_raw[..., 1:]], dim=-1)
    s_rev = torch.flip(torch.cumsum(torch.flip(terms, dims=[-2]), dim=-2), dims=[-2])
    adj = quat_mul(g_f, s_rev)

    ident = torch.zeros_like(g_f[..., :1, :])
    ident[..., 0] = 1.0
    g_prev = torch.cat([ident, g_f[..., :-1, :]], dim=-2)
    du = quat_mul(adj, quat_conj(g_prev))

    inv_d = 1.0 / (1.0 + 0.25 * (w_f * w_f).sum(dim=-1, keepdim=True))
    dot_dw = (du[..., 1:] * w_f).sum(dim=-1, keepdim=True)
    dw = inv_d * du[..., 1:] - (inv_d * inv_d) * (du[..., :1] + 0.5 * dot_dw) * w_f
    return dw.to(omega_in.dtype).contiguous()


@_cayley_quat_scan_bwd_op.register_fake
def _(omega_in: torch.Tensor, g: torch.Tensor, grad_g: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(omega_in, memory_format=torch.contiguous_format)


def _cayley_scan_setup(ctx: Any, inputs: Tuple[torch.Tensor], output: torch.Tensor) -> None:
    (omega_in,) = inputs
    ctx.save_for_backward(omega_in, output)


def _cayley_scan_bwd(ctx: Any, grad_g: torch.Tensor) -> torch.Tensor:
    omega_in, g = ctx.saved_tensors
    return _cayley_quat_scan_bwd_op(omega_in, g, grad_g)


_cayley_quat_scan_fwd_op.register_autograd(_cayley_scan_bwd, setup_context=_cayley_scan_setup)


def fast_cayley_quat_scan(omega_bhb4t3: torch.Tensor) -> torch.Tensor:
    """Fused `torch.compile`-safe `quat_cayley2` + parallel quaternion scan on `(..., T, 3)` -> `(..., T, 4)`."""
    return _cayley_quat_scan_fwd_op(omega_bhb4t3)


# ---------------------------------------------------------------------------
# 2. Single-Pass Role-Split Graded QKV (`60+4` Dekker) & Output (`64`) Ops
# ---------------------------------------------------------------------------
# Head roles for `H = N_VAULT + N_ABELIAN + N_GRADED` (`d_head = 64`):
#   - `0 .. N_VAULT-1`:               Vault (`Phi = 0`, optional linear Dekker `60+4` when `VAULT_DEKKER=True`, zero trig/quats)
#   - `N_VAULT .. N_VAULT+N_AB-1`:    Pure Paper-1 Abelian `SO(2)` (pairs 0..29 QK, 0..31 V) + Dekker 60+4
#   - `N_VAULT+N_AB .. H-1`:          Graded Fiber (`1 <= N_NA_BLOCKS <= 15`, `AB_PAIRS = 30 - 2 * N_NA_BLOCKS`):
#       * If `AB_PAIRS > 0`: pairs `0..AB_PAIRS-1` QK/V + pairs `30..31` V/Out use `SO(2)`; blocks use `SO(3)+1`
#       * If `AB_PAIRS == 0` (`N_NA_BLOCKS == 15`, 100% head-pure): ZERO Role-3 `SO(2)` trig; all `ch 0..59` are
#         `15 x SO(3)+1`, `ch 60..63` QK are `60+4` Dekker, `ch 60..63` V/Out are raw pass-through copy.


if HAS_TRITON:

    @triton.jit
    def _graded_qkv_60_4_fwd_kernel(
        QKV_ptr,
        GL_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        T,
        H: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        N_NA_BLOCKS: tl.constexpr,
        NA_LANES: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        SPLIT_BF16: tl.constexpr,
        VAULT_DEKKER: tl.constexpr,
        BLOCK_T: tl.constexpr,
        ROTATE_NA_V: tl.constexpr = True,
        N_NA_V_HEADS: tl.constexpr = 16,
    ):
        """CTA-uniform role-split forward QKV + 60+4 Dekker assembly (`d_head = 64`)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        in_row = ((b * T + offs_t64[:, None]) * H + h) * 184
        out_row = ((b * H + h) * T + offs_t64[:, None]) * 64

        offs_p = tl.arange(0, 32).to(tl.int64)
        qk_off = 2 * offs_p[None, :]
        is_content_qk = offs_p[None, :] < 30

        # --- Role 1: Vault (h < N_VAULT) -> zero trig, zero quats; optional linear Dekker 60+4 ---
        if h < N_VAULT:
            q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

            if VAULT_DEKKER:
                c_off = (b * H + h) * T + offs_t64
                c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                lam = tl.load(LAM_ptr + h).to(tl.float32)
                z_full = (lam * c) * z_scale
                if SPLIT_BF16:
                    z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                    z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
                else:
                    z_hi = z_full
                    z_lo = tl.zeros_like(z_full)
                is_hi_pair = offs_p[None, :] == 30
                z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])
                tl.store(Q_ptr + out_row + qk_off, tl.where(is_content_qk, q0 * scale_q, -z_pair), mask=mask)
                tl.store(Q_ptr + out_row + qk_off + 1, tl.where(is_content_qk, q1 * scale_q, s_bf16), mask=mask)
                tl.store(K_ptr + out_row + qk_off, tl.where(is_content_qk, k0, s_bf16), mask=mask)
                tl.store(K_ptr + out_row + qk_off + 1, tl.where(is_content_qk, k1, z_pair), mask=mask)
            else:
                tl.store(Q_ptr + out_row + qk_off, tl.where(is_content_qk, q0 * scale_q, 0.0), mask=mask)
                tl.store(Q_ptr + out_row + qk_off + 1, tl.where(is_content_qk, q1 * scale_q, 0.0), mask=mask)
                tl.store(K_ptr + out_row + qk_off, tl.where(is_content_qk, k0, 0.0), mask=mask)
                tl.store(K_ptr + out_row + qk_off + 1, tl.where(is_content_qk, k1, 0.0), mask=mask)
            tl.store(V_ptr + out_row + qk_off, v0, mask=mask)
            tl.store(V_ptr + out_row + qk_off + 1, v1, mask=mask)
        else:
            # Shared clock + Dekker coordinates for Abelian and Graded heads
            c_off = (b * H + h) * T + offs_t64
            c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + h).to(tl.float32)
            z_full = (lam * c) * z_scale
            if SPLIT_BF16:
                z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
            else:
                z_hi = z_full
                z_lo = tl.zeros_like(z_full)
            is_hi_pair = offs_p[None, :] == 30
            z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])

            # --- Role 2: Pure Paper-1 Abelian SO(2) + 60+4 Dekker ---
            if h < (N_VAULT + N_ABELIAN):
                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask, other=0.0).to(tl.float32)
                v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

                qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
                qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
                kc0 = k0 * cos_p - k1 * sin_p
                kc1 = k0 * sin_p + k1 * cos_p
                vy0 = v0 * cos_p + v1 * sin_p
                vy1 = -v0 * sin_p + v1 * cos_p

                tl.store(Q_ptr + out_row + qk_off, tl.where(is_content_qk, qc0, -z_pair), mask=mask)
                tl.store(Q_ptr + out_row + qk_off + 1, tl.where(is_content_qk, qc1, s_bf16), mask=mask)
                tl.store(K_ptr + out_row + qk_off, tl.where(is_content_qk, kc0, s_bf16), mask=mask)
                tl.store(K_ptr + out_row + qk_off + 1, tl.where(is_content_qk, kc1, z_pair), mask=mask)
                tl.store(V_ptr + out_row + qk_off, vy0, mask=mask)
                tl.store(V_ptr + out_row + qk_off + 1, vy1, mask=mask)
            else:
                # --- Role 3: Non-Abelian Graded Fiber (or 100% Pure SO(3)+1 when AB_PAIRS == 0) ---
                AB_PAIRS: tl.constexpr = 30 - 2 * N_NA_BLOCKS
                NA_START_CH: tl.constexpr = 2 * AB_PAIRS
                is_dekker = offs_p[None, :] >= 30

                if AB_PAIRS > 0:
                    freq = tl.load(F_ptr + offs_p).to(tl.float32)
                    phi = c[:, None] * freq[None, :]
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)

                    is_ab_qk = offs_p[None, :] < AB_PAIRS
                    is_ab_v = is_ab_qk | is_dekker
                    mask_ab_qk_store = mask & (is_ab_qk | is_dekker)
                    mask_ab_v_store = mask & is_ab_v

                    q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_ab_qk, other=0.0).to(tl.float32)
                    q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_ab_qk, other=0.0).to(tl.float32)
                    k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_ab_qk, other=0.0).to(tl.float32)
                    k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_ab_qk, other=0.0).to(tl.float32)
                    v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask_ab_v_store, other=0.0).to(tl.float32)
                    v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask_ab_v_store, other=0.0).to(tl.float32)

                    qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
                    qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
                    kc0 = k0 * cos_p - k1 * sin_p
                    kc1 = k0 * sin_p + k1 * cos_p
                    vy0 = v0 * cos_p + v1 * sin_p
                    vy1 = -v0 * sin_p + v1 * cos_p

                    tl.store(Q_ptr + out_row + qk_off, tl.where(is_ab_qk, qc0, -z_pair), mask=mask_ab_qk_store)
                    tl.store(Q_ptr + out_row + qk_off + 1, tl.where(is_ab_qk, qc1, s_bf16), mask=mask_ab_qk_store)
                    tl.store(K_ptr + out_row + qk_off, tl.where(is_ab_qk, kc0, s_bf16), mask=mask_ab_qk_store)
                    tl.store(K_ptr + out_row + qk_off + 1, tl.where(is_ab_qk, kc1, z_pair), mask=mask_ab_qk_store)
                    tl.store(V_ptr + out_row + qk_off, vy0, mask=mask_ab_v_store)
                    tl.store(V_ptr + out_row + qk_off + 1, vy1, mask=mask_ab_v_store)
                else:
                    # 100% Head-Pure SO(3)+1: zero SO(2) trig; Dekker Q/K on ch 60..63, raw copy V on ch 60..63
                    mask_dek = mask & is_dekker
                    s_tile = tl.zeros([BLOCK_T, 32], dtype=tl.float32) + s_bf16
                    tl.store(Q_ptr + out_row + qk_off, -z_pair, mask=mask_dek)
                    tl.store(Q_ptr + out_row + qk_off + 1, s_tile, mask=mask_dek)
                    tl.store(K_ptr + out_row + qk_off, s_tile, mask=mask_dek)
                    tl.store(K_ptr + out_row + qk_off + 1, z_pair, mask=mask_dek)
                    v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask_dek, other=0.0).to(tl.float32)
                    v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask_dek, other=0.0).to(tl.float32)
                    tl.store(V_ptr + out_row + qk_off, v0, mask=mask_dek)
                    tl.store(V_ptr + out_row + qk_off + 1, v1, mask=mask_dek)

                # Pass B: N_NA_BLOCKS Non-Abelian SO(3)+1 blocks (ch NA_START_CH..59)
                H_NA = H - N_VAULT - N_ABELIAN
                h_na = h - (N_VAULT + N_ABELIAN)
                offs_nb = tl.arange(0, NA_LANES).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < N_NA_BLOCKS)
                ch_nb = NA_START_CH + offs_nb[None, :] * 4

                g_off = (((b * H_NA + h_na) * N_NA_BLOCKS + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                # Q inverse SO(3) sandwich g* (*) q (*) g
                nq0 = tl.load(QKV_ptr + in_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nq1 = tl.load(QKV_ptr + in_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nq2 = tl.load(QKV_ptr + in_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nq3 = tl.load(QKV_ptr + in_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                qr0, qr1, qr2, qr3 = _qact_so3_inline(g0, -g1, -g2, -g3, nq0, nq1, nq2, nq3)
                tl.store(Q_ptr + out_row + ch_nb + 0, qr0 * scale_q, mask=mask_nb)
                tl.store(Q_ptr + out_row + ch_nb + 1, qr1 * scale_q, mask=mask_nb)
                tl.store(Q_ptr + out_row + ch_nb + 2, qr2 * scale_q, mask=mask_nb)
                tl.store(Q_ptr + out_row + ch_nb + 3, qr3 * scale_q, mask=mask_nb)

                # K inverse SO(3) sandwich
                nk0 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nk1 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nk2 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nk3 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                kr0, kr1, kr2, kr3 = _qact_so3_inline(g0, -g1, -g2, -g3, nk0, nk1, nk2, nk3)
                tl.store(K_ptr + out_row + ch_nb + 0, kr0, mask=mask_nb)
                tl.store(K_ptr + out_row + ch_nb + 1, kr1, mask=mask_nb)
                tl.store(K_ptr + out_row + ch_nb + 2, kr2, mask=mask_nb)
                tl.store(K_ptr + out_row + ch_nb + 3, kr3, mask=mask_nb)

                # V inverse SO(3) sandwich (full QKV, Q/K-only, or per-head 4-role hybrid h_na < N_NA_V_HEADS)
                nv0 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nv1 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nv2 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nv3 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                if ROTATE_NA_V:
                    if h_na < N_NA_V_HEADS:
                        vr0, vr1, vr2, vr3 = _qact_so3_inline(g0, -g1, -g2, -g3, nv0, nv1, nv2, nv3)
                        tl.store(V_ptr + out_row + ch_nb + 0, vr0, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 1, vr1, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 2, vr2, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 3, vr3, mask=mask_nb)
                    else:
                        tl.store(V_ptr + out_row + ch_nb + 0, nv0, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 1, nv1, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 2, nv2, mask=mask_nb)
                        tl.store(V_ptr + out_row + ch_nb + 3, nv3, mask=mask_nb)
                else:
                    tl.store(V_ptr + out_row + ch_nb + 0, nv0, mask=mask_nb)
                    tl.store(V_ptr + out_row + ch_nb + 1, nv1, mask=mask_nb)
                    tl.store(V_ptr + out_row + ch_nb + 2, nv2, mask=mask_nb)
                    tl.store(V_ptr + out_row + ch_nb + 3, nv3, mask=mask_nb)

    @triton.jit
    def _graded_qkv_60_4_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        QKV_ptr,
        GL_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        DQKV_ptr,
        DGL_ptr,
        DC_ptr,
        DLAM_ptr,
        T,
        H: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        N_NA_BLOCKS: tl.constexpr,
        NA_LANES: tl.constexpr,
        scale_q,
        z_scale,
        VAULT_DEKKER: tl.constexpr,
        BLOCK_T: tl.constexpr,
        ROTATE_NA_V: tl.constexpr = True,
        N_NA_V_HEADS: tl.constexpr = 16,
    ):
        """Exact CTA-uniform role-split backward for `_graded_qkv_60_4_fwd_kernel`."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        in_row = ((b * T + offs_t64[:, None]) * H + h) * 184
        out_row = ((b * H + h) * T + offs_t64[:, None]) * 64
        c_off = (b * H + h) * T + offs_t64

        offs_p = tl.arange(0, 32).to(tl.int64)
        qk_off = 2 * offs_p[None, :]
        is_content_qk = offs_p[None, :] < 30
        is_hi_pair = offs_p[None, :] == 30

        # --- Role 1: Vault ---
        if h < N_VAULT:
            dq0 = tl.load(DQ_ptr + out_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32) * scale_q
            dq1 = tl.load(DQ_ptr + out_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32) * scale_q
            dk0 = tl.load(DK_ptr + out_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            dk1 = tl.load(DK_ptr + out_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            dv0 = tl.load(DV_ptr + out_row + qk_off, mask=mask, other=0.0).to(tl.float32)
            dv1 = tl.load(DV_ptr + out_row + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

            tl.store(DQKV_ptr + in_row + qk_off, dq0, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + in_row + qk_off + 1, dq1, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + in_row + 60 + qk_off, dk0, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + in_row + 60 + qk_off + 1, dk1, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + in_row + 120 + qk_off, dv0, mask=mask)
            tl.store(DQKV_ptr + in_row + 120 + qk_off + 1, dv1, mask=mask)
            if VAULT_DEKKER:
                c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                lam = tl.load(LAM_ptr + h).to(tl.float32)
                dq_d = tl.load(DQ_ptr + out_row + qk_off, mask=mask & is_hi_pair, other=0.0).to(tl.float32)
                dk_d = tl.load(DK_ptr + out_row + qk_off + 1, mask=mask & is_hi_pair, other=0.0).to(tl.float32)
                dz_t = tl.sum(tl.where(is_hi_pair & mask, -dq_d + dk_d, 0.0), axis=1)
                tl.store(DC_ptr + c_off, dz_t * (lam * z_scale), mask=mask_t)
                tl.atomic_add(DLAM_ptr + h, tl.sum(dz_t * c * z_scale, axis=0))
            else:
                tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)
        else:
            c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + h).to(tl.float32)

            # --- Role 2: Pure Paper-1 Abelian SO(2) + 60+4 Dekker ---
            if h < (N_VAULT + N_ABELIAN):
                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                dqy0 = tl.load(DQ_ptr + out_row + qk_off, mask=mask, other=0.0).to(tl.float32)
                dqy1 = tl.load(DQ_ptr + out_row + qk_off + 1, mask=mask, other=0.0).to(tl.float32)
                dky0 = tl.load(DK_ptr + out_row + qk_off, mask=mask, other=0.0).to(tl.float32)
                dky1 = tl.load(DK_ptr + out_row + qk_off + 1, mask=mask, other=0.0).to(tl.float32)
                dvy0 = tl.load(DV_ptr + out_row + qk_off, mask=mask, other=0.0).to(tl.float32)
                dvy1 = tl.load(DV_ptr + out_row + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

                q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask, other=0.0).to(tl.float32)
                v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask, other=0.0).to(tl.float32)

                qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
                qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
                dq0 = (dqy0 * cos_p + dqy1 * sin_p) * scale_q
                dq1 = (-dqy0 * sin_p + dqy1 * cos_p) * scale_q

                ky0 = k0 * cos_p - k1 * sin_p
                ky1 = k0 * sin_p + k1 * cos_p
                dk0 = dky0 * cos_p + dky1 * sin_p
                dk1 = -dky0 * sin_p + dky1 * cos_p

                vy0 = v0 * cos_p + v1 * sin_p
                vy1 = -v0 * sin_p + v1 * cos_p
                dv0 = dvy0 * cos_p - dvy1 * sin_p
                dv1 = dvy0 * sin_p + dvy1 * cos_p

                tl.store(DQKV_ptr + in_row + qk_off, dq0, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + in_row + qk_off + 1, dq1, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + in_row + 60 + qk_off, dk0, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + in_row + 60 + qk_off + 1, dk1, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + in_row + 120 + qk_off, dv0, mask=mask)
                tl.store(DQKV_ptr + in_row + 120 + qk_off + 1, dv1, mask=mask)

                dphi_qk = tl.where(
                    is_content_qk & mask,
                    ((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq[None, :],
                    0.0,
                )
                dphi_v = tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
                dz_t = tl.sum(tl.where(is_hi_pair & mask, -dqy0 + dky1, 0.0), axis=1)

                tl.store(DC_ptr + c_off, tl.sum(dphi_qk + dphi_v, axis=1) + dz_t * (lam * z_scale), mask=mask_t)
                tl.atomic_add(DLAM_ptr + h, tl.sum(dz_t * c * z_scale, axis=0))
            else:
                # --- Role 3: Non-Abelian Graded Fiber ---
                AB_PAIRS: tl.constexpr = 30 - 2 * N_NA_BLOCKS
                NA_START_CH: tl.constexpr = 2 * AB_PAIRS
                is_dekker = offs_p[None, :] >= 30

                if AB_PAIRS > 0:
                    freq = tl.load(F_ptr + offs_p).to(tl.float32)
                    phi = c[:, None] * freq[None, :]
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)

                    is_ab_qk = offs_p[None, :] < AB_PAIRS
                    is_ab_v = is_ab_qk | is_dekker
                    mask_ab_qk = mask & is_ab_qk
                    mask_ab_v = mask & is_ab_v

                    dqy0 = tl.load(DQ_ptr + out_row + qk_off, mask=mask & (is_ab_qk | is_dekker), other=0.0).to(tl.float32)
                    dqy1 = tl.load(DQ_ptr + out_row + qk_off + 1, mask=mask & (is_ab_qk | is_dekker), other=0.0).to(tl.float32)
                    dky0 = tl.load(DK_ptr + out_row + qk_off, mask=mask & (is_ab_qk | is_dekker), other=0.0).to(tl.float32)
                    dky1 = tl.load(DK_ptr + out_row + qk_off + 1, mask=mask & (is_ab_qk | is_dekker), other=0.0).to(tl.float32)
                    dvy0 = tl.load(DV_ptr + out_row + qk_off, mask=mask_ab_v, other=0.0).to(tl.float32)
                    dvy1 = tl.load(DV_ptr + out_row + qk_off + 1, mask=mask_ab_v, other=0.0).to(tl.float32)

                    q0 = tl.load(QKV_ptr + in_row + qk_off, mask=mask_ab_qk, other=0.0).to(tl.float32)
                    q1 = tl.load(QKV_ptr + in_row + qk_off + 1, mask=mask_ab_qk, other=0.0).to(tl.float32)
                    k0 = tl.load(QKV_ptr + in_row + 60 + qk_off, mask=mask_ab_qk, other=0.0).to(tl.float32)
                    k1 = tl.load(QKV_ptr + in_row + 60 + qk_off + 1, mask=mask_ab_qk, other=0.0).to(tl.float32)
                    v0 = tl.load(QKV_ptr + in_row + 120 + qk_off, mask=mask_ab_v, other=0.0).to(tl.float32)
                    v1 = tl.load(QKV_ptr + in_row + 120 + qk_off + 1, mask=mask_ab_v, other=0.0).to(tl.float32)

                    qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
                    qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
                    dq0 = (dqy0 * cos_p + dqy1 * sin_p) * scale_q
                    dq1 = (-dqy0 * sin_p + dqy1 * cos_p) * scale_q

                    ky0 = k0 * cos_p - k1 * sin_p
                    ky1 = k0 * sin_p + k1 * cos_p
                    dk0 = dky0 * cos_p + dky1 * sin_p
                    dk1 = -dky0 * sin_p + dky1 * cos_p

                    vy0 = v0 * cos_p + v1 * sin_p
                    vy1 = -v0 * sin_p + v1 * cos_p
                    dv0 = dvy0 * cos_p - dvy1 * sin_p
                    dv1 = dvy0 * sin_p + dvy1 * cos_p

                    tl.store(DQKV_ptr + in_row + qk_off, dq0, mask=mask_ab_qk)
                    tl.store(DQKV_ptr + in_row + qk_off + 1, dq1, mask=mask_ab_qk)
                    tl.store(DQKV_ptr + in_row + 60 + qk_off, dk0, mask=mask_ab_qk)
                    tl.store(DQKV_ptr + in_row + 60 + qk_off + 1, dk1, mask=mask_ab_qk)
                    tl.store(DQKV_ptr + in_row + 120 + qk_off, dv0, mask=mask_ab_v)
                    tl.store(DQKV_ptr + in_row + 120 + qk_off + 1, dv1, mask=mask_ab_v)

                    dphi_qk = tl.where(
                        mask_ab_qk,
                        ((dqy1 * qy0 - dqy0 * qy1) + (dky1 * ky0 - dky0 * ky1)) * freq[None, :],
                        0.0,
                    )
                    dphi_v = tl.where(mask_ab_v, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
                    dz_t = tl.sum(tl.where(is_hi_pair & mask, -dqy0 + dky1, 0.0), axis=1)

                    tl.store(DC_ptr + c_off, tl.sum(dphi_qk + dphi_v, axis=1) + dz_t * (lam * z_scale), mask=mask_t)
                    tl.atomic_add(DLAM_ptr + h, tl.sum(dz_t * c * z_scale, axis=0))
                else:
                    # 100% Head-Pure SO(3)+1: Dekker STE on ch 60..63 Q/K, raw copy on ch 60..63 V, zero SO(2) trig
                    mask_dek = mask & is_dekker
                    dqy0 = tl.load(DQ_ptr + out_row + qk_off, mask=mask_dek, other=0.0).to(tl.float32)
                    dky1 = tl.load(DK_ptr + out_row + qk_off + 1, mask=mask_dek, other=0.0).to(tl.float32)
                    dvy0 = tl.load(DV_ptr + out_row + qk_off, mask=mask_dek, other=0.0).to(tl.float32)
                    dvy1 = tl.load(DV_ptr + out_row + qk_off + 1, mask=mask_dek, other=0.0).to(tl.float32)
                    tl.store(DQKV_ptr + in_row + 120 + qk_off, dvy0, mask=mask_dek)
                    tl.store(DQKV_ptr + in_row + 120 + qk_off + 1, dvy1, mask=mask_dek)
                    dz_t = tl.sum(tl.where(is_hi_pair & mask, -dqy0 + dky1, 0.0), axis=1)
                    tl.store(DC_ptr + c_off, dz_t * (lam * z_scale), mask=mask_t)
                    tl.atomic_add(DLAM_ptr + h, tl.sum(dz_t * c * z_scale, axis=0))

                # Pass B: N_NA_BLOCKS Non-Abelian SO(3)+1 blocks (sequential Q -> K -> V to minimize register pressure)
                H_NA = H - N_VAULT - N_ABELIAN
                h_na = h - (N_VAULT + N_ABELIAN)
                offs_nb = tl.arange(0, NA_LANES).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < N_NA_BLOCKS)
                ch_nb = NA_START_CH + offs_nb[None, :] * 4

                g_off = (((b * H_NA + h_na) * N_NA_BLOCKS + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                # Stage B1: Q
                ndq0 = tl.load(DQ_ptr + out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                ndq1 = tl.load(DQ_ptr + out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                ndq2 = tl.load(DQ_ptr + out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                ndq3 = tl.load(DQ_ptr + out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                gq0, gq1, gq2, gq3 = _qact_so3_inline(g0, g1, g2, g3, ndq0, ndq1, ndq2, ndq3)
                tl.store(DQKV_ptr + in_row + ch_nb + 0, gq0, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + ch_nb + 1, gq1, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + ch_nb + 2, gq2, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + ch_nb + 3, gq3, mask=mask_nb)

                nq0 = tl.load(QKV_ptr + in_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nq1 = tl.load(QKV_ptr + in_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nq2 = tl.load(QKV_ptr + in_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nq3 = tl.load(QKV_ptr + in_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                nqy0, nqy1, nqy2, nqy3 = _qact_so3_inline(g0, -g1, -g2, -g3, nq0, nq1, nq2, nq3)
                l0, l1, l2, l3 = _qmul_inline(nqy0, nqy1, nqy2, nqy3, ndq0, -ndq1, -ndq2, -ndq3)
                r0, r1, r2, r3 = _qmul_inline(nqy0, -nqy1, -nqy2, -nqy3, ndq0, ndq1, ndq2, ndq3)
                a0, a1, a2, a3 = l0 + r0, l1 + r1, l2 + r2, l3 + r3

                # Stage B2: K
                ndk0 = tl.load(DK_ptr + out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                ndk1 = tl.load(DK_ptr + out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                ndk2 = tl.load(DK_ptr + out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                ndk3 = tl.load(DK_ptr + out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                gk0, gk1, gk2, gk3 = _qact_so3_inline(g0, g1, g2, g3, ndk0, ndk1, ndk2, ndk3)
                tl.store(DQKV_ptr + in_row + 60 + ch_nb + 0, gk0, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + 60 + ch_nb + 1, gk1, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + 60 + ch_nb + 2, gk2, mask=mask_nb)
                tl.store(DQKV_ptr + in_row + 60 + ch_nb + 3, gk3, mask=mask_nb)

                nk0 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nk1 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nk2 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nk3 = tl.load(QKV_ptr + in_row + 60 + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                nky0, nky1, nky2, nky3 = _qact_so3_inline(g0, -g1, -g2, -g3, nk0, nk1, nk2, nk3)
                kl0, kl1, kl2, kl3 = _qmul_inline(nky0, nky1, nky2, nky3, ndk0, -ndk1, -ndk2, -ndk3)
                kr0, kr1, kr2, kr3 = _qmul_inline(nky0, -nky1, -nky2, -nky3, ndk0, ndk1, ndk2, ndk3)
                a0, a1, a2, a3 = a0 + kl0 + kr0, a1 + kl1 + kr1, a2 + kl2 + kr2, a3 + kl3 + kr3

                # Stage B3: V (full QKV, Q/K-only, or per-head 4-role hybrid h_na < N_NA_V_HEADS)
                ndv0 = tl.load(DV_ptr + out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                ndv1 = tl.load(DV_ptr + out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                ndv2 = tl.load(DV_ptr + out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                ndv3 = tl.load(DV_ptr + out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                if ROTATE_NA_V:
                    if h_na < N_NA_V_HEADS:
                        gv0, gv1, gv2, gv3 = _qact_so3_inline(g0, g1, g2, g3, ndv0, ndv1, ndv2, ndv3)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 0, gv0, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 1, gv1, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 2, gv2, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 3, gv3, mask=mask_nb)

                        nv0 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                        nv1 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        nv2 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        nv3 = tl.load(QKV_ptr + in_row + 120 + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                        nvy0, nvy1, nvy2, nvy3 = _qact_so3_inline(g0, -g1, -g2, -g3, nv0, nv1, nv2, nv3)
                        vl0, vl1, vl2, vl3 = _qmul_inline(nvy0, nvy1, nvy2, nvy3, ndv0, -ndv1, -ndv2, -ndv3)
                        vr0, vr1, vr2, vr3 = _qmul_inline(nvy0, -nvy1, -nvy2, -nvy3, ndv0, ndv1, ndv2, ndv3)
                        dg0, dg1, dg2, dg3 = _qmul_inline(
                            g0, g1, g2, g3, a0 + vl0 + vr0, a1 + vl1 + vr1, a2 + vl2 + vr2, a3 + vl3 + vr3
                        )
                        tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)
                    else:
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 0, ndv0, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 1, ndv1, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 2, ndv2, mask=mask_nb)
                        tl.store(DQKV_ptr + in_row + 120 + ch_nb + 3, ndv3, mask=mask_nb)
                        dg0, dg1, dg2, dg3 = _qmul_inline(g0, g1, g2, g3, a0, a1, a2, a3)
                        tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)
                else:
                    tl.store(DQKV_ptr + in_row + 120 + ch_nb + 0, ndv0, mask=mask_nb)
                    tl.store(DQKV_ptr + in_row + 120 + ch_nb + 1, ndv1, mask=mask_nb)
                    tl.store(DQKV_ptr + in_row + 120 + ch_nb + 2, ndv2, mask=mask_nb)
                    tl.store(DQKV_ptr + in_row + 120 + ch_nb + 3, ndv3, mask=mask_nb)
                    dg0, dg1, dg2, dg3 = _qmul_inline(g0, g1, g2, g3, a0, a1, a2, a3)
                    tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)

    @triton.jit
    def _graded_out_64_fwd_kernel(
        X_ptr,
        GL_ptr,
        C_ptr,
        F_ptr,
        Y_ptr,
        T,
        H: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        N_NA_BLOCKS: tl.constexpr,
        NA_LANES: tl.constexpr,
        BLOCK_T: tl.constexpr,
        ROTATE_NA_V: tl.constexpr = True,
        N_NA_V_HEADS: tl.constexpr = 16,
    ):
        """CTA-uniform role-split output un-rotation + transpose (B,H,T,64) -> (B,T,H*64)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        in_row = ((b * H + h) * T + offs_t64[:, None]) * 64
        out_row = ((b * T + offs_t64[:, None]) * H + h) * 64
        offs_p = tl.arange(0, 32).to(tl.int64)
        p_off = 2 * offs_p[None, :]

        # --- Role 1: Vault ---
        if h < N_VAULT:
            x0 = tl.load(X_ptr + in_row + p_off, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(Y_ptr + out_row + p_off, x0, mask=mask)
            tl.store(Y_ptr + out_row + p_off + 1, x1, mask=mask)
        else:
            # --- Role 2: Pure Paper-1 Abelian SO(2) ---
            if h < (N_VAULT + N_ABELIAN):
                c = tl.load(C_ptr + (b * H + h) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)
                x0 = tl.load(X_ptr + in_row + p_off, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(Y_ptr + out_row + p_off, x0 * cos_p - x1 * sin_p, mask=mask)
                tl.store(Y_ptr + out_row + p_off + 1, x0 * sin_p + x1 * cos_p, mask=mask)
            else:
                # --- Role 3: Non-Abelian Graded Fiber ---
                AB_PAIRS: tl.constexpr = 30 - 2 * N_NA_BLOCKS
                NA_START_CH: tl.constexpr = 2 * AB_PAIRS
                if AB_PAIRS > 0:
                    c = tl.load(C_ptr + (b * H + h) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
                    freq = tl.load(F_ptr + offs_p).to(tl.float32)
                    phi = c[:, None] * freq[None, :]
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)
                    is_ab_out = (offs_p[None, :] < AB_PAIRS) | (offs_p[None, :] >= 30)
                    mask_ab = mask & is_ab_out
                    x0 = tl.load(X_ptr + in_row + p_off, mask=mask_ab, other=0.0).to(tl.float32)
                    x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask_ab, other=0.0).to(tl.float32)
                    tl.store(Y_ptr + out_row + p_off, x0 * cos_p - x1 * sin_p, mask=mask_ab)
                    tl.store(Y_ptr + out_row + p_off + 1, x0 * sin_p + x1 * cos_p, mask=mask_ab)
                else:
                    # 100% Head-Pure SO(3)+1: raw copy ch 60..63, zero SO(2) trig
                    mask_dek = mask & (offs_p[None, :] >= 30)
                    x0 = tl.load(X_ptr + in_row + p_off, mask=mask_dek, other=0.0).to(tl.float32)
                    x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask_dek, other=0.0).to(tl.float32)
                    tl.store(Y_ptr + out_row + p_off, x0, mask=mask_dek)
                    tl.store(Y_ptr + out_row + p_off + 1, x1, mask=mask_dek)

                H_NA = H - N_VAULT - N_ABELIAN
                h_na = h - (N_VAULT + N_ABELIAN)
                offs_nb = tl.arange(0, NA_LANES).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < N_NA_BLOCKS)
                ch_nb = NA_START_CH + offs_nb[None, :] * 4

                nx0 = tl.load(X_ptr + in_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nx1 = tl.load(X_ptr + in_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nx2 = tl.load(X_ptr + in_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nx3 = tl.load(X_ptr + in_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                if ROTATE_NA_V:
                    if h_na < N_NA_V_HEADS:
                        g_off = (((b * H_NA + h_na) * N_NA_BLOCKS + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                        g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                        g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)
                        ny0, ny1, ny2, ny3 = _qact_so3_inline(g0, g1, g2, g3, nx0, nx1, nx2, nx3)
                        tl.store(Y_ptr + out_row + ch_nb + 0, ny0, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 1, ny1, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 2, ny2, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 3, ny3, mask=mask_nb)
                    else:
                        tl.store(Y_ptr + out_row + ch_nb + 0, nx0, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 1, nx1, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 2, nx2, mask=mask_nb)
                        tl.store(Y_ptr + out_row + ch_nb + 3, nx3, mask=mask_nb)
                else:
                    tl.store(Y_ptr + out_row + ch_nb + 0, nx0, mask=mask_nb)
                    tl.store(Y_ptr + out_row + ch_nb + 1, nx1, mask=mask_nb)
                    tl.store(Y_ptr + out_row + ch_nb + 2, nx2, mask=mask_nb)
                    tl.store(Y_ptr + out_row + ch_nb + 3, nx3, mask=mask_nb)

    @triton.jit
    def _graded_out_64_bwd_kernel(
        DY_ptr,
        X_ptr,
        GL_ptr,
        C_ptr,
        F_ptr,
        DX_ptr,
        DGL_ptr,
        DC_ptr,
        T,
        H: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        N_NA_BLOCKS: tl.constexpr,
        NA_LANES: tl.constexpr,
        BLOCK_T: tl.constexpr,
        ROTATE_NA_V: tl.constexpr = True,
        N_NA_V_HEADS: tl.constexpr = 16,
    ):
        """Exact CTA-uniform role-split backward for `_graded_out_64_fwd_kernel`."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        in_row = ((b * H + h) * T + offs_t64[:, None]) * 64
        out_row = ((b * T + offs_t64[:, None]) * H + h) * 64
        c_off = (b * H + h) * T + offs_t64
        offs_p = tl.arange(0, 32).to(tl.int64)
        p_off = 2 * offs_p[None, :]

        # --- Role 1: Vault ---
        if h < N_VAULT:
            dy0 = tl.load(DY_ptr + out_row + p_off, mask=mask, other=0.0).to(tl.float32)
            dy1 = tl.load(DY_ptr + out_row + p_off + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(DX_ptr + in_row + p_off, dy0, mask=mask)
            tl.store(DX_ptr + in_row + p_off + 1, dy1, mask=mask)
            tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)
        else:
            # --- Role 2: Pure Paper-1 Abelian SO(2) ---
            if h < (N_VAULT + N_ABELIAN):
                c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                x0 = tl.load(X_ptr + in_row + p_off, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask, other=0.0).to(tl.float32)
                dy0 = tl.load(DY_ptr + out_row + p_off, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + out_row + p_off + 1, mask=mask, other=0.0).to(tl.float32)

                y0 = x0 * cos_p - x1 * sin_p
                y1 = x0 * sin_p + x1 * cos_p
                tl.store(DX_ptr + in_row + p_off, dy0 * cos_p + dy1 * sin_p, mask=mask)
                tl.store(DX_ptr + in_row + p_off + 1, -dy0 * sin_p + dy1 * cos_p, mask=mask)
                dphi = tl.where(mask, (dy1 * y0 - dy0 * y1) * freq[None, :], 0.0)
                tl.store(DC_ptr + c_off, tl.sum(dphi, axis=1), mask=mask_t)
            else:
                # --- Role 3: Non-Abelian Graded Fiber ---
                AB_PAIRS: tl.constexpr = 30 - 2 * N_NA_BLOCKS
                NA_START_CH: tl.constexpr = 2 * AB_PAIRS
                if AB_PAIRS > 0:
                    c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                    freq = tl.load(F_ptr + offs_p).to(tl.float32)
                    phi = c[:, None] * freq[None, :]
                    cos_p = tl.cos(phi)
                    sin_p = tl.sin(phi)

                    is_ab_out = (offs_p[None, :] < AB_PAIRS) | (offs_p[None, :] >= 30)
                    mask_ab = mask & is_ab_out
                    x0 = tl.load(X_ptr + in_row + p_off, mask=mask_ab, other=0.0).to(tl.float32)
                    x1 = tl.load(X_ptr + in_row + p_off + 1, mask=mask_ab, other=0.0).to(tl.float32)
                    dy0 = tl.load(DY_ptr + out_row + p_off, mask=mask_ab, other=0.0).to(tl.float32)
                    dy1 = tl.load(DY_ptr + out_row + p_off + 1, mask=mask_ab, other=0.0).to(tl.float32)

                    y0 = x0 * cos_p - x1 * sin_p
                    y1 = x0 * sin_p + x1 * cos_p
                    tl.store(DX_ptr + in_row + p_off, dy0 * cos_p + dy1 * sin_p, mask=mask_ab)
                    tl.store(DX_ptr + in_row + p_off + 1, -dy0 * sin_p + dy1 * cos_p, mask=mask_ab)
                    dphi = tl.where(mask_ab, (dy1 * y0 - dy0 * y1) * freq[None, :], 0.0)
                    tl.store(DC_ptr + c_off, tl.sum(dphi, axis=1), mask=mask_t)
                else:
                    mask_dek = mask & (offs_p[None, :] >= 30)
                    dy0 = tl.load(DY_ptr + out_row + p_off, mask=mask_dek, other=0.0).to(tl.float32)
                    dy1 = tl.load(DY_ptr + out_row + p_off + 1, mask=mask_dek, other=0.0).to(tl.float32)
                    tl.store(DX_ptr + in_row + p_off, dy0, mask=mask_dek)
                    tl.store(DX_ptr + in_row + p_off + 1, dy1, mask=mask_dek)
                    tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)

                H_NA = H - N_VAULT - N_ABELIAN
                h_na = h - (N_VAULT + N_ABELIAN)
                offs_nb = tl.arange(0, NA_LANES).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < N_NA_BLOCKS)
                ch_nb = NA_START_CH + offs_nb[None, :] * 4

                g_off = (((b * H_NA + h_na) * N_NA_BLOCKS + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                ndy0 = tl.load(DY_ptr + out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                ndy1 = tl.load(DY_ptr + out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                ndy2 = tl.load(DY_ptr + out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                ndy3 = tl.load(DY_ptr + out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                if ROTATE_NA_V:
                    if h_na < N_NA_V_HEADS:
                        g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                        g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                        nx0 = tl.load(X_ptr + in_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                        nx1 = tl.load(X_ptr + in_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        nx2 = tl.load(X_ptr + in_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        nx3 = tl.load(X_ptr + in_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)

                        dx0, dx1, dx2, dx3 = _qact_so3_inline(g0, -g1, -g2, -g3, ndy0, ndy1, ndy2, ndy3)
                        tl.store(DX_ptr + in_row + ch_nb + 0, dx0, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 1, dx1, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 2, dx2, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 3, dx3, mask=mask_nb)

                        ny0, ny1, ny2, ny3 = _qact_so3_inline(g0, g1, g2, g3, nx0, nx1, nx2, nx3)
                        l0, l1, l2, l3 = _qmul_inline(ndy0, ndy1, ndy2, ndy3, ny0, -ny1, -ny2, -ny3)
                        r0, r1, r2, r3 = _qmul_inline(ndy0, -ndy1, -ndy2, -ndy3, ny0, ny1, ny2, ny3)
                        dg0, dg1, dg2, dg3 = _qmul_inline(l0 + r0, l1 + r1, l2 + r2, l3 + r3, g0, g1, g2, g3)
                        tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)
                    else:
                        tl.store(DX_ptr + in_row + ch_nb + 0, ndy0, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 1, ndy1, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 2, ndy2, mask=mask_nb)
                        tl.store(DX_ptr + in_row + ch_nb + 3, ndy3, mask=mask_nb)
                        z_tile = tl.zeros([BLOCK_T, NA_LANES], dtype=tl.float32)
                        tl.store(DGL_ptr + g_off + 0, z_tile, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 1, z_tile, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 2, z_tile, mask=mask_nb)
                        tl.store(DGL_ptr + g_off + 3, z_tile, mask=mask_nb)
                else:
                    tl.store(DX_ptr + in_row + ch_nb + 0, ndy0, mask=mask_nb)
                    tl.store(DX_ptr + in_row + ch_nb + 1, ndy1, mask=mask_nb)
                    tl.store(DX_ptr + in_row + ch_nb + 2, ndy2, mask=mask_nb)
                    tl.store(DX_ptr + in_row + ch_nb + 3, ndy3, mask=mask_nb)
                    z_tile = tl.zeros([BLOCK_T, NA_LANES], dtype=tl.float32)
                    tl.store(DGL_ptr + g_off + 0, z_tile, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 1, z_tile, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 2, z_tile, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 3, z_tile, mask=mask_nb)


@torch.library.custom_op("gauge_graded::qkv_60_4_fwd", mutates_args=())
def _graded_qkv_60_4_fwd_op(
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    split_bf16: bool,
    vault_dekker: bool = False,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Role-split forward QKV + 60+4 Dekker assembly (`Vault` NoPE/Dekker / `Abelian` SO(2) / `Graded` SO(2)+SO(3))."""
    B, T, H, _ = qkv_compact.shape
    if not (1 <= n_na_blocks <= 15):
        raise ValueError(f"n_na_blocks must be in [1, 15], got {n_na_blocks}")
    if n_vault < 0 or n_abelian < 0 or (n_vault + n_abelian) > H:
        raise ValueError(f"Invalid head split n_vault={n_vault}, n_abelian={n_abelian} for H={H}")
    h_na_start = n_vault + n_abelian
    h_na = H - h_na_start
    eff_v_heads = (h_na if rotate_na_v else 0) if n_na_v_heads < 0 else min(h_na, max(0, n_na_v_heads))
    eff_rot_v = eff_v_heads > 0
    na_lanes = 8 if n_na_blocks <= 8 else 16
    if HAS_TRITON and qkv_compact.is_cuda:
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        lam_c = lambdas_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        q_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        k_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        v_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        BLOCK_T = 32
        _graded_qkv_60_4_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            qkv_c,
            gl_c,
            c_c,
            lam_c,
            f_c,
            q_out,
            k_out,
            v_out,
            T=T,
            H=H,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            N_NA_BLOCKS=n_na_blocks,
            NA_LANES=na_lanes,
            scale_q=Q_SCALE_60_TO_64,
            s_bf16=S_BF16_64,
            z_scale=Z_SCALE_64,
            SPLIT_BF16=split_bf16,
            VAULT_DEKKER=vault_dekker,
            BLOCK_T=BLOCK_T,
            ROTATE_NA_V=eff_rot_v,
            N_NA_V_HEADS=eff_v_heads,
        )
        return q_out, k_out, v_out

    # Exact PyTorch CPU fallback
    q_in = qkv_compact[..., :60].transpose(1, 2).float()      # (B, H, T, 60)
    k_in = qkv_compact[..., 60:120].transpose(1, 2).float()   # (B, H, T, 60)
    v_in = qkv_compact[..., 120:184].transpose(1, 2).float()  # (B, H, T, 64)

    q_out = torch.zeros((B, H, T, 64), dtype=torch.float32, device=qkv_compact.device)
    k_out = torch.zeros((B, H, T, 64), dtype=torch.float32, device=qkv_compact.device)
    v_out = torch.zeros((B, H, T, 64), dtype=torch.float32, device=qkv_compact.device)

    # Role 1: Vault (pure NoPE or linear Dekker 60+4, zero SO(2) trig)
    if n_vault > 0:
        q_out[:, :n_vault, :, :60] = q_in[:, :n_vault] * Q_SCALE_60_TO_64
        k_out[:, :n_vault, :, :60] = k_in[:, :n_vault]
        v_out[:, :n_vault, :, :] = v_in[:, :n_vault]
        if vault_dekker:
            c_v = clock_f32[:, :n_vault].float()
            lam_v = lambdas_f32[:n_vault].float().view(1, n_vault, 1)
            zv_full = (lam_v * c_v) * Z_SCALE_64
            if split_bf16:
                zv_hi = zv_full.to(torch.bfloat16).float()
                zv_lo = (zv_full - zv_hi).to(torch.bfloat16).float()
            else:
                zv_hi = zv_full
                zv_lo = torch.zeros_like(zv_full)
            sv_t = torch.full_like(zv_hi, S_BF16_64)
            q_out[:, :n_vault, :, 60:64] = torch.stack([-zv_hi, sv_t, -zv_lo, sv_t], dim=-1)
            k_out[:, :n_vault, :, 60:64] = torch.stack([sv_t, zv_hi, sv_t, zv_lo], dim=-1)

    # Shared Dekker & rotary angles for active heads (n_vault .. H-1)
    if n_vault < H:
        c_act = clock_f32[:, n_vault:].float()
        lam_act = lambdas_f32[n_vault:].float().view(1, H - n_vault, 1)
        z_full = (lam_act * c_act) * Z_SCALE_64
        if split_bf16:
            z_hi = z_full.to(torch.bfloat16).float()
            z_lo = (z_full - z_hi).to(torch.bfloat16).float()
        else:
            z_hi = z_full
            z_lo = torch.zeros_like(z_full)
        s_t = torch.full_like(z_hi, S_BF16_64)
        q_dec = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1)
        k_dec = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)
        q_out[:, n_vault:, :, 60:64] = q_dec
        k_out[:, n_vault:, :, 60:64] = k_dec

        ab_pairs = 30 - 2 * n_na_blocks
        need_trig = (n_abelian > 0) or (h_na > 0 and ab_pairs > 0)
        cos_act: Optional[torch.Tensor] = None
        sin_act: Optional[torch.Tensor] = None
        if need_trig:
            phi_act = c_act.unsqueeze(-1) * inv_freq_f32.float().view(1, 1, 1, 32)
            cos_act, sin_act = torch.cos(phi_act), torch.sin(phi_act)

        # Role 2: Pure Abelian SO(2)
        if n_abelian > 0:
            assert cos_act is not None and sin_act is not None
            s_ab = slice(n_vault, h_na_start)
            c_ab, s_ab_sin = cos_act[:, :n_abelian], sin_act[:, :n_abelian]
            q_out[:, s_ab, :, :60] = apply_rotary(q_in[:, s_ab], c_ab[..., :30], s_ab_sin[..., :30]) * Q_SCALE_60_TO_64
            k_out[:, s_ab, :, :60] = apply_rotary(k_in[:, s_ab], c_ab[..., :30], s_ab_sin[..., :30])
            v_out[:, s_ab, :, :] = apply_rotary(v_in[:, s_ab], c_ab, -s_ab_sin)

        # Role 3: Non-Abelian Graded Fiber (or 100% Pure SO(3)+1 when ab_pairs == 0)
        if h_na > 0:
            na_start = 2 * ab_pairs
            s_na = slice(h_na_start, H)
            if ab_pairs > 0:
                assert cos_act is not None and sin_act is not None
                c_na, s_na_sin = cos_act[:, n_abelian:], sin_act[:, n_abelian:]
                q_out[:, s_na, :, :na_start] = (
                    apply_rotary(q_in[:, s_na, :, :na_start], c_na[..., :ab_pairs], s_na_sin[..., :ab_pairs])
                    * Q_SCALE_60_TO_64
                )
                k_out[:, s_na, :, :na_start] = apply_rotary(
                    k_in[:, s_na, :, :na_start], c_na[..., :ab_pairs], s_na_sin[..., :ab_pairs]
                )
                v_out[:, s_na, :, :na_start] = apply_rotary(
                    v_in[:, s_na, :, :na_start], c_na[..., :ab_pairs], -s_na_sin[..., :ab_pairs]
                )
                v_out[:, s_na, :, 60:64] = apply_rotary(
                    v_in[:, s_na, :, 60:64], c_na[..., 30:32], -s_na_sin[..., 30:32]
                )
            else:
                v_out[:, s_na, :, 60:64] = v_in[:, s_na, :, 60:64]

            # Non-Abelian SO(3)+1 channels na_start..59
            gl_inv = quat_conj(g_l_na.float().permute(0, 1, 3, 2, 4))  # (B, H_na, T, n_na_blocks, 4)
            q_na = q_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            k_na = k_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            v_na = v_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            q_out[:, s_na, :, na_start:60] = (quat_act_so3(gl_inv, q_na) * Q_SCALE_60_TO_64).reshape(
                B, h_na, T, 4 * n_na_blocks
            )
            k_out[:, s_na, :, na_start:60] = quat_act_so3(gl_inv, k_na).reshape(B, h_na, T, 4 * n_na_blocks)
            if eff_v_heads >= h_na:
                v_out[:, s_na, :, na_start:60] = quat_act_so3(gl_inv, v_na).reshape(B, h_na, T, 4 * n_na_blocks)
            elif eff_v_heads <= 0:
                v_out[:, s_na, :, na_start:60] = v_in[:, s_na, :, na_start:60]
            else:
                v_rot = quat_act_so3(gl_inv[:, :eff_v_heads], v_na[:, :eff_v_heads]).reshape(
                    B, eff_v_heads, T, 4 * n_na_blocks
                )
                v_out[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60] = v_rot
                v_out[:, h_na_start + eff_v_heads : H, :, na_start:60] = v_in[
                    :, h_na_start + eff_v_heads : H, :, na_start:60
                ]

    return (
        q_out.to(qkv_compact.dtype).contiguous(),
        k_out.to(qkv_compact.dtype).contiguous(),
        v_out.to(qkv_compact.dtype).contiguous(),
    )


@_graded_qkv_60_4_fwd_op.register_fake
def _(
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    split_bf16: bool,
    vault_dekker: bool = False,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = qkv_compact.shape
    return (
        qkv_compact.new_empty((B, H, T, 64)),
        qkv_compact.new_empty((B, H, T, 64)),
        qkv_compact.new_empty((B, H, T, 64)),
    )


@torch.library.custom_op("gauge_graded::qkv_60_4_bwd", mutates_args=())
def _graded_qkv_60_4_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    vault_dekker: bool = False,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = qkv_compact.shape
    if not (1 <= n_na_blocks <= 15):
        raise ValueError(f"n_na_blocks must be in [1, 15], got {n_na_blocks}")
    if n_vault < 0 or n_abelian < 0 or (n_vault + n_abelian) > H:
        raise ValueError(f"Invalid head split n_vault={n_vault}, n_abelian={n_abelian} for H={H}")
    h_na_start = n_vault + n_abelian
    h_na = H - h_na_start
    eff_v_heads = (h_na if rotate_na_v else 0) if n_na_v_heads < 0 else min(h_na, max(0, n_na_v_heads))
    eff_rot_v = eff_v_heads > 0
    na_lanes = 8 if n_na_blocks <= 8 else 16
    if HAS_TRITON and qkv_compact.is_cuda:
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        lam_c = lambdas_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        dqkv = torch.empty_like(qkv_c)
        dgl = torch.empty_like(gl_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(lam_c)
        BLOCK_T = 16
        _graded_qkv_60_4_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_c,
            gl_c,
            c_c,
            lam_c,
            f_c,
            dqkv,
            dgl,
            dc,
            dlam,
            T=T,
            H=H,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            N_NA_BLOCKS=n_na_blocks,
            NA_LANES=na_lanes,
            scale_q=Q_SCALE_60_TO_64,
            z_scale=Z_SCALE_64,
            VAULT_DEKKER=vault_dekker,
            BLOCK_T=BLOCK_T,
            ROTATE_NA_V=eff_rot_v,
            N_NA_V_HEADS=eff_v_heads,
        )
        return dqkv, dgl, dc, dlam

    # Exact analytical CPU fallback
    q_in = qkv_compact[..., :60].transpose(1, 2).float()
    k_in = qkv_compact[..., 60:120].transpose(1, 2).float()
    v_in = qkv_compact[..., 120:184].transpose(1, 2).float()
    dq_f, dk_f, dv_f = dq.float(), dk.float(), dv.float()

    dq_out = torch.zeros((B, H, T, 60), dtype=torch.float32, device=qkv_compact.device)
    dk_out = torch.zeros((B, H, T, 60), dtype=torch.float32, device=qkv_compact.device)
    dv_out = torch.zeros((B, H, T, 64), dtype=torch.float32, device=qkv_compact.device)
    dgl = torch.zeros_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format)
    dc = torch.zeros((B, H, T), dtype=torch.float32, device=qkv_compact.device)
    dlam = torch.zeros((H,), dtype=torch.float32, device=qkv_compact.device)

    if n_vault > 0:
        dq_out[:, :n_vault] = dq_f[:, :n_vault, :, :60] * Q_SCALE_60_TO_64
        dk_out[:, :n_vault] = dk_f[:, :n_vault, :, :60]
        dv_out[:, :n_vault] = dv_f[:, :n_vault]
        if vault_dekker:
            c_v = clock_f32[:, :n_vault].float()
            lam_v = lambdas_f32[:n_vault].float().view(1, n_vault, 1)
            dz_v = -dq_f[:, :n_vault, :, 60] + dk_f[:, :n_vault, :, 61]
            dc[:, :n_vault] = dz_v * (lam_v * Z_SCALE_64)
            dlam[:n_vault] = (dz_v * c_v * Z_SCALE_64).sum(dim=(0, 2))

    if n_vault < H:
        c_act = clock_f32[:, n_vault:].float()
        lam_act = lambdas_f32[n_vault:].float().view(1, H - n_vault, 1)
        freq = inv_freq_f32.float()
        ab_pairs = 30 - 2 * n_na_blocks
        need_trig = (n_abelian > 0) or (h_na > 0 and ab_pairs > 0)
        cos_act: Optional[torch.Tensor] = None
        sin_act: Optional[torch.Tensor] = None
        if need_trig:
            phi_act = c_act.unsqueeze(-1) * freq.view(1, 1, 1, 32)
            cos_act, sin_act = torch.cos(phi_act), torch.sin(phi_act)

        # Dekker STE gradient for active heads
        dz_act = -dq_f[:, n_vault:, :, 60] + dk_f[:, n_vault:, :, 61]
        dc[:, n_vault:] = dz_act * (lam_act * Z_SCALE_64)
        dlam[n_vault:] = (dz_act * c_act * Z_SCALE_64).sum(dim=(0, 2))

        def _rot_dphi(x_p: torch.Tensor, dy_p: torch.Tensor, c_p: torch.Tensor, s_p: torch.Tensor, f_p: torch.Tensor, sign: float) -> torch.Tensor:
            y_p = apply_rotary(x_p, c_p, sign * s_p)
            y0, y1 = y_p[..., 0::2], y_p[..., 1::2]
            dy0, dy1 = dy_p[..., 0::2], dy_p[..., 1::2]
            return (sign * (dy1 * y0 - dy0 * y1) * f_p.view(1, 1, 1, -1)).sum(dim=-1)

        if n_abelian > 0:
            assert cos_act is not None and sin_act is not None
            s_ab = slice(n_vault, h_na_start)
            c_ab, s_ab_sin = cos_act[:, :n_abelian], sin_act[:, :n_abelian]
            dq_out[:, s_ab] = apply_rotary(dq_f[:, s_ab, :, :60] * Q_SCALE_60_TO_64, c_ab[..., :30], -s_ab_sin[..., :30])
            dk_out[:, s_ab] = apply_rotary(dk_f[:, s_ab, :, :60], c_ab[..., :30], -s_ab_sin[..., :30])
            dv_out[:, s_ab] = apply_rotary(dv_f[:, s_ab], c_ab, s_ab_sin)
            dc[:, s_ab] += (
                _rot_dphi(q_in[:, s_ab] * Q_SCALE_60_TO_64, dq_f[:, s_ab, :, :60], c_ab[..., :30], s_ab_sin[..., :30], freq[:30], +1.0)
                + _rot_dphi(k_in[:, s_ab], dk_f[:, s_ab, :, :60], c_ab[..., :30], s_ab_sin[..., :30], freq[:30], +1.0)
                + _rot_dphi(v_in[:, s_ab], dv_f[:, s_ab], c_ab, s_ab_sin, freq, -1.0)
            )

        if h_na > 0:
            na_start = 2 * ab_pairs
            s_na = slice(h_na_start, H)
            if ab_pairs > 0:
                assert cos_act is not None and sin_act is not None
                c_na, s_na_sin = cos_act[:, n_abelian:], sin_act[:, n_abelian:]
                dq_out[:, s_na, :, :na_start] = apply_rotary(
                    dq_f[:, s_na, :, :na_start] * Q_SCALE_60_TO_64, c_na[..., :ab_pairs], -s_na_sin[..., :ab_pairs]
                )
                dk_out[:, s_na, :, :na_start] = apply_rotary(
                    dk_f[:, s_na, :, :na_start], c_na[..., :ab_pairs], -s_na_sin[..., :ab_pairs]
                )
                dv_out[:, s_na, :, :na_start] = apply_rotary(
                    dv_f[:, s_na, :, :na_start], c_na[..., :ab_pairs], s_na_sin[..., :ab_pairs]
                )
                dc[:, s_na] += (
                    _rot_dphi(
                        q_in[:, s_na, :, :na_start] * Q_SCALE_60_TO_64,
                        dq_f[:, s_na, :, :na_start],
                        c_na[..., :ab_pairs],
                        s_na_sin[..., :ab_pairs],
                        freq[:ab_pairs],
                        +1.0,
                    )
                    + _rot_dphi(
                        k_in[:, s_na, :, :na_start],
                        dk_f[:, s_na, :, :na_start],
                        c_na[..., :ab_pairs],
                        s_na_sin[..., :ab_pairs],
                        freq[:ab_pairs],
                        +1.0,
                    )
                    + _rot_dphi(
                        v_in[:, s_na, :, :na_start],
                        dv_f[:, s_na, :, :na_start],
                        c_na[..., :ab_pairs],
                        s_na_sin[..., :ab_pairs],
                        freq[:ab_pairs],
                        -1.0,
                    )
                )
                dv_out[:, s_na, :, 60:64] = apply_rotary(dv_f[:, s_na, :, 60:64], c_na[..., 30:32], s_na_sin[..., 30:32])
                dc[:, s_na] += _rot_dphi(
                    v_in[:, s_na, :, 60:64], dv_f[:, s_na, :, 60:64], c_na[..., 30:32], s_na_sin[..., 30:32], freq[30:32], -1.0
                )
            else:
                dv_out[:, s_na, :, 60:64] = dv_f[:, s_na, :, 60:64]

            gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)
            gl_inv = quat_conj(gl_t)
            q_na = q_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            k_na = k_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            v_na = v_in[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            dq_na = (dq_f[:, s_na, :, na_start:60] * Q_SCALE_60_TO_64).reshape(B, h_na, T, n_na_blocks, 4)
            dk_na = dk_f[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
            dv_na = dv_f[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)

            dq_out[:, s_na, :, na_start:60] = quat_act_so3(gl_t, dq_na).reshape(B, h_na, T, 4 * n_na_blocks)
            dk_out[:, s_na, :, na_start:60] = quat_act_so3(gl_t, dk_na).reshape(B, h_na, T, 4 * n_na_blocks)
            qy = quat_act_so3(gl_inv, q_na)
            ky = quat_act_so3(gl_inv, k_na)
            l_acc = quat_mul(qy, quat_conj(dq_na)) + quat_mul(ky, quat_conj(dk_na))
            r_acc = quat_mul(quat_conj(qy), dq_na) + quat_mul(quat_conj(ky), dk_na)
            if eff_v_heads >= h_na:
                dv_out[:, s_na, :, na_start:60] = quat_act_so3(gl_t, dv_na).reshape(B, h_na, T, 4 * n_na_blocks)
                vy = quat_act_so3(gl_inv, v_na)
                l_acc = l_acc + quat_mul(vy, quat_conj(dv_na))
                r_acc = r_acc + quat_mul(quat_conj(vy), dv_na)
            elif eff_v_heads <= 0:
                dv_out[:, s_na, :, na_start:60] = dv_f[:, s_na, :, na_start:60]
            else:
                dv_out[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60] = quat_act_so3(
                    gl_t[:, :eff_v_heads], dv_na[:, :eff_v_heads]
                ).reshape(B, eff_v_heads, T, 4 * n_na_blocks)
                dv_out[:, h_na_start + eff_v_heads : H, :, na_start:60] = dv_f[
                    :, h_na_start + eff_v_heads : H, :, na_start:60
                ]
                vy_sub = quat_act_so3(gl_inv[:, :eff_v_heads], v_na[:, :eff_v_heads])
                l_acc = l_acc.clone()
                r_acc = r_acc.clone()
                l_acc[:, :eff_v_heads] = l_acc[:, :eff_v_heads] + quat_mul(vy_sub, quat_conj(dv_na[:, :eff_v_heads]))
                r_acc[:, :eff_v_heads] = r_acc[:, :eff_v_heads] + quat_mul(quat_conj(vy_sub), dv_na[:, :eff_v_heads])
            dgl = quat_mul(gl_t, l_acc + r_acc).permute(0, 1, 3, 2, 4).contiguous()

    dqkv = torch.cat(
        [dq_out.transpose(1, 2), dk_out.transpose(1, 2), dv_out.transpose(1, 2)], dim=-1
    ).to(qkv_compact.dtype).contiguous()
    return dqkv, dgl.contiguous(), dc.contiguous(), dlam.contiguous()


@_graded_qkv_60_4_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    vault_dekker: bool = False,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_compact, memory_format=torch.contiguous_format),
        torch.empty_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _graded_qkv_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    (
        qkv_compact,
        g_l_na,
        clock_f32,
        lambdas_f32,
        inv_freq_f32,
        n_vault,
        n_abelian,
        n_na_blocks,
        _,
        vault_dekker,
        rotate_na_v,
        n_na_v_heads,
    ) = inputs
    ctx.save_for_backward(qkv_compact, g_l_na, clock_f32, lambdas_f32, inv_freq_f32)
    ctx.n_vault = n_vault
    ctx.n_abelian = n_abelian
    ctx.n_na_blocks = n_na_blocks
    ctx.vault_dekker = vault_dekker
    ctx.rotate_na_v = rotate_na_v
    ctx.n_na_v_heads = n_na_v_heads


def _graded_qkv_bwd(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
    qkv_compact, g_l_na, clock_f32, lambdas_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dgl, dc, dlam = _graded_qkv_60_4_bwd_op(
        dq,
        dk,
        dv,
        qkv_compact,
        g_l_na,
        clock_f32,
        lambdas_f32,
        inv_freq_f32,
        ctx.n_vault,
        ctx.n_abelian,
        ctx.n_na_blocks,
        ctx.vault_dekker,
        ctx.rotate_na_v,
        ctx.n_na_v_heads,
    )
    return dqkv, dgl, dc, dlam, None, None, None, None, None, None, None, None


_graded_qkv_60_4_fwd_op.register_autograd(_graded_qkv_bwd, setup_context=_graded_qkv_setup)


@torch.library.custom_op("gauge_graded::out_64_fwd", mutates_args=())
def _graded_out_64_fwd_op(
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> torch.Tensor:
    B, H, T, _ = x_bhtd.shape
    if not (1 <= n_na_blocks <= 15):
        raise ValueError(f"n_na_blocks must be in [1, 15], got {n_na_blocks}")
    if n_vault < 0 or n_abelian < 0 or (n_vault + n_abelian) > H:
        raise ValueError(f"Invalid head split n_vault={n_vault}, n_abelian={n_abelian} for H={H}")
    h_na_start = n_vault + n_abelian
    h_na = H - h_na_start
    eff_v_heads = (h_na if rotate_na_v else 0) if n_na_v_heads < 0 else min(h_na, max(0, n_na_v_heads))
    eff_rot_v = eff_v_heads > 0
    na_lanes = 8 if n_na_blocks <= 8 else 16
    if HAS_TRITON and x_bhtd.is_cuda:
        x_c = x_bhtd.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        y_out = torch.empty((B, T, H * 64), dtype=x_bhtd.dtype, device=x_bhtd.device)
        BLOCK_T = 32
        _graded_out_64_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            x_c,
            gl_c,
            c_c,
            f_c,
            y_out,
            T=T,
            H=H,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            N_NA_BLOCKS=n_na_blocks,
            NA_LANES=na_lanes,
            BLOCK_T=BLOCK_T,
            ROTATE_NA_V=eff_rot_v,
            N_NA_V_HEADS=eff_v_heads,
        )
        return y_out

    xf = x_bhtd.float()
    y = torch.zeros_like(xf)
    if n_vault > 0:
        y[:, :n_vault] = xf[:, :n_vault]
    if n_vault < H:
        ab_pairs = 30 - 2 * n_na_blocks
        need_trig = (n_abelian > 0) or (h_na > 0 and ab_pairs > 0)
        cos_act: Optional[torch.Tensor] = None
        sin_act: Optional[torch.Tensor] = None
        if need_trig:
            phi_act = clock_f32[:, n_vault:].float().unsqueeze(-1) * inv_freq_f32.float().view(1, 1, 1, 32)
            cos_act, sin_act = torch.cos(phi_act), torch.sin(phi_act)
        if n_abelian > 0:
            assert cos_act is not None and sin_act is not None
            s_ab = slice(n_vault, h_na_start)
            y[:, s_ab] = apply_rotary(xf[:, s_ab], cos_act[:, :n_abelian], sin_act[:, :n_abelian])
        if h_na > 0:
            na_start = 2 * ab_pairs
            s_na = slice(h_na_start, H)
            if ab_pairs > 0:
                assert cos_act is not None and sin_act is not None
                c_na, s_na_sin = cos_act[:, n_abelian:], sin_act[:, n_abelian:]
                y[:, s_na, :, :na_start] = apply_rotary(
                    xf[:, s_na, :, :na_start], c_na[..., :ab_pairs], s_na_sin[..., :ab_pairs]
                )
                y[:, s_na, :, 60:64] = apply_rotary(xf[:, s_na, :, 60:64], c_na[..., 30:32], s_na_sin[..., 30:32])
            else:
                y[:, s_na, :, 60:64] = xf[:, s_na, :, 60:64]
            if eff_v_heads >= h_na:
                gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)
                x_na = xf[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
                y[:, s_na, :, na_start:60] = quat_act_so3(gl_t, x_na).reshape(B, h_na, T, 4 * n_na_blocks)
            elif eff_v_heads <= 0:
                y[:, s_na, :, na_start:60] = xf[:, s_na, :, na_start:60]
            else:
                gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)
                x_na_sub = xf[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60].reshape(
                    B, eff_v_heads, T, n_na_blocks, 4
                )
                y[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60] = quat_act_so3(
                    gl_t[:, :eff_v_heads], x_na_sub
                ).reshape(B, eff_v_heads, T, 4 * n_na_blocks)
                y[:, h_na_start + eff_v_heads : H, :, na_start:60] = xf[
                    :, h_na_start + eff_v_heads : H, :, na_start:60
                ]
    return y.transpose(1, 2).contiguous().view(B, T, H * 64).to(x_bhtd.dtype).contiguous()


@_graded_out_64_fwd_op.register_fake
def _(
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> torch.Tensor:
    B, H, T, _ = x_bhtd.shape
    return x_bhtd.new_empty((B, T, H * 64))


@torch.library.custom_op("gauge_graded::out_64_bwd", mutates_args=())
def _graded_out_64_bwd_op(
    dy_btd: torch.Tensor,
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, _ = x_bhtd.shape
    if not (1 <= n_na_blocks <= 15):
        raise ValueError(f"n_na_blocks must be in [1, 15], got {n_na_blocks}")
    if n_vault < 0 or n_abelian < 0 or (n_vault + n_abelian) > H:
        raise ValueError(f"Invalid head split n_vault={n_vault}, n_abelian={n_abelian} for H={H}")
    h_na_start = n_vault + n_abelian
    h_na = H - h_na_start
    eff_v_heads = (h_na if rotate_na_v else 0) if n_na_v_heads < 0 else min(h_na, max(0, n_na_v_heads))
    eff_rot_v = eff_v_heads > 0
    na_lanes = 8 if n_na_blocks <= 8 else 16
    if HAS_TRITON and x_bhtd.is_cuda:
        dy_c = dy_btd.contiguous()
        x_c = x_bhtd.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        dx = torch.empty_like(x_c)
        dgl = torch.empty_like(gl_c)
        dc = torch.empty_like(c_c)
        BLOCK_T = 16 if na_lanes == 16 else 32
        _graded_out_64_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dy_c,
            x_c,
            gl_c,
            c_c,
            f_c,
            dx,
            dgl,
            dc,
            T=T,
            H=H,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            N_NA_BLOCKS=n_na_blocks,
            NA_LANES=na_lanes,
            BLOCK_T=BLOCK_T,
            ROTATE_NA_V=eff_rot_v,
            N_NA_V_HEADS=eff_v_heads,
        )
        return dx, dgl, dc

    xf = x_bhtd.float()
    dy = dy_btd.float().view(B, T, H, 64).transpose(1, 2)
    dx = torch.zeros_like(xf)
    dgl = torch.zeros_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format)
    dc = torch.zeros((B, H, T), dtype=torch.float32, device=x_bhtd.device)

    if n_vault > 0:
        dx[:, :n_vault] = dy[:, :n_vault]
    if n_vault < H:
        freq = inv_freq_f32.float()
        ab_pairs = 30 - 2 * n_na_blocks
        need_trig = (n_abelian > 0) or (h_na > 0 and ab_pairs > 0)
        cos_act: Optional[torch.Tensor] = None
        sin_act: Optional[torch.Tensor] = None
        if need_trig:
            phi_act = clock_f32[:, n_vault:].float().unsqueeze(-1) * freq.view(1, 1, 1, 32)
            cos_act, sin_act = torch.cos(phi_act), torch.sin(phi_act)
        if n_abelian > 0:
            assert cos_act is not None and sin_act is not None
            s_ab = slice(n_vault, h_na_start)
            c_ab, s_ab_sin = cos_act[:, :n_abelian], sin_act[:, :n_abelian]
            dx[:, s_ab] = apply_rotary(dy[:, s_ab], c_ab, -s_ab_sin)
            y_ab = apply_rotary(xf[:, s_ab], c_ab, s_ab_sin)
            dc[:, s_ab] = (
                (dy[:, s_ab, :, 1::2] * y_ab[..., 0::2] - dy[:, s_ab, :, 0::2] * y_ab[..., 1::2])
                * freq.view(1, 1, 1, 32)
            ).sum(dim=-1)
        if h_na > 0:
            na_start = 2 * ab_pairs
            s_na = slice(h_na_start, H)
            if ab_pairs > 0:
                assert cos_act is not None and sin_act is not None
                c_na, s_na_sin = cos_act[:, n_abelian:], sin_act[:, n_abelian:]
                dx[:, s_na, :, :na_start] = apply_rotary(
                    dy[:, s_na, :, :na_start], c_na[..., :ab_pairs], -s_na_sin[..., :ab_pairs]
                )
                y_ab = apply_rotary(xf[:, s_na, :, :na_start], c_na[..., :ab_pairs], s_na_sin[..., :ab_pairs])
                dc[:, s_na] += (
                    (
                        dy[:, s_na, :, 1:na_start:2] * y_ab[..., 0::2]
                        - dy[:, s_na, :, 0:na_start:2] * y_ab[..., 1::2]
                    )
                    * freq[:ab_pairs].view(1, 1, 1, -1)
                ).sum(dim=-1)
                dx[:, s_na, :, 60:64] = apply_rotary(dy[:, s_na, :, 60:64], c_na[..., 30:32], -s_na_sin[..., 30:32])
                y_60 = apply_rotary(xf[:, s_na, :, 60:64], c_na[..., 30:32], s_na_sin[..., 30:32])
                dc[:, s_na] += (
                    (dy[:, s_na, :, 61:64:2] * y_60[..., 0::2] - dy[:, s_na, :, 60:64:2] * y_60[..., 1::2])
                    * freq[30:32].view(1, 1, 1, -1)
                ).sum(dim=-1)
            else:
                dx[:, s_na, :, 60:64] = dy[:, s_na, :, 60:64]

            if eff_v_heads >= h_na:
                gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)
                x_na = xf[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
                dy_na = dy[:, s_na, :, na_start:60].reshape(B, h_na, T, n_na_blocks, 4)
                dx[:, s_na, :, na_start:60] = quat_act_so3(quat_conj(gl_t), dy_na).reshape(B, h_na, T, 4 * n_na_blocks)
                y_na = quat_act_so3(gl_t, x_na)
                l_t = quat_mul(dy_na, quat_conj(y_na))
                r_t = quat_mul(quat_conj(dy_na), y_na)
                dgl = quat_mul(l_t + r_t, gl_t).permute(0, 1, 3, 2, 4).contiguous()
            elif eff_v_heads <= 0:
                dx[:, s_na, :, na_start:60] = dy[:, s_na, :, na_start:60]
            else:
                gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)[:, :eff_v_heads]
                x_na_sub = xf[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60].reshape(
                    B, eff_v_heads, T, n_na_blocks, 4
                )
                dy_na_sub = dy[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60].reshape(
                    B, eff_v_heads, T, n_na_blocks, 4
                )
                dx[:, h_na_start : h_na_start + eff_v_heads, :, na_start:60] = quat_act_so3(
                    quat_conj(gl_t), dy_na_sub
                ).reshape(B, eff_v_heads, T, 4 * n_na_blocks)
                dx[:, h_na_start + eff_v_heads : H, :, na_start:60] = dy[
                    :, h_na_start + eff_v_heads : H, :, na_start:60
                ]
                y_na_sub = quat_act_so3(gl_t, x_na_sub)
                l_t = quat_mul(dy_na_sub, quat_conj(y_na_sub))
                r_t = quat_mul(quat_conj(dy_na_sub), y_na_sub)
                dgl[:, :eff_v_heads] = quat_mul(l_t + r_t, gl_t).permute(0, 1, 3, 2, 4)

    return dx.to(x_bhtd.dtype).contiguous(), dgl.contiguous(), dc.contiguous()


@_graded_out_64_bwd_op.register_fake
def _(
    dy_btd: torch.Tensor,
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_vault: int,
    n_abelian: int,
    n_na_blocks: int,
    rotate_na_v: bool = True,
    n_na_v_heads: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x_bhtd, memory_format=torch.contiguous_format),
        torch.empty_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _graded_out_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    x_bhtd, g_l_na, clock_f32, inv_freq_f32, n_vault, n_abelian, n_na_blocks, rotate_na_v, n_na_v_heads = inputs
    ctx.save_for_backward(x_bhtd, g_l_na, clock_f32, inv_freq_f32)
    ctx.n_vault = n_vault
    ctx.n_abelian = n_abelian
    ctx.n_na_blocks = n_na_blocks
    ctx.rotate_na_v = rotate_na_v
    ctx.n_na_v_heads = n_na_v_heads


def _graded_out_bwd(ctx: Any, dy_btd: torch.Tensor):
    x_bhtd, g_l_na, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dgl, dc = _graded_out_64_bwd_op(
        dy_btd,
        x_bhtd,
        g_l_na,
        clock_f32,
        inv_freq_f32,
        ctx.n_vault,
        ctx.n_abelian,
        ctx.n_na_blocks,
        ctx.rotate_na_v,
        ctx.n_na_v_heads,
    )
    return dx, dgl, dc, None, None, None, None, None, None


_graded_out_64_fwd_op.register_autograd(_graded_out_bwd, setup_context=_graded_out_setup)


# ---------------------------------------------------------------------------
# 3. 124M Role-Split Graded Fiber Attention Layer (`d_head = 64`, `60+4`)
# ---------------------------------------------------------------------------


class GradedGaugeAttention124M(nn.Module):
    """Drop-in `d_head = 64` Role-Split Graded Fiber Attention (`Vault + Paper-1 SO(2) + Pure/Graded SO(3)+1` or Exact-Twin `SO(2)^30`)."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        n_vault: int = 3,
        n_abelian: int = 5,
        n_na_blocks: int = 5,
        d_gate_ema: int = 32,
        rope_base: float = 10000.0,
        clock_mode: str = "ema",  # "ema" | "linear"
        split_bf16: bool = True,
        vault_lambda: float = 0.0,
        cap_slow_na_lam: bool = False,
        role3_mode: str = "so3",  # "so3" | "so3_qk_only" | "so3_4role_hybrid" | "geope_additive" | "abelian_twin" | "conformal_abelian"
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) == 64
        assert clock_mode in ("ema", "linear")
        assert role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid", "geope_additive", "abelian_twin", "conformal_abelian")
        assert 0 <= n_vault and 0 <= n_abelian and (n_vault + n_abelian) < n_heads
        assert 1 <= n_na_blocks <= 15
        assert vault_lambda >= 0.0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = 64
        self.n_vault = n_vault
        self.n_abelian = n_abelian
        self.n_graded = n_heads - n_vault - n_abelian
        self.n_active = n_heads - n_vault
        self.n_na_blocks = n_na_blocks
        self.clock_mode = clock_mode
        self.d_gate = d_gate_ema
        self.split_bf16 = bool(split_bf16)
        self.vault_lambda = float(vault_lambda)
        self.cap_slow_na_lam = bool(cap_slow_na_lam)
        self.role3_mode = role3_mode
        self.max_gamma = 0.95
        self.vault_mscale = False
        self.vault_orig_max_len = 1024

        # Compact fused QKV projection: 184 * H (60 Q + 60 K + 64 V, zero dead weights)
        self.qkv_compact = nn.Linear(d_model, 184 * n_heads, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Role-3 zero-base generator projection:
        #   - "so3":               n_graded x n_na_blocks x 3 (axis-angle in su(2), std = 0.12 / sqrt(d))
        #   - "so3_qk_only":       n_graded x n_na_blocks x 3 (identical SO(3) scan on Q/K only; unrotated V/Out)
        #   - "geope_additive":    n_graded x n_na_blocks x 3 (identical 3D su(2) & 15 v_0 lanes; commutative
        #                          Lie-algebra sum G_t = exp(sum log_quat_cayley(w_s)), dropping [A, B])
        #   - "abelian_twin":      n_graded x (2 * n_na_blocks) (linear SO(2) angles, std = 0.24*sqrt(2)/sqrt(d))
        #   - "conformal_abelian": n_graded x (2 * n_na_blocks) (1D conformal Cayley 4*atan(w/2),
        #                          std = 0.12*sqrt(2)/sqrt(d) -> dphi ~ 2*w matches SO(3) transverse init & Jacobian)
        #   - "so3_4role_hybrid":  n_graded x n_na_blocks x 3 (head 0 [slow, eps=0] = full QKV+Out; heads >=1 [fast] = Q/K-only)
        if role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid", "geope_additive"):
            self.axis_proj = nn.Linear(d_model, self.n_graded * self.n_na_blocks * 3, bias=False)
            nn.init.normal_(self.axis_proj.weight, mean=0.0, std=0.12 / math.sqrt(d_model))
        elif role3_mode == "conformal_abelian":
            self.axis_proj = nn.Linear(d_model, self.n_graded * (2 * self.n_na_blocks), bias=False)
            nn.init.normal_(self.axis_proj.weight, mean=0.0, std=(0.12 * math.sqrt(2.0)) / math.sqrt(d_model))
        else:
            self.axis_proj = nn.Linear(d_model, self.n_graded * (2 * self.n_na_blocks), bias=False)
            nn.init.normal_(self.axis_proj.weight, mean=0.0, std=(0.24 * math.sqrt(2.0)) / math.sqrt(d_model))

        # Full log-spaced 32 rotary frequencies (preserved in fp32 across _apply!)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Clock generator ONLY on active heads (n_active = n_abelian + n_graded; zero EMA compute on Vault heads!)
        # Active layout: [0 .. n_abelian-1] = Abelian SO(2), [n_abelian .. n_active-1] = Role-3 Graded/Twin
        self.n_ab_zero_eps = min(2, n_abelian)  # First 2 Abelian heads have hard-zero eps=0 (exact G4 bandpass!)
        self.n_na_zero_eps = min(1, self.n_graded)  # First Role-3 head has hard-zero eps=0 (exact filler pause!)
        if clock_mode == "ema":
            self.u_proj = nn.Linear(d_model, self.n_active * d_gate_ema, bias=False)
            g_ab = (
                torch.linspace(self.max_gamma * 0.92, 0.18, steps=n_abelian)
                if n_abelian > 1
                else torch.tensor([0.70] * n_abelian)
            )
            if self.cap_slow_na_lam and self.n_graded == 2:
                g_na = torch.tensor([0.85, 0.25])
            elif self.n_graded > 1:
                g_na = torch.linspace(self.max_gamma * 0.90, 0.20, steps=self.n_graded)
            else:
                g_na = torch.tensor([0.65])
            init_gammas = torch.cat([g_ab, g_na], dim=0)
            sc = (init_gammas / self.max_gamma).clamp(1e-3, 1.0 - 1e-3)
            self.gamma_logit = nn.Parameter(torch.log(sc / (1.0 - sc)))
            target_k = math.atanh(0.65)
            self.alpha = nn.Parameter(torch.full((self.n_active,), math.log(math.exp(target_k) - 1.0)))

            # Learnable floors for non-zero-eps Abelian heads + non-zero-eps Role-3 heads
            n_ab_fl = n_abelian - self.n_ab_zero_eps
            n_na_fl = self.n_graded - self.n_na_zero_eps
            if n_ab_fl > 0:
                init_ab = torch.tensor([0.02, 0.35, 0.85]) if n_ab_fl == 3 else torch.linspace(0.02, 0.85, steps=n_ab_fl)
                self.eps_ab_logit: Optional[nn.Parameter] = nn.Parameter(torch.log(init_ab / (1.0 - init_ab)))
            else:
                self.register_parameter("eps_ab_logit", None)
            if n_na_fl > 0:
                if self.cap_slow_na_lam and n_na_fl == 1:
                    init_na = torch.tensor([0.65])
                elif n_na_fl == 3:
                    init_na = torch.tensor([0.10, 0.40, 0.85])
                else:
                    init_na = torch.linspace(0.10, 0.85, steps=n_na_fl)
                self.eps_na_logit: Optional[nn.Parameter] = nn.Parameter(torch.log(init_na / (1.0 - init_na)))
            else:
                self.register_parameter("eps_na_logit", None)
        else:
            self.u_proj = nn.Linear(d_model, self.n_active, bias=True)
            b_ab = (
                torch.tensor([-3.5, -2.5, -0.8, 0.8, 2.0])
                if n_abelian == 5
                else torch.linspace(-3.5, 2.0, steps=max(1, n_abelian))[:n_abelian]
            )
            if self.cap_slow_na_lam and self.n_graded == 2:
                b_na = torch.tensor([-2.2, 1.4])
            elif self.n_graded == 4:
                b_na = torch.tensor([-2.5, -0.5, 0.6, 1.8])
            else:
                b_na = torch.linspace(-2.5, 1.8, steps=self.n_graded)
            nn.init.normal_(self.u_proj.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.u_proj.bias.copy_(torch.cat([b_ab, b_na], dim=0))
            self.register_parameter("gamma_logit", None)
            self.register_parameter("alpha", None)
            self.register_parameter("eps_ab_logit", None)
            self.register_parameter("eps_na_logit", None)

        # Helical damping rates for active heads (Vault uses constant `vault_lambda`, zero grad)
        l_ab = (
            torch.logspace(math.log10(0.0008), math.log10(0.055), steps=n_abelian)
            if n_abelian > 1
            else torch.tensor([0.005] * n_abelian)
        )
        eta_ab = torch.log(torch.expm1(l_ab))
        if self.cap_slow_na_lam:
            # First Role-3 head capped to `0.002 * sigmoid(eta)`, initialized to `0.0005` (p=0.25 -> logit=-log(3))
            eta_na_slow = torch.tensor([math.log(0.0005 / (0.002 - 0.0005))], dtype=torch.float32)
            if self.n_graded == 1:
                eta_na = eta_na_slow
            elif self.n_graded == 2:
                eta_na = torch.cat([eta_na_slow, torch.log(torch.expm1(torch.tensor([0.025])))], dim=0)
            else:
                l_rest = torch.logspace(math.log10(0.005), math.log10(0.045), steps=self.n_graded - 1)
                eta_na = torch.cat([eta_na_slow, torch.log(torch.expm1(l_rest))], dim=0)
            self.spiral_eta = nn.Parameter(torch.cat([eta_ab, eta_na], dim=0))
        else:
            l_na = (
                torch.logspace(math.log10(0.0005), math.log10(0.045), steps=self.n_graded)
                if self.n_graded > 1
                else torch.tensor([0.002])
            )
            init_lams = torch.cat([l_ab, l_na], dim=0)
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Preserve full 23-bit fp32 precision for inv_freq and clock/damping params & grads across bf16/fp16 downcasts
        orig_inv_freq = self.inv_freq
        keep_params = {
            name: (
                getattr(self, name).data,
                getattr(self, name).grad.data if getattr(self, name).grad is not None else None,
            )
            for name in ("gamma_logit", "alpha", "eps_ab_logit", "eps_na_logit", "spiral_eta")
            if getattr(self, name, None) is not None
        }
        ret = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype in (torch.bfloat16, torch.float16):
            if orig_inv_freq.device.type != "meta":
                self.inv_freq = orig_inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
            else:
                self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        for name, (orig_data, orig_grad) in keep_params.items():
            p = getattr(self, name)
            if p is not None and p.dtype in (torch.bfloat16, torch.float16):
                if orig_data.device.type != "meta":
                    p.data = orig_data.to(device=p.device, dtype=torch.float32)
                else:
                    p.data = p.data.to(dtype=torch.float32)
            if p is not None and p.grad is not None and p.grad.dtype in (torch.bfloat16, torch.float16):
                if orig_grad is not None and orig_grad.device.type != "meta":
                    p.grad.data = orig_grad.to(device=p.device, dtype=torch.float32)
                else:
                    p.grad.data = p.grad.data.to(dtype=torch.float32)
        return ret

    def set_vault_mscale(self, enabled: bool = True, orig_max_len: int = 1024) -> None:
        if isinstance(orig_max_len, bool) or not isinstance(orig_max_len, int) or orig_max_len < 1:
            raise ValueError(f"orig_max_len must be a positive int, got {orig_max_len!r}")
        self.vault_mscale = bool(enabled)
        self.vault_orig_max_len = orig_max_len

    def get_gammas(self) -> Optional[torch.Tensor]:
        if self.gamma_logit is None:
            return None
        return self.max_gamma * torch.sigmoid(self.gamma_logit.float())

    def get_lambdas_full(self) -> torch.Tensor:
        """Return `(H,)` fp32 damping rates (`vault_lambda` on Vault heads, optional `<= 0.002` cap on slow Role-3 head)."""
        l_act = F.softplus(self.spiral_eta.float())
        if self.cap_slow_na_lam and self.n_graded > 0:
            l_slow = 0.002 * torch.sigmoid(self.spiral_eta.float()[self.n_abelian : self.n_abelian + 1])
            l_act = torch.cat([l_act[: self.n_abelian], l_slow, l_act[self.n_abelian + 1 :]], dim=0)
        if self.n_vault > 0:
            l_v = torch.full((self.n_vault,), self.vault_lambda, device=l_act.device, dtype=torch.float32)
            return torch.cat([l_v, l_act], dim=0)
        return l_act

    def _get_eps_active(self) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.inv_freq.device
        if self.clock_mode != "ema":
            return (
                torch.zeros(self.n_abelian, device=dev, dtype=torch.float32),
                torch.zeros(self.n_graded, device=dev, dtype=torch.float32),
            )
        ab_parts = []
        if self.n_ab_zero_eps > 0:
            ab_parts.append(torch.zeros(self.n_ab_zero_eps, device=dev, dtype=torch.float32))
        if self.eps_ab_logit is not None:
            ab_parts.append(torch.sigmoid(self.eps_ab_logit.float()))
        eps_ab = torch.cat(ab_parts, dim=0) if ab_parts else torch.empty(0, device=dev, dtype=torch.float32)

        na_parts = []
        if self.n_na_zero_eps > 0:
            na_parts.append(torch.zeros(self.n_na_zero_eps, device=dev, dtype=torch.float32))
        if self.eps_na_logit is not None:
            na_parts.append(torch.sigmoid(self.eps_na_logit.float()))
        eps_na = torch.cat(na_parts, dim=0)
        return eps_ab, eps_na

    def _compute_clocks(
        self, x: torch.Tensor, prev_ema: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Return `(g_clk_full, g_na_spin, last_ema)`:
        - `g_clk_full`: `(B, H, T)` fp32 step increments for Abelian rotary + Dekker fog (`1.0` on Vault if `vault_lambda > 0`, else `0.0`).
        - `g_na_spin`: `(B, H_graded, T)` fp32 step gates driving Role-3 zero-base generators.
        """
        B, T, _ = x.shape
        H_act = self.n_active
        vault_step_val = 1.0 if self.vault_lambda > 0.0 else 0.0
        if self.clock_mode == "linear":
            g_act = torch.sigmoid(self.u_proj(x).transpose(1, 2).float())  # (B, H_act, T)
            if self.n_vault > 0:
                z = torch.full((B, self.n_vault, T), vault_step_val, device=x.device, dtype=torch.float32)
                g_clk_full = torch.cat([z, g_act], dim=1)
            else:
                g_clk_full = g_act
            g_na_spin = g_act[:, self.n_abelian :]
            return g_clk_full, g_na_spin, None

        u = self.u_proj(x).view(B, T, H_act, self.d_gate).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        gammas = self.get_gammas()
        assert gammas is not None
        use_tc = x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled())

        if prev_ema is None:
            s_prev, last_ema = chunked_ema_prev_scan_124m(u_f, gammas, use_bf16_tc=use_tc)
        elif T == 1:
            g_step = gammas.view(1, H_act, 1)
            cur = prev_ema.float()
            s_prev = cur.unsqueeze(2)
            last_ema = g_step * cur + (1.0 - g_step) * u_f[:, :, 0, :]
        else:
            s_zero, last_zero = chunked_ema_prev_scan_124m(u_f, gammas, use_bf16_tc=use_tc)
            t_idx = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            log_g = torch.log(gammas.clamp(1e-7, 1.0 - 1e-7)).view(1, H_act, 1, 1)
            init_f = prev_ema.float()
            s_prev = s_zero + torch.exp(log_g * t_idx) * init_f.unsqueeze(2)
            last_ema = last_zero + torch.exp(log_g.squeeze(-1) * float(T)) * init_f

        s_norm = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_f * s_norm).sum(dim=-1)).clamp(min=0.0, max=2.0)
        assert self.alpha is not None
        kappas = F.softplus(self.alpha.float()).view(1, H_act, 1)
        g_ema = torch.tanh(kappas * novelty)

        eps_ab, eps_na = self._get_eps_active()
        g_ab = eps_ab.view(1, self.n_abelian, 1) + (1.0 - eps_ab.view(1, self.n_abelian, 1)) * g_ema[:, : self.n_abelian]
        g_na_fog = g_ema[:, self.n_abelian :]
        g_na_spin = eps_na.view(1, self.n_graded, 1) + (1.0 - eps_na.view(1, self.n_graded, 1)) * g_na_fog

        parts = []
        if self.n_vault > 0:
            parts.append(torch.full((B, self.n_vault, T), vault_step_val, device=x.device, dtype=torch.float32))
        if self.n_abelian > 0:
            parts.append(g_ab)
        parts.append(g_na_fog)
        g_clk_full = torch.cat(parts, dim=1)
        return g_clk_full, g_na_spin, last_ema

    def _compute_omega_na(self, x: torch.Tensor, g_na_spin: torch.Tensor) -> torch.Tensor:
        """Pure zero-base Lie increments `(B, H_graded, N_NA_BLOCKS, T, 3)` in fp32 (`role3_mode == 'so3'`)."""
        B, T, _ = x.shape
        a_na = (
            self.axis_proj(x)
            .float()
            .view(B, T, self.n_graded, self.n_na_blocks, 3)
            .permute(0, 2, 3, 1, 4)
        )
        return g_na_spin.unsqueeze(2).unsqueeze(-1) * a_na

    def _compute_dphi_twin(self, x: torch.Tensor, g_na_spin: torch.Tensor) -> torch.Tensor:
        """Zero-base per-plane Abelian `SO(2)` angle increments `(B, H_graded, T, 2 * N_NA_BLOCKS)` in fp32.

        - `role3_mode == 'abelian_twin'`: linear `dphi = g * a` (unbounded cumsum into cos/sin).
        - `role3_mode == 'conformal_abelian'`: exact 1D conformal Cayley restriction of `quat_cayley2`:
          `dphi = 4 * atan((g * a) / 2)` (identical `O(1 / (1 + w^2 / 4))` self-damping Jacobian, zero aliasing).
        """
        B, T, _ = x.shape
        n_planes = 2 * self.n_na_blocks
        a_ab = self.axis_proj(x).float().view(B, T, self.n_graded, n_planes).transpose(1, 2)
        raw = g_na_spin.unsqueeze(-1) * a_ab
        if self.role3_mode == "conformal_abelian":
            return 4.0 * torch.atan(0.5 * raw)
        return raw

    def _abelian_twin_qkv_60_4(
        self,
        qkv: torch.Tensor,
        phi_twin: torch.Tensor,
        clock: torch.Tensor,
        lambdas_full: torch.Tensor,
        eff_split: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `torch.compile`-fusable QKV + Dekker 60+4 assembly for `role3_mode == 'abelian_twin'`."""
        q_in = qkv[..., :60].transpose(1, 2).float()
        k_in = qkv[..., 60:120].transpose(1, 2).float()
        v_in = qkv[..., 120:184].transpose(1, 2).float()
        H = self.n_heads
        nv, na = self.n_vault, self.n_abelian
        h_na_start = nv + na

        def _dekker_coords(c_sub: torch.Tensor, lam_sub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            z_full = (lam_sub.view(1, -1, 1) * c_sub) * Z_SCALE_64
            if eff_split:
                z_hi_v = z_full.to(torch.bfloat16).float()
                z_lo_v = (z_full - z_hi_v).to(torch.bfloat16).float()
                z_hi = z_full + (z_hi_v - z_full).detach()
                z_lo = z_lo_v.detach()
            else:
                z_hi = z_full
                z_lo = torch.zeros_like(z_full)
            s_t = torch.full_like(z_hi, S_BF16_64)
            return torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1), torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)

        qs: List[torch.Tensor] = []
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []

        # Role 1: Vault
        if nv > 0:
            qv = q_in[:, :nv] * Q_SCALE_60_TO_64
            kv = k_in[:, :nv]
            if self.vault_lambda > 0.0:
                q_dec_v, k_dec_v = _dekker_coords(clock[:, :nv].float(), lambdas_full[:nv].float())
            else:
                z4 = torch.zeros((*qv.shape[:3], 4), device=qv.device, dtype=torch.float32)
                q_dec_v, k_dec_v = z4, z4
            qs.append(torch.cat([qv, q_dec_v], dim=-1))
            ks.append(torch.cat([kv, k_dec_v], dim=-1))
            vs.append(v_in[:, :nv])

        # Role 2: Pure Paper-1 Abelian SO(2) + 60+4 Dekker
        if na > 0:
            s_ab = slice(nv, h_na_start)
            phi_ab = clock[:, s_ab].float().unsqueeze(-1) * self.inv_freq.float().view(1, 1, 1, 32)
            c_ab, s_ab_sin = torch.cos(phi_ab), torch.sin(phi_ab)
            q_dec_ab, k_dec_ab = _dekker_coords(clock[:, s_ab].float(), lambdas_full[s_ab].float())
            qs.append(torch.cat([apply_rotary(q_in[:, s_ab], c_ab[..., :30], s_ab_sin[..., :30]) * Q_SCALE_60_TO_64, q_dec_ab], dim=-1))
            ks.append(torch.cat([apply_rotary(k_in[:, s_ab], c_ab[..., :30], s_ab_sin[..., :30]), k_dec_ab], dim=-1))
            vs.append(apply_rotary(v_in[:, s_ab], c_ab, -s_ab_sin))

        # Role 3: Zero-Base Per-Plane Abelian SO(2)^(2*n_na_blocks) + 60+4 Dekker
        s_na = slice(h_na_start, H)
        ab_pairs = 30 - 2 * self.n_na_blocks
        na_start = 2 * ab_pairs
        c_tw, s_tw = torch.cos(phi_twin), torch.sin(phi_twin)
        q_dec_na, k_dec_na = _dekker_coords(clock[:, s_na].float(), lambdas_full[s_na].float())
        q_tw = apply_rotary(q_in[:, s_na, :, na_start:60], c_tw, s_tw) * Q_SCALE_60_TO_64
        k_tw = apply_rotary(k_in[:, s_na, :, na_start:60], c_tw, s_tw)
        v_tw = apply_rotary(v_in[:, s_na, :, na_start:60], c_tw, -s_tw)
        if ab_pairs > 0:
            phi_r3 = clock[:, s_na].float().unsqueeze(-1) * self.inv_freq.float().view(1, 1, 1, 32)
            c_r3, s_r3 = torch.cos(phi_r3), torch.sin(phi_r3)
            q_pre = apply_rotary(q_in[:, s_na, :, :na_start], c_r3[..., :ab_pairs], s_r3[..., :ab_pairs]) * Q_SCALE_60_TO_64
            k_pre = apply_rotary(k_in[:, s_na, :, :na_start], c_r3[..., :ab_pairs], s_r3[..., :ab_pairs])
            v_pre = apply_rotary(v_in[:, s_na, :, :na_start], c_r3[..., :ab_pairs], -s_r3[..., :ab_pairs])
            v_tl = apply_rotary(v_in[:, s_na, :, 60:64], c_r3[..., 30:32], -s_r3[..., 30:32])
            qs.append(torch.cat([q_pre, q_tw, q_dec_na], dim=-1))
            ks.append(torch.cat([k_pre, k_tw, k_dec_na], dim=-1))
            vs.append(torch.cat([v_pre, v_tw, v_tl], dim=-1))
        else:
            qs.append(torch.cat([q_tw, q_dec_na], dim=-1))
            ks.append(torch.cat([k_tw, k_dec_na], dim=-1))
            vs.append(torch.cat([v_tw, v_in[:, s_na, :, 60:64]], dim=-1))

        return (
            torch.cat(qs, dim=1).to(qkv.dtype).contiguous(),
            torch.cat(ks, dim=1).to(qkv.dtype).contiguous(),
            torch.cat(vs, dim=1).to(qkv.dtype).contiguous(),
        )

    def _abelian_twin_out_64(
        self,
        attn_out: torch.Tensor,
        phi_twin: torch.Tensor,
        clock: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `torch.compile`-fusable output un-rotation for `role3_mode == 'abelian_twin'`."""
        B, H, T, _ = attn_out.shape
        xf = attn_out.float()
        nv, na = self.n_vault, self.n_abelian
        h_na_start = nv + na
        ys: List[torch.Tensor] = []

        if nv > 0:
            ys.append(xf[:, :nv])
        if na > 0:
            s_ab = slice(nv, h_na_start)
            phi_ab = clock[:, s_ab].float().unsqueeze(-1) * self.inv_freq.float().view(1, 1, 1, 32)
            ys.append(apply_rotary(xf[:, s_ab], torch.cos(phi_ab), torch.sin(phi_ab)))

        s_na = slice(h_na_start, H)
        ab_pairs = 30 - 2 * self.n_na_blocks
        na_start = 2 * ab_pairs
        y_tw = apply_rotary(xf[:, s_na, :, na_start:60], torch.cos(phi_twin), torch.sin(phi_twin))
        if ab_pairs > 0:
            phi_r3 = clock[:, s_na].float().unsqueeze(-1) * self.inv_freq.float().view(1, 1, 1, 32)
            c_r3, s_r3 = torch.cos(phi_r3), torch.sin(phi_r3)
            y_pre = apply_rotary(xf[:, s_na, :, :na_start], c_r3[..., :ab_pairs], s_r3[..., :ab_pairs])
            y_tl = apply_rotary(xf[:, s_na, :, 60:64], c_r3[..., 30:32], s_r3[..., 30:32])
            ys.append(torch.cat([y_pre, y_tw, y_tl], dim=-1))
        else:
            ys.append(torch.cat([y_tw, xf[:, s_na, :, 60:64]], dim=-1))

        return torch.cat(ys, dim=1).transpose(1, 2).contiguous().view(B, T, H * 64).to(attn_out.dtype)

    def _apply_vault_mscale(self, q_64: torch.Tensor, start_pos: int) -> torch.Tensor:
        if not self.vault_mscale or self.n_vault <= 0:
            return q_64
        T = q_64.shape[2]
        if start_pos + T <= self.vault_orig_max_len:
            return q_64
        pos = torch.arange(start_pos, start_pos + T, device=q_64.device, dtype=torch.float32).view(1, 1, T, 1)
        scales = ((pos + 1.0) / float(self.vault_orig_max_len)).clamp(min=1.0)
        q_temp = (1.0 + 0.1 * torch.log(scales)).pow(2)
        q_s = q_64.clone()
        q_s[:, : self.n_vault, :, :60] = (q_s[:, : self.n_vault, :, :60].float() * q_temp).to(q_64.dtype)
        return q_s

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x.shape
        qkv = self.qkv_compact(x).view(B, T, self.n_heads, 184)
        if self.split_bf16 and (x.dtype == torch.float16 or qkv.dtype == torch.float16):
            raise ValueError("Dekker 60+4 requires bf16 or fp32.")

        g_clk_full, g_na_spin, _ = self._compute_clocks(x, prev_ema=None)
        clock = torch.cumsum(g_clk_full, dim=-1)  # (B, H, T) fp32
        eff_split = bool(self.split_bf16 and qkv.dtype == torch.bfloat16)
        vault_dekker = self.vault_lambda > 0.0

        if self.role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid", "geope_additive"):
            omega_na = self._compute_omega_na(x, g_na_spin)  # (B, H_graded, N_NA_BLOCKS, T, 3)
            if self.role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid"):
                g_l_na = fast_cayley_quat_scan(omega_na)     # (B, H_graded, N_NA_BLOCKS, T, 4)
            else:
                # Commutative GeoPE Lie-algebra accumulation: G_t = exp(sum_{s<=t} log(Cay_H(omega_s / 2)))
                g_l_na = quat_exp(torch.cumsum(log_quat_cayley(omega_na), dim=3))
            rot_na_v = self.role3_mode != "so3_qk_only"
            n_na_v_heads = 1 if self.role3_mode == "so3_4role_hybrid" else -1
            q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                qkv,
                g_l_na,
                clock,
                self.get_lambdas_full(),
                self.inv_freq,
                self.n_vault,
                self.n_abelian,
                self.n_na_blocks,
                eff_split,
                vault_dekker,
                rot_na_v,
                n_na_v_heads,
            )
            if self.vault_mscale:
                q_64 = self._apply_vault_mscale(q_64, start_pos=0)
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
            out_btd = _graded_out_64_fwd_op(
                attn_out,
                g_l_na,
                clock,
                self.inv_freq,
                self.n_vault,
                self.n_abelian,
                self.n_na_blocks,
                rot_na_v,
                n_na_v_heads,
            )
            diag: Optional[Dict[str, torch.Tensor]] = None
            if return_diagnostics:
                n_slow = max(1, self.n_graded // 2)
                diag = {
                    "g": g_clk_full[:, self.n_vault :].detach(),
                    "g_clk": g_clk_full.detach(),
                    "g_na_spin": g_na_spin.detach(),
                    "clock": clock.detach(),
                    "i_axis_mag": omega_na[..., 0].abs().mean().detach(),
                    "jk_nonabelian_mag": omega_na[..., 1:3].abs().mean().detach(),
                    "i_slow_mag": omega_na[:, :n_slow, :, :, 0].abs().mean().detach(),
                    "jk_slow_mag": omega_na[:, :n_slow, :, :, 1:3].abs().mean().detach(),
                }
            return self.o_proj(out_btd), diag

        # Exact-Twin Abelian Control (`role3_mode == "abelian_twin"`)
        dphi_twin = self._compute_dphi_twin(x, g_na_spin)  # (B, H_graded, T, 2 * N_NA_BLOCKS)
        phi_twin = torch.cumsum(dphi_twin, dim=2)
        q_64, k_64, v_64 = self._abelian_twin_qkv_60_4(qkv, phi_twin, clock, self.get_lambdas_full(), eff_split)
        if self.vault_mscale:
            q_64 = self._apply_vault_mscale(q_64, start_pos=0)
        attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
        out_btd = self._abelian_twin_out_64(attn_out, phi_twin, clock)
        diag = None
        if return_diagnostics:
            n_slow = max(1, self.n_graded // 2)
            zero_s = torch.zeros((), device=x.device, dtype=torch.float32)
            diag = {
                "g": g_clk_full[:, self.n_vault :].detach(),
                "g_clk": g_clk_full.detach(),
                "g_na_spin": g_na_spin.detach(),
                "clock": clock.detach(),
                "i_axis_mag": dphi_twin.abs().mean().detach(),
                "jk_nonabelian_mag": zero_s,
                "i_slow_mag": dphi_twin[:, :n_slow].abs().mean().detach(),
                "jk_slow_mag": zero_s,
            }
        return self.o_proj(out_btd), diag

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
        ema_state: Optional[torch.Tensor],
        cum_clock: torch.Tensor,
        gl_state: torch.Tensor,
    ) -> torch.Tensor:
        """Exact prefill or incremental T=1 write-once immutable KV-cache forward pass."""
        B, T, _ = x.shape
        end_pos = start_pos + T
        if start_pos < 0 or end_pos > k_cache.shape[2]:
            raise ValueError(
                f"KV cache out of bounds: start_pos={start_pos}, T={T}, capacity={k_cache.shape[2]}"
            )
        qkv = self.qkv_compact(x).view(B, T, self.n_heads, 184)
        if self.split_bf16 and (
            x.dtype == torch.float16
            or qkv.dtype == torch.float16
            or k_cache.dtype == torch.float16
            or v_cache.dtype == torch.float16
        ):
            raise ValueError("Dekker 60+4 requires bf16 or fp32.")
        if k_cache.dtype != qkv.dtype or v_cache.dtype != qkv.dtype:
            raise ValueError(
                f"KV cache dtype mismatch: qkv={qkv.dtype}, k_cache={k_cache.dtype}, v_cache={v_cache.dtype}"
            )
        g_clk_full, g_na_spin, new_ema = self._compute_clocks(
            x, prev_ema=None if start_pos == 0 else ema_state
        )
        clock_inc = torch.cumsum(g_clk_full, dim=-1)
        clock_step = clock_inc if start_pos == 0 else (cum_clock.unsqueeze(-1) + clock_inc)
        if new_ema is not None and ema_state is not None:
            ema_state.copy_(new_ema)
        cum_clock.copy_(clock_step[:, :, -1])

        eff_split = bool(self.split_bf16 and qkv.dtype == torch.bfloat16)
        vault_dekker = self.vault_lambda > 0.0

        if self.role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid", "geope_additive"):
            omega_na = self._compute_omega_na(x, g_na_spin)  # (B, H_graded, N_NA_BLOCKS, T, 3)
            if self.role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid"):
                if start_pos == 0:
                    g_l_na = fast_cayley_quat_scan(omega_na)
                elif T == 1:
                    u_step = quat_cayley2(omega_na[:, :, :, 0])
                    g_l_na = quat_normalize(quat_mul(u_step, gl_state)).unsqueeze(3)
                else:
                    p_l = fast_cayley_quat_scan(omega_na)
                    g_l_na = quat_normalize(quat_mul(p_l, gl_state.unsqueeze(3)))
                gl_state.copy_(g_l_na[:, :, :, -1])
            else:
                omega_log = log_quat_cayley(omega_na)
                omega_inc = torch.cumsum(omega_log, dim=3)
                omega_cum = omega_inc if start_pos == 0 else (gl_state.unsqueeze(3) + omega_inc)
                gl_state.copy_(omega_cum[:, :, :, -1])
                g_l_na = quat_exp(omega_cum)

            rot_na_v = self.role3_mode != "so3_qk_only"
            n_na_v_heads = 1 if self.role3_mode == "so3_4role_hybrid" else -1
            q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                qkv,
                g_l_na,
                clock_step,
                self.get_lambdas_full(),
                self.inv_freq,
                self.n_vault,
                self.n_abelian,
                self.n_na_blocks,
                eff_split,
                vault_dekker,
                rot_na_v,
                n_na_v_heads,
            )
        else:
            dphi_twin = self._compute_dphi_twin(x, g_na_spin)  # (B, H_graded, T, 2 * N_NA_BLOCKS)
            phi_inc = torch.cumsum(dphi_twin, dim=2)
            phi_twin = phi_inc if start_pos == 0 else (gl_state.unsqueeze(2) + phi_inc)
            gl_state.copy_(phi_twin[:, :, -1, :])
            q_64, k_64, v_64 = self._abelian_twin_qkv_60_4(qkv, phi_twin, clock_step, self.get_lambdas_full(), eff_split)

        k_cache[:, :, start_pos:end_pos, :] = k_64
        v_cache[:, :, start_pos:end_pos, :] = v_64

        if self.vault_mscale:
            q_64 = self._apply_vault_mscale(q_64, start_pos=start_pos)

        if start_pos == 0 and T > 1:
            attn_out = F.scaled_dot_product_attention(
                q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
            )
        elif T == 1:
            attn_out = F.scaled_dot_product_attention(
                q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
            )
        else:
            q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
            k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
            attn_out = F.scaled_dot_product_attention(
                q_64,
                k_cache[:, :, :end_pos, :],
                v_cache[:, :, :end_pos, :],
                attn_mask=(k_idx <= q_idx),
                is_causal=False,
            )

        if self.role3_mode in ("so3", "so3_qk_only", "so3_4role_hybrid", "geope_additive"):
            out_btd = _graded_out_64_fwd_op(
                attn_out,
                g_l_na,
                clock_step,
                self.inv_freq,
                self.n_vault,
                self.n_abelian,
                self.n_na_blocks,
                self.role3_mode != "so3_qk_only",
                1 if self.role3_mode == "so3_4role_hybrid" else -1,
            )
        else:
            out_btd = self._abelian_twin_out_64(attn_out, phi_twin, clock_step)
        return self.o_proj(out_btd)


# ---------------------------------------------------------------------------
# 4. Full 12-Layer / 124M GPT-2 BPE Backbones (`GradedGaugeBPETransformer124M` & `StandardRoPEBPETransformer124M`)
# ---------------------------------------------------------------------------


VALID_124M_GRADED_ARMS = (
    "graded_so2_so3_dekker_60_4",
    "split_graded_so2_so3_dekker_60_4",
    "split_pure_so3_dekker_60_4",
    "split_pure_so3_qk_only_dekker_60_4",
    "split_4role_so3_hybrid_dekker_60_4",
    "split_geope_additive_dekker_60_4",
    "split_abelian_twin_dekker_60_4",
    "split_conformal_abelian_dekker_60_4",
)

STANDARD_ROPE_124M_ARM = "standard_rope_124m"


def _resolve_graded_clock_mode(arm: str, layer_idx: int) -> str:
    if arm == "graded_so2_so3_dekker_60_4":
        return "ema"
    if arm in (
        "split_graded_so2_so3_dekker_60_4",
        "split_pure_so3_dekker_60_4",
        "split_pure_so3_qk_only_dekker_60_4",
        "split_4role_so3_hybrid_dekker_60_4",
        "split_geope_additive_dekker_60_4",
        "split_abelian_twin_dekker_60_4",
        "split_conformal_abelian_dekker_60_4",
    ):
        return "ema" if layer_idx < 2 else "linear"
    raise ValueError(f"Unknown 124M graded arm {arm!r}; expected one of {VALID_124M_GRADED_ARMS}")


class GradedGaugeBPEBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_vault: int,
        n_abelian: int,
        n_na_blocks: int,
        d_ff: int,
        d_gate_ema: int,
        rope_base: float,
        clock_mode: str,
        vault_lambda: float = 0.0,
        cap_slow_na_lam: bool = False,
        role3_mode: str = "so3",
    ) -> None:
        super().__init__()
        self.norm1 = BPERMSNorm(d_model)
        self.attn = GradedGaugeAttention124M(
            d_model=d_model,
            n_heads=n_heads,
            n_vault=n_vault,
            n_abelian=n_abelian,
            n_na_blocks=n_na_blocks,
            d_gate_ema=d_gate_ema,
            rope_base=rope_base,
            clock_mode=clock_mode,
            vault_lambda=vault_lambda,
            cap_slow_na_lam=cap_slow_na_lam,
            role3_mode=role3_mode,
        )
        self.norm2 = BPERMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        a_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + a_out
        x = x + self.mlp(self.norm2(x))
        return x, diag


@dataclass
class GradedGauge124MConfig:
    """Exact Paper-1 124M GPT-2 BPE config (`123,587,328` baseline params) with Role-Split Graded/Pure-SO(3) Fiber."""

    vocab_size: int = 50304
    d_model: int = 768
    n_heads: int = 12
    n_vault: int = 3
    n_abelian: int = 5
    n_na_blocks: int = 5
    n_layers: int = 12
    base_d_ff: int = 3072
    d_gate_ema: int = 32
    rope_base: float = 10000.0
    param_match: bool = True
    vault_lambda: float = 0.0
    cap_slow_na_lam: bool = False
    role3_mode: str = "so3"


def default_cfg_for_graded_arm(arm: str) -> GradedGauge124MConfig:
    """Canonical preregistered config for each 124M graded/Layout-C arm."""
    if arm in ("graded_so2_so3_dekker_60_4", "split_graded_so2_so3_dekker_60_4"):
        return GradedGauge124MConfig(
            n_vault=3,
            n_abelian=5,
            n_na_blocks=5,
            vault_lambda=0.0,
            cap_slow_na_lam=False,
            role3_mode="so3",
        )
    if arm == "split_pure_so3_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="so3",
        )
    if arm == "split_pure_so3_qk_only_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="so3_qk_only",
        )
    if arm == "split_4role_so3_hybrid_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="so3_4role_hybrid",
        )
    if arm == "split_geope_additive_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="geope_additive",
        )
    if arm == "split_abelian_twin_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="abelian_twin",
        )
    if arm == "split_conformal_abelian_dekker_60_4":
        return GradedGauge124MConfig(
            n_vault=2,
            n_abelian=8,
            n_na_blocks=15,
            vault_lambda=5e-4,
            cap_slow_na_lam=True,
            role3_mode="conformal_abelian",
        )
    raise ValueError(f"Unknown 124M graded arm {arm!r}; expected one of {VALID_124M_GRADED_ARMS}")


def _resolve_role3_mode(cfg: GradedGauge124MConfig, arm: str) -> str:
    if arm == "split_pure_so3_qk_only_dekker_60_4":
        return "so3_qk_only"
    if arm == "split_4role_so3_hybrid_dekker_60_4":
        return "so3_4role_hybrid"
    if arm == "split_geope_additive_dekker_60_4":
        return "geope_additive"
    if arm == "split_abelian_twin_dekker_60_4":
        return "abelian_twin"
    if arm == "split_conformal_abelian_dekker_60_4":
        return "conformal_abelian"
    return cfg.role3_mode


def compute_graded_124m_matched_dff(cfg: GradedGauge124MConfig, arm: str) -> int:
    """Match Paper 1 `standard_rope` (`123,587,328` params) within < 0.02% (never exceeding baseline)."""
    if not cfg.param_match:
        return cfg.base_d_ff
    p_std_attn = 4 * cfg.d_model * cfg.d_model
    role3_mode = _resolve_role3_mode(cfg, arm)
    total_delta = 0
    for li in range(cfg.n_layers):
        cmode = _resolve_graded_clock_mode(arm, li)
        with torch.device("meta"):
            p_arm = sum(
                p.numel()
                for p in GradedGaugeAttention124M(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_vault=cfg.n_vault,
                    n_abelian=cfg.n_abelian,
                    n_na_blocks=cfg.n_na_blocks,
                    d_gate_ema=cfg.d_gate_ema,
                    rope_base=cfg.rope_base,
                    clock_mode=cmode,
                    vault_lambda=cfg.vault_lambda,
                    cap_slow_na_lam=cfg.cap_slow_na_lam,
                    role3_mode=role3_mode,
                ).parameters()
            )
        total_delta += p_arm - p_std_attn
    dff = int(math.floor(cfg.base_d_ff - total_delta / float(cfg.n_layers * 2 * cfg.d_model)))
    # Align Stage-2 Layout-C/Twin arms to multiples of 16 for H100 128-bit bf16 WGMMA fast paths;
    # keep legacy even alignment for Stage-1/pilot checkpoints so existing saved weights stay 100% loadable.
    if arm in (
        "split_pure_so3_dekker_60_4",
        "split_pure_so3_qk_only_dekker_60_4",
        "split_4role_so3_hybrid_dekker_60_4",
        "split_geope_additive_dekker_60_4",
        "split_abelian_twin_dekker_60_4",
        "split_conformal_abelian_dekker_60_4",
    ):
        dff = (dff // 16) * 16
    elif dff % 2 == 1:
        dff -= 1
    return max(64, dff)


class GradedGaugeBPETransformer124M(nn.Module):
    """12-Layer / 124M GPT-2 BPE Transformer with Role-Split Graded/Pure-SO(3) Fiber or Exact-Twin Abelian Control."""

    def __init__(self, cfg: GradedGauge124MConfig, arm: str = "split_graded_so2_so3_dekker_60_4") -> None:
        super().__init__()
        eff_role3 = _resolve_role3_mode(cfg, arm)
        if cfg.role3_mode != eff_role3:
            cfg = GradedGauge124MConfig(**{**cfg.__dict__, "role3_mode": eff_role3})
        self.cfg = cfg
        self.arm = arm
        self.d_ff = compute_graded_124m_matched_dff(cfg, arm)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                GradedGaugeBPEBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    n_vault=cfg.n_vault,
                    n_abelian=cfg.n_abelian,
                    n_na_blocks=cfg.n_na_blocks,
                    d_ff=self.d_ff,
                    d_gate_ema=cfg.d_gate_ema,
                    rope_base=cfg.rope_base,
                    clock_mode=_resolve_graded_clock_mode(arm, li),
                    vault_lambda=cfg.vault_lambda,
                    cap_slow_na_lam=cfg.cap_slow_na_lam,
                    role3_mode=eff_role3,
                )
                for li in range(cfg.n_layers)
            ]
        )
        self.final_norm = BPERMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight-tied embeddings (Paper-1 parity)

        self.apply(self._init_weights)
        if eff_role3 == "abelian_twin":
            axis_std = (0.24 * math.sqrt(2.0)) / math.sqrt(cfg.d_model)
        elif eff_role3 == "conformal_abelian":
            axis_std = (0.12 * math.sqrt(2.0)) / math.sqrt(cfg.d_model)
        else:
            axis_std = 0.12 / math.sqrt(cfg.d_model)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layers))
            nn.init.normal_(blk.mlp[2].weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_layers))
            nn.init.normal_(blk.attn.axis_proj.weight, mean=0.0, std=axis_std)
            if blk.attn.clock_mode == "linear":
                nn.init.normal_(blk.attn.u_proj.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_vault_mscale(self, enabled: bool = True, orig_max_len: int = 1024) -> None:
        if isinstance(orig_max_len, bool) or not isinstance(orig_max_len, int) or orig_max_len < 1:
            raise ValueError(f"orig_max_len must be a positive int, got {orig_max_len!r}")
        for blk in self.blocks:
            blk.attn.set_vault_mscale(enabled=enabled, orig_max_len=orig_max_len)

    def set_rope_scaling(self, mode: str = "none", orig_max_len: int = 1024) -> None:
        # Compatibility hook with Paper 1's eval harness (no-op for native gauge clocks)
        _ = (mode, orig_max_len)

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        H_act = H - self.cfg.n_vault
        H_gr = H - self.cfg.n_vault - self.cfg.n_abelian
        n_na_b = self.cfg.n_na_blocks
        is_twin = self.cfg.role3_mode in ("abelian_twin", "conformal_abelian")
        k_caches, v_caches, ema_states, cum_clocks, gl_states = [], [], [], [], []
        for blk in self.blocks:
            k_caches.append(torch.zeros((batch_size, H, max_seq_len, 64), device=device, dtype=dtype))
            v_caches.append(torch.zeros((batch_size, H, max_seq_len, 64), device=device, dtype=dtype))
            ema_states.append(
                torch.zeros((batch_size, H_act, self.cfg.d_gate_ema), device=device, dtype=torch.float32)
                if blk.attn.clock_mode == "ema"
                else None
            )
            cum_clocks.append(torch.zeros((batch_size, H), device=device, dtype=torch.float32))
            if is_twin:
                gl = torch.zeros((batch_size, H_gr, 2 * n_na_b), device=device, dtype=torch.float32)
            elif self.cfg.role3_mode == "geope_additive":
                gl = torch.zeros((batch_size, H_gr, n_na_b, 3), device=device, dtype=torch.float32)
            else:
                gl = torch.zeros((batch_size, H_gr, n_na_b, 4), device=device, dtype=torch.float32)
                gl[..., 0] = 1.0
            gl_states.append(gl)
        return {
            "k": k_caches,
            "v": v_caches,
            "ema": ema_states,
            "clock": cum_clocks,
            "gl": gl_states,
            "gr": [None] * L,
            "pos": 0,
        }

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        last_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, torch.Tensor]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)
        x = self.final_norm(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss, diags
        if last_only:
            return self.lm_head(x[:, -1:, :]), None, diags
        return self.lm_head(x), None, diags

    def forward_with_kv_cache(
        self,
        idx: torch.Tensor,
        cache: Dict[str, Any],
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        start_pos = int(cache["pos"])
        end_pos = start_pos + idx.shape[1]
        cap = cache["k"][0].shape[2]
        if start_pos < 0 or end_pos > cap:
            raise ValueError(f"KV cache out of bounds: start_pos={start_pos}, T={idx.shape[1]}, capacity={cap}")
        k0_dt = cache["k"][0].dtype
        for li in range(len(self.blocks)):
            if cache["k"][li].dtype != k0_dt or cache["v"][li].dtype != k0_dt:
                raise ValueError(
                    f"Heterogeneous KV cache dtypes at layer {li}: k={cache['k'][li].dtype}, v={cache['v'][li].dtype}, expected={k0_dt}"
                )
        if k0_dt == torch.float16 and any(blk.attn.split_bf16 for blk in self.blocks):
            raise ValueError("Dekker 60+4 requires bf16 or fp32.")
        x = self.tok_emb(idx)
        for li, blk in enumerate(self.blocks):
            a_out = blk.attn.forward_with_kv_cache(
                blk.norm1(x),
                cache["k"][li],
                cache["v"][li],
                start_pos=start_pos,
                ema_state=cache["ema"][li],
                cum_clock=cache["clock"][li],
                gl_state=cache["gl"][li],
            )
            x = x + a_out
            x = x + blk.mlp(blk.norm2(x))
        cache["pos"] = end_pos
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])


@dataclass
class StandardRoPE124MConfig:
    """Exact Paper-1 124M standard RoPE baseline (`123,587,328` params, `d_ff = 3072`)."""

    vocab_size: int = 50304
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    d_ff: int = 3072
    rope_base: float = 10000.0


class StandardRoPEAttention124M(nn.Module):
    def __init__(self, d_model: int = 768, n_heads: int = 12, rope_base: float = 10000.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.rope_base = float(rope_base)
        self.rope_scaling_mode: str = "none"
        self.rope_orig_max_len: int = 1024
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        orig_inv_freq = self.inv_freq
        ret = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype in (torch.bfloat16, torch.float16):
            if orig_inv_freq.device.type != "meta":
                self.inv_freq = orig_inv_freq.to(device=self.inv_freq.device, dtype=torch.float32)
            else:
                self.inv_freq = self.inv_freq.to(dtype=torch.float32)
        return ret

    def _scaled_inv_freq(self, seq_len: int) -> Tuple[torch.Tensor, float]:
        if self.rope_scaling_mode == "none" or seq_len <= self.rope_orig_max_len:
            return self.inv_freq.float(), 1.0
        scale = float(seq_len) / float(self.rope_orig_max_len)
        if self.rope_scaling_mode == "dynamic_ntk":
            ntk_base = self.rope_base * (scale ** (self.d_head / max(2, self.d_head - 2)))
            eff_freq = 1.0 / (
                ntk_base ** (torch.arange(0, self.d_head, 2, device=self.inv_freq.device, dtype=torch.float32) / self.d_head)
            )
            return eff_freq, 1.0
        if self.rope_scaling_mode == "yarn":
            inv_f = self.inv_freq.float()
            wavelengths = 2.0 * math.pi / inv_f
            rotations = float(self.rope_orig_max_len) / wavelengths
            ramp = ((rotations - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0)
            eff_freq = (1.0 - ramp) * (inv_f / scale) + ramp * inv_f
            mscale = 0.1 * math.log(scale) + 1.0
            return eff_freq, mscale
        raise ValueError(f"Unknown rope_scaling_mode: {self.rope_scaling_mode!r}")

    def _dynamic_angles_and_mscale(
        self, start_pos: int, T: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(start_pos, start_pos + T, device=device, dtype=torch.float32)
        scales = ((pos + 1.0) / float(self.rope_orig_max_len)).clamp(min=1.0)
        p_idx = torch.arange(0, self.d_head, 2, device=device, dtype=torch.float32) / float(self.d_head)
        if self.rope_scaling_mode == "true_dynamic_ntk":
            ntk_bases = self.rope_base * (scales ** (self.d_head / max(2, self.d_head - 2)))
            eff_freqs = 1.0 / (ntk_bases.unsqueeze(-1) ** p_idx.unsqueeze(0))
            angles = (pos.unsqueeze(-1) * eff_freqs).view(1, 1, T, -1)
            mscale = torch.ones((1, 1, T, 1), device=device, dtype=torch.float32)
            return angles, mscale
        inv_f = self.inv_freq.float()
        wavelengths = 2.0 * math.pi / inv_f
        rotations = float(self.rope_orig_max_len) / wavelengths
        ramp = ((rotations - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0).unsqueeze(0)
        base_f = inv_f.unsqueeze(0)
        eff_freqs = (1.0 - ramp) * (base_f / scales.unsqueeze(-1)) + ramp * base_f
        angles = (pos.unsqueeze(-1) * eff_freqs).view(1, 1, T, -1)
        mscale = torch.where(scales > 1.0, 0.1 * torch.log(scales) + 1.0, torch.ones_like(scales)).view(1, 1, T, 1)
        return angles, mscale

    def _rot_qk(
        self, q: torch.Tensor, k: torch.Tensor, start_pos: int, total_seq_len: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T = q.shape[2]
        if self.rope_scaling_mode in ("true_dynamic_ntk", "true_dynamic_yarn"):
            ang, ms = self._dynamic_angles_and_mscale(start_pos, T, q.device)
            c_p, s_p = torch.cos(ang), torch.sin(ang)
            q_r = (apply_rotary(q.float(), c_p, s_p) * ms).to(q.dtype)
            k_r = (apply_rotary(k.float(), c_p, s_p) * ms).to(k.dtype)
            return q_r, k_r
        eff_len = total_seq_len if total_seq_len is not None else (start_pos + T)
        eff_freq, mscale = self._scaled_inv_freq(eff_len)
        pos = torch.arange(start_pos, start_pos + T, device=q.device, dtype=torch.float32).view(1, 1, T, 1)
        ang = pos * eff_freq.view(1, 1, 1, -1)
        c_p, s_p = torch.cos(ang), torch.sin(ang)
        q_r = (apply_rotary(q.float(), c_p, s_p) * mscale).to(q.dtype)
        k_r = (apply_rotary(k.float(), c_p, s_p) * mscale).to(k.dtype)
        return q_r, k_r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = self._rot_qk(q, k, start_pos=0, total_seq_len=T)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        B, T, D = x.shape
        end_pos = start_pos + T
        if start_pos < 0 or end_pos > k_cache.shape[2]:
            raise ValueError(
                f"KV cache out of bounds: start_pos={start_pos}, T={T}, capacity={k_cache.shape[2]}"
            )
        H, Dh = self.n_heads, self.d_head
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        if k_cache.dtype != qkv.dtype or v_cache.dtype != qkv.dtype:
            raise ValueError(
                f"KV cache dtype mismatch: qkv={qkv.dtype}, k_cache={k_cache.dtype}, v_cache={v_cache.dtype}"
            )
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = self._rot_qk(q, k, start_pos=start_pos, total_seq_len=max(end_pos, k_cache.shape[2]))
        k_cache[:, :, start_pos:end_pos, :] = k
        v_cache[:, :, start_pos:end_pos, :] = v
        if start_pos == 0 and T > 1:
            out = F.scaled_dot_product_attention(
                q, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=True
            )
        elif T == 1:
            out = F.scaled_dot_product_attention(
                q, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], is_causal=False
            )
        else:
            q_idx = torch.arange(start_pos, end_pos, device=x.device).view(T, 1)
            k_idx = torch.arange(0, end_pos, device=x.device).view(1, end_pos)
            out = F.scaled_dot_product_attention(
                q,
                k_cache[:, :, :end_pos, :],
                v_cache[:, :, :end_pos, :],
                attn_mask=(k_idx <= q_idx),
                is_causal=False,
            )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class StandardRoPEBPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, rope_base: float) -> None:
        super().__init__()
        self.norm1 = BPERMSNorm(d_model)
        self.attn = StandardRoPEAttention124M(d_model=d_model, n_heads=n_heads, rope_base=rope_base)
        self.norm2 = BPERMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class StandardRoPEBPETransformer124M(nn.Module):
    """Exact 123,587,328-parameter Paper-1 Standard RoPE Transformer baseline with full KV-cache & eval parity."""

    def __init__(self, cfg: Optional[StandardRoPE124MConfig] = None, arm: str = STANDARD_ROPE_124M_ARM) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else StandardRoPE124MConfig()
        self.arm = arm
        self.d_ff = self.cfg.d_ff

        self.tok_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                StandardRoPEBPEBlock(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    rope_base=self.cfg.rope_base,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = BPERMSNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.cfg.n_layers))
            nn.init.normal_(blk.mlp[2].weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.cfg.n_layers))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_vault_mscale(self, enabled: bool = True, orig_max_len: int = 1024) -> None:
        if isinstance(orig_max_len, bool) or not isinstance(orig_max_len, int) or orig_max_len < 1:
            raise ValueError(f"orig_max_len must be a positive int, got {orig_max_len!r}")
        _ = enabled

    def set_rope_scaling(self, mode: str = "none", orig_max_len: int = 1024) -> None:
        if mode not in ("none", "dynamic_ntk", "yarn", "true_dynamic_ntk", "true_dynamic_yarn"):
            raise ValueError(f"Unknown rope_scaling_mode: {mode!r}")
        if isinstance(orig_max_len, bool) or not isinstance(orig_max_len, int) or orig_max_len < 1:
            raise ValueError(f"orig_max_len must be a positive int, got {orig_max_len!r}")
        for blk in self.blocks:
            blk.attn.rope_scaling_mode = mode
            blk.attn.rope_orig_max_len = orig_max_len

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        Dh = self.cfg.d_model // H
        return {
            "k": [torch.zeros((batch_size, H, max_seq_len, Dh), device=device, dtype=dtype) for _ in range(L)],
            "v": [torch.zeros((batch_size, H, max_seq_len, Dh), device=device, dtype=dtype) for _ in range(L)],
            "ema": [None] * L,
            "clock": [None] * L,
            "gl": [None] * L,
            "gr": [None] * L,
            "pos": 0,
        }

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        last_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, torch.Tensor]]]]:
        _ = return_diagnostics
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss, None
        if last_only:
            return self.lm_head(x[:, -1:, :]), None, None
        return self.lm_head(x), None, None

    def forward_with_kv_cache(
        self,
        idx: torch.Tensor,
        cache: Dict[str, Any],
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        start_pos = int(cache["pos"])
        end_pos = start_pos + idx.shape[1]
        cap = cache["k"][0].shape[2]
        if start_pos < 0 or end_pos > cap:
            raise ValueError(f"KV cache out of bounds: start_pos={start_pos}, T={idx.shape[1]}, capacity={cap}")
        k0_dt = cache["k"][0].dtype
        for li in range(len(self.blocks)):
            if cache["k"][li].dtype != k0_dt or cache["v"][li].dtype != k0_dt:
                raise ValueError(
                    f"Heterogeneous KV cache dtypes at layer {li}: k={cache['k'][li].dtype}, v={cache['v'][li].dtype}, expected={k0_dt}"
                )
        x = self.tok_emb(idx)
        for li, blk in enumerate(self.blocks):
            a_out = blk.attn.forward_with_kv_cache(
                blk.norm1(x),
                cache["k"][li],
                cache["v"][li],
                start_pos=start_pos,
            )
            x = x + a_out
            x = x + blk.mlp(blk.norm2(x))
        cache["pos"] = end_pos
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])
