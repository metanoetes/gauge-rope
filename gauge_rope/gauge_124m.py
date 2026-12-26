"""124M-Scale (`12L, d=768, H=12, d_head=64`) Quaternionic Helical Gauge Transformer (`60+4` Dekker FA3).

Synthesizes:
1. **Non-Abelian `SO(3)+1` / `SO(4)` 4D Block-Diagonal Gauge Holonomy (`15` Q/K blocks + `4` Dekker = `64`; `16` V blocks = `64`):**
   Runs inside 100% unmodified Hopper cuDNN FlashAttention-3 (`is_causal=True`) with write-once immutable KV caches.
2. **Exact Two-Level Triton `tl.associative_scan` Quaternion Prefix Product + Exact `O(T)` Reverse-Cumsum Analytical Backward:**
   - Forward: 3-stage parallel chunked quaternion scan (`BLOCK_T = 128`, exact unit-norm renormalization per stage).
   - Backward: Exact Lie-group closed-form reverse cumsum `du_t = G_t (*) [rev_cumsum(G_s* (*) dG_s)] (*) G_{t-1}*`
     (zero reverse loops, `O(T)` memory, `torch.compile`-safe via `@torch.library.custom_op`).
3. **14-Bit Dekker Double-`bf16` Helical Damping (`60+4`, zero clamp, zero dead QKV weights):**
   Identical `s_bf16 = 181/64 = 2.828125` anchor to Paper 1 (`bpe_124m.py`) for 100% apples-to-apples `124M` comparison.
4. **Compact Multi-Scale Per-Head Lie Generator (`< 0.6%` param overhead):**
   Scales a compact per-head 3D (`SO(3)`) or 6D (`SO(4)`) axis-angle projection across the 16 multi-scale frequency bands
   `theta_b`, initialized smoothly around Paper 1's `SO(2)^2` `i`-axis spectrum so `SO(4)` strictly nests Paper 1 at step 0.
5. **Four Parameter-Matched `123.59M` Arms:**
   - `so3_globe_dekker_60_4`: All-layer role-split EMA clock + `SO(3)+1` 3D globe + `60+4` Dekker FA3.
   - `so4_twin_dekker_60_4`: All-layer role-split EMA clock + `SO(4)` twin-gyro + `60+4` Dekker FA3.
   - `split_so3_globe_dekker_60_4`: `L0-L1` role-split EMA + `L2-L11` multi-bias 1-float linear clock + `SO(3)+1`.
   - `split_so4_twin_dekker_60_4`: `L0-L1` role-split EMA + `L2-L11` multi-bias 1-float linear clock + `SO(4)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import quat_act_so3, quat_act_so4, quat_conj, quat_exp, quat_mul, quat_normalize

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

S_BF16_64 = 181.0 / 64.0  # 2.828125 (exact bf16 binary constant, matching Paper 1 bpe_124m.py)
Z_SCALE_64 = 8.0 / S_BF16_64
Q_SCALE_60_TO_64 = math.sqrt(64.0 / 60.0)


# ---------------------------------------------------------------------------
# 1. Two-Level TensorCore Chunked EMA Scan (O(T) Memory, Paper-1 Parity)
# ---------------------------------------------------------------------------


def chunked_ema_prev_scan_124m(
    u: torch.Tensor,
    gammas: torch.Tensor,
    chunk_size: int = 128,
    use_bf16_tc: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strict causal EMA `S_{t-1}` for `(B, H, T, D_g)` in O(T) memory."""
    B, H, T, Dg = u.shape
    device = u.device
    g_f = gammas.float().clamp(1e-7, 1.0 - 1e-7)

    if T == 1:
        s_prev = torch.zeros_like(u, dtype=torch.float32)
        last = (1.0 - g_f.view(1, H, 1)) * u[:, :, 0, :].float()
        return s_prev, last

    C = min(chunk_size, T)
    n_chunks = (T + C - 1) // C
    T_pad = n_chunks * C
    u_pad = F.pad(u, (0, 0, 0, T_pad - T)) if T_pad > T else u
    u_chunks = u_pad.view(B, H, n_chunks, C, Dg)

    idx = torch.arange(C, device=device, dtype=torch.float32)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    end_off = (C - 1.0) - idx
    log_g = torch.log(g_f).view(H, 1, 1)
    one_minus_g = (1.0 - g_f).view(H, 1, 1)

    w_end = (1.0 - g_f).view(H, 1) * torch.exp(torch.log(g_f).view(H, 1) * end_off.view(1, C))
    if use_bf16_tc and u.is_cuda:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end.to(torch.bfloat16), u_chunks.to(torch.bfloat16)).float()
    else:
        chunk_ends = torch.einsum("hc,bhncd->bhnd", w_end, u_chunks.float())

    if n_chunks > 1:
        n_idx = torch.arange(n_chunks, device=device, dtype=torch.float32)
        n_diff = n_idx.unsqueeze(1) - n_idx.unsqueeze(0) - 1.0
        inter_mask = (n_idx.unsqueeze(1) > n_idx.unsqueeze(0)).unsqueeze(0)
        log_g_chunk = torch.log(g_f) * float(C)
        inter_L = torch.where(
            inter_mask,
            torch.exp((log_g_chunk.view(H, 1, 1) * n_diff.clamp(min=0.0).unsqueeze(0)).clamp(min=-80.0)),
            torch.zeros((H, n_chunks, n_chunks), device=device, dtype=torch.float32),
        )
        chunk_init = torch.einsum("hmn,bhnd->bhmd", inter_L, chunk_ends)
        last_state_pad = torch.exp(log_g_chunk.clamp(min=-80.0)).view(1, H, 1) * chunk_init[:, :, -1, :] + chunk_ends[:, :, -1, :]
    else:
        chunk_init = torch.zeros((B, H, 1, Dg), device=device, dtype=torch.float32)
        last_state_pad = chunk_ends[:, :, 0, :]

    strict_mask = (diff > 0).unsqueeze(0)
    intra_L = torch.where(
        strict_mask,
        one_minus_g * torch.exp(log_g * (diff - 1.0).clamp(min=0.0).unsqueeze(0)),
        torch.zeros((H, C, C), device=device, dtype=torch.float32),
    )
    if use_bf16_tc and u.is_cuda:
        intra_prev = torch.einsum("hij,bhnjd->bhnid", intra_L.to(torch.bfloat16), u_chunks.to(torch.bfloat16)).float()
    else:
        intra_prev = torch.einsum("hij,bhnjd->bhnid", intra_L, u_chunks.float())

    decay_in = torch.exp(torch.log(g_f).view(1, H, 1, 1, 1) * idx.view(1, 1, 1, C, 1))
    s_prev_pad = intra_prev + decay_in * chunk_init.unsqueeze(3)
    s_prev = s_prev_pad.reshape(B, H, T_pad, Dg)[:, :, :T, :]

    if T_pad == T:
        last_state = last_state_pad
    else:
        last_state = g_f.view(1, H, 1) * s_prev[:, :, T - 1, :] + (1.0 - g_f.view(1, H, 1)) * u[:, :, T - 1, :].float()
    return s_prev, last_state


# ---------------------------------------------------------------------------
# 2. Fused Triton Two-Level Parallel Quaternion Scan + Closed-Form O(T) Bwd
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _qmul_combine_rev(a0, a1, a2, a3, b0, b1, b2, b3):
        """Associative combine for left-product scan: combine(older=a, newer=b) = b (*) a.

        Note: tl.associative_scan calls combine(left, right) where `left` is earlier in time
        and `right` is later in time. Left-product G_t = u_t (*) G_{t-1} therefore evaluates b (*) a.
        """
        r0 = b0 * a0 - b1 * a1 - b2 * a2 - b3 * a3
        r1 = b0 * a1 + b1 * a0 + b2 * a3 - b3 * a2
        r2 = b0 * a2 - b1 * a3 + b2 * a0 + b3 * a1
        r3 = b0 * a3 + b1 * a2 - b2 * a1 + b3 * a0
        inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
        return r0 * inv_n, r1 * inv_n, r2 * inv_n, r3 * inv_n

    @triton.jit
    def _quat_chunk_scan_fwd_kernel(
        U_ptr,
        P_ptr,
        M_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Stage 1: Intra-chunk associative quaternion prefix scan in registers (`BLOCK_T = 128`).

        Input layout: U_ptr has flattened shape `(N_CHAINS, T, 4)` contiguous.
        Writes intra-chunk prefix `P` `(N_CHAINS, T, 4)` and chunk totals `M` `(N_CHAINS, N_CHUNKS, 4)`.
        """
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T
        base = (chain * T + offs_t) * 4

        u0 = tl.load(U_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        u1 = tl.load(U_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)
        inv_n = tl.rsqrt(tl.maximum(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3, 1e-12))
        u0, u1, u2, u3 = u0 * inv_n, u1 * inv_n, u2 * inv_n, u3 * inv_n

        p0, p1, p2, p3 = tl.associative_scan((u0, u1, u2, u3), axis=0, combine_fn=_qmul_combine_rev)

        tl.store(P_ptr + base + 0, p0, mask=mask)
        tl.store(P_ptr + base + 1, p1, mask=mask)
        tl.store(P_ptr + base + 2, p2, mask=mask)
        tl.store(P_ptr + base + 3, p3, mask=mask)

        # Extract final element of chunk (since padded positions carry identity (1,0,0,0), index BLOCK_T-1 == chunk total!)
        is_last = tl.arange(0, BLOCK_T) == (BLOCK_T - 1)
        m0 = tl.sum(tl.where(is_last, p0, 0.0), axis=0)
        m1 = tl.sum(tl.where(is_last, p1, 0.0), axis=0)
        m2 = tl.sum(tl.where(is_last, p2, 0.0), axis=0)
        m3 = tl.sum(tl.where(is_last, p3, 0.0), axis=0)

        m_off = (chain * N_CHUNKS + chunk) * 4
        tl.store(M_ptr + m_off + 0, m0)
        tl.store(M_ptr + m_off + 1, m1)
        tl.store(M_ptr + m_off + 2, m2)
        tl.store(M_ptr + m_off + 3, m3)

    @triton.jit
    def _quat_inter_chunk_apply_kernel(
        P_ptr,
        E_ptr,
        G_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Stage 3: Apply exclusive chunk entry orientation E_chunk to intra-chunk prefix P: G = P (*) E."""
        chain = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

        offs_t = chunk * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs_t < T
        base = (chain * T + offs_t) * 4

        p0 = tl.load(P_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        p1 = tl.load(P_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        p2 = tl.load(P_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        p3 = tl.load(P_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        if chunk == 0:
            g0, g1, g2, g3 = p0, p1, p2, p3
        else:
            e_off = (chain * N_CHUNKS + (chunk - 1)) * 4
            e0 = tl.load(E_ptr + e_off + 0).to(tl.float32)
            e1 = tl.load(E_ptr + e_off + 1).to(tl.float32)
            e2 = tl.load(E_ptr + e_off + 2).to(tl.float32)
            e3 = tl.load(E_ptr + e_off + 3).to(tl.float32)
            r0 = p0 * e0 - p1 * e1 - p2 * e2 - p3 * e3
            r1 = p0 * e1 + p1 * e0 + p2 * e3 - p3 * e2
            r2 = p0 * e2 - p1 * e3 + p2 * e0 + p3 * e1
            r3 = p0 * e3 + p1 * e2 - p2 * e1 + p3 * e0
            inv_n = tl.rsqrt(tl.maximum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3, 1e-12))
            g0, g1, g2, g3 = r0 * inv_n, r1 * inv_n, r2 * inv_n, r3 * inv_n

        tl.store(G_ptr + base + 0, g0, mask=mask)
        tl.store(G_ptr + base + 1, g1, mask=mask)
        tl.store(G_ptr + base + 2, g2, mask=mask)
        tl.store(G_ptr + base + 3, g3, mask=mask)


    @triton.jit
    def _add3_combine(a1, a2, a3, b1, b2, b3):
        return a1 + b1, a2 + b2, a3 + b3

    @triton.jit
    def _quat_bwd_chunk_revsum_kernel(
        G_ptr,
        DG_ptr,
        R_ptr,
        M_ptr,
        T,
        N_CHUNKS,
        BLOCK_T: tl.constexpr,
    ):
        """Backward Stage 1: Intra-chunk reverse cumsum of su(2)-projected Im(G* (*) dG)."""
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

        # Im(G* (*) dG): exact su(2) tangent projection (radial channel 0 dropped)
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
    def _quat_bwd_apply_kernel(
        U_ptr,
        G_ptr,
        R_ptr,
        SUF_ptr,
        DU_ptr,
        T,
        N_CHUNKS,
        HAS_SUFFIX: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Backward Stage 3: Combine intra-chunk + inter-chunk suffix and compute exact tangent du."""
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

        # G_{t-1} with G_{-1} = (1, 0, 0, 0)
        offs_prev = tl.maximum(offs_t - 1, 0)
        mask_prev = (offs_t > 0) & mask
        prev4 = (chain * T + offs_prev) * 4
        gp0 = tl.load(G_ptr + prev4 + 0, mask=mask_prev, other=1.0).to(tl.float32)
        gp1 = tl.load(G_ptr + prev4 + 1, mask=mask_prev, other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + prev4 + 2, mask=mask_prev, other=0.0).to(tl.float32)
        gp3 = tl.load(G_ptr + prev4 + 3, mask=mask_prev, other=0.0).to(tl.float32)

        # du_unit = adj (*) G_{t-1}*
        du0 = a0 * gp0 + a1 * gp1 + a2 * gp2 + a3 * gp3
        du1 = -a0 * gp1 + a1 * gp0 - a2 * gp3 + a3 * gp2
        du2 = -a0 * gp2 + a1 * gp3 + a2 * gp0 - a3 * gp1
        du3 = -a0 * gp3 - a1 * gp2 + a2 * gp1 + a3 * gp0

        # Propagate through u_unit = u / ||u||
        u0 = tl.load(U_ptr + base4 + 0, mask=mask, other=1.0).to(tl.float32)
        u1 = tl.load(U_ptr + base4 + 1, mask=mask, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + base4 + 2, mask=mask, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + base4 + 3, mask=mask, other=0.0).to(tl.float32)
        inv_u = tl.rsqrt(tl.maximum(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3, 1e-16))
        uh0, uh1, uh2, uh3 = u0 * inv_u, u1 * inv_u, u2 * inv_u, u3 * inv_u
        dot = du0 * uh0 + du1 * uh1 + du2 * uh2 + du3 * uh3

        tl.store(DU_ptr + base4 + 0, (du0 - dot * uh0) * inv_u, mask=mask)
        tl.store(DU_ptr + base4 + 1, (du1 - dot * uh1) * inv_u, mask=mask)
        tl.store(DU_ptr + base4 + 2, (du2 - dot * uh2) * inv_u, mask=mask)
        tl.store(DU_ptr + base4 + 3, (du3 - dot * uh3) * inv_u, mask=mask)


def _parallel_quat_scan_pytorch(u_nct4: torch.Tensor) -> torch.Tensor:
    """Exact Kogge-Stone scan on flattened `(N_CHAINS, T, 4)` unit quaternions."""
    T = u_nct4.shape[1]
    g = quat_normalize(u_nct4.float())
    step = 1
    while step < T:
        g_hi = quat_normalize(quat_mul(g[:, step:], g[:, :-step]))
        g = torch.cat([g[:, :step], g_hi], dim=1)
        step <<= 1
    return g


@torch.library.custom_op("gauge::quat_scan_fwd", mutates_args=())
def _quat_scan_fwd_op(u_bhb4t4: torch.Tensor) -> torch.Tensor:
    """Forward cumulative unit-quaternion left-product along time dim=-2 on shape `(..., T, 4)`."""
    orig_shape = u_bhb4t4.shape
    T = orig_shape[-2]
    u_flat = u_bhb4t4.float().contiguous().view(-1, T, 4)
    N = u_flat.shape[0]

    if HAS_TRITON and u_flat.is_cuda and T >= 32:
        BLOCK_T = 128
        n_chunks = (T + BLOCK_T - 1) // BLOCK_T
        p_buf = torch.empty_like(u_flat)
        m_buf = torch.empty((N, n_chunks, 4), dtype=torch.float32, device=u_flat.device)
        _quat_chunk_scan_fwd_kernel[(N, n_chunks)](
            u_flat, p_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        if n_chunks == 1:
            return p_buf.view(orig_shape)
        # Stage 2: tiny inter-chunk scan over n_chunks (8 at T=1024, 32 at T=4096, 128 at T=16384)
        e_buf = _parallel_quat_scan_pytorch(m_buf).contiguous()
        g_out = torch.empty_like(u_flat)
        _quat_inter_chunk_apply_kernel[(N, n_chunks)](
            p_buf, e_buf, g_out, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        return g_out.view(orig_shape)

    return _parallel_quat_scan_pytorch(u_flat).view(orig_shape)


@_quat_scan_fwd_op.register_fake
def _(u_bhb4t4: torch.Tensor) -> torch.Tensor:
    return u_bhb4t4.new_empty(u_bhb4t4.shape, dtype=torch.float32)


def _quat_scan_setup_context(ctx: Any, inputs: Tuple[torch.Tensor], output: torch.Tensor) -> None:
    (u_in,) = inputs
    ctx.save_for_backward(u_in, output)


@torch.library.custom_op("gauge::quat_scan_bwd", mutates_args=())
def _quat_scan_bwd_op(u_in: torch.Tensor, g: torch.Tensor, grad_g: torch.Tensor) -> torch.Tensor:
    """Exact O(T) Lie-group closed-form reverse-cumsum backward wrapped as a custom_op (torch.compile-fast!)."""
    orig_shape = u_in.shape
    T = orig_shape[-2]
    if HAS_TRITON and u_in.is_cuda and T >= 32:
        u_flat = u_in.float().contiguous().view(-1, T, 4)
        g_flat = g.float().contiguous().view(-1, T, 4)
        dg_flat = grad_g.float().contiguous().view(-1, T, 4)
        N = u_flat.shape[0]
        BLOCK_T = 128
        n_chunks = (T + BLOCK_T - 1) // BLOCK_T
        r_buf = torch.empty((N, T, 3), dtype=torch.float32, device=u_flat.device)
        m_buf = torch.empty((N, n_chunks, 3), dtype=torch.float32, device=u_flat.device)
        _quat_bwd_chunk_revsum_kernel[(N, n_chunks)](
            g_flat, dg_flat, r_buf, m_buf, T=T, N_CHUNKS=n_chunks, BLOCK_T=BLOCK_T
        )
        if n_chunks > 1:
            m_shift = torch.cat([m_buf[:, 1:, :], torch.zeros_like(m_buf[:, :1, :])], dim=1)
            suf_buf = torch.flip(torch.cumsum(torch.flip(m_shift, dims=[1]), dim=1), dims=[1]).contiguous()
            has_suf = True
        else:
            suf_buf = m_buf
            has_suf = False
        du_flat = torch.empty_like(u_flat)
        _quat_bwd_apply_kernel[(N, n_chunks)](
            u_flat, g_flat, r_buf, suf_buf, du_flat, T=T, N_CHUNKS=n_chunks, HAS_SUFFIX=has_suf, BLOCK_T=BLOCK_T
        )
        return du_flat.view(orig_shape).to(u_in.dtype)

    g_f = g.float()
    dg_f = grad_g.float()
    u_f = u_in.float()
    terms_raw = quat_mul(quat_conj(g_f), dg_f)
    terms = torch.cat([torch.zeros_like(terms_raw[..., :1]), terms_raw[..., 1:]], dim=-1)
    s_rev = torch.flip(torch.cumsum(torch.flip(terms, dims=[-2]), dim=-2), dims=[-2])
    adj = quat_mul(g_f, s_rev)

    ident = torch.zeros_like(g_f[..., :1, :])
    ident[..., 0] = 1.0
    g_prev = torch.cat([ident, g_f[..., :-1, :]], dim=-2)
    du_unit = quat_mul(adj, quat_conj(g_prev))

    u_norm_sq = (u_f * u_f).sum(dim=-1, keepdim=True).clamp(min=1e-16)
    u_norm = torch.sqrt(u_norm_sq)
    u_hat = u_f / u_norm
    du = (du_unit - (du_unit * u_hat).sum(dim=-1, keepdim=True) * u_hat) / u_norm
    return du.to(u_in.dtype).contiguous()


@_quat_scan_bwd_op.register_fake
def _(u_in: torch.Tensor, g: torch.Tensor, grad_g: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(u_in, memory_format=torch.contiguous_format)


def _quat_scan_backward(ctx: Any, grad_g: torch.Tensor) -> torch.Tensor:
    u_in, g = ctx.saved_tensors
    return _quat_scan_bwd_op(u_in, g, grad_g)


_quat_scan_fwd_op.register_autograd(_quat_scan_backward, setup_context=_quat_scan_setup_context)


def fast_quat_scan(u_bhb4t4: torch.Tensor) -> torch.Tensor:
    """Fast `torch.compile`-safe cumulative unit-quaternion scan on shape `(..., T, 4)`."""
    return _quat_scan_fwd_op(u_bhb4t4)


# ---------------------------------------------------------------------------
# 3. Fused Dekker 60+4 + Quaternion QKV/Output Ops (SO(3)+1 & SO(4))
# ---------------------------------------------------------------------------


if HAS_TRITON:

    @triton.jit
    def _qmul_inline(a0, a1, a2, a3, b0, b1, b2, b3):
        return (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        )

    @triton.jit
    def _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, v0, v1, v2, v3):
        """Evaluate g_L (*) v (*) g_R* inline in registers."""
        t0, t1, t2, t3 = _qmul_inline(gl0, gl1, gl2, gl3, v0, v1, v2, v3)
        return _qmul_inline(t0, t1, t2, t3, gr0, -gr1, -gr2, -gr3)

    @triton.jit
    def _gauge_qkv_60_4_fwd_kernel(
        QKV_ptr,
        GL_ptr,
        GR_ptr,
        C_ptr,
        LAM_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        IS_SO4: tl.constexpr,
        SPLIT_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Fused Q/K/V quaternion inverse-sandwich + 60+4 Dekker assembly + transpose into (B, H, T, 64).

        QKV_ptr: `(B, T, H, 184)` = `[60 Q, 60 K, 64 V]`.
        GL_ptr / GR_ptr: `(B, H, 16, T, 4)` unit quaternions in fp32 (GR_ptr == GL_ptr when IS_SO4=False).
        """
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_b = tl.arange(0, 16).to(tl.int64)  # 16 4D blocks (0..14 content QK, 15 Dekker QK; 0..15 V)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_b[None, :] < 15

        # Load cumulative clock & Dekker helical coordinates for this head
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

        # Load unit quaternions GL, GR of shape (B, H, 16, T, 4) -> (BLOCK_T, 16)
        g_off = (((b * H + h) * 16 + offs_b[None, :]) * T + offs_t64[:, None]) * 4
        gl0 = tl.load(GL_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
        gl1 = tl.load(GL_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
        gl2 = tl.load(GL_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
        gl3 = tl.load(GL_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        if IS_SO4:
            gr0 = tl.load(GR_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
            gr1 = tl.load(GR_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
            gr2 = tl.load(GR_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
            gr3 = tl.load(GR_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        else:
            gr0, gr1, gr2, gr3 = gl0, gl1, gl2, gl3

        # Inverse sandwich T_{(GL*, GR*)}(x) = GL* (*) x (*) GR
        in_row = ((b * T + offs_t64[:, None]) * H + h) * 184
        b4 = offs_b[None, :] * 4
        out_base = ((b * H + h) * T + offs_t64[:, None]) * 64 + b4

        # Q: channels 0..59 rotated & scaled; block 15 (ch 60..63) = [-z_hi, s_bf16, -z_lo, s_bf16]
        q0 = tl.load(QKV_ptr + in_row + b4 + 0, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q1 = tl.load(QKV_ptr + in_row + b4 + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q2 = tl.load(QKV_ptr + in_row + b4 + 2, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q3 = tl.load(QKV_ptr + in_row + b4 + 3, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        qr0, qr1, qr2, qr3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, q0, q1, q2, q3)
        tl.store(Q_ptr + out_base + 0, tl.where(is_content_qk, qr0 * scale_q, -z_hi[:, None]), mask=mask)
        tl.store(Q_ptr + out_base + 1, tl.where(is_content_qk, qr1 * scale_q, s_bf16), mask=mask)
        tl.store(Q_ptr + out_base + 2, tl.where(is_content_qk, qr2 * scale_q, -z_lo[:, None]), mask=mask)
        tl.store(Q_ptr + out_base + 3, tl.where(is_content_qk, qr3 * scale_q, s_bf16), mask=mask)

        # K: channels 60..119 rotated; block 15 (ch 60..63) = [s_bf16, +z_hi, s_bf16, +z_lo]
        k0 = tl.load(QKV_ptr + in_row + 60 + b4 + 0, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + in_row + 60 + b4 + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k2 = tl.load(QKV_ptr + in_row + 60 + b4 + 2, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k3 = tl.load(QKV_ptr + in_row + 60 + b4 + 3, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        kr0, kr1, kr2, kr3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, k0, k1, k2, k3)
        tl.store(K_ptr + out_base + 0, tl.where(is_content_qk, kr0, s_bf16), mask=mask)
        tl.store(K_ptr + out_base + 1, tl.where(is_content_qk, kr1, z_hi[:, None]), mask=mask)
        tl.store(K_ptr + out_base + 2, tl.where(is_content_qk, kr2, s_bf16), mask=mask)
        tl.store(K_ptr + out_base + 3, tl.where(is_content_qk, kr3, z_lo[:, None]), mask=mask)

        # V: all 16 blocks (channels 120..183) rotated by inverse sandwich
        v0 = tl.load(QKV_ptr + in_row + 120 + b4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + in_row + 120 + b4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(QKV_ptr + in_row + 120 + b4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(QKV_ptr + in_row + 120 + b4 + 3, mask=mask, other=0.0).to(tl.float32)
        vr0, vr1, vr2, vr3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, v0, v1, v2, v3)
        tl.store(V_ptr + out_base + 0, vr0, mask=mask)
        tl.store(V_ptr + out_base + 1, vr1, mask=mask)
        tl.store(V_ptr + out_base + 2, vr2, mask=mask)
        tl.store(V_ptr + out_base + 3, vr3, mask=mask)

    @triton.jit
    def _gauge_qkv_60_4_bwd_kernel(
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        QKV_ptr,
        GL_ptr,
        GR_ptr,
        C_ptr,
        LAM_ptr,
        DQKV_ptr,
        DGL_ptr,
        DGR_ptr,
        DC_ptr,
        DLAM_ptr,
        T,
        H: tl.constexpr,
        scale_q,
        z_scale,
        IS_SO4: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Exact fused analytical backward for _gauge_qkv_60_4_fwd_kernel."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_b = tl.arange(0, 16).to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        is_content_qk = offs_b[None, :] < 15
        is_dekker = offs_b[None, :] == 15

        c_off = (b * H + h) * T + offs_t64
        c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
        lam = tl.load(LAM_ptr + h).to(tl.float32)

        g_off = (((b * H + h) * 16 + offs_b[None, :]) * T + offs_t64[:, None]) * 4
        gl0 = tl.load(GL_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
        gl1 = tl.load(GL_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
        gl2 = tl.load(GL_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
        gl3 = tl.load(GL_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        if IS_SO4:
            gr0 = tl.load(GR_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
            gr1 = tl.load(GR_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
            gr2 = tl.load(GR_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
            gr3 = tl.load(GR_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        else:
            gr0, gr1, gr2, gr3 = gl0, gl1, gl2, gl3

        in_row = ((b * T + offs_t64[:, None]) * H + h) * 184
        b4 = offs_b[None, :] * 4
        out_base = ((b * H + h) * T + offs_t64[:, None]) * 64 + b4

        # Sequential Q -> K -> V stages minimize peak live fp32 registers (no LLVM register spilling!)
        # --- Stage 1: Q (blocks 0..14 content scaled by scale_q, block 15 Dekker) ---
        dqy0 = tl.load(DQ_ptr + out_base + 0, mask=mask, other=0.0).to(tl.float32)
        dqy1 = tl.load(DQ_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dqy2 = tl.load(DQ_ptr + out_base + 2, mask=mask, other=0.0).to(tl.float32)
        dqy3 = tl.load(DQ_ptr + out_base + 3, mask=mask, other=0.0).to(tl.float32)
        dz_q = tl.sum(tl.where(is_dekker & mask, -dqy0, 0.0), axis=1)

        dq_s0 = tl.where(is_content_qk, dqy0 * scale_q, 0.0)
        dq_s1 = tl.where(is_content_qk, dqy1 * scale_q, 0.0)
        dq_s2 = tl.where(is_content_qk, dqy2 * scale_q, 0.0)
        dq_s3 = tl.where(is_content_qk, dqy3 * scale_q, 0.0)
        dq0, dq1, dq2, dq3 = _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, dq_s0, dq_s1, dq_s2, dq_s3)
        tl.store(DQKV_ptr + in_row + b4 + 0, dq0, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + b4 + 1, dq1, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + b4 + 2, dq2, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + b4 + 3, dq3, mask=mask & is_content_qk)

        q0 = tl.load(QKV_ptr + in_row + b4 + 0, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q1 = tl.load(QKV_ptr + in_row + b4 + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q2 = tl.load(QKV_ptr + in_row + b4 + 2, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        q3 = tl.load(QKV_ptr + in_row + b4 + 3, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        qy0, qy1, qy2, qy3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, q0, q1, q2, q3)
        l0, l1, l2, l3 = _qmul_inline(qy0, qy1, qy2, qy3, dq_s0, -dq_s1, -dq_s2, -dq_s3)
        r0, r1, r2, r3 = _qmul_inline(qy0, -qy1, -qy2, -qy3, dq_s0, dq_s1, dq_s2, dq_s3)

        # --- Stage 2: K (blocks 0..14 content, block 15 Dekker) ---
        dky0 = tl.load(DK_ptr + out_base + 0, mask=mask, other=0.0).to(tl.float32)
        dky1 = tl.load(DK_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dky2 = tl.load(DK_ptr + out_base + 2, mask=mask, other=0.0).to(tl.float32)
        dky3 = tl.load(DK_ptr + out_base + 3, mask=mask, other=0.0).to(tl.float32)
        dz_k = tl.sum(tl.where(is_dekker & mask, dky1, 0.0), axis=1)

        dk_s0 = tl.where(is_content_qk, dky0, 0.0)
        dk_s1 = tl.where(is_content_qk, dky1, 0.0)
        dk_s2 = tl.where(is_content_qk, dky2, 0.0)
        dk_s3 = tl.where(is_content_qk, dky3, 0.0)
        dk0, dk1, dk2, dk3 = _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, dk_s0, dk_s1, dk_s2, dk_s3)
        tl.store(DQKV_ptr + in_row + 60 + b4 + 0, dk0, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 60 + b4 + 1, dk1, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 60 + b4 + 2, dk2, mask=mask & is_content_qk)
        tl.store(DQKV_ptr + in_row + 60 + b4 + 3, dk3, mask=mask & is_content_qk)

        k0 = tl.load(QKV_ptr + in_row + 60 + b4 + 0, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k1 = tl.load(QKV_ptr + in_row + 60 + b4 + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k2 = tl.load(QKV_ptr + in_row + 60 + b4 + 2, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        k3 = tl.load(QKV_ptr + in_row + 60 + b4 + 3, mask=mask & is_content_qk, other=0.0).to(tl.float32)
        ky0, ky1, ky2, ky3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, k0, k1, k2, k3)
        kl0, kl1, kl2, kl3 = _qmul_inline(ky0, ky1, ky2, ky3, dk_s0, -dk_s1, -dk_s2, -dk_s3)
        kr0, kr1, kr2, kr3 = _qmul_inline(ky0, -ky1, -ky2, -ky3, dk_s0, dk_s1, dk_s2, dk_s3)
        l0, l1, l2, l3 = l0 + kl0, l1 + kl1, l2 + kl2, l3 + kl3
        r0, r1, r2, r3 = r0 + kr0, r1 + kr1, r2 + kr2, r3 + kr3

        # --- Stage 3: V (all 16 blocks) ---
        dvy0 = tl.load(DV_ptr + out_base + 0, mask=mask, other=0.0).to(tl.float32)
        dvy1 = tl.load(DV_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dvy2 = tl.load(DV_ptr + out_base + 2, mask=mask, other=0.0).to(tl.float32)
        dvy3 = tl.load(DV_ptr + out_base + 3, mask=mask, other=0.0).to(tl.float32)
        dv0, dv1, dv2, dv3 = _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, dvy0, dvy1, dvy2, dvy3)
        tl.store(DQKV_ptr + in_row + 120 + b4 + 0, dv0, mask=mask)
        tl.store(DQKV_ptr + in_row + 120 + b4 + 1, dv1, mask=mask)
        tl.store(DQKV_ptr + in_row + 120 + b4 + 2, dv2, mask=mask)
        tl.store(DQKV_ptr + in_row + 120 + b4 + 3, dv3, mask=mask)

        v0 = tl.load(QKV_ptr + in_row + 120 + b4 + 0, mask=mask, other=0.0).to(tl.float32)
        v1 = tl.load(QKV_ptr + in_row + 120 + b4 + 1, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(QKV_ptr + in_row + 120 + b4 + 2, mask=mask, other=0.0).to(tl.float32)
        v3 = tl.load(QKV_ptr + in_row + 120 + b4 + 3, mask=mask, other=0.0).to(tl.float32)
        vy0, vy1, vy2, vy3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, v0, v1, v2, v3)
        vl0, vl1, vl2, vl3 = _qmul_inline(vy0, vy1, vy2, vy3, dvy0, -dvy1, -dvy2, -dvy3)
        vr0, vr1, vr2, vr3 = _qmul_inline(vy0, -vy1, -vy2, -vy3, dvy0, dvy1, dvy2, dvy3)
        l0, l1, l2, l3 = l0 + vl0, l1 + vl1, l2 + vl2, l3 + vl3
        r0, r1, r2, r3 = r0 + vr0, r1 + vr1, r2 + vr2, r3 + vr3

        if IS_SO4:
            dgl0, dgl1, dgl2, dgl3 = _qmul_inline(gl0, gl1, gl2, gl3, l0, l1, l2, l3)
            dgr0, dgr1, dgr2, dgr3 = _qmul_inline(gr0, gr1, gr2, gr3, r0, r1, r2, r3)
            tl.store(DGL_ptr + g_off + 0, dgl0, mask=mask)
            tl.store(DGL_ptr + g_off + 1, dgl1, mask=mask)
            tl.store(DGL_ptr + g_off + 2, dgl2, mask=mask)
            tl.store(DGL_ptr + g_off + 3, dgl3, mask=mask)
            tl.store(DGR_ptr + g_off + 0, dgr0, mask=mask)
            tl.store(DGR_ptr + g_off + 1, dgr1, mask=mask)
            tl.store(DGR_ptr + g_off + 2, dgr2, mask=mask)
            tl.store(DGR_ptr + g_off + 3, dgr3, mask=mask)
        else:
            dg0, dg1, dg2, dg3 = _qmul_inline(gl0, gl1, gl2, gl3, l0 + r0, l1 + r1, l2 + r2, l3 + r3)
            tl.store(DGL_ptr + g_off + 0, dg0, mask=mask)
            tl.store(DGL_ptr + g_off + 1, dg1, mask=mask)
            tl.store(DGL_ptr + g_off + 2, dg2, mask=mask)
            tl.store(DGL_ptr + g_off + 3, dg3, mask=mask)

        # Dekker straight-through gradient for z_full (block 15: Q[0] = -z_hi, K[1] = +z_hi)
        dz_t = dz_q + dz_k
        tl.store(DC_ptr + c_off, dz_t * (lam * z_scale), mask=mask_t)
        tl.atomic_add(DLAM_ptr + h, tl.sum(dz_t * c * z_scale, axis=0))

    @triton.jit
    def _gauge_out_64_fwd_kernel(
        X_ptr,
        GL_ptr,
        GR_ptr,
        Y_ptr,
        T,
        H: tl.constexpr,
        IS_SO4: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Fused forward sandwich T_{(GL, GR)}(x) = GL (*) x (*) GR* + transpose (B,H,T,64) -> (B,T,H*64)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_b = tl.arange(0, 16).to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        g_off = (((b * H + h) * 16 + offs_b[None, :]) * T + offs_t64[:, None]) * 4
        gl0 = tl.load(GL_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
        gl1 = tl.load(GL_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
        gl2 = tl.load(GL_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
        gl3 = tl.load(GL_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        if IS_SO4:
            gr0 = tl.load(GR_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
            gr1 = tl.load(GR_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
            gr2 = tl.load(GR_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
            gr3 = tl.load(GR_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        else:
            gr0, gr1, gr2, gr3 = gl0, gl1, gl2, gl3

        b4 = offs_b[None, :] * 4
        in_base = ((b * H + h) * T + offs_t64[:, None]) * 64 + b4
        out_base = ((b * T + offs_t64[:, None]) * H + h) * 64 + b4

        x0 = tl.load(X_ptr + in_base + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + in_base + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + in_base + 3, mask=mask, other=0.0).to(tl.float32)

        y0, y1, y2, y3 = _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, x0, x1, x2, x3)
        tl.store(Y_ptr + out_base + 0, y0, mask=mask)
        tl.store(Y_ptr + out_base + 1, y1, mask=mask)
        tl.store(Y_ptr + out_base + 2, y2, mask=mask)
        tl.store(Y_ptr + out_base + 3, y3, mask=mask)

    @triton.jit
    def _gauge_out_64_bwd_kernel(
        DY_ptr,
        X_ptr,
        GL_ptr,
        GR_ptr,
        DX_ptr,
        DGL_ptr,
        DGR_ptr,
        T,
        H: tl.constexpr,
        IS_SO4: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Exact fused analytical backward for _gauge_out_64_fwd_kernel."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        offs_b = tl.arange(0, 16).to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        g_off = (((b * H + h) * 16 + offs_b[None, :]) * T + offs_t64[:, None]) * 4
        gl0 = tl.load(GL_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
        gl1 = tl.load(GL_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
        gl2 = tl.load(GL_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
        gl3 = tl.load(GL_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        if IS_SO4:
            gr0 = tl.load(GR_ptr + g_off + 0, mask=mask, other=1.0).to(tl.float32)
            gr1 = tl.load(GR_ptr + g_off + 1, mask=mask, other=0.0).to(tl.float32)
            gr2 = tl.load(GR_ptr + g_off + 2, mask=mask, other=0.0).to(tl.float32)
            gr3 = tl.load(GR_ptr + g_off + 3, mask=mask, other=0.0).to(tl.float32)
        else:
            gr0, gr1, gr2, gr3 = gl0, gl1, gl2, gl3

        b4 = offs_b[None, :] * 4
        in_base = ((b * H + h) * T + offs_t64[:, None]) * 64 + b4
        out_base = ((b * T + offs_t64[:, None]) * H + h) * 64 + b4

        x0 = tl.load(X_ptr + in_base + 0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + in_base + 1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + in_base + 2, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(X_ptr + in_base + 3, mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(DY_ptr + out_base + 0, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(DY_ptr + out_base + 1, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(DY_ptr + out_base + 2, mask=mask, other=0.0).to(tl.float32)
        dy3 = tl.load(DY_ptr + out_base + 3, mask=mask, other=0.0).to(tl.float32)

        # dx = GL* (*) dy (*) GR
        dx0, dx1, dx2, dx3 = _qact_inline(gl0, -gl1, -gl2, -gl3, gr0, -gr1, -gr2, -gr3, dy0, dy1, dy2, dy3)
        tl.store(DX_ptr + in_base + 0, dx0, mask=mask)
        tl.store(DX_ptr + in_base + 1, dx1, mask=mask)
        tl.store(DX_ptr + in_base + 2, dx2, mask=mask)
        tl.store(DX_ptr + in_base + 3, dx3, mask=mask)

        # y = GL (*) x (*) GR*; dg_L = (dy (*) y*) (*) GL; dg_R = (dy* (*) y) (*) GR
        y0, y1, y2, y3 = _qact_inline(gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3, x0, x1, x2, x3)
        l0, l1, l2, l3 = _qmul_inline(dy0, dy1, dy2, dy3, y0, -y1, -y2, -y3)
        r0, r1, r2, r3 = _qmul_inline(dy0, -dy1, -dy2, -dy3, y0, y1, y2, y3)

        if IS_SO4:
            dgl0, dgl1, dgl2, dgl3 = _qmul_inline(l0, l1, l2, l3, gl0, gl1, gl2, gl3)
            dgr0, dgr1, dgr2, dgr3 = _qmul_inline(r0, r1, r2, r3, gr0, gr1, gr2, gr3)
            tl.store(DGL_ptr + g_off + 0, dgl0, mask=mask)
            tl.store(DGL_ptr + g_off + 1, dgl1, mask=mask)
            tl.store(DGL_ptr + g_off + 2, dgl2, mask=mask)
            tl.store(DGL_ptr + g_off + 3, dgl3, mask=mask)
            tl.store(DGR_ptr + g_off + 0, dgr0, mask=mask)
            tl.store(DGR_ptr + g_off + 1, dgr1, mask=mask)
            tl.store(DGR_ptr + g_off + 2, dgr2, mask=mask)
            tl.store(DGR_ptr + g_off + 3, dgr3, mask=mask)
        else:
            dg0, dg1, dg2, dg3 = _qmul_inline(l0 + r0, l1 + r1, l2 + r2, l3 + r3, gl0, gl1, gl2, gl3)
            tl.store(DGL_ptr + g_off + 0, dg0, mask=mask)
            tl.store(DGL_ptr + g_off + 1, dg1, mask=mask)
            tl.store(DGL_ptr + g_off + 2, dg2, mask=mask)
            tl.store(DGL_ptr + g_off + 3, dg3, mask=mask)


@torch.library.custom_op("gauge::qkv_60_4_fwd", mutates_args=())
def _gauge_qkv_60_4_fwd_op(
    qkv_compact: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    is_so4: bool,
    split_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K/V quaternion inverse-sandwich + 60+4 Dekker assembly.

    Args:
        qkv_compact: `(B, T, H, 184)` = `[60 Q, 60 K, 64 V]`.
        g_l, g_r: `(B, H, 16, T, 4)` fp32 unit quaternions (`g_r` ignored when `is_so4=False`).
        clock_f32: `(B, H, T)` fp32 monotonic fog clock.
        lambdas_f32: `(H,)` fp32 positive damping rates.
    """
    B, T, H, _ = qkv_compact.shape
    if HAS_TRITON and qkv_compact.is_cuda:
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l.float().contiguous()
        gr_c = g_r.float().contiguous() if is_so4 else gl_c
        c_c = clock_f32.float().contiguous()
        lam_c = lambdas_f32.float().contiguous()
        q_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        k_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        v_out = torch.empty((B, H, T, 64), dtype=qkv_compact.dtype, device=qkv_compact.device)
        BLOCK_T = 16
        _gauge_qkv_60_4_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            qkv_c,
            gl_c,
            gr_c,
            c_c,
            lam_c,
            q_out,
            k_out,
            v_out,
            T=T,
            H=H,
            scale_q=Q_SCALE_60_TO_64,
            s_bf16=S_BF16_64,
            z_scale=Z_SCALE_64,
            IS_SO4=is_so4,
            SPLIT_BF16=split_bf16,
            BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out

    # Pure-PyTorch exact fallback (CPU / verification)
    q_in = qkv_compact[..., :60].transpose(1, 2).float().reshape(B, H, T, 15, 4)
    k_in = qkv_compact[..., 60:120].transpose(1, 2).float().reshape(B, H, T, 15, 4)
    v_in = qkv_compact[..., 120:184].transpose(1, 2).float().reshape(B, H, T, 16, 4)

    gl_t = g_l.float().permute(0, 1, 3, 2, 4)  # (B, H, T, 16, 4)
    gr_t = g_r.float().permute(0, 1, 3, 2, 4) if is_so4 else gl_t
    gl_inv = quat_conj(gl_t)
    gr_inv = quat_conj(gr_t)

    q_rot = (quat_act_so4(gl_inv[:, :, :, :15], gr_inv[:, :, :, :15], q_in) * Q_SCALE_60_TO_64).reshape(B, H, T, 60)
    k_rot = quat_act_so4(gl_inv[:, :, :, :15], gr_inv[:, :, :, :15], k_in).reshape(B, H, T, 60)
    v_rot = quat_act_so4(gl_inv, gr_inv, v_in).reshape(B, H, T, 64)

    z_full = (lambdas_f32.float().view(1, H, 1) * clock_f32.float()) * Z_SCALE_64
    if split_bf16:
        z_hi = z_full.to(torch.bfloat16).float()
        z_lo = (z_full - z_hi).to(torch.bfloat16).float()
    else:
        z_hi = z_full
        z_lo = torch.zeros_like(z_full)
    s_t = torch.full_like(z_hi, S_BF16_64)
    q_dec = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1)
    k_dec = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)

    return (
        torch.cat([q_rot, q_dec], dim=-1).to(qkv_compact.dtype).contiguous(),
        torch.cat([k_rot, k_dec], dim=-1).to(qkv_compact.dtype).contiguous(),
        v_rot.to(qkv_compact.dtype).contiguous(),
    )


@_gauge_qkv_60_4_fwd_op.register_fake
def _(
    qkv_compact: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    is_so4: bool,
    split_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = qkv_compact.shape
    return (
        qkv_compact.new_empty((B, H, T, 64)),
        qkv_compact.new_empty((B, H, T, 64)),
        qkv_compact.new_empty((B, H, T, 64)),
    )


@torch.library.custom_op("gauge::qkv_60_4_bwd", mutates_args=())
def _gauge_qkv_60_4_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    is_so4: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = qkv_compact.shape
    if HAS_TRITON and qkv_compact.is_cuda:
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l.float().contiguous()
        gr_c = g_r.float().contiguous() if is_so4 else gl_c
        c_c = clock_f32.float().contiguous()
        lam_c = lambdas_f32.float().contiguous()
        dqkv = torch.empty_like(qkv_c)
        dgl = torch.empty_like(gl_c)
        dgr = torch.empty_like(gr_c) if is_so4 else torch.zeros_like(gr_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(lam_c)
        BLOCK_T = 16
        _gauge_qkv_60_4_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dq_c,
            dk_c,
            dv_c,
            qkv_c,
            gl_c,
            gr_c,
            c_c,
            lam_c,
            dqkv,
            dgl,
            dgr,
            dc,
            dlam,
            T=T,
            H=H,
            scale_q=Q_SCALE_60_TO_64,
            z_scale=Z_SCALE_64,
            IS_SO4=is_so4,
            BLOCK_T=BLOCK_T,
        )
        return dqkv, dgl, dgr, dc, dlam

    # Analytical CPU fallback matching _gauge_qkv_60_4_bwd_kernel exactly
    gl_t = g_l.float().permute(0, 1, 3, 2, 4)  # (B, H, T, 16, 4)
    gr_t = g_r.float().permute(0, 1, 3, 2, 4) if is_so4 else gl_t
    gl_inv, gr_inv = quat_conj(gl_t), quat_conj(gr_t)

    q_in = qkv_compact[..., :60].transpose(1, 2).float().reshape(B, H, T, 15, 4)
    k_in = qkv_compact[..., 60:120].transpose(1, 2).float().reshape(B, H, T, 15, 4)
    v_in = qkv_compact[..., 120:184].transpose(1, 2).float().reshape(B, H, T, 16, 4)

    dq_f, dk_f, dv_f = dq.float(), dk.float(), dv.float()
    dq_s = (dq_f[..., :60] * Q_SCALE_60_TO_64).reshape(B, H, T, 15, 4)
    dk_s = dk_f[..., :60].reshape(B, H, T, 15, 4)
    dv_s = dv_f.reshape(B, H, T, 16, 4)

    dq_out = quat_act_so4(gl_t[:, :, :, :15], gr_t[:, :, :, :15], dq_s).reshape(B, H, T, 60).transpose(1, 2)
    dk_out = quat_act_so4(gl_t[:, :, :, :15], gr_t[:, :, :, :15], dk_s).reshape(B, H, T, 60).transpose(1, 2)
    dv_out = quat_act_so4(gl_t, gr_t, dv_s).reshape(B, H, T, 64).transpose(1, 2)
    dqkv = torch.cat([dq_out, dk_out, dv_out], dim=-1).to(qkv_compact.dtype)

    qy = quat_act_so4(gl_inv[:, :, :, :15], gr_inv[:, :, :, :15], q_in)
    ky = quat_act_so4(gl_inv[:, :, :, :15], gr_inv[:, :, :, :15], k_in)
    vy = quat_act_so4(gl_inv, gr_inv, v_in)

    l_qk = quat_mul(qy, quat_conj(dq_s)) + quat_mul(ky, quat_conj(dk_s))
    r_qk = quat_mul(quat_conj(qy), dq_s) + quat_mul(quat_conj(ky), dk_s)
    l_acc = F.pad(l_qk, (0, 0, 0, 1), value=0.0) + quat_mul(vy, quat_conj(dv_s))
    r_acc = F.pad(r_qk, (0, 0, 0, 1), value=0.0) + quat_mul(quat_conj(vy), dv_s)

    if is_so4:
        dgl = quat_mul(gl_t, l_acc).permute(0, 1, 3, 2, 4).contiguous()
        dgr = quat_mul(gr_t, r_acc).permute(0, 1, 3, 2, 4).contiguous()
    else:
        dgl = quat_mul(gl_t, l_acc + r_acc).permute(0, 1, 3, 2, 4).contiguous()
        dgr = torch.zeros_like(g_r, dtype=torch.float32, memory_format=torch.contiguous_format)

    dz_t = -dq_f[..., 60] + dk_f[..., 61]
    lam_v = lambdas_f32.float().view(1, H, 1)
    dc = (dz_t * (lam_v * Z_SCALE_64)).contiguous()
    dlam = (dz_t * clock_f32.float() * Z_SCALE_64).sum(dim=(0, 2)).contiguous()
    return dqkv.contiguous(), dgl, dgr, dc, dlam


@_gauge_qkv_60_4_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    clock_f32: torch.Tensor,
    lambdas_f32: torch.Tensor,
    is_so4: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_compact, memory_format=torch.contiguous_format),
        torch.empty_like(g_l, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(g_r, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(lambdas_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _qkv_60_4_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    qkv_compact, g_l, g_r, clock_f32, lambdas_f32, is_so4, _ = inputs
    ctx.save_for_backward(qkv_compact, g_l, g_r, clock_f32, lambdas_f32)
    ctx.is_so4 = is_so4


def _qkv_60_4_backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
    qkv_compact, g_l, g_r, clock_f32, lambdas_f32 = ctx.saved_tensors
    dqkv, dgl, dgr, dc, dlam = _gauge_qkv_60_4_bwd_op(
        dq, dk, dv, qkv_compact, g_l, g_r, clock_f32, lambdas_f32, ctx.is_so4
    )
    return dqkv, dgl, (dgr if ctx.is_so4 else None), dc, dlam, None, None


_gauge_qkv_60_4_fwd_op.register_autograd(_qkv_60_4_backward, setup_context=_qkv_60_4_setup_context)


@torch.library.custom_op("gauge::out_64_fwd", mutates_args=())
def _gauge_out_64_fwd_op(
    x_bhtd: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    is_so4: bool,
) -> torch.Tensor:
    B, H, T, _ = x_bhtd.shape
    if HAS_TRITON and x_bhtd.is_cuda:
        x_c = x_bhtd.contiguous()
        gl_c = g_l.float().contiguous()
        gr_c = g_r.float().contiguous() if is_so4 else gl_c
        y_out = torch.empty((B, T, H * 64), dtype=x_bhtd.dtype, device=x_bhtd.device)
        BLOCK_T = 16
        _gauge_out_64_fwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            x_c, gl_c, gr_c, y_out, T=T, H=H, IS_SO4=is_so4, BLOCK_T=BLOCK_T
        )
        return y_out

    gl_t = g_l.float().permute(0, 1, 3, 2, 4)
    gr_t = g_r.float().permute(0, 1, 3, 2, 4) if is_so4 else gl_t
    y = quat_act_so4(gl_t, gr_t, x_bhtd.float().reshape(B, H, T, 16, 4))
    return y.reshape(B, H, T, 64).transpose(1, 2).contiguous().view(B, T, H * 64).to(x_bhtd.dtype).contiguous()


@_gauge_out_64_fwd_op.register_fake
def _(x_bhtd: torch.Tensor, g_l: torch.Tensor, g_r: torch.Tensor, is_so4: bool) -> torch.Tensor:
    B, H, T, _ = x_bhtd.shape
    return x_bhtd.new_empty((B, T, H * 64))


@torch.library.custom_op("gauge::out_64_bwd", mutates_args=())
def _gauge_out_64_bwd_op(
    dy_btd: torch.Tensor,
    x_bhtd: torch.Tensor,
    g_l: torch.Tensor,
    g_r: torch.Tensor,
    is_so4: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, _ = x_bhtd.shape
    if HAS_TRITON and x_bhtd.is_cuda:
        dy_c = dy_btd.contiguous()
        x_c = x_bhtd.contiguous()
        gl_c = g_l.float().contiguous()
        gr_c = g_r.float().contiguous() if is_so4 else gl_c
        dx = torch.empty_like(x_c)
        dgl = torch.empty_like(gl_c)
        dgr = torch.empty_like(gr_c) if is_so4 else torch.zeros_like(gr_c)
        BLOCK_T = 16
        _gauge_out_64_bwd_kernel[(B * H, triton.cdiv(T, BLOCK_T))](
            dy_c, x_c, gl_c, gr_c, dx, dgl, dgr, T=T, H=H, IS_SO4=is_so4, BLOCK_T=BLOCK_T
        )
        return dx, dgl, dgr

    gl_t = g_l.float().permute(0, 1, 3, 2, 4)
    gr_t = g_r.float().permute(0, 1, 3, 2, 4) if is_so4 else gl_t
    x4 = x_bhtd.float().reshape(B, H, T, 16, 4)
    dy4 = dy_btd.float().view(B, T, H, 16, 4).transpose(1, 2)

    dx = quat_act_so4(quat_conj(gl_t), quat_conj(gr_t), dy4).reshape(B, H, T, 64).to(x_bhtd.dtype)
    y4 = quat_act_so4(gl_t, gr_t, x4)
    l_t = quat_mul(dy4, quat_conj(y4))
    r_t = quat_mul(quat_conj(dy4), y4)
    if is_so4:
        dgl = quat_mul(l_t, gl_t).permute(0, 1, 3, 2, 4).contiguous()
        dgr = quat_mul(r_t, gr_t).permute(0, 1, 3, 2, 4).contiguous()
    else:
        dgl = quat_mul(l_t + r_t, gl_t).permute(0, 1, 3, 2, 4).contiguous()
        dgr = torch.zeros_like(g_r, dtype=torch.float32, memory_format=torch.contiguous_format)
    return dx.contiguous(), dgl, dgr


@_gauge_out_64_bwd_op.register_fake
def _(
    dy_btd: torch.Tensor, x_bhtd: torch.Tensor, g_l: torch.Tensor, g_r: torch.Tensor, is_so4: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x_bhtd, memory_format=torch.contiguous_format),
        torch.empty_like(g_l, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(g_r, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _out_64_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    x_bhtd, g_l, g_r, is_so4 = inputs
    ctx.save_for_backward(x_bhtd, g_l, g_r)
    ctx.is_so4 = is_so4


def _out_64_backward(ctx: Any, dy_btd: torch.Tensor):
    x_bhtd, g_l, g_r = ctx.saved_tensors
    dx, dgl, dgr = _gauge_out_64_bwd_op(dy_btd, x_bhtd, g_l, g_r, ctx.is_so4)
    return dx, dgl, (dgr if ctx.is_so4 else None), None


_gauge_out_64_fwd_op.register_autograd(_out_64_backward, setup_context=_out_64_setup_context)


# ---------------------------------------------------------------------------
# 4. 124M Quaternionic Helical Gauge Attention Layer (`d_head = 64`, `60+4`)
# ---------------------------------------------------------------------------


class GaugeAttention124M(nn.Module):
    """Drop-in `d_head = 64` Non-Abelian Helical Gauge Attention (`SO(3)+1` or `SO(4)`) + `60+4` Dekker FA3."""

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        d_gate_ema: int = 32,
        rope_base: float = 10000.0,
        group: str = "so3",  # "so3" | "so4"
        clock_mode: str = "ema",  # "ema" | "linear"
        n_vault_heads: Optional[int] = None,
        split_bf16: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) == 64
        assert group in ("so3", "so4")
        assert clock_mode in ("ema", "linear")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = 64
        self.n_blocks = 16
        self.group = group
        self.is_so4 = group == "so4"
        self.clock_mode = clock_mode
        self.d_gate = d_gate_ema
        self.split_bf16 = bool(split_bf16)
        self.max_gamma = 0.95
        self.n_vault = n_vault_heads if n_vault_heads is not None else max(1, n_heads // 4)
        self.vault_mscale = False
        self.vault_orig_max_len = 1024

        # Single compact fused QKV projection: 184 * H (60 Q + 60 K + 64 V, zero dead weights)
        self.qkv_compact = nn.Linear(d_model, 184 * n_heads, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # 4-band multi-axis Lie algebra spin projection: 4 independent bands x 4 blocks/band per head
        # Prevents theta^2 commutator collapse on long-horizon blocks 8..15 & enables multi-axis pole protection!
        self.n_bands = 4
        self.blocks_per_band = self.n_blocks // self.n_bands  # 4
        self.n_axes = 6 if self.is_so4 else 3
        self.axis_proj = nn.Linear(d_model, n_heads * self.n_bands * self.n_axes, bias=False)
        nn.init.normal_(self.axis_proj.weight, mean=0.0, std=0.10 / math.sqrt(d_model))

        # Log-spaced 32 rotary frequencies (for 16 4D blocks, exact Paper-1 spectral initialization)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        theta_even = inv_freq[0::2]  # (16,)
        theta_odd = inv_freq[1::2]   # (16,)
        self.register_buffer("theta_block", theta_even.clone(), persistent=False)
        # Gentle sub-linear axis envelope (theta^0.35: 1.00 -> 0.049) preserves non-Abelian [A, B] curvature on slow blocks
        self.register_buffer("axis_scale", theta_even.pow(0.35).clone(), persistent=False)

        # Learnable per-head, per-block base Lie bias along i-axis (so SO(4) nests Paper 1 at step 0!)
        base = torch.zeros(n_heads, 16, self.n_axes, dtype=torch.float32)
        if self.is_so4:
            base[:, :, 0] = (0.5 * (theta_odd + theta_even)).unsqueeze(0)
            base[:, :, 3] = (0.5 * (theta_odd - theta_even)).unsqueeze(0)
        else:
            # SO(3) g v g* rotates by 2 * ||omega|| -> half-angle = 0.5 * theta_even
            base[:, :, 0] = (0.5 * theta_even).unsqueeze(0)
        self.omega_base = nn.Parameter(base)

        # Clock generator: Role-split EMA (L0-L1 or all layers) vs Multi-bias 1-float linear (L2-L11)
        if clock_mode == "ema":
            self.u_proj = nn.Linear(d_model, n_heads * d_gate_ema, bias=False)
            # Exact Paper-1 v21_rolesplit descending co-indexing: vault heads (h=0..2) get slowest EMA (0.9025), rulers get 0.18!
            init_gammas = (
                torch.linspace(self.max_gamma * 0.95, 0.18, steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.70])
            )
            sc = (init_gammas / self.max_gamma).clamp(1e-3, 1.0 - 1e-3)
            self.gamma_logit = nn.Parameter(torch.log(sc / (1.0 - sc)))
            target_k = math.atanh(0.65)
            self.alpha = nn.Parameter(torch.full((n_heads,), math.log(math.exp(target_k) - 1.0)))

            # Role-split per-head floor: vault heads 0..n_vault-1 hard-zero, discourse + syntactic rulers on rest
            n_floored = n_heads - self.n_vault
            if n_floored > 0:
                if n_floored >= 3:
                    disc = torch.logspace(math.log10(0.004), math.log10(0.045), steps=n_floored - 2)
                    rulers = torch.tensor([0.35, 0.85])
                    init_eps = torch.cat([disc, rulers], dim=0)
                else:
                    init_eps = torch.linspace(0.05, 0.85, steps=n_floored)
                self.eps_logit: Optional[nn.Parameter] = nn.Parameter(torch.log(init_eps / (1.0 - init_eps)))
            else:
                self.register_parameter("eps_logit", None)
        else:
            self.u_proj = nn.Linear(d_model, n_heads, bias=True)
            # Multi-timescale role-split bias init matching Paper 1 split_ema2_rolesplit_60_4
            biases = torch.zeros(n_heads, dtype=torch.float32)
            nv = self.n_vault
            if nv > 0:
                biases[:nv] = torch.linspace(-4.5, -3.5, steps=nv)
            rem = n_heads - nv
            if rem >= 3:
                biases[nv : n_heads - 2] = torch.linspace(-1.5, 0.25, steps=rem - 2)
                biases[n_heads - 2] = 1.2
                biases[n_heads - 1] = 2.0
            elif rem > 0:
                biases[nv:] = torch.linspace(-1.0, 2.0, steps=rem)
            nn.init.normal_(self.u_proj.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.u_proj.bias.copy_(biases)
            self.register_parameter("gamma_logit", None)
            self.register_parameter("alpha", None)
            self.register_parameter("eps_logit", None)

        # Helical damping rates matching Paper 1 v21_rolesplit_dekker_60_4 (vault 5e-4 -> fast rulers 0.06)
        init_lams = (
            torch.logspace(math.log10(0.0005), math.log10(0.06), steps=n_heads)
            if n_heads > 1
            else torch.tensor([0.01])
        )
        self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # Preserve full 23-bit fp32 mantissa for frequency/clock/damping tensors across bf16/fp16 downcasts
        # (prevents 6.6e-4 rad/step bf16 truncation -> 156 deg phase inversion at 4k / 626 deg at 16k!).
        keep_fp32_bufs = {
            "theta_block": self.theta_block,
            "axis_scale": self.axis_scale,
        }
        keep_fp32_params = {
            name: (
                getattr(self, name).data,
                getattr(self, name).grad.data if getattr(self, name).grad is not None else None,
            )
            for name in ("omega_base", "gamma_logit", "alpha", "eps_logit", "spiral_eta")
            if getattr(self, name, None) is not None
        }
        ret = super()._apply(fn, recurse=recurse)
        for name, orig in keep_fp32_bufs.items():
            cur = getattr(self, name)
            if cur.dtype in (torch.bfloat16, torch.float16):
                if orig.device.type != "meta":
                    setattr(self, name, orig.to(device=cur.device, dtype=torch.float32))
                else:
                    setattr(self, name, cur.to(dtype=torch.float32))
        for name, (orig_data, orig_grad) in keep_fp32_params.items():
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

    def get_epsilons(self) -> torch.Tensor:
        dev = self.theta_block.device
        if self.clock_mode != "ema" or self.eps_logit is None:
            return torch.zeros(self.n_heads, device=dev, dtype=torch.float32)
        floored = torch.sigmoid(self.eps_logit.float())
        if self.n_vault > 0:
            return torch.cat([torch.zeros(self.n_vault, device=dev, dtype=torch.float32), floored], dim=0)
        return floored

    def get_lambdas(self) -> torch.Tensor:
        return F.softplus(self.spiral_eta.float())

    def _compute_clock(
        self, x: torch.Tensor, prev_ema: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return `(g_eff, last_ema)` where `g_eff` is `(B, H, T)` in fp32."""
        B, T, _ = x.shape
        H = self.n_heads
        if self.clock_mode == "linear":
            g = torch.sigmoid(self.u_proj(x).transpose(1, 2).float())
            return g, None

        u = self.u_proj(x).view(B, T, H, self.d_gate).transpose(1, 2)
        u_f = F.normalize(u.float(), p=2.0, dim=-1, eps=1e-8)
        gammas = self.get_gammas()
        assert gammas is not None
        use_tc = x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled())

        if prev_ema is None:
            s_prev, last_ema = chunked_ema_prev_scan_124m(u_f, gammas, use_bf16_tc=use_tc)
        elif T == 1:
            g_step = gammas.view(1, H, 1)
            cur = prev_ema.float()
            s_prev = cur.unsqueeze(2)
            last_ema = g_step * cur + (1.0 - g_step) * u_f[:, :, 0, :]
        else:
            s_zero, last_zero = chunked_ema_prev_scan_124m(u_f, gammas, use_bf16_tc=use_tc)
            t_idx = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1)
            log_g = torch.log(gammas.clamp(1e-7, 1.0 - 1e-7)).view(1, H, 1, 1)
            init_f = prev_ema.float()
            s_prev = s_zero + torch.exp(log_g * t_idx) * init_f.unsqueeze(2)
            last_ema = last_zero + torch.exp(log_g.squeeze(-1) * float(T)) * init_f

        s_norm = s_prev * torch.rsqrt(s_prev.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_f * s_norm).sum(dim=-1)).clamp(min=0.0, max=2.0)
        assert self.alpha is not None
        kappas = F.softplus(self.alpha.float()).view(1, H, 1)
        g_ema = torch.tanh(kappas * novelty)
        eps = self.get_epsilons().view(1, H, 1)
        g_eff = eps + (1.0 - eps) * g_ema
        return g_eff, last_ema

    def _compute_step_quats(self, x: torch.Tensor, g_eff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute step unit quaternions `u_l, u_r` of shape `(B, H, 16, T, 4)` + raw `omega`."""
        B, T, _ = x.shape
        H = self.n_heads
        # 4 independent 3D/6D Lie-algebra sub-bands per head -> expand across 4 blocks/band = 16 blocks
        a_band = self.axis_proj(x).float().view(B, T, H, self.n_bands, self.n_axes).permute(0, 2, 3, 1, 4)
        a_block = a_band.unsqueeze(3).expand(B, H, self.n_bands, self.blocks_per_band, T, self.n_axes).reshape(
            B, H, 16, T, self.n_axes
        )
        scale = self.axis_scale.view(1, 1, 16, 1, 1)
        base = self.omega_base.float().view(1, H, 16, 1, self.n_axes)
        # Multi-band modulated Lie algebra increment: (B, H, 16, T, n_axes)
        omega = g_eff.unsqueeze(2).unsqueeze(-1) * (base + scale * a_block)

        if self.is_so4:
            u_l = quat_exp(omega[..., :3])
            u_r = quat_exp(omega[..., 3:])
        else:
            u_l = quat_exp(omega)
            u_r = u_l
        return u_l, u_r, omega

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
        g_eff, _ = self._compute_clock(x, prev_ema=None)
        clock = torch.cumsum(g_eff, dim=-1)  # (B, H, T) fp32

        u_l, u_r, omega = self._compute_step_quats(x, g_eff)
        g_l = fast_quat_scan(u_l)
        g_r = fast_quat_scan(u_r) if self.is_so4 else g_l

        eff_split = bool(self.split_bf16 and qkv.dtype == torch.bfloat16)
        q_64, k_64, v_64 = _gauge_qkv_60_4_fwd_op(
            qkv, g_l, g_r, clock, self.get_lambdas(), self.is_so4, eff_split
        )
        if self.vault_mscale:
            q_64 = self._apply_vault_mscale(q_64, start_pos=0)
        attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
        out_btd = _gauge_out_64_fwd_op(attn_out, g_l, g_r, self.is_so4)

        diag: Optional[Dict[str, torch.Tensor]] = None
        if return_diagnostics:
            if self.is_so4:
                i_mag = 0.5 * (omega[..., 0].abs().mean() + omega[..., 3].abs().mean())
                jk_mag = 0.5 * (omega[..., 1:3].abs().mean() + omega[..., 4:6].abs().mean())
                jk_slow = 0.5 * (omega[:, :, 8:, :, 1:3].abs().mean() + omega[:, :, 8:, :, 4:6].abs().mean())
                i_slow = 0.5 * (omega[:, :, 8:, :, 0].abs().mean() + omega[:, :, 8:, :, 3].abs().mean())
            else:
                i_mag = omega[..., 0].abs().mean()
                jk_mag = omega[..., 1:3].abs().mean()
                jk_slow = omega[:, :, 8:, :, 1:3].abs().mean()
                i_slow = omega[:, :, 8:, :, 0].abs().mean()
            diag = {
                "g": g_eff.detach(),
                "clock": clock.detach(),
                "i_axis_mag": i_mag.detach(),
                "jk_nonabelian_mag": jk_mag.detach(),
                "i_slow_mag": i_slow.detach(),
                "jk_slow_mag": jk_slow.detach(),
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
        gr_state: Optional[torch.Tensor],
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
        g_eff, new_ema = self._compute_clock(
            x, prev_ema=None if start_pos == 0 else ema_state
        )
        clock_inc = torch.cumsum(g_eff, dim=-1)
        clock_step = clock_inc if start_pos == 0 else (cum_clock.unsqueeze(-1) + clock_inc)
        if new_ema is not None and ema_state is not None:
            ema_state.copy_(new_ema)
        cum_clock.copy_(clock_step[:, :, -1])

        u_l, u_r, _ = self._compute_step_quats(x, g_eff)  # (B, H, 16, T, 4)
        if start_pos == 0:
            g_l = fast_quat_scan(u_l)
            g_r = fast_quat_scan(u_r) if self.is_so4 else g_l
        elif T == 1:
            g_l = quat_normalize(quat_mul(u_l[:, :, :, 0], gl_state)).unsqueeze(3)
            if self.is_so4:
                assert gr_state is not None
                g_r = quat_normalize(quat_mul(u_r[:, :, :, 0], gr_state)).unsqueeze(3)
            else:
                g_r = g_l
        else:
            p_l = fast_quat_scan(u_l)
            g_l = quat_normalize(quat_mul(p_l, gl_state.unsqueeze(3)))
            if self.is_so4:
                assert gr_state is not None
                p_r = fast_quat_scan(u_r)
                g_r = quat_normalize(quat_mul(p_r, gr_state.unsqueeze(3)))
            else:
                g_r = g_l

        gl_state.copy_(g_l[:, :, :, -1])
        if self.is_so4 and gr_state is not None:
            gr_state.copy_(g_r[:, :, :, -1])

        eff_split = bool(self.split_bf16 and qkv.dtype == torch.bfloat16)
        q_64, k_64, v_64 = _gauge_qkv_60_4_fwd_op(
            qkv, g_l, g_r, clock_step, self.get_lambdas(), self.is_so4, eff_split
        )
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
                q_64, k_cache[:, :, :end_pos, :], v_cache[:, :, :end_pos, :], attn_mask=(k_idx <= q_idx), is_causal=False
            )
        out_btd = _gauge_out_64_fwd_op(attn_out, g_l, g_r, self.is_so4)
        return self.o_proj(out_btd)


# ---------------------------------------------------------------------------
# 5. Full 12-Layer / 124M GPT-2 BPE Backbone (`GaugeBPETransformer124M`)
# ---------------------------------------------------------------------------


class BPERMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


VALID_124M_GAUGE_ARMS = (
    "so3_globe_dekker_60_4",
    "so4_twin_dekker_60_4",
    "split_so3_globe_dekker_60_4",
    "split_so4_twin_dekker_60_4",
)


def _resolve_layer_spec(arm: str, layer_idx: int) -> Tuple[str, str]:
    if arm == "so3_globe_dekker_60_4":
        return "so3", "ema"
    if arm == "so4_twin_dekker_60_4":
        return "so4", "ema"
    if arm == "split_so3_globe_dekker_60_4":
        return "so3", ("ema" if layer_idx < 2 else "linear")
    if arm == "split_so4_twin_dekker_60_4":
        return "so4", ("ema" if layer_idx < 2 else "linear")
    raise ValueError(f"Unknown 124M gauge arm {arm!r}; expected one of {VALID_124M_GAUGE_ARMS}")


class GaugeBPEBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        d_gate_ema: int,
        rope_base: float,
        group: str,
        clock_mode: str,
    ) -> None:
        super().__init__()
        self.norm1 = BPERMSNorm(d_model)
        self.attn = GaugeAttention124M(
            d_model=d_model,
            n_heads=n_heads,
            d_gate_ema=d_gate_ema,
            rope_base=rope_base,
            group=group,
            clock_mode=clock_mode,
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
class Gauge124MConfig:
    """Exact Paper-1 124M GPT-2 BPE config (`123,587,904` baseline params)."""

    vocab_size: int = 50304
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    base_d_ff: int = 3072
    d_gate_ema: int = 32
    rope_base: float = 10000.0
    param_match: bool = True


def compute_124m_matched_dff(cfg: Gauge124MConfig, arm: str) -> int:
    """Match Paper 1 `standard_rope` (`3*d_model*d_model + d_model*d_model` attn) parameter count within < 0.02%."""
    if not cfg.param_match:
        return cfg.base_d_ff
    p_std_attn = 4 * cfg.d_model * cfg.d_model
    total_delta = 0
    for li in range(cfg.n_layers):
        grp, cmode = _resolve_layer_spec(arm, li)
        with torch.device("meta"):
            p_arm = sum(
                p.numel()
                for p in GaugeAttention124M(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_gate_ema=cfg.d_gate_ema,
                    rope_base=cfg.rope_base,
                    group=grp,
                    clock_mode=cmode,
                ).parameters()
            )
        total_delta += p_arm - p_std_attn
    # Across n_layers, GELU MLP has n_layers * 2 * d_model * d_ff parameters; floor to even (never exceed Paper 1!)
    dff = int(cfg.base_d_ff - total_delta / float(cfg.n_layers * 2 * cfg.d_model))
    if dff % 2 == 1:
        dff -= 1
    dff = max(64, dff)
    return dff


class GaugeBPETransformer124M(nn.Module):
    """12-Layer / 124M GPT-2 BPE Transformer with Non-Abelian Helical Gauge Attention."""

    def __init__(self, cfg: Gauge124MConfig, arm: str = "so3_globe_dekker_60_4") -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = arm
        self.d_ff = compute_124m_matched_dff(cfg, arm)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                GaugeBPEBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=self.d_ff,
                    d_gate_ema=cfg.d_gate_ema,
                    rope_base=cfg.rope_base,
                    group=_resolve_layer_spec(arm, li)[0],
                    clock_mode=_resolve_layer_spec(arm, li)[1],
                )
                for li in range(cfg.n_layers)
            ]
        )
        self.final_norm = BPERMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv_compact.weight, mean=0.0, std=std)
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.attn.u_proj.weight, mean=0.0, std=std)
            nn.init.normal_(blk.mlp[0].weight, mean=0.0, std=std)
            nn.init.normal_(blk.mlp[2].weight, mean=0.0, std=res_std)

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

    def init_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        L = self.cfg.n_layers
        H = self.cfg.n_heads
        Dg = self.cfg.d_gate_ema
        ident = torch.zeros((batch_size, H, 16, 4), device=device, dtype=torch.float32)
        ident[..., 0] = 1.0
        return {
            "k": [torch.zeros((batch_size, H, max_seq_len, 64), device=device, dtype=dtype) for _ in range(L)],
            "v": [torch.zeros((batch_size, H, max_seq_len, 64), device=device, dtype=dtype) for _ in range(L)],
            "ema": [
                torch.zeros((batch_size, H, Dg), device=device, dtype=torch.float32)
                if blk.attn.clock_mode == "ema"
                else None
                for blk in self.blocks
            ],
            "clock": [torch.zeros((batch_size, H), device=device, dtype=torch.float32) for _ in range(L)],
            "gl": [ident.clone() for _ in range(L)],
            "gr": [ident.clone() if blk.attn.is_so4 else None for blk in self.blocks],
            "pos": 0,
        }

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
                k_cache=cache["k"][li],
                v_cache=cache["v"][li],
                start_pos=start_pos,
                ema_state=cache["ema"][li],
                cum_clock=cache["clock"][li],
                gl_state=cache["gl"][li],
                gr_state=cache["gr"][li],
            )
            x = x + a_out
            x = x + blk.mlp(blk.norm2(x))
        cache["pos"] = end_pos
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])
