"""Stage 4: 1.25B-Scale Grouped-Query Attention (`d_head = 128`, `124+4` Dekker) Graded Fiber `SO(3)⊕1` Transformer.

Implements micro-tiled `d_head = 128` GQA Triton kernels (`TILE_NB = 8` loop over `31` pure `SO(3)⊕1` blocks
to eliminate `NA_LANES = 32` register spilling) plus fused `T = 1` decode step kernels inside 100% unmodified
standard scaled dot-product attention / FlashAttention:

1. **Exact GQA Group-Shared Relative Gauge Invariance (`H_q = G * H_kv`):**
   All `G` query heads in KV group `hk` share `(G_{t,hk}, c_{t,hk})`, so
   `<T_{G_t^*} q_t^{(g)}, T_{G_s^*} k_s> == <q_t^{(g)}, T_{G_t G_s^*} k_s>` holds identically while
   amortizing quaternion scans and KV-cache footprint by `G` (`4x` at `16:4` Llama-3 GQA).
2. **CTA-Uniform KV-Group Role Partition (`H_kv = N_VAULT + N_ABELIAN + N_GRADED`):**
   - `0 .. N_VAULT-1`: Vault (`Phi = 0`, optional linear `124+4` Dekker decay `vault_lambda = 5e-4`).
   - `N_VAULT .. N_VAULT+N_AB-1`: Pure Paper-1 `SO(2)` rotary (`62` Q/K pairs, `64` V/Out pairs) + `124+4` Dekker.
   - `N_VAULT+N_AB .. H_kv-1`: 100%-Pure `31`-Block `SO(3)⊕1` (`ch 0..123`, zero Role-3 `SO(2)` trig) + `124+4` Dekker
     Q/K (`ch 124..127`) & raw pass-through V/Out (`ch 124..127`).
3. **Hybrid `124 FP8 E4M3FN + 4 BF16` KV Quantization & `CUDAGraph`-Native `T = 1` Decode:**
   Content channels `0..123` quantize cleanly to `float8_e4m3fn` while the 4 Dekker channels `124..127`
   stay in `bf16` (`>= 0.999` cosine at `T = 65,536`). `forward_with_kv_cache` avoids `enable_gqa=True` +
   non-`None` `attn_mask` (PyTorch 2.5 SDPA guard) and supports zero-host-sync `torch.cuda.CUDAGraph` capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge_124m import BPERMSNorm, chunked_ema_prev_scan_124m
from .graded_124m import fast_cayley_quat_scan
from .layers import quat_act_so3, quat_cayley2, quat_conj, quat_mul, quat_normalize

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

try:
    F.scaled_dot_product_attention(
        torch.zeros(1, 2, 1, 4),
        torch.zeros(1, 1, 1, 4),
        torch.zeros(1, 1, 1, 4),
        enable_gqa=True,
    )
    HAS_SDPA_GQA = True
except TypeError:
    HAS_SDPA_GQA = False

S_BF16_128 = 4.0  # Exact power-of-two in bf16
Z_SCALE_128 = math.sqrt(128.0) / S_BF16_128  # 2 * sqrt(2) = 2.8284271247461903
Q_SCALE_124_TO_128 = math.sqrt(128.0 / 124.0)
N_NA_BLOCKS_128 = 31  # 31 x 4 = 124 content channels; ch 124..127 = 4 Dekker channels


def _safe_gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Safe GQA SDPA obeying PREFLIGHT_CHECKLIST §1.5.2 (never combine `enable_gqa=True` with non-None `attn_mask`)."""
    if attn_mask is None and HAS_SDPA_GQA:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal, enable_gqa=True)
    g = q.shape[1] // k.shape[1]
    if g == 1:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    return F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(g, dim=1),
        v.repeat_interleave(g, dim=1),
        attn_mask=attn_mask,
        is_causal=is_causal,
    )


# ---------------------------------------------------------------------------
# 1. Micro-Tiled (`TILE_NB = 8`) Triton Kernels for GQA `d_head = 128` (`124+4`)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _qmul_gqa_inline(a0, a1, a2, a3, b0, b1, b2, b3):
        return (
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        )

    @triton.jit
    def _qact_gqa_inline(g0, g1, g2, g3, v0, v1, v2, v3):
        """Evaluate g (*) v (*) g* in registers."""
        t0, t1, t2, t3 = _qmul_gqa_inline(g0, g1, g2, g3, v0, v1, v2, v3)
        return _qmul_gqa_inline(t0, t1, t2, t3, g0, -g1, -g2, -g3)

    @triton.jit
    def _qact_fwd_bwd_gqa_inline(g0, g1, g2, g3, x0, x1, x2, x3, dy0, dy1, dy2, dy3):
        """VJP for y = g (*) x (*) g*: returns (dx0..dx3, dg0..dg3)."""
        dx0, dx1, dx2, dx3 = _qact_gqa_inline(g0, -g1, -g2, -g3, dy0, dy1, dy2, dy3)
        y0, y1, y2, y3 = _qact_gqa_inline(g0, g1, g2, g3, x0, x1, x2, x3)
        l0, l1, l2, l3 = _qmul_gqa_inline(dy0, dy1, dy2, dy3, y0, -y1, -y2, -y3)
        r0, r1, r2, r3 = _qmul_gqa_inline(dy0, -dy1, -dy2, -dy3, y0, y1, y2, y3)
        dg0, dg1, dg2, dg3 = _qmul_gqa_inline(l0 + r0, l1 + r1, l2 + r2, l3 + r3, g0, g1, g2, g3)
        return dx0, dx1, dx2, dx3, dg0, dg1, dg2, dg3

    @triton.jit
    def _qact_inv_bwd_gqa_inline(g0, g1, g2, g3, x0, x1, x2, x3, dy0, dy1, dy2, dy3):
        """VJP for y = g* (*) x (*) g: returns (dx0..dx3, dg0..dg3)."""
        dx0, dx1, dx2, dx3, dh0, dh1, dh2, dh3 = _qact_fwd_bwd_gqa_inline(
            g0, -g1, -g2, -g3, x0, x1, x2, x3, dy0, dy1, dy2, dy3
        )
        return dx0, dx1, dx2, dx3, dh0, -dh1, -dh2, -dh3

    @triton.jit
    def _graded_gqa128_qkv_fwd_kernel(
        QKV_ptr,
        GL_ptr,
        C_ptr,
        LAM_ptr,
        F_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        stride_qb,
        stride_qt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        scale_q,
        s_bf16,
        z_scale,
        SPLIT_BF16: tl.constexpr,
        VAULT_DEKKER: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """CTA-uniform micro-tiled (`TILE_NB = 8`) GQA `d_head = 128` (`124+4` Dekker) forward QKV kernel."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        row_base = b * stride_qb + offs_t64[:, None] * stride_qt
        kv_out_row = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128
        c_off = (b * H_KV + hk) * T + offs_t64

        # --- Role 1: Vault (hk < N_VAULT) ---
        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            is_content_qk = offs_p[None, :] < 62
            is_hi_pair = offs_p[None, :] == 62

            if VAULT_DEKKER:
                c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                lam = tl.load(LAM_ptr + hk).to(tl.float32)
                z_full = (lam * c) * z_scale
                if SPLIT_BF16:
                    z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                    z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
                else:
                    z_hi = z_full
                    z_lo = tl.zeros_like(z_full)
                z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])
                s_val = tl.zeros([BLOCK_T, 64], dtype=tl.float32) + s_bf16
            else:
                z_pair = tl.zeros([BLOCK_T, 64], dtype=tl.float32)
                s_val = tl.zeros([BLOCK_T, 64], dtype=tl.float32)

            k_in = row_base + (124 * H_Q + hk * 124) + p2
            k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
            tl.store(K_ptr + kv_out_row + p2, tl.where(is_content_qk, k0, s_val), mask=mask)
            tl.store(K_ptr + kv_out_row + p2 + 1, tl.where(is_content_qk, k1, z_pair), mask=mask)

            v_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + p2
            v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
            v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(V_ptr + kv_out_row + p2, v0, mask=mask)
            tl.store(V_ptr + kv_out_row + p2 + 1, v1, mask=mask)

            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                q_in = row_base + hq * 124 + p2
                q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                q0 = tl.load(QKV_ptr + q_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                q1 = tl.load(QKV_ptr + q_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                tl.store(Q_ptr + q_out, tl.where(is_content_qk, q0 * scale_q, -z_pair), mask=mask)
                tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, q1 * scale_q, s_val), mask=mask)

        else:
            c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + hk).to(tl.float32)
            z_full = (lam * c) * z_scale
            if SPLIT_BF16:
                z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
            else:
                z_hi = z_full
                z_lo = tl.zeros_like(z_full)

            # --- Role 2: Pure Paper-1 Abelian SO(2) + 124+4 Dekker ---
            if hk < (N_VAULT + N_ABELIAN):
                offs_p = tl.arange(0, 64).to(tl.int64)
                p2 = 2 * offs_p[None, :]
                is_content_qk = offs_p[None, :] < 62
                is_hi_pair = offs_p[None, :] == 62
                z_pair = tl.where(is_hi_pair, z_hi[:, None], z_lo[:, None])
                s_val = tl.zeros([BLOCK_T, 64], dtype=tl.float32) + s_bf16

                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                k_in = row_base + (124 * H_Q + hk * 124) + p2
                k0 = tl.load(QKV_ptr + k_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k1 = tl.load(QKV_ptr + k_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                kc0 = k0 * cos_p - k1 * sin_p
                kc1 = k0 * sin_p + k1 * cos_p
                tl.store(K_ptr + kv_out_row + p2, tl.where(is_content_qk, kc0, s_val), mask=mask)
                tl.store(K_ptr + kv_out_row + p2 + 1, tl.where(is_content_qk, kc1, z_pair), mask=mask)

                v_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + p2
                v0 = tl.load(QKV_ptr + v_in, mask=mask, other=0.0).to(tl.float32)
                v1 = tl.load(QKV_ptr + v_in + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(V_ptr + kv_out_row + p2, v0 * cos_p + v1 * sin_p, mask=mask)
                tl.store(V_ptr + kv_out_row + p2 + 1, -v0 * sin_p + v1 * cos_p, mask=mask)

                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_in = row_base + hq * 124 + p2
                    q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                    q0 = tl.load(QKV_ptr + q_in, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                    q1 = tl.load(QKV_ptr + q_in + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                    qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
                    qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
                    tl.store(Q_ptr + q_out, tl.where(is_content_qk, qc0, -z_pair), mask=mask)
                    tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_val), mask=mask)

            else:
                # --- Role 3: 100%-Pure 31-Block SO(3)+1 (micro-tiled TILE_NB = 8) + 124+4 Dekker ---
                # Tail ch 124..127 (2 pairs: hi & lo)
                offs_2 = tl.arange(0, 2).to(tl.int64)
                ch_tail = 124 + 2 * offs_2[None, :]
                z_tail = tl.where(offs_2[None, :] == 0, z_hi[:, None], z_lo[:, None])
                s_tail = tl.zeros([BLOCK_T, 2], dtype=tl.float32) + s_bf16

                tl.store(K_ptr + kv_out_row + ch_tail, s_tail, mask=mask)
                tl.store(K_ptr + kv_out_row + ch_tail + 1, z_tail, mask=mask)

                v_tail_in = row_base + (124 * (H_Q + H_KV) + hk * 128) + ch_tail
                vt0 = tl.load(QKV_ptr + v_tail_in, mask=mask, other=0.0).to(tl.float32)
                vt1 = tl.load(QKV_ptr + v_tail_in + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(V_ptr + kv_out_row + ch_tail, vt0, mask=mask)
                tl.store(V_ptr + kv_out_row + ch_tail + 1, vt1, mask=mask)

                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_out_tail = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_tail
                    tl.store(Q_ptr + q_out_tail, -z_tail, mask=mask)
                    tl.store(Q_ptr + q_out_tail + 1, s_tail, mask=mask)

                # Micro-tiled 31 SO(3)+1 blocks in chunks of 8 (zero register spilling!)
                H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN
                h_na = hk - (N_VAULT + N_ABELIAN)
                for nb_start in tl.static_range(0, 31, 8):
                    offs_nb = nb_start + tl.arange(0, 8).to(tl.int64)
                    mask_nb = mask & (offs_nb[None, :] < 31)
                    ch_nb = offs_nb[None, :] * 4

                    g_off = (((b * H_NA + h_na) * 31 + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                    g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                    g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                    # K inverse sandwich g* (*) k (*) g
                    k_in_nb = row_base + (124 * H_Q + hk * 124) + ch_nb
                    nk0 = tl.load(QKV_ptr + k_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nk1 = tl.load(QKV_ptr + k_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nk2 = tl.load(QKV_ptr + k_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nk3 = tl.load(QKV_ptr + k_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    kr0, kr1, kr2, kr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nk0, nk1, nk2, nk3)
                    tl.store(K_ptr + kv_out_row + ch_nb + 0, kr0, mask=mask_nb)
                    tl.store(K_ptr + kv_out_row + ch_nb + 1, kr1, mask=mask_nb)
                    tl.store(K_ptr + kv_out_row + ch_nb + 2, kr2, mask=mask_nb)
                    tl.store(K_ptr + kv_out_row + ch_nb + 3, kr3, mask=mask_nb)

                    # V inverse sandwich g* (*) v (*) g
                    v_in_nb = row_base + (124 * (H_Q + H_KV) + hk * 128) + ch_nb
                    nv0 = tl.load(QKV_ptr + v_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nv1 = tl.load(QKV_ptr + v_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nv2 = tl.load(QKV_ptr + v_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nv3 = tl.load(QKV_ptr + v_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    vr0, vr1, vr2, vr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nv0, nv1, nv2, nv3)
                    tl.store(V_ptr + kv_out_row + ch_nb + 0, vr0, mask=mask_nb)
                    tl.store(V_ptr + kv_out_row + ch_nb + 1, vr1, mask=mask_nb)
                    tl.store(V_ptr + kv_out_row + ch_nb + 2, vr2, mask=mask_nb)
                    tl.store(V_ptr + kv_out_row + ch_nb + 3, vr3, mask=mask_nb)

                    # All G query heads reuse g0..g3 in registers!
                    for g_i in tl.static_range(G):
                        hq = hk * G + g_i
                        q_in_nb = row_base + hq * 124 + ch_nb
                        q_out_nb = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_nb
                        nq0 = tl.load(QKV_ptr + q_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                        nq1 = tl.load(QKV_ptr + q_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        nq2 = tl.load(QKV_ptr + q_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        nq3 = tl.load(QKV_ptr + q_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                        qr0, qr1, qr2, qr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nq0, nq1, nq2, nq3)
                        tl.store(Q_ptr + q_out_nb + 0, qr0 * scale_q, mask=mask_nb)
                        tl.store(Q_ptr + q_out_nb + 1, qr1 * scale_q, mask=mask_nb)
                        tl.store(Q_ptr + q_out_nb + 2, qr2 * scale_q, mask=mask_nb)
                        tl.store(Q_ptr + q_out_nb + 3, qr3 * scale_q, mask=mask_nb)

    @triton.jit
    def _graded_gqa128_qkv_bwd_kernel(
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
        stride_qb,
        stride_qt,
        stride_dqb,
        stride_dqt,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        scale_q,
        z_scale,
        VAULT_DEKKER: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Exact CTA-uniform micro-tiled (`TILE_NB = 8`) backward for `_graded_gqa128_qkv_fwd_kernel`."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        row_in = b * stride_qb + offs_t64[:, None] * stride_qt
        row_dout = b * stride_dqb + offs_t64[:, None] * stride_dqt
        kv_out_row = ((b * H_KV + hk) * T + offs_t64[:, None]) * 128
        c_off = (b * H_KV + hk) * T + offs_t64

        # --- Role 1: Vault ---
        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            is_content_qk = offs_p[None, :] < 62
            is_hi_pair = offs_p[None, :] == 62

            k_off = (124 * H_Q + hk * 124) + p2
            dky0 = tl.load(DK_ptr + kv_out_row + p2, mask=mask, other=0.0).to(tl.float32)
            dky1 = tl.load(DK_ptr + kv_out_row + p2 + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(DQKV_ptr + row_dout + k_off, dky0, mask=mask & is_content_qk)
            tl.store(DQKV_ptr + row_dout + k_off + 1, dky1, mask=mask & is_content_qk)

            v_off = (124 * (H_Q + H_KV) + hk * 128) + p2
            dvy0 = tl.load(DV_ptr + kv_out_row + p2, mask=mask, other=0.0).to(tl.float32)
            dvy1 = tl.load(DV_ptr + kv_out_row + p2 + 1, mask=mask, other=0.0).to(tl.float32)
            tl.store(DQKV_ptr + row_dout + v_off, dvy0, mask=mask)
            tl.store(DQKV_ptr + row_dout + v_off + 1, dvy1, mask=mask)

            dz_acc = tl.where(is_hi_pair & mask, dky1, 0.0)
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                q_off = hq * 124 + p2
                q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                dqy0 = tl.load(DQ_ptr + q_out, mask=mask, other=0.0).to(tl.float32)
                dqy1 = tl.load(DQ_ptr + q_out + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(DQKV_ptr + row_dout + q_off, dqy0 * scale_q, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + row_dout + q_off + 1, dqy1 * scale_q, mask=mask & is_content_qk)
                dz_acc += tl.where(is_hi_pair & mask, -dqy0, 0.0)

            if VAULT_DEKKER:
                c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
                lam = tl.load(LAM_ptr + hk).to(tl.float32)
                dz_t = tl.sum(dz_acc, axis=1)
                tl.store(DC_ptr + c_off, dz_t * (lam * z_scale), mask=mask_t)
                tl.atomic_add(DLAM_ptr + hk, tl.sum(dz_t * c * z_scale, axis=0))
            else:
                tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)

        else:
            c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            lam = tl.load(LAM_ptr + hk).to(tl.float32)

            # --- Role 2: Pure Paper-1 Abelian SO(2) + 124+4 Dekker ---
            if hk < (N_VAULT + N_ABELIAN):
                offs_p = tl.arange(0, 64).to(tl.int64)
                p2 = 2 * offs_p[None, :]
                is_content_qk = offs_p[None, :] < 62
                is_hi_pair = offs_p[None, :] == 62

                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c[:, None] * freq[None, :]
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                k_off = (124 * H_Q + hk * 124) + p2
                k0 = tl.load(QKV_ptr + row_in + k_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                k1 = tl.load(QKV_ptr + row_in + k_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                dky0 = tl.load(DK_ptr + kv_out_row + p2, mask=mask, other=0.0).to(tl.float32)
                dky1 = tl.load(DK_ptr + kv_out_row + p2 + 1, mask=mask, other=0.0).to(tl.float32)
                ky0 = k0 * cos_p - k1 * sin_p
                ky1 = k0 * sin_p + k1 * cos_p
                tl.store(DQKV_ptr + row_dout + k_off, dky0 * cos_p + dky1 * sin_p, mask=mask & is_content_qk)
                tl.store(DQKV_ptr + row_dout + k_off + 1, -dky0 * sin_p + dky1 * cos_p, mask=mask & is_content_qk)

                v_off = (124 * (H_Q + H_KV) + hk * 128) + p2
                v0 = tl.load(QKV_ptr + row_in + v_off, mask=mask, other=0.0).to(tl.float32)
                v1 = tl.load(QKV_ptr + row_in + v_off + 1, mask=mask, other=0.0).to(tl.float32)
                dvy0 = tl.load(DV_ptr + kv_out_row + p2, mask=mask, other=0.0).to(tl.float32)
                dvy1 = tl.load(DV_ptr + kv_out_row + p2 + 1, mask=mask, other=0.0).to(tl.float32)
                vy0 = v0 * cos_p + v1 * sin_p
                vy1 = -v0 * sin_p + v1 * cos_p
                tl.store(DQKV_ptr + row_dout + v_off, dvy0 * cos_p - dvy1 * sin_p, mask=mask)
                tl.store(DQKV_ptr + row_dout + v_off + 1, dvy0 * sin_p + dvy1 * cos_p, mask=mask)

                dphi_acc = tl.where(is_content_qk & mask, (dky1 * ky0 - dky0 * ky1) * freq[None, :], 0.0)
                dphi_acc += tl.where(mask, -(dvy1 * vy0 - dvy0 * vy1) * freq[None, :], 0.0)
                dz_acc = tl.where(is_hi_pair & mask, dky1, 0.0)

                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_off = hq * 124 + p2
                    q_out = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                    q0 = tl.load(QKV_ptr + row_in + q_off, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                    q1 = tl.load(QKV_ptr + row_in + q_off + 1, mask=mask & is_content_qk, other=0.0).to(tl.float32)
                    dqy0 = tl.load(DQ_ptr + q_out, mask=mask, other=0.0).to(tl.float32)
                    dqy1 = tl.load(DQ_ptr + q_out + 1, mask=mask, other=0.0).to(tl.float32)
                    qy0 = (q0 * cos_p - q1 * sin_p) * scale_q
                    qy1 = (q0 * sin_p + q1 * cos_p) * scale_q
                    tl.store(DQKV_ptr + row_dout + q_off, (dqy0 * cos_p + dqy1 * sin_p) * scale_q, mask=mask & is_content_qk)
                    tl.store(DQKV_ptr + row_dout + q_off + 1, (-dqy0 * sin_p + dqy1 * cos_p) * scale_q, mask=mask & is_content_qk)
                    dphi_acc += tl.where(is_content_qk & mask, (dqy1 * qy0 - dqy0 * qy1) * freq[None, :], 0.0)
                    dz_acc += tl.where(is_hi_pair & mask, -dqy0, 0.0)

                dz_t = tl.sum(dz_acc, axis=1)
                tl.store(DC_ptr + c_off, tl.sum(dphi_acc, axis=1) + dz_t * (lam * z_scale), mask=mask_t)
                tl.atomic_add(DLAM_ptr + hk, tl.sum(dz_t * c * z_scale, axis=0))

            else:
                # --- Role 3: 100%-Pure 31-Block SO(3)+1 Backward (micro-tiled TILE_NB = 8) + 124+4 Dekker ---
                # Tail ch 124..127 (V pass-through + Dekker hi-pair dc/dlam)
                offs_2 = tl.arange(0, 2).to(tl.int64)
                ch_tail = 124 + 2 * offs_2[None, :]
                v_tail_off = (124 * (H_Q + H_KV) + hk * 128) + ch_tail
                dvt0 = tl.load(DV_ptr + kv_out_row + ch_tail, mask=mask, other=0.0).to(tl.float32)
                dvt1 = tl.load(DV_ptr + kv_out_row + ch_tail + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(DQKV_ptr + row_dout + v_tail_off, dvt0, mask=mask)
                tl.store(DQKV_ptr + row_dout + v_tail_off + 1, dvt1, mask=mask)

                kv_out_1d = ((b * H_KV + hk) * T + offs_t64) * 128
                dz_t = tl.load(DK_ptr + kv_out_1d + 125, mask=mask_t, other=0.0).to(tl.float32)
                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_out_hi = ((b * H_Q + hq) * T + offs_t64) * 128 + 124
                    dz_t -= tl.load(DQ_ptr + q_out_hi, mask=mask_t, other=0.0).to(tl.float32)
                tl.store(DC_ptr + c_off, dz_t * (lam * z_scale), mask=mask_t)
                tl.atomic_add(DLAM_ptr + hk, tl.sum(dz_t * c * z_scale, axis=0))

                # Micro-tiled 31 SO(3)+1 blocks backward in chunks of 8
                H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN
                h_na = hk - (N_VAULT + N_ABELIAN)
                for nb_start in tl.static_range(0, 31, 8):
                    offs_nb = nb_start + tl.arange(0, 8).to(tl.int64)
                    mask_nb = mask & (offs_nb[None, :] < 31)
                    ch_nb = offs_nb[None, :] * 4

                    g_off = (((b * H_NA + h_na) * 31 + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                    g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                    g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                    # K backward
                    k_off_nb = (124 * H_Q + hk * 124) + ch_nb
                    nk0 = tl.load(QKV_ptr + row_in + k_off_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nk1 = tl.load(QKV_ptr + row_in + k_off_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nk2 = tl.load(QKV_ptr + row_in + k_off_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nk3 = tl.load(QKV_ptr + row_in + k_off_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndky0 = tl.load(DK_ptr + kv_out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    ndky1 = tl.load(DK_ptr + kv_out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    ndky2 = tl.load(DK_ptr + kv_out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    ndky3 = tl.load(DK_ptr + kv_out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndk0, ndk1, ndk2, ndk3, dg0, dg1, dg2, dg3 = _qact_inv_bwd_gqa_inline(
                        g0, g1, g2, g3, nk0, nk1, nk2, nk3, ndky0, ndky1, ndky2, ndky3
                    )
                    tl.store(DQKV_ptr + row_dout + k_off_nb + 0, ndk0, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + k_off_nb + 1, ndk1, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + k_off_nb + 2, ndk2, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + k_off_nb + 3, ndk3, mask=mask_nb)

                    # V backward
                    v_off_nb = (124 * (H_Q + H_KV) + hk * 128) + ch_nb
                    nv0 = tl.load(QKV_ptr + row_in + v_off_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nv1 = tl.load(QKV_ptr + row_in + v_off_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nv2 = tl.load(QKV_ptr + row_in + v_off_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nv3 = tl.load(QKV_ptr + row_in + v_off_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndvy0 = tl.load(DV_ptr + kv_out_row + ch_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    ndvy1 = tl.load(DV_ptr + kv_out_row + ch_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    ndvy2 = tl.load(DV_ptr + kv_out_row + ch_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    ndvy3 = tl.load(DV_ptr + kv_out_row + ch_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndv0, ndv1, ndv2, ndv3, dgv0, dgv1, dgv2, dgv3 = _qact_inv_bwd_gqa_inline(
                        g0, g1, g2, g3, nv0, nv1, nv2, nv3, ndvy0, ndvy1, ndvy2, ndvy3
                    )
                    tl.store(DQKV_ptr + row_dout + v_off_nb + 0, ndv0, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + v_off_nb + 1, ndv1, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + v_off_nb + 2, ndv2, mask=mask_nb)
                    tl.store(DQKV_ptr + row_dout + v_off_nb + 3, ndv3, mask=mask_nb)
                    dg0 += dgv0
                    dg1 += dgv1
                    dg2 += dgv2
                    dg3 += dgv3

                    # All G query heads backward (accumulate into dg0..dg3 in registers!)
                    for g_i in tl.static_range(G):
                        hq = hk * G + g_i
                        q_off_nb = hq * 124 + ch_nb
                        q_out_nb = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_nb
                        nq0 = tl.load(QKV_ptr + row_in + q_off_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                        nq1 = tl.load(QKV_ptr + row_in + q_off_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                        nq2 = tl.load(QKV_ptr + row_in + q_off_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                        nq3 = tl.load(QKV_ptr + row_in + q_off_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                        ndqy0 = tl.load(DQ_ptr + q_out_nb + 0, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                        ndqy1 = tl.load(DQ_ptr + q_out_nb + 1, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                        ndqy2 = tl.load(DQ_ptr + q_out_nb + 2, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                        ndqy3 = tl.load(DQ_ptr + q_out_nb + 3, mask=mask_nb, other=0.0).to(tl.float32) * scale_q
                        ndq0, ndq1, ndq2, ndq3, dgq0, dgq1, dgq2, dgq3 = _qact_inv_bwd_gqa_inline(
                            g0, g1, g2, g3, nq0, nq1, nq2, nq3, ndqy0, ndqy1, ndqy2, ndqy3
                        )
                        tl.store(DQKV_ptr + row_dout + q_off_nb + 0, ndq0, mask=mask_nb)
                        tl.store(DQKV_ptr + row_dout + q_off_nb + 1, ndq1, mask=mask_nb)
                        tl.store(DQKV_ptr + row_dout + q_off_nb + 2, ndq2, mask=mask_nb)
                        tl.store(DQKV_ptr + row_dout + q_off_nb + 3, ndq3, mask=mask_nb)
                        dg0 += dgq0
                        dg1 += dgq1
                        dg2 += dgq2
                        dg3 += dgq3

                    tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                    tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)

    @triton.jit
    def _graded_gqa128_out_fwd_kernel(
        X_ptr,
        GL_ptr,
        C_ptr,
        F_ptr,
        Y_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Micro-tiled GQA `d_head = 128` output un-rotation + transpose `(B, H_Q, T, 128) -> (B, T, H_Q*128)`."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]

        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_b = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                out_b = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
                x0 = tl.load(X_ptr + in_b, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(X_ptr + in_b + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(Y_ptr + out_b, x0, mask=mask)
                tl.store(Y_ptr + out_b + 1, x1, mask=mask)
        elif hk < (N_VAULT + N_ABELIAN):
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            c = tl.load(C_ptr + (b * H_KV + hk) * T + offs_t64, mask=mask_t, other=0.0).to(tl.float32)
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_b = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                out_b = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
                x0 = tl.load(X_ptr + in_b, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(X_ptr + in_b + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(Y_ptr + out_b, x0 * cos_p - x1 * sin_p, mask=mask)
                tl.store(Y_ptr + out_b + 1, x0 * sin_p + x1 * cos_p, mask=mask)
        else:
            # Role 3: pass-through tail ch 124..127 + micro-tiled 31-block forward SO(3) sandwich g (*) x (*) g*
            offs_2 = tl.arange(0, 2).to(tl.int64)
            ch_tail = 124 + 2 * offs_2[None, :]
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_t = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_tail
                out_t = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + ch_tail
                xt0 = tl.load(X_ptr + in_t, mask=mask, other=0.0).to(tl.float32)
                xt1 = tl.load(X_ptr + in_t + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(Y_ptr + out_t, xt0, mask=mask)
                tl.store(Y_ptr + out_t + 1, xt1, mask=mask)

            H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN
            h_na = hk - (N_VAULT + N_ABELIAN)
            for nb_start in tl.static_range(0, 31, 8):
                offs_nb = nb_start + tl.arange(0, 8).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < 31)
                ch_nb = offs_nb[None, :] * 4
                g_off = (((b * H_NA + h_na) * 31 + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)
                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    in_nb = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_nb
                    out_nb = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + ch_nb
                    nx0 = tl.load(X_ptr + in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nx1 = tl.load(X_ptr + in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nx2 = tl.load(X_ptr + in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nx3 = tl.load(X_ptr + in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ny0, ny1, ny2, ny3 = _qact_gqa_inline(g0, g1, g2, g3, nx0, nx1, nx2, nx3)
                    tl.store(Y_ptr + out_nb + 0, ny0, mask=mask_nb)
                    tl.store(Y_ptr + out_nb + 1, ny1, mask=mask_nb)
                    tl.store(Y_ptr + out_nb + 2, ny2, mask=mask_nb)
                    tl.store(Y_ptr + out_nb + 3, ny3, mask=mask_nb)

    @triton.jit
    def _graded_gqa128_out_bwd_kernel(
        DY_ptr,
        X_ptr,
        GL_ptr,
        C_ptr,
        F_ptr,
        DX_ptr,
        DGL_ptr,
        DC_ptr,
        T,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Exact micro-tiled backward for `_graded_gqa128_out_fwd_kernel`."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G

        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_t64 = offs_t.to(tl.int64)
        mask_t = offs_t < T
        mask = mask_t[:, None]
        c_off = (b * H_KV + hk) * T + offs_t64

        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_b = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                out_b = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
                dy0 = tl.load(DY_ptr + out_b, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + out_b + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(DX_ptr + in_b, dy0, mask=mask)
                tl.store(DX_ptr + in_b + 1, dy1, mask=mask)
            tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)
        elif hk < (N_VAULT + N_ABELIAN):
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p[None, :]
            c = tl.load(C_ptr + c_off, mask=mask_t, other=0.0).to(tl.float32)
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c[:, None] * freq[None, :]
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            dphi_acc = tl.zeros([BLOCK_T, 64], dtype=tl.float32)
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_b = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + p2
                out_b = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + p2
                x0 = tl.load(X_ptr + in_b, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(X_ptr + in_b + 1, mask=mask, other=0.0).to(tl.float32)
                dy0 = tl.load(DY_ptr + out_b, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + out_b + 1, mask=mask, other=0.0).to(tl.float32)
                y0 = x0 * cos_p - x1 * sin_p
                y1 = x0 * sin_p + x1 * cos_p
                tl.store(DX_ptr + in_b, dy0 * cos_p + dy1 * sin_p, mask=mask)
                tl.store(DX_ptr + in_b + 1, -dy0 * sin_p + dy1 * cos_p, mask=mask)
                dphi_acc += tl.where(mask, (dy1 * y0 - dy0 * y1) * freq[None, :], 0.0)
            tl.store(DC_ptr + c_off, tl.sum(dphi_acc, axis=1), mask=mask_t)
        else:
            tl.store(DC_ptr + c_off, tl.zeros([BLOCK_T], dtype=tl.float32), mask=mask_t)
            offs_2 = tl.arange(0, 2).to(tl.int64)
            ch_tail = 124 + 2 * offs_2[None, :]
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                in_t = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_tail
                out_t = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + ch_tail
                dyt0 = tl.load(DY_ptr + out_t, mask=mask, other=0.0).to(tl.float32)
                dyt1 = tl.load(DY_ptr + out_t + 1, mask=mask, other=0.0).to(tl.float32)
                tl.store(DX_ptr + in_t, dyt0, mask=mask)
                tl.store(DX_ptr + in_t + 1, dyt1, mask=mask)

            H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN
            h_na = hk - (N_VAULT + N_ABELIAN)
            for nb_start in tl.static_range(0, 31, 8):
                offs_nb = nb_start + tl.arange(0, 8).to(tl.int64)
                mask_nb = mask & (offs_nb[None, :] < 31)
                ch_nb = offs_nb[None, :] * 4
                g_off = (((b * H_NA + h_na) * 31 + offs_nb[None, :]) * T + offs_t64[:, None]) * 4
                g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                dg0 = tl.zeros([BLOCK_T, 8], dtype=tl.float32)
                dg1 = tl.zeros([BLOCK_T, 8], dtype=tl.float32)
                dg2 = tl.zeros([BLOCK_T, 8], dtype=tl.float32)
                dg3 = tl.zeros([BLOCK_T, 8], dtype=tl.float32)
                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    in_nb = ((b * H_Q + hq) * T + offs_t64[:, None]) * 128 + ch_nb
                    out_nb = ((b * T + offs_t64[:, None]) * H_Q + hq) * 128 + ch_nb
                    nx0 = tl.load(X_ptr + in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nx1 = tl.load(X_ptr + in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nx2 = tl.load(X_ptr + in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nx3 = tl.load(X_ptr + in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndy0 = tl.load(DY_ptr + out_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    ndy1 = tl.load(DY_ptr + out_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    ndy2 = tl.load(DY_ptr + out_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    ndy3 = tl.load(DY_ptr + out_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    ndx0, ndx1, ndx2, ndx3, dgi0, dgi1, dgi2, dgi3 = _qact_fwd_bwd_gqa_inline(
                        g0, g1, g2, g3, nx0, nx1, nx2, nx3, ndy0, ndy1, ndy2, ndy3
                    )
                    tl.store(DX_ptr + in_nb + 0, ndx0, mask=mask_nb)
                    tl.store(DX_ptr + in_nb + 1, ndx1, mask=mask_nb)
                    tl.store(DX_ptr + in_nb + 2, ndx2, mask=mask_nb)
                    tl.store(DX_ptr + in_nb + 3, ndx3, mask=mask_nb)
                    dg0 += dgi0
                    dg1 += dgi1
                    dg2 += dgi2
                    dg3 += dgi3
                tl.store(DGL_ptr + g_off + 0, dg0, mask=mask_nb)
                tl.store(DGL_ptr + g_off + 1, dg1, mask=mask_nb)
                tl.store(DGL_ptr + g_off + 2, dg2, mask=mask_nb)
                tl.store(DGL_ptr + g_off + 3, dg3, mask=mask_nb)

    @triton.jit
    def _graded_gqa128_decode_step_qkv_kernel(
        QKV_ptr,
        U_ptr,
        AXIS_ptr,
        EMA_ptr,
        CLK_ptr,
        GL_ptr,
        GAMMA_L_ptr,
        ALPHA_ptr,
        EPS_L_ptr,
        ETA_ptr,
        F_ptr,
        POS_ptr,
        Q_ptr,
        KC_ptr,
        VC_ptr,
        stride_qb,
        stride_ub,
        stride_ab,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_vcb,
        stride_vch,
        stride_vct,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
        D_G: tl.constexpr,
        DG_BLOCK: tl.constexpr,
        max_gamma,
        vault_lambda,
        scale_q,
        s_bf16,
        z_scale,
        SPLIT_BF16: tl.constexpr,
        VAULT_DEKKER: tl.constexpr,
    ):
        """Fused CUDAGraph-safe `T = 1` decode kernel: EMA + novelty + clock + Dekker + Cayley + quat_mul + QKV + KV scatter."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G
        H_ACT: tl.constexpr = H_KV - N_VAULT
        H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN

        pos = tl.load(POS_ptr).to(tl.int64)
        row_qkv = b * stride_qb
        kc_row = b * stride_kcb + hk * stride_kch + pos * stride_kct
        vc_row = b * stride_vcb + hk * stride_vch + pos * stride_vct
        clk_idx = b * H_KV + hk

        # --- Role 1: Vault (hk < N_VAULT) ---
        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p
            is_content_qk = offs_p < 62
            is_hi_pair = offs_p == 62
            if VAULT_DEKKER:
                c_new = tl.load(CLK_ptr + clk_idx).to(tl.float32) + 1.0
                tl.store(CLK_ptr + clk_idx, c_new)
                z_full = (vault_lambda * c_new) * z_scale
                if SPLIT_BF16:
                    z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                    z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
                else:
                    z_hi = z_full
                    z_lo = 0.0
                z_pair = tl.where(
                    is_hi_pair,
                    tl.zeros([64], dtype=tl.float32) + z_hi,
                    tl.zeros([64], dtype=tl.float32) + z_lo,
                )
                s_val = tl.zeros([64], dtype=tl.float32) + s_bf16
            else:
                z_pair = tl.zeros([64], dtype=tl.float32)
                s_val = tl.zeros([64], dtype=tl.float32)

            k_in = row_qkv + (124 * H_Q + hk * 124) + p2
            k0 = tl.load(QKV_ptr + k_in, mask=is_content_qk, other=0.0).to(tl.float32)
            k1 = tl.load(QKV_ptr + k_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
            tl.store(KC_ptr + kc_row + p2, tl.where(is_content_qk, k0, s_val))
            tl.store(KC_ptr + kc_row + p2 + 1, tl.where(is_content_qk, k1, z_pair))

            v_in = row_qkv + (124 * (H_Q + H_KV) + hk * 128) + p2
            v0 = tl.load(QKV_ptr + v_in).to(tl.float32)
            v1 = tl.load(QKV_ptr + v_in + 1).to(tl.float32)
            tl.store(VC_ptr + vc_row + p2, v0)
            tl.store(VC_ptr + vc_row + p2 + 1, v1)

            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                q_in = row_qkv + hq * 124 + p2
                q_out = (b * H_Q + hq) * 128 + p2
                q0 = tl.load(QKV_ptr + q_in, mask=is_content_qk, other=0.0).to(tl.float32)
                q1 = tl.load(QKV_ptr + q_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
                tl.store(Q_ptr + q_out, tl.where(is_content_qk, q0 * scale_q, -z_pair))
                tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, q1 * scale_q, s_val))
        else:
            # Active KV groups: fused EMA novelty update + semantic clock increment
            ha = hk - N_VAULT
            offs_dg = tl.arange(0, DG_BLOCK).to(tl.int64)
            mask_dg = offs_dg < D_G
            u_off = b * stride_ub + ha * D_G + offs_dg
            ema_off = (b * H_ACT + ha) * D_G + offs_dg

            u = tl.load(U_ptr + u_off, mask=mask_dg, other=0.0).to(tl.float32)
            u_norm = u / tl.maximum(tl.sqrt(tl.sum(u * u, axis=0)), 1e-6)
            s_prev = tl.load(EMA_ptr + ema_off, mask=mask_dg, other=0.0).to(tl.float32)
            s_norm = s_prev / tl.sqrt(tl.sum(s_prev * s_prev, axis=0) + 1e-6)
            nov = tl.minimum(tl.maximum(1.0 - tl.sum(u_norm * s_norm, axis=0), 0.0), 2.0)

            gamma = max_gamma * tl.sigmoid(tl.load(GAMMA_L_ptr + ha).to(tl.float32))
            s_new = gamma * s_prev + (1.0 - gamma) * u_norm
            tl.store(EMA_ptr + ema_off, s_new, mask=mask_dg)

            a_val = tl.load(ALPHA_ptr + ha).to(tl.float32)
            kappa = tl.where(a_val > 20.0, a_val, tl.log(1.0 + tl.exp(a_val)))
            eps_v = tl.sigmoid(tl.load(EPS_L_ptr + ha).to(tl.float32))
            kn = kappa * nov
            e2 = tl.exp(-2.0 * kn)
            th = (1.0 - e2) / (1.0 + e2)
            g_val = eps_v + (1.0 - eps_v) * th

            c_new = tl.load(CLK_ptr + clk_idx).to(tl.float32) + g_val
            tl.store(CLK_ptr + clk_idx, c_new)

            eta_v = tl.load(ETA_ptr + ha).to(tl.float32)
            lam = tl.where(eta_v > 20.0, eta_v, tl.log(1.0 + tl.exp(eta_v)))
            z_full = (lam * c_new) * z_scale
            if SPLIT_BF16:
                z_hi = z_full.to(tl.bfloat16).to(tl.float32)
                z_lo = (z_full - z_hi).to(tl.bfloat16).to(tl.float32)
            else:
                z_hi = z_full
                z_lo = 0.0

            # --- Role 2: Pure Paper-1 Abelian SO(2) + 124+4 Dekker ---
            if hk < (N_VAULT + N_ABELIAN):
                offs_p = tl.arange(0, 64).to(tl.int64)
                p2 = 2 * offs_p
                is_content_qk = offs_p < 62
                is_hi_pair = offs_p == 62
                z_pair = tl.where(
                    is_hi_pair,
                    tl.zeros([64], dtype=tl.float32) + z_hi,
                    tl.zeros([64], dtype=tl.float32) + z_lo,
                )
                s_val = tl.zeros([64], dtype=tl.float32) + s_bf16

                freq = tl.load(F_ptr + offs_p).to(tl.float32)
                phi = c_new * freq
                cos_p = tl.cos(phi)
                sin_p = tl.sin(phi)

                k_in = row_qkv + (124 * H_Q + hk * 124) + p2
                k0 = tl.load(QKV_ptr + k_in, mask=is_content_qk, other=0.0).to(tl.float32)
                k1 = tl.load(QKV_ptr + k_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
                tl.store(KC_ptr + kc_row + p2, tl.where(is_content_qk, k0 * cos_p - k1 * sin_p, s_val))
                tl.store(KC_ptr + kc_row + p2 + 1, tl.where(is_content_qk, k0 * sin_p + k1 * cos_p, z_pair))

                v_in = row_qkv + (124 * (H_Q + H_KV) + hk * 128) + p2
                v0 = tl.load(QKV_ptr + v_in).to(tl.float32)
                v1 = tl.load(QKV_ptr + v_in + 1).to(tl.float32)
                tl.store(VC_ptr + vc_row + p2, v0 * cos_p + v1 * sin_p)
                tl.store(VC_ptr + vc_row + p2 + 1, -v0 * sin_p + v1 * cos_p)

                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_in = row_qkv + hq * 124 + p2
                    q_out = (b * H_Q + hq) * 128 + p2
                    q0 = tl.load(QKV_ptr + q_in, mask=is_content_qk, other=0.0).to(tl.float32)
                    q1 = tl.load(QKV_ptr + q_in + 1, mask=is_content_qk, other=0.0).to(tl.float32)
                    qc0 = (q0 * cos_p - q1 * sin_p) * scale_q
                    qc1 = (q0 * sin_p + q1 * cos_p) * scale_q
                    tl.store(Q_ptr + q_out, tl.where(is_content_qk, qc0, -z_pair))
                    tl.store(Q_ptr + q_out + 1, tl.where(is_content_qk, qc1, s_val))
            else:
                # --- Role 3: 100%-Pure 31-Block SO(3)+1 (single-warp 32-lane vectorized) + 124+4 Dekker ---
                offs_2 = tl.arange(0, 2).to(tl.int64)
                ch_tail = 124 + 2 * offs_2
                z_tail = tl.where(
                    offs_2 == 0,
                    tl.zeros([2], dtype=tl.float32) + z_hi,
                    tl.zeros([2], dtype=tl.float32) + z_lo,
                )
                s_tail = tl.zeros([2], dtype=tl.float32) + s_bf16

                tl.store(KC_ptr + kc_row + ch_tail, s_tail)
                tl.store(KC_ptr + kc_row + ch_tail + 1, z_tail)

                v_tail_in = row_qkv + (124 * (H_Q + H_KV) + hk * 128) + ch_tail
                vt0 = tl.load(QKV_ptr + v_tail_in).to(tl.float32)
                vt1 = tl.load(QKV_ptr + v_tail_in + 1).to(tl.float32)
                tl.store(VC_ptr + vc_row + ch_tail, vt0)
                tl.store(VC_ptr + vc_row + ch_tail + 1, vt1)

                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_out_tail = (b * H_Q + hq) * 128 + ch_tail
                    tl.store(Q_ptr + q_out_tail, -z_tail)
                    tl.store(Q_ptr + q_out_tail + 1, s_tail)

                h_na = hk - (N_VAULT + N_ABELIAN)
                offs_nb = tl.arange(0, 32).to(tl.int64)
                mask_nb = offs_nb < 31
                ch_nb = offs_nb * 4

                ax_off = b * stride_ab + (h_na * 31 + offs_nb) * 3
                w0 = tl.load(AXIS_ptr + ax_off + 0, mask=mask_nb, other=0.0).to(tl.float32) * g_val
                w1 = tl.load(AXIS_ptr + ax_off + 1, mask=mask_nb, other=0.0).to(tl.float32) * g_val
                w2 = tl.load(AXIS_ptr + ax_off + 2, mask=mask_nb, other=0.0).to(tl.float32) * g_val

                # Conformal quaternion Cayley Cay_H(w/2)
                qr2 = 0.25 * (w0 * w0 + w1 * w1 + w2 * w2)
                inv_d = 1.0 / (1.0 + qr2)
                u0 = (1.0 - qr2) * inv_d
                u1 = w0 * inv_d
                u2 = w1 * inv_d
                u3 = w2 * inv_d

                g_off = ((b * H_NA + h_na) * 31 + offs_nb) * 4
                gp0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
                gp1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
                gp2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
                gp3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)

                gn0, gn1, gn2, gn3 = _qmul_gqa_inline(u0, u1, u2, u3, gp0, gp1, gp2, gp3)
                inv_n = 1.0 / tl.sqrt(tl.maximum(gn0 * gn0 + gn1 * gn1 + gn2 * gn2 + gn3 * gn3, 1e-16))
                g0 = gn0 * inv_n
                g1 = gn1 * inv_n
                g2 = gn2 * inv_n
                g3 = gn3 * inv_n

                tl.store(GL_ptr + g_off + 0, g0, mask=mask_nb)
                tl.store(GL_ptr + g_off + 1, g1, mask=mask_nb)
                tl.store(GL_ptr + g_off + 2, g2, mask=mask_nb)
                tl.store(GL_ptr + g_off + 3, g3, mask=mask_nb)

                # K inverse sandwich -> scatter directly into k_cache
                k_in_nb = row_qkv + (124 * H_Q + hk * 124) + ch_nb
                nk0 = tl.load(QKV_ptr + k_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nk1 = tl.load(QKV_ptr + k_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nk2 = tl.load(QKV_ptr + k_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nk3 = tl.load(QKV_ptr + k_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                kr0, kr1, kr2, kr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nk0, nk1, nk2, nk3)
                tl.store(KC_ptr + kc_row + ch_nb + 0, kr0, mask=mask_nb)
                tl.store(KC_ptr + kc_row + ch_nb + 1, kr1, mask=mask_nb)
                tl.store(KC_ptr + kc_row + ch_nb + 2, kr2, mask=mask_nb)
                tl.store(KC_ptr + kc_row + ch_nb + 3, kr3, mask=mask_nb)

                # V inverse sandwich -> scatter directly into v_cache
                v_in_nb = row_qkv + (124 * (H_Q + H_KV) + hk * 128) + ch_nb
                nv0 = tl.load(QKV_ptr + v_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nv1 = tl.load(QKV_ptr + v_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nv2 = tl.load(QKV_ptr + v_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nv3 = tl.load(QKV_ptr + v_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                vr0, vr1, vr2, vr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nv0, nv1, nv2, nv3)
                tl.store(VC_ptr + vc_row + ch_nb + 0, vr0, mask=mask_nb)
                tl.store(VC_ptr + vc_row + ch_nb + 1, vr1, mask=mask_nb)
                tl.store(VC_ptr + vc_row + ch_nb + 2, vr2, mask=mask_nb)
                tl.store(VC_ptr + vc_row + ch_nb + 3, vr3, mask=mask_nb)

                # All G query heads reuse g0..g3 in registers
                for g_i in tl.static_range(G):
                    hq = hk * G + g_i
                    q_in_nb = row_qkv + hq * 124 + ch_nb
                    q_out_nb = (b * H_Q + hq) * 128 + ch_nb
                    nq0 = tl.load(QKV_ptr + q_in_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                    nq1 = tl.load(QKV_ptr + q_in_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                    nq2 = tl.load(QKV_ptr + q_in_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                    nq3 = tl.load(QKV_ptr + q_in_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                    qr0, qr1, qr2, qr3 = _qact_gqa_inline(g0, -g1, -g2, -g3, nq0, nq1, nq2, nq3)
                    tl.store(Q_ptr + q_out_nb + 0, qr0 * scale_q, mask=mask_nb)
                    tl.store(Q_ptr + q_out_nb + 1, qr1 * scale_q, mask=mask_nb)
                    tl.store(Q_ptr + q_out_nb + 2, qr2 * scale_q, mask=mask_nb)
                    tl.store(Q_ptr + q_out_nb + 3, qr3 * scale_q, mask=mask_nb)

    @triton.jit
    def _graded_gqa128_decode_out_kernel(
        X_ptr,
        GL_ptr,
        CLK_ptr,
        F_ptr,
        Y_ptr,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        N_VAULT: tl.constexpr,
        N_ABELIAN: tl.constexpr,
    ):
        """Specialized `T = 1` output un-rotation `(B, H_Q, 1, 128) -> (B, 1, H_Q*128)` (zero BLOCK_T waste)."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G
        H_NA: tl.constexpr = H_KV - N_VAULT - N_ABELIAN

        if hk < N_VAULT:
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                off = (b * H_Q + hq) * 128 + p2
                tl.store(Y_ptr + off, tl.load(X_ptr + off).to(tl.float32))
                tl.store(Y_ptr + off + 1, tl.load(X_ptr + off + 1).to(tl.float32))
        elif hk < (N_VAULT + N_ABELIAN):
            offs_p = tl.arange(0, 64).to(tl.int64)
            p2 = 2 * offs_p
            c = tl.load(CLK_ptr + b * H_KV + hk).to(tl.float32)
            freq = tl.load(F_ptr + offs_p).to(tl.float32)
            phi = c * freq
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                off = (b * H_Q + hq) * 128 + p2
                x0 = tl.load(X_ptr + off).to(tl.float32)
                x1 = tl.load(X_ptr + off + 1).to(tl.float32)
                tl.store(Y_ptr + off, x0 * cos_p - x1 * sin_p)
                tl.store(Y_ptr + off + 1, x0 * sin_p + x1 * cos_p)
        else:
            offs_2 = tl.arange(0, 2).to(tl.int64)
            ch_tail = 124 + 2 * offs_2
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                off_t = (b * H_Q + hq) * 128 + ch_tail
                tl.store(Y_ptr + off_t, tl.load(X_ptr + off_t).to(tl.float32))
                tl.store(Y_ptr + off_t + 1, tl.load(X_ptr + off_t + 1).to(tl.float32))

            h_na = hk - (N_VAULT + N_ABELIAN)
            offs_nb = tl.arange(0, 32).to(tl.int64)
            mask_nb = offs_nb < 31
            ch_nb = offs_nb * 4
            g_off = ((b * H_NA + h_na) * 31 + offs_nb) * 4
            g0 = tl.load(GL_ptr + g_off + 0, mask=mask_nb, other=1.0).to(tl.float32)
            g1 = tl.load(GL_ptr + g_off + 1, mask=mask_nb, other=0.0).to(tl.float32)
            g2 = tl.load(GL_ptr + g_off + 2, mask=mask_nb, other=0.0).to(tl.float32)
            g3 = tl.load(GL_ptr + g_off + 3, mask=mask_nb, other=0.0).to(tl.float32)
            for g_i in tl.static_range(G):
                hq = hk * G + g_i
                off_nb = (b * H_Q + hq) * 128 + ch_nb
                nx0 = tl.load(X_ptr + off_nb + 0, mask=mask_nb, other=0.0).to(tl.float32)
                nx1 = tl.load(X_ptr + off_nb + 1, mask=mask_nb, other=0.0).to(tl.float32)
                nx2 = tl.load(X_ptr + off_nb + 2, mask=mask_nb, other=0.0).to(tl.float32)
                nx3 = tl.load(X_ptr + off_nb + 3, mask=mask_nb, other=0.0).to(tl.float32)
                ny0, ny1, ny2, ny3 = _qact_gqa_inline(g0, g1, g2, g3, nx0, nx1, nx2, nx3)
                tl.store(Y_ptr + off_nb + 0, ny0, mask=mask_nb)
                tl.store(Y_ptr + off_nb + 1, ny1, mask=mask_nb)
                tl.store(Y_ptr + off_nb + 2, ny2, mask=mask_nb)
                tl.store(Y_ptr + off_nb + 3, ny3, mask=mask_nb)

    @triton.jit
    def _standard_gqa128_rope_decode_step_kernel(
        QKV_ptr,
        F_ptr,
        POS_ptr,
        Q_ptr,
        KC_ptr,
        VC_ptr,
        stride_qb,
        stride_kcb,
        stride_kch,
        stride_kct,
        stride_vcb,
        stride_vch,
        stride_vct,
        H_KV: tl.constexpr,
        G: tl.constexpr,
    ):
        """Symmetric fused `T = 1` RoPE + direct KV-cache scatter kernel for `StandardGQARoPEAttention128`."""
        pid_bhk = tl.program_id(0).to(tl.int64)
        b = pid_bhk // H_KV
        hk = pid_bhk % H_KV
        H_Q: tl.constexpr = H_KV * G

        pos = tl.load(POS_ptr).to(tl.int64)
        offs_p = tl.arange(0, 64).to(tl.int64)
        p2 = 2 * offs_p
        freq = tl.load(F_ptr + offs_p).to(tl.float32)
        ang = pos.to(tl.float32) * freq
        cos_p = tl.cos(ang)
        sin_p = tl.sin(ang)

        row_qkv = b * stride_qb
        kc_row = b * stride_kcb + hk * stride_kch + pos * stride_kct
        vc_row = b * stride_vcb + hk * stride_vch + pos * stride_vct

        k_in = row_qkv + (H_Q + hk) * 128 + p2
        k0 = tl.load(QKV_ptr + k_in).to(tl.float32)
        k1 = tl.load(QKV_ptr + k_in + 1).to(tl.float32)
        tl.store(KC_ptr + kc_row + p2, k0 * cos_p - k1 * sin_p)
        tl.store(KC_ptr + kc_row + p2 + 1, k0 * sin_p + k1 * cos_p)

        v_in = row_qkv + (H_Q + H_KV + hk) * 128 + p2
        tl.store(VC_ptr + vc_row + p2, tl.load(QKV_ptr + v_in).to(tl.float32))
        tl.store(VC_ptr + vc_row + p2 + 1, tl.load(QKV_ptr + v_in + 1).to(tl.float32))

        for g_i in tl.static_range(G):
            hq = hk * G + g_i
            q_in = row_qkv + hq * 128 + p2
            q_out = (b * H_Q + hq) * 128 + p2
            q0 = tl.load(QKV_ptr + q_in).to(tl.float32)
            q1 = tl.load(QKV_ptr + q_in + 1).to(tl.float32)
            tl.store(Q_ptr + q_out, q0 * cos_p - q1 * sin_p)
            tl.store(Q_ptr + q_out + 1, q0 * sin_p + q1 * cos_p)


# ---------------------------------------------------------------------------
# 2. Torch Custom Ops + Exact Pure-PyTorch CPU/Reference Fallbacks
# ---------------------------------------------------------------------------


def _dekker_pair_f32(lam: torch.Tensor, clock: torch.Tensor, split_bf16: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    z_full = (lam.view(1, -1, 1) * clock.float()) * Z_SCALE_128
    if split_bf16:
        z_hi = z_full.to(torch.bfloat16).float()
        z_lo = (z_full - z_hi).to(torch.bfloat16).float()
    else:
        z_hi = z_full
        z_lo = torch.zeros_like(z_full)
    return z_hi, z_lo


@torch.library.custom_op("gauge_gqa128::qkv_fwd", mutates_args=())
def _graded_gqa128_qkv_fwd_op(
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lam_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
    split_bf16: bool,
    vault_dekker: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_compact.shape
    H_kv = n_kv_heads
    H_q = H_kv * n_rep
    dt = qkv_compact.dtype
    dev = qkv_compact.device

    if HAS_TRITON and qkv_compact.is_cuda:
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        lam_c = lam_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        q_out = torch.empty((B, H_q, T, 128), device=dev, dtype=dt)
        k_out = torch.empty((B, H_kv, T, 128), device=dev, dtype=dt)
        v_out = torch.empty((B, H_kv, T, 128), device=dev, dtype=dt)
        BLOCK_T = 32
        grid = (B * H_kv, triton.cdiv(T, BLOCK_T))
        _graded_gqa128_qkv_fwd_kernel[grid](
            qkv_c,
            gl_c,
            c_c,
            lam_c,
            f_c,
            q_out,
            k_out,
            v_out,
            qkv_c.stride(0),
            qkv_c.stride(1),
            T=T,
            H_KV=H_kv,
            G=n_rep,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            scale_q=Q_SCALE_124_TO_128,
            s_bf16=S_BF16_128,
            z_scale=Z_SCALE_128,
            SPLIT_BF16=split_bf16,
            VAULT_DEKKER=vault_dekker,
            BLOCK_T=BLOCK_T,
        )
        return q_out, k_out, v_out

    # Exact PyTorch CPU / non-Triton reference
    q_raw = qkv_compact[:, :, : 124 * H_q].float().view(B, T, H_q, 124).transpose(1, 2)
    k_raw = qkv_compact[:, :, 124 * H_q : 124 * (H_q + H_kv)].float().view(B, T, H_kv, 124).transpose(1, 2)
    v_raw = qkv_compact[:, :, 124 * (H_q + H_kv) :].float().view(B, T, H_kv, 128).transpose(1, 2)

    q_out = torch.zeros((B, H_q, T, 128), device=dev, dtype=torch.float32)
    k_out = torch.zeros((B, H_kv, T, 128), device=dev, dtype=torch.float32)
    v_out = torch.zeros((B, H_kv, T, 128), device=dev, dtype=torch.float32)

    z_hi, z_lo = _dekker_pair_f32(lam_f32.float(), clock_f32.float(), split_bf16)
    s_t = torch.full_like(z_hi, S_BF16_128)
    dek_q_kv = torch.stack([-z_hi, s_t, -z_lo, s_t], dim=-1)  # (B, H_kv, T, 4)
    dek_k_kv = torch.stack([s_t, z_hi, s_t, z_lo], dim=-1)

    # Role 1: Vault
    if n_vault > 0:
        sv_k = slice(0, n_vault)
        sv_q = slice(0, n_vault * n_rep)
        q_out[:, sv_q, :, :124] = q_raw[:, sv_q] * Q_SCALE_124_TO_128
        k_out[:, sv_k, :, :124] = k_raw[:, sv_k]
        v_out[:, sv_k, :, :] = v_raw[:, sv_k]
        if vault_dekker:
            q_out[:, sv_q, :, 124:128] = dek_q_kv[:, sv_k].repeat_interleave(n_rep, dim=1)
            k_out[:, sv_k, :, 124:128] = dek_k_kv[:, sv_k]

    # Role 2: Abelian SO(2)
    if n_abelian > 0:
        sa_k = slice(n_vault, n_vault + n_abelian)
        sa_q = slice(n_vault * n_rep, (n_vault + n_abelian) * n_rep)
        phi = clock_f32[:, sa_k].float().unsqueeze(-1) * inv_freq_f32.float().view(1, 1, 1, 64)
        c_p = torch.cos(phi)
        s_p = torch.sin(phi)
        c_qk = c_p[..., :62]
        s_qk = s_p[..., :62]
        k0, k1 = k_raw[:, sa_k, :, 0::2], k_raw[:, sa_k, :, 1::2]
        k_out[:, sa_k, :, 0:124:2] = k0 * c_qk - k1 * s_qk
        k_out[:, sa_k, :, 1:124:2] = k0 * s_qk + k1 * c_qk
        k_out[:, sa_k, :, 124:128] = dek_k_kv[:, sa_k]

        v0, v1 = v_raw[:, sa_k, :, 0::2], v_raw[:, sa_k, :, 1::2]
        v_out[:, sa_k, :, 0::2] = v0 * c_p + v1 * s_p
        v_out[:, sa_k, :, 1::2] = -v0 * s_p + v1 * c_p

        c_q = c_qk.repeat_interleave(n_rep, dim=1)
        s_q = s_qk.repeat_interleave(n_rep, dim=1)
        q0, q1 = q_raw[:, sa_q, :, 0::2], q_raw[:, sa_q, :, 1::2]
        q_out[:, sa_q, :, 0:124:2] = (q0 * c_q - q1 * s_q) * Q_SCALE_124_TO_128
        q_out[:, sa_q, :, 1:124:2] = (q0 * s_q + q1 * c_q) * Q_SCALE_124_TO_128
        q_out[:, sa_q, :, 124:128] = dek_q_kv[:, sa_k].repeat_interleave(n_rep, dim=1)

    # Role 3: Pure 31-Block SO(3)+1
    h_na = H_kv - n_vault - n_abelian
    if h_na > 0:
        sn_k = slice(n_vault + n_abelian, H_kv)
        sn_q = slice((n_vault + n_abelian) * n_rep, H_q)
        gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)  # (B, H_na, T, 31, 4)
        gl_inv = quat_conj(gl_t)

        k_nb = k_raw[:, sn_k].reshape(B, h_na, T, 31, 4)
        k_out[:, sn_k, :, :124] = quat_act_so3(gl_inv, k_nb).reshape(B, h_na, T, 124)
        k_out[:, sn_k, :, 124:128] = dek_k_kv[:, sn_k]

        v_nb = v_raw[:, sn_k, :, :124].reshape(B, h_na, T, 31, 4)
        v_out[:, sn_k, :, :124] = quat_act_so3(gl_inv, v_nb).reshape(B, h_na, T, 124)
        v_out[:, sn_k, :, 124:128] = v_raw[:, sn_k, :, 124:128]

        gl_inv_q = gl_inv.repeat_interleave(n_rep, dim=1)
        q_nb = q_raw[:, sn_q].reshape(B, h_na * n_rep, T, 31, 4)
        q_out[:, sn_q, :, :124] = quat_act_so3(gl_inv_q, q_nb).reshape(B, h_na * n_rep, T, 124) * Q_SCALE_124_TO_128
        q_out[:, sn_q, :, 124:128] = dek_q_kv[:, sn_k].repeat_interleave(n_rep, dim=1)

    return q_out.to(dt).contiguous(), k_out.to(dt).contiguous(), v_out.to(dt).contiguous()


@_graded_gqa128_qkv_fwd_op.register_fake
def _(
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lam_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
    split_bf16: bool,
    vault_dekker: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_compact.shape
    return (
        qkv_compact.new_empty((B, n_kv_heads * n_rep, T, 128)),
        qkv_compact.new_empty((B, n_kv_heads, T, 128)),
        qkv_compact.new_empty((B, n_kv_heads, T, 128)),
    )


@torch.library.custom_op("gauge_gqa128::qkv_bwd", mutates_args=())
def _graded_gqa128_qkv_bwd_op(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lam_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
    vault_dekker: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D_qkv = qkv_compact.shape
    H_kv = n_kv_heads
    H_q = H_kv * n_rep
    dt = qkv_compact.dtype
    dev = qkv_compact.device

    if HAS_TRITON and qkv_compact.is_cuda:
        dq_c = dq.contiguous()
        dk_c = dk.contiguous()
        dv_c = dv.contiguous()
        qkv_c = qkv_compact.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        lam_c = lam_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()

        dqkv = torch.empty_like(qkv_c)
        dgl = torch.empty_like(gl_c)
        dc = torch.empty_like(c_c)
        dlam = torch.zeros_like(lam_c)
        BLOCK_T = 32
        grid = (B * H_kv, triton.cdiv(T, BLOCK_T))
        _graded_gqa128_qkv_bwd_kernel[grid](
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
            qkv_c.stride(0),
            qkv_c.stride(1),
            dqkv.stride(0),
            dqkv.stride(1),
            T=T,
            H_KV=H_kv,
            G=n_rep,
            N_VAULT=n_vault,
            N_ABELIAN=n_abelian,
            scale_q=Q_SCALE_124_TO_128,
            z_scale=Z_SCALE_128,
            VAULT_DEKKER=vault_dekker,
            BLOCK_T=BLOCK_T,
        )
        return dqkv, dgl, dc, dlam

    # Exact PyTorch CPU fallback
    q_raw = qkv_compact[:, :, : 124 * H_q].float().view(B, T, H_q, 124).transpose(1, 2)
    k_raw = qkv_compact[:, :, 124 * H_q : 124 * (H_q + H_kv)].float().view(B, T, H_kv, 124).transpose(1, 2)
    v_raw = qkv_compact[:, :, 124 * (H_q + H_kv) :].float().view(B, T, H_kv, 128).transpose(1, 2)

    dq_f = dq.float()
    dk_f = dk.float()
    dv_f = dv.float()
    dq_raw = torch.zeros_like(q_raw)
    dk_raw = torch.zeros_like(k_raw)
    dv_raw = torch.zeros_like(v_raw)
    dgl = torch.zeros_like(g_l_na, dtype=torch.float32)
    dc = torch.zeros_like(clock_f32, dtype=torch.float32)
    dlam = torch.zeros_like(lam_f32, dtype=torch.float32)

    dq_hi_sum = dq_f[:, :, :, 124].view(B, H_kv, n_rep, T).sum(dim=2)  # (B, H_kv, T)
    dz_all = dk_f[:, :, :, 125] - dq_hi_sum

    if n_vault > 0:
        sv_k = slice(0, n_vault)
        sv_q = slice(0, n_vault * n_rep)
        dq_raw[:, sv_q] = dq_f[:, sv_q, :, :124] * Q_SCALE_124_TO_128
        dk_raw[:, sv_k] = dk_f[:, sv_k, :, :124]
        dv_raw[:, sv_k] = dv_f[:, sv_k]
        if vault_dekker:
            dc[:, sv_k] = dz_all[:, sv_k] * (lam_f32[sv_k].float().view(1, -1, 1) * Z_SCALE_128)
            dlam[sv_k] = (dz_all[:, sv_k] * clock_f32[:, sv_k].float() * Z_SCALE_128).sum(dim=(0, 2))

    if n_abelian > 0:
        sa_k = slice(n_vault, n_vault + n_abelian)
        sa_q = slice(n_vault * n_rep, (n_vault + n_abelian) * n_rep)
        freq = inv_freq_f32.float()
        phi = clock_f32[:, sa_k].float().unsqueeze(-1) * freq.view(1, 1, 1, 64)
        c_p = torch.cos(phi)
        s_p = torch.sin(phi)
        c_qk = c_p[..., :62]
        s_qk = s_p[..., :62]

        k0, k1 = k_raw[:, sa_k, :, 0::2], k_raw[:, sa_k, :, 1::2]
        ky0, ky1 = k0 * c_qk - k1 * s_qk, k0 * s_qk + k1 * c_qk
        dky0, dky1 = dk_f[:, sa_k, :, 0:124:2], dk_f[:, sa_k, :, 1:124:2]
        dk_raw[:, sa_k, :, 0::2] = dky0 * c_qk + dky1 * s_qk
        dk_raw[:, sa_k, :, 1::2] = -dky0 * s_qk + dky1 * c_qk

        v0, v1 = v_raw[:, sa_k, :, 0::2], v_raw[:, sa_k, :, 1::2]
        vy0, vy1 = v0 * c_p + v1 * s_p, -v0 * s_p + v1 * c_p
        dvy0, dvy1 = dv_f[:, sa_k, :, 0::2], dv_f[:, sa_k, :, 1::2]
        dv_raw[:, sa_k, :, 0::2] = dvy0 * c_p - dvy1 * s_p
        dv_raw[:, sa_k, :, 1::2] = dvy0 * s_p + dvy1 * c_p

        c_q = c_qk.repeat_interleave(n_rep, dim=1)
        s_q = s_qk.repeat_interleave(n_rep, dim=1)
        q0, q1 = q_raw[:, sa_q, :, 0::2], q_raw[:, sa_q, :, 1::2]
        qy0 = (q0 * c_q - q1 * s_q) * Q_SCALE_124_TO_128
        qy1 = (q0 * s_q + q1 * c_q) * Q_SCALE_124_TO_128
        dqy0, dqy1 = dq_f[:, sa_q, :, 0:124:2], dq_f[:, sa_q, :, 1:124:2]
        dq_raw[:, sa_q, :, 0::2] = (dqy0 * c_q + dqy1 * s_q) * Q_SCALE_124_TO_128
        dq_raw[:, sa_q, :, 1::2] = (-dqy0 * s_q + dqy1 * c_q) * Q_SCALE_124_TO_128

        dphi_k = ((dky1 * ky0 - dky0 * ky1) * freq[:62].view(1, 1, 1, 62)).sum(dim=-1)
        dphi_v = (-(dvy1 * vy0 - dvy0 * vy1) * freq.view(1, 1, 1, 64)).sum(dim=-1)
        dphi_q = (
            ((dqy1 * qy0 - dqy0 * qy1) * freq[:62].view(1, 1, 1, 62))
            .sum(dim=-1)
            .view(B, n_abelian, n_rep, T)
            .sum(dim=2)
        )
        dc[:, sa_k] = dphi_k + dphi_v + dphi_q + dz_all[:, sa_k] * (lam_f32[sa_k].float().view(1, -1, 1) * Z_SCALE_128)
        dlam[sa_k] = (dz_all[:, sa_k] * clock_f32[:, sa_k].float() * Z_SCALE_128).sum(dim=(0, 2))

    h_na = H_kv - n_vault - n_abelian
    if h_na > 0:
        sn_k = slice(n_vault + n_abelian, H_kv)
        sn_q = slice((n_vault + n_abelian) * n_rep, H_q)
        dc[:, sn_k] = dz_all[:, sn_k] * (lam_f32[sn_k].float().view(1, -1, 1) * Z_SCALE_128)
        dlam[sn_k] = (dz_all[:, sn_k] * clock_f32[:, sn_k].float() * Z_SCALE_128).sum(dim=(0, 2))
        dv_raw[:, sn_k, :, 124:128] = dv_f[:, sn_k, :, 124:128]

        gl_t = g_l_na.float().permute(0, 1, 3, 2, 4)  # (B, h_na, T, 31, 4)
        h_inv = quat_conj(gl_t)

        def _inv_bwd(h_q: torch.Tensor, x: torch.Tensor, dy: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            dx = quat_act_so3(quat_conj(h_q), dy)
            y = quat_act_so3(h_q, x)
            dh = quat_mul(quat_mul(dy, quat_conj(y)) + quat_mul(quat_conj(dy), y), h_q)
            return dx, quat_conj(dh)

        k_nb = k_raw[:, sn_k].reshape(B, h_na, T, 31, 4)
        dky_nb = dk_f[:, sn_k, :, :124].reshape(B, h_na, T, 31, 4)
        dk_nb, dgl_k = _inv_bwd(h_inv, k_nb, dky_nb)
        dk_raw[:, sn_k] = dk_nb.reshape(B, h_na, T, 124)

        v_nb = v_raw[:, sn_k, :, :124].reshape(B, h_na, T, 31, 4)
        dvy_nb = dv_f[:, sn_k, :, :124].reshape(B, h_na, T, 31, 4)
        dv_nb, dgl_v = _inv_bwd(h_inv, v_nb, dvy_nb)
        dv_raw[:, sn_k, :, :124] = dv_nb.reshape(B, h_na, T, 124)

        h_inv_q = h_inv.repeat_interleave(n_rep, dim=1)
        q_nb = q_raw[:, sn_q].reshape(B, h_na * n_rep, T, 31, 4)
        dqy_nb = dq_f[:, sn_q, :, :124].reshape(B, h_na * n_rep, T, 31, 4) * Q_SCALE_124_TO_128
        dq_nb, dgl_q_all = _inv_bwd(h_inv_q, q_nb, dqy_nb)
        dq_raw[:, sn_q] = dq_nb.reshape(B, h_na * n_rep, T, 124)
        dgl_q = dgl_q_all.view(B, h_na, n_rep, T, 31, 4).sum(dim=2)

        dgl = (dgl_k + dgl_v + dgl_q).permute(0, 1, 3, 2, 4).contiguous()

    dqkv_out = torch.cat(
        [
            dq_raw.transpose(1, 2).reshape(B, T, 124 * H_q),
            dk_raw.transpose(1, 2).reshape(B, T, 124 * H_kv),
            dv_raw.transpose(1, 2).reshape(B, T, 128 * H_kv),
        ],
        dim=-1,
    )
    return dqkv_out.to(dt).contiguous(), dgl.contiguous(), dc.contiguous(), dlam.contiguous()


@_graded_gqa128_qkv_bwd_op.register_fake
def _(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv_compact: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    lam_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
    vault_dekker: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv_compact, memory_format=torch.contiguous_format),
        torch.empty_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(lam_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _graded_gqa128_qkv_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    (
        qkv_compact, g_l_na, clock_f32, lam_f32, inv_freq_f32,
        n_kv_heads, n_rep, n_vault, n_abelian, split_bf16, vault_dekker,
    ) = inputs
    ctx.save_for_backward(qkv_compact, g_l_na, clock_f32, lam_f32, inv_freq_f32)
    ctx.n_kv_heads = n_kv_heads
    ctx.n_rep = n_rep
    ctx.n_vault = n_vault
    ctx.n_abelian = n_abelian
    ctx.vault_dekker = vault_dekker


def _graded_gqa128_qkv_bwd(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
    qkv_compact, g_l_na, clock_f32, lam_f32, inv_freq_f32 = ctx.saved_tensors
    dqkv, dgl, dc, dlam = _graded_gqa128_qkv_bwd_op(
        dq, dk, dv, qkv_compact, g_l_na, clock_f32, lam_f32, inv_freq_f32,
        ctx.n_kv_heads, ctx.n_rep, ctx.n_vault, ctx.n_abelian, ctx.vault_dekker,
    )
    return dqkv, dgl, dc, dlam, None, None, None, None, None, None, None


_graded_gqa128_qkv_fwd_op.register_autograd(_graded_gqa128_qkv_bwd, setup_context=_graded_gqa128_qkv_setup)


@torch.library.custom_op("gauge_gqa128::out_fwd", mutates_args=())
def _graded_gqa128_out_fwd_op(
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
) -> torch.Tensor:
    B, H_q, T, _ = x_bhtd.shape
    H_kv = n_kv_heads
    dt = x_bhtd.dtype
    dev = x_bhtd.device

    if HAS_TRITON and x_bhtd.is_cuda:
        x_c = x_bhtd.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        y_out = torch.empty((B, T, H_q * 128), device=dev, dtype=dt)
        BLOCK_T = 32
        grid = (B * H_kv, triton.cdiv(T, BLOCK_T))
        _graded_gqa128_out_fwd_kernel[grid](
            x_c, gl_c, c_c, f_c, y_out,
            T=T, H_KV=H_kv, G=n_rep, N_VAULT=n_vault, N_ABELIAN=n_abelian, BLOCK_T=BLOCK_T,
        )
        return y_out

    xf = x_bhtd.float()
    yf = torch.empty_like(xf)
    if n_vault > 0:
        sv_q = slice(0, n_vault * n_rep)
        yf[:, sv_q] = xf[:, sv_q]
    if n_abelian > 0:
        sa_k = slice(n_vault, n_vault + n_abelian)
        sa_q = slice(n_vault * n_rep, (n_vault + n_abelian) * n_rep)
        phi = clock_f32[:, sa_k].float().unsqueeze(-1) * inv_freq_f32.float().view(1, 1, 1, 64)
        c_q = torch.cos(phi).repeat_interleave(n_rep, dim=1)
        s_q = torch.sin(phi).repeat_interleave(n_rep, dim=1)
        x0, x1 = xf[:, sa_q, :, 0::2], xf[:, sa_q, :, 1::2]
        yf[:, sa_q, :, 0::2] = x0 * c_q - x1 * s_q
        yf[:, sa_q, :, 1::2] = x0 * s_q + x1 * c_q
    h_na = H_kv - n_vault - n_abelian
    if h_na > 0:
        sn_q = slice((n_vault + n_abelian) * n_rep, H_q)
        gl_q = g_l_na.float().permute(0, 1, 3, 2, 4).repeat_interleave(n_rep, dim=1)
        x_nb = xf[:, sn_q, :, :124].reshape(B, h_na * n_rep, T, 31, 4)
        yf[:, sn_q, :, :124] = quat_act_so3(gl_q, x_nb).reshape(B, h_na * n_rep, T, 124)
        yf[:, sn_q, :, 124:128] = xf[:, sn_q, :, 124:128]
    return yf.transpose(1, 2).reshape(B, T, H_q * 128).to(dt).contiguous()


@_graded_gqa128_out_fwd_op.register_fake
def _(
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
) -> torch.Tensor:
    B, H_q, T, _ = x_bhtd.shape
    return x_bhtd.new_empty((B, T, H_q * 128))


@torch.library.custom_op("gauge_gqa128::out_bwd", mutates_args=())
def _graded_gqa128_out_bwd_op(
    dy_btd: torch.Tensor,
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H_q, T, _ = x_bhtd.shape
    H_kv = n_kv_heads
    dt = x_bhtd.dtype

    if HAS_TRITON and x_bhtd.is_cuda:
        dy_c = dy_btd.contiguous()
        x_c = x_bhtd.contiguous()
        gl_c = g_l_na.float().contiguous()
        c_c = clock_f32.float().contiguous()
        f_c = inv_freq_f32.float().contiguous()
        dx = torch.empty_like(x_c)
        dgl = torch.empty_like(gl_c)
        dc = torch.empty_like(c_c)
        BLOCK_T = 32
        grid = (B * H_kv, triton.cdiv(T, BLOCK_T))
        _graded_gqa128_out_bwd_kernel[grid](
            dy_c, x_c, gl_c, c_c, f_c, dx, dgl, dc,
            T=T, H_KV=H_kv, G=n_rep, N_VAULT=n_vault, N_ABELIAN=n_abelian, BLOCK_T=BLOCK_T,
        )
        return dx, dgl, dc

    xf = x_bhtd.float()
    dy = dy_btd.float().view(B, T, H_q, 128).transpose(1, 2)
    dx = torch.empty_like(xf)
    dgl = torch.zeros_like(g_l_na, dtype=torch.float32)
    dc = torch.zeros_like(clock_f32, dtype=torch.float32)

    if n_vault > 0:
        sv_q = slice(0, n_vault * n_rep)
        dx[:, sv_q] = dy[:, sv_q]
    if n_abelian > 0:
        sa_k = slice(n_vault, n_vault + n_abelian)
        sa_q = slice(n_vault * n_rep, (n_vault + n_abelian) * n_rep)
        freq = inv_freq_f32.float()
        phi = clock_f32[:, sa_k].float().unsqueeze(-1) * freq.view(1, 1, 1, 64)
        c_q = torch.cos(phi).repeat_interleave(n_rep, dim=1)
        s_q = torch.sin(phi).repeat_interleave(n_rep, dim=1)
        x0, x1 = xf[:, sa_q, :, 0::2], xf[:, sa_q, :, 1::2]
        dy0, dy1 = dy[:, sa_q, :, 0::2], dy[:, sa_q, :, 1::2]
        y0, y1 = x0 * c_q - x1 * s_q, x0 * s_q + x1 * c_q
        dx[:, sa_q, :, 0::2] = dy0 * c_q + dy1 * s_q
        dx[:, sa_q, :, 1::2] = -dy0 * s_q + dy1 * c_q
        dc[:, sa_k] = (
            ((dy1 * y0 - dy0 * y1) * freq.view(1, 1, 1, 64))
            .sum(dim=-1)
            .view(B, n_abelian, n_rep, T)
            .sum(dim=2)
        )
    h_na = H_kv - n_vault - n_abelian
    if h_na > 0:
        sn_q = slice((n_vault + n_abelian) * n_rep, H_q)
        dx[:, sn_q, :, 124:128] = dy[:, sn_q, :, 124:128]
        gl_q = g_l_na.float().permute(0, 1, 3, 2, 4).repeat_interleave(n_rep, dim=1)
        x_nb = xf[:, sn_q, :, :124].reshape(B, h_na * n_rep, T, 31, 4)
        dy_nb = dy[:, sn_q, :, :124].reshape(B, h_na * n_rep, T, 31, 4)
        dx[:, sn_q, :, :124] = quat_act_so3(quat_conj(gl_q), dy_nb).reshape(B, h_na * n_rep, T, 124)
        y_nb = quat_act_so3(gl_q, x_nb)
        dgl_q = quat_mul(quat_mul(dy_nb, quat_conj(y_nb)) + quat_mul(quat_conj(dy_nb), y_nb), gl_q)
        dgl = dgl_q.view(B, h_na, n_rep, T, 31, 4).sum(dim=2).permute(0, 1, 3, 2, 4).contiguous()

    return dx.to(dt).contiguous(), dgl.contiguous(), dc.contiguous()


@_graded_gqa128_out_bwd_op.register_fake
def _(
    dy_btd: torch.Tensor,
    x_bhtd: torch.Tensor,
    g_l_na: torch.Tensor,
    clock_f32: torch.Tensor,
    inv_freq_f32: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    n_vault: int,
    n_abelian: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x_bhtd, memory_format=torch.contiguous_format),
        torch.empty_like(g_l_na, dtype=torch.float32, memory_format=torch.contiguous_format),
        torch.empty_like(clock_f32, dtype=torch.float32, memory_format=torch.contiguous_format),
    )


def _graded_gqa128_out_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    x_bhtd, g_l_na, clock_f32, inv_freq_f32, n_kv_heads, n_rep, n_vault, n_abelian = inputs
    ctx.save_for_backward(x_bhtd, g_l_na, clock_f32, inv_freq_f32)
    ctx.n_kv_heads = n_kv_heads
    ctx.n_rep = n_rep
    ctx.n_vault = n_vault
    ctx.n_abelian = n_abelian


def _graded_gqa128_out_bwd(ctx: Any, dy_btd: torch.Tensor):
    x_bhtd, g_l_na, clock_f32, inv_freq_f32 = ctx.saved_tensors
    dx, dgl, dc = _graded_gqa128_out_bwd_op(
        dy_btd, x_bhtd, g_l_na, clock_f32, inv_freq_f32,
        ctx.n_kv_heads, ctx.n_rep, ctx.n_vault, ctx.n_abelian,
    )
    return dx, dgl, dc, None, None, None, None, None


_graded_gqa128_out_fwd_op.register_autograd(_graded_gqa128_out_bwd, setup_context=_graded_gqa128_out_setup)


# ---------------------------------------------------------------------------
# 3. 1.25B GQA Attention, Hybrid FP8+BF16 KV Helper, & Full Transformer
# ---------------------------------------------------------------------------


def quantize_hybrid_fp8_bf16_kv_128(k_128: torch.Tensor, v_128: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate hybrid `124 FP8 E4M3FN + 4 BF16` K quantization (and `128 FP8` V) with per-head-token scale."""
    assert k_128.shape[-1] == 128 and v_128.shape[-1] == 128
    fp8_max = 448.0

    def _qdq_fp8(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        amax = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / fp8_max
        q = (tf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return (q.float() * scale).to(t.dtype)

    k_out = torch.cat([_qdq_fp8(k_128[..., :124]), k_128[..., 124:128].to(torch.bfloat16).to(k_128.dtype)], dim=-1)
    v_out = _qdq_fp8(v_128)
    return k_out, v_out


def quantize_naive_all_fp8_kv_128(k_128: torch.Tensor, v_128: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Naive all-128-channel FP8 E4M3FN KV quantization (corrupts high-dynamic-range Dekker channels at 64k)."""
    fp8_max = 448.0

    def _qdq_fp8(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        amax = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / fp8_max
        q = (tf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return (q.float() * scale).to(t.dtype)

    return _qdq_fp8(k_128), _qdq_fp8(v_128)


class GradedGaugeGQAAttention128(nn.Module):
    """Drop-in `d_head = 128` GQA Role-Split Pure `SO(3)⊕1` + Paper-1 `SO(2)` + Vault Attention."""

    def __init__(
        self,
        d_model: int = 2048,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        n_vault: int = 1,
        n_abelian: int = 2,
        d_gate_ema: int = 32,
        rope_base: float = 500_000.0,
        split_bf16: bool = True,
        vault_lambda: float = 5e-4,
    ) -> None:
        super().__init__()
        assert d_model == n_heads * 128
        assert n_heads % n_kv_heads == 0
        assert 0 <= n_vault and 0 <= n_abelian and (n_vault + n_abelian) < n_kv_heads
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = 128
        self.n_vault = n_vault
        self.n_abelian = n_abelian
        self.n_graded = n_kv_heads - n_vault - n_abelian
        self.n_active = n_kv_heads - n_vault
        self.d_gate = d_gate_ema
        self.split_bf16 = bool(split_bf16)
        self.vault_lambda = float(vault_lambda)
        self.max_gamma = 0.95
        self.use_fused_decode_triton = True
        self._fused_in_proj_w: Optional[torch.Tensor] = None

        # Compact fused QKV: 124*H_q + 124*H_kv + 128*H_kv (zero dead weights!)
        self.qkv_compact = nn.Linear(d_model, 124 * n_heads + 252 * n_kv_heads, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Role-3 zero-base su(2) generator projection: n_graded x 31 x 3
        self.axis_proj = nn.Linear(d_model, self.n_graded * N_NA_BLOCKS_128 * 3, bias=False)
        nn.init.normal_(self.axis_proj.weight, mean=0.0, std=0.12 / math.sqrt(d_model))

        # Per-KV-group EMA novelty semantic clock
        self.u_proj = nn.Linear(d_model, self.n_active * d_gate_ema, bias=False)
        self.gamma_logit = nn.Parameter(torch.linspace(0.0, 2.2, self.n_active))
        self.alpha = nn.Parameter(torch.full((self.n_active,), 1.0))
        self.eps_logit = nn.Parameter(torch.linspace(-1.5, 1.0, self.n_active))

        # Helical decay rates per active KV group (softplus -> ~1e-3..3e-2)
        init_lams = torch.logspace(-3.0, -1.6, self.n_active)
        init_eta = torch.log(torch.expm1(init_lams))
        self.eta = nn.Parameter(init_eta)

        # 64 RoPE inverse frequencies (0..61 for Q/K, 0..63 for V/Out)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        orig_inv = self.inv_freq
        ret = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype in (torch.bfloat16, torch.float16):
            self.inv_freq = orig_inv.to(device=self.inv_freq.device, dtype=torch.float32)
        for name in ("gamma_logit", "alpha", "eps_logit", "eta"):
            p = getattr(self, name)
            if p.dtype in (torch.bfloat16, torch.float16):
                p.data = p.data.float()
                if p.grad is not None:
                    p.grad.data = p.grad.data.float()
        return ret

    def _compute_clocks_and_lams(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        dev = x.device
        u_raw = self.u_proj(x).view(B, T, self.n_active, self.d_gate).transpose(1, 2)  # (B, H_act, T, D_g)
        u_norm = F.normalize(u_raw.float(), dim=-1, eps=1e-6)
        gammas = self.max_gamma * torch.sigmoid(self.gamma_logit.float())
        use_tc = x.is_cuda and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled())
        s_prev, last_ema = chunked_ema_prev_scan_124m(u_norm, gammas, chunk_size=128, use_bf16_tc=use_tc)
        s_norm = s_prev / torch.sqrt((s_prev * s_prev).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_norm * s_norm).sum(dim=-1)).clamp(0.0, 2.0)

        kappa = F.softplus(self.alpha.float()).view(1, self.n_active, 1)
        eps = torch.sigmoid(self.eps_logit.float()).view(1, self.n_active, 1)
        g_act = eps + (1.0 - eps) * torch.tanh(kappa * novelty)  # (B, H_act, T)
        c_act = torch.cumsum(g_act, dim=-1)

        if self.n_vault > 0:
            if self.vault_lambda > 0.0:
                c_v = torch.arange(1, T + 1, device=dev, dtype=torch.float32).view(1, 1, T).expand(B, self.n_vault, T)
            else:
                c_v = torch.zeros((B, self.n_vault, T), device=dev, dtype=torch.float32)
            clock = torch.cat([c_v, c_act], dim=1)
            lam_v = torch.full((self.n_vault,), self.vault_lambda, device=dev, dtype=torch.float32)
            lam = torch.cat([lam_v, F.softplus(self.eta.float())], dim=0)
        else:
            clock = c_act
            lam = F.softplus(self.eta.float())
        return clock, lam, g_act, last_ema

    def forward(
        self, x: torch.Tensor, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        B, T, _ = x.shape
        qkv_compact = self.qkv_compact(x)
        clock, lam, g_act, _ = self._compute_clocks_and_lams(x)

        g_na = g_act[:, self.n_abelian :, :]  # (B, H_na, T)
        omega_raw = self.axis_proj(x).float().view(B, T, self.n_graded, N_NA_BLOCKS_128, 3).permute(0, 2, 3, 1, 4)
        omega = omega_raw * g_na.unsqueeze(2).unsqueeze(-1)  # (B, H_na, 31, T, 3)
        g_l = fast_cayley_quat_scan(omega)  # (B, H_na, 31, T, 4)

        q, k, v = _graded_gqa128_qkv_fwd_op(
            qkv_compact,
            g_l,
            clock,
            lam,
            self.inv_freq,
            self.n_kv_heads,
            self.n_rep,
            self.n_vault,
            self.n_abelian,
            self.split_bf16,
            self.vault_lambda > 0.0,
        )
        attn_out = _safe_gqa_sdpa(q, k, v, is_causal=True, attn_mask=None)
        y = _graded_gqa128_out_fwd_op(
            attn_out, g_l, clock, self.inv_freq, self.n_kv_heads, self.n_rep, self.n_vault, self.n_abelian
        )
        out = self.o_proj(y)
        diag = None
        if return_diagnostics:
            diag = {
                "clock": clock.detach(),
                "lam": lam.detach(),
                "omega": omega.detach(),
                "g_l": g_l.detach(),
                "q": q.detach(),
                "k": k.detach(),
                "v": v.detach(),
                "attn_out": attn_out.detach(),
            }
        return out, diag

    def prepare_fused_decode_proj(self) -> None:
        """Cache single eval-time `[qkv_compact; u_proj; axis_proj]` weight matrix (zero state_dict changes)."""
        self._fused_in_proj_w = torch.cat(
            [self.qkv_compact.weight.detach(), self.u_proj.weight.detach(), self.axis_proj.weight.detach()], dim=0
        ).contiguous()

    def clear_fused_decode_proj(self) -> None:
        self._fused_in_proj_w = None

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        ema_state: torch.Tensor,
        clock_state: torch.Tensor,
        gl_state: torch.Tensor,
        start_pos: int = 0,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Prefill (`T >= 1`) or CUDAGraph-safe `T == 1` streaming decode with immutable rotated KV cache."""
        B, T, _ = x.shape
        H_q = self.n_heads
        H_kv = self.n_kv_heads
        dt = k_cache.dtype

        if T > 1:
            assert pos_tensor is None and start_pos == 0, "Multi-token prefill requires start_pos == 0"
            qkv_compact = self.qkv_compact(x)
            clock, lam, g_act, last_ema = self._compute_clocks_and_lams(x)
            ema_state.copy_(last_ema)
            clock_state.copy_(clock[:, :, -1])

            g_na = g_act[:, self.n_abelian :, :]
            omega_raw = self.axis_proj(x).float().view(B, T, self.n_graded, N_NA_BLOCKS_128, 3).permute(0, 2, 3, 1, 4)
            omega = omega_raw * g_na.unsqueeze(2).unsqueeze(-1)
            g_l = fast_cayley_quat_scan(omega)
            gl_state.copy_(g_l[:, :, :, -1, :])

            q, k, v = _graded_gqa128_qkv_fwd_op(
                qkv_compact, g_l, clock, lam, self.inv_freq,
                H_kv, self.n_rep, self.n_vault, self.n_abelian, self.split_bf16, self.vault_lambda > 0.0,
            )
            k_cache[:, :, :T, :].copy_(k.to(dt))
            v_cache[:, :, :T, :].copy_(v.to(dt))
            attn_out = _safe_gqa_sdpa(q.to(dt), k_cache[:, :, :T, :], v_cache[:, :, :T, :], is_causal=True)
            y = _graded_gqa128_out_fwd_op(
                attn_out, g_l, clock, self.inv_freq, H_kv, self.n_rep, self.n_vault, self.n_abelian
            )
            return self.o_proj(y.to(x.dtype))

        # --- T == 1 CUDAGraph-safe fused Triton decode path (zero .item() host syncs!) ---
        if HAS_TRITON and x.is_cuda and self.use_fused_decode_triton:
            x0 = x[:, 0, :]
            if self._fused_in_proj_w is not None:
                d_qkv = 124 * H_q + 252 * H_kv
                d_u = self.n_active * self.d_gate
                fused = F.linear(x0, self._fused_in_proj_w)
                qkv_2d = fused[:, :d_qkv]
                u_2d = fused[:, d_qkv : d_qkv + d_u]
                ax_2d = fused[:, d_qkv + d_u :]
            else:
                qkv_2d = self.qkv_compact(x0)
                u_2d = self.u_proj(x0)
                ax_2d = self.axis_proj(x0)

            pos_dev = pos_tensor if pos_tensor is not None else torch.tensor([start_pos], device=x.device, dtype=torch.int64)
            q_out = torch.empty((B, H_q, 1, 128), device=x.device, dtype=dt)
            dg_block = triton.next_power_of_2(self.d_gate)
            _graded_gqa128_decode_step_qkv_kernel[(B * H_kv,)](
                qkv_2d,
                u_2d,
                ax_2d,
                ema_state,
                clock_state,
                gl_state,
                self.gamma_logit,
                self.alpha,
                self.eps_logit,
                self.eta,
                self.inv_freq,
                pos_dev,
                q_out,
                k_cache,
                v_cache,
                qkv_2d.stride(0),
                u_2d.stride(0),
                ax_2d.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                H_KV=H_kv,
                G=self.n_rep,
                N_VAULT=self.n_vault,
                N_ABELIAN=self.n_abelian,
                D_G=self.d_gate,
                DG_BLOCK=dg_block,
                max_gamma=self.max_gamma,
                vault_lambda=self.vault_lambda,
                scale_q=Q_SCALE_124_TO_128,
                s_bf16=S_BF16_128,
                z_scale=Z_SCALE_128,
                SPLIT_BF16=self.split_bf16,
                VAULT_DEKKER=(self.vault_lambda > 0.0),
            )
            kv_end = (
                fixed_kv_len
                if fixed_kv_len is not None
                else (int(pos_tensor.max().item()) + 1 if pos_tensor is not None else (start_pos + 1))
            )
            attn_out = _safe_gqa_sdpa(
                q_out, k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=False, attn_mask=None
            ).contiguous()
            y = torch.empty((B, 1, H_q * 128), device=x.device, dtype=x.dtype)
            _graded_gqa128_decode_out_kernel[(B * H_kv,)](
                attn_out,
                gl_state,
                clock_state,
                self.inv_freq,
                y,
                H_KV=H_kv,
                G=self.n_rep,
                N_VAULT=self.n_vault,
                N_ABELIAN=self.n_abelian,
            )
            return self.o_proj(y)

        # --- Reference eager / CPU T == 1 decode path ---
        qkv_compact = self.qkv_compact(x)
        u_raw = self.u_proj(x[:, 0, :]).view(B, self.n_active, self.d_gate)
        u_norm = F.normalize(u_raw.float(), dim=-1, eps=1e-6)
        s_prev = ema_state
        s_norm = s_prev / torch.sqrt((s_prev * s_prev).sum(dim=-1, keepdim=True) + 1e-6)
        novelty = (1.0 - (u_norm * s_norm).sum(dim=-1)).clamp(0.0, 2.0)

        gammas = (self.max_gamma * torch.sigmoid(self.gamma_logit.float())).view(1, self.n_active, 1)
        ema_state.copy_(gammas * s_prev + (1.0 - gammas) * u_norm)

        kappa = F.softplus(self.alpha.float()).view(1, self.n_active)
        eps = torch.sigmoid(self.eps_logit.float()).view(1, self.n_active)
        g_act = eps + (1.0 - eps) * torch.tanh(kappa * novelty)  # (B, H_act)

        if self.n_vault > 0:
            v_step = torch.full(
                (B, self.n_vault), 1.0 if self.vault_lambda > 0.0 else 0.0, device=x.device, dtype=torch.float32
            )
            g_full = torch.cat([v_step, g_act], dim=1)
            lam_v = torch.full((self.n_vault,), self.vault_lambda, device=x.device, dtype=torch.float32)
            lam = torch.cat([lam_v, F.softplus(self.eta.float())], dim=0)
        else:
            g_full = g_act
            lam = F.softplus(self.eta.float())
        clock_state.add_(g_full)
        clock = clock_state.unsqueeze(-1)  # (B, H_kv, 1)

        g_na = g_act[:, self.n_abelian :]  # (B, H_na)
        omega = self.axis_proj(x[:, 0, :]).float().view(B, self.n_graded, N_NA_BLOCKS_128, 3) * g_na.unsqueeze(-1).unsqueeze(-1)
        u_step = quat_cayley2(omega)
        g_new = quat_normalize(quat_mul(u_step, gl_state))
        gl_state.copy_(g_new)
        g_l = g_new.unsqueeze(3)  # (B, H_na, 31, 1, 4)

        q, k, v = _graded_gqa128_qkv_fwd_op(
            qkv_compact, g_l, clock, lam, self.inv_freq,
            H_kv, self.n_rep, self.n_vault, self.n_abelian, self.split_bf16, self.vault_lambda > 0.0,
        )

        if pos_tensor is not None:
            k_cache.index_copy_(2, pos_tensor, k.to(dt))
            v_cache.index_copy_(2, pos_tensor, v.to(dt))
            kv_end = fixed_kv_len if fixed_kv_len is not None else int(pos_tensor.max().item()) + 1
        else:
            k_cache[:, :, start_pos : start_pos + 1, :].copy_(k.to(dt))
            v_cache[:, :, start_pos : start_pos + 1, :].copy_(v.to(dt))
            kv_end = fixed_kv_len if fixed_kv_len is not None else (start_pos + 1)

        # attn_mask=None -> pure Hopper Flash-Decoding fast path with enable_gqa=True!
        attn_out = _safe_gqa_sdpa(
            q.to(dt), k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=False, attn_mask=None
        )
        y = _graded_gqa128_out_fwd_op(
            attn_out, g_l, clock, self.inv_freq, H_kv, self.n_rep, self.n_vault, self.n_abelian
        )
        return self.o_proj(y.to(x.dtype))


class StandardGQARoPEAttention128(nn.Module):
    """Matched `1.25B` Llama-3-style Standard GQA RoPE (`d_head = 128`) baseline."""

    def __init__(self, d_model: int = 2048, n_heads: int = 16, n_kv_heads: int = 4, rope_base: float = 500_000.0) -> None:
        super().__init__()
        assert d_model == n_heads * 128 and n_heads % n_kv_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.d_head = 128
        self.use_fused_decode_triton = True
        self.qkv = nn.Linear(d_model, (n_heads + 2 * n_kv_heads) * 128, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        orig_inv = self.inv_freq
        ret = super()._apply(fn, recurse=recurse)
        if self.inv_freq.dtype in (torch.bfloat16, torch.float16):
            self.inv_freq = orig_inv.to(device=self.inv_freq.device, dtype=torch.float32)
        return ret

    @staticmethod
    def _apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        t0, t1 = t[..., 0::2], t[..., 1::2]
        out = torch.empty_like(t)
        out[..., 0::2] = t0 * cos - t1 * sin
        out[..., 1::2] = t0 * sin + t1 * cos
        return out

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        B, T, _ = x.shape
        qkv = self.qkv(x)
        qd = self.n_heads * 128
        kd = self.n_kv_heads * 128
        q = qkv[:, :, :qd].view(B, T, self.n_heads, 128).transpose(1, 2)
        k = qkv[:, :, qd : qd + kd].view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        v = qkv[:, :, qd + kd :].view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        ang = pos[:, None] * self.inv_freq.float()[None, :]
        cos = torch.cos(ang).to(q.dtype).view(1, 1, T, 64)
        sin = torch.sin(ang).to(q.dtype).view(1, 1, T, 64)
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)
        attn_out = _safe_gqa_sdpa(q, k, v, is_causal=True, attn_mask=None)
        return self.o_proj(attn_out.transpose(1, 2).reshape(B, T, self.d_model)), None

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        ema_state: Optional[torch.Tensor] = None,
        clock_state: Optional[torch.Tensor] = None,
        gl_state: Optional[torch.Tensor] = None,
        start_pos: int = 0,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        _ = (ema_state, clock_state, gl_state)
        B, T, _ = x.shape
        dt = k_cache.dtype
        if T == 1 and HAS_TRITON and x.is_cuda and self.use_fused_decode_triton:
            qkv_2d = self.qkv(x[:, 0, :])
            pos_dev = pos_tensor if pos_tensor is not None else torch.tensor([start_pos], device=x.device, dtype=torch.int64)
            q_out = torch.empty((B, self.n_heads, 1, 128), device=x.device, dtype=dt)
            _standard_gqa128_rope_decode_step_kernel[(B * self.n_kv_heads,)](
                qkv_2d,
                self.inv_freq,
                pos_dev,
                q_out,
                k_cache,
                v_cache,
                qkv_2d.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                H_KV=self.n_kv_heads,
                G=self.n_rep,
            )
            kv_end = (
                fixed_kv_len
                if fixed_kv_len is not None
                else (int(pos_tensor.max().item()) + 1 if pos_tensor is not None else (start_pos + 1))
            )
            attn_out = _safe_gqa_sdpa(
                q_out, k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=False, attn_mask=None
            )
            return self.o_proj(attn_out.reshape(B, 1, self.d_model).to(x.dtype))

        qkv = self.qkv(x)
        qd = self.n_heads * 128
        kd = self.n_kv_heads * 128
        q = qkv[:, :, :qd].view(B, T, self.n_heads, 128).transpose(1, 2)
        k = qkv[:, :, qd : qd + kd].view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        v = qkv[:, :, qd + kd :].view(B, T, self.n_kv_heads, 128).transpose(1, 2)
        if pos_tensor is not None:
            pos = pos_tensor.to(device=x.device, dtype=torch.float32)
        else:
            pos = torch.arange(start_pos, start_pos + T, device=x.device, dtype=torch.float32)
        ang = pos[:, None] * self.inv_freq.float()[None, :]
        cos = torch.cos(ang).to(q.dtype).view(1, 1, T, 64)
        sin = torch.sin(ang).to(q.dtype).view(1, 1, T, 64)
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)
        if pos_tensor is not None:
            k_cache.index_copy_(2, pos_tensor, k.to(dt))
            v_cache.index_copy_(2, pos_tensor, v.to(dt))
            kv_end = fixed_kv_len if fixed_kv_len is not None else int(pos_tensor.max().item()) + 1
        else:
            k_cache[:, :, start_pos : start_pos + T, :].copy_(k.to(dt))
            v_cache[:, :, start_pos : start_pos + T, :].copy_(v.to(dt))
            kv_end = fixed_kv_len if fixed_kv_len is not None else (start_pos + T)
        attn_out = _safe_gqa_sdpa(
            q.to(dt), k_cache[:, :, :kv_end, :], v_cache[:, :, :kv_end, :], is_causal=(T > 1), attn_mask=None
        )
        return self.o_proj(attn_out.transpose(1, 2).reshape(B, T, self.d_model).to(x.dtype))


class SwiGLUFFN128(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


@dataclass
class GradedGQA128Config:
    """1.25B Llama-3-style GQA (`24L, d=2048, H_q=16, H_kv=4 or 8, d_head=128`) configuration."""

    vocab_size: int = 50304
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 24
    base_d_ff: int = 5504
    n_vault: int = 1
    n_abelian: int = 2
    d_gate_ema: int = 32
    rope_base: float = 500_000.0
    split_bf16: bool = True
    vault_lambda: float = 5e-4
    param_match: bool = True


def solve_gqa128_param_matched_dff(cfg: GradedGQA128Config) -> int:
    """Return WGMMA-aligned (`% 16 == 0`) `d_ff` matching `standard_gqa_rope` layer parameter count."""
    if not cfg.param_match:
        return cfg.base_d_ff
    d = cfg.d_model
    H_q = cfg.n_heads
    H_kv = cfg.n_kv_heads
    h_act = H_kv - cfg.n_vault
    h_gr = H_kv - cfg.n_vault - cfg.n_abelian

    std_attn = d * (H_q + 2 * H_kv) * 128 + d * d
    graded_attn = (
        d * (124 * H_q + 252 * H_kv)
        + d * d
        + d * (h_gr * N_NA_BLOCKS_128 * 3)
        + d * (h_act * cfg.d_gate_ema)
        + 4 * h_act
    )
    delta = graded_attn - std_attn
    raw_dff = cfg.base_d_ff - delta / (3.0 * d)
    matched = int(round(raw_dff / 16.0)) * 16
    return max(256, matched)


class GradedGQA128Block(nn.Module):
    def __init__(self, cfg: GradedGQA128Config, d_ff: int, arm: str) -> None:
        super().__init__()
        self.norm1 = BPERMSNorm(cfg.d_model)
        if arm == "standard_gqa_rope":
            self.attn: nn.Module = StandardGQARoPEAttention128(
                d_model=cfg.d_model, n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, rope_base=cfg.rope_base
            )
        elif arm == "graded_gqa_so3_124_4":
            self.attn = GradedGaugeGQAAttention128(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                n_vault=cfg.n_vault,
                n_abelian=cfg.n_abelian,
                d_gate_ema=cfg.d_gate_ema,
                rope_base=cfg.rope_base,
                split_bf16=cfg.split_bf16,
                vault_lambda=cfg.vault_lambda,
            )
        else:
            raise ValueError(f"Unknown GQA arm {arm!r}")
        self.norm2 = BPERMSNorm(cfg.d_model)
        self.mlp = SwiGLUFFN128(cfg.d_model, d_ff)

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        a_out, diag = self.attn(self.norm1(x), return_diagnostics=return_diagnostics)
        x = x + a_out
        x = x + self.mlp(self.norm2(x))
        return x, diag


class GradedGQA128Transformer(nn.Module):
    """1.25B-scale GQA Transformer supporting both `standard_gqa_rope` and `graded_gqa_so3_124_4`."""

    def __init__(self, cfg: GradedGQA128Config, arm: str = "graded_gqa_so3_124_4") -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = arm
        self.d_ff = cfg.base_d_ff if arm == "standard_gqa_rope" else solve_gqa128_param_matched_dff(cfg)
        assert self.d_ff % 16 == 0, f"d_ff={self.d_ff} must satisfy WGMMA alignment (% 16 == 0)!"
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([GradedGQA128Block(cfg, self.d_ff, arm=arm) for _ in range(cfg.n_layers)])
        self.final_norm = BPERMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_fused_decode(self, enabled: bool = True, fuse_in_proj: bool = False) -> None:
        """Toggle fused `T = 1` Triton decode kernels (and optional eval-time `[qkv; u; axis]` GEMM fusion)."""
        for blk in self.blocks:
            if hasattr(blk.attn, "use_fused_decode_triton"):
                blk.attn.use_fused_decode_triton = bool(enabled)
                if hasattr(blk.attn, "prepare_fused_decode_proj"):
                    if enabled and fuse_in_proj:
                        blk.attn.prepare_fused_decode_proj()
                    else:
                        blk.attn.clear_fused_decode_proj()

    def init_kv_cache(
        self, batch_size: int, max_seq_len: int, device: torch.device | str, dtype: torch.dtype = torch.bfloat16
    ) -> Dict[str, Any]:
        H_kv = self.cfg.n_kv_heads
        H_act = H_kv - self.cfg.n_vault
        H_gr = H_kv - self.cfg.n_vault - self.cfg.n_abelian
        is_graded = self.arm == "graded_gqa_so3_124_4"
        k_c, v_c, ema_c, clk_c, gl_c = [], [], [], [], []
        for _ in self.blocks:
            k_c.append(torch.zeros((batch_size, H_kv, max_seq_len, 128), device=device, dtype=dtype))
            v_c.append(torch.zeros((batch_size, H_kv, max_seq_len, 128), device=device, dtype=dtype))
            if is_graded:
                ema_c.append(torch.zeros((batch_size, H_act, self.cfg.d_gate_ema), device=device, dtype=torch.float32))
                clk_c.append(torch.zeros((batch_size, H_kv), device=device, dtype=torch.float32))
                gl = torch.zeros((batch_size, H_gr, N_NA_BLOCKS_128, 4), device=device, dtype=torch.float32)
                gl[..., 0] = 1.0
                gl_c.append(gl)
            else:
                ema_c.append(None)
                clk_c.append(None)
                gl_c.append(None)
        return {"k": k_c, "v": v_c, "ema": ema_c, "clock": clk_c, "gl": gl_c, "pos": 0}

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, return_diagnostics: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Dict[str, Any]]]]:
        x = self.tok_emb(idx)
        diags: Optional[List[Dict[str, Any]]] = [] if return_diagnostics else None
        for blk in self.blocks:
            x, d = blk(x, return_diagnostics=return_diagnostics)
            if diags is not None and d is not None:
                diags.append(d)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss, diags

    def forward_with_kv_cache(
        self,
        idx: torch.Tensor,
        cache: Dict[str, Any],
        return_all_logits: bool = False,
        pos_tensor: Optional[torch.Tensor] = None,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        start_pos = int(cache["pos"])
        x = self.tok_emb(idx)
        for li, blk in enumerate(self.blocks):
            a_out = blk.attn.forward_with_kv_cache(
                blk.norm1(x),
                cache["k"][li],
                cache["v"][li],
                ema_state=cache["ema"][li],
                clock_state=cache["clock"][li],
                gl_state=cache["gl"][li],
                start_pos=start_pos,
                pos_tensor=pos_tensor,
                fixed_kv_len=fixed_kv_len,
            )
            x = x + a_out
            x = x + blk.mlp(blk.norm2(x))
        if pos_tensor is None:
            cache["pos"] = start_pos + idx.shape[1]
        x = self.final_norm(x)
        return self.lm_head(x) if return_all_logits else self.lm_head(x[:, -1:, :])
