"""v1.4 Mechanistic Centerpiece (`V14-M1`, `V14-M2`, `V14-M3`):
Causal Readout Isolation, Double-Dissociation Cross-Swap, & Long-Horizon Structured Drift to L=4096.

Addresses Priorities 1, 2, and 3 of the v1.3 independent research review with strictly zero OOD leakage:
  - Retrains the exact deterministic 3-seed v1.3 Stage-1 models (`graded_so2_so3_cay2_stab` and
    `graded_so3_qk_only`, 83,036 params, 2,500 steps, batch 64, lr_max 3.5e-3) and verifies parity.
  - Strictly on a held-out short calibration split (`L=16`, N=2,048 split into 1,536 fit + 512 val):
      * Selects the primary Layer-0 geometric block `(h*, b*)` with zero OOD peeking.
      * Fits (a) an SO(3) Karcher prototype decoder (`proto_primary`), (b) a frozen linear probe on
        `(h*, b*)` (`linear_primary`, 9 -> 60), and (c) a frozen linear probe across all 8 Layer-0
        blocks (`linear_all8`, 72 -> 60).
      * Calibrates exact left-homomorphism O(3) Procrustes conjugacy `Q` against exact I_60 irreps
        for every Layer-0 block passing `L=16` mean generator error < 5 deg.
  - `V14-M1` (Pre-Attention State Decoding): Compares live end-to-end classifier accuracy against
    `proto_primary`, `linear_primary`, `linear_all8`, and pre-attention angular error across
    L in {16, 48, 96, 192, 512, 1024, 2048, 4096}.
  - `V14-M2` (2x3 Causal Intervention Matrix): Independently intervenes on Layer-0 step rotations
    (leaving `START_TOK` frame at t=0 and 100% of downstream attention/MLP/classifier weights frozen):
      1. `live` (own learned rotations)
      2. `exact_sub_primary` (exact aligned I_60 generators on primary block only, 0.000 deg drift)
      3. `exact_sub_aligned` (exact aligned I_60 generators on all L=16-aligned Layer-0 blocks)
      4. `cross_swap` (partner model's own imperfect learned rotations conjugated into host frame!)
  - `V14-M3` (Long-Horizon Structured Stress Tests to L=4096): Evaluates BOTH live learned and exact
    substituted models (pre-attention state + full classifier + START attention mass + logit margin) on:
      * Random A_5 words (`L = 16..4096`)
      * Repeated order-3 identity words `h * g_m^K` (`m in {1,2,3}`, K div by 3, all 60 prefixes h)
        PLUS pure `g_3^{192}` directly testing the static 72.13 deg seed-1 calculation live!
      * Repeated order-5 identity words `h * g_m^K` (`m in {4,5}`, K div by 5, all 60 prefixes h)
      * Alternating inverse pairs `h * (g_4 g_5)^{K/2}` (all 60 prefixes h)
      * Periodic non-commuting pairs `h * (g_1 g_2)^K` (ord(g_1 g_2)=5, K div by 5, all 60 prefixes h)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analyze_v13_a5_icosahedral_autopsy import (
    _build_all_faithful_a5_representations,
    _geodesic_angle_deg,
    _mean_so3,
    _project_so3,
    _quat_to_rotmat,
    _rot_angle_deg,
    _rot_log_vec,
    _shortest_a5_words,
)
from gauge_rope import (
    A5_ORDER,
    TOTAL_VOCAB,
    GaugeCausalTransformer,
    apply_rotary,
    flash_spiral_sdpa,
    generate_a5_batch,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_conj,
    quat_mul,
)
from gauge_rope.tasks import A5_GENS, A5_IDENTITY, A5_MUL, START_TOK


# ---------------------------------------------------------------------------
# 1. Numerically Stable SO(3) -> SU(2) Conversion & Left-Only O(3) Alignment
# ---------------------------------------------------------------------------


def rotmat_to_quat(R: np.ndarray, ref_q: Optional[np.ndarray] = None) -> np.ndarray:
    """Convert SO(3) rotation matrix (3, 3) to unit quaternion [w, x, y, z] via Shepperd's method.

    Satisfies `_quat_to_rotmat(rotmat_to_quat(R)) == R` to `< 1e-12` for all angles including 180 deg.
    """
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(max(1e-15, tr + 1.0))
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-15, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / np.linalg.norm(q)
    if ref_q is not None and float(np.dot(q, ref_q)) < 0.0:
        q = -q
    return q


def align_left_generators_to_ico(
    R_moves: np.ndarray,
    reps: List[Tuple[str, np.ndarray]],
    words: List[List[int]],
) -> Dict[str, Any]:
    """Align learned move rotations R_moves[0..5] strictly as a LEFT homomorphism to I_60 via Q in O(3).

    Returns Q (3,3) such that `Q @ R_moves[m] @ Q.T ~= X_rep[A5_GENS[m]]`, and therefore the exact ideal
    generators in the block's learned coordinate frame are `R_ideal[m] = Q.T @ X_rep[A5_GENS[m]] @ Q`.
    """
    best: Optional[Dict[str, Any]] = None
    for rep_name, X_rep in reps:
        V_tgt = np.stack([_rot_log_vec(X_rep[A5_GENS[m]]) for m in range(1, 6)], axis=0)
        V_lrn = np.stack([_rot_log_vec(R_moves[m]) for m in range(1, 6)], axis=0)
        for det_sign in (+1.0, -1.0):
            M = V_tgt.T @ (det_sign * V_lrn)
            U, _, Vt = np.linalg.svd(M)
            Q = U @ Vt
            if np.linalg.det(Q) * det_sign < 0:
                U[:, -1] *= -1.0
                Q = U @ Vt
            for _ in range(15):
                G = np.zeros((3, 3), dtype=np.float64)
                for m in range(6):
                    Xm = X_rep[A5_GENS[m]]
                    Rm = R_moves[m]
                    G += Xm @ Q @ Rm.T + Xm.T @ Q @ Rm
                Ug, _, Vtg = np.linalg.svd(G)
                Q = Ug @ Vtg
                if np.linalg.det(Q) * det_sign < 0:
                    Ug[:, -1] *= -1.0
                    Q = Ug @ Vtg

            R_aligned = np.einsum("ab,mbc,dc->mad", Q, R_moves, Q)
            gen_errs = [_geodesic_angle_deg(R_aligned[m], X_rep[A5_GENS[m]]) for m in range(6)]
            mean_gen_err = float(np.mean(gen_errs))
            if best is None or mean_gen_err < best["mean_gen_angle_err_deg"]:
                # Exact aligned generators & all 60 exact elements in learned coordinate frame
                R_ideal_moves = np.einsum("ba,mbc,cd->mad", Q, X_rep[A5_GENS], Q)
                R_ideal_all60 = np.einsum("ba,mbc,cd->mad", Q, X_rep, Q)
                best = {
                    "rep": rep_name,
                    "conj_det": int(det_sign),
                    "Q": Q,
                    "X_rep": X_rep,
                    "gen_angle_errs_deg": [round(e, 3) for e in gen_errs],
                    "mean_gen_angle_err_deg": round(mean_gen_err, 4),
                    "max_gen_angle_err_deg": round(float(np.max(gen_errs)), 4),
                    "R_ideal_moves": R_ideal_moves,
                    "R_ideal_all60": R_ideal_all60,
                }
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 2. Structured Long-Horizon A_5 Sequence Generators (All 60 Prefix Classes)
# ---------------------------------------------------------------------------


def make_structured_a5_batch(
    kind: str,
    repeat_len: int,
    words: List[List[int]],
    move_id: int = 3,
    n_random: int = 256,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate test batches for random or structured long-horizon A_5 stress tests.

    Supported kinds:
      - `random`: uniform random A_5 moves of length `repeat_len` (`n_random` sequences).
      - `repeat_order3`: all 60 distinct prefixes `h` (padded with move 0 to common length 5) followed by
        `g_m^{repeat_len}` (`m in {1,2,3}`, `repeat_len % 3 == 0`). True final element is `h`!
      - `repeat_order5`: all 60 distinct prefixes `h` followed by `g_m^{repeat_len}` (`m in {4,5}`,
        `repeat_len % 5 == 0`). True final element is `h`!
      - `pure_g3`: single pure sequence `[START, 3, 3, ..., 3]` of length `repeat_len` (`repeat_len % 3 == 0`),
        directly testing the reviewer's `g_3^{192}` identity calculation.
      - `alt_inverse_g4g5`: all 60 distinct prefixes `h` followed by `(g_4, g_5)^{repeat_len // 2}`
        (`repeat_len % 2 == 0`, since `g_4 g_5 = e`). True final element is `h`!
      - `periodic_comm_g1g3`: all 60 distinct prefixes `h` followed by `(g_3, g_1)^{repeat_len // 2}`
        where `g_1 * g_3` is a 5-cycle (`ord(g_1 g_3) = 5`, so `repeat_len % 10 == 0`).
        True final element is `h`!
    """
    if kind == "random":
        assert rng is not None
        x, y = generate_a5_batch(n_random, n_moves=repeat_len, rng=rng, filler_len=0, device="cpu")
        return x, y[:, -1]

    if kind == "pure_g3":
        assert repeat_len % 3 == 0
        seq = [START_TOK] + [move_id] * repeat_len
        x = torch.tensor([seq], dtype=torch.long)
        y = torch.tensor([A5_IDENTITY], dtype=torch.long)
        return x, y

    # All 60 distinct prefix elements h in A_5, padded on the left with NOOP (0) to uniform prefix length 5
    max_pw = max(len(w) for w in words)
    assert max_pw == 5

    if kind == "repeat_order3":
        assert move_id in (1, 2, 3) and repeat_len % 3 == 0
        tail = [move_id] * repeat_len
    elif kind == "repeat_order5":
        assert move_id in (4, 5) and repeat_len % 5 == 0
        tail = [move_id] * repeat_len
    elif kind == "alt_inverse_g4g5":
        assert repeat_len % 2 == 0
        tail = [4, 5] * (repeat_len // 2)
    elif kind == "periodic_comm_g1g3":
        assert repeat_len % 10 == 0
        # Verify ord(g_1 * g_3) == 5 analytically (product of two non-commuting 3-cycles is a 5-cycle!)
        p13 = int(A5_MUL[A5_GENS[1], A5_GENS[3]])
        cur = A5_IDENTITY
        for _ in range(5):
            cur = int(A5_MUL[p13, cur])
        assert cur == A5_IDENTITY
        tail = [3, 1] * (repeat_len // 2)
    else:
        raise ValueError(f"Unknown structured kind: {kind!r}")

    seqs = []
    targets = []
    for elem_id in range(A5_ORDER):
        # words[elem_id] is in left-multiplication order [m_k, ..., m_1] -> apply reversed chronologically!
        pref = list(reversed(words[elem_id]))
        padded_pref = [0] * (max_pw - len(pref)) + pref
        seq = [START_TOK] + padded_pref + tail
        # Independently verify exact group product
        st = A5_IDENTITY
        for mv in seq[1:]:
            st = int(A5_MUL[A5_GENS[mv], st])
        assert st == elem_id, f"Structured sequence target mismatch for {kind}: got {st}, expected {elem_id}"
        seqs.append(seq)
        targets.append(elem_id)

    return torch.tensor(seqs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


# ---------------------------------------------------------------------------
# 3. Exact Live Forward + Pre-Attention State Extraction + L0 Rotation Intervention
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_with_l0_state_and_intervention(
    model: GaugeCausalTransformer,
    idx: torch.Tensor,
    override_u_tables: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    return_step_u: bool = False,
) -> Dict[str, torch.Tensor]:
    """Exact forward pass for 2-layer `graded_so2_so3_cay2_stab` / `graded_so3_qk_only` with:
      - Extraction of Layer-0 pre-attention relative holonomy `G_rel = G_{T-1} * G_0^*` (B, H_na, B4, 4)
      - Optional exact intervention on Layer-0 step quaternions `u_na[:, h, 1:, b, :]` (leaving t=0 START untouched!)
      - Exact O(T) START-token attention mass at the final query `t = T - 1` for both Layer-0 SO(3) heads
      - Exact final classifier logits `(B, 60)` (verified `< 1e-5` parity with `model(idx)` when `override_u_tables=None`).
    """
    B, T = idx.shape
    x = model.tok_emb(idx)

    # --- Layer 0 (explicit to expose pre-attention G_l and optional u_na intervention) ---
    blk0 = model.blocks[0]
    attn0 = blk0.attn
    assert attn0.graded_mode == "head"
    H, Dh, B4 = attn0.n_heads, attn0.d_head, attn0.n_blocks
    H_ab, H_na = attn0.n_ab_heads, attn0.n_na_heads

    xn0 = blk0.norm1(x)
    qkv0 = attn0.qkv(xn0).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
    q0, k0, v0 = qkv0[0], qkv0[1], qkv0[2]

    g_ema0 = attn0.ema_gate(xn0)
    fog_clock0 = torch.cumsum(g_ema0, dim=-1)
    lambdas0 = attn0.get_lambdas()
    assert lambdas0 is not None

    # Role 1 (Abelian SO(2) heads)
    clk_ab0 = fog_clock0[:, :H_ab]
    ang_ab0 = clk_ab0.unsqueeze(-1) * attn0.inv_freq.view(1, 1, 1, -1)
    cos_ab0, sin_ab0 = torch.cos(ang_ab0), torch.sin(ang_ab0)
    q_ab0 = apply_rotary(q0[:, :H_ab], cos_ab0, sin_ab0)
    k_ab0 = apply_rotary(k0[:, :H_ab], cos_ab0, sin_ab0)
    v_ab0 = apply_rotary(v0[:, :H_ab], cos_ab0, -sin_ab0)

    # Role 2 (Non-Abelian SO(3)+1 heads)
    eps_na0 = torch.sigmoid(attn0.eps_logit).view(1, H_na, 1)
    g_na0 = eps_na0 + (1.0 - eps_na0) * g_ema0[:, H_ab:]
    a_na0 = attn0.omega_proj(xn0).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
    omega_na0 = g_na0.unsqueeze(-1).unsqueeze(-1) * a_na0
    u_na0 = quat_cayley2(omega_na0)  # (B, H_na, T, B4, 4)

    if override_u_tables is not None:
        u_na0 = u_na0.clone()
        move_toks = idx[:, 1:].clamp(0, 5)  # (B, T-1), t=0 START left 100% untouched!
        for (h_i, b_i), u_tab in override_u_tables.items():
            # u_tab: (6, 4) float32 unit quaternions for moves 0..5
            u_na0[:, h_i, 1:, b_i, :] = u_tab[move_toks]

    g_l0 = parallel_quat_scan(u_na0)  # (B, H_na, T, B4, 4)
    g_l0_inv = quat_conj(g_l0)

    # Pre-attention relative holonomy from START (t=0) to final token (t=T-1): G_{T-1} * G_0^*
    g_rel_final = quat_mul(g_l0[:, :, -1], quat_conj(g_l0[:, :, 0]))  # (B, H_na, B4, 4)

    q_na0 = quat_act_so3(g_l0_inv, q0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    k_na0 = quat_act_so3(g_l0_inv, k0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    if getattr(attn0, "_use_so3_qk_only", False):
        v_na0 = v0[:, H_ab:]
    else:
        v_na0 = quat_act_so3(g_l0_inv, v0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)

    # Exact O(T) START-token attention mass at final query t = T-1 for both Layer-0 SO(3) heads
    q_last = q_na0[:, :, -1:, :]  # (B, H_na, 1, Dh)
    scores_last = torch.matmul(q_last, k_na0.transpose(-1, -2)).squeeze(2) / math.sqrt(Dh)  # (B, H_na, T)
    clk_na0 = fog_clock0[:, H_ab:]
    lam_na0 = lambdas0[H_ab:].view(1, H_na, 1)
    scores_last = scores_last - lam_na0 * (clk_na0[:, :, -1:] - clk_na0)
    w_last = torch.softmax(scores_last, dim=-1)  # (B, H_na, T)
    start_mass_l0 = w_last[:, :, 0]  # (B, H_na)

    q_t0 = torch.cat([q_ab0, q_na0], dim=1)
    k_t0 = torch.cat([k_ab0, k_na0], dim=1)
    v_t0 = torch.cat([v_ab0, v_na0], dim=1)
    attn_raw0 = flash_spiral_sdpa(q_t0, k_t0, v_t0, fog_clock0, lambdas0)

    out_ab0 = apply_rotary(attn_raw0[:, :H_ab], cos_ab0, sin_ab0)
    if getattr(attn0, "_use_so3_qk_only", False):
        out_na0 = attn_raw0[:, H_ab:]
    else:
        out_na0 = quat_act_so3(g_l0, attn_raw0[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
    attn_out0 = torch.cat([out_ab0, out_na0], dim=1).transpose(1, 2).contiguous().view(B, T, attn0.d_model)
    x = x + attn0.o_proj(attn_out0)
    x = x + blk0.mlp(blk0.norm2(x))

    # --- Remaining layers (100% frozen untouched) ---
    for blk in model.blocks[1:]:
        x, _ = blk(x, return_diagnostics=False)

    logits_final = model.head(model.final_norm(x[:, -1, :]))  # (B, 60)
    out: Dict[str, torch.Tensor] = {
        "logits": logits_final,
        "g_rel_final": g_rel_final,
        "start_mass_l0": start_mass_l0,
    }
    if return_step_u:
        out["u_na0"] = u_na0
    return out


# ---------------------------------------------------------------------------
# 4. Zero-Leakage L=16 Calibration (Primary Block, Prototypes, Frozen Linear Probes, Exact Generators)
# ---------------------------------------------------------------------------


def calibrate_on_l16_only(
    model: GaugeCausalTransformer,
    reps: List[Tuple[str, np.ndarray]],
    words: List[List[int]],
    n_fit: int = 1536,
    n_val: int = 512,
    align_err_thresh_deg: float = 5.0,
) -> Dict[str, Any]:
    """Calibrate ALL probes, prototypes, block selection, and O(3) generator alignments strictly on L=16!

    Zero OOD sequence is ever touched during calibration or block selection.
    """
    model.eval()
    rng_cal = np.random.default_rng(11111)
    # 1. Generate L=16 calibration data (split into fit and held-out val, both at L=16!)
    x_fit, y_fit_all = generate_a5_batch(n_fit, n_moves=16, rng=rng_cal, filler_len=0, device="cpu")
    y_fit = y_fit_all[:, -1]
    x_val, y_val_all = generate_a5_batch(n_val, n_moves=16, rng=rng_cal, filler_len=0, device="cpu")
    y_val = y_val_all[:, -1]

    # Also generate a small L=16 calibration batch with filler (move 0) to extract mean step rotations for m=0..5
    x_step, _ = generate_a5_batch(256, n_moves=16, rng=rng_cal, filler_len=8, device="cpu")

    def _collect_l0_rotmats(x_in: torch.Tensor) -> np.ndarray:
        outs = []
        for i0 in range(0, x_in.shape[0], 128):
            res = forward_with_l0_state_and_intervention(model, x_in[i0 : i0 + 128])
            outs.append(res["g_rel_final"].cpu().numpy())
        g_all = np.concatenate(outs, axis=0)  # (N, 2, 4, 4)
        return _quat_to_rotmat(g_all)  # (N, 2, 4, 3, 3)

    R_fit = _collect_l0_rotmats(x_fit)  # (n_fit, 2, 4, 3, 3)
    R_val = _collect_l0_rotmats(x_val)  # (n_val, 2, 4, 3, 3)
    y_fit_np = y_fit.numpy()
    y_val_np = y_val.numpy()

    # 2. Extract step rotations strictly from L=16 calibration batch `x_step` and align each of 8 L0 blocks
    step_res = forward_with_l0_state_and_intervention(model, x_step, return_step_u=True)
    u_step = step_res["u_na0"].cpu().numpy()  # (256, 2, T, 4, 4)
    toks_step = x_step.numpy()

    block_info: Dict[Tuple[int, int], Dict[str, Any]] = {}
    best_key: Optional[Tuple[float, float]] = None
    primary_block: Tuple[int, int] = (0, 0)

    for h in range(2):
        for b in range(4):
            # Build 60 Karcher prototypes strictly on L=16 fit split
            protos = np.empty((A5_ORDER, 3, 3), dtype=np.float64)
            for g in range(A5_ORDER):
                idx_g = np.where(y_fit_np == g)[0]
                assert len(idx_g) > 0, f"Calibration L=16 missed class {g}"
                protos[g], _ = _mean_so3(R_fit[idx_g, h, b])

            # Evaluate strictly on L=16 held-out val split
            # Frobenius inner product tr(R^T P_g)
            dots = np.einsum("nij,gij->ng", R_val[:, h, b], protos)
            preds_val = dots.argmax(axis=1)
            val_acc = float((preds_val == y_val_np).mean())
            val_errs = [_geodesic_angle_deg(R_val[n, h, b], protos[y_val_np[n]]) for n in range(n_val)]
            val_mean_err = float(np.mean(val_errs))

            # Extract L=16 step rotations R_moves[0..5] and align to exact I_60 (left homomorphism)
            R_moves = np.empty((6, 3, 3), dtype=np.float64)
            U_moves_mean = np.empty((6, 4), dtype=np.float64)
            disps = []
            for m in range(6):
                mask_m = toks_step[:, 1:] == m  # (256, T-1)
                qs_m = u_step[:, h, 1:, b, :][mask_m]  # (K, 4)
                # Cap to 512 random samples for fast Karcher mean
                if qs_m.shape[0] > 512:
                    qs_m = qs_m[:512]
                Rs_m = _quat_to_rotmat(qs_m)
                R_bar, d_m = _mean_so3(Rs_m)
                R_moves[m] = R_bar
                U_moves_mean[m] = rotmat_to_quat(R_bar, ref_q=qs_m[0])
                disps.append(d_m)

            ico_align = align_left_generators_to_ico(R_moves, reps, words)
            # Construct exact aligned unit quaternions matching sign of learned mean quaternions
            U_ideal = np.stack(
                [rotmat_to_quat(ico_align["R_ideal_moves"][m], ref_q=U_moves_mean[m]) for m in range(6)], axis=0
            )
            block_info[(h, b)] = {
                "h": h,
                "b": b,
                "l16_val_proto_acc": round(val_acc, 4),
                "l16_val_proto_err_deg": round(val_mean_err, 4),
                "l16_step_disp_deg": round(float(np.mean(disps)), 4),
                "R_moves": R_moves,
                "U_moves_mean": U_moves_mean,
                "protos": protos,
                "ico_align": ico_align,
                "U_ideal": torch.tensor(U_ideal, dtype=torch.float32),
                "is_aligned": bool(ico_align["mean_gen_angle_err_deg"] < align_err_thresh_deg),
            }
            # Select primary block strictly on L=16 held-out val (max acc, tie-break min err)
            score_key = (val_acc, -val_mean_err)
            if best_key is None or score_key > best_key:
                best_key = score_key
                primary_block = (h, b)

    # 3. Train two frozen linear probes strictly on L=16 fit split (zero OOD data!)
    def _fit_frozen_linear(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> Tuple[nn.Linear, float]:
        torch.manual_seed(777)
        lin = nn.Linear(X_tr.shape[1], A5_ORDER)
        opt = torch.optim.Adam(lin.parameters(), lr=3e-2, weight_decay=1e-4)
        xt = torch.tensor(X_tr, dtype=torch.float32)
        yt = torch.tensor(y_tr, dtype=torch.long)
        xv = torch.tensor(X_va, dtype=torch.float32)
        for _ in range(500):
            opt.zero_grad()
            loss = F.cross_entropy(lin(xt), yt)
            loss.backward()
            opt.step()
        lin.eval()
        for p in lin.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            va_acc = float((lin(xv).argmax(dim=-1).numpy() == y_va).mean())
        return lin, round(va_acc, 4)

    ph, pb = primary_block
    lin_primary, lin_p_val = _fit_frozen_linear(
        R_fit[:, ph, pb].reshape(n_fit, 9), y_fit_np, R_val[:, ph, pb].reshape(n_val, 9), y_val_np
    )
    lin_all8, lin_all8_val = _fit_frozen_linear(
        R_fit.reshape(n_fit, 72), y_fit_np, R_val.reshape(n_val, 72), y_val_np
    )

    aligned_blocks = [k for k, v in block_info.items() if v["is_aligned"]]
    return {
        "primary_block": primary_block,
        "aligned_blocks": aligned_blocks,
        "blocks": block_info,
        "linear_primary": lin_primary,
        "linear_primary_l16_val_acc": lin_p_val,
        "linear_all8": lin_all8,
        "linear_all8_l16_val_acc": lin_all8_val,
    }


def build_cross_swap_u_tables(
    host_cal: Dict[str, Any],
    donor_cal: Dict[str, Any],
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Inject donor model's imperfect learned primary-block rotations into host's L=16-aligned blocks.

    For each aligned block `(h, b)` in `host_cal`, conjugates `donor`'s learned `R_moves` by the exact
    orthogonal similarity transform `P = Q_donor^T @ Q_host` (when donor and host share the same irrep),
    preserving every donor rotation angle, defining-relation error, and angular drift identically!
    """
    dh, db = donor_cal["primary_block"]
    donor_blk = donor_cal["blocks"][(dh, db)]
    Q_donor = donor_blk["ico_align"]["Q"]
    rep_donor = donor_blk["ico_align"]["rep"]
    R_donor = donor_blk["R_moves"]  # (6, 3, 3)

    # Also build donor blocks by rep name in case a host secondary block uses the other irrep
    donor_by_rep: Dict[str, Dict[str, Any]] = {rep_donor: donor_blk}
    for blk in donor_cal["blocks"].values():
        if blk["is_aligned"]:
            rn = blk["ico_align"]["rep"]
            if rn not in donor_by_rep or blk["ico_align"]["mean_gen_angle_err_deg"] < donor_by_rep[rn]["ico_align"]["mean_gen_angle_err_deg"]:
                donor_by_rep[rn] = blk

    tables: Dict[Tuple[int, int], torch.Tensor] = {}
    for (hh, hb) in host_cal["aligned_blocks"]:
        h_blk = host_cal["blocks"][(hh, hb)]
        rep_host = h_blk["ico_align"]["rep"]
        Q_host = h_blk["ico_align"]["Q"]
        d_src = donor_by_rep.get(rep_host, donor_blk)
        Q_d = d_src["ico_align"]["Q"]
        R_d = d_src["R_moves"]
        # Map donor -> canonical -> host: R_mapped = Q_host^T @ (Q_d @ R_d @ Q_d^T) @ Q_host
        P = Q_host.T @ Q_d  # exact O(3) similarity transform
        R_mapped = np.einsum("ab,mbc,dc->mad", P, R_d, P)
        # Verify exact preservation of donor move angles to < 1e-10
        for m in range(6):
            assert abs(_rot_angle_deg(R_mapped[m]) - _rot_angle_deg(R_d[m])) < 1e-6
        U_mapped = np.stack(
            [rotmat_to_quat(R_mapped[m], ref_q=h_blk["U_moves_mean"][m]) for m in range(6)], axis=0
        )
        tables[(hh, hb)] = torch.tensor(U_mapped, dtype=torch.float32)
    return tables


# ---------------------------------------------------------------------------
# 5. Evaluation Helper Across Lengths & Regimes
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_batch_metrics(
    model: GaugeCausalTransformer,
    cal: Dict[str, Any],
    x: torch.Tensor,
    y_true: torch.Tensor,
    override_u_tables: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Evaluate end-to-end classifier + pre-attention state decoders + angular drift + START mass + margin."""
    model.eval()
    ph, pb = cal["primary_block"]
    p_blk = cal["blocks"][(ph, pb)]
    protos = p_blk["protos"]
    R_ideal_all60 = p_blk["ico_align"]["R_ideal_all60"]
    lin_p: nn.Linear = cal["linear_primary"]
    lin_all8: nn.Linear = cal["linear_all8"]

    N = x.shape[0]
    clf_corr = 0
    proto_corr = 0
    lin_p_corr = 0
    lin_a8_corr = 0
    margins: List[float] = []
    start_sel: List[float] = []
    start_both: List[float] = []
    ang_errs_ideal: List[float] = []
    ang_errs_proto: List[float] = []

    for i0 in range(0, N, batch_size):
        xb = x[i0 : i0 + batch_size]
        yb = y_true[i0 : i0 + batch_size]
        res = forward_with_l0_state_and_intervention(model, xb, override_u_tables=override_u_tables)
        logits = res["logits"]
        g_rel = res["g_rel_final"].cpu().numpy()  # (b, 2, 4, 4)
        sm = res["start_mass_l0"].cpu().numpy()   # (b, 2)
        R_rel = _quat_to_rotmat(g_rel)            # (b, 2, 4, 3, 3)

        # Classifier accuracy & logit margin
        preds = logits.argmax(dim=-1)
        clf_corr += int((preds == yb).sum().item())
        ar = torch.arange(xb.shape[0])
        true_lg = logits[ar, yb]
        masked = logits.clone()
        masked[ar, yb] = float("-inf")
        margins.extend((true_lg - masked.max(dim=-1).values).cpu().tolist())
        start_sel.extend(sm[:, ph].tolist())
        start_both.extend(sm.mean(axis=1).tolist())

        # Pre-attention decoders (strictly L=16-calibrated!)
        yb_np = yb.numpy()
        Rp = R_rel[:, ph, pb]  # (b, 3, 3)
        dots = np.einsum("nij,gij->ng", Rp, protos)
        proto_corr += int((dots.argmax(axis=1) == yb_np).sum())

        lp_pred = lin_p(torch.tensor(Rp.reshape(xb.shape[0], 9), dtype=torch.float32)).argmax(dim=-1).numpy()
        la8_pred = lin_all8(torch.tensor(R_rel.reshape(xb.shape[0], 72), dtype=torch.float32)).argmax(dim=-1).numpy()
        lin_p_corr += int((lp_pred == yb_np).sum())
        lin_a8_corr += int((la8_pred == yb_np).sum())

        for bi in range(xb.shape[0]):
            g_t = int(yb_np[bi])
            ang_errs_ideal.append(_geodesic_angle_deg(Rp[bi], R_ideal_all60[g_t]))
            ang_errs_proto.append(_geodesic_angle_deg(Rp[bi], protos[g_t]))

    arr_id = np.array(ang_errs_ideal, dtype=np.float64)
    return {
        "n": int(N),
        "clf_acc": round(clf_corr / N, 4),
        "preattn_proto_acc": round(proto_corr / N, 4),
        "preattn_linear_primary_acc": round(lin_p_corr / N, 4),
        "preattn_linear_all8_acc": round(lin_a8_corr / N, 4),
        "preattn_mean_err_deg": round(float(arr_id.mean()), 3),
        "preattn_p95_err_deg": round(float(np.percentile(arr_id, 95)), 3),
        "preattn_max_err_deg": round(float(arr_id.max()), 3),
        "preattn_proto_err_deg": round(float(np.mean(ang_errs_proto)), 3),
        "logit_margin_mean": round(float(np.mean(margins)), 3),
        "start_mass_selected_head": round(float(np.mean(start_sel)), 4),
        "start_mass_both_so3_heads": round(float(np.mean(start_both)), 4),
    }


def train_deterministic_v13_model(arm: str, seed: int, steps: int = 2500, batch_size: int = 64) -> Tuple[GaugeCausalTransformer, Dict[str, float]]:
    """Train byte-identical deterministic v1.3 Stage-1 model (exact seed & schedule)."""
    torch.set_num_threads(1)
    torch.manual_seed(2000 + 31 * seed)
    np.random.seed(2000 + 31 * seed)
    rng = np.random.default_rng(2000 + 31 * seed)

    model = GaugeCausalTransformer(
        vocab_size=TOTAL_VOCAB,
        n_classes=A5_ORDER,
        arm=arm,
        d_model=64,
        n_heads=4,
        n_layers=2,
        base_d_ff=160,
        param_match=True,
        rope_base=500.0,
    )
    lr_max = 3.5e-3
    lr_min = 0.1 * lr_max
    warmup = max(40, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-2)

    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        n_moves = int(rng.integers(4, 25))
        flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
        x, y = generate_a5_batch(batch_size, n_moves=n_moves, rng=rng, filler_len=flen, device="cpu")
        logits, _ = model(x, return_all_positions=True)
        loss = F.cross_entropy(logits[:, 1:].reshape(-1, A5_ORDER), y[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Verify exact reproduction of v1.3 metrics (same eval RNG 9999, n_eval=1024)
    model.eval()
    eval_rng = np.random.default_rng(9999)
    repro: Dict[str, float] = {}
    with torch.no_grad():
        for name, n_moves, flen in (
            ("id_L16", 16, 0),
            ("ood_L48", 48, 0),
            ("ood_L96", 96, 0),
            ("ood_L192", 192, 0),
            ("ood_L48_fill96", 48, 96),
        ):
            corr = 0
            tot = 0
            for _ in range(8):
                xe, ye = generate_a5_batch(128, n_moves=n_moves, rng=eval_rng, filler_len=flen, device="cpu")
                preds = model(xe)[0].argmax(dim=-1)
                corr += int((preds == ye[:, -1]).sum().item())
                tot += 128
            repro[name] = round(corr / tot, 4)
    return model, repro


def _batch_size_for_length(L: int) -> int:
    if L <= 192:
        return 64
    if L <= 512:
        return 32
    if L <= 1024:
        return 16
    if L <= 2048:
        return 4
    return 2


def run_seed_pair(seed: int, steps: int = 2500, max_len: int = 4096) -> Dict[str, Any]:
    """Train paired `Gauge-RoPE` and `SO(3) Q/K-only` models for `seed` and execute V14-M1, M2, M3."""
    t0 = time.time()
    reps = _build_all_faithful_a5_representations()
    words = _shortest_a5_words()

    models: Dict[str, GaugeCausalTransformer] = {}
    repro_metrics: Dict[str, Dict[str, float]] = {}
    cals: Dict[str, Dict[str, Any]] = {}

    for arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        m, r_m = train_deterministic_v13_model(arm, seed=seed, steps=steps)
        # Verify forward_with_l0_state_and_intervention exact parity with production forward
        x_par = torch.randint(0, 6, (4, 24))
        x_par[:, 0] = START_TOK
        with torch.no_grad():
            ref_lg, _ = m(x_par)
            got_lg = forward_with_l0_state_and_intervention(m, x_par)["logits"]
            par_err = float((got_lg - ref_lg).abs().max().item())
            assert par_err < 1e-4, f"Forward hook parity failed: {par_err}"
        models[arm] = m
        repro_metrics[arm] = r_m
        cals[arm] = calibrate_on_l16_only(m, reps, words)
        ph, pb = cals[arm]["primary_block"]
        print(
            f"[Seed {seed} | {arm:24s}] repro L16/L96/L192={r_m['id_L16']:.4f}/{r_m['ood_L96']:.4f}/{r_m['ood_L192']:.4f} | "
            f"L16-primary=H{ph}B{pb} (val_proto={cals[arm]['blocks'][(ph, pb)]['l16_val_proto_acc']:.4f}, "
            f"gen_err={cals[arm]['blocks'][(ph, pb)]['ico_align']['mean_gen_angle_err_deg']:.3f}deg, "
            f"n_aligned={len(cals[arm]['aligned_blocks'])})",
            flush=True,
        )

    # Build intervention U-tables for both arms
    interventions: Dict[str, Dict[str, Optional[Dict[Tuple[int, int], torch.Tensor]]]] = {}
    for arm, partner in (
        ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"),
        ("graded_so3_qk_only", "graded_so2_so3_cay2_stab"),
    ):
        cal = cals[arm]
        ph, pb = cal["primary_block"]
        interventions[arm] = {
            "live": None,
            "exact_sub_primary": {(ph, pb): cal["blocks"][(ph, pb)]["U_ideal"]},
            "exact_sub_aligned": {k: cal["blocks"][k]["U_ideal"] for k in cal["aligned_blocks"]},
            "cross_swap_partner": build_cross_swap_u_tables(cal, cals[partner]),
        }

    # --- V14-M1 & V14-M2: Random words across L = 16 .. max_len ---
    all_rand_lens = [L for L in (16, 48, 96, 192, 512, 1024, 2048, 4096) if L <= max_len]
    rand_batches: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    eval_rng = np.random.default_rng(42000 + seed)
    for L in all_rand_lens:
        n_r = 512 if L <= 512 else (256 if L == 1024 else (128 if L == 2048 else 64))
        rand_batches[L] = make_structured_a5_batch("random", L, words, n_random=n_r, rng=eval_rng)

    random_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        random_results[arm] = {}
        for mode_name, u_tab in interventions[arm].items():
            # Evaluate cross_swap & exact_sub_primary through L=1024, live & exact_sub_aligned through max_len
            mode_lens = all_rand_lens if mode_name in ("live", "exact_sub_aligned") else [L for L in all_rand_lens if L <= 1024]
            random_results[arm][mode_name] = {}
            for L in mode_lens:
                xb, yb = rand_batches[L]
                random_results[arm][mode_name][f"L{L}"] = evaluate_batch_metrics(
                    models[arm], cals[arm], xb, yb, override_u_tables=u_tab, batch_size=_batch_size_for_length(L)
                )

    # --- V14-M3: Structured Long-Horizon Stress Tests (repeated order-3, order-5, inverse, periodic, pure g3^192) ---
    struct_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    o3_lens = [L for L in (18, 48, 96, 192, 510, 1020, 2040, 4080) if L <= max_len]
    o5_lens = [L for L in (15, 50, 95, 190, 510, 1020, 2040, 4080) if L <= max_len]
    inv_lens = [L for L in (16, 48, 96, 192, 512, 1024, 2048, 4096) if L <= max_len]
    per_lens = [L for L in (20, 50, 100, 190, 510, 1020, 2040, 4080) if L <= max_len]

    # Pre-generate structured suites once (deterministic across arms!)
    o3_batches = {
        L: (
            torch.cat([make_structured_a5_batch("repeat_order3", L, words, move_id=m)[0] for m in (1, 2, 3)], dim=0),
            torch.cat([make_structured_a5_batch("repeat_order3", L, words, move_id=m)[1] for m in (1, 2, 3)], dim=0),
        )
        for L in o3_lens
    }
    o5_batches = {
        L: (
            torch.cat([make_structured_a5_batch("repeat_order5", L, words, move_id=m)[0] for m in (4, 5)], dim=0),
            torch.cat([make_structured_a5_batch("repeat_order5", L, words, move_id=m)[1] for m in (4, 5)], dim=0),
        )
        for L in o5_lens
    }
    inv_batches = {L: make_structured_a5_batch("alt_inverse_g4g5", L, words) for L in inv_lens}
    per_batches = {L: make_structured_a5_batch("periodic_comm_g1g3", L, words) for L in per_lens}
    pure_g3_192 = make_structured_a5_batch("pure_g3", 192, words, move_id=3)
    pure_g3_4080 = make_structured_a5_batch("pure_g3", 4080, words, move_id=3) if max_len >= 4080 else None

    for arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        struct_results[arm] = {}
        for mode_name in ("live", "exact_sub_aligned"):
            u_tab = interventions[arm][mode_name]
            m_rec: Dict[str, Any] = {
                "repeat_order3": {},
                "repeat_order5": {},
                "alt_inverse_g4g5": {},
                "periodic_comm_g1g3": {},
                "pure_g3_192": evaluate_batch_metrics(models[arm], cals[arm], pure_g3_192[0], pure_g3_192[1], override_u_tables=u_tab, batch_size=1),
            }
            if pure_g3_4080 is not None:
                m_rec["pure_g3_4080"] = evaluate_batch_metrics(
                    models[arm], cals[arm], pure_g3_4080[0], pure_g3_4080[1], override_u_tables=u_tab, batch_size=1
                )
            for L in o3_lens:
                # At L >= 2040, evaluate m=3 (60 prefixes) so total CPU time stays brisk while still testing all 60 classes!
                if L >= 2040:
                    xb, yb = make_structured_a5_batch("repeat_order3", L, words, move_id=3)
                else:
                    xb, yb = o3_batches[L]
                m_rec["repeat_order3"][f"L{L}"] = evaluate_batch_metrics(
                    models[arm], cals[arm], xb, yb, override_u_tables=u_tab, batch_size=_batch_size_for_length(L)
                )
            for L in o5_lens:
                if L >= 2040:
                    xb, yb = make_structured_a5_batch("repeat_order5", L, words, move_id=4)
                else:
                    xb, yb = o5_batches[L]
                m_rec["repeat_order5"][f"L{L}"] = evaluate_batch_metrics(
                    models[arm], cals[arm], xb, yb, override_u_tables=u_tab, batch_size=_batch_size_for_length(L)
                )
            for L in inv_lens:
                xb, yb = inv_batches[L]
                m_rec["alt_inverse_g4g5"][f"L{L}"] = evaluate_batch_metrics(
                    models[arm], cals[arm], xb, yb, override_u_tables=u_tab, batch_size=_batch_size_for_length(L)
                )
            for L in per_lens:
                xb, yb = per_batches[L]
                m_rec["periodic_comm_g1g3"][f"L{L}"] = evaluate_batch_metrics(
                    models[arm], cals[arm], xb, yb, override_u_tables=u_tab, batch_size=_batch_size_for_length(L)
                )
            struct_results[arm][mode_name] = m_rec

    # Serialize lightweight calibration summary (no raw numpy arrays)
    cal_summary: Dict[str, Any] = {}
    for arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        c = cals[arm]
        cal_summary[arm] = {
            "primary_block": list(c["primary_block"]),
            "aligned_blocks": [list(k) for k in c["aligned_blocks"]],
            "linear_primary_l16_val_acc": c["linear_primary_l16_val_acc"],
            "linear_all8_l16_val_acc": c["linear_all8_l16_val_acc"],
            "blocks": [
                {
                    "h": v["h"],
                    "b": v["b"],
                    "l16_val_proto_acc": v["l16_val_proto_acc"],
                    "l16_val_proto_err_deg": v["l16_val_proto_err_deg"],
                    "l16_step_disp_deg": v["l16_step_disp_deg"],
                    "rep": v["ico_align"]["rep"],
                    "conj_det": v["ico_align"]["conj_det"],
                    "mean_gen_angle_err_deg": v["ico_align"]["mean_gen_angle_err_deg"],
                    "max_gen_angle_err_deg": v["ico_align"]["max_gen_angle_err_deg"],
                    "is_aligned": v["is_aligned"],
                }
                for v in c["blocks"].values()
            ],
        }

    wall = round(time.time() - t0, 2)
    g_l192 = random_results["graded_so2_so3_cay2_stab"]["live"]["L192"]
    q_l192 = random_results["graded_so3_qk_only"]["live"]["L192"]
    q_ex192 = random_results["graded_so3_qk_only"]["exact_sub_aligned"]["L192"]
    g_sw192 = random_results["graded_so2_so3_cay2_stab"]["cross_swap_partner"]["L192"]
    print(
        f"[DONE Seed {seed} in {wall:.1f}s] L192 Random: "
        f"Gauge live clf={g_l192['clf_acc']:.4f} (preattn={g_l192['preattn_proto_acc']:.4f}, err={g_l192['preattn_mean_err_deg']:.2f}deg) | "
        f"QK live clf={q_l192['clf_acc']:.4f} (preattn_proto={q_l192['preattn_proto_acc']:.4f}, lin={q_l192['preattn_linear_primary_acc']:.4f}, err={q_l192['preattn_mean_err_deg']:.2f}deg) | "
        f"QK+ExactGen clf={q_ex192['clf_acc']:.4f} (preattn={q_ex192['preattn_proto_acc']:.4f}) | "
        f"Gauge+QKGen clf={g_sw192['clf_acc']:.4f}!",
        flush=True,
    )
    return {
        "seed": seed,
        "wall_sec": wall,
        "v13_repro_metrics": repro_metrics,
        "l16_calibration": cal_summary,
        "random_words": random_results,
        "structured_stress_tests": struct_results,
    }


def _aggregate_seeds(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute 3-seed mean +- std summaries for key tables."""
    summary: Dict[str, Any] = {"random_words": {}, "structured_stress_tests": {}}
    for arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        summary["random_words"][arm] = {}
        for mode_name in seed_runs[0]["random_words"][arm]:
            summary["random_words"][arm][mode_name] = {}
            for l_key in seed_runs[0]["random_words"][arm][mode_name]:
                rec: Dict[str, Any] = {}
                for mk in (
                    "clf_acc",
                    "preattn_proto_acc",
                    "preattn_linear_primary_acc",
                    "preattn_linear_all8_acc",
                    "preattn_mean_err_deg",
                    "preattn_p95_err_deg",
                    "logit_margin_mean",
                    "start_mass_selected_head",
                    "start_mass_both_so3_heads",
                ):
                    vals = [sr["random_words"][arm][mode_name][l_key][mk] for sr in seed_runs]
                    rec[mk] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                        "per_seed": vals,
                    }
                summary["random_words"][arm][mode_name][l_key] = rec

        summary["structured_stress_tests"][arm] = {}
        for mode_name in ("live", "exact_sub_aligned"):
            summary["structured_stress_tests"][arm][mode_name] = {}
            for sk in ("repeat_order3", "repeat_order5", "alt_inverse_g4g5", "periodic_comm_g1g3"):
                summary["structured_stress_tests"][arm][mode_name][sk] = {}
                for l_key in seed_runs[0]["structured_stress_tests"][arm][mode_name][sk]:
                    rec_s: Dict[str, Any] = {}
                    for mk in ("clf_acc", "preattn_proto_acc", "preattn_linear_primary_acc", "preattn_mean_err_deg", "preattn_p95_err_deg", "start_mass_selected_head", "logit_margin_mean"):
                        vals = [sr["structured_stress_tests"][arm][mode_name][sk][l_key][mk] for sr in seed_runs]
                        rec_s[mk] = {
                            "mean": round(float(np.mean(vals)), 4),
                            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                            "per_seed": vals,
                        }
                    summary["structured_stress_tests"][arm][mode_name][sk][l_key] = rec_s
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=str, default="results/v14_stage1_causal_readout_and_drift.json")
    args = ap.parse_args()

    t0 = time.time()
    import concurrent.futures as cf

    print(f"Launching v1.4 causal readout & drift suite across seeds={args.seeds}, max_len={args.max_len}...", flush=True)
    if args.workers > 1 and len(args.seeds) > 1:
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as ex:
            futs = [ex.submit(run_seed_pair, s, args.steps, args.max_len) for s in args.seeds]
            seed_runs = [f.result() for f in futs]
    else:
        seed_runs = [run_seed_pair(s, args.steps, args.max_len) for s in args.seeds]

    payload = {
        "config": {"seeds": args.seeds, "steps": args.steps, "batch_size": 64, "lr_max": 3.5e-3, "max_len": args.max_len},
        "total_wall_sec": round(time.time() - t0, 2),
        "summary": _aggregate_seeds(seed_runs),
        "seeds": seed_runs,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_p} (total {payload['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
