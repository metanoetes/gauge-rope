"""Stage-1 Mechanistic Centerpiece (`V13-B1` & `V13-B2`):
Matched 2,500-step 3-seed comparison + Learned A_5 Icosahedral Representation Autopsy.

Trains 4 strictly matched arms (83,036 params, 2,500 steps, capped slow decay, seeds 0..2):
  1. `graded_so2_so3_cay2_stab` (Ordered Product + Covariant Value Transport)
  2. `graded_so3_qk_only`       (Ordered Product, Q/K-only)
  3. `geope_additive_qkv`       (Prefix-Dependent Lie-Sum + Covariant Value Transport)
  4. `pairwise_additive_qkv`    (Exact O(T^2) Prefix-Canceling Commutative + Covariant Value Transport)

Then performs a complete algebraic & attention-readout autopsy on every seed of
`graded_so2_so3_cay2_stab` and `graded_so3_qk_only`:
  - Extracts learned step SO(3) rotation matrices R(move_m) for all 6 moves across layers/heads/blocks
    and measures context-invariance (angular dispersion across random prefixes).
  - Checks exact rotation angles vs. A_5 conjugacy classes (0, 120, 72/144 deg) and defining relations
    (R_1^3=I, R_2^3=I, R_3^3=I, R_4^5=I, R_4 R_5=I, and all pairwise generator product orders).
  - Computes exact O(3)-conjugacy Procrustes alignment to the exact 60-element icosahedral subgroup I_60
    (testing both irreducible 3D reps rho_+ [72 deg] and rho_- [144 deg] and transpose/inverse orientation)
    and verifies 3,600/3,600 Cayley-table nearest-neighbor agreement across all 60 group elements.
  - Compares START-token attention mass and classifier logit margins across L = 16, 48, 96, 192
    to diagnose WHY `graded_so3_qk_only` learns ID (100%) yet collapses OOD (1-2%).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope import (
    A5_ORDER,
    TOTAL_VOCAB,
    GaugeCausalTransformer,
    generate_a5_batch,
    quat_cayley2,
)
from gauge_rope.tasks import A5_ELEMS, A5_GENS, A5_IDENTITY, A5_MUL


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Exact Icosahedral Subgroup I_60 <= SO(3) (Both Irreps rho_+, rho_-)
# ---------------------------------------------------------------------------


def _rot_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    x, y, z = u
    c, s = math.cos(angle), math.sin(angle)
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (..., 4) [w, x, y, z] -> SO(3) matrix (..., 3, 3) for T_q(v) = q v q*."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.stack(
        [
            np.stack([r00, r01, r02], axis=-1),
            np.stack([r10, r11, r12], axis=-1),
            np.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def _geodesic_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_th))


def _rot_angle_deg(R: np.ndarray) -> float:
    return _geodesic_angle_deg(R, np.eye(3))


def _project_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _mean_so3(Rs: np.ndarray) -> Tuple[np.ndarray, float]:
    """Chordal L2 mean on SO(3) + mean angular dispersion (degrees)."""
    R_bar = _project_so3(Rs.mean(axis=0))
    # One-step tangent Karcher refinement
    for _ in range(3):
        errs = np.array([_geodesic_angle_deg(R_bar, r) for r in Rs])
        if errs.max() < 1e-8:
            break
        # log map average in so(3)
        S = np.zeros((3, 3), dtype=np.float64)
        for r in Rs:
            D = R_bar.T @ r
            th = math.radians(_rot_angle_deg(D))
            if th > 1e-7:
                S += (th / (2.0 * math.sin(th))) * (D - D.T)
        S /= len(Rs)
        vec = np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-10:
            break
        R_bar = _project_so3(R_bar @ _rot_from_axis_angle(vec, nrm))
    disp = float(np.mean([_geodesic_angle_deg(R_bar, r) for r in Rs]))
    return R_bar, disp


def _rot_log_vec(R: np.ndarray) -> np.ndarray:
    """Signed rotation vector theta * u in R^3 (norm in [0, pi])."""
    th = math.radians(_rot_angle_deg(R))
    if th < 1e-8:
        return np.zeros(3, dtype=np.float64)
    if abs(th - math.pi) < 1e-4:
        # 180-deg axis from eigenvector of R with eigenvalue +1
        eigvals, eigvecs = np.linalg.eigh(0.5 * (R + R.T))
        u = eigvecs[:, int(np.argmax(eigvals))]
        return th * u
    s = 2.0 * math.sin(th)
    return (th / s) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def _build_exact_icosahedral_group() -> np.ndarray:
    """Construct all 60 exact rotational symmetries of the regular icosahedron in SO(3)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    # Two canonical icosahedral generators: 2-fold about z-axis and 3-fold about (1, 1/phi, phi) -> wait:
    # Standard icosahedron with vertices cyclic perms of (0, +-1, +-phi):
    # - 3-fold rotation: cyclic perm (x, y, z) -> (y, z, x)
    # - 5-fold rotation about vertex (0, 1, phi) by 2*pi/5
    r3 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    r5 = _rot_from_axis_angle(np.array([0.0, 1.0, phi]), 2.0 * math.pi / 5.0)
    gens = [r3, r5]
    elems = [np.eye(3, dtype=np.float64)]
    queue = [np.eye(3, dtype=np.float64)]
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = _project_so3(g @ cur)
            if not any(np.linalg.norm(nxt - e) < 1e-5 for e in elems):
                elems.append(nxt)
                queue.append(nxt)
    assert len(elems) == 60, f"Expected 60 icosahedral rotations, got {len(elems)}"
    return np.stack(elems, axis=0)


def _build_all_faithful_a5_representations() -> List[Tuple[str, np.ndarray]]:
    """Return both irreducible 3D SO(3) representations of A_5 aligned to `A5_ELEMS` (rho_+ [72 deg] & rho_- [144 deg])."""
    I60 = _build_exact_icosahedral_group()
    prods = np.einsum("ijab,kab->ijk", I60[:, None] @ I60, I60).argmax(axis=2)
    traces = np.trace(I60, axis1=1, axis2=2)
    idx_id = int(np.argmax(traces))

    idx_map = {p: i for i, p in enumerate(A5_ELEMS)}
    # Two generators of ALL 60 elements of A_5: order-2 (0 1)(2 3) and order-3 (1 2 4) -> product has order 5!
    g2_perm = (1, 0, 3, 2, 4)  # order 2: (0 1)(2 3)
    g3_perm = (0, 2, 4, 3, 1)  # order 3: (1 2 4)
    # Search for a valid isomorphism from A_5 -> I_60 (matching left multiplication A5_MUL)
    base_X: Optional[np.ndarray] = None
    for i in np.where(np.isclose(traces, -1.0, atol=1e-4))[0]:
        for j in np.where(np.isclose(traces, 0.0, atol=1e-4))[0]:
            mapping = {A5_ELEMS[0]: idx_id}
            todo = [A5_ELEMS[0]]
            for p in todo:
                for gen, k in ((g2_perm, int(i)), (g3_perm, int(j))):
                    h = tuple(gen[p[m]] for m in range(5))
                    if h not in mapping:
                        mapping[h] = int(prods[k, mapping[p]])
                        todo.append(h)
            if len(set(mapping.values())) == 60:
                X = I60[[mapping[p] for p in A5_ELEMS]]
                if np.array_equal(np.einsum("ijab,kab->ijk", X[:, None] @ X, X).argmax(axis=2), A5_MUL):
                    base_X = X
                    break
        if base_X is not None:
            break
    assert base_X is not None

    # Second non-conjugate irrep via outer automorphism of A_5: conjugation by transposition tau = (0 1) in S_5
    tau = (1, 0, 2, 3, 4)
    outer_idx = [idx_map[tuple(tau[p[tau[k]]] for k in range(5))] for p in A5_ELEMS]
    alt_X = base_X[outer_idx]
    assert np.array_equal(np.einsum("ijab,kab->ijk", alt_X[:, None] @ alt_X, alt_X).argmax(axis=2), A5_MUL)

    # Label by the 5-cycle rotation angle (72 deg = rho_+, 144 deg = rho_-)
    ang_base = _rot_angle_deg(base_X[A5_GENS[4]])
    if abs(ang_base - 72.0) < 5.0:
        return [("rho_plus_72deg", base_X), ("rho_minus_144deg", alt_X)]
    return [("rho_plus_72deg", alt_X), ("rho_minus_144deg", base_X)]


def _shortest_a5_words() -> List[List[int]]:
    """Shortest generator word (in moves 1..5) for every element of A_5 (left multiplication)."""
    words: Dict[int, List[int]] = {A5_IDENTITY: []}
    queue = [A5_IDENTITY]
    while queue:
        cur = queue.pop(0)
        for m in range(1, 6):
            nxt = int(A5_MUL[A5_GENS[m], cur])
            if nxt not in words:
                words[nxt] = [m] + words[cur]
                queue.append(nxt)
    return [words[i] for i in range(60)]


def _align_learned_generators_to_ico(
    R_moves: np.ndarray,
    reps: List[Tuple[str, np.ndarray]],
    words: List[List[int]],
) -> Dict[str, Any]:
    """Find best O(3) conjugacy Q and orientation (left vs right/inverse) matching learned R_moves[0..5] to exact I_60."""
    best: Optional[Dict[str, Any]] = None
    for rep_name, X_rep in reps:
        for orient, R_use in (("left", R_moves), ("transpose_inv", np.transpose(R_moves, (0, 2, 1)))):
            # Compute target generator rotation vectors (moves 1..5)
            V_tgt = np.stack([_rot_log_vec(X_rep[A5_GENS[m]]) for m in range(1, 6)], axis=0)  # (5, 3)
            V_lrn = np.stack([_rot_log_vec(R_use[m]) for m in range(1, 6)], axis=0)           # (5, 3)

            # Kabsch / Procrustes in O(3): for Q in O(3), Q R_m Q^T has log vector det(Q) * Q * v_m
            # Test both proper rotations (det=+1) and improper reflections (det=-1)
            for det_sign in (+1.0, -1.0):
                # Minimize || det_sign * Q @ v_lrn - v_tgt ||^2 -> M = V_tgt^T @ (det_sign * V_lrn)
                M = V_tgt.T @ (det_sign * V_lrn)
                U, _, Vt = np.linalg.svd(M)
                Q = U @ Vt
                if np.linalg.det(Q) * det_sign < 0:
                    U[:, -1] *= -1.0
                    Q = U @ Vt
                # Note: Q maps learned -> target via R_aligned = Q @ R_use @ Q^T
                # Refine with 10 steps of matrix-level Frobenius Procrustes around Q
                for _ in range(10):
                    # Gradient of sum_m tr(Q R_m Q^T X_m^T) w.r.t. Q is sum_m (X_m Q R_m^T + X_m^T Q R_m)
                    G = np.zeros((3, 3), dtype=np.float64)
                    for m in range(6):
                        Xm = X_rep[A5_GENS[m]]
                        Rm = R_use[m]
                        G += Xm @ Q @ Rm.T + Xm.T @ Q @ Rm
                    Ug, _, Vtg = np.linalg.svd(G)
                    Q = Ug @ Vtg
                    if np.linalg.det(Q) * det_sign < 0:
                        Ug[:, -1] *= -1.0
                        Q = Ug @ Vtg

                R_aligned = np.einsum("ab,mbc,dc->mad", Q, R_use, Q)
                gen_errs = [_geodesic_angle_deg(R_aligned[m], X_rep[A5_GENS[m]]) for m in range(6)]
                mean_gen_err = float(np.mean(gen_errs))
                max_gen_err = float(np.max(gen_errs))

                if best is None or mean_gen_err < best["mean_gen_angle_err_deg"]:
                    # Reconstruct all 60 group elements from shortest words and check 3,600 Cayley products
                    R60 = np.empty((60, 3, 3), dtype=np.float64)
                    for elem_id in range(60):
                        acc = np.eye(3, dtype=np.float64)
                        for mv in reversed(words[elem_id]):
                            acc = R_aligned[mv] @ acc
                        R60[elem_id] = _project_so3(acc)
                    elem_errs = [_geodesic_angle_deg(R60[i], X_rep[i]) for i in range(60)]
                    # 3,600 product table check: nearest neighbor of R60[i] @ R60[j] among R60
                    prods_lrn = np.einsum("ijab,kab->ijk", R60[:, None] @ R60, R60).argmax(axis=2)
                    cayley_hits = int((prods_lrn == A5_MUL).sum())
                    best = {
                        "rep": rep_name,
                        "orientation": orient,
                        "conj_det": int(det_sign),
                        "gen_angle_errs_deg": [round(e, 3) for e in gen_errs],
                        "mean_gen_angle_err_deg": round(mean_gen_err, 3),
                        "max_gen_angle_err_deg": round(max_gen_err, 3),
                        "all60_mean_angle_err_deg": round(float(np.mean(elem_errs)), 3),
                        "all60_max_angle_err_deg": round(float(np.max(elem_errs)), 3),
                        "cayley_table_hits_of_3600": cayley_hits,
                    }
    assert best is not None
    return best


def _defining_relation_errors(R_moves: np.ndarray) -> Dict[str, Any]:
    """Evaluate exact A_5 defining group relations directly on learned mean rotation matrices R_moves[0..5]."""
    eye = np.eye(3, dtype=np.float64)
    def pow_mat(R: np.ndarray, k: int) -> np.ndarray:
        out = eye.copy()
        for _ in range(k):
            out = out @ R
        return out

    # Exact orders of generators & pairwise products directly from A5_MUL
    def elem_order(e: int) -> int:
        cur = e
        for k in range(1, 10):
            if cur == A5_IDENTITY:
                return k
            cur = int(A5_MUL[e, cur])
        raise RuntimeError("Unexpected order")

    move_angles = [round(_rot_angle_deg(R_moves[m]), 3) for m in range(6)]
    rel_orders = {
        "id_err_deg": round(_geodesic_angle_deg(R_moves[0], eye), 3),
        "g1_cubed_err_deg": round(_geodesic_angle_deg(pow_mat(R_moves[1], 3), eye), 3),
        "g2_cubed_err_deg": round(_geodesic_angle_deg(pow_mat(R_moves[2], 3), eye), 3),
        "g3_cubed_err_deg": round(_geodesic_angle_deg(pow_mat(R_moves[3], 3), eye), 3),
        "g4_fifth_err_deg": round(_geodesic_angle_deg(pow_mat(R_moves[4], 5), eye), 3),
        "g5_fifth_err_deg": round(_geodesic_angle_deg(pow_mat(R_moves[5], 5), eye), 3),
        "g4_g5_inv_err_deg": round(_geodesic_angle_deg(R_moves[4] @ R_moves[5], eye), 3),
    }
    pair_errs = []
    for i in range(1, 6):
        for j in range(1, 6):
            if i == j:
                continue
            ord_ij = elem_order(int(A5_MUL[A5_GENS[i], A5_GENS[j]]))
            # Check both left (R_i @ R_j) and right (R_j @ R_i) — orders are identical because AB and BA are conjugate!
            e_ij = _geodesic_angle_deg(pow_mat(R_moves[i] @ R_moves[j], ord_ij), eye)
            pair_errs.append(e_ij)
    rel_orders["all20_pair_rel_mean_err_deg"] = round(float(np.mean(pair_errs)), 3)
    rel_orders["all20_pair_rel_max_err_deg"] = round(float(np.max(pair_errs)), 3)
    return {"move_angles_deg": move_angles, "relations": rel_orders}


# ---------------------------------------------------------------------------
# 2. Extract Learned SO(3) Generators & Attention / Logit Margin Diagnostics
# ---------------------------------------------------------------------------


@torch.no_grad()
def autopsy_trained_a5_model(
    model: GaugeCausalTransformer,
    reps: List[Tuple[str, np.ndarray]],
    words: List[List[int]],
) -> Dict[str, Any]:
    """Run full algebraic representation + attention/margin autopsy on a trained A_5 model."""
    model.eval()
    rng = np.random.default_rng(2026123)

    # A. Context-invariant generator extraction: 64 diverse L=24 prefixes followed by each move m=0..5
    n_pref = 64
    pref_len = 24
    x_base, _ = generate_a5_batch(n_pref, n_moves=pref_len, rng=rng, filler_len=0, device="cpu")
    # Append 1 test move token at the last position
    layer_block_reports: List[Dict[str, Any]] = []
    best_overall: Optional[Dict[str, Any]] = None

    # Collect omega_na for each move m=0..5 across all layers, heads, blocks
    # Shape per layer: [6, n_pref, H_na, B4, 3]
    n_layers = len(model.blocks)
    omegas_by_layer: List[List[np.ndarray]] = [[] for _ in range(n_layers)]
    for m in range(6):
        x_m = torch.cat([x_base, torch.full((n_pref, 1), m, dtype=torch.long)], dim=1)
        _, diags = model(x_m, return_diagnostics=True)
        assert diags is not None
        for li in range(n_layers):
            # omega_na shape: (B, H_na, T, B4, 3) -> take final position T-1
            om = diags[li]["omega_na"][:, :, -1, :, :].cpu().numpy()
            omegas_by_layer[li].append(om)

    for li in range(n_layers):
        om_all = np.stack(omegas_by_layer[li], axis=0)  # (6, n_pref, H_na, B4, 3)
        H_na, B4 = om_all.shape[2], om_all.shape[3]
        for hi in range(H_na):
            for bi in range(B4):
                R_means = np.empty((6, 3, 3), dtype=np.float64)
                disps = []
                for m in range(6):
                    om_t = torch.from_numpy(om_all[m, :, hi, bi, :]).double()  # (n_pref, 3)
                    q_t = quat_cayley2(om_t).numpy()
                    Rs = _quat_to_rotmat(q_t)
                    R_bar, disp = _mean_so3(Rs)
                    R_means[m] = R_bar
                    disps.append(disp)
                rel_info = _defining_relation_errors(R_means)
                ico_fit = _align_learned_generators_to_ico(R_means, reps, words)
                rep_entry = {
                    "layer": li,
                    "so3_head": hi,
                    "block": bi,
                    "mean_prefix_dispersion_deg": round(float(np.mean(disps)), 3),
                    "max_prefix_dispersion_deg": round(float(np.max(disps)), 3),
                    **rel_info,
                    "ico_fit": ico_fit,
                }
                layer_block_reports.append(rep_entry)
                if best_overall is None or (
                    ico_fit["all60_mean_angle_err_deg"] < best_overall["ico_fit"]["all60_mean_angle_err_deg"]
                ):
                    best_overall = rep_entry

    # B. Length-sweep accuracy, logit margin, and START-token attention mass across L = 16, 48, 96, 192
    length_diag: Dict[str, Any] = {}
    for L in (16, 48, 96, 192):
        rng_l = np.random.default_rng(8800 + L)
        x_l, y_l = generate_a5_batch(256, n_moves=L, rng=rng_l, filler_len=0, device="cpu")
        logits, _ = model(x_l)  # (256, 60)
        y_true = y_l[:, -1]
        acc = float((logits.argmax(dim=-1) == y_true).float().mean().item())
        # Margin: true logit - max wrong logit
        true_l = logits.gather(1, y_true.unsqueeze(1)).squeeze(1)
        wrong_mask = F.one_hot(y_true, num_classes=60).bool()
        max_wrong_l = logits.masked_fill(wrong_mask, float("-inf")).max(dim=-1).values
        margin = true_l - max_wrong_l
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        # Measure START-token (pos 0) attention mass in Layer 0 & Layer 1 SO(3) heads at final query position
        start_mass_layers: List[List[float]] = []
        h_cur = model.tok_emb(x_l[:32])
        for blk in model.blocks:
            attn = blk.attn
            xn = blk.norm1(h_cur)
            B0, T0, D0 = xn.shape
            H0, Dh0, B40 = attn.n_heads, attn.d_head, attn.n_blocks
            qkv = attn.qkv(xn).view(B0, T0, 3, H0, Dh0)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            g_ema = attn.ema_gate(xn)
            fog_clock = torch.cumsum(g_ema, dim=-1)
            lambdas = attn.get_lambdas()
            assert lambdas is not None
            H_ab, H_na = attn.n_ab_heads, attn.n_na_heads
            eps_na = torch.sigmoid(attn.eps_logit).view(1, H_na, 1)
            g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
            a_na = attn.omega_proj(xn).view(B0, T0, H_na, B40, 3).permute(0, 2, 1, 3, 4)
            omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
            from gauge_rope.layers import parallel_quat_scan, quat_act_so3, quat_conj
            g_l = parallel_quat_scan(quat_cayley2(omega_na))
            g_inv = quat_conj(g_l)
            q_na = quat_act_so3(g_inv, q[:, H_ab:].reshape(B0, H_na, T0, B40, 4)).reshape(B0, H_na, T0, Dh0)
            k_na = quat_act_so3(g_inv, k[:, H_ab:].reshape(B0, H_na, T0, B40, 4)).reshape(B0, H_na, T0, Dh0)
            # Final position query scores vs all keys
            sc = (q_na[:, :, -1:, :] * k_na).sum(dim=-1) / math.sqrt(Dh0)  # (B0, H_na, T0)
            sc = sc - lambdas[H_ab:].view(1, H_na, 1) * (fog_clock[:, H_ab:, -1:] - fog_clock[:, H_ab:, :])
            w_final = torch.softmax(sc, dim=-1)
            start_mass_layers.append([round(float(w_final[:, h, 0].mean().item()), 4) for h in range(H_na)])
            h_cur, _ = blk(h_cur)

        length_diag[f"L{L}"] = {
            "acc": round(acc, 4),
            "logit_margin_mean": round(float(margin.mean().item()), 3),
            "logit_margin_std": round(float(margin.std().item()), 3),
            "pred_entropy_nats": round(float(entropy.mean().item()), 4),
            "start_attn_mass_L0_so3_heads": start_mass_layers[0],
            "start_attn_mass_L1_so3_heads": start_mass_layers[1],
        }

    return {
        "best_icosahedral_block": best_overall,
        "all_blocks_summary": [
            {
                "layer": e["layer"],
                "so3_head": e["so3_head"],
                "block": e["block"],
                "disp_deg": e["mean_prefix_dispersion_deg"],
                "move_angles_deg": e["move_angles_deg"],
                "all60_mean_err_deg": e["ico_fit"]["all60_mean_angle_err_deg"],
                "cayley_3600": e["ico_fit"]["cayley_table_hits_of_3600"],
            }
            for e in layer_block_reports
        ],
        "length_margin_and_attention_diag": length_diag,
    }


def _train_and_autopsy_one(job: Tuple[str, int, int, int, int]) -> Dict[str, Any]:
    arm, seed, steps, batch_size, n_eval = job
    torch.set_num_threads(1)
    t0 = time.time()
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

    # Exact standard evaluate_a5 (n_eval=1024, identical eval RNG 9999)
    model.eval()
    eval_rng = np.random.default_rng(9999)
    metrics: Dict[str, float] = {}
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
            bs = 64 if arm == "pairwise_additive_qkv" else 128
            nb = max(1, (n_eval + bs - 1) // bs)
            for _ in range(nb):
                xe, ye = generate_a5_batch(bs, n_moves=n_moves, rng=eval_rng, filler_len=flen, device="cpu")
                preds = model(xe)[0].argmax(dim=-1)
                corr += int((preds == ye[:, -1]).sum().item())
                tot += bs
            metrics[name] = round(corr / tot, 4)

    autopsy = None
    if arm in ("graded_so2_so3_cay2_stab", "graded_so3_qk_only"):
        reps = _build_all_faithful_a5_representations()
        words = _shortest_a5_words()
        autopsy = autopsy_trained_a5_model(model, reps, words)

    wall = round(time.time() - t0, 2)
    out = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "params": model.count_parameters(),
        "d_ff": model.d_ff,
        "metrics": metrics,
        "autopsy": autopsy,
        "wall_sec": wall,
    }
    extra = ""
    if autopsy is not None:
        b = autopsy["best_icosahedral_block"]
        extra = (
            f" | best_ico=L{b['layer']}H{b['so3_head']}B{b['block']}({b['ico_fit']['rep']},"
            f" all60_err={b['ico_fit']['all60_mean_angle_err_deg']:.2f}deg,"
            f" cayley={b['ico_fit']['cayley_table_hits_of_3600']}/3600,"
            f" disp={b['mean_prefix_dispersion_deg']:.2f}deg)"
        )
    print(
        f"[DONE] {arm:28s} s{seed} ({wall:5.1f}s) | L16={metrics['id_L16']:.4f} L48={metrics['ood_L48']:.4f} "
        f"L96={metrics['ood_L96']:.4f} L192={metrics['ood_L192']:.4f}{extra}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", type=str, nargs="+", default=[
        "graded_so2_so3_cay2_stab",
        "graded_so3_qk_only",
        "geope_additive_qkv",
        "pairwise_additive_qkv",
    ])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=str, default="results/v13_stage1_a5_icosahedral_autopsy.json")
    args = ap.parse_args()

    arms = list(args.arms)
    jobs = [(arm, s, args.steps, 64, 1024) for arm in arms for s in args.seeds]
    t0 = time.time()
    print(f"Launching {len(jobs)} matched {args.steps}-step A_5 jobs across {args.workers} CPU workers...", flush=True)
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        runs = list(ex.map(_train_and_autopsy_one, jobs))

    summary: Dict[str, Any] = {}
    for arm in arms:
        ar = [r for r in runs if r["arm"] == arm]
        s_arm: Dict[str, Any] = {"n_seeds": len(ar), "params": ar[0]["params"], "d_ff": ar[0]["d_ff"]}
        for k in ("id_L16", "ood_L48", "ood_L96", "ood_L192", "ood_L48_fill96"):
            vals = [r["metrics"][k] for r in ar]
            s_arm[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "per_seed": vals,
            }
        summary[arm] = s_arm

    payload = {
        "config": {"arms": arms, "seeds": args.seeds, "steps": args.steps, "batch_size": 64, "n_eval": 1024},
        "total_wall_sec": round(time.time() - t0, 2),
        "summary": summary,
        "runs": runs,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_p} (total {payload['total_wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
