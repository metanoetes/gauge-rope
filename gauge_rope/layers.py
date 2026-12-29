"""Core Non-Abelian Gauge Attention layers: quaternion Lie algebra, O(log T) parallel scan,
SU(2)_L / SO(3)+1 / SO(4) / Graded SO(2)+SO(3)+1 (Conformal Cayley) orthogonal fiber transport,
and unmodified FlashAttention helical damping.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Smooth Quaternion / SU(2) / SO(3) / SO(4) Algebra & O(log T) Scan
# ---------------------------------------------------------------------------


def quat_mul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Hamilton product p (*) q on trailing dimension of size 4: (w, x, y, z)."""
    p0, p1, p2, p3 = p.unbind(dim=-1)
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate q* = (w, -x, -y, -z) == inverse for unit quaternions."""
    q0, q1, q2, q3 = q.unbind(dim=-1)
    return torch.stack([q0, -q1, -q2, -q3], dim=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.sqrt((q * q).sum(dim=-1, keepdim=True).clamp(min=eps * eps))
    return q / norm


def quat_exp(omega: torch.Tensor) -> torch.Tensor:
    """Smooth C-infinity exponential map su(2) ~ R^3 -> SU(2) ~ S^3 (zero NaN grad at omega=0).

    exp(omega) = (cos(||omega||), (sin(||omega||) / ||omega||) * omega).
    """
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-6
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)

    cos_t = torch.where(
        small,
        1.0 - 0.5 * theta_sq + (theta_sq * theta_sq) / 24.0,
        torch.cos(theta),
    )
    sinc_t = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    )
    return torch.cat([cos_t, sinc_t * omega], dim=-1)


def quat_cayley2(omega: torch.Tensor) -> torch.Tensor:
    """Conformal quaternion Cayley / inverse-stereographic map su(2) -> SU(2) ([1/1] Pade of exp).

    U(omega) = Cay_H(omega/2) = (1 + omega/2)(1 - omega/2)^{-1}
             = ((1 - r^2/4)/(1 + r^2/4), omega/(1 + r^2/4)),  r = ||omega||.

    Zero trig/sqrt, exact unit norm identically, global Jacobian condition number kappa == 1.0,
    matches quat_exp(omega) to 2nd order at 0, and hits exact 180-deg SO(3) rotations (0, n_hat)
    at finite ||omega|| = 2 (since Ad: SU(2) -> SO(3) doubles the angle, inducing the squared
    SO(3) Cayley matrix R(U) = Cay_SO3([omega]_x / 2)^2 with pole pushed to 360-deg in SO(3)).
    """
    r_sq = (omega * omega).sum(dim=-1, keepdim=True)
    q_r2 = 0.25 * r_sq
    inv_denom = 1.0 / (1.0 + q_r2)
    w = (1.0 - q_r2) * inv_denom
    xyz = omega * inv_denom
    return torch.cat([w, xyz], dim=-1)


def log_quat_cayley(omega: torch.Tensor) -> torch.Tensor:
    """Smooth su(2) -> su(2) log of `quat_cayley2`: log(Cay_H(omega/2)) = (2*atan(r/2)/r) * omega.

    Satisfies `quat_exp(log_quat_cayley(omega)) == quat_cayley2(omega)` identically for all omega,
    with C-infinity Taylor expansion `1 - r^2/12 + r^4/80` near 0 (zero 0/0 NaN gradients) and
    identical conformal radial self-damping Jacobian `1 / (1 + r^2/4)`. Used by the GeoPE-Additive
    commutative Lie-algebra baseline (`G_t = exp(sum_{s<=t} log_quat_cayley(omega_s))`).
    """
    r_sq = (omega * omega).sum(dim=-1, keepdim=True)
    small = r_sq < 1e-6
    safe_sq = torch.where(small, torch.ones_like(r_sq), r_sq)
    r = torch.sqrt(safe_sq)
    scale = torch.where(
        small,
        1.0 - r_sq / 12.0 + (r_sq * r_sq) / 80.0,
        2.0 * torch.atan(0.5 * r) / r,
    )
    return scale * omega


class _FastQuatScanFn(torch.autograd.Function):
    """Exact O(log T) forward + exact O(T) Lie-group Im-projected reverse-cumsum backward."""

    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[2]
        g = quat_normalize(u)
        step = 1
        while step < T:
            g_hi = quat_normalize(quat_mul(g[:, :, step:], g[:, :, :-step]))
            g = torch.cat([g[:, :, :step], g_hi], dim=2)
            step <<= 1
        ctx.save_for_backward(u, g)
        return g

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor):
        u_in, g = ctx.saved_tensors
        # Project G_s* (*) dG_s onto pure imaginary su(2) to remove radial drift from per-step normalization
        terms = quat_mul(quat_conj(g), grad_g)
        terms_im = torch.cat([torch.zeros_like(terms[..., :1]), terms[..., 1:]], dim=-1)
        s_rev = torch.flip(torch.cumsum(torch.flip(terms_im, dims=[2]), dim=2), dims=[2])
        adj = quat_mul(g, s_rev)

        ident = torch.zeros_like(g[:, :, :1])
        ident[..., 0] = 1.0
        g_prev = torch.cat([ident, g[:, :, :-1]], dim=2)
        du_unit = quat_mul(adj, quat_conj(g_prev))

        u_norm_sq = (u_in * u_in).sum(dim=-1, keepdim=True).clamp(min=1e-16)
        u_norm = torch.sqrt(u_norm_sq)
        u_hat = u_in / u_norm
        du = (du_unit - (du_unit * u_hat).sum(dim=-1, keepdim=True) * u_hat) / u_norm
        return du


def parallel_quat_scan(u: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) Kogge-Stone associative prefix product on unit quaternions with O(T) Lie backward.

    Computes G_0 = u_0, G_t = u_t (*) G_{t-1} = u_t (*) ... (*) u_0 along dim=2 (time).
    Renormalizes to unit norm per doubling step for zero floating-point drift.

    Args:
        u: (B, H, T, B4, 4) unit step quaternions.
    Returns:
        g: (B, H, T, B4, 4) cumulative causal unit quaternions.
    """
    return _FastQuatScanFn.apply(u)


def sequential_quat_reference(u: torch.Tensor) -> torch.Tensor:
    """O(T) step-by-step reference implementation for unit-testing parallel_quat_scan."""
    T = u.shape[2]
    u_n = quat_normalize(u)
    outs = [u_n[:, :, 0]]
    cur = u_n[:, :, 0]
    for t in range(1, T):
        cur = quat_normalize(quat_mul(u_n[:, :, t], cur))
        outs.append(cur)
    return torch.stack(outs, dim=2)


def quat_act_so3(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """SO(3) + 1 conjugation action T_g(v) = g (*) v (*) g*.

    Preserves channel 0 identically (NoPE lane) and applies exact 3D globe rotation
    on channels (1, 2, 3) with fixed axis along Im(g).
    """
    return quat_mul(quat_mul(g, v), quat_conj(g))


def quat_act_so4(g_left: torch.Tensor, g_right: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Full SO(4) = (SU(2)_L x SU(2)_R)/Z_2 action T_{(g_L, g_R)}(v) = g_L (*) v (*) g_R*."""
    return quat_mul(quat_mul(g_left, v), quat_conj(g_right))


# ---------------------------------------------------------------------------
# 1b. Smooth Double-Cayley SO(5) (Containing O(4) and S_5) & O(log T) Scan
# ---------------------------------------------------------------------------

_SO5_UPPER_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (1, 4),
    (2, 3),
    (2, 4),
    (3, 4),
)


def so5_cayley2(a: torch.Tensor) -> torch.Tensor:
    """Smooth C-infinity Double-Cayley map so(5) ~ R^10 -> SO(5) (connected, det == +1, pole-free).

    Phi(A) = Cay(A/2)^2 = [(I_5 + A/2)^{-1} (I_5 - A/2)]^2.
    Because A is skew-symmetric, I_5 + A/2 has eigenvalues 1 + i*mu (|.| >= 1, always invertible),
    Phi(A) is strictly orthogonal with det == +1, and exact 180-deg involutions diag(R_ref, -1)
    representing every transposition in S_5 subset O(4) subset SO(5) are hit at finite ||A/2|| == 1.
    """
    orig_dtype = a.dtype
    af = a.float() if a.dtype in (torch.bfloat16, torch.float16) else a
    half_a = 0.5 * af
    B = torch.zeros(af.shape[:-1] + (5, 5), dtype=af.dtype, device=af.device)
    for k, (i, j) in enumerate(_SO5_UPPER_PAIRS):
        v = half_a[..., k]
        B[..., i, j] = v
        B[..., j, i] = -v
    eye = torch.eye(5, dtype=af.dtype, device=af.device)
    C = torch.linalg.solve(eye + B, eye - B)
    U = torch.matmul(C, C)
    return U.to(dtype=orig_dtype)


class _FastOrthScanFn(torch.autograd.Function):
    """Exact O(log T) Kogge-Stone prefix product on SO(d) with O(T) Lie-algebra reverse-cumsum backward."""

    @staticmethod
    def forward(ctx, u: torch.Tensor) -> torch.Tensor:
        T = u.shape[2]
        d = u.shape[-1]
        eye = torch.eye(d, dtype=u.dtype, device=u.device)
        g = u
        step = 1
        while step < T:
            g_hi = torch.matmul(g[:, :, step:], g[:, :, :-step])
            # Single Newton-Schulz orthogonalization step keeps ||G^T G - I|| ~ eps_mach
            g_hi = 0.5 * torch.matmul(g_hi, 3.0 * eye - torch.matmul(g_hi.transpose(-1, -2), g_hi))
            g = torch.cat([g[:, :, :step], g_hi], dim=2)
            step <<= 1
        ctx.save_for_backward(g)
        return g

    @staticmethod
    def backward(ctx, grad_g: torch.Tensor):
        (g,) = ctx.saved_tensors
        d = g.shape[-1]
        m = torch.matmul(g.transpose(-1, -2), grad_g)
        m_skew = 0.5 * (m - m.transpose(-1, -2))
        s_rev = torch.flip(torch.cumsum(torch.flip(m_skew, dims=[2]), dim=2), dims=[2])
        eye = torch.eye(d, dtype=g.dtype, device=g.device).expand_as(g[:, :, :1])
        g_prev = torch.cat([eye, g[:, :, :-1]], dim=2)
        du = torch.matmul(torch.matmul(g, s_rev), g_prev.transpose(-1, -2))
        return du


def parallel_orth_scan(u: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) causal prefix product G_0 = U_0, G_t = U_t @ G_{t-1} on SO(d) along dim=2."""
    return _FastOrthScanFn.apply(u)


def sequential_orth_reference(u: torch.Tensor) -> torch.Tensor:
    """O(T) step-by-step reference implementation for unit-testing parallel_orth_scan."""
    T = u.shape[2]
    cur = u[:, :, 0]
    outs = [cur]
    for t in range(1, T):
        cur = torch.matmul(u[:, :, t], cur)
        outs.append(cur)
    return torch.stack(outs, dim=2)


def orth_act_5d_in_8d(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply SO(5) + 1^3 action on trailing 8D block: ch 0..2 NoPE invariant, ch 3..7 rotated by G."""
    v_nope = v[..., :3]
    v_rot = torch.matmul(g, v[..., 3:].unsqueeze(-1)).squeeze(-1)
    return torch.cat([v_nope, v_rot], dim=-1)


def gated_deltanet_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32 causal Gated DeltaNet recurrence with beta in (0, 2) (Householder reflections).

    S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * (S_{t-1} @ k_t)) @ k_t^T
    o_t = S_t @ q_t

    Args:
        q, k, v: (B, H, T, Dh) tensors.
        alpha, beta: (B, H, T) scalar per-head gates (alpha in (0, 1), beta in (0, 2)).
    Returns:
        out: (B, H, T, Dh) tensor in q.dtype.
    """
    orig_dtype = q.dtype
    B, H, T, Dh = q.shape
    qf = q.float()
    kf = k.float()
    vf = v.float()
    af = alpha.float().unsqueeze(-1)  # (B, H, T, 1)
    bf = beta.float().unsqueeze(-1)   # (B, H, T, 1)

    q_steps = qf.unbind(dim=2)
    k_steps = kf.unbind(dim=2)
    v_steps = vf.unbind(dim=2)
    a_steps = af.unbind(dim=2)
    b_steps = bf.unbind(dim=2)

    S = torch.zeros((B, H, Dh, Dh), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        kt = k_steps[t]  # (B, H, Dh)
        vt = v_steps[t]  # (B, H, Dh)
        qt = q_steps[t]  # (B, H, Dh)
        at = a_steps[t]  # (B, H, 1)
        bt = b_steps[t]  # (B, H, 1)

        sk = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)  # (B, H, Dh)
        delta = vt - at * sk
        S = at.unsqueeze(-1) * S + (bt * delta).unsqueeze(-1) * kt.unsqueeze(-2)
        ot = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)  # (B, H, Dh)
        outs.append(ot)

    return torch.stack(outs, dim=2).to(dtype=orig_dtype)


def deltaproduct2_recurrence(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    beta1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    beta2: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32 causal 2-reflection DeltaProduct recurrence (Siems et al., NeurIPS 2025, n_h = 2).

    At each token t, applies exponential decay alpha_t in (0, 1) followed by two sequential
    rank-1 generalized Householder delta updates (beta_{t,1}, beta_{t,2} in (0, 2)):
        S <- alpha_t * S
        S <- S + beta_{t,1} * (v_{t,1} - S @ k_{t,1}) @ k_{t,1}^T
        S <- S + beta_{t,2} * (v_{t,2} - S @ k_{t,2}) @ k_{t,2}^T
        o_t = S @ q_t

    Because every SO(3) rotation factors as a product of two Householder reflections (Cartan-Dieudonne),
    n_h = 2 strictly extends rank-1 Gated DeltaNet to rotational subgroups including A_5.
    """
    orig_dtype = q.dtype
    B, H, T, Dh = q.shape
    qf = q.float()
    k1f, v1f = k1.float(), v1.float()
    k2f, v2f = k2.float(), v2.float()
    af = alpha.float().unsqueeze(-1)
    b1f = beta1.float().unsqueeze(-1)
    b2f = beta2.float().unsqueeze(-1)

    q_steps = qf.unbind(dim=2)
    k1_steps, v1_steps = k1f.unbind(dim=2), v1f.unbind(dim=2)
    k2_steps, v2_steps = k2f.unbind(dim=2), v2f.unbind(dim=2)
    a_steps = af.unbind(dim=2)
    b1_steps, b2_steps = b1f.unbind(dim=2), b2f.unbind(dim=2)

    S = torch.zeros((B, H, Dh, Dh), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(T):
        S = a_steps[t].unsqueeze(-1) * S
        # Reflection 1
        k1t = k1_steps[t]
        sk1 = torch.matmul(S, k1t.unsqueeze(-1)).squeeze(-1)
        S = S + (b1_steps[t] * (v1_steps[t] - sk1)).unsqueeze(-1) * k1t.unsqueeze(-2)
        # Reflection 2
        k2t = k2_steps[t]
        sk2 = torch.matmul(S, k2t.unsqueeze(-1)).squeeze(-1)
        S = S + (b2_steps[t] * (v2_steps[t] - sk2)).unsqueeze(-1) * k2t.unsqueeze(-2)
        ot = torch.matmul(S, q_steps[t].unsqueeze(-1)).squeeze(-1)
        outs.append(ot)

    return torch.stack(outs, dim=2).to(dtype=orig_dtype)


def path_attention_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    log_forget: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact causal PaTH Attention (Yang et al., NeurIPS 2025, arXiv:2505.16381).

    Computes exact data-dependent accumulated Householder transformations on Q/K (unrotated V):
        H_j = I - beta_j * w_j w_j^T    (||w_j|| = 1, beta_j in (0, 2))
        s_{t,s} = (1 / sqrt(d_h)) * q_t^T (prod_{j=s+1}^{t} H_j) k_s  [+ sum_{j=s+1}^{t} log_forget_j]
        o_t = sum_{s <= t} softmax_s(s_{t,s}) v_s

    Mathematically identical to the blockwise FlashAttention PaTH kernel without matrix inversions.
    """
    orig_dtype = q.dtype
    B, H, T, Dh = q.shape
    scale = 1.0 / math.sqrt(Dh)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    wf = w.float()
    bf = beta.float()  # (B, H, T)
    fg = torch.cumsum(log_forget.float(), dim=-1) if log_forget is not None else None  # (B, H, T) <= 0

    k_state: Optional[torch.Tensor] = None  # running transformed keys (B, H, t+1, Dh)
    outs = []
    for t in range(T):
        kt = kf[:, :, t : t + 1, :]  # (B, H, 1, Dh)
        if k_state is None:
            k_state = kt
        else:
            wt = wf[:, :, t : t + 1, :]                 # (B, H, 1, Dh)
            bt = bf[:, :, t : t + 1].unsqueeze(-1)      # (B, H, 1, 1)
            # Apply H_t = I - beta_t w_t w_t^T to all prior keys s < t
            proj = (k_state * wt).sum(dim=-1, keepdim=True)
            k_state = k_state - (bt * proj) * wt
            k_state = torch.cat([k_state, kt], dim=2)

        qt = qf[:, :, t : t + 1, :]  # (B, H, 1, Dh)
        scores = (qt * k_state).sum(dim=-1) * scale  # (B, H, t+1)
        if fg is not None:
            scores = scores + (fg[:, :, t : t + 1] - fg[:, :, : t + 1])
        weights = torch.softmax(scores, dim=-1)  # (B, H, t+1)
        ot = torch.einsum("bhs,bhsd->bhd", weights, vf[:, :, : t + 1, :])
        outs.append(ot)

    return torch.stack(outs, dim=2).to(dtype=orig_dtype)


def pairwise_additive_so3_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_u: torch.Tensor,
    clock: torch.Tensor,
    lambdas: torch.Tensor,
    query_chunk: int = 32,
) -> torch.Tensor:
    """Exact O(T^2) prefix-canceling commutative SO(3)+1 diagnostic attention.

    For every causal pair (t, s) with s <= t, forms the exact interval Lie-algebra sum
        Delta_{t,s} = sum_{j=s+1}^{t} log_u_j   (exact shared-prefix cancellation, order-insensitive inside (s, t])
        H_{t,s} = quat_exp(Delta_{t,s}) in SU(2)
    and computes exact rotated scores and covariantly rotated values:
        score_{t,s} = <q_t, T_{H_{t,s}} k_s> / sqrt(d_h) - lambda_h (c_t - c_s)
        o_t = sum_{s <= t} softmax_s(score_{t,s}) T_{H_{t,s}} v_s.
    """
    orig_dtype = q.dtype
    B, H, T, Dh = q.shape
    B4 = Dh // 4
    scale = 1.0 / math.sqrt(Dh)

    qf = q.float().reshape(B, H, T, B4, 4)
    kf = k.float().reshape(B, H, T, B4, 4)
    vf = v.float().reshape(B, H, T, B4, 4)
    cum_log = torch.cumsum(log_u.float(), dim=2)  # (B, H, T, B4, 3)
    clk = clock.float()                           # (B, H, T)
    lam = lambdas.float().view(1, H, 1, 1)

    outs = []
    for t0 in range(0, T, query_chunk):
        t1 = min(T, t0 + query_chunk)
        q_blk = qf[:, :, t0:t1]                              # (B, H, Q, B4, 4)
        k_pref = kf[:, :, :t1]                               # (B, H, K, B4, 4)
        v_pref = vf[:, :, :t1]                               # (B, H, K, B4, 4)

        # Delta_{t,s} = cum_log[t] - cum_log[s] = sum_{j=s+1}^t log_u[j]
        delta = cum_log[:, :, t0:t1].unsqueeze(3) - cum_log[:, :, :t1].unsqueeze(2)  # (B, H, Q, K, B4, 3)
        h_ts = quat_exp(delta)                                                       # (B, H, Q, K, B4, 4)

        k_rot = quat_act_so3(h_ts, k_pref.unsqueeze(2))                              # (B, H, Q, K, B4, 4)
        scores = (q_blk.unsqueeze(3) * k_rot).sum(dim=(-1, -2)) * scale              # (B, H, Q, K)
        scores = scores - lam * (clk[:, :, t0:t1].unsqueeze(3) - clk[:, :, :t1].unsqueeze(2))

        q_idx = torch.arange(t0, t1, device=q.device).view(1, 1, t1 - t0, 1)
        k_idx = torch.arange(0, t1, device=q.device).view(1, 1, 1, t1)
        scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
        weights = torch.softmax(scores, dim=-1)                                      # (B, H, Q, K)

        v_rot = quat_act_so3(h_ts, v_pref.unsqueeze(2))                              # (B, H, Q, K, B4, 4)
        o_blk = (weights.unsqueeze(-1).unsqueeze(-1) * v_rot).sum(dim=3).reshape(B, H, t1 - t0, Dh)
        outs.append(o_blk)

    return torch.cat(outs, dim=2).to(dtype=orig_dtype)


# ---------------------------------------------------------------------------
# 2. Paper-1 Primitives (EMA Scan, 2D RoPE, Unmodified FlashAttention Helix)
# ---------------------------------------------------------------------------


def parallel_ema_scan(u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) Kogge-Stone associative parallel prefix scan for causal linear EMA."""
    T = u.shape[2]
    s = (1.0 - gamma) * u
    a = gamma.expand(u.shape[0], u.shape[1], T, 1)
    step = 1
    while step < T:
        s_prev = s[:, :, :-step, :]
        a_prev = a[:, :, :-step, :]
        s_hi = a[:, :, step:, :] * s_prev + s[:, :, step:, :]
        a_hi = a[:, :, step:, :] * a_prev
        s = torch.cat([s[:, :, :step, :], s_hi], dim=2)
        a = torch.cat([a[:, :, :step, :], a_hi], dim=2)
        step <<= 1
    return s


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D planar rotations R(phi) across paired last-dimension channels."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


def flash_spiral_sdpa(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    clock: torch.Tensor,
    lambdas: torch.Tensor,
    q_anchor: Optional[torch.Tensor] = None,
    k_anchor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """100% unmodified is_causal=True SDPA with exact -lambda_h * (C_m - C_n) helical damping
    and optional write-once persistent anchor channel `+ q_anchor_{t} * k_anchor_{s}`."""
    _, H, _, D = q_rot.shape
    has_anchor = (q_anchor is not None) and (k_anchor is not None)
    extra = 3 if has_anchor else 2
    D_aug = D + extra
    scale_fix = math.sqrt(D_aug / D)
    s = D_aug ** 0.25

    lam = lambdas.view(1, H, 1, 1)
    c = clock.unsqueeze(-1)
    ones = torch.full_like(c, s)

    if has_anchor:
        assert q_anchor is not None and k_anchor is not None
        q_aug = torch.cat(
            [q_rot * scale_fix, -lam * c * s, ones, q_anchor * math.sqrt(D_aug)], dim=-1
        )
        k_aug = torch.cat([k_rot, ones, lam * c * s, k_anchor], dim=-1)
    else:
        q_aug = torch.cat([q_rot * scale_fix, -lam * c * s, ones], dim=-1)
        k_aug = torch.cat([k_rot, ones, lam * c * s], dim=-1)
    v_pad = F.pad(v_rot, (0, extra), value=0.0)

    out_aug = F.scaled_dot_product_attention(q_aug, k_aug, v_pad, is_causal=True)
    return out_aug[..., :D]


class EMANoveltyGate(nn.Module):
    """Per-head causal EMA cosine-novelty gate producing g_t in [0, 1)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_gate: int,
        max_gamma: float = 0.88,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_gate = d_gate
        self.max_gamma = max_gamma
        self.u_proj = nn.Linear(d_model, n_heads * d_gate, bias=False)

        hi = min(0.85, max_gamma * 0.92)
        if n_heads == 1:
            init_gammas = torch.tensor([0.55])
        else:
            init_gammas = torch.linspace(0.20, hi, steps=n_heads)
        scaled_init = (init_gammas / max_gamma).clamp(1e-3, 1.0 - 1e-3)
        self.gamma_logit = nn.Parameter(torch.log(scaled_init / (1.0 - scaled_init)))

        target_kappa = math.atanh(0.60)
        init_alpha = math.log(math.exp(target_kappa) - 1.0)
        self.alpha = nn.Parameter(torch.full((n_heads,), init_alpha))

    def get_gammas(self) -> torch.Tensor:
        return self.max_gamma * torch.sigmoid(self.gamma_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        u = self.u_proj(x).view(B, T, self.n_heads, self.d_gate).transpose(1, 2)
        u = F.normalize(u, p=2.0, dim=-1, eps=1e-8)
        gamma = self.get_gammas().view(1, self.n_heads, 1, 1)

        if T <= 512:
            idx = torch.arange(T, device=u.device)
            dt = (idx.view(T, 1) - 1 - idx.view(1, T)).to(u.dtype)
            strict_lower = (idx.view(T, 1) > idx.view(1, T)).view(1, 1, T, T)
            log_g = torch.log(gamma.clamp(min=1e-7))
            w = torch.where(
                strict_lower,
                (1.0 - gamma) * torch.exp(log_g * dt.clamp(min=0.0).view(1, 1, T, T)),
                torch.zeros(1, self.n_heads, T, T, dtype=u.dtype, device=u.device),
            )
            s_prev = torch.matmul(w, u)
        else:
            s = parallel_ema_scan(u, gamma)
            zero_s = torch.zeros(B, self.n_heads, 1, self.d_gate, dtype=u.dtype, device=u.device)
            s_prev = torch.cat([zero_s, s[:, :, :-1, :]], dim=2)

        s_norm = s_prev * torch.rsqrt((s_prev * s_prev).sum(dim=-1, keepdim=True) + 1e-6)
        cos_sim = (u * s_norm).sum(dim=-1)
        novelty = (1.0 - cos_sim).clamp(min=0.0, max=2.0)

        kappa = F.softplus(self.alpha).view(1, self.n_heads, 1)
        return torch.tanh(kappa * novelty)


# ---------------------------------------------------------------------------
# 3. Unified Causal Attention Module (Paper-1, Uniform Gauge, Controls & Graded Fiber)
# ---------------------------------------------------------------------------


class CausalGaugeAttentionArm(nn.Module):
    """Unified causal multi-head attention covering Paper-1 baselines, uniform 4D Gauge arms,
    the per-block Abelian SO(2) control, and the Role-Split Graded Fiber (SO(2) + zero-base SO(3)+1, Cayley2).
    """

    VALID_ARMS = (
        "standard_rope",
        "standard_nope",
        "paper1_so2_helical",
        "so4_qk_only",
        "su2_left_qkv",
        "so3_globe_qkv",
        "so4_twin_qkv",
        "per_block_so2_qkv",
        "graded_so2_so3_cay2",
        "graded_so2_so3_cay2_stab",
        "graded_so2_so3_cay2_fixed_sink",
        "graded_so2_so3_cay2_anchor",
        "graded_so2_so3_cay2_ssmax",
        "graded_so2_so3_cay2_larmor",
        "cope_baseline",
        "liere_1d",
        "so3_rope_static",
        "geope_additive_qkv",
        "pairwise_additive_qkv",
        "graded_so3_qk_only",
        "path_attn_qk",
        "graded_124m_mixed",
        "graded_124m_nope_na",
        "graded_124m_pure_na",
        "graded_4role_hybrid",
        "graded_so2_so5_cay2",
        "gated_deltanet",
        "deltaproduct2",
        "gdn_attn_head_hybrid",
        "gdn_nope_head_hybrid",
        "deltaproduct2_nope_head_hybrid",
    )

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        arm: str,
        rope_base: float = 500.0,
    ) -> None:
        super().__init__()
        if arm not in self.VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {self.VALID_ARMS}")
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 4 == 0, "d_head must be divisible by 4 for 4D gauge blocks"
        self.n_blocks = self.d_head // 4
        self.arm = arm
        self.rope_base = rope_base

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        if arm == "paper1_so2_helical":
            # Exact Paper 1 v2_spiral_qkv setup (total EMA proj = d_model)
            d_gate = max(4, d_model // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=d_gate, max_gamma=0.88)
            init_lams = (
                torch.logspace(math.log10(0.0005), math.log10(0.08), steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.005])
            )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

        elif arm in ("so4_qk_only", "su2_left_qkv", "so3_globe_qkv", "so4_twin_qkv"):
            # Compact EMA novelty gate (total EMA dim = d_model // 2, independent of n_heads)
            d_gate = max(4, (d_model // 2) // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=d_gate, max_gamma=0.88)

            # Role-adaptive floor eps_h in (0, 1): spans filler-pausing EMA (~0.02) to move-counting (~0.85)
            if n_heads == 1:
                init_eps = torch.tensor([0.05])
            else:
                init_eps = torch.tensor([0.02, 0.12, 0.40, 0.85]) if n_heads == 4 else torch.linspace(0.02, 0.85, n_heads)
            self.eps_logit = nn.Parameter(torch.log(init_eps / (1.0 - init_eps)))

            # Helical anti-aliasing damping (includes near-zero global tracker head for long A5/stack chains)
            init_lams = (
                torch.logspace(math.log10(0.0005), math.log10(0.08), steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.005])
            )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

            # Per-block Lie algebra generator in su(2) ~ R^3 (or su(2) x su(2) ~ R^6 for SO(4))
            self.is_so4 = arm in ("so4_qk_only", "so4_twin_qkv")
            n_axes = 6 if self.is_so4 else 3
            self.omega_proj = nn.Linear(d_model, n_heads * self.n_blocks * n_axes, bias=False)
            nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

            # Learnable base spin initialized along i-axis so SO(4) strictly nests Paper 1's SO(2)^2 at step 0
            base = torch.zeros(n_heads, self.n_blocks, n_axes, dtype=torch.float32)
            theta_even = inv_freq[0::2]  # (n_blocks,)
            theta_odd = inv_freq[1::2]   # (n_blocks,)
            if self.is_so4:
                alpha_i = 0.5 * (theta_odd + theta_even)
                beta_i = 0.5 * (theta_odd - theta_even)
                base[:, :, 0] = alpha_i.unsqueeze(0)
                base[:, :, 3] = beta_i.unsqueeze(0)
            elif arm == "so3_globe_qkv":
                base[:, :, 0] = (0.5 * theta_even).unsqueeze(0)
            else:
                base[:, :, 0] = theta_even.unsqueeze(0)
            self.omega_base = nn.Parameter(base)

        elif arm == "per_block_so2_qkv":
            # Exact Abelian control for Gate G3: independent per-plane content-dependent SO(2) angles
            # (matches per-block degrees of freedom of gauge arms with strictly zero commutators [A, B] == 0).
            d_gate = max(4, (d_model // 2) // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=d_gate, max_gamma=0.88)
            if n_heads == 1:
                init_eps = torch.tensor([0.05])
            else:
                init_eps = torch.tensor([0.02, 0.12, 0.40, 0.85]) if n_heads == 4 else torch.linspace(0.02, 0.85, n_heads)
            self.eps_logit = nn.Parameter(torch.log(init_eps / (1.0 - init_eps)))
            init_lams = (
                torch.logspace(math.log10(0.0005), math.log10(0.08), steps=n_heads)
                if n_heads > 1
                else torch.tensor([0.005])
            )
            self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))
            self.n_planes = self.d_head // 2
            self.omega_proj = nn.Linear(d_model, n_heads * self.n_planes, bias=False)
            nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))
            self.omega_base = nn.Parameter(inv_freq.unsqueeze(0).expand(n_heads, self.n_planes).clone())

        elif arm == "cope_baseline":
            # Contextual Position Embedding (Golovneva et al., NeurIPS 2024):
            # Per-head content-gated reverse cumulative causal positions p_ij = sum_{k=j}^i sigma(q_i . k_j / sqrt(d_h))
            # linearly interpolated into learned position embeddings e[p_ij].
            self.cope_npos_max = 64
            self.cope_pos_emb = nn.Parameter(
                torch.randn(1, n_heads, self.d_head, self.cope_npos_max) * 0.02
            )

        elif arm == "liere_1d":
            # Canonical 1D LieRE (Ostmeier et al., ICML 2025):
            # Per-head learned dense skew-symmetric generator A_h in so(d_head), R_{h,t} = exp(t * A_h) on Q/K.
            tri_i, tri_j = torch.triu_indices(self.d_head, self.d_head, offset=1)
            self.register_buffer("_liere_i", tri_i, persistent=False)
            self.register_buffer("_liere_j", tri_j, persistent=False)
            n_skew = int(tri_i.numel())
            init_a = torch.zeros(n_heads, self.d_head, self.d_head, dtype=torch.float32)
            # Non-strawman init: match RoPE 2x2 superdiagonal frequencies + small dense off-block coupling
            for k in range(self.d_head // 2):
                init_a[:, 2 * k, 2 * k + 1] = inv_freq[k]
            init_skew = init_a[:, tri_i, tri_j] + 0.01 * float(inv_freq.mean().item()) * torch.randn(n_heads, n_skew)
            self.liere_skew = nn.Parameter(init_skew)

        elif arm == "so3_rope_static":
            # Static 1D SO(3)-RoPE / QuatRoPE baseline (Libner et al., 2026; Zhou et al., CVPR 2026):
            # Learned static 3D rotation axis/frequency per (head, 4D block), G_t = exp(t * w_{h,b}) on Q/K only.
            init_w = torch.zeros(n_heads, self.n_blocks, 3, dtype=torch.float32)
            theta_even = inv_freq[0::2]
            init_w[:, :, 0] = (0.5 * theta_even).unsqueeze(0)
            init_w[:, :, 1:3] = 0.02 * (0.5 * theta_even).view(1, self.n_blocks, 1) * torch.randn(
                n_heads, self.n_blocks, 2
            )
            self.so3_static_omega = nn.Parameter(init_w)

        elif arm in (
            "graded_so2_so3_cay2",
            "graded_so2_so3_cay2_stab",
            "graded_so2_so3_cay2_fixed_sink",
            "graded_so2_so3_cay2_anchor",
            "graded_so2_so3_cay2_ssmax",
            "graded_so2_so3_cay2_larmor",
            "geope_additive_qkv",
            "pairwise_additive_qkv",
            "graded_so3_qk_only",
        ) or (
            arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid")
            and n_heads < 4
        ):
            # Role-Split Graded Fiber + Conformal Quaternion Cayley (quat_cayley2):
            # - When n_heads >= 2: first half of heads = pure Paper-1 Abelian SO(2) (hard-zero eps=0, full
            #   inv_freq spectrum, zero a_raw noise -> exact G4 bandpass!); second half = pure zero-base
            #   SO(3)+1 (omega_base == 0, zero Larmor precession, unattenuated O(1) quat_cayley2).
            # - For graded_so2_so3_cay2_larmor: adds fixed positional base frequency omega_base = (0.5*theta_b, 0, 0)
            #   to omega_na to empirically test Remark 1 (Larmor collapse back to U(1)).
            # - For geope_additive_qkv: replaces non-Abelian product scan with commutative Lie-algebra sum
            #   G_t = exp(sum_{s<=t} log_quat_cayley(omega_s)) (content-gated GeoPE baseline).
            # - For pairwise_additive_qkv: exact O(T^2) prefix-canceling commutative diagnostic
            #   H_{t,s} = exp(sum_{j=s+1}^t log_quat_cayley(omega_j)) on Q/K/V.
            # - For graded_so3_qk_only: applies our non-Abelian quaternion scan strictly to Role-2 Q/K only
            #   (leaving Role-2 V and Output unrotated to isolate covariant Value transport).
            # - When n_heads == 1: intra-head block-graded (B4//4 Abelian SO(2) blocks with hard-zero eps=0
            #   + remaining 3*B4//4 pure zero-base SO(3)+1 blocks with quat_cayley2).
            # - For *_stab (and graded_124m_mixed fallback): slow non-Abelian head bounds damping via
            #   lam_slow_na = 0.002 * sigmoid(spiral_eta_slow) (init 0.0005) to prevent early decay drift.
            self._cap_slow_na_lam = arm not in ("graded_so2_so3_cay2", "graded_so2_so3_cay2_larmor")
            self._use_larmor_base = arm == "graded_so2_so3_cay2_larmor"
            self._use_geope_additive = arm == "geope_additive_qkv"
            self._use_pairwise_additive = arm == "pairwise_additive_qkv"
            self._use_so3_qk_only = arm == "graded_so3_qk_only"
            self._use_fixed_sink = arm == "graded_so2_so3_cay2_fixed_sink"
            self._use_persistent_anchor = arm == "graded_so2_so3_cay2_anchor"
            self._use_ssmax = arm == "graded_so2_so3_cay2_ssmax"
            d_gate = max(8, d_model // n_heads) if n_heads >= 2 else max(16, (d_model // 2) // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=d_gate, max_gamma=0.88)

            if n_heads >= 2:
                self.graded_mode = "head"
                self.n_ab_heads = n_heads // 2
                self.n_na_heads = n_heads - self.n_ab_heads
                self.b_ab = self.n_blocks
                self.b_na = self.n_blocks

                # Independent slow-to-fast fog span for BOTH Abelian and Non-Abelian head groups
                lams_ab = (
                    torch.logspace(math.log10(0.0008), math.log10(0.025), steps=self.n_ab_heads)
                    if self.n_ab_heads > 1
                    else torch.tensor([0.002])
                )
                lams_na = (
                    torch.logspace(math.log10(0.0005), math.log10(0.040), steps=self.n_na_heads)
                    if self.n_na_heads > 1
                    else torch.tensor([0.0008])
                )
                if self._cap_slow_na_lam:
                    eta_ab = torch.log(torch.expm1(lams_ab))
                    eta_na_slow = torch.tensor([math.log(0.25 / 0.75)], dtype=torch.float32)  # 0.002*0.25 = 0.0005
                    if self.n_na_heads > 1:
                        eta_na_rest = torch.log(torch.expm1(lams_na[1:]))
                        init_eta = torch.cat([eta_ab, eta_na_slow, eta_na_rest], dim=0)
                    else:
                        init_eta = torch.cat([eta_ab, eta_na_slow], dim=0)
                    self.spiral_eta = nn.Parameter(init_eta)
                else:
                    init_lams = torch.cat([lams_ab, lams_na], dim=0)
                    self.spiral_eta = nn.Parameter(torch.log(torch.expm1(init_lams)))

                # Hard-zero eps=0 on Abelian heads; learnable role-split eps ONLY on Non-Abelian heads
                if self.n_na_heads == 1:
                    init_eps_na = torch.tensor([0.25])
                elif self.n_na_heads == 2:
                    init_eps_na = torch.tensor([0.15, 0.85])
                else:
                    init_eps_na = torch.linspace(0.10, 0.85, steps=self.n_na_heads)
                self.eps_logit = nn.Parameter(torch.log(init_eps_na / (1.0 - init_eps_na)))

                # Pure zero-base SO(3)+1 Lie generator on non-Abelian heads ONLY (half the scan chains!)
                self.omega_proj = nn.Linear(d_model, self.n_na_heads * self.n_blocks * 3, bias=False)
                nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

                if self._use_persistent_anchor:
                    # Learned content-key persistent anchor inside unmodified SDPA (zero t==0 hard-coding!)
                    self.anchor_proj = nn.Linear(d_model, self.n_na_heads, bias=True)
                    nn.init.normal_(self.anchor_proj.weight, mean=0.0, std=0.02)
                    nn.init.constant_(self.anchor_proj.bias, 0.0)
                    # softplus(anchor_beta_raw) = 1.0 at init (exact log(1+t) dilution exponent, freely learnable)
                    init_b = math.log(math.expm1(1.0))
                    self.anchor_beta_raw = nn.Parameter(torch.full((self.n_na_heads,), init_b))
                elif self._use_ssmax:
                    # Learned query log(1+t) temperature scaling (SSMax, 1 scalar/head)
                    init_s = math.log(math.expm1(0.20))
                    self.ssmax_raw = nn.Parameter(torch.full((self.n_na_heads,), init_s))
            else:
                self.graded_mode = "block"
                self.n_ab_heads = 1
                self.n_na_heads = 1
                self.b_ab = max(1, self.n_blocks // 4)
                self.b_na = self.n_blocks - self.b_ab
                self.d_ab = self.b_ab * 4
                self.d_na = self.b_na * 4

                ab_inv_freq = 1.0 / (
                    rope_base ** (torch.arange(0, self.d_ab, 2, dtype=torch.float32) / self.d_ab)
                )
                self.register_buffer("ab_inv_freq", ab_inv_freq, persistent=False)

                if self._cap_slow_na_lam:
                    self.spiral_eta = nn.Parameter(torch.tensor([math.log(0.25 / 0.75)], dtype=torch.float32))
                else:
                    self.spiral_eta = nn.Parameter(torch.log(torch.expm1(torch.tensor([0.005]))))
                self.eps_logit = nn.Parameter(torch.log(torch.tensor([0.05]) / 0.95))
                self.omega_proj = nn.Linear(d_model, self.b_na * 3, bias=False)
                nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

                if self._use_persistent_anchor:
                    self.anchor_proj = nn.Linear(d_model, 1, bias=True)
                    nn.init.normal_(self.anchor_proj.weight, mean=0.0, std=0.02)
                    nn.init.constant_(self.anchor_proj.bias, 0.0)
                    self.anchor_beta_raw = nn.Parameter(torch.full((1,), math.log(math.expm1(1.0))))
                elif self._use_ssmax:
                    self.ssmax_raw = nn.Parameter(torch.full((1,), math.log(math.expm1(0.20))))

        elif arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid"):
            # Role-Split 124M Mirror, Head-Purity, & Unified 4-Role Hybrid (for n_heads >= 4):
            # - h=0..n_vault-1: Pure NoPE Vault (Phi=0, lambda=0, zero clock, zero rotation).
            # - h=n_vault..n_vault+n_abelian-1: Pure Paper-1 Abelian SO(2) (hard-zero eps=0, lam_init=0.002).
            # - Remaining n_graded heads:
            #     * graded_124m_mixed  : intra-head 50% SO(2) + 50% zero-base SO(3)+1 (b_na = n_blocks // 2)
            #     * graded_124m_nope_na: intra-head 50% NoPE  + 50% zero-base SO(3)+1 (exact same b_na, isolates SO(2) wrap!)
            #     * graded_124m_pure_na: 100% pure zero-base SO(3)+1 QKV+Out (b_na = n_blocks, zero intra-head SO(2))
            #     * graded_4role_hybrid: 100% pure zero-base SO(3)+1 with head 0 (slow capped lam) = QKV+Out
            #                            and remaining graded head(s) (fast) = SO(3) Q/K-only (unrotated V/Out)
            assert n_heads >= 4
            self.graded_mode = "mixed_124m"
            self.n_vault = 1 if n_heads == 4 else max(1, n_heads // 4)
            self.n_graded = 2 if n_heads == 4 else max(2, n_heads // 2)
            self.n_abelian = n_heads - self.n_vault - self.n_graded
            self.n_active = self.n_abelian + self.n_graded
            self.n_gr_qkv = 1 if arm == "graded_4role_hybrid" else self.n_graded
            if arm in ("graded_124m_pure_na", "graded_4role_hybrid"):
                self.b_ab = 0
                self.b_na = self.n_blocks
            else:
                self.b_ab = self.n_blocks // 2
                self.b_na = self.n_blocks - self.b_ab
            self.d_ab = self.b_ab * 4
            self.d_na = self.b_na * 4

            d_gate = max(8, d_model // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, self.n_active, d_gate=d_gate, max_gamma=0.88)

            lams_ab = (
                torch.logspace(math.log10(0.0008), math.log10(0.025), steps=self.n_abelian)
                if self.n_abelian > 1
                else torch.tensor([0.002])
            )
            lams_gr = (
                torch.logspace(math.log10(0.0005), math.log10(0.040), steps=self.n_graded)
                if self.n_graded > 1
                else torch.tensor([0.0005])
            )
            eta_ab = torch.log(torch.expm1(lams_ab))
            eta_gr_slow = torch.tensor([math.log(0.25 / 0.75)], dtype=torch.float32)  # 0.002*0.25 = 0.0005
            if self.n_graded > 1:
                eta_gr_rest = torch.log(torch.expm1(lams_gr[1:]))
                init_eta = torch.cat([eta_ab, eta_gr_slow, eta_gr_rest], dim=0)
            else:
                init_eta = torch.cat([eta_ab, eta_gr_slow], dim=0)
            self.spiral_eta = nn.Parameter(init_eta)

            if self.n_graded == 1:
                init_eps_na = torch.tensor([0.25])
            elif self.n_graded == 2:
                init_eps_na = torch.tensor([0.15, 0.85])
            else:
                init_eps_na = torch.linspace(0.10, 0.85, steps=self.n_graded)
            self.eps_logit = nn.Parameter(torch.log(init_eps_na / (1.0 - init_eps_na)))

            self.omega_proj = nn.Linear(d_model, self.n_graded * self.b_na * 3, bias=False)
            nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

        elif arm == "graded_so2_so5_cay2":
            # Connected SO(5) supset O(4) Graded Fiber (Double-Cayley, exact 180-deg reflections for S_5):
            # - n_heads >= 2: first half pure Paper-1 Abelian SO(2) (hard-zero eps=0); second half pure zero-base
            #   SO(5) + 1^3 on 8D blocks (so5_cayley2 + O(log T) orthogonal prefix scan), bounded slow lam <= 0.002.
            # - n_heads == 1: intra-head block-graded (d_ab = 16 SO(2) + remaining 8D blocks SO(5) + 1^3).
            assert self.d_head % 8 == 0, "graded_so2_so5_cay2 requires d_head divisible by 8"
            self._cap_slow_na_lam = True
            self.n_blocks_8 = self.d_head // 8
            d_gate = max(8, d_model // n_heads) if n_heads >= 2 else max(16, (d_model // 2) // n_heads)
            self.ema_gate = EMANoveltyGate(d_model, n_heads, d_gate=d_gate, max_gamma=0.88)

            if n_heads >= 2:
                self.graded_mode = "head"
                self.n_ab_heads = n_heads // 2
                self.n_na_heads = n_heads - self.n_ab_heads
                self.b_na_8 = self.n_blocks_8

                lams_ab = (
                    torch.logspace(math.log10(0.0008), math.log10(0.025), steps=self.n_ab_heads)
                    if self.n_ab_heads > 1
                    else torch.tensor([0.002])
                )
                lams_na = (
                    torch.logspace(math.log10(0.0005), math.log10(0.040), steps=self.n_na_heads)
                    if self.n_na_heads > 1
                    else torch.tensor([0.0008])
                )
                eta_ab = torch.log(torch.expm1(lams_ab))
                eta_na_slow = torch.tensor([math.log(0.25 / 0.75)], dtype=torch.float32)
                if self.n_na_heads > 1:
                    init_eta = torch.cat([eta_ab, eta_na_slow, torch.log(torch.expm1(lams_na[1:]))], dim=0)
                else:
                    init_eta = torch.cat([eta_ab, eta_na_slow], dim=0)
                self.spiral_eta = nn.Parameter(init_eta)

                if self.n_na_heads == 1:
                    init_eps_na = torch.tensor([0.25])
                elif self.n_na_heads == 2:
                    init_eps_na = torch.tensor([0.15, 0.85])
                else:
                    init_eps_na = torch.linspace(0.10, 0.85, steps=self.n_na_heads)
                self.eps_logit = nn.Parameter(torch.log(init_eps_na / (1.0 - init_eps_na)))

                self.omega_proj = nn.Linear(d_model, self.n_na_heads * self.b_na_8 * 10, bias=False)
                nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))
            else:
                self.graded_mode = "block"
                self.n_ab_heads = 1
                self.n_na_heads = 1
                self.b_ab_8 = max(1, self.n_blocks_8 // 4)
                self.b_na_8 = self.n_blocks_8 - self.b_ab_8
                self.d_ab = self.b_ab_8 * 8
                self.d_na = self.b_na_8 * 8
                ab_inv_freq = 1.0 / (
                    rope_base ** (torch.arange(0, self.d_ab, 2, dtype=torch.float32) / self.d_ab)
                )
                self.register_buffer("ab_inv_freq", ab_inv_freq, persistent=False)
                self.spiral_eta = nn.Parameter(torch.tensor([math.log(0.25 / 0.75)], dtype=torch.float32))
                self.eps_logit = nn.Parameter(torch.log(torch.tensor([0.05]) / 0.95))
                self.omega_proj = nn.Linear(d_model, self.b_na_8 * 10, bias=False)
                nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

        elif arm == "gated_deltanet":
            # Authentic Gated DeltaNet (Yang et al., ICLR 2025) with depthwise causal ShortConv1d(4)
            # on Q, K, V + negative-eigenvalue beta in (0, 2) (Grazzi et al., 2025) so
            # S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T expresses exact Householder reflections.
            self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.k_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.v_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)

            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.alpha_proj.bias, 3.0)  # sigmoid(3.0) ~ 0.953 long-range memory

            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, 0.0)   # 2*sigmoid(0.0) = 1.0 exact delta rule, up to 2.0 Householder

        elif arm in ("gdn_attn_head_hybrid", "gdn_nope_head_hybrid"):
            # Authentic Head-Split Hybrid:
            # - n_heads >= 2: H_attn = H//2 Softmax Attention heads (RoPE or pure NoPE) + H_gdn ShortConv4 GDN heads.
            # - n_heads == 1: intra-head half-channel hybrid (Dh//2 Softmax + Dh//2 ShortConv4 GDN).
            self.hybrid_use_rope = arm == "gdn_attn_head_hybrid"
            if n_heads >= 2:
                self.hybrid_mode = "head"
                self.n_attn_heads = n_heads // 2
                self.n_gdn_heads = n_heads - self.n_attn_heads
                d_gdn = self.n_gdn_heads * self.d_head
            else:
                self.hybrid_mode = "channel"
                self.n_attn_heads = 1
                self.n_gdn_heads = 1
                self.d_attn = self.d_head // 2
                self.d_gdn = self.d_head - self.d_attn
                d_gdn = self.d_gdn
                attn_inv_freq = 1.0 / (
                    rope_base ** (torch.arange(0, self.d_attn, 2, dtype=torch.float32) / self.d_attn)
                )
                self.register_buffer("attn_inv_freq", attn_inv_freq, persistent=False)

            self.q_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.k_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.v_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)

            self.alpha_proj = nn.Linear(d_model, self.n_gdn_heads, bias=True)
            nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.alpha_proj.bias, 3.0)

            self.beta_proj = nn.Linear(d_model, self.n_gdn_heads, bias=True)
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, 0.0)

        elif arm == "path_attn_qk":
            # Faithful PaTH Attention (Yang et al., NeurIPS 2025, arXiv:2505.16381):
            # Accumulated data-dependent Householder transformations on Q/K (unrotated V)
            # with ShortConv4 on Householder directions w_t and beta_t in (0, 2) + optional forget gate.
            self.w_proj = nn.Linear(d_model, d_model, bias=False)
            self.w_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, 0.0)  # 2*sigmoid(0) = 1.0, range (0, 2)
            self.forget_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.forget_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.forget_proj.bias, 4.0)  # logsigmoid(4.0) ~ -0.018 gentle decay

        elif arm == "deltaproduct2":
            # Faithful 2-reflection DeltaProduct (Siems et al., NeurIPS 2025, n_h = 2):
            # Two consecutive Householder delta steps per token (capable of expressing SO(3) / A_5).
            self.kv2_proj = nn.Linear(d_model, 2 * d_model, bias=False)
            self.q_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.k1_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.v1_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.k2_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
            self.v2_conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)

            self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.alpha_proj.bias, 3.0)

            self.beta_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, 0.0)

        elif arm == "deltaproduct2_nope_head_hybrid":
            # 2:2 Head-Split Hybrid (or 50/50 channel-split when n_heads == 1):
            # H//2 pure NoPE Softmax attention heads + H//2 2-reflection DeltaProduct heads
            if n_heads >= 2:
                self.dp_hybrid_mode = "head"
                self.n_attn_heads = n_heads // 2
                self.n_gdn_heads = n_heads - self.n_attn_heads
                d_gdn = self.n_gdn_heads * self.d_head
            else:
                self.dp_hybrid_mode = "channel"
                self.n_attn_heads = 1
                self.n_gdn_heads = 1
                self.d_attn = self.d_head // 2
                self.d_gdn = self.d_head - self.d_attn
                d_gdn = self.d_gdn
            self.kv2_proj = nn.Linear(d_model, 2 * d_gdn, bias=False)
            self.q_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.k1_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.v1_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.k2_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)
            self.v2_conv = nn.Conv1d(d_gdn, d_gdn, kernel_size=4, padding=3, groups=d_gdn)

            self.alpha_proj = nn.Linear(d_model, self.n_gdn_heads, bias=True)
            nn.init.normal_(self.alpha_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.alpha_proj.bias, 3.0)

            self.beta_proj = nn.Linear(d_model, 2 * self.n_gdn_heads, bias=True)
            nn.init.normal_(self.beta_proj.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.beta_proj.bias, 0.0)

    def get_epsilons(self) -> Optional[torch.Tensor]:
        if hasattr(self, "eps_logit"):
            if self.arm in (
                "graded_so2_so3_cay2",
                "graded_so2_so3_cay2_stab",
                "graded_so2_so3_cay2_fixed_sink",
                "graded_so2_so3_cay2_anchor",
                "graded_so2_so3_cay2_ssmax",
                "graded_so2_so3_cay2_larmor",
                "geope_additive_qkv",
                "pairwise_additive_qkv",
                "graded_so3_qk_only",
                "graded_so2_so5_cay2",
            ) or (
                self.arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid")
                and self.graded_mode != "mixed_124m"
            ):
                if self.graded_mode == "head":
                    return torch.cat(
                        [torch.zeros(self.n_ab_heads, device=self.eps_logit.device), torch.sigmoid(self.eps_logit)],
                        dim=0,
                    )
                return torch.sigmoid(self.eps_logit)
            if (
                self.arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid")
                and self.graded_mode == "mixed_124m"
            ):
                zeros = torch.zeros(self.n_vault + self.n_abelian, device=self.eps_logit.device)
                return torch.cat([zeros, torch.sigmoid(self.eps_logit)], dim=0)
            return torch.sigmoid(self.eps_logit)
        return None

    def get_lambdas(self) -> Optional[torch.Tensor]:
        """Return `(H,)` helical damping rates respecting bounded slow non-Abelian heads and zero-lambda Vault heads."""
        if not hasattr(self, "spiral_eta"):
            return None
        if (
            self.arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid")
            and self.graded_mode == "mixed_124m"
        ):
            lam_vault = torch.zeros(self.n_vault, device=self.spiral_eta.device, dtype=self.spiral_eta.dtype)
            lam_ab = F.softplus(self.spiral_eta[: self.n_abelian])
            lam_gr_slow = 0.002 * torch.sigmoid(self.spiral_eta[self.n_abelian : self.n_abelian + 1])
            parts = [lam_vault, lam_ab, lam_gr_slow]
            if self.n_graded > 1:
                parts.append(F.softplus(self.spiral_eta[self.n_abelian + 1 :]))
            return torch.cat(parts, dim=0)
        if getattr(self, "_cap_slow_na_lam", False):
            if self.graded_mode == "head":
                lam_ab = F.softplus(self.spiral_eta[: self.n_ab_heads])
                lam_na_slow = 0.002 * torch.sigmoid(self.spiral_eta[self.n_ab_heads : self.n_ab_heads + 1])
                parts = [lam_ab, lam_na_slow]
                if self.n_na_heads > 1:
                    parts.append(F.softplus(self.spiral_eta[self.n_ab_heads + 1 :]))
                return torch.cat(parts, dim=0)
            return 0.002 * torch.sigmoid(self.spiral_eta)
        return F.softplus(self.spiral_eta)

    def _compute_gauge_states(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, B4 = self.n_heads, self.n_blocks

        g_ema = self.ema_gate(x)  # (B, H, T)
        eps = torch.sigmoid(self.eps_logit).view(1, H, 1)
        g_eff = eps + (1.0 - eps) * g_ema  # (B, H, T) in (0, 1]
        fog_clock = torch.cumsum(g_ema, dim=-1)  # monotonic novelty fog clock

        n_axes = 6 if self.is_so4 else 3
        a_raw = self.omega_proj(x).view(B, T, H, B4, n_axes).permute(0, 2, 1, 3, 4)  # (B, H, T, B4, n_axes)
        omega_full = g_eff.unsqueeze(-1).unsqueeze(-1) * (self.omega_base.view(1, H, 1, B4, n_axes) + a_raw)

        if self.is_so4:
            u_l = quat_exp(omega_full[..., :3])
            u_r = quat_exp(omega_full[..., 3:])
            g_l = parallel_quat_scan(u_l)
            g_r = parallel_quat_scan(u_r)
            return g_l, g_r, fog_clock, g_eff, omega_full
        else:
            u_l = quat_exp(omega_full)
            g_l = parallel_quat_scan(u_l)
            return g_l, None, fog_clock, g_eff, omega_full

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = x.shape
        H, Dh, B4 = self.n_heads, self.d_head, self.n_blocks
        qkv_raw = self.qkv(x)
        qkv = qkv_raw.view(B, T, 3, H, Dh)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        diag: Optional[Dict[str, torch.Tensor]] = {} if return_diagnostics else None

        if self.arm == "standard_rope":
            pos = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T, 1)
            angles = pos * self.inv_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        elif self.arm == "standard_nope":
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        elif self.arm == "paper1_so2_helical":
            g = self.ema_gate(x)
            clock = torch.cumsum(g, dim=-1)
            angles = clock.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos, sin = torch.cos(angles), torch.sin(angles)
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            v_rot = apply_rotary(v, cos, -sin)
            lambdas = F.softplus(self.spiral_eta)
            attn_out = flash_spiral_sdpa(q, k, v_rot, clock, lambdas)
            attn_out = apply_rotary(attn_out, cos, sin)
            if diag is not None:
                diag["g"] = g.detach()
                diag["clock"] = clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()

        elif self.arm == "per_block_so2_qkv":
            g_ema = self.ema_gate(x)  # (B, H, T)
            eps = torch.sigmoid(self.eps_logit).view(1, H, 1)
            g_eff = eps + (1.0 - eps) * g_ema
            fog_clock = torch.cumsum(g_ema, dim=-1)

            a_raw = self.omega_proj(x).view(B, T, H, self.n_planes).permute(0, 2, 1, 3)  # (B, H, T, Dh/2)
            dphi = g_eff.unsqueeze(-1) * (self.omega_base.view(1, H, 1, self.n_planes) + a_raw)
            angles = torch.cumsum(dphi, dim=2)
            cos, sin = torch.cos(angles), torch.sin(angles)

            q_t = apply_rotary(q, cos, sin)
            k_t = apply_rotary(k, cos, sin)
            v_t = apply_rotary(v, cos, -sin)
            lambdas = F.softplus(self.spiral_eta)
            attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)
            attn_out = apply_rotary(attn_raw, cos, sin)
            if diag is not None:
                diag["g_eff"] = g_eff.detach()
                diag["fog_clock"] = fog_clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()
                diag["eps"] = torch.sigmoid(self.eps_logit).detach()

        elif self.arm == "cope_baseline":
            # Exact CoPE (Golovneva et al., NeurIPS 2024): O(T^2) reverse-cumulative gated causal position bias
            scale = 1.0 / math.sqrt(Dh)
            logits = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)
            future_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            gates = torch.sigmoid(logits).masked_fill(future_mask, 0.0)
            pos = gates.flip(-1).cumsum(-1).flip(-1)
            pos = pos.clamp(max=float(self.cope_npos_max - 1))
            pos_ceil = pos.ceil().long()
            pos_floor = pos.floor().long()
            w_ceil = pos - pos_floor.to(pos.dtype)
            w_floor = 1.0 - w_ceil
            e_logits = torch.matmul(q, self.cope_pos_emb)  # (B, H, T, npos_max)
            pos_bias = w_ceil * e_logits.gather(-1, pos_ceil) + w_floor * e_logits.gather(-1, pos_floor)
            attn_logits = (logits + pos_bias).masked_fill(future_mask, float("-inf"))
            attn_weights = F.softmax(attn_logits, dim=-1)
            attn_out = torch.matmul(attn_weights, v)
            if diag is not None:
                diag["cope_pos_mean"] = pos.masked_fill(future_mask, 0.0).mean().detach()

        elif self.arm == "liere_1d":
            # Canonical 1D LieRE: dense skew-symmetric A_h in so(d_h), R_{h,t} = exp(t * A_h) on Q/K
            A = torch.zeros((H, Dh, Dh), device=x.device, dtype=torch.float32)
            A[:, self._liere_i, self._liere_j] = self.liere_skew.float()
            A[:, self._liere_j, self._liere_i] = -self.liere_skew.float()
            pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, T, 1, 1)
            R = torch.matrix_exp(pos * A.unsqueeze(1)).to(q.dtype)  # (H, T, Dh, Dh), orthogonal
            q_rot = torch.einsum("htde,bhte->bhtd", R, q)
            k_rot = torch.einsum("htde,bhte->bhtd", R, k)
            attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
            if diag is not None:
                diag["liere_skew_norm"] = A.norm().detach()

        elif self.arm == "so3_rope_static":
            # Static 1D SO(3)-RoPE / QuatRoPE: G_{h,b,t} = exp(t * w_{h,b}) on Q/K only
            pos = torch.arange(T, device=x.device, dtype=torch.float32).view(1, 1, T, 1, 1)
            g = quat_exp(pos * self.so3_static_omega.float().view(1, H, 1, B4, 3)).to(q.dtype)
            g_inv = quat_conj(g)
            q_rot = quat_act_so3(g_inv, q.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
            k_rot = quat_act_so3(g_inv, k.reshape(B, H, T, B4, 4)).reshape(B, H, T, Dh)
            attn_out = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True)
            if diag is not None:
                diag["so3_static_omega_norm"] = self.so3_static_omega.norm().detach()

        elif self.arm in (
            "graded_so2_so3_cay2",
            "graded_so2_so3_cay2_stab",
            "graded_so2_so3_cay2_fixed_sink",
            "graded_so2_so3_cay2_anchor",
            "graded_so2_so3_cay2_ssmax",
            "graded_so2_so3_cay2_larmor",
            "geope_additive_qkv",
            "pairwise_additive_qkv",
            "graded_so3_qk_only",
        ) or (
            self.arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid")
            and self.graded_mode != "mixed_124m"
        ):
            g_ema = self.ema_gate(x)  # (B, H, T)
            fog_clock = torch.cumsum(g_ema, dim=-1)
            lambdas = self.get_lambdas()
            assert lambdas is not None

            if self.graded_mode == "head":
                H_ab, H_na = self.n_ab_heads, self.n_na_heads

                # 1. Abelian SO(2) heads (0..H_ab-1): pure zero-floor Paper-1 EMA helical odometer
                clk_ab = fog_clock[:, :H_ab]
                ang_ab = clk_ab.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
                cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
                q_ab = apply_rotary(q[:, :H_ab], cos_ab, sin_ab)
                k_ab = apply_rotary(k[:, :H_ab], cos_ab, sin_ab)
                v_ab = apply_rotary(v[:, :H_ab], cos_ab, -sin_ab)

                # 2. Pure Zero-Base SO(3)+1 heads (H_ab..H-1): omega_base == 0 (or fixed Larmor base for ablation)
                eps_na = torch.sigmoid(self.eps_logit).view(1, H_na, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
                a_na = self.omega_proj(x).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
                omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
                if getattr(self, "_use_larmor_base", False):
                    larmor_base = torch.zeros((1, 1, 1, B4, 3), device=x.device, dtype=omega_na.dtype)
                    larmor_base[..., 0] = 0.5 * self.inv_freq[0::2].to(omega_na.dtype).view(1, 1, 1, B4)
                    omega_na = omega_na + larmor_base

                if getattr(self, "_use_pairwise_additive", False):
                    # Exact O(T^2) prefix-canceling commutative diagnostic on Role-2 heads
                    attn_raw_ab = flash_spiral_sdpa(q_ab, k_ab, v_ab, clk_ab, lambdas[:H_ab])
                    out_ab = apply_rotary(attn_raw_ab, cos_ab, sin_ab)
                    log_u_na = log_quat_cayley(omega_na)
                    out_na = pairwise_additive_so3_attention(
                        q[:, H_ab:], k[:, H_ab:], v[:, H_ab:], log_u_na, fog_clock[:, H_ab:], lambdas[H_ab:]
                    )
                    attn_out = torch.cat([out_ab, out_na], dim=1)
                else:
                    if getattr(self, "_use_geope_additive", False):
                        # Commutative Lie-algebra sum (GeoPE geometric-mean baseline, dropping [A, B])
                        g_l = quat_exp(torch.cumsum(log_quat_cayley(omega_na), dim=2))
                    else:
                        u_na = quat_cayley2(omega_na)
                        g_l = parallel_quat_scan(u_na)
                    g_l_inv = quat_conj(g_l)

                    q_na = quat_act_so3(g_l_inv, q[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
                    k_na = quat_act_so3(g_l_inv, k[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
                    if getattr(self, "_use_so3_qk_only", False):
                        v_na = v[:, H_ab:]
                    else:
                        v_na = quat_act_so3(g_l_inv, v[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)

                    q_anc: Optional[torch.Tensor] = None
                    k_anc: Optional[torch.Tensor] = None
                    if getattr(self, "_use_ssmax", False):
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na.dtype)).view(1, 1, T, 1)
                        s_na = F.softplus(self.ssmax_raw).to(q_na.dtype).view(1, H_na, 1, 1)
                        q_na = q_na * (1.0 + s_na * log_t)
                    elif getattr(self, "_use_fixed_sink", False):
                        # Zero-learning fixed positional sink at t=0: q_anc(t) = log(1+t), k_anc(j) = 1[j == 0] (+0 params)
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na.dtype)).view(1, 1, T, 1)
                        q_anc_na = log_t.expand(B, H_na, T, 1)
                        k_anc_na = torch.zeros((B, H_na, T, 1), device=x.device, dtype=k_na.dtype)
                        k_anc_na[:, :, 0, :] = 1.0
                        zeros_ab = torch.zeros((B, H_ab, T, 1), device=x.device, dtype=q_na.dtype)
                        q_anc = torch.cat([zeros_ab, q_anc_na], dim=1)
                        k_anc = torch.cat([zeros_ab, k_anc_na], dim=1)
                    elif getattr(self, "_use_persistent_anchor", False):
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_na.dtype)).view(1, 1, T, 1)
                        beta_na = F.softplus(self.anchor_beta_raw).to(q_na.dtype).view(1, H_na, 1, 1)
                        q_anc_na = (beta_na * log_t).expand(B, H_na, T, 1)
                        k_anc_na = torch.sigmoid(self.anchor_proj(x)).transpose(1, 2).unsqueeze(-1).to(k_na.dtype)
                        zeros_ab = torch.zeros((B, H_ab, T, 1), device=x.device, dtype=q_na.dtype)
                        q_anc = torch.cat([zeros_ab, q_anc_na], dim=1)
                        k_anc = torch.cat([zeros_ab, k_anc_na], dim=1)

                    # Single unified unmodified SDPA call across all H heads
                    q_t = torch.cat([q_ab, q_na], dim=1)
                    k_t = torch.cat([k_ab, k_na], dim=1)
                    v_t = torch.cat([v_ab, v_na], dim=1)
                    attn_raw = flash_spiral_sdpa(
                        q_t, k_t, v_t, fog_clock, lambdas, q_anchor=q_anc, k_anchor=k_anc
                    )

                    out_ab = apply_rotary(attn_raw[:, :H_ab], cos_ab, sin_ab)
                    if getattr(self, "_use_so3_qk_only", False):
                        out_na = attn_raw[:, H_ab:]
                    else:
                        out_na = quat_act_so3(g_l, attn_raw[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
                    attn_out = torch.cat([out_ab, out_na], dim=1)

                if diag is not None:
                    diag["g_ema"] = g_ema.detach()
                    diag["g_eff"] = torch.cat([g_ema[:, :H_ab], g_na], dim=1).detach()
                    diag["fog_clock"] = fog_clock.detach()
                    diag["spiral_lambdas"] = lambdas.detach()
                    diag["eps"] = torch.cat(
                        [torch.zeros(H_ab, device=x.device), torch.sigmoid(self.eps_logit)], dim=0
                    ).detach()
                    diag["i_axis_mag"] = omega_na[..., 0].abs().mean().detach()
                    diag["jk_nonabelian_mag"] = omega_na[..., 1:3].abs().mean().detach()
                    diag["omega_na"] = omega_na.detach()
            else:
                # Single-head intra-head block-graded mode: [0:d_ab] = pure SO(2), [d_ab:Dh] = pure zero-base SO(3)+1
                d_ab, b_na = self.d_ab, self.b_na
                ang_ab = fog_clock.unsqueeze(-1) * self.ab_inv_freq.view(1, 1, 1, -1)
                cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
                q_ab = apply_rotary(q[..., :d_ab], cos_ab, sin_ab)
                k_ab = apply_rotary(k[..., :d_ab], cos_ab, sin_ab)
                v_ab = apply_rotary(v[..., :d_ab], cos_ab, -sin_ab)

                eps_na = torch.sigmoid(self.eps_logit).view(1, H, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema
                a_na = self.omega_proj(x).view(B, T, H, b_na, 3).permute(0, 2, 1, 3, 4)
                omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
                if getattr(self, "_use_larmor_base", False):
                    larmor_base = torch.zeros((1, 1, 1, b_na, 3), device=x.device, dtype=omega_na.dtype)
                    larmor_base[..., 0] = 0.5 * self.inv_freq[0::2][:b_na].to(omega_na.dtype).view(1, 1, 1, b_na)
                    omega_na = omega_na + larmor_base
                if getattr(self, "_use_pairwise_additive", False):
                    out_ab = apply_rotary(flash_spiral_sdpa(q_ab, k_ab, v_ab, fog_clock, lambdas), cos_ab, sin_ab)
                    out_na = pairwise_additive_so3_attention(
                        q[..., d_ab:], k[..., d_ab:], v[..., d_ab:], log_quat_cayley(omega_na), fog_clock, lambdas
                    )
                    attn_out = torch.cat([out_ab, out_na], dim=-1)
                else:
                    if getattr(self, "_use_geope_additive", False):
                        g_l = quat_exp(torch.cumsum(log_quat_cayley(omega_na), dim=2))
                    else:
                        u_na = quat_cayley2(omega_na)
                        g_l = parallel_quat_scan(u_na)
                    g_l_inv = quat_conj(g_l)

                    q_na = quat_act_so3(g_l_inv, q[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)
                    k_na = quat_act_so3(g_l_inv, k[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)
                    if getattr(self, "_use_so3_qk_only", False):
                        v_na = v[..., d_ab:]
                    else:
                        v_na = quat_act_so3(g_l_inv, v[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)

                    q_t = torch.cat([q_ab, q_na], dim=-1)
                    k_t = torch.cat([k_ab, k_na], dim=-1)
                    v_t = torch.cat([v_ab, v_na], dim=-1)
                    q_anc_b: Optional[torch.Tensor] = None
                    k_anc_b: Optional[torch.Tensor] = None
                    if getattr(self, "_use_ssmax", False):
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_t.dtype)).view(1, 1, T, 1)
                        s_na = F.softplus(self.ssmax_raw).to(q_t.dtype).view(1, H, 1, 1)
                        q_t = q_t * (1.0 + s_na * log_t)
                    elif getattr(self, "_use_fixed_sink", False):
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_t.dtype)).view(1, 1, T, 1)
                        q_anc_b = log_t.expand(B, H, T, 1)
                        k_anc_b = torch.zeros((B, H, T, 1), device=x.device, dtype=k_t.dtype)
                        k_anc_b[:, :, 0, :] = 1.0
                    elif getattr(self, "_use_persistent_anchor", False):
                        log_t = torch.log1p(torch.arange(T, device=x.device, dtype=q_t.dtype)).view(1, 1, T, 1)
                        beta_na = F.softplus(self.anchor_beta_raw).to(q_t.dtype).view(1, H, 1, 1)
                        q_anc_b = (beta_na * log_t).expand(B, H, T, 1)
                        k_anc_b = torch.sigmoid(self.anchor_proj(x)).transpose(1, 2).unsqueeze(-1).to(k_t.dtype)
                    attn_raw = flash_spiral_sdpa(
                        q_t, k_t, v_t, fog_clock, lambdas, q_anchor=q_anc_b, k_anchor=k_anc_b
                    )

                    out_ab = apply_rotary(attn_raw[..., :d_ab], cos_ab, sin_ab)
                    if getattr(self, "_use_so3_qk_only", False):
                        out_na = attn_raw[..., d_ab:]
                    else:
                        out_na = quat_act_so3(g_l, attn_raw[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)
                    attn_out = torch.cat([out_ab, out_na], dim=-1)

                if diag is not None:
                    diag["g_ema"] = g_ema.detach()
                    diag["g_eff"] = g_na.detach()
                    diag["fog_clock"] = fog_clock.detach()
                    diag["spiral_lambdas"] = lambdas.detach()
                    diag["eps"] = torch.sigmoid(self.eps_logit).detach()
                    diag["i_axis_mag"] = omega_na[..., 0].abs().mean().detach()
                    diag["jk_nonabelian_mag"] = omega_na[..., 1:3].abs().mean().detach()

        elif self.arm in ("graded_124m_mixed", "graded_124m_nope_na", "graded_124m_pure_na", "graded_4role_hybrid"):
            # Role-Split 124M Mirror, Head-Purity, & Unified 4-Role Hybrid:
            # [Vault NoPE | Pure Abelian SO(2) | Graded heads (mixed SO(2)+SO(3), NoPE+SO(3), pure SO(3), or 1 QKV + 1 Q/K-only)]
            n_v, n_ab, n_gr = self.n_vault, self.n_abelian, self.n_graded
            h_gr_start = n_v + n_ab
            d_ab, d_na, b_na = self.d_ab, self.d_na, self.b_na
            use_gr_so2 = (self.arm == "graded_124m_mixed") and (d_ab > 0)
            n_gr_qkv = getattr(self, "n_gr_qkv", n_gr)

            g_act = self.ema_gate(x)  # (B, n_active, T)
            clk_act = torch.cumsum(g_act, dim=-1)
            clk_vault = torch.zeros((B, n_v, T), device=x.device, dtype=clk_act.dtype)
            fog_clock = torch.cat([clk_vault, clk_act], dim=1)  # (B, H, T)
            lambdas = self.get_lambdas()
            assert lambdas is not None

            # 1. Pure NoPE Vault heads (0..n_v-1): Phi = 0, lambda = 0
            q_v = q[:, :n_v]
            k_v = k[:, :n_v]
            v_v = v[:, :n_v]

            # 2. Pure Paper-1 Abelian SO(2) heads (n_v..h_gr_start-1): hard-zero eps = 0
            clk_ab = clk_act[:, :n_ab]
            ang_ab = clk_ab.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
            q_ab = apply_rotary(q[:, n_v:h_gr_start], cos_ab, sin_ab)
            k_ab = apply_rotary(k[:, n_v:h_gr_start], cos_ab, sin_ab)
            v_ab = apply_rotary(v[:, n_v:h_gr_start], cos_ab, -sin_ab)

            # 3. Graded heads (h_gr_start..H-1)
            g_gr_ema = g_act[:, n_ab:]
            clk_gr = clk_act[:, n_ab:]
            eps_na = torch.sigmoid(self.eps_logit).view(1, n_gr, 1)
            g_na = eps_na + (1.0 - eps_na) * g_gr_ema

            a_na = self.omega_proj(x).view(B, T, n_gr, b_na, 3).permute(0, 2, 1, 3, 4)
            omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
            u_na = quat_cayley2(omega_na)
            g_l = parallel_quat_scan(u_na)
            g_l_inv = quat_conj(g_l)

            q_gr_na = quat_act_so3(g_l_inv, q[:, h_gr_start:, :, d_ab:].reshape(B, n_gr, T, b_na, 4)).reshape(
                B, n_gr, T, d_na
            )
            k_gr_na = quat_act_so3(g_l_inv, k[:, h_gr_start:, :, d_ab:].reshape(B, n_gr, T, b_na, 4)).reshape(
                B, n_gr, T, d_na
            )
            if n_gr_qkv >= n_gr:
                v_gr_na = quat_act_so3(g_l_inv, v[:, h_gr_start:, :, d_ab:].reshape(B, n_gr, T, b_na, 4)).reshape(
                    B, n_gr, T, d_na
                )
            elif n_gr_qkv <= 0:
                v_gr_na = v[:, h_gr_start:, :, d_ab:]
            else:
                v_gr_rot = quat_act_so3(
                    g_l_inv[:, :n_gr_qkv], v[:, h_gr_start : h_gr_start + n_gr_qkv, :, d_ab:].reshape(B, n_gr_qkv, T, b_na, 4)
                ).reshape(B, n_gr_qkv, T, d_na)
                v_gr_raw = v[:, h_gr_start + n_gr_qkv :, :, d_ab:]
                v_gr_na = torch.cat([v_gr_rot, v_gr_raw], dim=1)

            if use_gr_so2:
                ang_gr_ab = clk_gr.unsqueeze(-1) * self.inv_freq[: d_ab // 2].view(1, 1, 1, -1)
                cos_gr_ab, sin_gr_ab = torch.cos(ang_gr_ab), torch.sin(ang_gr_ab)
                q_gr_ab = apply_rotary(q[:, h_gr_start:, :, :d_ab], cos_gr_ab, sin_gr_ab)
                k_gr_ab = apply_rotary(k[:, h_gr_start:, :, :d_ab], cos_gr_ab, sin_gr_ab)
                v_gr_ab = apply_rotary(v[:, h_gr_start:, :, :d_ab], cos_gr_ab, -sin_gr_ab)
                q_gr = torch.cat([q_gr_ab, q_gr_na], dim=-1)
                k_gr = torch.cat([k_gr_ab, k_gr_na], dim=-1)
                v_gr = torch.cat([v_gr_ab, v_gr_na], dim=-1)
            elif d_ab > 0:
                # graded_124m_nope_na: pure unrotated NoPE on ch 0..d_ab-1 (zero SO(2) wrap interference!)
                q_gr = torch.cat([q[:, h_gr_start:, :, :d_ab], q_gr_na], dim=-1)
                k_gr = torch.cat([k[:, h_gr_start:, :, :d_ab], k_gr_na], dim=-1)
                v_gr = torch.cat([v[:, h_gr_start:, :, :d_ab], v_gr_na], dim=-1)
            else:
                q_gr, k_gr, v_gr = q_gr_na, k_gr_na, v_gr_na

            q_t = torch.cat([q_v, q_ab, q_gr], dim=1)
            k_t = torch.cat([k_v, k_ab, k_gr], dim=1)
            v_t = torch.cat([v_v, v_ab, v_gr], dim=1)
            attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)

            out_v = attn_raw[:, :n_v]
            out_ab = apply_rotary(attn_raw[:, n_v:h_gr_start], cos_ab, sin_ab)
            out_gr_raw = attn_raw[:, h_gr_start:]
            if n_gr_qkv >= n_gr:
                out_gr_na = quat_act_so3(g_l, out_gr_raw[..., d_ab:].reshape(B, n_gr, T, b_na, 4)).reshape(
                    B, n_gr, T, d_na
                )
            elif n_gr_qkv <= 0:
                out_gr_na = out_gr_raw[..., d_ab:]
            else:
                out_gr_rot = quat_act_so3(
                    g_l[:, :n_gr_qkv], out_gr_raw[:, :n_gr_qkv, :, d_ab:].reshape(B, n_gr_qkv, T, b_na, 4)
                ).reshape(B, n_gr_qkv, T, d_na)
                out_gr_na = torch.cat([out_gr_rot, out_gr_raw[:, n_gr_qkv:, :, d_ab:]], dim=1)
            if use_gr_so2:
                out_gr_ab = apply_rotary(out_gr_raw[..., :d_ab], cos_gr_ab, sin_gr_ab)
                out_gr = torch.cat([out_gr_ab, out_gr_na], dim=-1)
            elif d_ab > 0:
                out_gr = torch.cat([out_gr_raw[..., :d_ab], out_gr_na], dim=-1)
            else:
                out_gr = out_gr_na
            attn_out = torch.cat([out_v, out_ab, out_gr], dim=1)

            if diag is not None:
                z_v = torch.zeros((B, n_v, T), device=x.device, dtype=g_act.dtype)
                diag["g_ema"] = torch.cat([z_v, g_act], dim=1).detach()
                diag["g_eff"] = torch.cat([z_v, g_act[:, :n_ab], g_na], dim=1).detach()
                diag["fog_clock"] = fog_clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()
                eps_full = self.get_epsilons()
                assert eps_full is not None
                diag["eps"] = eps_full.detach()
                diag["i_axis_mag"] = omega_na[..., 0].abs().mean().detach()
                diag["jk_nonabelian_mag"] = omega_na[..., 1:3].abs().mean().detach()
                diag["omega_na"] = omega_na.detach()

        elif self.arm == "graded_so2_so5_cay2":
            g_ema = self.ema_gate(x)  # (B, H, T)
            fog_clock = torch.cumsum(g_ema, dim=-1)
            lambdas = self.get_lambdas()
            assert lambdas is not None

            if self.graded_mode == "head":
                H_ab, H_na, B8 = self.n_ab_heads, self.n_na_heads, self.b_na_8

                clk_ab = fog_clock[:, :H_ab]
                ang_ab = clk_ab.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
                cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
                q_ab = apply_rotary(q[:, :H_ab], cos_ab, sin_ab)
                k_ab = apply_rotary(k[:, :H_ab], cos_ab, sin_ab)
                v_ab = apply_rotary(v[:, :H_ab], cos_ab, -sin_ab)

                eps_na = torch.sigmoid(self.eps_logit).view(1, H_na, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
                a_na = self.omega_proj(x).view(B, T, H_na, B8, 10).permute(0, 2, 1, 3, 4)
                omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
                u_na = so5_cayley2(omega_na)          # (B, H_na, T, B8, 5, 5)
                g_orth = parallel_orth_scan(u_na)     # (B, H_na, T, B8, 5, 5)
                g_inv = g_orth.transpose(-1, -2)

                q_na = orth_act_5d_in_8d(g_inv, q[:, H_ab:].reshape(B, H_na, T, B8, 8)).reshape(B, H_na, T, Dh)
                k_na = orth_act_5d_in_8d(g_inv, k[:, H_ab:].reshape(B, H_na, T, B8, 8)).reshape(B, H_na, T, Dh)
                v_na = orth_act_5d_in_8d(g_inv, v[:, H_ab:].reshape(B, H_na, T, B8, 8)).reshape(B, H_na, T, Dh)

                q_t = torch.cat([q_ab, q_na], dim=1)
                k_t = torch.cat([k_ab, k_na], dim=1)
                v_t = torch.cat([v_ab, v_na], dim=1)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)

                out_ab = apply_rotary(attn_raw[:, :H_ab], cos_ab, sin_ab)
                out_na = orth_act_5d_in_8d(g_orth, attn_raw[:, H_ab:].reshape(B, H_na, T, B8, 8)).reshape(B, H_na, T, Dh)
                attn_out = torch.cat([out_ab, out_na], dim=1)

                if diag is not None:
                    diag["g_ema"] = g_ema.detach()
                    diag["g_eff"] = torch.cat([g_ema[:, :H_ab], g_na], dim=1).detach()
                    diag["fog_clock"] = fog_clock.detach()
                    diag["spiral_lambdas"] = lambdas.detach()
                    diag["eps"] = torch.cat(
                        [torch.zeros(H_ab, device=x.device), torch.sigmoid(self.eps_logit)], dim=0
                    ).detach()
                    diag["so5_gen_mag"] = omega_na.abs().mean().detach()
            else:
                d_ab, b_na_8 = self.d_ab, self.b_na_8
                ang_ab = fog_clock.unsqueeze(-1) * self.ab_inv_freq.view(1, 1, 1, -1)
                cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
                q_ab = apply_rotary(q[..., :d_ab], cos_ab, sin_ab)
                k_ab = apply_rotary(k[..., :d_ab], cos_ab, sin_ab)
                v_ab = apply_rotary(v[..., :d_ab], cos_ab, -sin_ab)

                eps_na = torch.sigmoid(self.eps_logit).view(1, H, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema
                a_na = self.omega_proj(x).view(B, T, H, b_na_8, 10).permute(0, 2, 1, 3, 4)
                omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
                u_na = so5_cayley2(omega_na)
                g_orth = parallel_orth_scan(u_na)
                g_inv = g_orth.transpose(-1, -2)

                q_na = orth_act_5d_in_8d(g_inv, q[..., d_ab:].reshape(B, H, T, b_na_8, 8)).reshape(B, H, T, self.d_na)
                k_na = orth_act_5d_in_8d(g_inv, k[..., d_ab:].reshape(B, H, T, b_na_8, 8)).reshape(B, H, T, self.d_na)
                v_na = orth_act_5d_in_8d(g_inv, v[..., d_ab:].reshape(B, H, T, b_na_8, 8)).reshape(B, H, T, self.d_na)

                q_t = torch.cat([q_ab, q_na], dim=-1)
                k_t = torch.cat([k_ab, k_na], dim=-1)
                v_t = torch.cat([v_ab, v_na], dim=-1)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)

                out_ab = apply_rotary(attn_raw[..., :d_ab], cos_ab, sin_ab)
                out_na = orth_act_5d_in_8d(g_orth, attn_raw[..., d_ab:].reshape(B, H, T, b_na_8, 8)).reshape(B, H, T, self.d_na)
                attn_out = torch.cat([out_ab, out_na], dim=-1)

                if diag is not None:
                    diag["g_ema"] = g_ema.detach()
                    diag["g_eff"] = g_na.detach()
                    diag["fog_clock"] = fog_clock.detach()
                    diag["spiral_lambdas"] = lambdas.detach()
                    diag["eps"] = torch.sigmoid(self.eps_logit).detach()
                    diag["so5_gen_mag"] = omega_na.abs().mean().detach()

        elif self.arm == "gated_deltanet":
            q_flat, k_flat, v_flat = qkv_raw.chunk(3, dim=-1)  # each (B, T, D)
            q_c = self.q_conv(q_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            k_c = self.k_conv(k_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            v_gd = self.v_conv(v_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
            k_gd = F.normalize(F.silu(k_c), p=2.0, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)  # (B, H, T) in (0, 1)
            beta = 2.0 * torch.sigmoid(self.beta_proj(x)).transpose(1, 2)  # (B, H, T) in (0, 2)
            attn_out = gated_deltanet_recurrence(q_gd, k_gd, v_gd, alpha, beta)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = beta.mean(dim=(0, 2)).detach()

        elif self.arm == "path_attn_qk":
            w_raw = self.w_proj(x)
            w_c = self.w_conv(w_raw.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            w_unit = F.normalize(F.silu(w_c), p=2.0, dim=-1, eps=1e-6)
            beta = 2.0 * torch.sigmoid(self.beta_proj(x)).transpose(1, 2)  # (B, H, T) in (0, 2)
            log_forget = F.logsigmoid(self.forget_proj(x)).transpose(1, 2)  # (B, H, T) <= 0
            attn_out = path_attention_qk(q, k, v, w_unit, beta, log_forget=log_forget)
            if diag is not None:
                diag["beta_mean"] = beta.mean(dim=(0, 2)).detach()

        elif self.arm == "deltaproduct2":
            q_flat, k1_flat, v1_flat = qkv_raw.chunk(3, dim=-1)
            k2_flat, v2_flat = self.kv2_proj(x).chunk(2, dim=-1)
            q_c = self.q_conv(q_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            k1_c = self.k1_conv(k1_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            v1_gd = self.v1_conv(v1_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
            k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
            k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            betas = 2.0 * torch.sigmoid(self.beta_proj(x)).view(B, T, 2, H).permute(0, 2, 3, 1)
            attn_out = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = betas.mean(dim=(0, 1, 3)).detach()

        elif self.arm == "deltaproduct2_nope_head_hybrid":
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            betas = 2.0 * torch.sigmoid(self.beta_proj(x)).view(B, T, 2, self.n_gdn_heads).permute(0, 2, 3, 1)
            k2_flat, v2_flat = self.kv2_proj(x).chunk(2, dim=-1)
            if self.dp_hybrid_mode == "head":
                H_attn, H_gdn = self.n_attn_heads, self.n_gdn_heads
                out_a = F.scaled_dot_product_attention(q[:, :H_attn], k[:, :H_attn], v[:, :H_attn], is_causal=True)

                d_gdn = H_gdn * Dh
                q_g_in = q[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                k1_g_in = k[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                v1_g_in = v[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                q_c = self.q_conv(q_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                k1_c = self.k1_conv(k1_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                v1_gd = self.v1_conv(v1_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
                k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
                out_g = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
                attn_out = torch.cat([out_a, out_g], dim=1)
            else:
                d_a = self.d_attn
                out_a = F.scaled_dot_product_attention(q[..., :d_a], k[..., :d_a], v[..., :d_a], is_causal=True)
                q_g_in = q[..., d_a:].squeeze(1).transpose(1, 2)
                k1_g_in = k[..., d_a:].squeeze(1).transpose(1, 2)
                v1_g_in = v[..., d_a:].squeeze(1).transpose(1, 2)
                q_c = self.q_conv(q_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                k1_c = self.k1_conv(k1_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                v1_gd = self.v1_conv(v1_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].transpose(1, 2).unsqueeze(1)
                v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].transpose(1, 2).unsqueeze(1)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
                k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
                out_g = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
                attn_out = torch.cat([out_a, out_g], dim=-1)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = betas.mean(dim=(0, 1, 3)).detach()

        elif self.arm in ("gdn_attn_head_hybrid", "gdn_nope_head_hybrid"):
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            beta = 2.0 * torch.sigmoid(self.beta_proj(x)).transpose(1, 2)
            if self.hybrid_mode == "head":
                H_attn, H_gdn = self.n_attn_heads, self.n_gdn_heads
                q_a, k_a, v_a = q[:, :H_attn], k[:, :H_attn], v[:, :H_attn]
                if self.hybrid_use_rope:
                    pos = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T, 1)
                    angles = pos * self.inv_freq.view(1, 1, 1, -1)
                    cos, sin = torch.cos(angles), torch.sin(angles)
                    q_a = apply_rotary(q_a, cos, sin)
                    k_a = apply_rotary(k_a, cos, sin)
                out_a = F.scaled_dot_product_attention(q_a, k_a, v_a, is_causal=True)

                d_gdn = H_gdn * Dh
                q_g_in = q[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                k_g_in = k[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                v_g_in = v[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                q_c = self.q_conv(q_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                k_c = self.k_conv(k_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                v_gd = self.v_conv(v_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k_gd = F.normalize(F.silu(k_c), p=2.0, dim=-1, eps=1e-6)
                out_g = gated_deltanet_recurrence(q_gd, k_gd, v_gd, alpha, beta)
                attn_out = torch.cat([out_a, out_g], dim=1)
            else:
                d_a, d_g = self.d_attn, self.d_gdn
                q_a, k_a, v_a = q[..., :d_a], k[..., :d_a], v[..., :d_a]
                if self.hybrid_use_rope:
                    pos = torch.arange(T, device=x.device, dtype=x.dtype).view(1, 1, T, 1)
                    angles = pos * self.attn_inv_freq.view(1, 1, 1, -1)
                    cos, sin = torch.cos(angles), torch.sin(angles)
                    q_a = apply_rotary(q_a, cos, sin)
                    k_a = apply_rotary(k_a, cos, sin)
                out_a = F.scaled_dot_product_attention(q_a, k_a, v_a, is_causal=True)

                q_g_in = q[..., d_a:].squeeze(1).transpose(1, 2)  # (B, d_g, T)
                k_g_in = k[..., d_a:].squeeze(1).transpose(1, 2)
                v_g_in = v[..., d_a:].squeeze(1).transpose(1, 2)
                q_c = self.q_conv(q_g_in)[..., :T].transpose(1, 2).unsqueeze(1)  # (B, 1, T, d_g)
                k_c = self.k_conv(k_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                v_gd = self.v_conv(v_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k_gd = F.normalize(F.silu(k_c), p=2.0, dim=-1, eps=1e-6)
                out_g = gated_deltanet_recurrence(q_gd, k_gd, v_gd, alpha, beta)
                attn_out = torch.cat([out_a, out_g], dim=-1)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = beta.mean(dim=(0, 2)).detach()

        elif self.arm == "path_attn_qk":
            w_raw = self.w_proj(x)
            w_c = self.w_conv(w_raw.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            w_unit = F.normalize(F.silu(w_c), p=2.0, dim=-1, eps=1e-6)
            beta = 2.0 * torch.sigmoid(self.beta_proj(x)).transpose(1, 2)  # (B, H, T) in (0, 2)
            log_forget = F.logsigmoid(self.forget_proj(x)).transpose(1, 2)  # (B, H, T) <= 0
            attn_out = path_attention_qk(q, k, v, w_unit, beta, log_forget=log_forget)
            if diag is not None:
                diag["beta_mean"] = beta.mean(dim=(0, 2)).detach()

        elif self.arm == "deltaproduct2":
            q_flat, k1_flat, v1_flat = qkv_raw.chunk(3, dim=-1)
            k2_flat, v2_flat = self.kv2_proj(x).chunk(2, dim=-1)
            q_c = self.q_conv(q_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            k1_c = self.k1_conv(k1_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            v1_gd = self.v1_conv(v1_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].view(B, H, Dh, T).transpose(2, 3)
            q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
            k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
            k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            betas = 2.0 * torch.sigmoid(self.beta_proj(x)).view(B, T, 2, H).permute(0, 2, 3, 1)
            attn_out = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = betas.mean(dim=(0, 1, 3)).detach()

        elif self.arm == "deltaproduct2_nope_head_hybrid":
            alpha = torch.sigmoid(self.alpha_proj(x)).transpose(1, 2)
            betas = 2.0 * torch.sigmoid(self.beta_proj(x)).view(B, T, 2, self.n_gdn_heads).permute(0, 2, 3, 1)
            k2_flat, v2_flat = self.kv2_proj(x).chunk(2, dim=-1)
            if self.dp_hybrid_mode == "head":
                H_attn, H_gdn = self.n_attn_heads, self.n_gdn_heads
                out_a = F.scaled_dot_product_attention(q[:, :H_attn], k[:, :H_attn], v[:, :H_attn], is_causal=True)

                d_gdn = H_gdn * Dh
                q_g_in = q[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                k1_g_in = k[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                v1_g_in = v[:, H_attn:].permute(0, 1, 3, 2).reshape(B, d_gdn, T)
                q_c = self.q_conv(q_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                k1_c = self.k1_conv(k1_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                v1_gd = self.v1_conv(v1_g_in)[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].view(B, H_gdn, Dh, T).transpose(2, 3)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
                k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
                out_g = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
                attn_out = torch.cat([out_a, out_g], dim=1)
            else:
                d_a = self.d_attn
                out_a = F.scaled_dot_product_attention(q[..., :d_a], k[..., :d_a], v[..., :d_a], is_causal=True)
                q_g_in = q[..., d_a:].squeeze(1).transpose(1, 2)
                k1_g_in = k[..., d_a:].squeeze(1).transpose(1, 2)
                v1_g_in = v[..., d_a:].squeeze(1).transpose(1, 2)
                q_c = self.q_conv(q_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                k1_c = self.k1_conv(k1_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                v1_gd = self.v1_conv(v1_g_in)[..., :T].transpose(1, 2).unsqueeze(1)
                k2_c = self.k2_conv(k2_flat.transpose(1, 2))[..., :T].transpose(1, 2).unsqueeze(1)
                v2_gd = self.v2_conv(v2_flat.transpose(1, 2))[..., :T].transpose(1, 2).unsqueeze(1)
                q_gd = F.normalize(F.silu(q_c), p=2.0, dim=-1, eps=1e-6)
                k1_gd = F.normalize(F.silu(k1_c), p=2.0, dim=-1, eps=1e-6)
                k2_gd = F.normalize(F.silu(k2_c), p=2.0, dim=-1, eps=1e-6)
                out_g = deltaproduct2_recurrence(q_gd, k1_gd, v1_gd, betas[:, 0], k2_gd, v2_gd, betas[:, 1], alpha)
                attn_out = torch.cat([out_a, out_g], dim=-1)
            if diag is not None:
                diag["alpha_mean"] = alpha.mean(dim=(0, 2)).detach()
                diag["beta_mean"] = betas.mean(dim=(0, 1, 3)).detach()

        else:
            g_l, g_r, fog_clock, g_eff, omega_full = self._compute_gauge_states(x)
            lambdas = F.softplus(self.spiral_eta)

            q4 = q.view(B, H, T, B4, 4)
            k4 = k.view(B, H, T, B4, 4)
            v4 = v.view(B, H, T, B4, 4)

            g_l_inv = quat_conj(g_l)

            if self.arm == "su2_left_qkv":
                q_t = quat_mul(g_l_inv, q4).reshape(B, H, T, Dh)
                k_t = quat_mul(g_l_inv, k4).reshape(B, H, T, Dh)
                v_t = quat_mul(g_l_inv, v4).reshape(B, H, T, Dh)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)
                attn_out = quat_mul(g_l, attn_raw.view(B, H, T, B4, 4)).reshape(B, H, T, Dh)

            elif self.arm == "so3_globe_qkv":
                q_t = quat_act_so3(g_l_inv, q4).reshape(B, H, T, Dh)
                k_t = quat_act_so3(g_l_inv, k4).reshape(B, H, T, Dh)
                v_t = quat_act_so3(g_l_inv, v4).reshape(B, H, T, Dh)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)
                attn_out = quat_act_so3(g_l, attn_raw.view(B, H, T, B4, 4)).reshape(B, H, T, Dh)

            elif self.arm in ("so4_qk_only", "so4_twin_qkv"):
                assert g_r is not None
                g_r_inv = quat_conj(g_r)
                q_t = quat_act_so4(g_l_inv, g_r_inv, q4).reshape(B, H, T, Dh)
                k_t = quat_act_so4(g_l_inv, g_r_inv, k4).reshape(B, H, T, Dh)
                if self.arm == "so4_qk_only":
                    attn_out = flash_spiral_sdpa(q_t, k_t, v, fog_clock, lambdas)
                else:
                    v_t = quat_act_so4(g_l_inv, g_r_inv, v4).reshape(B, H, T, Dh)
                    attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)
                    attn_out = quat_act_so4(g_l, g_r, attn_raw.view(B, H, T, B4, 4)).reshape(B, H, T, Dh)
            else:
                raise ValueError(f"Unhandled arm {self.arm!r}")

            if diag is not None:
                diag["g_eff"] = g_eff.detach()
                diag["fog_clock"] = fog_clock.detach()
                diag["spiral_lambdas"] = lambdas.detach()
                diag["eps"] = torch.sigmoid(self.eps_logit).detach()
                if self.is_so4:
                    i_mag = (omega_full[..., 0].abs().mean() + omega_full[..., 3].abs().mean()) * 0.5
                    jk_mag = (
                        omega_full[..., 1:3].abs().mean() + omega_full[..., 4:6].abs().mean()
                    ) * 0.5
                else:
                    i_mag = omega_full[..., 0].abs().mean()
                    jk_mag = omega_full[..., 1:3].abs().mean()
                diag["i_axis_mag"] = i_mag.detach()
                diag["jk_nonabelian_mag"] = jk_mag.detach()

        out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        return out, diag
