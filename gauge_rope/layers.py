"""Core Non-Abelian Gauge Attention layers: quaternion Lie algebra, O(log T) parallel scan,
SU(2)_L / SO(3)+1 / SO(4) / Graded SO(2)+SO(3)+1 (Double-Cayley) orthogonal fiber transport,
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
    """Conformal Double-Cayley ([2/2] Pade / inverse stereographic projection) su(2) -> SU(2).

    Phi(omega) = Cay(omega/2)^2 = ((1 - r^2/4)/(1 + r^2/4), omega/(1 + r^2/4)), r = ||omega||.
    Zero trig/sqrt, exact unit norm identically, global Jacobian condition number kappa == 1.0,
    matches quat_exp(omega) to 2nd order at 0, and reaches exact 180-deg (0, n_hat) at ||omega|| = 2.
    """
    r_sq = (omega * omega).sum(dim=-1, keepdim=True)
    q_r2 = 0.25 * r_sq
    inv_denom = 1.0 / (1.0 + q_r2)
    w = (1.0 - q_r2) * inv_denom
    xyz = omega * inv_denom
    return torch.cat([w, xyz], dim=-1)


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
) -> torch.Tensor:
    """100% unmodified is_causal=True SDPA with exact -lambda_h * (C_m - C_n) helical damping."""
    _, H, _, D = q_rot.shape
    D_aug = D + 2
    scale_fix = math.sqrt(D_aug / D)
    s = D_aug ** 0.25

    lam = lambdas.view(1, H, 1, 1)
    c = clock.unsqueeze(-1)
    ones = torch.full_like(c, s)

    q_aug = torch.cat([q_rot * scale_fix, -lam * c * s, ones], dim=-1)
    k_aug = torch.cat([k_rot, ones, lam * c * s], dim=-1)
    v_pad = F.pad(v_rot, (0, 2), value=0.0)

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
        "paper1_so2_helical",
        "so4_qk_only",
        "su2_left_qkv",
        "so3_globe_qkv",
        "so4_twin_qkv",
        "per_block_so2_qkv",
        "graded_so2_so3_cay2",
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

        elif arm == "graded_so2_so3_cay2":
            # Role-Split Graded Fiber + Conformal Double-Cayley (quat_cayley2):
            # - When n_heads >= 2: first half of heads = pure Paper-1 Abelian SO(2) (hard-zero eps=0, full
            #   inv_freq spectrum, zero a_raw noise -> exact G4 bandpass!); second half = pure zero-base
            #   SO(3)+1 (omega_base == 0, zero Larmor precession, unattenuated O(1) quat_cayley2).
            # - When n_heads == 1: intra-head block-graded (B4//4 Abelian SO(2) blocks with hard-zero eps=0
            #   + remaining 3*B4//4 pure zero-base SO(3)+1 blocks with quat_cayley2).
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

                self.spiral_eta = nn.Parameter(torch.log(torch.expm1(torch.tensor([0.005]))))
                self.eps_logit = nn.Parameter(torch.log(torch.tensor([0.05]) / 0.95))
                self.omega_proj = nn.Linear(d_model, self.b_na * 3, bias=False)
                nn.init.normal_(self.omega_proj.weight, mean=0.0, std=0.15 / math.sqrt(d_model))

    def get_epsilons(self) -> Optional[torch.Tensor]:
        if hasattr(self, "eps_logit"):
            if self.arm == "graded_so2_so3_cay2" and self.graded_mode == "head":
                return torch.cat(
                    [torch.zeros(self.n_ab_heads, device=self.eps_logit.device), torch.sigmoid(self.eps_logit)],
                    dim=0,
                )
            return torch.sigmoid(self.eps_logit)
        return None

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
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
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

        elif self.arm == "graded_so2_so3_cay2":
            g_ema = self.ema_gate(x)  # (B, H, T)
            fog_clock = torch.cumsum(g_ema, dim=-1)
            lambdas = F.softplus(self.spiral_eta)

            if self.graded_mode == "head":
                H_ab, H_na = self.n_ab_heads, self.n_na_heads

                # 1. Abelian SO(2) heads (0..H_ab-1): pure zero-floor Paper-1 EMA helical odometer
                clk_ab = fog_clock[:, :H_ab]
                ang_ab = clk_ab.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
                cos_ab, sin_ab = torch.cos(ang_ab), torch.sin(ang_ab)
                q_ab = apply_rotary(q[:, :H_ab], cos_ab, sin_ab)
                k_ab = apply_rotary(k[:, :H_ab], cos_ab, sin_ab)
                v_ab = apply_rotary(v[:, :H_ab], cos_ab, -sin_ab)

                # 2. Pure Zero-Base SO(3)+1 heads (H_ab..H-1): omega_base == 0, conformal quat_cayley2
                eps_na = torch.sigmoid(self.eps_logit).view(1, H_na, 1)
                g_na = eps_na + (1.0 - eps_na) * g_ema[:, H_ab:]
                a_na = self.omega_proj(x).view(B, T, H_na, B4, 3).permute(0, 2, 1, 3, 4)
                omega_na = g_na.unsqueeze(-1).unsqueeze(-1) * a_na
                u_na = quat_cayley2(omega_na)
                g_l = parallel_quat_scan(u_na)
                g_l_inv = quat_conj(g_l)

                q_na = quat_act_so3(g_l_inv, q[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
                k_na = quat_act_so3(g_l_inv, k[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)
                v_na = quat_act_so3(g_l_inv, v[:, H_ab:].reshape(B, H_na, T, B4, 4)).reshape(B, H_na, T, Dh)

                # Single unified unmodified SDPA call across all H heads
                q_t = torch.cat([q_ab, q_na], dim=1)
                k_t = torch.cat([k_ab, k_na], dim=1)
                v_t = torch.cat([v_ab, v_na], dim=1)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)

                out_ab = apply_rotary(attn_raw[:, :H_ab], cos_ab, sin_ab)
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
                u_na = quat_cayley2(omega_na)
                g_l = parallel_quat_scan(u_na)
                g_l_inv = quat_conj(g_l)

                q_na = quat_act_so3(g_l_inv, q[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)
                k_na = quat_act_so3(g_l_inv, k[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)
                v_na = quat_act_so3(g_l_inv, v[..., d_ab:].reshape(B, H, T, b_na, 4)).reshape(B, H, T, self.d_na)

                q_t = torch.cat([q_ab, q_na], dim=-1)
                k_t = torch.cat([k_ab, k_na], dim=-1)
                v_t = torch.cat([v_ab, v_na], dim=-1)
                attn_raw = flash_spiral_sdpa(q_t, k_t, v_t, fog_clock, lambdas)

                out_ab = apply_rotary(attn_raw[..., :d_ab], cos_ab, sin_ab)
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
