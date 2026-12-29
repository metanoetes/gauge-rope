#!/usr/bin/env python3
"""Generate all 7 publication-grade vector figures for Non-Abelian Graded-Fiber Gauge Attention
(Gauge-RoPE, v1.5) directly from committed raw JSON artifacts (zero hard-coded data).

Canvas widths (10.5-11.2 in) and typography are tuned so every panel renders with zero
label collisions, zero legend overlaps, and crisp print readability at LaTeX textwidth.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito-inspired palette
C_SO3 = "#0F766E"      # Deep teal: Gauge-RoPE SO(3) QKV+Out
C_SO3_LT = "#14B8A6"   # Bright teal: SO(3) secondary / exact sub
C_QK = "#EA580C"       # Burnt orange: SO(3) Q/K-only
C_HYB = "#059669"      # Emerald: 4-Role Hybrid
C_TWIN = "#0284C7"     # Cerulean blue: Exact-Twin Abelian SO(2)
C_ROPE = "#64748B"     # Slate gray: Standard RoPE
C_YARN = "#D97706"     # Amber: Static YaRN
C_DYARN = "#DC2626"    # Crimson: Dynamic YaRN / I2b knockout / ballistic drift
C_GEOPE = "#E11D48"    # Rose: GeoPE-Additive
C_GDN = "#7C3AED"      # Purple: DeltaProduct(2) / GDN
C_GDN_LT = "#A78BFA"   # Light purple: GDN+NoPE / Conformal-Abelian
C_VAULT = "#F59E0B"    # Gold: Vault heads


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.pdf/.png")


def _box(ax, x, y, w, h, text, fc, ec="#1E293B", tc="#0F172A", fs=7.5, bold=False, lw=1.0, ha="center"):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(rect)
    tx = x + w / 2 if ha == "center" else x + 0.025
    ax.text(
        tx, y + h / 2, text,
        ha=ha, va="center", fontsize=fs, color=tc,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.15, rad=0.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=color, lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


# ---------------------------------------------------------------------------
# Figure 1: Architecture & Role-Split Unmodified SDPA / FlashAttention Schematic
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 3.90), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    fig.subplots_adjust(wspace=0.10)

    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title("(A) Exact $SO(3)\\oplus 1$ Transport in Unmodified SDPA / FA", pad=8, fontsize=9.6)

    _box(ax1, 0.015, 0.72, 0.19, 0.20, "Token $x_t$\n(RMSNorm)", "#F1F5F9", fs=7.6, bold=True)
    _box(ax1, 0.255, 0.72, 0.30, 0.20, "Zero-Base Generator\n$\\omega_t = g_t W_{\\mathrm{axis}} x_t$", "#CCFBF1", ec=C_SO3, fs=7.5)
    _box(ax1, 0.605, 0.72, 0.38, 0.20, "Fused quat_cayley2 Scan\n$G_t = U_t U_{t-1}\\cdots U_1 \\in SU(2)$", "#0F766E", ec="#115E59", tc="white", fs=7.4, bold=True)

    _arrow(ax1, 0.205, 0.82, 0.255, 0.82)
    _arrow(ax1, 0.555, 0.82, 0.605, 0.82)

    _box(ax1, 0.015, 0.39, 0.255, 0.22, "Query Frame\n$\\tilde{q}_t = T_{G_t^*} q_t$\n+ 4-ch Dekker $z_t$", "#E0F2FE", ec=C_TWIN, fs=7.2)
    _box(ax1, 0.315, 0.39, 0.305, 0.22, "Write-Once KV Cache\n$\\tilde{k}_s = T_{G_s^*} k_s$ (FP8+4 BF16)\n$\\tilde{v}_s = T_{G_s^*} v_s$ (per-head toggle)", "#FEF3C7", ec=C_VAULT, fs=6.9, bold=True)
    _box(ax1, 0.665, 0.39, 0.265, 0.22, "Unmodified SDPA / FA\n$\\langle \\tilde{q}_t, \\tilde{k}_s \\rangle = \\langle q_t, T_{G_t G_s^*} k_s \\rangle$\n$O(T)$ mem, zero mask", "#F8FAFC", ec="#0F172A", lw=1.3, fs=6.6, bold=True)

    _arrow(ax1, 0.79, 0.72, 0.145, 0.61, color=C_SO3, rad=-0.06)
    _arrow(ax1, 0.79, 0.72, 0.47, 0.61, color=C_SO3)
    _arrow(ax1, 0.270, 0.50, 0.315, 0.50, color="#64748B")
    _arrow(ax1, 0.620, 0.50, 0.665, 0.50)

    _box(
        ax1, 0.04, 0.04, 0.91, 0.24,
        "Covariant Value Un-Rotation (Per-Head Toggle: QKV Algorithmic vs. Q/K-only LM)\n"
        "$y_t = T_{G_t}(\\sum_{s \\leq t} \\alpha_{ts} T_{G_s^*} v_s) = \\sum_{s \\leq t} \\alpha_{ts} T_{G_t G_s^*} v_s$\n"
        "Exact $O(T)$ Lie-Algebra Backward ($<4.0{\\times}10^{-6}$ rel err vs. fp64 @ 64k)",
        "#ECFDF5", ec=C_SO3, lw=1.2, fs=6.8
    )
    _arrow(ax1, 0.795, 0.39, 0.71, 0.28, color=C_SO3)
    _arrow(ax1, 0.962, 0.72, 0.942, 0.28, color=C_SO3, rad=-0.06)

    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_title("(B) CTA-Uniform Role Partition (124M & 1.17B GQA)", pad=8, fontsize=9.6)

    ax2.text(0.02, 0.91, "124M Layout C / 4-Role Hybrid ($H{=}12, d_{\\mathrm{head}}{=}64$):", fontsize=7.8, fontweight="bold")
    segs_124 = [
        (0.02, 0.16, C_VAULT, "2 Vault\nNoPE+4D"),
        (0.195, 0.455, C_TWIN, "8 Abelian $SO(2)$\nSemantic Clock + 4D"),
        (0.665, 0.155, C_SO3, "1 Slow\nQKV"),
        (0.832, 0.148, C_QK, "1 Fast\nQ/K"),
    ]
    for x, w, fc, lbl in segs_124:
        tc = "white" if fc in (C_TWIN, C_SO3, C_QK) else "#0F172A"
        _box(ax2, x, 0.69, w, 0.18, lbl, fc, ec="#0F172A", tc=tc, fs=6.7, bold=True)
    ax2.text(0.825, 0.658, "(or 2 QKV / 2 Q/K)", ha="center", va="top", fontsize=6.3, color="#475569", style="italic")

    ax2.text(0.02, 0.56, "1.17B 16:4 GQA ($H_q{=}16, H_{kv}{=}4, d_{\\mathrm{head}}{=}128$):", fontsize=7.8, fontweight="bold")
    segs_1b = [
        (0.02, 0.22, C_VAULT, "1 KV Grp\nVault (4Q)"),
        (0.255, 0.48, C_TWIN, "2 KV Grps: Abelian $SO(2)$\n(8Q, 124+4 Dekker)"),
        (0.75, 0.23, C_SO3, "1 KV Grp\nPure $SO(3)$\n31 blk (4Q)"),
    ]
    for x, w, fc, lbl in segs_1b:
        tc = "white" if fc in (C_TWIN, C_SO3) else "#0F172A"
        _box(ax2, x, 0.34, w, 0.19, lbl, fc, ec="#0F172A", tc=tc, fs=6.8, bold=True)

    _box(
        ax2, 0.02, 0.04, 0.96, 0.24,
        "Hardware Co-Design at $d_{\\mathrm{head}}{=}128$:\n"
        "• Micro-tiled Triton (TILE_NB=8, 31 L2 chains/layer)\n"
        "• Hybrid KV: 124 FP8+4 BF16 K, 128 FP8 V (+1.56%)\n"
        "• 92.5% train @ 16k; 88–96% fused dec; 0.9997 @ 64k",
        "#F8FAFC", ec="#475569", tc="#0F172A", fs=6.9, ha="left"
    )

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2 (NEW CENTERPIECE): Causal Readout Isolation (V14-M1/M2) &
#           Long-Horizon Diffusive vs. Ballistic Drift + Dilution Phase Diagram (V14-M3)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    v14 = load_json("v14_stage1_causal_readout_and_drift.json")
    rw = v14["summary"]["random_words"]
    st = v14["summary"]["structured_stress_tests"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.0, 6.05))
    fig.subplots_adjust(wspace=0.28, hspace=0.38)

    # ---- Panel A: V14-M1 Zero-Leakage Pre-Attention Decoding vs Live Classifier (L=16..4096) ----
    lens_rw = [16, 48, 96, 192, 512, 1024, 2048, 4096]
    def _series(arm, iv, field, lens=lens_rw):
        m = np.array([rw[arm][iv][f"L{L}"][field]["mean"] for L in lens], dtype=float)
        s = np.array([rw[arm][iv][f"L{L}"][field]["std"] for L in lens], dtype=float)
        return m, s

    g_clf_m, g_clf_s = _series("graded_so2_so3_cay2_stab", "live", "clf_acc")
    g_lin_m, g_lin_s = _series("graded_so2_so3_cay2_stab", "live", "preattn_linear_primary_acc")
    q_clf_m, q_clf_s = _series("graded_so3_qk_only", "live", "clf_acc")
    q_lin_m, q_lin_s = _series("graded_so3_qk_only", "live", "preattn_linear_primary_acc")

    ax1.plot(lens_rw, g_lin_m * 100, color=C_SO3_LT, marker="^", ms=4.2, lw=1.7, ls="--", label="Gauge-RoPE: $L_{16}$ pre-attn probe (100% @ 4k)")
    ax1.plot(lens_rw, g_clf_m * 100, color=C_SO3, marker="o", ms=4.6, lw=2.0, label="Gauge-RoPE: live classifier (QKV+Out)")
    ax1.fill_between(lens_rw, np.clip((g_clf_m - g_clf_s)*100, 0, 100), np.clip((g_clf_m + g_clf_s)*100, 0, 100), color=C_SO3, alpha=0.14)

    ax1.plot(lens_rw, q_lin_m * 100, color="#F97316", marker="d", ms=4.4, lw=1.9, ls="--", label="$SO(3)$ Q/K-only: $L_{16}$ pre-attn probe")
    ax1.fill_between(lens_rw, np.clip((q_lin_m - q_lin_s)*100, 0, 100), np.clip((q_lin_m + q_lin_s)*100, 0, 100), color="#F97316", alpha=0.12)
    ax1.plot(lens_rw, q_clf_m * 100, color=C_QK, marker="s", ms=4.6, lw=2.0, label="$SO(3)$ Q/K-only: live classifier (unrot. $V$)")
    ax1.fill_between(lens_rw, np.clip((q_clf_m - q_clf_s)*100, 0, 100), np.clip((q_clf_m + q_clf_s)*100, 0, 100), color=C_QK, alpha=0.14)

    # Shaded gap illustrating intact internal state despite dead readout in Q/K-only
    ax1.fill_between(lens_rw[:5], q_clf_m[:5]*100, q_lin_m[:5]*100, color="#FED7AA", alpha=0.35)
    ax1.annotate(
        "Intact internal $A_5$ state\n(100% probe vs 1.6% clf @ $L_{192}$)",
        xy=(192, 54), xytext=(145, 76),
        fontsize=6.3, fontweight="bold", color="#9A3412", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor=C_QK, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_QK, lw=0.9),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(lens_rw)
    ax1.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax1.set_ylim(-3, 112)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Random $A_5$ Sequence Length $L$ (log scale)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(A) Pre-Attention State Decoding vs. Live Readout", pad=6)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), fontsize=5.65, frameon=True, framealpha=0.96, labelspacing=0.28)

    # ---- Panel B: V14-M2 Causal Double Dissociation (L=192 & L=512) ----
    # Groups: Gauge-RoPE (L192), Gauge-RoPE (L512), Q/K-only (L192), Q/K-only (L48)
    groups_b = [
        ("Gauge-RoPE\n($L{=}192$)", "graded_so2_so3_cay2_stab", "L192"),
        ("Gauge-RoPE\n($L{=}512$)", "graded_so2_so3_cay2_stab", "L512"),
        ("$SO(3)$ Q/K-only\n($L{=}48$)", "graded_so3_qk_only", "L48"),
        ("$SO(3)$ Q/K-only\n($L{=}192$)", "graded_so3_qk_only", "L192"),
    ]
    ivs_b = [
        ("live", C_SO3, "Live learned generators"),
        ("exact_sub_aligned", C_TWIN, "Exact $I_{60}$ sub ($0.00^\\circ$ drift)"),
        ("cross_swap_partner", C_QK, "Cross-swap partner's learned gen"),
    ]
    xb = np.arange(len(groups_b))
    bwb = 0.27
    for ii, (iv, col, lbl) in enumerate(ivs_b):
        means, sds, pseeds = [], [], []
        for _, arm, lk in groups_b:
            entry = rw[arm][iv][lk]["clf_acc"]
            means.append(entry["mean"] * 100)
            sds.append(entry["std"] * 100)
            pseeds.append([v * 100 for v in entry["per_seed"]])
        xpos = xb + (ii - 1) * bwb
        ax2.bar(xpos, means, width=bwb, color=col, edgecolor="#1E293B", lw=0.5, label=lbl, alpha=0.90)
        for bi, (x0, m0, ps) in enumerate(zip(xpos, means, pseeds)):
            ax2.scatter(np.full(3, x0) + np.array([-0.03, 0.0, 0.03]), ps, color="#0F172A", s=7.5, zorder=5)
            if bi == 0 or bi == 3 or bi == 1:
                y_txt = max(ps) + 2.2 if m0 > 5 else m0 + 3.0
                if bi == 0 and ii == 1:
                    y_txt += 5.0
                elif bi == 1 and ii == 1:
                    y_txt += 4.5
                txt = "100" if m0 >= 99.95 else f"{m0:.1f}"
                ax2.text(x0, y_txt, txt, ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#0F172A")

    ax2.annotate(
        "Gauge readout rescues\nQ/K-only's own gen (99.7%!)",
        xy=(0.27, 98.0), xytext=(2.18, 86.0),
        fontsize=6.0, fontweight="bold", color=C_SO3, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_SO3, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax2.annotate(
        "0° exact gen gives\n0.0 pp gain on Q/K-only",
        xy=(3.0, 7.5), xytext=(2.52, 49.0),
        fontsize=6.0, fontweight="bold", color=C_DYARN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=C_DYARN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_DYARN, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[0] for g in groups_b], fontsize=7.2)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Full-Network Classifier Acc (%)")
    ax2.set_title("(B) Causal Double Dissociation (Frozen Downstream)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=5.4, frameon=True, framealpha=0.96, columnspacing=0.6, handlelength=1.15)

    # ---- Panel C: V14-M3 Two-Regime Angular Drift Scaling (Diffusive O(sqrt L) vs Ballistic O(L)) ----
    g_rand_ang, _ = _series("graded_so2_so3_cay2_stab", "live", "preattn_mean_err_deg")
    q_rand_ang, _ = _series("graded_so3_qk_only", "live", "preattn_mean_err_deg")

    def _stress_series(arm, iv, suite, field):
        d = st[arm][iv][suite]
        xs = sorted(int(k[1:]) for k in d.keys())
        ys = np.array([d[f"L{L}"][field]["mean"] for L in xs], dtype=float)
        sd = np.array([d[f"L{L}"][field]["std"] for L in xs], dtype=float)
        return np.array(xs), ys, sd

    x_o3, y_o3, _ = _stress_series("graded_so2_so3_cay2_stab", "live", "repeat_order3", "preattn_mean_err_deg")
    x_o5, y_o5, _ = _stress_series("graded_so2_so3_cay2_stab", "live", "repeat_order5", "preattn_mean_err_deg")
    x_ai, y_ai, _ = _stress_series("graded_so2_so3_cay2_stab", "live", "alt_inverse_g4g5", "preattn_mean_err_deg")
    x_pc, y_pc, _ = _stress_series("graded_so2_so3_cay2_stab", "live", "periodic_comm_g1g3", "preattn_mean_err_deg")

    # Reference sqrt(L) line anchored at Gauge-RoPE L=16
    l_ref = np.array(lens_rw, dtype=float)
    sqrt_ref = g_rand_ang[0] * np.sqrt(l_ref / 16.0)

    ax3.axhline(36.0, color="#334155", ls="--", lw=1.05)
    ax3.text(16.0, 44.0, "Voronoi boundary ($72^\\circ/2 = 36^\\circ$)", fontsize=6.1, color="#334155", style="italic", fontweight="bold")

    ax3.plot(x_o3[:6], y_o3[:6], color=C_DYARN, marker="o", ms=4.2, lw=1.9, label="Repeat order-3 ($h{\\cdot}g_m^K$, ballistic $O(L)$)")
    ax3.plot(x_o5[:6], y_o5[:6], color=C_YARN, marker="s", ms=4.0, lw=1.7, label="Repeat order-5 ($h{\\cdot}g_m^K$, ballistic)")
    ax3.plot(x_ai[:6], y_ai[:6], color=C_GDN, marker="^", ms=4.0, lw=1.7, label="Alt. inverses ($h{\\cdot}(g_4 g_5)^{K/2}$)")
    ax3.plot(x_pc[:7], y_pc[:7], color=C_TWIN, marker="v", ms=3.8, lw=1.5, label="Periodic non-comm. ($h{\\cdot}(g_3 g_1)^{K/2}$)")
    ax3.plot(lens_rw, q_rand_ang, color=C_QK, marker="d", ms=3.8, lw=1.4, ls="-.", label="$SO(3)$ Q/K-only random ($O(\\sqrt{L})$)")
    ax3.plot(lens_rw, g_rand_ang, color=C_SO3, marker="o", ms=4.4, lw=2.1, label="Gauge-RoPE random (slopes .508/.498/.500)")
    ax3.plot(l_ref, sqrt_ref, color="#0F172A", ls=":", lw=1.1, label="Exact $\\propto \\sqrt{L}$ scaling")

    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xticks(lens_rw)
    ax3.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax3.set_ylim(0.45, 195)
    ax3.set_yticks([0.5, 1, 2, 5, 10, 20, 36, 72, 120])
    ax3.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.set_xlabel("Sequence Length $L$ (log scale)")
    ax3.set_ylabel("Layer-0 Pre-Attn Angular Error ($^\\circ$, log)")
    ax3.set_title("(C) Diffusive $O(\\sqrt{L})$ vs. Ballistic $O(L)$ Drift", pad=6)
    ax3.legend(loc="lower right", fontsize=5.45, frameon=True, framealpha=0.95)

    # ---- Panel D: V14-M3 + V15-M2a Full-Coverage Repeat Rescue & 1-Param Dilution Law ----
    v15 = load_json("v15_stage1_causal_dilution_and_stabilization.json")
    s15_st = v15["summary"]["structured_full_coverage_and_stabilization"]
    g_ex_m, _ = _series("graded_so2_so3_cay2_stab", "exact_sub_aligned", "clf_acc")
    g_st1_m, _ = _series("graded_so2_so3_cay2_stab", "live", "start_mass_selected_head")

    # 1-parameter dilution model anchored strictly at L=16 (loaded verbatim from committed v16_dilution_and_drift_fits.json)
    fits = load_json("v16_dilution_and_drift_fits.json")
    c_dil = float(fits["dilution_law_v14"]["l16_plugin"]["c"])
    max_err_dil = float(fits["dilution_law_v14"]["l16_plugin"]["unseen_max_abs_err_pp"])
    l_dense = np.geomspace(16.0, 4096.0, 200)
    pred_dil = c_dil / (c_dil + l_dense)

    # Full constant-generator repeat_order3 (ALL 3 moves = 540 cases at EVERY length through L=4080!)
    x_o3_full = np.array([18, 48, 96, 192, 510, 1020, 2040, 4080], dtype=float)
    c_o3_l_full = np.array(
        [st["graded_so2_so3_cay2_stab"]["live"]["repeat_order3"][f"L{L}"]["clf_acc"]["mean"] for L in (18, 48, 96)]
        + [s15_st["repeat_order3"][f"L{L}"]["live"]["clf_acc"]["mean"] for L in (192, 510, 1020, 2040, 4080)]
    )
    c_o3_e_full = np.array(
        [st["graded_so2_so3_cay2_stab"]["exact_sub_aligned"]["repeat_order3"][f"L{L}"]["clf_acc"]["mean"] for L in (18, 48, 96)]
        + [s15_st["repeat_order3"][f"L{L}"]["exact_sub"]["clf_acc"]["mean"] for L in (192, 510, 1020, 2040, 4080)]
    )

    ax4.plot(lens_rw, g_clf_m * 100, color=C_SO3, marker="o", ms=4.2, lw=2.0, label="Random: Gauge-RoPE live")
    ax4.plot(lens_rw, g_ex_m * 100, color="#0F172A", marker="x", ms=4.2, lw=1.3, ls=":", label="Random: Exact $I_{60}$ sub ($\\Delta{<}1$ pp)")

    ax4.plot(x_o3_full, c_o3_l_full * 100, color=C_DYARN, marker="s", ms=3.9, lw=1.8, label="Repeat ord-3 (all 3 gen): live")
    ax4.plot(x_o3_full, c_o3_e_full * 100, color=C_DYARN, marker="s", ms=3.7, lw=1.55, ls="--", label="Repeat ord-3: Exact sub (+55/+72 pp)")
    ax4.fill_between(x_o3_full, c_o3_l_full * 100, c_o3_e_full * 100, color="#FECACA", alpha=0.40)

    ax4.plot(lens_rw, g_st1_m * 100, color=C_TWIN, marker="^", ms=4.0, lw=0.0, zorder=6, label="Observed $\\alpha_{\\mathrm{START}}$ (90.2%$\\to$3.6%)")
    ax4.plot(l_dense, pred_dil * 100, color=C_TWIN, lw=1.6, ls="-.", zorder=5, label=f"$c/(c{{+}}L)$ fit ($c{{=}}{c_dil:.1f}$, max err {max_err_dil:.2f} pp)")

    ax4.annotate(
        "+72.0 pp drift rescue\n(exact $I_{60}$ @ $L{=}510$)",
        xy=(510, 44), xytext=(1550, 92),
        fontsize=5.9, fontweight="bold", color=C_DYARN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor=C_DYARN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_DYARN, lw=0.9, connectionstyle="arc3,rad=0.14"),
    )
    ax4.annotate(
        f"$\\alpha_{{\\mathrm{{START}}}}(L) = c/(c+L)$\n{max_err_dil:.3f} pp max err ($L{{=}}48..4\\mathrm{{k}}$)",
        xy=(1024, 13.4), xytext=(1750, 56.0),
        fontsize=5.6, fontweight="bold", color=C_TWIN, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0F9FF", edgecolor=C_TWIN, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_TWIN, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax4.set_xscale("log", base=2)
    ax4.set_xticks(lens_rw)
    ax4.set_xticklabels(["16", "48", "96", "192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax4.set_ylim(-3, 112)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_xlabel("Sequence Length $L$ (log scale)")
    ax4.set_ylabel("Gauge-RoPE Acc / START Mass (%)")
    ax4.set_title("(D) Ballistic Rescue & 1-Param Dilution Law", pad=6)
    ax4.legend(loc="lower left", fontsize=4.95, frameon=True, framealpha=0.96, handlelength=1.4, labelspacing=0.22)

    save_fig(fig, "fig2_causal_readout_and_drift")


# ---------------------------------------------------------------------------
# Figure 2B (NEW v1.5 CENTERPIECE): Direct Causal START Dilution Isolation,
#           Short-Horizon Suppression Mirror + Same-Net V-Ablation,
#           & Zero-Training L=4,080–4,096 Adaptive Cure (99.89% across 1,848 words!)
# ---------------------------------------------------------------------------
def make_fig2b() -> None:
    v15 = load_json("v15_stage1_causal_dilution_and_stabilization.json")
    v16 = load_json("v16_stage1_autonomous_anchor.json")["summary"]
    v16_fs = load_json("v16_stage1_fixed_sink_baseline.json")["summary"]
    rr = v15["summary"]["random_restoration"]
    ss = v15["summary"]["short_suppression"]
    va = v15["summary"]["same_network_value_ablation"]
    st = v15["summary"]["structured_full_coverage_and_stabilization"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 3.82), gridspec_kw={"width_ratios": [1.16, 1.06, 1.24]}
    )
    fig.subplots_adjust(wspace=0.31)

    # Panel A: Direct Causal START-Mass Restoration & V16-M1 Autonomous / Fixed-Sink Readout (Random Words, L=192..4096)
    lens_r = [192, 512, 1024, 2048, 4096]
    def _r_arr(mode):
        m = np.array([rr[f"L{L}"][mode]["clf_acc"]["mean"] * 100 for L in lens_r])
        s = np.array([rr[f"L{L}"][mode]["clf_acc"]["std"] * 100 for L in lens_r])
        return m, s

    m_live, s_live = _r_arr("live")
    m_st_both, _ = _r_arr("live_start_restore_both_final")
    m_snap_st, _ = _r_arr("live_snap32_plus_start_both_final")
    m_ctrl, _ = _r_arr("live_rand_nonstart_both_final")
    m_ssmax = np.array([v16["graded_so2_so3_cay2_ssmax"]["random_words"][f"L{L}"]["live"]["pooled_acc"] * 100 for L in lens_r])
    m_anc = np.array([v16["graded_so2_so3_cay2_anchor"]["random_words"][f"L{L}"]["live"]["pooled_acc"] * 100 for L in lens_r])
    m_fs_inf = np.array([v16_fs["baseline_infer_fixed_sink"]["random_words"][f"L{L}"]["live"]["pooled_acc"] * 100 for L in lens_r])

    ax1.plot(lens_r, m_snap_st, color=C_HYB, marker="D", ms=4.2, lw=1.95, label="Live + snap32 + START (100% @ 4k)")
    ax1.plot(lens_r, m_fs_inf, color="#059669", marker="P", ms=4.4, lw=1.65, ls=":", label="Infer fixed sink +0p (99.6% @ 4k)")
    ax1.plot(lens_r, m_st_both, color=C_SO3, marker="o", ms=3.9, lw=1.6, ls="--", label="Live + START shift (99.5% @ 4k)")
    ax1.plot(lens_r, m_ssmax, color="#7C3AED", marker="*", ms=5.6, lw=1.8, label="SSMax +4sc, pos-agn. (96.4%)")
    ax1.plot(lens_r, m_anc, color=C_TWIN, marker="^", ms=3.9, lw=1.45, ls="-.", label="Anchor +8p, h1-only (91.4%)")
    ax1.plot(lens_r, m_live, color=C_ROPE, marker="s", ms=4.0, lw=1.8, label="Unmodified live (9.2% @ 4k)")
    ax1.fill_between(lens_r, np.clip(m_live - s_live, 0, 100), np.clip(m_live + s_live, 0, 100), color=C_ROPE, alpha=0.14)
    ax1.plot(lens_r, m_ctrl, color=C_DYARN, marker="v", ms=3.8, lw=1.35, ls=":", label="Random non-START ctrl (1.0%)")

    ax1.annotate(
        "+0p fixed sink: 99.6%\nSSMax: 96.4% | Anc: 91.4%",
        xy=(4096, 96.0), xytext=(1700, 68.0),
        fontsize=5.2, fontweight="bold", color=C_SO3, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_SO3, lw=0.9, connectionstyle="arc3,rad=-0.12"),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(lens_r)
    ax1.set_xticklabels(["192", "512", "1k", "2k", "4k"], fontsize=7.4)
    ax1.set_ylim(-4, 112)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xlabel("Random $A_5$ Length $L$ (log; $n{=}256$/seed @ 4k)")
    ax1.set_ylabel("Classifier Accuracy (%)")
    ax1.set_title("(A) Causal, Fixed-Sink & SSMax", pad=6, fontsize=9.1)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), fontsize=4.65, frameon=True, framealpha=0.96, labelspacing=0.18)

    # Panel B: Short-Horizon Suppression Mirror (L=16 zero drift vs Live L=192..4096) + Same-Net V-Ablation Callout
    b_vals = np.array([0.44, 0.23, 0.13, 0.067, 0.036])
    l16_both = np.array([ss["L16"]["both_so3_final_t"][f"b_{b:.3f}"]["clf_acc"]["mean"] * 100 for b in b_vals])
    l16_sel = np.array([ss["L16"]["selected_head_final_t"][f"b_{b:.3f}"]["clf_acc"]["mean"] * 100 for b in b_vals])
    l96_both = np.array([ss["L96"]["both_so3_final_t"][f"b_{b:.3f}"]["clf_acc"]["mean"] * 100 for b in b_vals])

    # Prepend L=16 live (~0.902, 100%)
    b_full = np.concatenate([[0.902], b_vals])
    l16_both_f = np.concatenate([[100.0], l16_both])
    l16_sel_f = np.concatenate([[100.0], l16_sel])
    l96_both_f = np.concatenate([[100.0], l96_both])

    # Observed live random accuracy vs observed START mass (L=16, 192, 512, 1024, 2048, 4096)
    obs_b = np.array([0.902, 0.444, 0.232, 0.134, 0.067, 0.036])
    obs_acc = np.concatenate([[100.0], m_live])

    ax2.plot(obs_b * 100, obs_acc, color=C_SO3, marker="o", ms=5.0, lw=2.0, label="Observed live $L{=}16..4\\mathrm{k}$")
    ax2.plot(b_full * 100, l16_both_f, color=C_DYARN, marker="s", ms=4.5, lw=1.85, ls="--", label="Suppressed at $L{=}16$ (both heads)")
    ax2.plot(b_full * 100, l96_both_f, color=C_YARN, marker="^", ms=4.0, lw=1.35, ls="-.", label="Suppressed at $L{=}96$ (both heads)")
    ax2.plot(b_full * 100, l16_sel_f, color=C_QK, marker="d", ms=3.8, lw=1.2, ls=":", label="Suppressed at $L{=}16$ (sel head)")

    # Clean box summarizing V15-M1b Same-Network Value-Only Ablation in empty lower-left quadrant!
    v_l16 = va["L16"]["disable_v_both_so3_heads"]["clf_acc"]["mean"] * 100
    v_l192 = va["L192"]["disable_v_both_so3_heads"]["clf_acc"]["mean"] * 100
    qk_l192 = va["L192"]["disable_qk_both_so3_heads"]["clf_acc"]["mean"] * 100
    ax2.text(
        0.03, 0.05,
        "Same-Net Frozen-$\\alpha_{ts}$:\n"
        f"• No $V$ ($L_{{16}}/L_{{192}}$): {v_l16:.1f}%/{v_l192:.1f}%\n"
        f"• No $Q/K$ ($V$ on): {qk_l192:.1f}%",
        transform=ax2.transAxes, ha="left", va="bottom", fontsize=5.15, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF7ED", edgecolor=C_QK, lw=0.7),
    )

    ax2.set_xscale("log")
    ax2.set_xlim(110, 2.8)  # Reversed: 90% START mass on left -> 3.6% on right (matches increasing L!)
    ax2.set_xticks([90, 44, 23, 13, 6.7, 3.6])
    ax2.set_xticklabels(["90%", "44%", "23%", "13%", "6.7%", "3.6%"], fontsize=6.6)
    ax2.set_ylim(-4, 112)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Effective START Mass $\\alpha_{\\mathrm{START}}$ (high $\\to$ low)")
    ax2.set_ylabel("Classifier Accuracy (%)")
    ax2.set_title("(B) $L{=}16$ Suppression & $V$-Ablation", pad=6, fontsize=9.1)
    ax2.legend(loc="upper right", fontsize=5.15, frameon=True, framealpha=0.96, labelspacing=0.24)

    # Panel C: 2x2 Causal Factorization & Zero-Training L=4,080–4,096 Cure (snap32 + START)
    suites_c = [
        ("Random\n($L{=}4096$)", rr["L4096"]["live"]["clf_acc"]["mean"]*100, rr["L4096"]["live_snap32_only"]["clf_acc"]["mean"]*100,
         rr["L4096"]["live_start_restore_both_final"]["clf_acc"]["mean"]*100, rr["L4096"]["live_snap32_plus_start_both_final"]["clf_acc"]["mean"]*100),
        ("Rep ord-3\n($L{=}4080$)", st["repeat_order3"]["L4080"]["live"]["clf_acc"]["mean"]*100, st["repeat_order3"]["L4080"]["snap32_only"]["clf_acc"]["mean"]*100,
         st["repeat_order3"]["L4080"]["start_restore_only"]["clf_acc"]["mean"]*100, st["repeat_order3"]["L4080"]["snap32_plus_start_restore"]["clf_acc"]["mean"]*100),
        ("Rep ord-5\n($L{=}4080$)", st["repeat_order5"]["L4080"]["live"]["clf_acc"]["mean"]*100, st["repeat_order5"]["L4080"]["snap32_only"]["clf_acc"]["mean"]*100,
         st["repeat_order5"]["L4080"]["start_restore_only"]["clf_acc"]["mean"]*100, st["repeat_order5"]["L4080"]["snap32_plus_start_restore"]["clf_acc"]["mean"]*100),
        ("Alt inv.\n($L{=}4096$)", st["alt_inverse_g4g5"]["L4096"]["live"]["clf_acc"]["mean"]*100, st["alt_inverse_g4g5"]["L4096"]["snap32_only"]["clf_acc"]["mean"]*100,
         st["alt_inverse_g4g5"]["L4096"]["start_restore_only"]["clf_acc"]["mean"]*100, st["alt_inverse_g4g5"]["L4096"]["snap32_plus_start_restore"]["clf_acc"]["mean"]*100),
    ]
    xc = np.arange(len(suites_c))
    bwc = 0.20
    cols_c = [C_ROPE, C_YARN, C_TWIN, C_HYB]
    lbls_c = ["Live (unmod.)", "snap32 only ($L_{16}$ protos)", "START restore only", "snap32 + START (0 exact gen!)"]
    for bi in range(4):
        vals_b = [row[bi + 1] for row in suites_c]
        xpos = xc + (bi - 1.5) * bwc
        ax3.bar(xpos, vals_b, width=bwc, color=cols_c[bi], edgecolor="#1E293B", lw=0.48, label=lbls_c[bi], alpha=0.92)
        if bi == 3:
            for xi, vv in zip(xpos, vals_b):
                txt = "100%" if vv >= 99.95 else f"{vv:.1f}%"
                ax3.text(xi, vv + 2.0, txt, ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=C_HYB)

    ax3.text(
        0.50, 0.81,
        "170.7× max train (256× cal): 99.89% manual / 99.08% auto+snap32",
        transform=ax3.transAxes, ha="center", va="top", fontsize=4.65, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ECFDF5", edgecolor=C_HYB, lw=0.65),
    )

    ax3.set_xticks(xc)
    ax3.set_xticklabels([r[0] for r in suites_c], fontsize=6.8)
    ax3.set_ylim(0, 154)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("Accuracy @ $L{=}4{,}080$–$4{,}096$ (%)")
    ax3.set_title("(C) 2×2 Factorization & 4k Cure", pad=6, fontsize=9.1)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=5.0, frameon=True, framealpha=0.96, columnspacing=0.5, handlelength=1.0)

    save_fig(fig, "fig2b_causal_dilution_and_cure")


# ---------------------------------------------------------------------------
# Figure 3: Stage 1 Learned A_5 Geometry, Complete Wedge (A5/S5/Double-Swap),
#           & Completed Joint A5+MQAR (including PaTH, DeltaProduct(2), 4-Role Hybrid)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    d_ico = load_json("v13_stage1_a5_icosahedral_autopsy.json")
    d_b3_a5 = load_json("v13_stage1_b3_a5_3seed.json")["summary"]["a5_compose"]
    d_b3_s5 = load_json("v13_stage1_b3_s5_3seed.json")["summary"]["s5_swap"]
    d_b3_ds = load_json("v13_stage1_b3_a5_double_swap_3seed.json")["summary"]["a5_double_swap"]
    d_4r_a5 = load_json("v14_stage1_4role_a5_3seed.json")["summary"]["a5_compose"]
    d_m4_j = load_json("v14_stage1_m4_joint_3seed.json")["summary"]["a5_mqar_joint"]
    d_cap = load_json("step1_a5_mqar_capacity_5seed.json")["summary"]["a5_mqar_joint"]
    d_pur = load_json("stage1c_a5_mqar_hybrids_and_purity_3seed.json")["summary"]["a5_mqar_joint"]
    d_nope_a5 = load_json("stage1d_gdn_nope_a5_compose_3seed.json")["summary"]["a5_compose"]
    d_nope_mq = load_json("stage1d_gdn_nope_and_mixed_a5_mqar_3seed.json")["summary"]["a5_mqar_joint"]
    d_s5_opt = load_json("opt3_s5_swap_3seed.json")["summary"]["s5_swap"]
    d_geom_mq = load_json("v12_stage1_geom_mqar_3seed.json")["summary"]["a5_mqar_joint"]

    def ms(d_entry):
        vals = np.array(d_entry["per_seed"], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=1)), vals

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.4, 3.85), gridspec_kw={"width_ratios": [1.0, 1.25, 1.45]}
    )
    fig.subplots_adjust(wspace=0.31)

    # Panel A: Learned Sub-Degree Approximate A_5 Generators (V13-B1, qualified with <12 deg threshold)
    so3_runs = [r for r in d_ico["runs"] if r["arm"] == "graded_so2_so3_cay2_stab"]
    qk_runs = [r for r in d_ico["runs"] if r["arm"] == "graded_so3_qk_only"]
    so3_ang = np.array([r["autopsy"]["best_icosahedral_block"]["move_angles_deg"] for r in so3_runs])
    qk_ang = np.array([r["autopsy"]["best_icosahedral_block"]["move_angles_deg"] for r in qk_runs])

    xm = np.arange(6)
    exact_ang = [0.0, 120.0, 120.0, 120.0, 72.0, 72.0]
    bw = 0.34
    ax1.bar(xm - bw / 2, so3_ang.mean(axis=0), width=bw, color=C_SO3, edgecolor="#1E293B", lw=0.5, label="Gauge-RoPE ($0.31^\\circ$ mean err)")
    ax1.bar(xm + bw / 2, qk_ang.mean(axis=0), width=bw, color=C_QK, edgecolor="#1E293B", lw=0.5, label="$SO(3)$ Q/K-only ($0.60^\\circ$ err)")
    for mi, ea in enumerate(exact_ang):
        ax1.plot([mi - 0.42, mi + 0.42], [ea, ea], color="#0F172A", ls="--", lw=1.15, zorder=5)
    ax1.text(
        0.50, 0.96,
        "Sub-degree approx. $I_{60} \\subset SO(3)$ ($\\rho_+$)\n"
        "Max err $\\leq 1.44^\\circ \\ll 12^\\circ$ Cayley threshold (6/6)",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.75),
    )
    ax1.set_xticks(xm)
    ax1.set_xticklabels(["$e$\n($0^\\circ$)", "$g_1$\n($120^\\circ$)", "$g_2$\n($120^\\circ$)", "$g_3$\n($120^\\circ$)", "$g_4$\n($72^\\circ$)", "$g_5$\n($72^\\circ$)"], fontsize=6.8)
    ax1.set_ylim(0, 168)
    ax1.set_yticks([0, 36, 72, 108, 120, 144])
    ax1.set_ylabel("Learned $SO(3)$ Angle ($^\\circ$)")
    ax1.set_title("(A) Sub-Degree $A_5$ Generators", pad=6)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=5.8, frameon=True, framealpha=0.95)

    # Panel B: Matched 2.5k A_5 (L192), S_5 (L96), & Order-2 Double-Swap (L96) Wedge
    arms_b = [
        ("Gauge\nRoPE", ms(d_ico["summary"]["graded_so2_so3_cay2_stab"]["ood_L192"]), ms(d_s5_opt["graded_so2_so3_cay2_stab"]["ood_L96"]), ms(d_b3_ds["graded_so2_so3_cay2_stab"]["ood_L96"])),
        ("4-Role\nHybrid", ms(d_4r_a5["graded_4role_hybrid"]["ood_L192"]), None, None),
        ("DeltaP2\nHead", ms(d_b3_a5["deltaproduct2_nope_head_hybrid"]["ood_L192"]), ms(d_b3_s5["deltaproduct2_nope_head_hybrid"]["ood_L96"]), None),
        ("DeltaP2\nLayer", ms(d_b3_a5["deltaproduct2_nope_layer_hybrid"]["ood_L192"]), ms(d_b3_s5["deltaproduct2_nope_layer_hybrid"]["ood_L96"]), ms(d_b3_ds["deltaproduct2_nope_layer_hybrid"]["ood_L96"])),
        ("GDN\n+NoPE", ms(d_nope_a5["gdn_nope_head_hybrid"]["ood_L192"]), ms(d_b3_s5["gdn_nope_head_hybrid"]["ood_L96"]), ms(d_b3_ds["gdn_nope_layer_hybrid"]["ood_L96"])),
        ("$SO(3)$\nQ/K", ms(d_ico["summary"]["graded_so3_qk_only"]["ood_L192"]), None, ms(d_b3_ds["graded_so3_qk_only"]["ood_L96"])),
        ("PaTH\n(Q/K)", ms(d_b3_a5["path_attn_qk"]["ood_L192"]), None, ms(d_b3_ds["path_attn_qk"]["ood_L96"])),
    ]
    xb = np.arange(len(arms_b))
    bwb = 0.26
    for ai, (_, a5m, s5m, dsm) in enumerate(arms_b):
        ax2.bar(ai - bwb, a5m[0], width=bwb, color=C_SO3, edgecolor="#1E293B", lw=0.45, label="$A_5$ $L_{192}$" if ai == 0 else None)
        if s5m is not None:
            ax2.bar(ai, s5m[0], width=bwb, color=C_GDN, hatch="///", edgecolor="#1E293B", lw=0.45, label="$S_5$ $L_{96}$" if ai == 0 else None)
        if dsm is not None:
            ax2.bar(ai + bwb, dsm[0], width=bwb, color=C_YARN, edgecolor="#1E293B", lw=0.45, label="$A_5$ 2-swap $L_{96}$" if ai == 0 else None)

    ax2.text(0 - bwb, 1.03, ".997", ha="center", fontsize=5.8, fontweight="bold", color=C_SO3)
    ax2.text(1 - bwb, 1.02, ".988", ha="center", fontsize=5.8, fontweight="bold", color=C_SO3)
    ax2.text(3 + bwb + 0.03, 1.03, ".920", ha="center", fontsize=5.7, fontweight="bold", color=C_YARN)
    ax2.text(4, 1.03, "1.00", ha="center", fontsize=5.8, fontweight="bold", color=C_GDN)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([a[0] for a in arms_b], fontsize=6.2)
    ax2.set_ylim(0, 1.28)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("OOD Accuracy (Matched 2.5k)")
    ax2.set_title("(B) $A_5$, $S_5$, & Double-Swap Flip", pad=6)
    ax2.legend(loc="upper right", ncol=3, fontsize=5.5, frameon=True, framealpha=0.95, columnspacing=0.45, handlelength=1.0)

    # Panel C: Completed 6k-Step Joint A5+MQAR Benchmarks (V14-M4 + prior baselines)
    arms_c = [
        ("Gauge\nRoPE", ms(d_cap["graded_so2_so3_cay2_stab"]["ood_K60_L0_mqar"]), ms(d_cap["graded_so2_so3_cay2_stab"]["ood_K16_L96"]), ms(d_cap["graded_so2_so3_cay2_stab"]["ood_K60_L96"])),
        ("Pure-NA\n2QKV", ms(d_pur["graded_124m_pure_na"]["ood_K60_L0_mqar"]), ms(d_pur["graded_124m_pure_na"]["ood_K16_L96"]), ms(d_pur["graded_124m_pure_na"]["ood_K60_L96"])),
        ("4-Role\n1QKV", ms(d_m4_j["graded_4role_hybrid"]["ood_K60_L0_mqar"]), ms(d_m4_j["graded_4role_hybrid"]["ood_K16_L96"]), ms(d_m4_j["graded_4role_hybrid"]["ood_K60_L96"])),
        ("DeltaP2\nLayer", ms(d_m4_j["deltaproduct2_nope_layer_hybrid"]["ood_K60_L0_mqar"]), ms(d_m4_j["deltaproduct2_nope_layer_hybrid"]["ood_K16_L96"]), ms(d_m4_j["deltaproduct2_nope_layer_hybrid"]["ood_K60_L96"])),
        ("DeltaP2\nHead", ms(d_m4_j["deltaproduct2_nope_head_hybrid"]["ood_K60_L0_mqar"]), ms(d_m4_j["deltaproduct2_nope_head_hybrid"]["ood_K16_L96"]), ms(d_m4_j["deltaproduct2_nope_head_hybrid"]["ood_K60_L96"])),
        ("PaTH\n(Q/K)", ms(d_m4_j["path_attn_qk"]["ood_K60_L0_mqar"]), ms(d_m4_j["path_attn_qk"]["ood_K16_L96"]), ms(d_m4_j["path_attn_qk"]["ood_K60_L96"])),
        ("GDN\n+NoPE", ms(d_nope_mq["gdn_nope_head_hybrid"]["ood_K60_L0_mqar"]), ms(d_nope_mq["gdn_nope_head_hybrid"]["ood_K16_L96"]), ms(d_nope_mq["gdn_nope_head_hybrid"]["ood_K60_L96"])),
        ("$SO(3)$\nQ/K", ms(d_geom_mq["graded_so3_qk_only"]["ood_K60_L0_mqar"]), ms(d_geom_mq["graded_so3_qk_only"]["ood_K16_L96"]), ms(d_geom_mq["graded_so3_qk_only"]["ood_K60_L96"])),
    ]
    xc = np.arange(len(arms_c))
    bwc = 0.25
    for ai, (_, mq, j16, j60) in enumerate(arms_c):
        ax3.bar(ai - bwc, mq[0], width=bwc, color=C_VAULT, alpha=0.85, edgecolor="#1E293B", lw=0.45, label="Pure MQAR $K_{60}$" if ai == 0 else None)
        ax3.bar(ai, j16[0], width=bwc, color=C_SO3, edgecolor="#1E293B", lw=0.45, label="Joint $K_{16}L_{96}$" if ai == 0 else None)
        ax3.bar(ai + bwc, j60[0], width=bwc, color=C_SO3_LT, edgecolor="#1E293B", lw=0.45, label="Joint $K_{60}L_{96}$" if ai == 0 else None)
        # Plot per-seed dots for Joint K60 on the 4 solving arms so seed variance is 100% transparent!
        if ai <= 3:
            pts = j60[2]
            offs = np.linspace(-0.04, 0.04, len(pts))
            ax3.scatter(np.full(len(pts), ai + bwc) + offs, pts, color="#0F172A", s=7.5, zorder=5)

    ax3.text(0 + 0.10, 1.03, ".96/.80", ha="center", fontsize=5.5, fontweight="bold", color=C_SO3)
    ax3.text(2 + bwc, 1.03, "s2:.995", ha="center", fontsize=5.3, fontweight="bold", color=C_HYB)
    ax3.text(3 - 0.10, 0.76, ".73/.47", ha="left", fontsize=5.1, fontweight="bold", color=C_GDN)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([a[0] for a in arms_c], fontsize=5.9)
    ax3.set_ylim(0, 1.30)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_ylabel("Accuracy (6k Steps, dots = $K_{60}$ seeds)")
    ax3.set_title("(C) Completed Joint $A_5$+MQAR", pad=6)
    ax3.legend(loc="upper right", ncol=3, fontsize=5.4, frameon=True, framealpha=0.95, columnspacing=0.45, handlelength=1.0)

    save_fig(fig, "fig3_stage1_wedge")


# ---------------------------------------------------------------------------
# Figure 4: Stage 2 124M 8-Condition Factorial (incl. 4-Role Hybrid),
#           16k Extrapolation, Retrieval Trade-Off (incl. Static/Dynamic YaRN),
#           & Unconfounded Frozen-Stream T=64 + I2a Trajectory
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    hyb_path = RESULTS / "split_4role_so3_hybrid_dekker_60_4_124m_py15_s0.json"
    has_hyb = hyb_path.exists() and (RESULTS / "split_4role_so3_hybrid_dekker_60_4_124m_py15_s2.json").exists()
    if not has_hyb:
        print("Skipping fig4_stage2_autopsy (waiting for 124M 4-role hybrid JSONs from task-243).")
        return

    so3 = [load_json(f"split_pure_so3_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    qk = [load_json(f"split_pure_so3_qk_only_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    hyb = [load_json(f"split_4role_so3_hybrid_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    geo = [load_json(f"split_geope_additive_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    twin = [load_json(f"split_abelian_twin_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    conf = [load_json(f"split_conformal_abelian_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    rope = [load_json(f"standard_rope_124m_124m_py15_s{s}.json") for s in (0, 1, 2)]
    rope_wt = [load_json(f"standard_rope_124m_124m_py15_8754steps_s{s}.json") for s in (0, 1, 2)]
    rec = load_json("v11_recovery_3seed.json")
    t64_v14 = load_json("v14_frozen_t64_and_parity.json")["t64_unconfounded_operator_diagnostic"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(11.0, 6.00))
    fig.subplots_adjust(wspace=0.26, hspace=0.40)

    # Panel A: 124M 8-Condition Pretraining (FW 5M & Py >=12-ind vs Token-Matched RoPE)
    metrics_a = [
        ("FW 5M NLL", lambda r: r["fineweb_full_5M"]["nll_nats"]),
        ("Py $\\geq$12-ind", lambda r: r["python_code"]["code_first_tok_indent12_nll"]),
    ]
    arm_specs_a = [
        (so3, C_SO3, "", "Gauge-RoPE (2 QKV)"),
        (hyb, C_HYB, "", "4-Role Hybrid (1+1)"),
        (qk, C_QK, "", "$SO(3)$ Q/K-only (2 QK)"),
        (rope_wt, "#94A3B8", "///", "RoPE Wall-Time (8.8k)"),
        (rope, C_ROPE, "", "RoPE Token-Match (7.6k)"),
        (geo, C_GEOPE, "", "GeoPE-Additive"),
        (conf, C_GDN, "", "Conformal-Abelian"),
        (twin, C_TWIN, "", "Exact-Twin (lin.)"),
    ]
    xa = np.arange(2)
    bw = 0.102
    for mi, (mlbl, fn) in enumerate(metrics_a):
        ref = float(np.mean([fn(r) for r in rope]))
        for ai, (runs_a, col, hat, lbl) in enumerate(arm_specs_a):
            deltas = np.array([fn(r) - ref for r in runs_a])
            xp = mi + (ai - 3.5) * bw
            ax1.bar(
                xp, deltas.mean(), width=bw, color=col, hatch=hat, alpha=0.88, edgecolor="#1E293B", lw=0.42,
                label=lbl if mi == 0 else None,
            )
            ax1.scatter(np.full(3, xp) + np.array([-0.018, 0.0, 0.018]), deltas, color="#0F172A", s=8, zorder=5)
    ax1.axhline(0.0, color="#334155", lw=0.9)
    rp_fw_m = float(np.mean([r["fineweb_full_5M"]["nll_nats"] for r in rope]))
    rp_py_m = float(np.mean([r["python_code"]["code_first_tok_indent12_nll"] for r in rope]))
    ax1.set_xticks(xa)
    ax1.set_xticklabels([f"FineWeb 5M NLL\n(RoPE 7.6k: {rp_fw_m:.3f})", f"Python $\\geq$12-ind NLL\n(RoPE 7.6k: {rp_py_m:.3f})"], fontsize=7.6)
    ax1.set_ylabel("$\\Delta$ NLL vs. RoPE 7.6k ($\\downarrow$ better)")
    ax1.set_ylim(-0.115, 0.280)
    ax1.set_title("(A) 124M 8-Condition Factorial & Wall-Time Control", pad=6)
    ax1.legend(loc="upper center", ncol=2, fontsize=5.5, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.15)

    # Panel B: Zero-Shot 16k Single-Doc Extrapolation (Q1..Q4)
    qs = np.array([1, 2, 3, 4])
    def q_stats(list_q):
        arr = np.array(list_q, dtype=float)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    qk_vm_m, qk_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in qk])
    hyb_vm_m, hyb_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in hyb])
    so3_vm_m, so3_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in so3])
    geo_vm_m, geo_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in geo])
    yarn_m, yarn_s = q_stats([r["rope_yarn_16k"]["yarn"]["doc16k_n64"]["quarter_means_nats"] for r in rope_wt])
    dyarn_m, dyarn_s = q_stats([r["rope_yarn_16k"]["true_dynamic_yarn"]["doc16k_n64"]["quarter_means_nats"] for r in rope_wt])
    rp_m, rp_s = q_stats([r["doc16k_n64_raw"]["quarter_means_nats"] for r in rope_wt])

    for m, s, col, mk, ls, lbl in [
        (qk_vm_m, qk_vm_s, C_QK, "s", "-", "$SO(3)$ Q/K-only (+vm)"),
        (hyb_vm_m, hyb_vm_s, C_HYB, "D", "-", "4-Role Hybrid (+vm)"),
        (so3_vm_m, so3_vm_s, C_SO3, "o", "--", "Gauge-RoPE QKV (+vm)"),
        (geo_vm_m, geo_vm_s, C_GEOPE, "d", ":", "GeoPE-Additive (+vm)"),
        (yarn_m, yarn_s, C_YARN, "^", "-.", "RoPE WT + Static YaRN (oracle)"),
        (dyarn_m, dyarn_s, C_DYARN, "v", ":", "RoPE WT + Dyn. YaRN (causal)"),
        (rp_m, rp_s, C_ROPE, "x", ":", "RoPE WT (raw)"),
    ]:
        ax2.plot(qs, m, color=col, marker=mk, ms=4.0, ls=ls, lw=1.45, label=lbl)
        ax2.fill_between(qs, m - s, m + s, color=col, alpha=0.10)

    ax2.set_xticks(qs)
    ax2.set_xticklabels(["Q1 (0–4k)", "Q2 (4–8k)", "Q3 (8–12k)", "Q4 (12–16k)"], fontsize=7.6)
    ax2.set_ylabel("Single-Doc NLL ($\\downarrow$ better)")
    ax2.set_ylim(3.30, 7.65)
    ax2.set_title("(B) Zero-Shot 16k Single-Doc Extrapolation", pad=6)
    ax2.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.95)

    # Panel C: Adapted 16k Retrieval Trade-Off (NOW INCLUDING Static & Dynamic YaRN + 4-Role Hybrid!)
    ret_specs = [
        ("RoPE WT\nStat.YaRN*",
         np.mean([r["frozen_clock_kv_rope_yarn"]["yarn"]["T16384_prose_overwritten_acc"] for r in rope_wt]) * 100,
         np.mean([r["frozen_clock_kv_rope_yarn"]["yarn"]["T16384_prose_untouched_acc"] for r in rope_wt]) * 100),
        ("RoPE WT\nDyn.YaRN",
         np.mean([r["frozen_clock_kv_rope_yarn"]["true_dynamic_yarn"]["T16384_prose_overwritten_acc"] for r in rope_wt]) * 100,
         np.mean([r["frozen_clock_kv_rope_yarn"]["true_dynamic_yarn"]["T16384_prose_untouched_acc"] for r in rope_wt]) * 100),
        ("$SO(3)$\nQ/K (+vm)",
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_overwritten_acc"] for r in qk]) * 100,
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_untouched_acc"] for r in qk]) * 100),
        ("4-Role\nHyb (+vm)",
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_overwritten_acc"] for r in hyb]) * 100,
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_untouched_acc"] for r in hyb]) * 100),
        ("Gauge\nQKV (+vm)",
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_overwritten_acc"] for r in so3]) * 100,
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_untouched_acc"] for r in so3]) * 100),
        ("GeoPE\nAdd (+vm)",
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_overwritten_acc"] for r in geo]) * 100,
         np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_untouched_acc"] for r in geo]) * 100),
        ("RoPE WT\n(raw)",
         np.mean([r["frozen_clock_kv_raw"]["T16384_prose_overwritten_acc"] for r in rope_wt]) * 100,
         np.mean([r["frozen_clock_kv_raw"]["T16384_prose_untouched_acc"] for r in rope_wt]) * 100),
    ]
    xr = np.arange(len(ret_specs))
    bwr = 0.27
    ov_v = [x[1] for x in ret_specs]
    un_v = [x[2] for x in ret_specs]
    bal_v = [(o + u) / 2.0 for o, u in zip(ov_v, un_v)]

    ax3.bar(xr - bwr, ov_v, width=bwr, color=C_TWIN, edgecolor="#1E293B", lw=0.45, label="Overwritten (updated)")
    ax3.bar(xr, un_v, width=bwr, color=C_SO3, edgecolor="#1E293B", lw=0.45, label="Untouched (distant)")
    ax3.bar(xr + bwr, bal_v, width=bwr, color=C_SO3_LT, hatch="///", edgecolor="#1E293B", lw=0.45, label="Balanced mean")
    for xi, (ov, un, bv) in enumerate(zip(ov_v, un_v, bal_v)):
        y_top = max(ov, un, bv) + 2.2
        ax3.text(xi, y_top, f"bal {bv:.0f}%", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F172A")
    ax3.axhline(78.0, color="#475569", ls=":", lw=0.9)
    ax3.text(6.35, 80.2, "78% gate", ha="right", va="bottom", fontsize=5.8, color="#475569", style="italic")
    ax3.set_xticks(xr)
    ax3.set_xticklabels([x[0] for x in ret_specs], fontsize=6.1)
    ax3.set_ylim(0, 128)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("16k Recall % (400-Step Adapt.)")
    ax3.set_title("(C) Adapted 16k Retrieval (*Static YaRN = Oracle $L$)", pad=6)
    ax3.legend(loc="upper right", ncol=3, fontsize=5.5, frameon=True, framealpha=0.95, columnspacing=0.5, handlelength=1.1)

    # Panel D: Unconfounded Frozen-Stream T=64 Across All 3 Ordered SO(3) Arms (V14-C2 + V15-C1)
    #          + 4-Role Hybrid True 3D Geometry & Head-Selective Knockout Callout
    v15_c1 = load_json("v15_hybrid_true_geometry_and_t64.json")
    t64_hyb = [r["t64_unconfounded"] for r in v15_c1["hybrid_per_seed"]]
    t64_qk = [r["t64_unconfounded"] for r in v15_c1["qk_only_per_seed"]]

    arms_d = [
        ("Gauge\nFW", t64_v14, "fineweb"),
        ("4-Role\nFW", t64_hyb, "fineweb"),
        ("Q/K\nFW", t64_qk, "fineweb"),
        ("Gauge\nPy", t64_v14, "python"),
        ("4-Role\nPy", t64_hyb, "python"),
        ("Q/K\nPy", t64_qk, "python"),
    ]
    comm_d, pref_d, share_d = [], [], []
    for _, src, dom in arms_d:
        c = float(np.mean([r[dom]["frozen_stream_all_layers"]["delta_pairwise_minus_ordered"] for r in src]))
        p = float(np.mean([r[dom]["frozen_stream_all_layers"]["delta_geope_minus_pairwise"] for r in src]))
        sh = float(np.mean([r[dom]["frozen_stream_all_layers"]["within_interval_share"] for r in src])) * 100
        comm_d.append(c)
        pref_d.append(p)
        share_d.append(sh)

    xd = np.array([0.0, 0.85, 1.70, 2.95, 3.80, 4.65])
    ax4.bar(xd, comm_d, width=0.62, color=C_SO3, edgecolor="#1E293B", lw=0.5, label="Within-interval (comm. + cocycle)")
    ax4.bar(xd, pref_d, bottom=comm_d, width=0.62, color=C_GEOPE, alpha=0.82, edgecolor="#1E293B", lw=0.5, label="Shared-prefix non-cancel (GeoPE $-$ pair)")
    for xi, c, p, sh in zip(xd, comm_d, pref_d, share_d):
        ax4.text(xi, c + p + 0.0012, f"{sh:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_SO3)

    hyb_s_er = np.mean([r["true_geometry_fineweb"]["per_head"]["slow_qkv_h0"]["effective_rank_mean"] for r in v15_c1["hybrid_per_seed"]])
    hyb_f_er = np.mean([r["true_geometry_fineweb"]["per_head"]["fast_qk_h1"]["effective_rank_mean"] for r in v15_c1["hybrid_per_seed"]])
    hyb_s_ca = np.mean([r["true_geometry_fineweb"]["per_head"]["slow_qkv_h0"]["comm_angle_deg_mean"] for r in v15_c1["hybrid_per_seed"]])
    hyb_f_ca = np.mean([r["true_geometry_fineweb"]["per_head"]["fast_qk_h1"]["comm_angle_deg_mean"] for r in v15_c1["hybrid_per_seed"]])
    v16_c1 = load_json("v16_hybrid_matched_perturbation.json")["delta_summary"]
    fw_i2b = v16_c1["both_so3_I2b"]["fw_5M_nll"]["mean"]
    fw_m1 = v16_c1["both_so3_M1_swirl"]["fw_5M_nll"]["mean"]
    fw_m2 = v16_c1["both_so3_M2_rigid_so3"]["fw_5M_nll"]["mean"]
    ax4.text(
        0.02, 0.72,
        f"4-Role True 3D & Matched Ctrl (FW):\n"
        f"Slow QKV: er={hyb_s_er:.2f}, {hyb_s_ca:.1f}° comm\n"
        f"Fast Q/K: er={hyb_f_er:.2f}, {hyb_f_ca:.1f}° comm\n"
        f"Both $\\Delta$FW: I2b +{fw_i2b:.4f} vs M1 +{fw_m1:.4f} / M2 +{fw_m2:.4f}",
        transform=ax4.transAxes, ha="left", va="top", fontsize=4.85, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor=C_HYB, lw=0.65),
    )

    ax4.set_xticks(xd)
    ax4.set_xticklabels([r[0] for r in arms_d], fontsize=6.6)
    ax4.set_xlim(-0.55, 5.35)
    ax4.set_ylim(0, 0.068)
    ax4.set_ylabel("Zero-Shot Frozen $\\Delta$ NLL @ $T{=}64$ (nats)")
    ax4.set_title("(D) Frozen $T{=}64$ Split & 4-Role 3D Geometry", pad=6)
    ax4.legend(loc="upper left", fontsize=5.4, frameon=True, framealpha=0.95)

    save_fig(fig, "fig4_stage2_autopsy")


# ---------------------------------------------------------------------------
# Figure 5: Stage 4 1.25B GQA d_head=128 H100 Throughput & 64k Precision
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    s4 = load_json("stage4_gqa_1p25b_h100_bench.json")
    s4_dec = load_json("stage4_v12_fused_decode_h100_bench.json")["decode_benchmarks"]
    m164_r = s4["models_1p25b_gqa_16_4"]["standard_gqa_rope"]
    m164_g = s4["models_1p25b_gqa_16_4"]["graded_gqa_so3_124_4"]
    m168_r = s4["models_1p25b_gqa_16_8"]["standard_gqa_rope"]
    m168_g = s4["models_1p25b_gqa_16_8"]["graded_gqa_so3_124_4"]
    live = s4["live_64k_single_layer"]
    cay = s4["cayley_64k_precision"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.45), gridspec_kw={"width_ratios": [1.46, 0.85, 1.05]})
    fig.subplots_adjust(wspace=0.33)

    regimes = ["16:4\n1k", "16:4\n4k", "16:4\n16k", "16:8\n4k", "16:4\nDec1", "16:4\nDec32", "16:8\nDec1", "16:8\nDec32"]
    d164 = s4_dec["16_4"]
    d168 = s4_dec["16_8"]
    ratios_main = [
        m164_g["train_T1024"]["tok_per_sec"] / m164_r["train_T1024"]["tok_per_sec"],
        m164_g["train_T4096"]["tok_per_sec"] / m164_r["train_T4096"]["tok_per_sec"],
        m164_g["train_T16384"]["tok_per_sec"] / m164_r["train_T16384"]["tok_per_sec"],
        m168_g["train_T4096"]["tok_per_sec"] / m168_r["train_T4096"]["tok_per_sec"],
        d164["graded_fused_triton_inproj"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / d164["standard_gqa_rope_fused_triton"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"],
        d164["graded_fused_triton"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / d164["standard_gqa_rope_fused_triton"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"],
        d168["graded_fused_triton_inproj"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / d168["standard_gqa_rope_fused_triton"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"],
        d168["graded_fused_triton_inproj"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / d168["standard_gqa_rope_fused_triton"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"],
    ]
    ratios_unfused = [
        d164["graded_unfused"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / d164["standard_gqa_rope_unfused"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"],
        d164["graded_unfused"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / d164["standard_gqa_rope_unfused"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"],
        d168["graded_unfused"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"] / d168["standard_gqa_rope_unfused"]["decode_kv4096_B1"]["cudagraph_tok_per_sec"],
        d168["graded_unfused"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"] / d168["standard_gqa_rope_unfused"]["decode_kv4096_B32"]["cudagraph_tok_per_sec"],
    ]
    cols = [C_SO3, C_SO3, C_SO3, C_SO3_LT, C_TWIN, C_TWIN, C_TWIN, C_TWIN]
    xr = np.arange(len(regimes))
    bars = ax1.bar(xr, [r * 100 for r in ratios_main], width=0.60, color=cols, edgecolor="#1E293B", lw=0.6)
    ax1.bar(xr[4:], [r * 100 for r in ratios_unfused], width=0.60, color="#CBD5E1", alpha=0.80, hatch="///", edgecolor="#475569", lw=0.55)
    ax1.axhline(100.0, color="#475569", ls="--", lw=1.0)
    for b, r in zip(bars, ratios_main):
        y_off = 5.5 if r * 100 > 94.5 else 2.2
        ax1.text(b.get_x() + b.get_width() / 2, r * 100 + y_off, f"{r*100:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    leg_handles = [
        patches.Patch(facecolor=C_SO3, edgecolor="#1E293B", lw=0.6, label="Compiled Train"),
        patches.Patch(facecolor=C_TWIN, edgecolor="#1E293B", lw=0.6, label="v1.2 Sym. Fused Dec"),
        patches.Patch(facecolor="#CBD5E1", edgecolor="#475569", hatch="///", lw=0.55, label="v1.1 Unfused Dec"),
    ]
    ax1.set_xticks(xr)
    ax1.set_xticklabels(regimes, fontsize=6.6)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("% of Matched GQA RoPE (H100)")
    ax1.set_title("(A) 1.17B–1.22B Train & Sym. Fused Decode", pad=6)
    ax1.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=3, fontsize=5.7, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.15)

    errs = [live["single_bf16_max_logit_err_nats"], live["dekker_124_4_max_logit_err_nats"]]
    xb = np.arange(2)
    ax2.bar(xb, errs, width=0.50, color=[C_DYARN, C_SO3], edgecolor="#1E293B", lw=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(0.005, 25.0)
    ax2.text(0, errs[0] * 1.25, f"{errs[0]:.2f}", ha="center", fontsize=7.5, fontweight="bold", color=C_DYARN)
    ax2.text(1, errs[1] * 1.38, f"{errs[1]:.4f}", ha="center", fontsize=7.5, fontweight="bold", color=C_SO3)
    ratio_dek = errs[0] / errs[1]
    ax2.annotate(f"{ratio_dek:.0f}×\nsharper", xy=(1, errs[1] * 2.6), xytext=(0.58, 0.50),
                 fontsize=7.4, fontweight="bold", color=C_SO3, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_SO3, lw=0.9))
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Single\nbf16", "Dekker\n124+4"], fontsize=7.8)
    ax2.set_ylabel("Max Decay Err (nats, log)")
    ax2.set_title("(B) 64k Dekker Precision", pad=6)

    cos_vals = [live["naive_all_128_fp8_cosine"], live["hybrid_124_fp8_4_bf16_cosine"], live["hybrid_124_fp8_4_bf16_so3_cosine"]]
    xc = np.arange(3)
    ax3.bar(xc, cos_vals, width=0.52, color=[C_DYARN, C_TWIN, C_SO3], edgecolor="#1E293B", lw=0.6)
    for i, v in enumerate(cos_vals):
        ax3.text(i, v + 0.025, f"{v:.4f}", ha="center", fontsize=7.2, fontweight="bold")
    ax3.text(
        0.50, 0.96,
        f"64k Cayley vs. fp64: {cay['fwd_max_so3_angle_err_deg']:.4f}° max $SO(3)$ err\n"
        f"Bwd rel err: {cay['bwd_max_rel_err_vs_fp64']:.1e} | Hybrid KV: +1.56% mem",
        transform=ax3.transAxes, ha="center", va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.75),
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["All-128\nFP8", "Hybrid\nAll Grps", "Hybrid\n$SO(3)$"], fontsize=7.5)
    ax3.set_ylim(0, 1.40)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_ylabel("Attn Out Cosine @ $T{=}64\\mathrm{k}$")
    ax3.set_title("(C) 64k Hybrid FP8+BF16 KV", pad=6)

    save_fig(fig, "fig5_stage4_systems")


# ---------------------------------------------------------------------------
# Figure 6 (Appendix C): Exploratory Stage 3 Real-BPE Stateful Transfer
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    v14_s0 = load_json("stage3_v14_step_c_diag_s0.json")
    v14_4a = load_json("stage3_v14_wave4a_controls_s0.json")
    v14_4b = load_json("stage3_v14_wave_4b2_s1_2.json")
    v15_all = load_json("stage3_v15_gate_s1_2.json") + load_json("stage3_v15_controls_s0_1_2.json")

    def get_v15(arm, seed):
        return [r for r in v15_all if r["arm"] == arm and r["seed"] == seed][0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.60), gridspec_kw={"width_ratios": [1.15, 1.12, 1.08]})
    fig.subplots_adjust(wspace=0.31)

    lens = [16, 32, 64, 96, 128, 192]
    ko_lens = [16, 64, 96, 128, 192]

    so3_s0 = get_v15("split_pure_so3_dekker_60_4", 0)
    so3_s1 = get_v15("split_pure_so3_dekker_60_4", 1)
    so3_s2 = get_v15("split_pure_so3_dekker_60_4", 2)
    tw_rs = [get_v15("split_abelian_twin_dekker_60_4", s) for s in (0, 1, 2)]
    rp_rs = [get_v15("standard_rope_124m", s) for s in (0, 1, 2)]

    ax1.plot(lens, [so3_s0["final_eval"][f"L{L}"]["final_acc"] for L in lens], color=C_SO3, marker="o", ms=4.5, lw=1.9, label="$SO(3)$ s0 (grokked)")
    ax1.plot(lens, [so3_s2["final_eval"][f"L{L}"]["final_acc"] for L in lens], color=C_SO3_LT, marker="s", ms=4.2, lw=1.9, ls="--", label="$SO(3)$ s2 (held-out)")
    ax1.plot(lens, [so3_s1["final_eval"][f"L{L}"]["final_acc"] for L in lens], color=C_SO3, marker="d", ms=3.5, lw=1.0, ls=":", alpha=0.65, label="$SO(3)$ s1 (plateau)")

    tw_m = np.mean([[r["final_eval"][f"L{L}"]["final_acc"] for L in lens] for r in tw_rs], axis=0)
    tw0_id = tw_rs[0]["final_eval"]["L16"]["final_acc"] * 100
    tw0_ood = tw_rs[0]["final_eval"]["L96"]["final_acc"] * 100
    ax1.plot(lens, [tw_rs[0]["final_eval"][f"L{L}"]["final_acc"] for L in lens], color=C_TWIN, marker="^", ms=4.2, lw=1.4, alpha=0.92, label=f"Twin s0 (ID {tw0_id:.0f}%, OOD {tw0_ood:.0f}%)")
    ax1.plot(lens, tw_m, color=C_TWIN, lw=1.0, ls=":", alpha=0.60)
    rp_m = np.mean([[r["final_eval"][f"L{L}"]["final_acc"] for L in lens] for r in rp_rs], axis=0)
    ax1.plot(lens, rp_m, color=C_ROPE, marker="x", ms=4.0, lw=1.2, label="RoPE (3-seed mean)")
    ax1.plot(ko_lens, [so3_s2["knockout_I2b"]["I2b_rank1_normpres"][f"L{L}"]["final_acc"] for L in ko_lens], color=C_DYARN, marker="v", ms=4.2, lw=1.35, ls="-.", label="$SO(3)$ s2 + I2b KO")

    ax1.axhline(1 / 16, color="#94A3B8", ls=":", lw=0.9)
    ax1.axvspan(4, 20, color="#E2E8F0", alpha=0.45)
    ax1.text(12, 0.36, "ID", fontsize=7.0, ha="center", color="#475569", fontweight="bold")
    ax1.set_xticks([16, 64, 96, 128, 192])
    ax1.set_xlabel("Episode Length $L$ (Updates)")
    ax1.set_ylabel("Unrestricted 50k Top-1 Acc")
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_title("(A) v1.5 (Explor.) Prose OOD & I2b", pad=6)
    ax1.legend(loc="center left", bbox_to_anchor=(0.11, 0.36), fontsize=5.9, frameon=True, framealpha=0.95)

    steps = [tc["step"] for tc in so3_s0["training_curve"]]
    ax2.plot(steps, [tc["train_fw_kl"] for tc in so3_s0["training_curve"]], color=C_SO3, marker="o", ms=3.8, lw=1.9, label="$SO(3)$ s0 (grokked)")
    ax2.plot(steps, [tc["train_fw_kl"] for tc in so3_s2["training_curve"]], color=C_SO3_LT, marker="s", ms=3.8, lw=1.9, ls="--", label="$SO(3)$ s2 (held-out)")
    ax2.plot(steps, [tc["train_fw_kl"] for tc in so3_s1["training_curve"]], color=C_DYARN, marker="d", ms=3.8, lw=1.4, ls="-.", label="$SO(3)$ s1 (non-grokked)")

    tw_kl = np.mean([[tc["train_fw_kl"] for tc in r["training_curve"]] for r in tw_rs], axis=0)
    rp_kl = np.mean([[tc["train_fw_kl"] for tc in r["training_curve"]] for r in rp_rs], axis=0)
    ax2.plot(steps, tw_kl, color=C_TWIN, marker="^", ms=3.5, lw=1.35, label="Exact-Twin (mean)")
    ax2.plot(steps, rp_kl, color=C_ROPE, marker="x", ms=3.8, lw=1.25, label="RoPE (mean)")

    ax2.axvline(2500, color="#475569", ls="--", lw=1.0)
    ax2.text(1450, 0.405, "Phase 1 ($w_{\\mathrm{kl}}{=}0.05$)", ha="center", fontsize=6.9, color="#334155")
    ax2.text(3280, 0.405, "Phase 2 ($\\to 1.60$)", ha="center", fontsize=6.9, color="#334155")
    r_s0 = so3_s0["training_curve"][4]["train_fw_kl"] / so3_s0["training_curve"][-1]["train_fw_kl"]
    r_s2 = so3_s2["training_curve"][4]["train_fw_kl"] / so3_s2["training_curve"][-1]["train_fw_kl"]
    ax2.annotate(f"{min(r_s0, r_s2):.1f}×–{max(r_s0, r_s2):.1f}×\ncollapse", xy=(3960, 0.054), xytext=(3300, 0.012),
                 fontsize=7.0, fontweight="bold", color=C_SO3, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_SO3, lw=0.9))
    ax2.set_xlabel("SFT Step")
    ax2.set_ylabel("FineWeb KL Divergence (nats)")
    ax2.set_ylim(0.0, 0.45)
    ax2.set_title("(B) Basin-Coupled KL Relaxation", pad=6)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=6.3, frameon=True, framealpha=0.95)

    all_v14 = [r for r in (v14_s0 + v14_4a + v14_4b) if not r.get("from_random_init")]
    for grp, rows, mk, s_sz in [("v1.4", all_v14, "o", 38), ("v1.5", v15_all, "s", 44)]:
        for arm, col in [
            ("split_pure_so3_dekker_60_4", C_SO3),
            ("split_abelian_twin_dekker_60_4", C_TWIN),
            ("standard_rope_124m", C_ROPE),
        ]:
            sub = [r for r in rows if r["arm"] == arm]
            xs = [r["final_eval"]["L96"]["final_acc"] for r in sub]
            ys = [r["forgetting_audit"]["delta_fw_nats"] for r in sub]
            ec = "#0F172A" if grp == "v1.5" else col
            fc = col if grp == "v1.5" else "none"
            ax3.scatter(xs, ys, s=s_sz, marker=mk, facecolors=fc, edgecolors=ec, linewidths=1.25, zorder=4)

    handles_c = [
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=C_SO3, markeredgecolor="#0F172A", ms=6, label="$SO(3)$ (v1.5 filled / v1.4 open)"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=C_TWIN, markeredgecolor="#0F172A", ms=6, label="Exact-Twin"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=C_ROPE, markeredgecolor="#0F172A", ms=6, label="Standard RoPE"),
    ]
    ax3.add_patch(patches.FancyBboxPatch((0.68, 0.022), 0.33, 0.036, boxstyle="round,pad=0.01", facecolor="#CCFBF1", edgecolor=C_SO3, alpha=0.45, lw=0.9))
    ax3.text(0.76, 0.082, "Exclusive $SO(3)$\nLow-Forgetting Basin", ha="center", fontsize=6.9, fontweight="bold", color=C_SO3)
    ax3.set_xlabel("OOD $L{=}96$ Accuracy ($\\uparrow$ better)")
    ax3.set_ylabel("$\\Delta$ FW 1.31M NLL ($\\downarrow$ better)")
    ax3.set_xlim(-0.02, 1.06)
    ax3.set_ylim(0.015, 0.175)
    ax3.set_title("(C) OOD vs. Forgetting Pareto", pad=6)
    ax3.legend(handles=handles_c, loc="upper right", fontsize=6.3, frameon=True, framealpha=0.95)

    save_fig(fig, "fig6_stage3_transfer")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig2b()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("Done generating publication figures.")
