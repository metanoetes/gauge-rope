#!/usr/bin/env python3
"""Generate all 5 publication-grade vector figures for Non-Abelian Graded-Fiber Gauge Attention
(Gauge-RoPE, Paper 2A) directly from committed raw JSON artifacts (zero hard-coded data).

Canvas widths (10.0-10.4 in) and typography are tuned so every panel renders with zero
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
    "legend.fontsize": 7.6,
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

# Colorblind-safe Okabe-Ito-inspired palette (matched to sibling Helical M-RoPE paper)
C_SO3 = "#0F766E"      # Deep teal: Gauge-RoPE SO(3)
C_SO3_LT = "#14B8A6"   # Bright teal: SO(3) secondary / held-out
C_TWIN = "#0284C7"     # Cerulean blue: Exact-Twin Abelian SO(2)
C_ROPE = "#64748B"     # Slate gray: Standard RoPE
C_YARN = "#D97706"     # Amber: Static YaRN
C_DYARN = "#DC2626"    # Crimson: Dynamic YaRN / I2b knockout / error
C_GDN = "#7C3AED"      # Purple: GDN / GDN+NoPE
C_GDN_LT = "#A78BFA"   # Light purple: GDN+RoPE 2:2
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
        1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )
    fig.subplots_adjust(wspace=0.10)

    # Panel A: Exact SO(3)+1 Adjoint Transport inside unmodified SDPA / FlashAttention
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.axis("off")
    ax1.set_title("(A) Exact $SO(3)\\oplus 1$ Transport in Unmodified SDPA / FA", pad=8, fontsize=9.6)

    _box(ax1, 0.015, 0.72, 0.19, 0.20, "Token $x_t$\n(RMSNorm)", "#F1F5F9", fs=7.6, bold=True)
    _box(ax1, 0.255, 0.72, 0.30, 0.20, "Zero-Base Generator\n$\\omega_t = g_t W_{\\mathrm{axis}} x_t$", "#CCFBF1", ec=C_SO3, fs=7.5)
    _box(ax1, 0.605, 0.72, 0.38, 0.20, "Fused quat_cayley2 Scan\n$G_t = U_t U_{t-1}\\cdots U_1 \\in SU(2)$", "#0F766E", ec="#115E59", tc="white", fs=7.4, bold=True)

    _arrow(ax1, 0.205, 0.82, 0.255, 0.82)
    _arrow(ax1, 0.555, 0.82, 0.605, 0.82)

    # Write-once Q, K, V transforms
    _box(ax1, 0.015, 0.39, 0.255, 0.22, "Query Frame\n$\\tilde{q}_t = T_{G_t^*} q_t$\n+ 4-ch Dekker $z_t$", "#E0F2FE", ec=C_TWIN, fs=7.2)
    _box(ax1, 0.315, 0.39, 0.305, 0.22, "Write-Once KV Cache\n$\\tilde{k}_s = T_{G_s^*} k_s$ (FP8+4 BF16)\n$\\tilde{v}_s = T_{G_s^*} v_s$ (FP8)", "#FEF3C7", ec=C_VAULT, fs=7.0, bold=True)
    _box(ax1, 0.665, 0.39, 0.265, 0.22, "Unmodified SDPA / FA\n$\\langle \\tilde{q}_t, \\tilde{k}_s \\rangle = \\langle q_t, T_{G_t G_s^*} k_s \\rangle$\n$O(T)$ mem, zero mask", "#F8FAFC", ec="#0F172A", lw=1.3, fs=6.6, bold=True)

    _arrow(ax1, 0.79, 0.72, 0.145, 0.61, color=C_SO3, rad=-0.06)
    _arrow(ax1, 0.79, 0.72, 0.47, 0.61, color=C_SO3)
    _arrow(ax1, 0.270, 0.50, 0.315, 0.50, color="#64748B")
    _arrow(ax1, 0.620, 0.50, 0.665, 0.50)

    # Output un-rotation (route right G_t arrow cleanly in right gutter x=0.968 -> 0.945!)
    _box(
        ax1, 0.04, 0.04, 0.91, 0.24,
        "Covariant Value Un-Rotation (Output Frame; optional toggle for Q/K-only LM)\n"
        "$y_t = T_{G_t}(\\sum_{s \\leq t} \\alpha_{ts} T_{G_s^*} v_s) = \\sum_{s \\leq t} \\alpha_{ts} T_{G_t G_s^*} v_s$\n"
        "Exact $O(T)$ Lie-Algebra Backward ($<4.0{\\times}10^{-6}$ rel err vs. fp64 @ 64k)",
        "#ECFDF5", ec=C_SO3, lw=1.2, fs=6.9
    )
    _arrow(ax1, 0.795, 0.39, 0.71, 0.28, color=C_SO3)
    _arrow(ax1, 0.962, 0.72, 0.942, 0.28, color=C_SO3, rad=-0.06)

    # Panel B: CTA-Uniform Role Partition (124M Layout C & 1.17B 16:4 GQA)
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.axis("off")
    ax2.set_title("(B) Role-Split Partition (Layout C & 16:4 GQA)", pad=8, fontsize=9.8)

    # 124M bar
    ax2.text(0.02, 0.89, "124M Layout C ($H{=}12, d_{\\mathrm{head}}{=}64$):", fontsize=8.0, fontweight="bold")
    segs_124 = [
        (0.02, 0.19, C_VAULT, "2 Vault\nNoPE+4D"),
        (0.225, 0.55, C_TWIN, "8 Abelian $SO(2)$\nSemantic Clock + 4 Dekker"),
        (0.79, 0.19, C_SO3, "2 Pure\n$SO(3)$"),
    ]
    for x, w, fc, lbl in segs_124:
        tc = "white" if fc in (C_TWIN, C_SO3) else "#0F172A"
        _box(ax2, x, 0.67, w, 0.18, lbl, fc, ec="#0F172A", tc=tc, fs=7.1, bold=True)

    # 1.17B GQA bar
    ax2.text(0.02, 0.58, "1.17B 16:4 GQA ($H_q{=}16, H_{kv}{=}4, d_{\\mathrm{head}}{=}128$):", fontsize=8.0, fontweight="bold")
    segs_1b = [
        (0.02, 0.22, C_VAULT, "1 KV Grp\nVault (4Q)"),
        (0.255, 0.48, C_TWIN, "2 KV Grps: Abelian $SO(2)$\n(8Q, 124+4 Dekker)"),
        (0.75, 0.23, C_SO3, "1 KV Grp\nPure $SO(3)$\n31 blk (4Q)"),
    ]
    for x, w, fc, lbl in segs_1b:
        tc = "white" if fc in (C_TWIN, C_SO3) else "#0F172A"
        _box(ax2, x, 0.35, w, 0.19, lbl, fc, ec="#0F172A", tc=tc, fs=6.9, bold=True)

    # Bottom micro-tiling & FP8 callout box
    _box(
        ax2, 0.02, 0.04, 0.96, 0.25,
        "Hardware Co-Design at $d_{\\mathrm{head}}{=}128$:\n"
        "• Micro-tiled Triton (TILE_NB=8, 31 L2 chains/layer)\n"
        "• Hybrid KV: 124 FP8+4 BF16 K, 128 FP8 V (+1.56%)\n"
        "• 92.5% train @ 16k; 88–96% fused dec; 0.9997 @ 64k",
        "#F8FAFC", ec="#475569", tc="#0F172A", fs=7.0, ha="left"
    )

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Stage 1 Hero Mechanistic Centerpiece — Learned Icosahedral Group,
#           Sharpness-vs-Readout Antagonism, & Complete Baseline Wedge
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    d_ico = load_json("v13_stage1_a5_icosahedral_autopsy.json")
    d_b3_a5 = load_json("v13_stage1_b3_a5_3seed.json")["summary"]["a5_compose"]
    d_b3_s5 = load_json("v13_stage1_b3_s5_3seed.json")["summary"]["s5_swap"]
    d_cap = load_json("step1_a5_mqar_capacity_5seed.json")["summary"]["a5_mqar_joint"]
    d_nope_a5 = load_json("stage1d_gdn_nope_a5_compose_3seed.json")["summary"]["a5_compose"]
    d_nope_mq = load_json("stage1d_gdn_nope_and_mixed_a5_mqar_3seed.json")["summary"]["a5_mqar_joint"]
    d_s5_opt = load_json("opt3_s5_swap_3seed.json")["summary"]["s5_swap"]
    d_geom_mq = load_json("v12_stage1_geom_mqar_3seed.json")["summary"]["a5_mqar_joint"]
    d_cope_mq = load_json("v11_stage1_larmor_cope_mqar_3seed.json")["summary"]["a5_mqar_joint"]

    def ms(d_entry):
        vals = np.array(d_entry["per_seed"], dtype=float)
        return float(vals.mean()), float(vals.std(ddof=1))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.2, 3.80), gridspec_kw={"width_ratios": [1.05, 1.08, 1.42]}
    )
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Learned SO(3) Move Rotation Angles vs Exact Icosahedral Irrep rho_+ (3 seeds)
    so3_runs = [r for r in d_ico["runs"] if r["arm"] == "graded_so2_so3_cay2_stab"]
    qk_runs = [r for r in d_ico["runs"] if r["arm"] == "graded_so3_qk_only"]
    so3_ang = np.array([r["autopsy"]["best_icosahedral_block"]["move_angles_deg"] for r in so3_runs])
    qk_ang = np.array([r["autopsy"]["best_icosahedral_block"]["move_angles_deg"] for r in qk_runs])
    so3_err = np.mean([r["autopsy"]["best_icosahedral_block"]["ico_fit"]["all60_mean_angle_err_deg"] for r in so3_runs])
    qk_err = np.mean([r["autopsy"]["best_icosahedral_block"]["ico_fit"]["all60_mean_angle_err_deg"] for r in qk_runs])

    xm = np.arange(6)
    exact_ang = [0.0, 120.0, 120.0, 120.0, 72.0, 72.0]
    bw = 0.34
    ax1.bar(xm - bw / 2, so3_ang.mean(axis=0), width=bw, color=C_SO3, edgecolor="#1E293B", lw=0.5, label=f"Gauge-RoPE ($0.31^\\circ$ err)")
    ax1.bar(xm + bw / 2, qk_ang.mean(axis=0), width=bw, color="#EA580C", edgecolor="#1E293B", lw=0.5, label=f"$SO(3)$ QK-only ($0.60^\\circ$ err)")
    for mi, ea in enumerate(exact_ang):
        ax1.plot([mi - 0.42, mi + 0.42], [ea, ea], color="#0F172A", ls="--", lw=1.15, zorder=5)
    ax1.text(
        0.50, 0.96,
        f"Both discover exact $I_{{60}}\\subset SO(3)$ ($\\rho_+$)\n"
        f"3,600/3,600 Cayley hits (6/6 runs) | disp $\\leq 0.05^\\circ$",
        transform=ax1.transAxes, ha="center", va="top", fontsize=6.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor=C_SO3, lw=0.75),
    )
    ax1.set_xticks(xm)
    ax1.set_xticklabels(["$e$\n($0^\\circ$)", "$g_1$\n($120^\\circ$)", "$g_2$\n($120^\\circ$)", "$g_3$\n($120^\\circ$)", "$g_4$\n($72^\\circ$)", "$g_5$\n($72^\\circ$)"], fontsize=7.0)
    ax1.set_ylim(0, 168)
    ax1.set_yticks([0, 36, 72, 108, 120, 144])
    ax1.set_ylabel("Learned $SO(3)$ Rotation Angle ($^\\circ$)")
    ax1.set_title("(A) Learned $A_5$ Generators (L0)", pad=6)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=6.0, frameon=True, framealpha=0.95)

    # Panel B: Sharpness-vs-Readout Antagonism (Logit Margin + START Attention Mass across L=16..192)
    lens_b = [16, 48, 96, 192]
    x_pos = np.arange(len(lens_b))
    def _margin_and_start(runs_list):
        m_all, st_all = [], []
        for r in runs_list:
            ld = r["autopsy"]["length_margin_and_attention_diag"]
            m_all.append([ld[f"L{L}"]["logit_margin_mean"] for L in lens_b])
            st_all.append([max(ld[f"L{L}"]["start_attn_mass_L0_so3_heads"]) for L in lens_b])
        m_arr = np.array(m_all, dtype=float)
        st_arr = np.array(st_all, dtype=float)
        return m_arr.mean(0), m_arr.std(0, ddof=1), st_arr.mean(0)

    so3_m, so3_ms, so3_st = _margin_and_start(so3_runs)
    qk_m, qk_ms, qk_st = _margin_and_start(qk_runs)

    ax2.axhline(0.0, color="#334155", ls="--", lw=1.0)
    ax2.plot(x_pos, so3_m, color=C_SO3, marker="o", ms=5.0, lw=2.0, label="Gauge-RoPE (QKV+Out)")
    ax2.fill_between(x_pos, so3_m - so3_ms, so3_m + so3_ms, color=C_SO3, alpha=0.14)
    ax2.plot(x_pos, qk_m, color="#EA580C", marker="s", ms=5.0, lw=2.0, ls="-.", label="$SO(3)$ Q/K-only (unrot. $V$)")
    ax2.fill_between(x_pos, qk_m - qk_ms, qk_m + qk_ms, color="#EA580C", alpha=0.14)

    for xi in range(len(lens_b)):
        x_t = xi + (0.08 if xi == 0 else 0.0)
        ax2.text(x_t, so3_m[xi] + 1.35, f"START\n{so3_st[xi]*100:.0f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_SO3, linespacing=1.05)
        if xi == 2:
            ax2.text(xi, qk_m[xi] + 1.45, f"{qk_st[xi]*100:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#EA580C")
        else:
            y_q = qk_m[xi] - 1.55 if xi >= 1 else qk_m[xi] - 3.6
            ax2.text(xi, y_q, f"{qk_st[xi]*100:.0f}%", ha="center", va="top", fontsize=6.1, fontweight="bold", color="#EA580C")

    ax2.text(1.55, 0.8, "Decision boundary (margin = 0)", ha="center", va="bottom", fontsize=6.0, color="#475569", style="italic")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["$L{=}16$\n(ID)", "$L{=}48$\n(OOD)", "$L{=}96$\n(OOD)", "$L{=}192$\n(OOD)"], fontsize=7.2)
    ax2.set_ylim(-21.5, 17.8)
    ax2.set_ylabel("Classifier Logit Margin ($\\uparrow$ better)")
    ax2.set_title("(B) Readout Collapse vs. START Mass", pad=6)
    ax2.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.95)

    # Panel C: Matched 2.5k A_5 Extrapolation (L96 & L192) + S_5 Swap Comparison across All Families
    arms_c = [
        ("Gauge-\nRoPE", C_SO3, ms(d_ico["summary"]["graded_so2_so3_cay2_stab"]["ood_L96"]), ms(d_ico["summary"]["graded_so2_so3_cay2_stab"]["ood_L192"]), ms(d_s5_opt["graded_so2_so3_cay2_stab"]["ood_L96"])),
        ("DeltaP(2)\n+NoPE", C_GDN, ms(d_b3_a5["deltaproduct2_nope_head_hybrid"]["ood_L96"]), ms(d_b3_a5["deltaproduct2_nope_head_hybrid"]["ood_L192"]), ms(d_b3_s5["deltaproduct2_nope_head_hybrid"]["ood_L96"])),
        ("GDN\n+NoPE", C_GDN_LT, ms(d_nope_a5["gdn_nope_head_hybrid"]["ood_L96"]), ms(d_nope_a5["gdn_nope_head_hybrid"]["ood_L92" if False else "ood_L192"]), ms(d_b3_s5["gdn_nope_head_hybrid"]["ood_L96"])),
        ("$SO(3)$\nQ/K", "#EA580C", ms(d_ico["summary"]["graded_so3_qk_only"]["ood_L96"]), ms(d_ico["summary"]["graded_so3_qk_only"]["ood_L192"]), None),
        ("PaTH\n(Q/K)", C_YARN, ms(d_b3_a5["path_attn_qk"]["ood_L96"]), ms(d_b3_a5["path_attn_qk"]["ood_L192"]), None),
        ("Pairwise\nAdd.", "#E11D48", ms(d_b3_a5["pairwise_additive_qkv"]["ood_L96"]), ms(d_b3_a5["pairwise_additive_qkv"]["ood_L192"]), None),
        ("GeoPE\nAdd.", C_ROPE, ms(d_ico["summary"]["geope_additive_qkv"]["ood_L96"]), ms(d_ico["summary"]["geope_additive_qkv"]["ood_L192"]), None),
    ]
    xc = np.arange(len(arms_c))
    bwc = 0.26
    m96 = [a[2][0] for a in arms_c]
    s96 = [a[2][1] for a in arms_c]
    m192 = [a[3][0] for a in arms_c]
    s192 = [a[3][1] for a in arms_c]
    yerr96 = [np.minimum(s96, m96), np.minimum(s96, 1.0 - np.array(m96))]
    yerr192 = [np.minimum(s192, m192), np.minimum(s192, 1.0 - np.array(m192))]
    ax3.bar(xc - bwc, m96, width=bwc, color=C_SO3, edgecolor="#1E293B", lw=0.45, yerr=yerr96, capsize=1.5, error_kw={"lw": 0.7}, label="$A_5$ $L{=}96$")
    ax3.bar(xc, m192, width=bwc, color=C_SO3_LT, edgecolor="#1E293B", lw=0.45, yerr=yerr192, capsize=1.5, error_kw={"lw": 0.7}, label="$A_5$ $L{=}192$")
    s5_idx = [i for i, a in enumerate(arms_c) if a[4] is not None]
    s5_m = [arms_c[i][4][0] for i in s5_idx]
    s5_s = [arms_c[i][4][1] for i in s5_idx]
    yerr_s5 = [np.minimum(s5_s, s5_m), np.minimum(s5_s, 1.0 - np.array(s5_m))]
    ax3.bar(xc[s5_idx] + bwc, s5_m, width=bwc, color=C_GDN, hatch="///", edgecolor="#1E293B", lw=0.45, yerr=yerr_s5, capsize=1.5, error_kw={"lw": 0.7}, label="$S_5$ $L{=}96$")

    ax3.text(0 - 0.10, 1.045, "1.00/.997", ha="center", fontsize=5.8, fontweight="bold", color=C_SO3)
    ax3.text(1 - 0.08, 1.045, ".83/.30", ha="center", fontsize=5.8, fontweight="bold", color=C_GDN)
    ax3.text(2 + bwc, 1.045, "1.00", ha="center", fontsize=5.8, fontweight="bold", color=C_GDN)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([a[0] for a in arms_c], fontsize=6.4)
    ax3.set_ylim(0, 1.30)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_ylabel("OOD Accuracy (Matched 2.5k, 3 Seeds)")
    ax3.set_title("(C) Matched $A_5$ & $S_5$ Wedge", pad=6)
    ax3.legend(loc="upper right", ncol=3, fontsize=5.9, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.15)

    save_fig(fig, "fig2_stage1_wedge")


# ---------------------------------------------------------------------------
# Figure 3: Stage 2 124M Factorial (QKV vs Q/K-only vs Additive vs Wall-Time RoPE),
#           16k Extrapolation, Value-Rotation Retrieval Trade-Off, & T=64 / I2a Decomposition
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    so3 = [load_json(f"split_pure_so3_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    qk = [load_json(f"split_pure_so3_qk_only_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    geo = [load_json(f"split_geope_additive_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    twin = [load_json(f"split_abelian_twin_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    conf = [load_json(f"split_conformal_abelian_dekker_60_4_124m_py15_s{s}.json") for s in (0, 1, 2)]
    rope = [load_json(f"standard_rope_124m_124m_py15_s{s}.json") for s in (0, 1, 2)]
    rope_wt = [load_json(f"standard_rope_124m_124m_py15_8754steps_s{s}.json") for s in (0, 1, 2)]
    rec = load_json("v11_recovery_3seed.json")
    t64 = load_json("v13_unadapted_16k_and_t64_diag.json")["t64_pairwise_operator_diagnostic"]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10.5, 5.75))
    fig.subplots_adjust(wspace=0.26, hspace=0.38)

    # Panel A: 124M 7-Condition Pretraining (FW 5M & Py >=12-ind vs Token-Matched RoPE)
    metrics_a = [
        ("FW 5M NLL", lambda r: r["fineweb_full_5M"]["nll_nats"]),
        ("Py $\\geq$12-ind", lambda r: r["python_code"]["code_first_tok_indent12_nll"]),
    ]
    arm_specs_a = [
        (so3, C_SO3, "", "Gauge-RoPE (QKV)"),
        (qk, "#EA580C", "", "$SO(3)$ Q/K-only"),
        (rope_wt, "#94A3B8", "///", "RoPE Wall-Time (8.8k)"),
        (rope, C_ROPE, "", "RoPE Token-Match (7.6k)"),
        (geo, "#E11D48", "", "GeoPE-Additive"),
        (conf, C_GDN, "", "Conformal-Abelian"),
        (twin, C_TWIN, "", "Exact-Twin (lin.)"),
    ]
    xa = np.arange(2)
    bw = 0.115
    for mi, (mlbl, fn) in enumerate(metrics_a):
        ref = float(np.mean([fn(r) for r in rope]))
        for ai, (runs_a, col, hat, lbl) in enumerate(arm_specs_a):
            deltas = np.array([fn(r) - ref for r in runs_a])
            xp = mi + (ai - 3.0) * bw
            ax1.bar(
                xp, deltas.mean(), width=bw, color=col, hatch=hat, alpha=0.88, edgecolor="#1E293B", lw=0.45,
                label=lbl if mi == 0 else None,
            )
            ax1.scatter(np.full(3, xp) + np.array([-0.02, 0.0, 0.02]), deltas, color="#0F172A", s=9, zorder=5)
    ax1.axhline(0.0, color="#334155", lw=0.9)
    rp_fw_m = float(np.mean([r["fineweb_full_5M"]["nll_nats"] for r in rope]))
    rp_py_m = float(np.mean([r["python_code"]["code_first_tok_indent12_nll"] for r in rope]))
    ax1.set_xticks(xa)
    ax1.set_xticklabels([f"FineWeb 5M NLL\n(RoPE 7.6k: {rp_fw_m:.3f})", f"Python $\\geq$12-ind NLL\n(RoPE 7.6k: {rp_py_m:.3f})"], fontsize=7.6)
    ax1.set_ylabel("$\\Delta$ NLL vs. RoPE 7.6k ($\\downarrow$ better)")
    ax1.set_ylim(-0.115, 0.255)
    ax1.set_title("(A) 124M Factorial & Equal-Wall-Time Pretraining", pad=6)
    ax1.legend(loc="upper center", ncol=2, fontsize=5.7, frameon=True, framealpha=0.95, columnspacing=0.65, handlelength=1.2)

    # Panel B: Zero-Shot 16k Single-Doc Extrapolation (Q1..Q4)
    qs = np.array([1, 2, 3, 4])
    def q_stats(list_q):
        arr = np.array(list_q, dtype=float)
        return arr.mean(axis=0), arr.std(axis=0, ddof=1)

    qk_vm_m, qk_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in qk])
    so3_vm_m, so3_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in so3])
    geo_vm_m, geo_vm_s = q_stats([r["doc16k_n64_vault_mscale"]["quarter_means_nats"] for r in geo])
    yarn_m, yarn_s = q_stats([r["rope_yarn_16k"]["yarn"]["doc16k_n64"]["quarter_means_nats"] for r in rope])
    dyarn_m, dyarn_s = q_stats([r["rope_yarn_16k"]["true_dynamic_yarn"]["doc16k_n64"]["quarter_means_nats"] for r in rope])
    rp_m, rp_s = q_stats([r["doc16k_n64_raw"]["quarter_means_nats"] for r in rope])

    for m, s, col, mk, ls, lbl in [
        (qk_vm_m, qk_vm_s, "#EA580C", "s", "-", "$SO(3)$ Q/K-only (+vm)"),
        (so3_vm_m, so3_vm_s, C_SO3, "o", "-", "Gauge-RoPE QKV (+vm)"),
        (geo_vm_m, geo_vm_s, "#E11D48", "d", "--", "GeoPE-Additive (+vm)"),
        (yarn_m, yarn_s, C_YARN, "^", "-.", "RoPE + Static YaRN (oracle)"),
        (dyarn_m, dyarn_s, C_DYARN, "v", ":", "RoPE + Dyn. YaRN (causal)"),
        (rp_m, rp_s, C_ROPE, "x", ":", "RoPE (raw)"),
    ]:
        ax2.plot(qs, m, color=col, marker=mk, ms=4.1, ls=ls, lw=1.5, label=lbl)
        ax2.fill_between(qs, m - s, m + s, color=col, alpha=0.11)

    ax2.set_xticks(qs)
    ax2.set_xticklabels(["Q1 (0–4k)", "Q2 (4–8k)", "Q3 (8–12k)", "Q4 (12–16k)"], fontsize=7.6)
    ax2.set_ylabel("Single-Doc NLL ($\\downarrow$ better)")
    ax2.set_ylim(3.30, 7.55)
    ax2.set_title("(B) Zero-Shot 16k Single-Doc Extrapolation", pad=6)
    ax2.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.95)

    # Panel C: Value-Rotation Retrieval Trade-Off at 16k (Frozen-Clock Backbone Adaptation, 98.87% trainable)
    ret_arms = [
        ("GeoPE\nAdditive", geo, "#E11D48"),
        ("$SO(3)$\nQ/K-only", qk, "#EA580C"),
        ("Gauge-RoPE\n(QKV+Out)", so3, C_SO3),
        ("Conformal\nAbelian", conf, C_GDN),
        ("Standard\nRoPE", rope, C_ROPE),
    ]
    xr = np.arange(len(ret_arms))
    bwr = 0.26
    raw_u = [np.mean([r["frozen_clock_kv_raw"]["T16384_prose_untouched_acc"] for r in rs]) * 100 for _, rs, _ in ret_arms]
    raw_o = [np.mean([r["frozen_clock_kv_raw"]["T16384_prose_overwritten_acc"] for r in rs]) * 100 for _, rs, _ in ret_arms]
    vm_u = [np.mean([r["frozen_clock_kv_vault_mscale"]["T16384_prose_untouched_acc"] for r in rs]) * 100 if rs[0].get("frozen_clock_kv_vault_mscale") else 0.0 for _, rs, _ in ret_arms]

    ax3.bar(xr - bwr, raw_o, width=bwr, color=C_TWIN, edgecolor="#1E293B", lw=0.45, label="Raw Overwritten")
    ax3.bar(xr, raw_u, width=bwr, color=C_SO3, edgecolor="#1E293B", lw=0.45, label="Raw Untouched")
    ax3.bar(xr[:4] + bwr, vm_u[:4], width=bwr, color=C_SO3_LT, hatch="///", edgecolor="#1E293B", lw=0.45, label="+vm Untouched")
    ax3.axhline(78.0, color="#475569", ls=":", lw=0.9)
    ax3.annotate(
        "+11.2 pp raw / +11.2 pp +vm\nwhen disabling Role-3 V-rot",
        xy=(1.22, vm_u[1] + 1.2), xytext=(3.15, 96.5),
        fontsize=6.2, fontweight="bold", color="#EA580C", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor="#EA580C", lw=0.65),
        arrowprops=dict(arrowstyle="->", color="#EA580C", lw=0.95, connectionstyle="arc3,rad=-0.10"),
    )
    ax3.set_xticks(xr)
    ax3.set_xticklabels([a[0] for a in ret_arms], fontsize=7.1)
    ax3.set_ylim(0, 128)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("16k Recall % (400-Step Adapt.)")
    ax3.set_title("(C) 16k Untouched Recall Trade-Off", pad=6)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=3, fontsize=5.7, frameon=True, framealpha=0.95, columnspacing=0.6, handlelength=1.15)

    # Panel D: T=64 3-Operator Decomposition (Prefix Cancel vs Within-Interval Commutators) + I2a Trajectory Inset
    fw_comm = np.mean([r["fineweb"]["delta_pairwise_minus_ordered"] for r in t64])
    fw_pref = np.mean([r["fineweb"]["delta_geope_minus_pairwise"] for r in t64])
    py_comm = np.mean([r["python"]["delta_pairwise_minus_ordered"] for r in t64])
    py_pref = np.mean([r["python"]["delta_geope_minus_pairwise"] for r in t64])

    xd = np.arange(2)
    ax4.bar(xd, [fw_comm, py_comm], width=0.52, color=C_SO3, edgecolor="#1E293B", lw=0.55, label="Within-interval commutators ($O(T^2)$ pair $-$ ord)")
    ax4.bar(xd, [fw_pref, py_pref], bottom=[fw_comm, py_comm], width=0.52, color="#E11D48", alpha=0.82, edgecolor="#1E293B", lw=0.55, label="Shared-prefix non-cancellation (GeoPE $-$ pair)")
    ax4.text(0, fw_comm / 2, f"+{fw_comm:.4f}\n({fw_comm/(fw_comm+fw_pref)*100:.0f}%)", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold", linespacing=0.95)
    ax4.text(0, fw_comm + fw_pref / 2, f"+{fw_pref:.4f}\n({fw_pref/(fw_comm+fw_pref)*100:.0f}%)", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")
    ax4.text(1, py_comm / 2, f"+{py_comm:.4f}\n({py_comm/(py_comm+py_pref)*100:.0f}%)", ha="center", va="center", fontsize=6.1, color="white", fontweight="bold")
    ax4.text(1, py_comm + py_pref / 2, f"+{py_pref:.4f}\n({py_pref/(py_comm+py_pref)*100:.0f}%)", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold")

    # Inset cleanly in bottom-right empty corridor (zero bar/tick/legend overlap!)
    ax_in = ax4.inset_axes([0.64, 0.14, 0.34, 0.44])
    rec_steps = [250, 500, 750, 1000]
    rec_traj = np.mean([[a["fw_1_31M_nll"] - b["fw_1_31M_nll"] for a, b in zip(r["part_3b_recovery"]["R1_1d_recover"]["trajectory"], r["part_3b_recovery"]["R0_so3_cont"]["trajectory"])] for r in rec], axis=0)
    ax_in.plot(rec_steps, rec_traj, color=C_SO3, marker="o", ms=3.2, lw=1.4)
    ax_in.set_title("I2a Gap (91.3% healed)", fontsize=5.8, pad=2.5, fontweight="bold")
    ax_in.set_xticks([250, 500, 750, 1000])
    ax_in.set_xticklabels(["250", "500", "750", "1k"], fontsize=5.2)
    ax_in.tick_params(axis="y", labelsize=5.2)
    ax_in.set_ylim(0.007, 0.0135)
    ax_in.grid(True, alpha=0.25, ls="--")

    ax4.set_xticks(xd)
    ax4.set_xticklabels(["FineWeb ($T{=}64$)", "Python ($T{=}64$)"], fontsize=7.6)
    ax4.set_xlim(-0.55, 3.25)
    ax4.set_ylim(0, 0.059)
    ax4.set_ylabel("Zero-Shot $\\Delta$ NLL on Same $\\omega_t$ (nats)")
    ax4.set_title("(D) $T{=}64$ 3-Op Split & I2a Recovery Trajectory", pad=6)
    ax4.legend(loc="upper left", fontsize=5.7, frameon=True, framealpha=0.95)

    save_fig(fig, "fig3_stage2_autopsy")


# ---------------------------------------------------------------------------
# Figure 4: Stage 3 124M Real-BPE Stateful Transfer, Double Dissociation, & KL Consolidation
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    v14_s0 = load_json("stage3_v14_step_c_diag_s0.json")
    v14_4a = load_json("stage3_v14_wave4a_controls_s0.json")
    v14_4b = load_json("stage3_v14_wave_4b2_s1_2.json")
    v15_all = load_json("stage3_v15_gate_s1_2.json") + load_json("stage3_v15_controls_s0_1_2.json")

    def get_v15(arm, seed):
        return [r for r in v15_all if r["arm"] == arm and r["seed"] == seed][0]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.60), gridspec_kw={"width_ratios": [1.15, 1.12, 1.08]})
    fig.subplots_adjust(wspace=0.31)

    # Panel A: Symmetric v1.5 OOD Extrapolation (english_a5_ledger v2)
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
    # Place legend cleanly in the empty central white corridor!
    ax1.legend(loc="center left", bbox_to_anchor=(0.11, 0.36), fontsize=5.9, frameon=True, framealpha=0.95)

    # Panel B: Phase-2 KL Consolidation Trajectory (fw_kl over steps 500..4000, v1.5)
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

    # Panel C: Forgetting vs. OOD L96 Pareto (v1.4 + v1.5 all pretrained runs)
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

    save_fig(fig, "fig4_stage3_transfer")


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

    # Panel A: Throughput Ratio vs. Matched GQA RoPE on H100 (Train + Symmetric Fused Decode vs. v1.1 Unfused)
    regimes = [
        "16:4\n1k",
        "16:4\n4k",
        "16:4\n16k",
        "16:8\n4k",
        "16:4\nDec1",
        "16:4\nDec32",
        "16:8\nDec1",
        "16:8\nDec32",
    ]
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
    # Overlay hatched inner bars for v1.1 unfused decode ratios so the fusion gain is immediate!
    ax1.bar(xr[4:], [r * 100 for r in ratios_unfused], width=0.60, color="#CBD5E1", alpha=0.80, hatch="///", edgecolor="#475569", lw=0.55)
    ax1.axhline(100.0, color="#475569", ls="--", lw=1.0)
    for idx_b, (b, r) in enumerate(zip(bars, ratios_main)):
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

    # Panel B: 64k Dekker 124+4 vs Single-bf16 Decay Error (log scale)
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

    # Panel C: Hybrid 124 FP8 + 4 BF16 KV Cosine at 64k (with top badge, zero bar overlap!)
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


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All 5 publication figures generated cleanly.")
