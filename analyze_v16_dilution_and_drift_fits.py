#!/usr/bin/env python3
"""Deterministic, zero-training verification script producing `results/v16_dilution_and_drift_fits.json`
directly from committed raw `v14` and `v15` JSON logs.

Closes the provenance gap where the 1-parameter dilution law `alpha_START(L) = c / (c + L)`
(`c = 147.9344` on `v14`, `0.8315 pp` max error; `c = 151.5393` on `v15`, `0.8112 pp` max error)
and per-seed diffusive random-word log-log slopes (`0.5085 / 0.4981 / 0.4996`) previously existed
only as prose/inline formulas rather than a committed machine-readable artifact.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"


def _fit_dilution_law(lens: List[int], obs_mass: List[float]) -> Dict[str, Any]:
    """Compute both L=16 plug-in `c = 16 * a_16 / (1 - a_16)` and NLS `c_nls` fits."""
    a16 = float(obs_mass[0])
    assert lens[0] == 16 and 0.0 < a16 < 1.0
    c_plug = 16.0 * a16 / (1.0 - a16)
    pred_plug = [c_plug / (c_plug + float(L)) for L in lens]
    errs_unseen_pp = [abs(p - a) * 100.0 for p, a in zip(pred_plug[1:], obs_mass[1:])]

    L_arr = np.asarray(lens, dtype=np.float64)
    a_arr = np.asarray(obs_mass, dtype=np.float64)
    # Fine deterministic grid + golden refinement for exact 1D NLS optimum
    grid = np.linspace(50.0, 300.0, 25001)
    best_i = int(np.argmin([float(np.mean((c / (c + L_arr) - a_arr) ** 2)) for c in grid]))
    c_lo, c_hi = float(grid[max(0, best_i - 1)]), float(grid[min(len(grid) - 1, best_i + 1)])
    fine = np.linspace(c_lo, c_hi, 2001)
    c_nls = float(fine[int(np.argmin([float(np.mean((c / (c + L_arr) - a_arr) ** 2)) for c in fine]))])
    pred_nls = [c_nls / (c_nls + float(L)) for L in lens]
    errs_nls_unseen_pp = [abs(p - a) * 100.0 for p, a in zip(pred_nls[1:], obs_mass[1:])]

    return {
        "lengths": lens,
        "observed_start_mass": [round(float(x), 6) for x in obs_mass],
        "l16_plugin": {
            "c": round(c_plug, 4),
            "predicted_start_mass": [round(float(x), 6) for x in pred_plug],
            "unseen_abs_errors_pp": [round(float(e), 4) for e in errs_unseen_pp],
            "unseen_max_abs_err_pp": round(float(max(errs_unseen_pp)), 4),
            "unseen_rmse_pp": round(float(math.sqrt(float(np.mean(np.square(errs_unseen_pp))))), 4),
        },
        "nls_all_lengths": {
            "c": round(c_nls, 4),
            "predicted_start_mass": [round(float(x), 6) for x in pred_nls],
            "unseen_max_abs_err_pp": round(float(max(errs_nls_unseen_pp)), 4),
            "unseen_rmse_pp": round(float(math.sqrt(float(np.mean(np.square(errs_nls_unseen_pp))))), 4),
        },
    }


def compute_all_fits(
    v14_path: Path = RESULTS_DIR / "v14_stage1_causal_readout_and_drift.json",
    v15_path: Path = RESULTS_DIR / "v15_stage1_causal_dilution_and_stabilization.json",
) -> Dict[str, Any]:
    d14 = json.loads(v14_path.read_text())
    d15 = json.loads(v15_path.read_text())

    lens = [16, 48, 96, 192, 512, 1024, 2048, 4096]
    rw14 = d14["summary"]["random_words"]["graded_so2_so3_cay2_stab"]["live"]
    obs14 = [float(rw14[f"L{L}"]["start_mass_selected_head"]["mean"]) for L in lens]

    obs15 = [
        float(d15["summary"]["same_network_value_ablation"][f"L{L}"]["live"]["obs_start_mass_selected"]["mean"])
        for L in (16, 48, 96)
    ] + [
        float(d15["summary"]["random_restoration"][f"L{L}"]["live"]["eff_anchor_mass_selected"]["mean"])
        for L in (192, 512, 1024, 2048, 4096)
    ]

    # Per-seed diffusive log-log OLS slopes on v14 random words (L=16..4096)
    log_L = np.log(np.asarray(lens, dtype=np.float64))
    per_seed_slopes: List[Dict[str, Any]] = []
    for sr in d14["seeds"]:
        errs = np.asarray(
            [float(sr["random_words"]["graded_so2_so3_cay2_stab"]["live"][f"L{L}"]["preattn_mean_err_deg"]) for L in lens],
            dtype=np.float64,
        )
        slope, intercept = np.polyfit(log_L, np.log(errs), 1)
        r2 = float(np.corrcoef(log_L, np.log(errs))[0, 1] ** 2)
        per_seed_slopes.append({
            "seed": int(sr["seed"]),
            "slope": round(float(slope), 4),
            "intercept": round(float(intercept), 4),
            "r2": round(r2, 6),
            "preattn_mean_err_deg": [round(float(e), 3) for e in errs],
        })

    slopes_arr = np.asarray([s["slope"] for s in per_seed_slopes], dtype=np.float64)

    # Also compute exact pooled longest-horizon integer counts directly from v15 seeds
    v15_pooled: Dict[str, Any] = {}
    for label, rk, sk in (
        ("live", "live", "live"),
        ("snap32_only", "live_snap32_only", "snap32_only"),
        ("start_restore_only", "live_start_restore_both_final", "start_restore_only"),
        ("snap32_plus_start_restore", "live_snap32_plus_start_both_final", "snap32_plus_start_restore"),
        ("exact_plus_start_restore", "exact_start_restore_both_final", "exact_plus_start_restore"),
    ):
        tc, tn = 0, 0
        for s in d15["seeds"]:
            r = s["random_restoration"]["L4096"][rk]
            tc += int(r["clf_correct_count"])
            tn += int(r["n"])
            for fam, lk in (("repeat_order3", "L4080"), ("repeat_order5", "L4080"), ("alt_inverse_g4g5", "L4096")):
                r2 = s["structured_full_coverage_and_stabilization"][fam][lk][sk]
                tc += int(r2["clf_correct_count"])
                tn += int(r2["n"])
        v15_pooled[label] = {"correct": tc, "total": tn, "pct": round(100.0 * tc / tn, 2)}

    return {
        "sources": {
            "v14_json": str(v14_path.relative_to(REPO_ROOT)),
            "v15_json": str(v15_path.relative_to(REPO_ROOT)),
        },
        "dilution_law_v14": _fit_dilution_law(lens, obs14),
        "dilution_law_v15": _fit_dilution_law(lens, obs15),
        "diffusive_random_drift_v14": {
            "lengths": lens,
            "theoretical_slope": 0.5,
            "mean_slope": round(float(slopes_arr.mean()), 4),
            "std_slope": round(float(slopes_arr.std(ddof=1)), 4),
            "per_seed": per_seed_slopes,
        },
        "v15_longest_horizon_pooled_exact": v15_pooled,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute reproducible dilution law & diffusive drift slope JSON")
    ap.add_argument("--out", type=str, default=str(RESULTS_DIR / "v16_dilution_and_drift_fits.json"))
    args = ap.parse_args()
    res = compute_all_fits()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    d14 = res["dilution_law_v14"]["l16_plugin"]
    d15 = res["dilution_law_v15"]["l16_plugin"]
    sl = [s["slope"] for s in res["diffusive_random_drift_v14"]["per_seed"]]
    print(
        f"Saved -> {out_p} | v14 c={d14['c']} (max_err={d14['unseen_max_abs_err_pp']} pp) | "
        f"v15 c={d15['c']} (max_err={d15['unseen_max_abs_err_pp']} pp) | slopes={sl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
