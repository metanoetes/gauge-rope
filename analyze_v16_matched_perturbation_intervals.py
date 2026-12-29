#!/usr/bin/env python3
"""Deterministic interval estimates for all V16-C1 (124M matched non-commuting perturbation)
n=3 paired difference and ratio claims ($0 CPU, zero randomness).

Computes directly from `results/v16_hybrid_matched_perturbation.json`:
  1. Exact paired difference `d_s = delta(I2b)_s - delta(ctrl)_s` across seeds s in {0, 1, 2}:
     - sample mean, sample sd (ddof=1), se,
     - exact parametric 95% Student-t CI (`df = 2`, `t_{0.975,2} = 4.30265273`),
     - exact exhaustive `3^3 = 27`-resample nonparametric bootstrap distribution (exact full support
       `[min, max]` and exact quantiles over all 27 ordered resamples; we explicitly document that
       with `n=3` seeds the discrete bootstrap has only `3^3 = 27` ordered resamples / `10` unique
       multisets, so reporting the exact exhaustive 27-resample distribution alongside the df=2
       Student-t CI avoids Monte Carlo noise and over-claiming precision).
  2. For comparisons where all 3 control deltas are strictly positive (`ctrl_s > 0`):
     - exact per-seed paired ratios `r_s = delta(I2b)_s / delta(ctrl)_s`,
     - ratio of means `mean(I2b) / mean(ctrl)`,
     - geometric mean ratio and log-scale 95% Student-t CI (`exp(mean(log r) +/- t_{0.975,2} * se(log r))`),
     - exact exhaustive 27-resample nonparametric bootstrap ratio-of-means support `[min, max]`.
  3. Exact paired sign-test floor (`2 / 2^3 = 0.25` two-sided, `0.125` one-sided) and per-seed
     dominance counts (`sum(I2b > ctrl)` out of 3).

Writes `results/v16_matched_perturbation_intervals.json` deterministically (byte-identical across runs).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"

# Exact Student-t 97.5th percentile for df = n - 1 = 2:
# For df=2, CDF F(t) = 0.5 + t / (2 * sqrt(t^2 + 2)); solving F(t) = 0.975 gives t = sqrt(2 * 0.95^2 / (1 - 0.95^2))
T_CRIT_95_DF2 = math.sqrt(2.0 * (0.95 ** 2) / (1.0 - 0.95 ** 2))  # 4.302652729911275


def _exhaustive_bootstrap_3(vals: np.ndarray) -> List[float]:
    assert vals.shape == (3,)
    return sorted(float(vals[list(ix)].mean()) for ix in itertools.product(range(3), repeat=3))


def compute_v16_c1_intervals(raw_path: Path = RESULTS_DIR / "v16_hybrid_matched_perturbation.json") -> Dict[str, Any]:
    raw = json.loads(raw_path.read_text())
    ds = raw["delta_summary"]

    head_groups = ("both_so3", "fast_qk", "slow_qkv")
    controls = ("M1_swirl", "M2_rigid_so3")
    metrics = (
        "fw_5M_nll",
        "wt103_ppl",
        "lambada_ppl",
        "py_all_nll",
        "py_indent12_nll",
        "doc16k_q4_vm_nll",
    )

    comparisons: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for grp in head_groups:
        comparisons[grp] = {}
        for mk in metrics:
            i2b = np.asarray(ds[f"{grp}_I2b"][mk]["per_seed"], dtype=np.float64)
            comparisons[grp][mk] = {
                "I2b_mean": round(float(i2b.mean()), 5),
                "I2b_std": round(float(i2b.std(ddof=1)), 5),
                "I2b_per_seed": [round(float(v), 5) for v in i2b],
            }
            for ctrl in controls:
                m = np.asarray(ds[f"{grp}_{ctrl}"][mk]["per_seed"], dtype=np.float64)
                diff = i2b - m
                mean_d = float(diff.mean())
                sd_d = float(diff.std(ddof=1))
                se_d = sd_d / math.sqrt(3.0)
                t_lo = mean_d - T_CRIT_95_DF2 * se_d
                t_hi = mean_d + T_CRIT_95_DF2 * se_d
                boot_diffs = _exhaustive_bootstrap_3(diff)
                n_dom = int(np.sum(i2b > m))

                entry: Dict[str, Any] = {
                    "ctrl_mean": round(float(m.mean()), 5),
                    "ctrl_std": round(float(m.std(ddof=1)), 5),
                    "ctrl_per_seed": [round(float(v), 5) for v in m],
                    "n_seeds_I2b_gt_ctrl": n_dom,
                    "paired_diff": {
                        "mean": round(mean_d, 5),
                        "std": round(sd_d, 5),
                        "se": round(se_d, 5),
                        "per_seed": [round(float(v), 5) for v in diff],
                        "t95_ci_df2": [round(t_lo, 5), round(t_hi, 5)],
                        "t95_excludes_zero": bool(t_lo > 0.0 or t_hi < 0.0),
                        "exhaustive_boot27_support": [round(boot_diffs[0], 5), round(boot_diffs[-1], 5)],
                        "exhaustive_boot27_all_positive": bool(boot_diffs[0] > 0.0),
                    },
                }

                if bool(np.all(m > 0.0)) and bool(np.all(i2b > 0.0)):
                    rats = i2b / m
                    log_r = np.log(rats)
                    gm_r = math.exp(float(log_r.mean()))
                    se_lr = float(log_r.std(ddof=1)) / math.sqrt(3.0)
                    r_t_lo = math.exp(float(log_r.mean()) - T_CRIT_95_DF2 * se_lr)
                    r_t_hi = math.exp(float(log_r.mean()) + T_CRIT_95_DF2 * se_lr)
                    boot_rom = sorted(
                        float(i2b[list(ix)].mean() / m[list(ix)].mean())
                        for ix in itertools.product(range(3), repeat=3)
                    )
                    entry["ratio"] = {
                        "ratio_of_means": round(float(i2b.mean() / m.mean()), 4),
                        "per_seed": [round(float(v), 4) for v in rats],
                        "per_seed_range": [round(float(rats.min()), 4), round(float(rats.max()), 4)],
                        "geom_mean": round(gm_r, 4),
                        "log_t95_ci_df2": [round(r_t_lo, 4), round(r_t_hi, 4)],
                        "log_t95_excludes_one": bool(r_t_lo > 1.0 or r_t_hi < 1.0),
                        "exhaustive_boot27_rom_support": [round(boot_rom[0], 4), round(boot_rom[-1], 4)],
                    }
                else:
                    entry["ratio"] = {
                        "valid": False,
                        "reason": "non-positive per-seed delta in numerator or denominator; paired difference only",
                    }

                comparisons[grp][mk][f"vs_{ctrl}"] = entry

    return {
        "source_artifact": "results/v16_hybrid_matched_perturbation.json",
        "method_notes": {
            "n_seeds": 3,
            "t_crit_95_df2": round(T_CRIT_95_DF2, 6),
            "paired_sign_test_two_sided_floor": 0.25,
            "paired_sign_test_one_sided_floor": 0.125,
            "exhaustive_bootstrap_resamples": 27,
            "exhaustive_bootstrap_unique_multisets": 10,
            "caveat": (
                "With n=3 seeds, nonparametric bootstrap has discrete support over only 3^3=27 ordered "
                "resamples (10 unique multisets), and df=2 Student-t 95% CIs use t_crit=4.3027. Both are "
                "reported deterministically alongside raw per-seed deltas so uncertainty is never understated."
            ),
        },
        "comparisons": comparisons,
    }


def main() -> None:
    payload = compute_v16_c1_intervals()
    out_p = RESULTS_DIR / "v16_matched_perturbation_intervals.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved deterministic V16-C1 interval estimates -> {out_p}")
    for grp in ("both_so3", "fast_qk", "slow_qkv"):
        for mk in ("fw_5M_nll", "wt103_ppl", "doc16k_q4_vm_nll", "lambada_ppl"):
            if grp != "slow_qkv" and mk == "lambada_ppl":
                continue
            for ctrl in ("M1_swirl", "M2_rigid_so3"):
                e = payload["comparisons"][grp][mk][f"vs_{ctrl}"]
                pd = e["paired_diff"]
                r = e["ratio"]
                r_str = (
                    f"rom={r['ratio_of_means']:.2f}x geom={r['geom_mean']:.2f}x "
                    f"log_t95={r['log_t95_ci_df2']} boot27={r['exhaustive_boot27_rom_support']}"
                    if "geom_mean" in r
                    else "no-ratio"
                )
                print(
                    f"  {grp:8s} {mk:16s} vs {ctrl:12s}: diff={pd['mean']:+.5f} "
                    f"t95={pd['t95_ci_df2']} excl0={pd['t95_excludes_zero']} "
                    f"boot27={pd['exhaustive_boot27_support']} | {r_str}"
                )


if __name__ == "__main__":
    main()
