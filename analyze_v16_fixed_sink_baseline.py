#!/usr/bin/env python3
"""v1.6.1 Zero-Learning Fixed-Sink Baseline for V16-M1 ($0 CPU).

Addresses the referee audit finding that `V16-M1` compared learned `anchor` (+8 params) and
learned `SSMax` (+4 scalars) against the unmodified `Gauge-RoPE` baseline without a
zero-learning fixed-sink control (+0 learnable parameters).

Evaluates TWO zero-learning fixed-sink baselines on the exact same deterministic `seeds={0,1,2}`
and identical random/structured evaluation batches as `results/v16_stage1_autonomous_anchor.json`:
  1. `graded_so2_so3_cay2_fixed_sink` (`83,036` params, `+0` extra learnable params):
     Fixed positional sink `q_anc(t) = 1.0 * log(1+t)`, `k_anc(j) = 1[j == 0]` inside unmodified
     SDPA on the `SO(3)` heads during both `L in [4, 24]` training and `L = 16..4,096` evaluation,
     plus causal ablation (`disable_autonomous_scaling=True`) at `L=4,096` and geometry-free
     `snap32` (`l16_val_proto_acc > 10%`) across all 1,848 longest-horizon words.
  2. `baseline_infer_fixed_sink` (`83,036` params, `+0` params, `0` training changes, `0` L=16
     target-mass calibration):
     Applies the exact same zero-parameter analytical fixed sink `q_anc(t) = 1.0 * log(1+t)`,
     `k_anc(j) = 1[j == 0]` purely at inference time on the frozen deterministic
     `graded_so2_so3_cay2_stab` baseline models.

Usage:
  PYTHONPATH=. /Users/peterwei/wokshop/state-gated-rope/.venv/bin/python analyze_v16_fixed_sink_baseline.py --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from analyze_v13_a5_icosahedral_autopsy import (
    _build_all_faithful_a5_representations,
    _shortest_a5_words,
)
from analyze_v14_causal_readout_and_drift import (
    _batch_size_for_length,
    make_structured_a5_batch,
    train_deterministic_v13_model,
)
from analyze_v16_autonomous_anchor import (
    _agg,
    calibrate_v16_l16,
    eval_v16_batch,
    forward_v16_autonomous,
)
from gauge_rope import generate_a5_batch

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"

FIXED_SINK_ARMS = (
    "graded_so2_so3_cay2_fixed_sink",
    "baseline_infer_fixed_sink",
)


def run_seed_fixed_sink(seed: int, steps: int = 2500, quick: bool = False) -> Dict[str, Any]:
    t0 = time.time()
    reps = _build_all_faithful_a5_representations()
    words = _shortest_a5_words()

    rand_lens = [16, 192, 512, 1024] if quick else [16, 48, 96, 192, 512, 1024, 2048, 4096]
    # Exact same deterministic batches as `analyze_v16_autonomous_anchor.py`!
    rand_batches: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for L in rand_lens:
        n_ev = 32 if quick else (512 if L <= 512 else 256)
        rng_ev = np.random.default_rng(150000 + L * 13 + seed)
        xb, yb_all = generate_a5_batch(n_ev, n_moves=L, rng=rng_ev, filler_len=0, device="cpu")
        rand_batches[L] = (xb, yb_all[:, -1])

    struct_cfg = (
        {"repeat_order3": 510, "repeat_order5": 510, "alt_inverse_g4g5": 512}
        if quick
        else {"repeat_order3": 4080, "repeat_order5": 4080, "alt_inverse_g4g5": 4096}
    )
    struct_batches: Dict[str, Tuple[int, torch.Tensor, torch.Tensor]] = {}
    for sname, sL in struct_cfg.items():
        if sname == "repeat_order3":
            xp, yp = zip(*[make_structured_a5_batch(sname, sL, words, move_id=m) for m in (1, 2, 3)])
            struct_batches[sname] = (sL, torch.cat(xp, dim=0), torch.cat(yp, dim=0))
        elif sname == "repeat_order5":
            xp, yp = zip(*[make_structured_a5_batch(sname, sL, words, move_id=m) for m in (4, 5)])
            struct_batches[sname] = (sL, torch.cat(xp, dim=0), torch.cat(yp, dim=0))
        else:
            xb, yb = make_structured_a5_batch(sname, sL, words)
            struct_batches[sname] = (sL, xb, yb)

    arm_outputs: Dict[str, Any] = {}
    Lmax_key = f"L{rand_lens[-1]}"

    # 1. Trained zero-learning fixed-sink arm (`graded_so2_so3_cay2_fixed_sink`, +0 learnable params)
    ta = time.time()
    model_fs, repro_fs = train_deterministic_v13_model(
        "graded_so2_so3_cay2_fixed_sink", seed=seed, steps=steps
    )
    x_chk, _ = generate_a5_batch(8, n_moves=16, rng=np.random.default_rng(1600 + seed), device="cpu")
    with torch.no_grad():
        lg_ref = model_fs(x_chk)[0]
        lg_v16 = forward_v16_autonomous(model_fs, x_chk)["logits"]
        parity_err_fs = float((lg_ref - lg_v16).abs().max().item())
    assert parity_err_fs < 1e-4, f"fixed_sink parity failed s{seed}: {parity_err_fs}"

    cal_fs = calibrate_v16_l16(
        model_fs, reps, words, n_fit=512 if quick else 1536, n_val=128 if quick else 512
    )
    proto_fs = cal_fs["proto_quats"]

    rand_fs: Dict[str, Any] = {}
    for L in rand_lens:
        xb, yb = rand_batches[L]
        bs = _batch_size_for_length(L)
        rand_fs[f"L{L}"] = {
            "live": eval_v16_batch(model_fs, cal_fs, xb, yb, batch_size=bs),
        }
        if L == rand_lens[-1]:
            rand_fs[f"L{L}"]["live_snap32_autonomous"] = eval_v16_batch(
                model_fs, cal_fs, xb, yb, batch_size=bs, proto_snap_quats=proto_fs, snap_every=32
            )
            rand_fs[f"L{L}"]["ablate_autonomous_scaling"] = eval_v16_batch(
                model_fs, cal_fs, xb, yb, batch_size=bs, disable_autonomous_scaling=True
            )

    struct_fs: Dict[str, Any] = {}
    for sname, (sL, xb, yb) in struct_batches.items():
        bs = _batch_size_for_length(sL)
        struct_fs[sname] = {
            "L": sL,
            "live": eval_v16_batch(model_fs, cal_fs, xb, yb, batch_size=bs),
            "live_snap32_autonomous": eval_v16_batch(
                model_fs, cal_fs, xb, yb, batch_size=bs, proto_snap_quats=proto_fs, snap_every=32
            ),
        }

    cal_blocks_fs = [
        {k: v for k, v in blk.items() if k not in ("protos", "ico_align")}
        for blk in cal_fs["blocks"].values()
    ]
    print(
        f"[seed={seed} | fixed_sink (trained, +0p)  | {model_fs.count_parameters():,d}p | {time.time()-ta:.1f}s] "
        f"L192={repro_fs['ood_L192']:.3f} fill96={repro_fs['ood_L48_fill96']:.3f} | "
        f"rand {Lmax_key}: live={rand_fs[Lmax_key]['live']['clf_acc']:.4f} "
        f"(ST={rand_fs[Lmax_key]['live']['obs_start_mass_selected']:.3f}) "
        f"abl={rand_fs[Lmax_key]['ablate_autonomous_scaling']['clf_acc']:.4f} "
        f"snap32={rand_fs[Lmax_key]['live_snap32_autonomous']['clf_acc']:.4f} | "
        f"ord3/ord5/alt snap32=({struct_fs['repeat_order3']['live_snap32_autonomous']['clf_acc']:.3f}/"
        f"{struct_fs['repeat_order5']['live_snap32_autonomous']['clf_acc']:.3f}/"
        f"{struct_fs['alt_inverse_g4g5']['live_snap32_autonomous']['clf_acc']:.3f})",
        flush=True,
    )
    arm_outputs["graded_so2_so3_cay2_fixed_sink"] = {
        "n_params": model_fs.count_parameters(),
        "d_ff": model_fs.d_ff,
        "parity_max_abs_err": parity_err_fs,
        "repro": repro_fs,
        "primary_block": list(cal_fs["primary_block"]),
        "aligned_blocks": [list(k) for k in cal_fs["aligned_blocks"]],
        "val_selected_blocks": [list(k) for k in cal_fs["val_selected_blocks"]],
        "val_vs_aligned_exact_match": set(cal_fs["aligned_blocks"]) == set(cal_fs["val_selected_blocks"]),
        "l16_blocks": cal_blocks_fs,
        "random_words": rand_fs,
        "structured_longest": struct_fs,
    }

    # 2. Zero-training, zero-calibration analytical fixed sink (+log(1+t) at j=0) on frozen baseline
    tb = time.time()
    model_base, repro_base = train_deterministic_v13_model(
        "graded_so2_so3_cay2_stab", seed=seed, steps=steps
    )
    cal_base = calibrate_v16_l16(
        model_base, reps, words, n_fit=512 if quick else 1536, n_val=128 if quick else 512
    )
    proto_base = cal_base["proto_quats"]

    rand_inf: Dict[str, Any] = {}
    for L in rand_lens:
        xb, yb = rand_batches[L]
        bs = _batch_size_for_length(L)
        rand_inf[f"L{L}"] = {
            "live": eval_v16_batch(
                model_base, cal_base, xb, yb, batch_size=bs, force_fixed_sink=True
            ),
        }
        if L == rand_lens[-1]:
            rand_inf[f"L{L}"]["live_snap32_autonomous"] = eval_v16_batch(
                model_base,
                cal_base,
                xb,
                yb,
                batch_size=bs,
                proto_snap_quats=proto_base,
                snap_every=32,
                force_fixed_sink=True,
            )
            rand_inf[f"L{L}"]["ablate_autonomous_scaling"] = eval_v16_batch(
                model_base, cal_base, xb, yb, batch_size=bs, force_fixed_sink=False
            )

    struct_inf: Dict[str, Any] = {}
    for sname, (sL, xb, yb) in struct_batches.items():
        bs = _batch_size_for_length(sL)
        struct_inf[sname] = {
            "L": sL,
            "live": eval_v16_batch(
                model_base, cal_base, xb, yb, batch_size=bs, force_fixed_sink=True
            ),
            "live_snap32_autonomous": eval_v16_batch(
                model_base,
                cal_base,
                xb,
                yb,
                batch_size=bs,
                proto_snap_quats=proto_base,
                snap_every=32,
                force_fixed_sink=True,
            ),
        }

    cal_blocks_base = [
        {k: v for k, v in blk.items() if k not in ("protos", "ico_align")}
        for blk in cal_base["blocks"].values()
    ]
    print(
        f"[seed={seed} | baseline_infer_fixed_sink  | {model_base.count_parameters():,d}p | {time.time()-tb:.1f}s] "
        f"rand {Lmax_key}: live={rand_inf[Lmax_key]['live']['clf_acc']:.4f} "
        f"(ST={rand_inf[Lmax_key]['live']['obs_start_mass_selected']:.3f}) "
        f"no_sink={rand_inf[Lmax_key]['ablate_autonomous_scaling']['clf_acc']:.4f} "
        f"snap32={rand_inf[Lmax_key]['live_snap32_autonomous']['clf_acc']:.4f} | "
        f"ord3/ord5/alt snap32=({struct_inf['repeat_order3']['live_snap32_autonomous']['clf_acc']:.3f}/"
        f"{struct_inf['repeat_order5']['live_snap32_autonomous']['clf_acc']:.3f}/"
        f"{struct_inf['alt_inverse_g4g5']['live_snap32_autonomous']['clf_acc']:.3f})",
        flush=True,
    )
    arm_outputs["baseline_infer_fixed_sink"] = {
        "n_params": model_base.count_parameters(),
        "d_ff": model_base.d_ff,
        "repro": repro_base,
        "primary_block": list(cal_base["primary_block"]),
        "aligned_blocks": [list(k) for k in cal_base["aligned_blocks"]],
        "val_selected_blocks": [list(k) for k in cal_base["val_selected_blocks"]],
        "val_vs_aligned_exact_match": set(cal_base["aligned_blocks"]) == set(cal_base["val_selected_blocks"]),
        "l16_blocks": cal_blocks_base,
        "random_words": rand_inf,
        "structured_longest": struct_inf,
    }

    return {
        "seed": seed,
        "wall_sec": round(time.time() - t0, 2),
        "arms": arm_outputs,
    }


def build_summary_fixed_sink(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for arm in FIXED_SINK_ARMS:
        arm_s: Dict[str, Any] = {
            "n_params": seed_runs[0]["arms"][arm]["n_params"],
            "repro": {},
            "random_words": {},
            "structured_longest": {},
            "pooled_longest": {},
        }
        for rk in seed_runs[0]["arms"][arm]["repro"]:
            arm_s["repro"][rk] = _agg([r["arms"][arm]["repro"][rk] for r in seed_runs])

        rand_keys = list(seed_runs[0]["arms"][arm]["random_words"].keys())
        Lmax_key = rand_keys[-1]
        for lk in rand_keys:
            arm_s["random_words"][lk] = {}
            for mode in seed_runs[0]["arms"][arm]["random_words"][lk]:
                tc = sum(r["arms"][arm]["random_words"][lk][mode]["clf_correct_count"] for r in seed_runs)
                tn = sum(r["arms"][arm]["random_words"][lk][mode]["n"] for r in seed_runs)
                arm_s["random_words"][lk][mode] = {
                    "correct_total": int(tc),
                    "n_total": int(tn),
                    "pooled_acc": round(tc / max(1, tn), 4),
                    "clf_acc": _agg([r["arms"][arm]["random_words"][lk][mode]["clf_acc"] for r in seed_runs]),
                    "logit_margin_mean": _agg([r["arms"][arm]["random_words"][lk][mode]["logit_margin_mean"] for r in seed_runs]),
                    "obs_start_mass_selected": _agg([r["arms"][arm]["random_words"][lk][mode]["obs_start_mass_selected"] for r in seed_runs]),
                    "obs_start_mass_h0": _agg([r["arms"][arm]["random_words"][lk][mode]["obs_start_mass_h0"] for r in seed_runs]),
                    "obs_start_mass_h1": _agg([r["arms"][arm]["random_words"][lk][mode]["obs_start_mass_h1"] for r in seed_runs]),
                    "preattn_mean_err_deg": _agg([r["arms"][arm]["random_words"][lk][mode]["preattn_mean_err_deg"] for r in seed_runs]),
                }

        for sname in ("repeat_order3", "repeat_order5", "alt_inverse_g4g5"):
            arm_s["structured_longest"][sname] = {"L": seed_runs[0]["arms"][arm]["structured_longest"][sname]["L"]}
            for mode in ("live", "live_snap32_autonomous"):
                tc = sum(r["arms"][arm]["structured_longest"][sname][mode]["clf_correct_count"] for r in seed_runs)
                tn = sum(r["arms"][arm]["structured_longest"][sname][mode]["n"] for r in seed_runs)
                arm_s["structured_longest"][sname][mode] = {
                    "correct_total": int(tc),
                    "n_total": int(tn),
                    "pooled_acc": round(tc / max(1, tn), 4),
                    "clf_acc": _agg([r["arms"][arm]["structured_longest"][sname][mode]["clf_acc"] for r in seed_runs]),
                    "obs_start_mass_selected": _agg([r["arms"][arm]["structured_longest"][sname][mode]["obs_start_mass_selected"] for r in seed_runs]),
                }

        for mode in ("live", "live_snap32_autonomous"):
            tc = arm_s["random_words"][Lmax_key][mode]["correct_total"]
            tn = arm_s["random_words"][Lmax_key][mode]["n_total"]
            for sname in ("repeat_order3", "repeat_order5", "alt_inverse_g4g5"):
                tc += arm_s["structured_longest"][sname][mode]["correct_total"]
                tn += arm_s["structured_longest"][sname][mode]["n_total"]
            arm_s["pooled_longest"][mode] = {
                "correct_total": int(tc),
                "n_total": int(tn),
                "pooled_acc": round(tc / max(1, tn), 4),
            }

        summary[arm] = arm_s
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="v1.6.1 Zero-Learning Fixed-Sink Baseline (V16-M1)")
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=str, default=str(RESULTS_DIR / "v16_stage1_fixed_sink_baseline.json"))
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()
    if args.workers > 1 and len(seeds) > 1:
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(seeds))) as ex:
            futs = [ex.submit(run_seed_fixed_sink, s, args.steps, args.quick) for s in seeds]
            seed_runs = [f.result() for f in futs]
    else:
        seed_runs = [run_seed_fixed_sink(s, args.steps, args.quick) for s in seeds]
    seed_runs.sort(key=lambda r: int(r["seed"]))

    payload = {
        "config": {"seeds": seeds, "steps": args.steps, "quick": args.quick, "snap_every": 32},
        "total_wall_sec": round(time.time() - t0, 2),
        "summary": build_summary_fixed_sink(seed_runs),
        "seeds": seed_runs,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_p} ({payload['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
