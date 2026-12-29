# `v1.6 / v1.6.2` Final Closure: Errata (`V16-0`), Autonomous Readout Integration (`V16-M1` / `5a`) + Post-Hoc Fixed-Sink Controls, & 124M Matched Non-Commuting Perturbation Controls (`V16-C1` / `5b`)

- **Pre-Registration Lock:** [PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md](../PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md) (locked at commit `fcc7449` prior to all `v1.6` CPU and H100 runs)
- **Triggering Audit:** Sixth independent research evaluation (`8.5/10` — Weak Accept to Accept; `Mechanistic evidence 9.5/10`, `Math 9.0/10`, `Scientific significance 9.0/10`)
- **Raw Committed JSON Artifacts:**
  - `results/v16_stage1_autonomous_anchor.json` (`$0` CPU, `1,641.4s`, `3` arms × `3` seeds = `9` evaluated `2`-layer `~83k`-param models: `6` newly introduced runs [`3` `anchor` + `3` `ssmax`] plus `3` deterministic paired baseline re-runs of `v1.4`'s `graded_so2_so3_cay2_stab`; `768` random + `1,080` full-coverage structured repeats = `1,848` words at `L=4,080–4,096`)
  - `results/v16_stage1_fixed_sink_baseline.json` (`$0` CPU, `3,315.2s`, **post-hoc `v1.6.1`** zero-learning fixed-sink controls on identical deterministic batches: `3` newly trained `graded_so2_so3_cay2_fixed_sink` runs [`83,036` params, `+0` learnable params] plus `3` zero-training inference-only `baseline_infer_fixed_sink` evaluations on frozen baseline checkpoints; total distinct Stage-1 training runs across all waves = `186` [`114` baseline/wedge + `48` `v1.3` + `15` `v1.4` + `9` new `v1.6` arms], with `96/96` exact geometry-free block matches across all `12` distinct trained `v1.6` models [`15` JSON arm-seed records across the two Stage-1 `v1.6` JSONs because `baseline_infer_fixed_sink` reuses the `3` `stab` models; `120/120` across all `15` entries])
  - `results/v16_hybrid_matched_perturbation.json` (`$0.995` H100, `834.8s`, `10` conditions × `3` saved `124M` `4-Role Hybrid` seeds; bitwise `0.0` `parity_bf16_rel_err` in `mode="none"` confirms exact op-order equivalence with `GradedGaugeAttention124M.forward`, while active perturbation magnitudes are separately verified via `L2` and `SO(3)` geodesic displacement audits)
  - `results/v16_matched_perturbation_intervals.json` (`$0` CPU, deterministic derivation of paired `df=2` Student-`t` 95% CIs and exact exhaustive `3^3=27`-resample nonparametric bootstrap intervals for every `V16-C1` comparison)
  - `results/v16_dilution_and_drift_fits.json` (`$0` CPU, deterministic derivation of `v14`/`v15` 1-parameter dilution law fits, per-seed diffusive log-log slopes, and exact pooled `1,848`-word counts from raw JSONs)
- **Total Incremental GPU Spend:** **`$0.995`**

---

## Executive Scorecard (All `PREREG_V16` Gates Verbatim)

| Gate | Pre-Registered Criterion | Verdict | Observed 3-Seed Outcome |
| :--- | :--- | :---: | :--- |
| **`V16-0` (`A`)** | Fix 3 pooled `L=4k` percentages (`4.76% / 10.17% / 45.89%`), `170.7×` max train / `256×` cal wording, cite Brandoit et al. (`arXiv:2609.32447`), disclose `is_aligned`, snap-boundary/identity-suffix nuances, & seed-0 `78.2%` Python skew | **COMPLETE** | Verified verbatim against raw integer counts (`88 / 188 / 848 / 1,846 / 1,847` of `1,848`) and applied across `main.tex`, `PAPER.md`, `generate_figures.py`, `SUMMARY_V15`, and `references.bib`. |
| **`V16-M1` (`5a`)** *(locked prereg)* | Autonomous (`0` manual `START` shift, `0` `t==0` hard-coding, unmodified SDPA) arm hits `>=90%` live at `L=4,096` (`3/3`), `ST >= 0.40`, and `>=90%` pooled across `1,848` words w/ `snap32` alone | **PASS (`ssmax` 3/3) / PARTIAL (`anchor`)** | **`ssmax` (`+4` scalars, position-agnostic):** **`96.35%`** (`740/768`; `97.3 / 91.8 / 100.0%`, `3/3`), `ST = 0.686`, causal ablation → `1.17%`; **`ssmax + geometry-free snap32`** = **`99.08%` (`1,831/1,848`)** (`100.0%` across ALL 3 ballistic suites). **`anchor` (`+8` params, content key):** discovers `START` exclusively on the $I_{60}$-aligned head `h1` (`0.934` vs `0.339` moves, `β·Δk=+0.657`), while unaligned `h0` (`0/12` blocks) has `β·Δk=-0.088` (`-0.181 / +0.013 / -0.094`, `ST_h0<0.0001`), hitting `91.41%` live (`75.8 / 98.4 / 100.0%`, `ST_h1=0.362`, two-head avg `ST = 0.181`, ablation → `1.82%`) and **`99.03%` (`1,830/1,848`)** w/ `snap32` (`72/72` block match across `9` models). |
| **`Post-hoc` (`v1.6.1`)** | Referee-requested zero-learning `+0`-param `j=0` fixed-sink baselines (`0` target calibration) on identical deterministic batches | **POST-HOC CONTROL** | Trained `fixed_sink` (`+0`p, `j=0` fixed) hits **`92.32%`** live (`100/100/77.0%`, `ST=0.679`, ablation → `1.43%`) / **`99.95%` (`1,847/1,848`)** w/ `snap32`; zero-training `baseline_infer_fixed_sink` hits **`99.61%`** live (`100/98.8/100%`, `ST=0.990`) / **`100.00%` (`1,848/1,848`)** w/ `snap32`. Geometry-free `l16_val_proto_acc > 10%` matches exact `is_aligned` on **`96/96` blocks across all `12` distinct trained `v1.6` models** (`15` JSON entries; `120/120` incl. reused `stab`). |
| **`V16-C1` (`5b`)** | Exact matched non-commuting controls `M1_swirl` (pointwise norm/L2/geodesic match) & `M2_rigid_so3` (Lie automorphism) vs. `I2b` on `124M` `4-Role Hybrid` (`3` seeds, `bf16` parity `<1e-4`) | **OUTCOME `C1-NonComm` (LM/16k/Slow) & Directional (Fast Py≥12)** | Bitwise `0.0` `mode="none"` parity (identical kernel/op order); exact perturbation match (`M1` `1.000×` L2/geodesic; `M2` `0.998×` RMS, exact `er`/`comm`). On **`both_so3` & `fast_qk`** (`FW 5M`, `WT-103`, `doc16k Q4`), `I2b` exceeds BOTH `M1` & `M2` on `3/3` seeds with paired-difference `95%` Student-`t` CIs (`df=2`) strictly excluding `0` (e.g., `both_so3` FW vs `M1`: `+0.0196`, `t95 [+0.0138, +0.0255]`, exhaustive 27-resample bootstrap `[+0.0176, +0.0222]`, log-ratio `t95 [2.28×, 12.09×]`; full intervals in `v16_matched_perturbation_intervals.json`). On **`Slow QKV`**, all `3/3` paired diffs are positive on `FW`, `WT-103`, and `LAMBADA`, though `df=2` `t`-95% CIs straddle `0` on `FW vs M1`, `WT-103`, and `LAMBADA`. On **`Fast Q/K` `Py ≥12-ind`**, `M1/M2` (`+0.305 / +0.306`) match `I2b` (`+0.328`), isolating directional alignment sensitivity. |

---

## 1. `V16-M1` (`5a`) — Autonomous Readout Stabilization (`L = 16 .. 4,096`, `$0` CPU)

All four trained parameter-matched arms (`d=64, L=2, H=4`, `83,036–83,044` params: `Gauge-RoPE`, `fixed_sink`, `anchor`, and `ssmax`, plus inference-only `baseline_infer_fixed_sink`) were trained strictly on `L ∈ [4, 24]` (`2,500` steps, seeds `{0, 1, 2}`) with zero regression on short OOD or filler (`ood_L192 = 1.000`, `ood_L48_fill96 = 1.000` for `fixed_sink`, `anchor`, and `ssmax`, `3/3` seeds). All `snap32` evaluations below use **strictly geometry-free block selection (`l16_val_proto_acc > 10%`, matching exact $I_{60}$ alignment on `96/96` blocks across all `12` distinct `v1.6` models)** and **ZERO manual `L=16` target-mass calibration**.

### 1A. Autonomous & Zero-Learning Fixed-Sink Random-Word Extrapolation (`0` Manual `START` Target Calibration, `0` `snap32`)

| Arm (`Params`, `j=0` Hard-Coded?) | `L=16` (`ST`) | `L=192` (`ST`) | `L=512` (`ST`) | `L=1,024` (`ST`) | `L=2,048` (`ST`) | **`L=4,096` Live (`ST`, Margin)** | **`L=4,096` Ablated (`ST`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`83,036`, No)** | `100.0%` (`0.905`) | `99.87%` (`0.433`) | `82.68%` (`0.232`) | `46.88%` (`0.132`) | `20.70%` (`0.069`) | `9.24%` (`71/768`, `0.038`, `-4.63`) | — |
| **`+ Fixed Sink, Trained` (`83,036`, `+0`p, Yes)** | `100.0%` (`0.735`) | `100.0%` (`0.685`) | `100.0%` (`0.704`) | `99.74%` (`0.687`) | `97.53%` (`0.682`) | **`92.32%`** (`709/768`, `0.679`, `+7.16`) | `1.43%` (`11/768`, `0.001`) |
| **`Baseline + Infer Fixed Sink` (`83,036`, `+0`p, Yes)** | `100.0%` (`0.994`) | `100.0%` (`0.992`) | `100.0%` (`0.991`) | `100.0%` (`0.990`) | `100.0%` (`0.990`) | **`99.61%`** (`765/768`, `0.990`, `+8.02`) | `9.24%` (`71/768`, `0.038`) |
| **`+ Content Anchor` (`83,044`, `+8`p, No)** | `100.0%` (`0.802`) | `100.0%` (`0.630`) | `100.0%` (`0.551`) | `100.0%` (`0.487`) | `99.22%` (`0.427`) | **`91.41%`** (`702/768`, `0.362*`, `+5.45`) | `1.82%` (`14/768`, `0.003`) |
| **`+ Query SSMax` (`83,040`, `+4` sc, No)** | `100.0%` (`0.943`) | `100.0%` (`0.852`) | `99.93%` (`0.799`) | `99.35%` (`0.770`) | `98.96%` (`0.716`) | **`96.35%`** (`740/768`, `0.686`, `+7.56`) | `1.17%` (`9/768`, `0.007`) |

- **Per-seed `L=4,096` live random accuracy:** Baseline `[11.33%, 12.11%, 4.30%]`; trained `fixed_sink` `[100.00%, 100.00%, 76.95%]` (`s2` had `15.14°` diffusive drift despite `ST=0.805`, jumping to `100.0%` with `snap32`); `baseline_infer_fixed_sink` `[100.00%, 98.83%, 100.00%]`; `anchor` `[75.78%, 98.44%, 100.00%]`; `ssmax` `[97.27%, 91.80%, 100.00%]`.
- **Single-Head (`h1`-Only) Content-Key Anchor Discovery (`graded_so2_so3_cay2_anchor`, zero `t==0` hard-coding):** Starting from uniform `k_anc ≈ 0.50` at step 0, gradient descent on `L ∈ [4, 24]` learns positive `START` anchoring **exclusively on the $I_{60}$-aligned Layer-0 `SO(3)` head `h1`** (`9/12` aligned blocks across seeds, vs. `0/12` on `h0`), whereas the unaligned head **`h0` learns negative or near-zero contrast** and carries `<0.0001` `START` mass at `L=4,096` (`*`two-head mean `ST = 0.181`):
  - `s0`: **`h1`** (`4/4` aligned): `k_anc(START)=0.9350`, `moves=0.3100`, `filler=0.2818`, `β=1.1103` (`β·Δk = +0.6939`, `ST_h1=0.336`) | **`h0`** (`0/4` aligned): `k_anc(START)=0.3703`, `moves=0.5496`, `β=1.0104` (**`β·Δk = -0.1812`**, `ST_h0=0.0000`)
  - `s1`: **`h1`** (`3/4` aligned): `k_anc(START)=0.9437`, `moves=0.3448`, `filler=0.2598`, `β=1.0985` (`β·Δk = +0.6579`, `ST_h1=0.386`) | **`h0`** (`0/4` aligned): `k_anc(START)=0.5668`, `moves=0.5540`, `β=0.9788` (**`β·Δk = +0.0125`**, `ST_h0=0.0001`)
  - `s2`: **`h1`** (`2/4` aligned): `k_anc(START)=0.9232`, `moves=0.3623`, `filler=0.3200`, `β=1.1060` (`β·Δk = +0.6204`, `ST_h1=0.363`) | **`h0`** (`0/4` aligned): `k_anc(START)=0.4266`, `moves=0.5213`, `β=0.9935` (**`β·Δk = -0.0941`**, `ST_h0=0.0000`)
  - **Positioning vs. post-hoc zero-learning fixed sink:** Whenever the anchor position is known to sit at fixed `j=0`, the zero-learning `+0`-param inference fixed sink is strictly superior (**`99.61%` live / `100.00%` [`1,848/1,848`] + `snap32`**), proving that the `4k` rescue stems from exact analytical $O(\log L)$ logit compensation rather than learned sink capacity. Learned `SSMax` (`+4` scalars) and `anchor` (`+8` params) add value only when anchor positions are unknown or shift mid-stream (e.g., multi-episode or multi-turn contexts where hard-coding `j=0` is invalid), where `SSMax` (`ST = 0.686`, `96.35%` `3/3`) avoids both `j=0` hard-coding and `anchor`'s `h1`-only / under-compensated (`0.657 < 1.0`) bottleneck.

### 1B. Autonomous & Post-Hoc Fixed-Sink Readout + Geometry-Free `snap32` at `L = 4,080–4,096` (`0` Target Calibration, `0` Exact $I_{60}$ Geometry)

| Arm (`val_acc > 10%` `snap32`, `96/96` exact match across `12` distinct trained models [`15` JSON entries]) | `random` (`768`) | `repeat_order3` (`540`) | `repeat_order5` (`360`) | `alt_inverse` (`180`) | **Pooled Grand Total (`1,848`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gauge-RoPE` (`snap32` only, no `START` shift) | `9.51%` (`73/768`) | `17.59%` (`95/540`) | `3.89%` (`14/360`) | `3.33%` (`6/180`) | `10.17%` (`188 / 1,848`) |
| **`+ Fixed Sink (Trained, +0p, j=0)` + `snap32`** | **`100.00%`** (`768/768`) | `99.81%` (`539/540`) | **`100.00%`** (`360/360`) | **`100.00%`** (`180/180`) | **`99.95%` (`1,847 / 1,848`)** |
| **`Baseline + Infer Fixed Sink (+0p, j=0)` + `snap32`** | **`100.00%`** (`768/768`) | **`100.00%`** (`540/540`) | **`100.00%`** (`360/360`) | **`100.00%`** (`180/180`) | **`100.00%` (`1,848 / 1,848`)** |
| **`+ Content Anchor (+8p, pos-agnostic)` + `snap32`** | **`100.00%`** (`768/768`) | `97.22%` (`525/540`) | `99.44%` (`358/360`) | `99.44%` (`179/180`) | **`99.03%` (`1,830 / 1,848`)** |
| **`+ Query SSMax (+4 sc, pos-agnostic)` + `snap32`** | `97.79%` (`751/768`) | **`100.00%`** (`540/540`) | **`100.00%`** (`360/360`) | **`100.00%`** (`180/180`) | **`99.08%` (`1,831 / 1,848`)** |

---

## 2. `V16-C1` (`5b`) — 124M `4-Role Hybrid` Matched Non-Commuting Perturbation Controls (`$0.995` H100)

### 2A. Exact Geometry & Displacement Match Verification (`val_5M`, `3`-seed mean, disjoint `train_505M` `u1` & $\phi$)

| Perturbation Mode | Head | Eff. Rank `er` | Comm. Angle | Holonomy Div | `L2` RMS Ratio vs. `I2b` | Geodesic Step Disp (Ratio vs. `I2b`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`none`) | Slow `h=10` / Fast `h=11` | `2.017 / 2.030` | `33.27° / 50.82°` | `121.1° / 124.7°` | `0.000 / 0.000` | `0.02° / 0.02°` (`0.001`) |
| **`I2b` (`rank1_normpres`)** | Slow `h=10` / Fast `h=11` | **`1.000 / 1.000`** | **`0.00° / 0.00°`** | **`0.03° / 0.03°`** | `1.000 / 1.000` | `27.02° / 35.65°` (`1.000 / 1.000`) |
| **`M1_swirl` (pointwise match)** | Slow `h=10` / Fast `h=11` | **`2.301 / 2.331`** | **`37.83° / 57.29°`** | **`121.5° / 125.1°`** | **`1.0000 / 1.0000`** | `27.00° / 35.81°` (**`1.0000 / 1.0000`**) |
| **`M2_rigid_so3` ($\bar{\phi}=67.35^\circ$)** | Slow `h=10` / Fast `h=11` | **`2.017 / 2.029`** | **`33.19° / 50.76°`** | **`121.1° / 124.8°`** | **`0.9978 / 0.9981`** | `27.15° / 36.00°` (**`1.0060 / 1.0051`**) |

### 2B. Downstream Comparison: Collapsing Non-Commutativity (`I2b`) vs. Matched Non-Commuting Perturbations (`M1`, `M2`)

| Target Head(s) & Perturbation | $\Delta$ `FW 5M` | $\Delta$ `WT-103` PPL | $\Delta$ `LAMBADA` PPL | $\Delta$ `Py All` | $\Delta$ `Py ≥12-ind` | $\Delta$ `doc16k Q4 (+vm)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slow `QKV` (`h=10`) — `I2b`** | **`+0.0016 ± .0005`** (`3/3`) | **`+0.174 ± .068`** (`3/3`) | **`+1.381 ± .509`** (`3/3`) | **`+0.0019 ± .0011`** (`3/3`) | **`+0.0054 ± .0033`** (`3/3`) | `+0.0028 ± .0026` |
| Slow `QKV` (`h=10`) — `M1_swirl` | `+0.0005 ± .0005` (`3.0×` less) | `+0.038 ± .047` (`4.6×` less) | `-0.198 ± .672` | `+0.0005 ± .0005` (`3.7×` less) | `+0.0020 ± .0020` (`2.7×` less) | `+0.0025 ± .0021` |
| Slow `QKV` (`h=10`) — `M2_rigid_so3` | `+0.0005 ± .0004` (`3.4×` less) | `+0.043 ± .041` (`4.0×` less) | `+0.467 ± .292` (`3.0×` less) | `+0.0004 ± .0004` (`4.7×` less) | `+0.0024 ± .0025` (`2.3×` less) | `+0.0010 ± .0014` |
| **Fast `Q/K` (`h=11`) — `I2b`** | **`+0.0222 ± .0021`** (`3/3`) | **`+1.978 ± .540`** (`3/3`) | `+0.240 ± 3.352` | **`+0.0518 ± .0472`** (`3/3`) | `+0.3281 ± .3835` *(s0: `78%`)* | **`+0.0360 ± .0052`** (`3/3`) |
| Fast `Q/K` (`h=11`) — `M1_swirl` | `+0.0042 ± .0010` (`5.2×` less) | `+0.415 ± .181` (`4.8×` less) | `+0.035 ± 2.260` | `+0.0308 ± .0330` (`1.7×` less) | `+0.3049 ± .2811` *(similar!)* | `+0.0064 ± .0047` (`5.6×` less) |
| Fast `Q/K` (`h=11`) — `M2_rigid_so3` | `+0.0044 ± .0010` (`5.0×` less) | `+0.450 ± .125` (`4.4×` less) | `-0.121 ± 1.404` | `+0.0243 ± .0230` (`2.1×` less) | `+0.3062 ± .2826` *(similar!)* | `+0.0051 ± .0028` (`7.0×` less) |
| **Both `SO(3)` (`h=10,11`) — `I2b`** | **`+0.0244 ± .0012`** (`3/3`) | **`+2.155 ± .626`** (`3/3`) | `+1.875 ± 2.798` | **`+0.0536 ± .0469`** (`3/3`) | `+0.3428 ± .3959` | **`+0.0400 ± .0022`** (`3/3`) |
| Both `SO(3)` — `M1_swirl` | `+0.0048 ± .0013` (**`5.1×` less**) | `+0.451 ± .194` (**`4.8×` less**) | `-0.121 ± 2.284` | `+0.0312 ± .0327` (`1.7×` less) | `+0.3071 ± .2792` | `+0.0090 ± .0067` (**`4.4×` less**) |
| Both `SO(3)` — `M2_rigid_so3` | `+0.0050 ± .0014` (**`4.9×` less**) | `+0.494 ± .158` (**`4.4×` less**) | `+0.403 ± 1.568` | `+0.0247 ± .0227` (`2.2×` less) | `+0.3086 ± .2798` | `+0.0061 ± .0028` (**`6.6×` less**) |

**Interval Estimates (`n=3`, `results/v16_matched_perturbation_intervals.json`):** Because `n=3` seeds allow only `3^3 = 27` ordered nonparametric bootstrap resamples (`10` unique multisets) and a two-sided paired sign-test floor of `p = 0.25`, we report deterministic paired `df=2` Student-`t` 95% CIs (`t_crit = 4.3027`) alongside exact exhaustive 27-resample bootstrap support (full `[min, max]`):

| Comparison (`I2b` vs. Control, `n=3`) | Paired Diff `mean` | `95% t-CI (df=2)` | `Boot27` Diff Support | Log-Ratio `95% t-CI` | `Boot27` Ratio-of-Means |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`both_so3` `FW 5M`** vs. `M1` / `M2` | `+0.0196` / `+0.0194` | **`[+0.0138, +0.0255]`** / **`[+0.0136, +0.0253]`** | `[+0.0176, +0.0222]` / `[+0.0177, +0.0221]` | **`[2.28×, 12.09×]`** / **`[2.16×, 11.84×]`** | `[4.20×, 7.73×]` / `[4.03×, 7.50×]` |
| **`both_so3` `WT-103`** vs. `M1` / `M2` | `+1.704` / `+1.661` | **`[+0.624, +2.783]`** / **`[+0.498, +2.824]`** | `[+1.202, +1.959]` / `[+1.122, +1.967]` | **`[3.11×, 8.05×]`** / **`[3.99×, 4.84×]`** | `[4.26×, 6.18×]` / `[4.28×, 4.60×]` |
| **`both_so3` `doc16k Q4`** vs. `M1` / `M2` | `+0.0310` / `+0.0339` | **`[+0.0194, +0.0427]`** / **`[+0.0284, +0.0394]`** | `[+0.0263, +0.0357]` / `[+0.0316, +0.0360]` | `[0.83×, 35.51×]` / **`[1.98×, 25.95×]`** | `[2.61×, 11.82×]` / `[5.07×, 13.00×]` |
| **`fast_qk` `FW 5M`** vs. `M1` / `M2` | `+0.0180` / `+0.0178` | **`[+0.0105, +0.0255]`** / **`[+0.0103, +0.0252]`** | `[+0.0154, +0.0213]` / `[+0.0156, +0.0212]` | **`[2.35×, 12.08×]`** / **`[2.25×, 11.48×]`** | `[4.02×, 7.66×]` / `[4.18×, 7.42×]` |
| `slow_qkv` `FW 5M` vs. `M1` / `M2` | `+0.0011` / `+0.0011` | `[-0.0001, +0.0022]` / **`[+0.0001, +0.0021]`** | `[+0.0007, +0.0016]` / `[+0.0009, +0.0016]` | `[0.45×, 41.97×]` / `[0.62×, 34.48×]` | `[1.64×, 10.00×]` / `[2.00×, 10.00×]` |
| `slow_qkv` `WT-103` vs. `M1` / `M2` | `+0.136` / `+0.131` | `[-0.082, +0.354]` / `[-0.027, +0.288]` | `[+0.065, +0.234]` / `[+0.076, +0.200]` | `[0.30×, 202.8×]` / *denom=0* | `[1.71×, 16.60×]` / *n/a* |
| `slow_qkv` `LAMBADA` vs. `M1` / `M2` | `+1.579` / `+0.914` | `[-1.089, +4.247]` / `[-0.084, +1.911]` | `[+0.799, +2.804]` / `[+0.452, +1.183]` | *denom<0* / `[0.56×, 20.07×]` | *n/a* / `[1.94×, 7.58×]` |

**Key Takeaway:** On `both_so3` and `fast_qk` general LM (`FW 5M`, `WT-103`, `doc16k Q4 +vm`), paired-difference `95%` `t`-CIs strictly exclude `0` against both matched non-commuting controls (`M1_swirl` and `M2_rigid_so3`, `27°–36°` step displacement), and exhaustive 27-resample bootstrap support is strictly positive across all `3/3` seeds. On `Slow QKV`, all `3/3` paired differences are positive on `FW 5M`, `WT-103`, and `LAMBADA`, but `df=2` `t`-95% CIs straddle `0` on `FW vs M1`, `WT-103`, and `LAMBADA` (directional evidence only at `n=3`). On `Fast Q/K` deep Python (`Py ≥12-ind`, seed-0 `78.2%` share), `M1/M2` (`+0.305 / +0.306`) reproduce most of `I2b` (`+0.328`; `I2b > M1` only `1/3`), isolating directional alignment with frozen indentation axes. Note also that `parity_bf16_rel_err = 0.0` in `v16_hybrid_matched_perturbation.json` reflects bitwise-identical `bf16` kernel execution when `mode="none"` (confirming zero wrapper drift; active perturbation magnitudes are verified separately in Table 2A).
