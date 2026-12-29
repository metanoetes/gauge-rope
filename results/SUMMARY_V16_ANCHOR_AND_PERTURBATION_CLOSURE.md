# `v1.6` Final Closure: Errata (`V16-0`), Autonomous Persistent Attention Anchor (`V16-M1` / `5a`), & 124M Matched Non-Commuting Perturbation Controls (`V16-C1` / `5b`)

- **Pre-Registration Lock:** [PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md](../PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md) (locked at commit `fcc7449` prior to all `v1.6` CPU and H100 runs)
- **Triggering Audit:** Sixth independent research evaluation (`8.5/10` — Weak Accept to Accept; `Mechanistic evidence 9.5/10`, `Math 9.0/10`, `Scientific significance 9.0/10`)
- **Raw Committed JSON Artifacts:**
  - `results/v16_stage1_autonomous_anchor.json` (`$0` CPU, `1,641.4s`, `3` arms × `3` seeds = `9` `2`-layer `~83k` models, `768` random words + `1,080` full-coverage structured repeats = `1,848` words at `L=4,080–4,096`)
  - `results/v16_hybrid_matched_perturbation.json` (`$0.995` H100, `834.8s`, `10` conditions × `3` saved `124M` `4-Role Hybrid` seeds)
  - `results/v16_dilution_and_drift_fits.json` (`$0` CPU, deterministic derivation of `v14`/`v15` 1-parameter dilution law fits, per-seed diffusive log-log slopes, and exact pooled `1,848`-word counts from raw JSONs)
- **Total Incremental GPU Spend:** **`$0.995`**

---

## Executive Scorecard (All `PREREG_V16` Gates Verbatim)

| Gate | Pre-Registered Criterion | Verdict | Observed 3-Seed Outcome |
| :--- | :--- | :---: | :--- |
| **`V16-0` (`A`)** | Fix 3 pooled `L=4k` percentages (`4.76% / 10.17% / 45.89%`), `170.7×` max train / `256×` cal wording, cite Brandoit et al. (`arXiv:2609.32447`), disclose `is_aligned`, snap-boundary/identity-suffix nuances, & seed-0 `78.2%` Python skew | **COMPLETE** | Verified verbatim against raw integer counts (`88 / 188 / 848 / 1,846 / 1,847` of `1,848`) and applied across `main.tex`, `PAPER.md`, `generate_figures.py`, `SUMMARY_V15`, and `references.bib`. |
| **`V16-M1` (`5a`)** | Autonomous (`0` manual `START` shift, `0` `t==0` hard-coding, unmodified SDPA) arm hits `>=90%` live at `L=4,096` (`3/3`), `ST >= 0.40`, and `>=90%` pooled across `1,848` words w/ `snap32` alone | **PASS (`ssmax` 3/3) / PARTIAL (`anchor`)** | **`ssmax` (`+4` scalars):** **`96.35%`** (`740/768`; `97.3 / 91.8 / 100.0%`, `3/3`), `ST = 0.686`, causal ablation → `1.17%`; **`ssmax + geometry-free snap32`** = **`99.08%` (`1,831/1,848`)** (`100.0%` across ALL 3 ballistic suites!). **`anchor` (`+8` params, content key):** spontaneously discovers `START` (`0.935` vs `0.339` moves, `Δk=+0.596`), hits **`91.41%`** live (`75.8 / 98.4 / 100.0%`, `ST=0.362`, ablation → `1.82%`), and **`99.03%` (`1,830/1,848`)** w/ geometry-free `snap32` (`100.0%` random). Geometry-free `l16_val_proto_acc > 10%` matches exact `is_aligned` on **`72/72` blocks (`9/9` models)**! |
| **`V16-C1` (`5b`)** | Exact matched non-commuting controls `M1_swirl` (pointwise norm/L2/geodesic match) & `M2_rigid_so3` (Lie automorphism) vs. `I2b` on `124M` `4-Role Hybrid` (`3` seeds, `bf16` parity `<1e-4`) | **OUTCOME `C1-NonComm` (LM/16k/Slow) & Directional (Fast Py≥12)** | `0.0` parity err; exact match (`M1` `1.000×` L2/geodesic; `M2` `0.998×` RMS, exact `er`/`comm`). On **`FW 5M`, `WT-103`, `doc16k Q4`, & `Slow QKV` `LAMBADA`**, `I2b` exceeds BOTH `M1` & `M2` on `3/3` seeds (`n=3`, sign-test floor `p=0.25`; `both` FW: `+0.0244±.0012` vs `+0.0048±.0013 / +0.0050±.0014`, per-seed ratios `4.0–7.7×`; `WT-103`: `4.3–6.2×`; `16k Q4`: `2.6–13.0×`). On **`Fast Q/K` `Py ≥12-ind`**, `M1/M2` (`+0.305 / +0.306`) reproduce most of `I2b` (`+0.328`), honestly isolating directional alignment sensitivity there. |

---

## 1. `V16-M1` (`5a`) — Autonomous Readout Stabilization (`L = 16 .. 4,096`, `$0` CPU)

All three parameter-matched arms (`d=64, L=2, H=4`, `83,036–83,044` params) were trained strictly on `L ∈ [4, 24]` (`2,500` steps, seeds `{0, 1, 2}`) with zero regression on short OOD or filler (`ood_L192 = 1.000`, `ood_L48_fill96 = 1.000` for both autonomous arms, `3/3` seeds). All `snap32` evaluations below use **strictly geometry-free block selection (`l16_val_proto_acc > 10%`, matching exact $I_{60}$ alignment on `72/72` blocks across all `9` models)** and **ZERO manual `START` logit shifts**.

### 1A. 100% Autonomous Random-Word Extrapolation (`0` Manual `START` Shift, `0` `snap32`)

| Arm (`Params`) | `L=16` (`ST`) | `L=192` (`ST`) | `L=512` (`ST`) | `L=1,024` (`ST`) | `L=2,048` (`ST`) | **`L=4,096` Live (`ST`, Margin)** | **`L=4,096` Scaling Ablated (`ST`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`83,036`)** | `100.0%` (`0.905`) | `99.87%` (`0.433`) | `82.68%` (`0.232`) | `46.88%` (`0.132`) | `20.70%` (`0.069`) | `9.24%` (`71/768`, `0.038`, `-4.63`) | — |
| **`+ Persistent Anchor` (`83,044`)** | `100.0%` (`0.802`) | `100.0%` (`0.630`) | `100.0%` (`0.551`) | `100.0%` (`0.487`) | `99.22%` (`0.427`) | **`91.41%`** (`702/768`, `0.362`, `+5.45`) | `1.82%` (`14/768`, `0.003`) |
| **`+ Query SSMax` (`83,040`)** | `100.0%` (`0.943`) | `100.0%` (`0.852`) | `99.93%` (`0.799`) | `99.35%` (`0.770`) | `98.96%` (`0.716`) | **`96.35%`** (`740/768`, `0.686`, `+7.56`) | `1.17%` (`9/768`, `0.007`) |

- **Per-seed `L=4,096` live autonomous random accuracy:** Baseline `[11.33%, 12.11%, 4.30%]`; `anchor` `[75.78%, 98.44%, 100.00%]`; `ssmax` `[97.27%, 91.80%, 100.00%]`.
- **Spontaneous Content-Key Anchor Discovery (`graded_so2_so3_cay2_anchor`, zero `t==0` hard-coding):** Starting from uniform `k_anc ≈ 0.50` across all tokens at step 0, gradient descent on `L ∈ [4, 24]` learns on the active Layer-0 `SO(3)` head `h1`:
  - `s0`: `k_anc(START) = 0.9350`, `k_anc(moves) = 0.3100`, `k_anc(filler) = 0.2818`, `β = 1.1103` (`β·Δk = 0.6939`)
  - `s1`: `k_anc(START) = 0.9437`, `k_anc(moves) = 0.3448`, `k_anc(filler) = 0.2598`, `β = 1.0985` (`β·Δk = 0.6579`)
  - `s2`: `k_anc(START) = 0.9232`, `k_anc(moves) = 0.3623`, `k_anc(filler) = 0.3200`, `β = 1.1060` (`β·Δk = 0.6204`)
  - Because `β·Δk ≈ 0.657 < 1.0`, dilution slows from $L^{-1}$ to $L^{-0.343}$ (`ST = 0.362` at `L=4,096`, `9.6×` baseline). On `ssmax`, learned Layer-0 `s_h` is `[0.225, 0.229]` (`s0`), `[0.208, 0.240]` (`s1`), `[0.189, 0.229]` (`s2`), maintaining `ST = 0.686` at `L=4,096`.

### 1B. Autonomous Readout + Geometry-Free `snap32` at `L = 4,080–4,096` (`0` Manual `START` Shift, `0` Exact $I_{60}$ Geometry)

| Arm (`0` manual `START` shift, `val_acc > 10%` `snap32`) | `random` (`768`) | `repeat_order3` (`540`) | `repeat_order5` (`360`) | `alt_inverse` (`180`) | **Pooled Grand Total (`1,848`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gauge-RoPE` (`snap32` only, no `START` shift) | `9.51%` (`73/768`) | `17.59%` (`95/540`) | `3.89%` (`14/360`) | `3.33%` (`6/180`) | `10.17%` (`188 / 1,848`) |
| **`+ Persistent Anchor` + `snap32`** | **`100.00%`** (`768/768`) | `97.22%` (`525/540`) | `99.44%` (`358/360`) | `99.44%` (`179/180`) | **`99.03%` (`1,830 / 1,848`)** |
| **`+ Query SSMax` + `snap32`** | `97.79%` (`751/768`) | **`100.00%`** (`540/540`) | **`100.00%`** (`360/360`) | **`100.00%`** (`180/180`) | **`99.08%` (`1,831 / 1,848`)** |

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

**Key Takeaway (at `n=3`, paired sign-test floor `p=0.25`, no parametric significance claimed):** On general prose language modeling (`FW 5M`, `WT-103`, `doc16k Q4 +vm`) and `Slow QKV` (`FW 5M`, `WT-103`, `LAMBADA`), destroying 3D non-commutativity (`I2b`) exceeds BOTH matched non-commuting perturbations (`M1_swirl` and `M2_rigid_so3`, `27°–36°` step displacement) on `3/3` seeds (`both_so3` per-seed ratios: `FW 5M` `4.0–7.7×`, `WT-103` `4.3–6.2×`, `doc16k Q4` `2.6–13.0×`; on `Slow QKV` `LAMBADA`, `I2b` `+1.381±.509` vs `M1 -0.198±.672 / M2 +0.467±.292` with higher seed variance). Conversely, on `Fast Q/K` deep Python indentation (`Py ≥12-ind`, where seed 0 accounts for `78.2%` of the sum: `+0.769 / +0.075 / +0.140`), matched directional perturbations (`+0.305 / +0.306`) reproduce most of `I2b` (`+0.328`; `I2b > M1` only `1/3`), isolating directional alignment with frozen indentation axes as the dominant driver of that zero-shot shock.
