# Pre-Registration: `v1.5` Causal Attention-Dilution Isolation, Adaptive Drift Stabilization, & True 3D Non-Abelian Geometry Closure (`gauge-rope`)

- **Date Locked:** `2026-12-28` (prior to all `v1.5` CPU and H100 GPU runs)
- **Baseline Commit:** `aadf03d` (tag `v1.4`)
- **Triggering Audit:** Fifth independent research evaluation (`8.0/10` — Accept, with revisions; `Mechanistic insight 9.0/10`; `gauge_rope_v14_review.ipynb`), independently reproducing all `v1.4` measurements (`100%` local JSON parity), deriving the 1-parameter dilution law $\alpha_{\mathrm{START}}(L) = c/(c+L)$ (`0.831 pp` max error) and per-seed diffusive slopes (`0.508 / 0.498 / 0.500`), identifying a valid 1D commuting counterexample to the coordinate ratio `jk/i`, and proposing the decisive causal attention-dilution intervention and true 3D non-Abelian geometry audit to elevate the paper to `9/10`.
- **Immutability Rule:** This file is frozen upon commit before any `v1.5` experiment executes. Every pre-registered outcome (positive, partial, or negative) will be reported verbatim in `results/SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md` and the updated manuscript.

---

## 0. Mandatory `v1.4` Reporting, Attribution, & Citation Fixes (`V15-0`, `\$0`)

1. **Remove unproved `>98%` dilution attribution:** Replace the prose claim that `START` dilution *"accounts for >98% of random-word degradation beyond L=192"* with the exact 1-parameter dilution fit $\alpha_{\mathrm{START}}(L) = c/(c+L)$ (`c = 147.93`, `0.831 pp` max error across `L=48..4096`) and the direct causal `START`-mass restoration/suppression results from `V15-M1a`.
2. **Exact cross-swap protocol attribution:** Explicitly state that `cross_swap_partner` builds an `L=16`-averaged generator table and selects the lowest-error representation-compatible donor block — specifically naming every donor block and representation type (`s0: (0,0) \rho_+`, `s1: (1,1) \rho_+`, `s2: (1,2) \rho_+` compatible donor rather than primary `(0,1) \rho_-`).
3. **Coexistence of drift & readout errors on `repeat_order3` (`L=192`):** Explicitly report that at `L=192` repeated order-3 moves, live classifier (`43.52%`), internal linear probe (`77.78%`), and exact-generator classifier (`98.70%`) imply at least `185/540` examples have a correct internal probe yet wrong network prediction (and log exact paired per-example counts in `V15-M2a`), refining the three-regime narrative to emphasize coexistence of drift and readout sensitivity.
4. **Replace coordinate-ratio `jk/i` isotropy claim & report break-even transparently:** Explicitly acknowledge the reviewer's 1D commuting counterexample ($\boldsymbol{\omega}_t = a_t[1, 1.025, 1.025]^\top$ gives `jk/i = 1.025`, effective rank `1`, max commutator `4.71e-16`), replace `jk/i` isotropy claims with the true `3×3` SVD effective rank, pairwise commutator angles, and head-selective rank-1 knockout from `V15-C1`, and report the `4-Role Hybrid` stability–plasticity break-even (`< 23.4%` overwritten queries vs. `Q/K-only`; `< 55.0%` vs. `Gauge-RoPE`) and equal-wall-time RoPE `+1.36%` FineWeb perplexity edge.
5. **Expand Related Work with verified citations:** Add **GaugeAttention** (Ji, `arXiv:2506.07405`, holonomic parallel transport in curved tangent spaces) and **Tracking States or Tracking Cosets?** (Zhang & Li, `arXiv:2609.29951`, algebraic quotient/coset representations vs. final accuracy).

---

## 1. `V15-M1` — Direct Causal `START`-Mass Restoration/Suppression & Same-Network Value-Only Ablation (`\$0` CPU)

- **Models:** Deterministic 3-seed reproduction of `v1.3/v1.4` `graded_so2_so3_cay2_stab` (`Gauge-RoPE`, `83,036` params) and `graded_so3_qk_only` (`SO(3) Q/K-only`), seeds `{0, 1, 2}`, strictly calibrated on `L=16` only (`N=2,048` split `1,536` fit / `512` val, zero OOD calibration).
- **`V15-M1a` — Exact Logit-Shift `START`-Mass Manipulation:**
  - For any query $t$ with observed attention mass $a = p_{t,s^*} \in (0, 1)$ on target token $s^*$ and desired target mass $b \in (0, 1)$, add $\Delta z = \log\frac{b}{1-b} - \log\frac{a}{1-a}$ ONLY to logit $z_{t,s^*}$, setting $p'_{t,s^*} \equiv b$ while preserving every non-$s^*$ relative attention ratio $p'_{t,s} / p'_{t,s'} \equiv p_{t,s} / p_{t,s'}$ identically.
  - **Long-horizon Restoration (`L in {192, 512, 1024, 2048, 4096}`, `n = 512` at `L <= 512`, `n = 256` at `L = 1024, 2048, 4096` -> `768` total words even at `L = 4,096`!):**
    - Target $b = \bar{a}_{L=16}$ (each seed's own `L=16` calibration mean `START` mass, ~`0.90` on selected primary head, ~`0.62` / per-head `L=16` mean on both Layer-0 $SO(3)$ heads).
    - Evaluate 2×2 generator×scope grid: `{live, exact_sub_aligned}` × `{selected_head_final_t, both_so3_heads_final_t, both_so3_heads_all_t}`.
    - **Matched non-`START` control:** Boost a deterministic random non-`START` token $s^* \in \{1..t\}$ to the identical target mass $b$ on the exact same examples.
  - **Short-horizon Suppression (`L in {16, 48, 96}`, `n = 512`/seed):**
    - Suppress `START` mass on Layer-0 $SO(3)$ head(s) to $b \in \{0.44, 0.23, 0.13, 0.067, 0.036\}$ (the observed dilution curve at `L=192..4096`), testing both `selected_head_final_t` and `both_so3_heads_final_t`.
  - **Paired Outcomes:** Log exact 2×2 per-example contingency tables (`both_right`, `rescued`, `broken`, `both_wrong`), paired accuracy deltas, and paired true-label logit margin shifts.
- **`V15-M1b` — Same-Network Value-Transport-Only Ablation (`L in {16, 48, 96, 192}`, `n = 512`/seed):**
  - Inside trained `Gauge-RoPE`, hold all weights AND the exact Layer-0 attention matrix $\alpha_{t,s}$ bitwise frozen, and disable ONLY covariant Value transport ($T_{G_s^*}$ on $V$ and $T_{G_t}$ on attention output) in `{selected_head_only, both_so3_heads}`, directly isolating Value transport without changing trained weights or attention scores.
- **Pre-Registered Predictions (`M1`):**
  - **Causal Dilution Sufficiency:** Restoring `START` mass to its `L=16` level at `L = 1024, 2048, 4096` rescues `Gauge-RoPE` by **`>= +40 pp`** at `L=4,096` (and reaches `>= 90%` under `exact_sub_aligned + start_restore` at `L=4,096`!), while the matched non-`START` control yields `< 10%` accuracy (`~0 pp` rescue).
  - **Causal Suppression Mirror:** Suppressing `START` mass at `L = 16` down to `b = 0.036` collapses `Gauge-RoPE` accuracy from `100%` to `< 30%`, mirroring long-context decay.
  - **Same-Network Value Ablation:** Disabling Value transport inside `Gauge-RoPE` while holding exact $\alpha_{t,s}$ frozen collapses `L = 16..192` accuracy to `< 10%` (`3/3` seeds).

---

## 2. `V15-M2` — Constant-Generator Long-Repeat Coverage (`L=2040, 4080`) & Zero-Training `L=16`-Prototype Drift Stabilization (`\$0` CPU)

- **`V15-M2a` — Full Constant-Generator Coverage:** Evaluate ALL 3 order-3 moves (`m in {1,2,3}`, `180` cases/seed) and ALL 2 order-5 moves (`m in {4,5}`, `120` cases/seed) at `L = 2,040` and `L = 4,080` (closing the `PREREG_V14` coverage gap verbatim so every length uses the exact same `180`/`120` generator mixture), AND log exact paired `probe_right_and_clf_wrong` counts at `L=192` (`repeat_order3`).
- **`V15-M2b` — Zero-Training Adaptive Drift Stabilization (Periodic `L=16`-Prototype Geodesic Snap + `START` Restoration):**
  - Using ONLY each seed's `L=16`-calibrated 60 Karcher prototypes (ZERO exact ground truth, ZERO OOD data, ZERO retraining), snap the live Layer-0 relative holonomy $R_{t,0} = R(G_t G_0^*)$ on aligned blocks onto its nearest `L=16` Karcher prototype every **$K_{\text{snap}} = 32$ moves** (coprime to generator orders 3 and 5!).
  - Evaluate `{live, proto_snap_32, start_restore, proto_snap_32 + start_restore, exact_sub + start_restore}` across `random` (`L=192..4096`), `repeat_order3` (`L=192..4080`, all 180 cases), `repeat_order5` (`L=190..4080`, all 120 cases), and `alt_inverse_g4g5` (`L=192..4096`, all 60 cases).
- **Pre-Registered Prediction (`M2`):** `proto_snap_32 + start_restore` (100% learned `L=16` artifacts, zero ground-truth generators!) rescues BOTH `repeat_order3` (`L=4,080`) and `random` (`L=4,096`) from `< 6%` live accuracy to **`>= 85%`** across `3/3` seeds, proving that all three long-horizon bottlenecks (readout, ballistic drift, and softmax dilution) are causally isolated and mechanistically curable.

---

## 3. `V15-C1` — `124M` 4-Role Hybrid True 3D Non-Abelian Geometry, Head-Selective Knockout, & Frozen-Stream `T=64` Audit (`< \$0.50` H100)

- **Checkpoints:** Existing saved 3-seed `124M` checkpoints on Modal volume (`/cache/gauge_checkpoints/`): `split_4role_so3_hybrid_dekker_60_4` (`s0, s1, s2`) and `split_pure_so3_qk_only_dekker_60_4` (`s0, s1, s2`, for frozen `T=64` comparison).
- **Pre-Flight Parity Gate:** Assert exact `< 1e-5` baseline equivalence between the head-selective intervention wrapper (with `so3_mode="none"`) and unmodified `model(x)` on `split_4role_so3_hybrid_dekker_60_4` (passing exact `rot_na_v` and `n_na_v_heads`).
- **Part A — True 3D Non-Abelian Geometry (Disjoint `FineWeb` & `Python`, Separate Slow `QKV` Head `h=10` vs. Fast `Q/K` Head `h=11`, All 12 Layers × 15 Blocks):**
  - Uncentered `3×3` Gram SVD eigenvalues $(\lambda_1, \lambda_2, \lambda_3)$, effective rotational dimensionality $\mathrm{er}(\boldsymbol{\omega}) = \exp(H(\tilde{\lambda}))$, `rank23_energy`, `s2/s1`, `s3/s1`.
  - Pairwise consecutive-step `|sin|` angle, **quaternion commutator norm** $\|U_t U_{t-1} U_t^* U_{t-1}^* - 1\|_2$, **non-commutativity geodesic angle** $d_{SO(3)}(R_t R_{t-1}, R_{t-1} R_t)$ (degrees), and **ordered-vs-Abelianized path holonomy divergence** (degrees).
- **Part B — Causal Head-Selective Rank-1 Knockout (`I2b` norm-preserving & `I2a` direct, disjoint-fit $\mathbf{u}_1$):**
  - Evaluate `baseline`, `slow_qkv_only_I2b` (force ONLY Slow `QKV` head `h=10` to commute along $\mathbf{u}_1$), `fast_qk_only_I2b` (force ONLY Fast `Q/K` head `h=11` to commute), `both_so3_I2b`, and `slow_qkv_only_I2a` on `FW 5M`, `WT-103`, `LAMBADA`, `Py All`, `Py ≥12-ind`, and `doc16k Q4`.
- **Part C — Unconfounded Frozen-Stream & Single-Layer `T=64` 3-Operator Diagnostic on `4-Role Hybrid` and `SO(3) Q/K-only`:**
  - Same `T=64, N=256` FineWeb & Python protocol as `V14-C2`, reporting end-to-end, frozen-stream all-layer, and single-layer-at-a-time sums for both architectures.
- **Pre-Registered Two-Sided Interpretation (`C1`):**
  - Report exact effective rank, commutator angles, and slow-head vs. fast-head knockout deltas verbatim; genuine 3D non-Abelian utilization in the Slow `QKV` head requires `er > 1.80`, non-trivial commutator angles, and consistent positive $\Delta$ NLL under `slow_qkv_only_I2b` across `3/3` seeds. If the Slow `QKV` head collapses to low rank or zero knockout sensitivity, report that negative finding verbatim.
