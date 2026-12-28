# Pre-Registration: `v1.4` Causal Readout Isolation, Long-Horizon Drift, & Unified 4-Role Hybrid Closure (`gauge-rope`)

- **Date Locked:** `2026-12-28` (prior to all `v1.4` CPU and H100 GPU runs)
- **Baseline Commit:** `49d5c1e` (tag `v1.3`)
- **Triggering Audit:** Fourth independent research evaluation (`7.5/10`, Weak Accept; `gauge_rope_v13_review.ipynb`), verifying all `v1.3` logs locally and recommending five high-leverage causal, long-horizon, and unified-hybrid experiments plus five concrete reporting/errata fixes to elevate the paper to an `8–9/10` mechanistic contribution.
- **Immutability Rule:** This file is frozen upon commit before any `v1.4` experiment executes. Every pre-registered outcome (including drift failure thresholds, readout collapse, or intermediate hybrid trade-offs) will be reported verbatim in the recentered manuscript and summary dossier.

---

## 0. Manuscript Recentering & Mandatory `v1.3` Errata (`V14-0`, `$0`)

1. **Recentered Manuscript Narrative:** Build the manuscript around the central discovery that **both `Gauge-RoPE` (`QKV+Out`) and `SO(3) Q/K-only` spontaneously learn sub-degree approximate icosahedral representations of $A_5$, yet diverge completely at long horizons (`99.7%` vs. `1.3%` at `L=192`) because covariant Value transport solves the readout accessibility bottleneck (`Sharpness-vs-Readout antagonism`)**, backed by direct causal interventions (`V14-M1`, `V14-M2`), long-horizon drift characterization through `L = 4096` (`V14-M3`), unified 4-role hybrid tests (`V14-M4`, `V14-C1`), unconfounded Stage-2 commutator diagnostics (`V14-C2`), and `1.25B` GQA hardware feasibility (`Stage 4`).
2. **Five Mandatory `v1.3` Technical & Reporting Fixes:**
   - **Approximate vs. Exact Representation:** Replace "exact learned icosahedral group" phrasing with **"sub-degree approximate icosahedral representation (`0.31°` / `0.60°` mean error)"**, explicitly noting that because distinct elements of $I_{60}$ are separated by $\ge 72^\circ$, the triangle inequality guarantees `3,600/3,600` nearest-neighbor Cayley hits for any max error $\epsilon < 12^\circ$ — making the sub-degree angular residuals and long-horizon drift curves (`V14-M3`) the scientifically informative metrics.
   - **Attention-Mass Attribution & Norm Preservation:** Explicitly report both the best-block head's `START` mass (`91.0% → 44.5%` vs. `21.6% → 3.2%`) and the two-$SO(3)$-head average (`61.9% → 29.1%` vs. `18.6% → 2.5%`), and distinguish the norm-preserving property of $T_{G_t}$ from the magnitude of its attention-weighted contribution $\alpha_{t,0} T_{G_t} v_{\mathrm{START}}$, which still decays with $\alpha_{t,0}$.
   - **Table 2 Adapted `16k` Static & Dynamic YaRN Inclusion:** Report the already-logged adapted `16k` retrieval scores for `Standard RoPE` under both **Static YaRN** (fixed-horizon: `94.0%/95.8%` = `94.9%` balanced on wall-time RoPE; `95.3%/95.8%` = `95.6%` on token-matched RoPE) and **Dynamic YaRN** (streaming: `33.6%/93.0%` = `63.3%` wall-time; `35.4%/94.3%` = `64.8%` token-matched) directly in main Stage-2 Table 2 alongside `doc16k Q4` predictive loss, clearly documenting the predictive-loss vs. fixed-horizon retrieval trade-off.
   - **Formal Erratum for `PREREG_V13` Double-Swap Generators:** Document explicitly that `PREREG_V13_MECHANISTIC_CLOSURE.md` Section 3 listed double-transposition prose tuples `(0,2)(1,4)` and `(0,4)(1,3)` (whose closure is a 10-element subgroup), whereas the executed code in `gauge_rope/tasks.py#L70-L84`—already committed at `e00acf1` prior to all `v1.3` results—used `(0,2)(1,3)` and `(0,4)(1,2)`, which correctly generate all 60 elements of $A_5$.
   - **Appendix E Hyperparameter Correction & Premature "Law" Framing:** Correct Appendix E Stage-1 hyperparameters to match `analyze_v13_a5_icosahedral_autopsy.py` and `run_falsification.py` verbatim (`batch 64`, `lr_max = 3.5e-3` cosine for `d_model <= 64`, `wd = 0.01`), and frame the 4-role partition as a **"role-specialization hypothesis"** tested directly by `V14-M4` and `V14-C1`.

---

## 1. `V14-M1` — Zero-Leakage Pre-Attention Accumulated-State Decoding (`L = 16..4096`, `$0` CPU)

- **Models:** Deterministic 3-seed reproduction of `v1.3` `graded_so2_so3_cay2_stab` (`Gauge-RoPE`, `83,036` params) and `graded_so3_qk_only` (`SO(3) Q/K-only`, `83,036` params), `steps = 2,500`, `batch = 64`, `lr_max = 3.5e-3`, seeds `{0, 1, 2}` (verifying exact match to `v1.3` `L16/L48/L96/L192` accuracies).
- **Zero-Leakage Short-Prefix Calibration (`L = 16` only, `N = 2,048` split into `1,536` fit + `512` val, RNG `11111`):**
  - Extract live Layer-0 pre-attention relative holonomy $G_{L,0} = G_L G_0^* \in SU(2)$ (converted to $R_{L0}^{(h,b)}(L) \in SO(3)$ across all 8 Layer-0 blocks `h in {0,1}, b in {0..3}`).
  - Select the primary block `(h*, b*)` strictly on `L = 16` held-out validation nearest-Karcher-prototype accuracy (tie-break by min `L = 16` mean angular error). Zero OOD data is touched.
  - Fit and **freeze** three short-prefix (`L = 16`) pre-attention decoders:
    1. `preattn_proto`: nearest `L=16` Karcher prototype in $SO(3)$ on `(h*, b*)`.
    2. `preattn_linear_primary`: frozen `nn.Linear(9, 60)` trained strictly on `L=16` `R_fit[:, h*, b*]`.
    3. `preattn_linear_all8`: frozen `nn.Linear(72, 60)` trained strictly on all 8 Layer-0 blocks at `L=16`.
- **Evaluation:** Compare live end-to-end classifier accuracy vs. `preattn_proto`, `preattn_linear_primary`, `preattn_linear_all8`, and mean/95th-percentile angular error to aligned exact $I_{60}$ across `L in {16, 48, 96, 192, 512, 1024, 2048, 4096}`.
- **Pre-Registered Prediction (`M1`):** On `SO(3) Q/K-only`, at `L = 48, 96, 192` where its live classifier collapses (`22% → 2% → 1%`), its `L=16`-calibrated pre-attention state decoders (`preattn_proto` and `preattn_linear_primary`) remain **$\ge 95\%$ accurate** on `3/3` seeds, proving the internal group state is intact when downstream readout fails.

---

## 2. `V14-M2` — 2×3 Causal Generator-Substitution & Cross-Swap Matrix (`L = 16..4096`, `$0` CPU)

- **Protocol:** Hold `START_TOK` frame (`t = 0`) and **100% of downstream attention, Layer-1, MLP, and classifier weights frozen**, and intervene exclusively on Layer-0 step quaternions `u_na[:, h, 1:, b, :]` (`t >= 1`):
  1. `live`: model's own learned step rotations.
  2. `exact_sub_primary`: replace ONLY `(h*, b*)` with `L=16`-calibrated exact aligned $I_{60}$ generators (`0.000°` drift).
  3. `exact_sub_aligned`: replace ALL `L=16`-calibrated aligned Layer-0 blocks (`mean_gen_err < 5°` on `L=16`) with exact aligned $I_{60}$ generators (`0.000°` drift).
  4. `cross_swap_partner`: conjugate the partner model's **own imperfect learned primary-block rotations** via exact orthogonal similarity transform $P = Q_{\text{host}}^\top Q_{\text{donor}} \in O(3)$ (preserving every angle and relation residual to `< 1e-10`) into the host's aligned blocks (`Gauge-RoPE` driven by `Q/K-only`'s learned rotations, and `Q/K-only` driven by `Gauge-RoPE`'s learned rotations).
- **Pre-Registered Predictions (`M2`):**
  - **Readout-Collapse Sufficiency:** `SO(3) Q/K-only + exact_sub_aligned` (`0.000°` drift) STILL collapses (`L96 < 0.10`, `L192 < 0.05`) on `3/3` seeds.
  - **Representation Sufficiency (Cross-Swap):** `Gauge-RoPE + cross_swap_partner` (running on `Q/K-only`'s own `0.60°`-error learned rotations!) achieves **`L192 > 0.90`** on `3/3` seeds, establishing a clean double dissociation proving readout—not learned representation quality—separates the two architectures.
  - **Long-Horizon Drift vs. Dilution Attribution:** Comparing `Gauge-RoPE (live)` vs. `Gauge-RoPE (exact_sub_aligned)` through `L = 4096` quantitatively separates angular-drift failure from `START`-attention dilution.

---

## 3. `V14-M3` — Structured Long-Horizon Adversarial Drift Stress Tests Through `L = 4096` (`$0` CPU)

- **Protocol:** Evaluate BOTH `Gauge-RoPE` and `SO(3) Q/K-only` under BOTH `live` and `exact_sub_aligned` across lengths up to `L = 4096` (`4080` for multiples of 3/5/10), measuring pre-attention state accuracy, mean/p95 angular error, full-network classifier accuracy, `START` mass, and logit margin on:
  1. **Random $A_5$ words** (`L in {16, 48, 96, 192, 512, 1024, 2048, 4096}`).
  2. **Repeated order-3 generator words** `h · g_m^K` (`m in {1, 2, 3}`, `K in {18, 48, 96, 192, 510, 1020, 2040, 4080}`, across all 60 distinct prefixes `h in A_5` so true product is `h`, preventing constant-identity shortcuts) **PLUS** pure `g_3^{192}` & `g_3^{4080}` directly testing the reviewer's `72.13°` seed-1 calculation live.
  3. **Repeated order-5 generator words** `h · g_m^K` (`m in {4, 5}`, `K in {15, 50, 95, 190, 510, 1020, 2040, 4080}`, all 60 prefixes `h`).
  4. **Alternating inverse pairs** `h · (g_4 g_5)^{K/2}` (`K in {16, 48, 96, 192, 512, 1024, 2048, 4096}`, all 60 prefixes `h`).
  5. **Periodic non-commuting pairs** `h · (g_3 g_1)^{K/2}` ($\mathrm{ord}(g_1 g_3) = 5$, `K in {20, 50, 100, 190, 510, 1020, 2040, 4080}`, all 60 prefixes `h`).
- **Pre-Registered Reporting Rule (`M3`):** Report exact live vs. exact-substituted drift and accuracy curves across all 5 distributions verbatim, honestly identifying where coherent generator repetition causes catastrophic angular drift (`> 36°` Voronoi crossing) versus where random words and alternating inverses remain bounded.

---

## 4. `V14-M4` — Omitted Preregistered Joint Benchmarks (`PaTH`, `DeltaProduct(2)`) + Stage-1 Unified 4-Role Hybrid (`$0` CPU)

- **New Stage-1 Arm (`graded_4role_hybrid`, `83,030` params on `a5_compose`, `86,614` on `a5_mqar_joint`, byte-identical param count to `graded_124m_pure_na`):**
  - `h=0`: Role 1 — Vault (pure NoPE, $\Phi=0, \lambda=0$)
  - `h=1`: Role 2 — Abelian $SO(2)$ (semantic clock, hard-zero $\varepsilon=0$)
  - `h=2`: Role 3 — Non-Abelian $SO(3)$ `QKV+Out` (slow capped damping $\lambda \le 0.002$, covariant Value transport)
  - `h=3`: Role 4 — Non-Abelian $SO(3)$ `Q/K-only` (fast damping, unrotated $V$/Out)
- **Runs (`d=64, L=2, H=4, batch=64, lr_max=3.5e-3`, seeds `{0, 1, 2}`, `n_eval=1,024`):**
  1. **`a5_mqar_joint` (`6,000` steps):** `path_attn_qk`, `deltaproduct2_nope_layer_hybrid`, `deltaproduct2_nope_head_hybrid` (closing the `PREREG_V13` omission!), AND `graded_4role_hybrid` vs. existing `graded_124m_pure_na` (`1V+1Ab+2QKV`), `graded_so2_so3_cay2_stab` (`2Ab+2QKV`), and `graded_so3_qk_only` (`2Ab+2QK`).
  2. **`a5_compose` (`2,500` steps):** `graded_4role_hybrid` (verifying whether a single covariant `QKV` head inside the 4-role hybrid sustains `L192` $A_5$ extrapolation alongside a `Q/K-only` head).

---

## 5. `V14-C1` — Stage-2 `124M` Unified 4-Role Hybrid (`split_4role_so3_hybrid_dekker_60_4`, 3 seeds, `~\$5.50` H100)

- **Architecture (`123,510,802` params, `d_ff = 3040`, byte-identical to `split_pure_so3` & `split_pure_so3_qk_only`):**
  - `2 Vault` (`h=0,1`, NoPE + Dekker `5e-4`) + `8 Abelian SO(2)` (`h=2..9`) + **`1 Slow SO(3) QKV+Out`** (`h=10`, hard-zero `eps=0`, capped slow damping `<= 0.002`, covariant Value transport) + **`1 Fast SO(3) Q/K-only`** (`h=11`, floor `0.65`, fast damping `0.025`, unrotated $V$/Out).
- **Pre-Flight Gate:** GPU `fp32` Triton forward + backward (`axis_proj`, `qkv_compact`) + KV-cache parity `< 1e-4` vs. exact PyTorch CPU reference prior to launching 3-seed training.
- **Protocol:** Exact Stage-2 `85%` FineWeb-Edu + `15%` Python, `7,630` steps (`500.04M` tok), seeds `{0, 1, 2}`, full Stage-2 audit + 0-step unadapted `4k`/`16k` retrieval.
- **Pre-Registered Two-Sided Interpretation Rules (`C1`):**
  - **Outcome `V14-C1A` (4-role hypothesis validated at `124M`):** `split_4role_so3_hybrid` matches `Gauge-RoPE` / `SO(3) Q/K-only` on `FW 5M` (`±0.006` nats) and `Py >=12-ind` (`±0.015` nats) while lifting `16k` untouched recall clearly above full `Gauge-RoPE` (`> 0.70` raw / `> 0.84` `+vm`) and maintaining active non-Abelian rotation in the slow `QKV` head.
  - **Outcome `V14-C1B` (Intermediate / Single-Head Trade-Off):** Lands intermediate between `Gauge-RoPE` and `SO(3) Q/K-only` on untouched recall, or reproduces `Gauge-RoPE`'s untouched recall penalty (showing that even a single slow `QKV` head induces the retrieval trade-off).
  - **Outcome `V14-C1C` (Other):** Report exact 3-seed numbers verbatim without spin.

---

## 6. `V14-C2` — Unconfounded Frozen-Stream & Single-Layer Stage-2 `T=64` 3-Operator Diagnostic (`<\$0.50` H100)

- **Protocol:** On the 3 saved `124M` `split_pure_so3_dekker_60_4` checkpoints (`256` FineWeb & `256` Python sequences at `T = 64`, RNG `202612`), evaluate and report all three regimes side-by-side:
  1. **End-to-end (`v1.3`):** Recomputes clocks & `omega_na` at every layer from upstream activations.
  2. **Frozen-stream all-layer:** Captures exact `(g_clk_full, g_na_spin, omega_na)` at all 12 layers during the clean `ordered` forward pass and replays those exact frozen streams under `pairwise_additive` and `geope_additive` (eliminating cross-layer stream divergence).
  3. **Frozen-stream single-layer (`l = 0..11`):** Perturbs ONLY layer `l` while keeping all other 11 layers strictly `ordered` and layer `l`'s input activations AND rotation streams 100% identical; reports every layer `l = 0..11` and the sum across layers.
- **Interpretive Qualification:** Explicitly note that `pairwise_additive` drops within-interval commutators **and** violates interval cocycle composition $G_{t,s}G_{s,r}=G_{t,r}$, so within-interval deltas measure the joint effect of non-commutativity + transport consistency rather than an isolated independent causal share.
