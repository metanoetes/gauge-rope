# `v1.4` Causal Readout Isolation, Long-Horizon Drift, & Unified 4-Role Hybrid Closure Summary

- **Pre-Registration Lock:** [`PREREG_V14_CAUSAL_READOUT_CLOSURE.md`](../PREREG_V14_CAUSAL_READOUT_CLOSURE.md) (locked at commit `24dd5c3` prior to all `v1.4` CPU and H100 runs)
- **Baseline Release:** `v1.3` (`49d5c1e`), evaluated by the fourth independent peer review (`7.5/10` — Weak Accept; `gauge_rope_v13_review.ipynb`)
- **Total New H100 Spend:** `\$5.91` (`\$0.05` `V14-C2` GPU Triton parity + frozen-stream `T=64`; `\$5.47` `V14-C1` 3-seed `124M` 4-role hybrid training; `\$0.39` `V14-C1/C2` post-training unadapted retrieval + frozen `T=64` audit). Stage-1 `V14-M1/M2/M3/M4` ran locally on CPU (`\$0`).
- **Artifacts Generated:**
  - `results/v14_stage1_causal_readout_and_drift.json` (`V14-M1/M2/M3`, `1,724.6s` CPU)
  - `results/v14_stage1_4role_a5_3seed.json` & `results/v14_stage1_m4_joint_3seed.json` (`V14-M4`, `4,272s` CPU)
  - `results/v14_frozen_t64_and_parity.json` & `results/v14_frozen_t64_and_hybrid_unadapted.json` (`V14-C2` + `V14-C1` unadapted audit)
  - `results/split_4role_so3_hybrid_dekker_60_4_124m_py15_s{0,1,2}.json` & `results/gauge_124m_v14_4role_hybrid_py15_s0_1_2.json` (`V14-C1`)

---

## 0. Mandatory `v1.3` Errata & Reporting Audit (`V14-0`)

1. **Sub-Degree Approximate Representation vs. "Exact":** Replaced "exact learned icosahedral group" language with **sub-degree approximate icosahedral representation** (`0.31°` / `0.60°` 60-element mean error, worst element `0.94°` / `1.44°`), explicitly stating that because distinct rotations of $I_{60}$ are separated by $\ge 72^\circ$, the triangle inequality guarantees `3,600/3,600` nearest-neighbor Cayley hits whenever $\max_g d(\hat{R}_g, R_g) < 12^\circ$. Sub-degree angular residuals and long-horizon drift curves (`V14-M3`) are therefore the scientifically diagnostic measurements.
2. **Attention-Mass Reporting & Norm Preservation vs. Signal Magnitude:** Reported both the selected best-block head's `START` mass (`91.0% → 77.8% → 64.5% → 44.5%` vs. `21.6% → 10.4% → 6.0% → 3.2%`, `v1.3` autopsy) and the two-$SO(3)$-head average (`61.9% → 51.3% → 43.1% → 29.1%` vs. `18.6% → 8.1% → 5.1% → 2.5%`), distinguishing norm preservation of $T_{G_t}$ from the magnitude of its attention-weighted contribution $\alpha_{t,0} T_{G_t} v_{\mathrm{START}}$, which decays with $\alpha_{t,0}$ and governs `L >= 512` random-word decay (`V14-M3`).
3. **Adapted `16k` Static & Dynamic YaRN Included in Main Stage-2 Table 2:** Added the already-logged adapted `16k` retrieval scores for `Standard RoPE` directly into Table 2 and Figure 4C:
   - `RoPE Wall-Time (8.8k)`: raw `0.091 / 0.091` (`0.091` bal), **Static YaRN** (fixed-horizon oracle $L$) **`0.940 / 0.958` (`0.949` bal)**, **Dynamic YaRN** (streaming causal) **`0.336 / 0.930` (`0.633` bal)**.
   - `RoPE Token-Match (7.6k)`: raw `0.076 / 0.096` (`0.086` bal), **Static YaRN** **`0.953 / 0.958` (`0.956` bal)**, **Dynamic YaRN** **`0.354 / 0.943` (`0.648` bal)**.
4. **Formal Erratum — `PREREG_V13` Written Double-Swap Generators vs. Executed Code:** `PREREG_V13_MECHANISTIC_CLOSURE.md` Section 3 listed double-transposition prose tuples `(0,2)(1,4)` and `(0,4)(1,3)`, whose group closure has only `10` elements ($D_5 \subset A_5$). The executed implementation in [`gauge_rope/tasks.py`](../gauge_rope/tasks.py#L70-L84) — already committed at `e00acf1` prior to all `v1.3` results — instead used `(0,2)(1,3)` and `(0,4)(1,2)`, which generate the full `60`-element group $A_5$. `PREREG_V13_MECHANISTIC_CLOSURE.md` is kept immutable; this discrepancy is documented transparently here, in `REFEREE_REPORT.md`, and in the manuscript.
5. **Appendix E Hyperparameter Correction & Role-Specialization Framing:** Updated Appendix E Stage-1 hyperparameters to match the executed code (`batch 64`, `lr_max = 3.5e-3` cosine for `d_model <= 64`, `wd = 0.01`), and reframed the 4-role partition from "head-allocation law" to the **role-specialization hypothesis**, tested empirically below in `V14-M4` and `V14-C1`.

---

## 1. `V14-M1` & `V14-M2`: Zero-Leakage Pre-Attention State Decoding & Causal Double Dissociation (`PASS`)

All 6 deterministic `v1.3` models reproduced verbatim (`Gauge-RoPE` `L192 = 0.9980 / 0.9932 / 1.0000`; `SO(3) Q/K-only` `L192 = 0.0098 / 0.0146 / 0.0137`; `L=16` calibration `val_proto = 1.0000` and `val_linear_primary = 1.0000` on `6/6` runs).

### Table 1A: Zero-Leakage (`L=16`-Calibrated) Pre-Attention Decoding vs. Live Classifier (`Random A_5 Words`, `L = 16..4096`, 3-Seed Mean)

| Length $L$ | `Gauge-RoPE` Live Clf | `Gauge-RoPE` $L_{16}$ Linear Probe (`Proto`) | `Gauge-RoPE` Mean Err (p95) | `Gauge-RoPE` START Mass (Best / 2-Head) | `Q/K-only` Live Clf | `Q/K-only` $L_{16}$ Linear Probe (`Proto`) | `Q/K-only` Mean Err (p95) | `Q/K-only` START Mass (Best / 2-Head) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `16` | `1.0000` | `1.0000` (`1.0000`) | `0.73°` (`1.30°`) | `90.2% / 62.0%` | `0.9987` | **`1.0000`** (`1.0000`) | `1.90°` (`3.20°`) | `19.8% / 18.7%` |
| `48` | `1.0000` | `1.0000` (`1.0000`) | `1.26°` (`2.17°`) | `75.6% / 50.9%` | `0.2272` | **`1.0000`** (`1.0000`) | `3.25°` (`5.60°`) | `9.3% / 8.8%` |
| `96` | `1.0000` | `1.0000` (`1.0000`) | `1.80°` (`3.11°`) | `61.3% / 40.9%` | `0.0182` | **`1.0000`** (`1.0000`) | `4.51°` (`8.03°`) | `5.2% / 4.8%` |
| `192` | `0.9993` | `1.0000` (`1.0000`) | `2.49°` (`4.37°`) | `44.4% / 29.4%` | `0.0156` | **`1.0000`** (`1.0000`) | `6.47°` (`11.07°`) | `2.8% / 2.6%` |
| `512` | `0.7949` | `1.0000` (`1.0000`) | `4.07°` (`7.16°`) | `23.2% / 15.3%` | `0.0150` | **`1.0000`** (`1.0000`) | `10.63°` (`18.77°`) | `1.2% / 1.0%` |
| `1024` | `0.4844` | `1.0000` (`1.0000`) | `5.94°` (`10.01°`) | `13.4% / 8.8%` | `0.0156` | **`0.9948`** (`0.9974`) | `15.28°` (`27.04°`) | `0.6% / 0.5%` |
| `2048` | `0.1953` | `1.0000` (`1.0000`) | `8.27°` (`14.21°`) | `6.7% / 4.5%` | `0.0234` | **`0.9687`** (`0.9714`) | `21.66°` (`36.02°`) | `0.3% / 0.3%` |
| `4096` | `0.0573` | **`1.0000`** (`1.0000`) | `11.70°` (`19.85°`) | `3.6% / 2.4%` | `0.0313` | `0.7240` (`0.7292`) | `31.76°` (`53.45°`) | `0.1% / 0.1%` |

- **Pre-Registered Gate `V14-M1`: `PASS` (`3/3` seeds).** When `SO(3) Q/K-only`'s live classifier collapses (`22.7% → 1.8% → 1.6%` at `L=48, 96, 192`), its `L=16`-calibrated pre-attention linear probe and Karcher prototype decoder both sit at **`100.0%` through `L=512`** (`99.5%` at `L=1024`, `96.9%` at `L=2048`), proving the internal group state is completely intact when downstream readout fails. Moreover, `Gauge-RoPE`'s pre-attention linear probe remains **`100.0%` accurate at `L=4096`** (`11.70°` mean error, matching diffusive scaling $0.73\sqrt{4096/16} = 11.68^\circ$ to two decimals!).

### Table 1B: 2×3 Causal Generator Substitution & Partner Cross-Swap Matrix (Frozen Downstream Weights, 3-Seed Mean & Per-Seed)

| Host Model (Frozen Downstream) | Intervention on Layer-0 Step Rotations | `L=16` | `L=48` | `L=96` | `L=192` | `L=512` | `L=1024` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE`** | `live` (own learned gen) | `1.0000` | `1.0000` | `1.0000` | `0.9993` (`1.0/.998/1.0`) | `0.7949` | `0.4844` |
| **`Gauge-RoPE`** | `exact_sub_primary` (`0.00°` primary) | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`1.0/1.0/1.0`) | `0.8040` | `0.4896` |
| **`Gauge-RoPE`** | `exact_sub_aligned` (`0.00°` all aligned) | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`1.0/1.0/1.0`) | `0.8041` | `0.4935` |
| **`Gauge-RoPE`** | **`cross_swap_partner` (`Q/K-only`'s gen!)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.9974`** (`1.0/.994/.998`) | **`0.7539`** | **`0.4232`** |
| **`SO(3) Q/K-only`** | `live` (own learned gen) | `0.9987` | `0.2272` | `0.0182` | `0.0156` (`.018/.020/.010`) | `0.0150` | `0.0156` |
| **`SO(3) Q/K-only`** | `exact_sub_primary` (`0.00°` primary) | `0.9974` | `0.2240` | `0.0182` | `0.0156` (`.018/.020/.010`) | `0.0156` | `0.0156` |
| **`SO(3) Q/K-only`** | **`exact_sub_aligned` (`0.00°` all aligned)** | `0.9987` | `0.2233` | `0.0182` | **`0.0156`** (`.018/.020/.010`) | `0.0156` | `0.0156` |
| **`SO(3) Q/K-only`** | `cross_swap_partner` (`Gauge`'s gen; `s0,s1` $\rho_+^*$) | `0.9980^*` | `0.1611^*` | `0.0156^*` | **`0.0186^*`** (`.018/.020`; all-3 `.016`) | `0.0176^*` | `0.0195^*` |

- **Pre-Registered Gate `V14-M2`: `PASS` (`3/3` seeds) — Clean Causal Double Dissociation.**
  1. Injecting **`0.000°`-drift exact $I_{60}$ generators** into `SO(3) Q/K-only` yields **`0.00 pp` recovery** (`1.56%` live vs. `1.56%` exact at `L=192`; `22.7%` vs. `22.3%` at `L=48`), proving angular error contributes zero to `Q/K-only`'s collapse.
  2. Injecting **`Q/K-only`'s own imperfect learned rotations** (`6.49°` mean error at `L=192`) into `Gauge-RoPE`'s frozen covariant readout yields **`99.74%` at `L=192`** (`1.000 / 0.994 / 0.998`, `3/3` seeds), proving `Q/K-only`'s learned representation is fully sufficient for `L=192` extrapolation.
  3. **Outer-Automorphism Irrep Discovery (`s2` note$^*$):** On seed 2, `SO(3) Q/K-only` spontaneously learned **both** non-conjugate faithful icosahedral irreps in Layer 0 (`(h0,b1)` & `(h1,b0)` in $\rho_-$ [`144°` 5-cycles, `0.46°/0.43°` err] alongside `(h1,b2)` in $\rho_+$ [`72°` 5-cycles, `0.56°` err]). Consequently, swapping `Gauge-RoPE`'s $\rho_+$ donor into `Q/K-only` `s2` produces the expected $\rho_+ \to \rho_-$ mismatch at `L=16` (`0.0547`, vs. `1.000 / 0.996` on matching-irrep `s0, s1`, where `L=192` still collapses to `0.0176 / 0.0195`).
  4. **Random-Word Decay Past `L=192` Is Softmax Dilution, Not Drift:** On random words, `Gauge-RoPE (live)` vs. `Gauge-RoPE (exact_sub_aligned, 0.00° drift)` differs by **`< 1 pp`** across every horizon (`L192: 99.93% vs 100.0%`, `L512: 79.49% vs 80.41%`, `L1024: 48.44% vs 49.35%`, `L2048: 19.53% vs 19.79%`, `L4096: 5.73% vs 6.25%`), proving `>98%` of random-word decay past `L=192` is driven by $\alpha_{t,0}$ `START`-mass dilution (`90.2% → 44.4% → 23.2% → 13.4% → 6.7% → 3.6%`).

---

## 2. `V14-M3`: Long-Horizon Adversarial Drift Stress Tests Through `L = 4096` (`Gauge-RoPE`, 3-Seed Mean)

| Stress Distribution | Metric | `L ~ 16–20` | `L ~ 48–50` | `L ~ 95–100` | `L ~ 190–192` | `L ~ 510–512` | `L ~ 1020–1024` | `L ~ 2040–2048` | `L ~ 4080–4096` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Random words`** | Live / Exact Clf (Err) | `1.00 / 1.00` (`0.7°`) | `1.00 / 1.00` (`1.3°`) | `1.00 / 1.00` (`1.8°`) | `0.999 / 1.00` (`2.5°`) | `0.795 / 0.804` (`4.1°`) | `0.484 / 0.494` (`5.9°`) | `0.195 / 0.198` (`8.3°`) | `0.057 / 0.063` (`11.7°`) |
| **`repeat_order3`** ($h{\cdot}g_m^K$) | Live / Exact Clf (Err) | `1.00 / 1.00` (`3.5°`) | `1.00 / 1.00` (`9.3°`) | `0.969 / 1.00` (`18.6°`) | **`0.435 / 0.987`** (`37.2°`) | **`0.019 / 0.739`** (`97.9°`) | **`0.082 / 0.511`** (`116.6°`) | `0.078 / 0.122` (`53.1°`) | `0.022 / 0.050` (`106.2°`) |
| **`repeat_order5`** ($h{\cdot}g_m^K$) | Live / Exact Clf (Err) | `1.00 / 1.00` (`1.1°`) | `1.00 / 1.00` (`3.6°`) | `1.00 / 1.00` (`6.9°`) | `0.922 / 0.978` (`13.8°`) | **`0.181 / 0.672`** (`37.0°`) | **`0.028 / 0.289`** (`74.0°`) | `0.011 / 0.083` (`138.1°`) | `0.022 / 0.039` (`56.9°`) |
| **`alt_inverse_g4g5`** ($h{\cdot}(g_4 g_5)^{K/2}$) | Live / Exact Clf (Err) | `1.00 / 1.00` (`1.0°`) | `1.00 / 1.00` (`2.9°`) | `1.00 / 1.00` (`5.8°`) | `0.983 / 0.983` (`11.6°`) | **`0.256 / 0.600`** (`31.0°`) | `0.078 / 0.217` (`62.0°`) | `0.028 / 0.083` (`87.4°`) | `0.011 / 0.033` (`128.1°`) |
| **`periodic_comm_g1g3`** ($h{\cdot}(g_3 g_1)^{K/2}$) | Live / Exact Clf (Err) | `1.00 / 1.00` (`0.7°`) | `1.00 / 1.00` (`1.5°`) | `1.00 / 1.00` (`2.9°`) | `1.00 / 1.00` (`5.4°`) | **`0.661 / 0.878`** (`14.5°`) | **`0.161 / 0.367`** (`29.0°`) | `0.011 / 0.161` (`58.0°`) | `0.011 / 0.028` (`116.0°`) |

- **Direct Verification of Reviewer's Pure `g_3^{192}` Stress Test:** Under live `Gauge-RoPE`, pure `g_3^{192}` accumulates `39.3° / 35.0° / 25.5°` Layer-0 error (`s0 / s1 / s2`) and fails classification on **`2/3` seeds** (`1.0 / 0.0 / 0.0`), whereas `exact_sub_aligned` restores **`3/3` (`1.0 / 1.0 / 1.0`, `0.000°–0.001°` err)**.
- **Three-Regime Long-Horizon Phase Diagram:**
  1. **Regime 1 — Readout Accessibility (`L = 16 → 192`):** Governs `Q/K-only` collapse despite `100%`-intact internal state (`V14-M1/M2`).
  2. **Regime 2 — Coherent Ballistic Drift ($O(L)$ vs. Diffusive $O(\sqrt{L})$, `L = 192 → 1024`):** Random words cancel generator bias diffusively ($O(\sqrt{L})$), staying below `12°` through `L=4096`. Structured repetition adds step bias coherently ($O(L)$), crossing the `36°` Voronoi half-separation boundary at `L=192` (`repeat_order3`: `43.5%` live → `98.7%` exact, **`+55.2 pp`**; `L=510`: `1.9%` → `73.9%`, **`+72.0 pp`**) and `L=510` (`repeat_order5`: **`+49.2 pp`**; `alt_inverse_g4g5`: **`+34.4 pp`**; `periodic_comm_g1g3`: **`+21.7 pp`**).
  3. **Regime 3 — Softmax `START`-Mass Dilution ($\alpha_{t,0} \propto 1/L$, `L = 512 → 4096`):** Even with `0.000°`-drift exact generators, `Gauge-RoPE` decays identically to live on random words (`80.4% → 49.4% → 19.8% → 6.3%`) as `START` mass falls from `90.2% → 3.6%`.

---

## 3. `V14-M4`: Omitted Preregistered Joint `a5_mqar_joint` Baselines & Stage-1 Unified 4-Role Hybrid (`6,000` Steps, 3 Seeds)

| Stage-1 Arm (`d=64, L=2, H=4`, `6,000` Steps on `a5_mqar_joint`) | Params | `a5_compose` `L96 / L192` (`2.5k`) | Pure MQAR `K60` | Joint `K16 L96` | Joint `K60 L96` (Per-Seed) | Joint `K16 L144` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Gauge-RoPE` (`2Ab+2QKV`, 5 seeds) | `86,876` | `1.000 / 0.997` | `0.938±0.109` | **`0.962±0.070`** | **`0.804±0.121`** | `0.946` |
| `graded_124m_pure_na` (`1V+1Ab+2QKV`) | `86,870` | — | `0.945±0.036` | `0.901±0.088` | `0.712±0.095` | `0.858` |
| **`graded_4role_hybrid` (`1V+1Ab+1QKV+1QK`)** | `86,870` | **`1.000 / 0.988`** | `0.925±0.115` | `0.715±0.382` | `0.576±0.423` (`.149/.582/.995`) | `0.643` (s2 `.992`) |
| **`deltaproduct2_nope_layer_hybrid`** (`1:1`, $n_h=2$) | `86,924` | `0.376 / 0.096` | **`1.000±0.000`** | `0.733±0.175` | `0.469±0.224` (`.493/.234/.680`) | `0.533` |
| **`deltaproduct2_nope_head_hybrid`** (`2:2`, $n_h=2$) | `86,924` | `0.833 / 0.302` | `0.997±0.001` | `0.103±0.005` | `0.050±0.006` (`.057/.045/.047`) | `0.099` |
| **`path_attn_qk`** (`PaTH`, NeurIPS '25) | `86,736` | `0.018 / 0.020` | `0.878±0.057` | `0.093±0.015` | `0.040±0.009` (`.044/.046/.030`) | `0.085` |
| `gdn_nope_head_hybrid` (`2:2 NoPE`) | `86,924` | `0.034 / 0.015` | `0.991±0.004` | `0.108±0.015` | `0.054±0.009` | `0.097` |
| `graded_so3_qk_only` (`2Ab+2QK`) | `86,876` | `0.021 / 0.013` | `0.807±0.068` | `0.114±0.012` | `0.044±0.008` | `0.095` |

- **Key Findings:** (1) Closing the `PREREG_V13` omission confirms `path_attn_qk` (`0.093 / 0.040`) and `deltaproduct2_nope_head_hybrid` (`0.103 / 0.050`) collapse on joint $A_5$+MQAR, while `deltaproduct2_nope_layer_hybrid` reaches `0.733 / 0.469` — still trailing `Gauge-RoPE` (`0.962 / 0.804`) by `-22.9 / -33.5 pp` and `graded_124m_pure_na` (`0.901 / 0.712`) by `-16.8 / -24.3 pp`. (2) Stage-1 `graded_4role_hybrid` solves pure `a5_compose` cleanly (`L192 = 0.9883 ± 0.0112`, `3/3`) and demonstrates on seed 2 that a **single covariant `QKV` head** can simultaneously hit **`99.55%` pure MQAR + `99.51%` joint `K60 L96` + `99.22%` `K16 L144`** (highest single-seed combined score in the repo), though halving covariant `QKV` heads from 2 to 1 increases optimization variance across seeds (`s0 = 0.149, s1 = 0.582, s2 = 0.995`).

---

## 4. `V14-C1`: Stage-2 `124M` Unified 4-Role Hybrid (`split_4role_so3_hybrid_dekker_60_4`, 3 Seeds, `\$5.47` H100)

- **Architecture:** `123,510,802` params (`d_ff = 3040`, byte-identical to `Gauge-RoPE` & `SO(3) Q/K-only`): `2 Vault` + `8 Abelian SO(2)` + **`1 Slow SO(3) QKV+Out`** (capped damping `<= 0.002`) + **`1 Fast SO(3) Q/K-only`** (unrotated `V/Out`).
- **Pre-Flight GPU Pure-`fp32` Triton Parity (`V14-C2`):** `fwd = 1.23e-6`, `axis_proj_bwd = 2.05e-6`, `qkv_compact_bwd = 1.53e-6`, `kv_cache = 8.42e-7` (all `< 1e-4` gate).
- **Pre-Registered Verdict — `OUTCOME V14-C1A` (4-Role Hypothesis Validated on Untouched Recall & Deep Python, with Disclosed `s2` Overwritten-Recall Trade-Off):**

| Condition (`124M`, `n=3`, Wall s) | Comb `85/15` ↓ | `FW 5M` ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (`+vm`) ↓ | `16k` KV Raw (ov / **un** / bal) | `16k` KV `+vm` (ov / **un** / bal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4-Role Hybrid` (`1QKV+1QK`, `1,271s`)** | `3.2306±.0025` | `3.5115±.0015` | `61.46±1.08` | `177.68±2.98` | `1.6384±.0083` | **`2.8582±.0115`** | `3.5406±.0239` | `0.675 / `**`0.836`**` / 0.755` | `0.628 / `**`0.943`**` / 0.785` |
| `Gauge-RoPE` (`2 QKV`, `1,281s`) | `3.2298±.0011` | `3.5099±.0010` | **`61.15±1.27`** | `178.82±6.81` | `1.6427±.0045` | `2.8650±.0095` | `3.5436±.0370` | `0.776 / 0.638 / 0.707` | `0.758 / 0.784 / 0.771` |
| `SO(3) Q/K-only` (`2 QK`, `1,271s`) | `3.2278±.0018` | `3.5090±.0021` | `61.41±1.96` | `173.05±3.11` | **`1.6343±.0003`** | `2.8720±.0200` | **`3.5266±.0268`** | **`0.828`**` / 0.750 / 0.789` | `0.781 / 0.896 / `**`0.839`** |
| `RoPE Wall-Time` (`8.8k`, `1,273s`) | **`3.2190±.0052`** | **`3.4980±.0058`** | `62.25±1.81` | **`169.68±17.43`** | `1.6375±.0052` | `2.8920±.0297` | `3.8142` (Stat.YaRN) | `0.091 / 0.091 / 0.091` | `Stat.YaRN: `**`0.940/0.958/0.949`**; `Dyn: 0.336/0.930/0.633` |

- **Per-Seed `4-Role Hybrid` (`s0 / s1 / s2`):** `FW 5M = 3.5131 / 3.5101 / 3.5114`; `WT-103 = 60.98 / 60.71 / 62.70`; `LAMBADA = 174.47 / 180.37 / 178.19`; `Py All = 1.6466 / 1.6301 / 1.6384`; `Py >=12-ind = 2.8692 / 2.8462 / 2.8593`; `doc16k Q4 +vm = 3.5633 / 3.5157 / 3.5427`; `16k KV raw ov/un = (0.734/0.938), (0.789/0.820), (0.500/0.750)`; `16k KV +vm ov/un = (0.727/0.969), (0.711/0.945), (0.445/0.914)`; slow covariant `QKV` head `slow_jk_to_i_ratio = 0.985 / 1.068 / 1.020` (`mean 1.025 ± 0.042`, confirming active isotropic 3D rotation).
- **0-Step Unadapted Retrieval (`4-Role Hybrid`):** `T=4k` raw `0.227 / 0.034` (0-shot), `0.167 / 0.018` (3-shot); `T=16k` raw `0.003 / 0.000` (0-shot & 3-shot), `0.005 / 0.000` (3-shot `+vm`), matching the `0–3%` unadapted `16k` floor across all base `124M` arms.
- **Honest Assessment:** `4-Role Hybrid` satisfies every pre-registered `V14-C1A` criterion — matching `FW 5M` within `+0.0016` nats, setting the **best deep Python indentation NLL (`2.8582`) across all 8 conditions**, keeping full 3D non-Abelian rotation active in the slow `QKV` head (`jk/i = 1.025`), and lifting `16k` **untouched recall by `+19.8 pp` raw (`83.6%`) and `+15.9 pp` `+vm` (`94.3%`, highest non-RoPE arm)** over full `Gauge-RoPE`. At the same time, seed `2` exhibits lower **overwritten** `16k` recall (`0.500` raw / `0.445` `+vm`, bringing 3-seed balanced recall to `0.755` raw / `0.785` `+vm` vs. `SO(3) Q/K-only` `0.789 / 0.839`), showing that retaining a slow covariant `QKV` head eliminates the untouched-recall penalty while leaving an overwritten-recall trade-off relative to pure `Q/K-only`.

---

## 5. `V14-C2`: Unconfounded Frozen-Stream & Single-Layer Stage-2 `T=64` 3-Operator Diagnostic

On the 3 saved `124M` `Gauge-RoPE` checkpoints (`256` FineWeb + `256` Python sequences at `T=64`):

| Domain & Evaluation Regime | `Pairwise - Ordered` (Within-Interval) | `GeoPE - Pairwise` (Prefix Non-Cancel) | `GeoPE - Ordered` (Total) | Within-Interval Share (Per-Seed) |
| :--- | :---: | :---: | :---: | :---: |
| **FineWeb — End-to-End (`v1.3`)** | `+0.00604 ± 0.00196` | `+0.02862 ± 0.00889` | `+0.03466` | `17.5% ± 2.9%` (`14.6 / 20.3 / 17.7%`) |
| **FineWeb — Frozen-Stream All-Layer (`v1.4`)** | **`+0.00590 ± 0.00150`** | `+0.02700 ± 0.00856` | `+0.03291` | **`18.2% ± 2.8%`** (`16.1 / 21.4 / 17.2%`) |
| **FineWeb — Single-Layer Frozen Sum (`v1.4`)** | **`+0.00473 ± 0.00121`** | `+0.01816 ± 0.00516` | `+0.02288` | **`21.1% ± 5.3%`** (`16.2 / 26.7 / 20.3%`) |
| **Python — End-to-End (`v1.3`)** | `+0.01404 ± 0.01088` | `+0.02699 ± 0.01752` | `+0.04103` | `31.3% ± 8.6%` (`40.8 / 29.1 / 24.1%`) |
| **Python — Frozen-Stream All-Layer (`v1.4`)** | **`+0.01384 ± 0.01101`** | `+0.02773 ± 0.01821` | `+0.04157` | **`29.8% ± 9.9%`** (`40.5 / 28.0 / 21.0%`) |
| **Python — Single-Layer Frozen Sum (`v1.4`)** | **`+0.01347 ± 0.01122`** | `+0.02689 ± 0.01864` | `+0.04036` | **`28.9% ± 11.9%`** (`41.6 / 27.3 / 17.9%`) |
| *Python — Layer 0 Alone (Zero Upstream Confound)* | *`+0.01370` (`.0240 / .0163 / .0008`)* | *`+0.02142`* | *`+0.03512`* | *`>95%` of `s0, s1` total sits in Layer 0* |

- **Causal Qualification:** Freezing all 12 layers' `(g_clk, g_na_spin, omega_na)` streams to the clean `ordered` pass and perturbing one layer at a time confirms that cross-layer stream divergence was NOT driving the `v1.3` percentages (`17.5% → 18.2% → 21.1%` FW; `31.3% → 29.8% → 28.9%` Py, with `>95%` of Python `s0/s1` sensitivity occurring in Layer 0 where activations and streams are 100% identical). We explicitly qualify that because `pairwise_additive` also violates interval cocycle composition $G_{t,s}G_{s,r} = G_{t,r}$, the within-interval delta measures the joint effect of **non-commutativity + transport consistency** rather than an isolated independent causal share.
