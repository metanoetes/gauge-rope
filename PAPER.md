# Non-Abelian Graded-Fiber Gauge Attention: Representation Learning, Readout Accessibility, and Long-Horizon Drift Inside Unmodified FlashAttention

> **Release `v1.6.2` (`2026-12-29`):** Final frozen mechanistic, factorial, and hardware-feasibility manuscript incorporating `v1.6` errata (`V16-0`), reproducible fit & interval artifacts (`v16_dilution_and_drift_fits.json`, `v16_matched_perturbation_intervals.json`), diagnostic integration of existing length-aware softmax/sink mechanisms (`V16-M1` / `5a`) plus post-hoc (`v1.6.1`) zero-learning `+0`-param `j=0` fixed-sink baselines (`99.61%` inference-only / `100.00%` + `snap32` and `92.32%` trained / `99.95%` + `snap32`—strictly superior when $j=0$ is fixed; learned `SSMax` [`96.35%` `3/3`] and `anchor` [`91.41%`, `h1`-only, `h0` $\beta\Delta k=-0.181\text{..}+0.013$, `PARTIAL`] add value only for unknown/shifting anchor positions), and **`124M` matched non-commuting perturbation controls** (`V16-C1` / `5b`, `n=3` small-sample evidence: paired `df=2` `t`-95% CIs exclude `0` on `both_so3`/`fast_qk` `FW 5M` [`+0.0196`, `[+0.0138, +0.0255]`, log-ratio `[2.28, 12.09]×`], `WT-103`, and `16k Q4`, directional `3/3` on Slow `QKV` where `t95` straddles `0`, and directional alignment on Fast `Q/K` deep Python) (`PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`, `SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`). Every table cell is populated verbatim from committed raw JSON artifacts.

---

## Abstract

When sequence models fail to extrapolate algorithmic state over long horizons, is the failure caused by failing to learn the representation, accumulating geometric drift, or losing readout access to an intact internal computation? We investigate this question via **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, embedding exact $SO(3)\oplus 1$ parallel transport—via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) and an $O(T)$ Lie-algebra backward pass—directly into **100% unmodified SDPA / FlashAttention** with write-once KV caches and $O(T)$ memory. Across mechanism, language-modeling, and hardware scales, our experiments establish three findings:

1. **Representation vs. Readout Dissociation, Causal Dilution, & `4k` Stabilization (Stage 1, `2`-layer `~83k`-param models, small-sample `n=3–5` seeds/arm, `186` distinct training runs = `114` baseline/wedge + `48` `v1.3` + `15` `v1.4` + `9` new `v1.6` [`anchor`/`ssmax`/`fixed_sink`], plus paired deterministic baseline re-runs):** Under matched `2,500`-step $A_5$ training, *both* `Gauge-RoPE` (`QKV+Out`, `L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013` on `v1.3` `n=1,024`/seed; `0.016` on `v1.4` `n=512`/seed, both at `1/60` chance) discover sub-degree approximate icosahedral representations (`0.31° / 0.60°` mean error, max `<= 1.44° << 12°` Cayley threshold). Causal interventions isolate and cure three failure regimes through `L = 4,096`:
   - *(i) Readout accessibility:* when `Q/K-only` collapses (`1.6%` at `L192`), an `L16` frozen probe decodes its Layer-0 holonomy at **`100.0%` through `L=512`** (`96.9%` at `L=2k`); `0°` exact $I_{60}$ generators give `0.0 pp` recovery on `Q/K-only`, whereas cross-swapping `Q/K-only`'s compatible learned generators (`s0 (0,0) \rho_+`, `s1 (1,1) \rho_+`, `s2 (1,2) \rho_+`) into `Gauge-RoPE` hits **`99.7%`**; inside trained `Gauge-RoPE` with $\alpha_{t,s}$ bitwise frozen, disabling Value transport alone crashes `L=16..192` to **`1.4%–2.5%`** while disabling $Q/K$ rotation leaves **`99.8%–100.0%`**.
   - *(ii) Diffusive vs. ballistic drift:* random words drift as $O(\sqrt{L})$ (per-seed slopes `0.5085 / 0.4981 / 0.4996`, $R^2 \ge 0.9993$ in `v16_dilution_and_drift_fits.json`, `100%` probe at `4k`), whereas coherent repetition drifts ballistically as $O(L)$ (`repeat_order3` `43.5% → 1.5%` across full 3-generator coverage through `L=4,080`, with exact paired `196/540` drift–readout coexistence at `L=192`).
   - *(iii) Causal `START` dilution, existing sink/scaling integration, post-hoc zero-learning fixed sinks, & `4k` cure:* $\alpha_{\mathrm{START}}(L) = c/(c+L)$ (`c = 147.93`, `0.831 pp` max err on `v14`; `c = 151.54`, `0.811 pp` on `v15`; `v16_dilution_and_drift_fits.json`) tracks `L=48..4k`; exact logit shift $\Delta z = \operatorname{logit}(b) - \operatorname{logit}(a)$ rescues `L=4,096` live random words from `9.24%` → **`99.48%`** live / **`100.0%`** exact (`1.04%` non-`START` ctrl), while `L=16` `both_so3_final_t` suppression mirrors decay (`100% → 7.6%`; `selected_head_final_t` `15.8%`). Combining `L16`-calibrated periodic geodesic snapping (`K=32`, zero exact generators applied in snapping, zero OOD data) with `START` restoration achieves **`99.89%` (`1,846 / 1,848`)** at `L=4,080–4,096` (`170.7×` max training moves / `256×` `L=16` calibration length). Post-hoc (`v1.6.1`) zero-learning `+0`-param `j=0` fixed-sink controls already hit **`99.61%`** inference-only / **`100.00%`** (`1,848/1,848`) + `snap32` and **`92.32%`** trained / **`99.95%`** + `snap32`—showing analytical $O(\log L)$ logit compensation is strictly superior when the anchor is fixed at $j=0$. Integrating Nakanishi (2025) `SSMax` (`+4` scalars: **`96.35%`** live `3/3`, **`99.08%`** + geometry-free `snap32`, `96/96` match across `12` distinct trained models [`15` JSON entries]) or sink-inspired `anchor` (`+8` params, `h1`-only: `k_anc(START)=0.934` vs. `0.339` moves, $\beta\Delta k=+0.657$; unaligned `h0` $\beta\Delta k=-0.088 \in [-0.181, +0.013]$, `ST_h0 < 0.0001`, two-head avg `ST = 0.181`; `91.41%` pooled `PARTIAL` / **`99.03%`** + `snap32`) adds value only when anchor positions are unknown or shift mid-stream, where `SSMax` avoids both $j=0$ hard-coding and `anchor`'s single-head bottleneck. On joint $A_5$+MQAR, `Gauge-RoPE` (`0.962/0.804`) outperforms `PaTH` (`0.093/0.040`), `GDN+NoPE` (`0.108/0.054`), and `DeltaProduct(2)+NoPE` (`0.733/0.469` layer / `0.103/0.050` head).
2. **Role-Specialization, True 3D Geometry, & Matched Non-Commuting Controls at `124M` (Stage 2, `8 × 3` seeds, `500M` tok):** A unified **4-Role Hybrid** (`2V + 8Ab + 1 Slow QKV + 1 Fast Q/K`, `123,510,802` params) matches `FW 5M` (`3.5115` vs. `3.5099/3.5090`; wall-time RoPE holds `+1.36%` FW PPL edge), yields the lowest point-estimate deep Python NLL (`2.8582 ± 0.0115`, within seed noise of `Gauge-RoPE` `2.8650 ± 0.0095`), and lifts `16k` untouched recall **`+15.9 pp` `+vm`** over `Gauge-RoPE` (`94.3%` vs. `78.4%`, beating `Q/K-only` below `23.4%` overwritten queries). Direct $3\times 3$ SVD and commutator audits refute 1D commuting collapse in Slow `QKV` (`er = 2.02`, `33.3°` comm., `3/3` positive `I2b`, `LAMBADA +1.38` PPL) while Fast `Q/K` (`er = 2.03`, `50.8°`) carries `~91%` of FW `I2b` damage (`+0.0222` vs. `+0.0016`); exact matched non-commuting controls (`M1_swirl` & `M2_rigid_so3`, intervals in `v16_matched_perturbation_intervals.json`) confirm `I2b` exceeds both on `3/3` seeds with paired `df=2` `t`-95% CIs strictly excluding `0` for `both_so3`/`fast_qk` `FW 5M` (`+0.0196`, `t95 [+0.0138, +0.0255]`, log-ratio `t95 [2.28, 12.09]×`, exhaustive 27-resample bootstrap `[4.20, 7.73]×`), `WT-103` (`+1.704`, `t95 [+0.624, +2.783]`), and `16k Q4` (`+0.0310`, `t95 [+0.0194, +0.0427]`), while Slow `QKV` is `3/3` positive directionally with `t95` straddling `0`, and Fast `Q/K` deep Python (`+0.328` vs. `+0.305/+0.306`, seed-0 `78.2%` share) isolates directional alignment. Removing Value rotation lifts frozen `T=64` within-interval FW share from `18.2%` to **`50.8%`** (`Hybrid`) / **`56.5%`** (`Q/K-only`).
3. **`1.25B` GQA H100 Systems (Stage 4):** Micro-tiled `Gauge-RoPE` hits `85.9%–92.5%` of GQA RoPE training speed (`4k–16k`), `88.0%–95.8%` symmetric fused `T=1` `CUDAGraph` decode, `0.0634°` drift / `4.0e-6` backward error vs. `fp64` at `64k`, and `0.999664` cosine under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` mem).

---

## 1. Core Mechanism & Theoretical Scope

Replacing $SO(2)$ on dedicated head fibers with an **input-dependent orthogonal representation $T_{G_t} \in SO(3)\oplus 1$** generated by the causal left product $G_t = U_t U_{t-1} \cdots U_1 \in SU(2)$ via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_t/2)$ (`quat_cayley2`, $[1/1]$ Padé, $\kappa \equiv 1.0$; adjoint $SO(3)$ image $\mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}_t]_\times/2)^2$) yields exact **relative non-Abelian gauge invariance** inside 100% unmodified dot-product attention:
$$\langle T_{G_t^*} q_t,\, T_{G_s^*} k_s \rangle = \langle q_t,\, T_{G_t G_s^*} k_s \rangle, \qquad G_t G_s^* = U_t U_{t-1}\cdots U_{s+1},$$
with a CTA-uniform per-head toggle for **covariant value transport** $y_t = T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts}\, T_{G_s^*} v_s\right) = \sum_{s \le t} \alpha_{ts}\, T_{G_t G_s^*} v_s$. Because $T_{G_s^*} k_s$ and $T_{G_s^*} v_s$ depend *only* on position $s$, the KV cache remains strictly write-once and immutable, attention remains 100% unmodified `F.scaled_dot_product_attention`, composition runs in $O(T)$ work / $O(\log T)$ parallel scan depth, and backward uses an exact $O(T)$ reverse cumsum in $\mathfrak{su}(2)$ (`< 4.0e-6` rel err vs. `fp64` at `64k`).

---

## 2. Centerpiece Discovery: Causal Readout Isolation, Dilution Cure (`4k`), & Stage-1 Wedge (`2`-Layer `~83k`-Param Models, `n=3–5`/Arm; `186` Distinct Training Runs)

### 2.1 Zero-Leakage Pre-Attention Decoding (`V14-M1`), Double Dissociation (`V14-M2`), & Same-Network $V$-Ablation (`V15-M1b`)

| Host Model (Frozen Downstream) | Mode / Probe | `L=16` | `L=48` | `L=96` | **`L=192`** | `L=512` | `L=1,024` | `L=2,048` | `L=4,096` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE`** | Live classifier (err) | `1.000` (`0.7°`) | `1.000` (`1.3°`) | `1.000` (`1.8°`) | **`0.999`** (`2.5°`) | `0.795` (`4.1°`) | `0.484` (`5.9°`) | `0.195` (`8.3°`) | `0.057` (`11.7°`) |
| **`Gauge-RoPE`** | $L_{16}$ frozen pre-attn probe | `1.000` | `1.000` | `1.000` | **`1.000`** | `1.000` | `1.000` | `1.000` | **`1.000`** |
| **`Gauge-RoPE`** | `exact_sub_aligned` (`0.00°`) | `1.000` | `1.000` | `1.000` | **`1.000`** | `0.804` | `0.494` | `0.198` | `0.063` |
| **`Gauge-RoPE`** | **`cross_swap` (`Q/K`'s gen)** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.997`** (`6.5°`) | **`0.754`** | `0.423` | — | — |
| **`Gauge-RoPE`** (`V15-M1b`) | **Frozen-$\alpha$ No-$V$ / No-$Q/K$** | **`0.014 / 1.000`** | **`0.025 / 1.000`** | **`0.014 / 1.000`** | **`0.025 / 0.998`** | — | — | — | — |
| `SO(3) Q/K-only` | Live classifier (err) | `0.999` (`1.9°`) | `0.227` (`3.3°`) | `0.018` (`4.5°`) | `0.016` (`6.5°`) | `0.015` (`10.6°`) | `0.016` (`15.3°`) | `0.023` (`21.7°`) | `0.031` (`31.8°`) |
| `SO(3) Q/K-only` | **$L_{16}$ frozen pre-attn probe** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.995`** | **`0.969`** | `0.724` |
| `SO(3) Q/K-only` | `exact_sub_aligned` (`0.00°`) | `0.999` | `0.223` | `0.018` | **`0.016`** | `0.016` | `0.016` | `0.023` | `0.031` |

### 2.2 Causal `START` Dilution Isolation (`V15-M1a`) & 2×2 Zero-Training `L=4,080–4,096` Cure (`V15-M2a/b`)

- **Analytical 1-parameter dilution law:** $\alpha_{\mathrm{START}}(L) = c/(c+L)$ with $c = 147.93$ fit strictly at `L=16` predicts all seven unseen lengths `L=48..4,096` within **`0.831 pp`**.
- **Short-horizon suppression mirror (`L=16`, `1,536` words, zero drift, `both_so3_final_t`):** Suppressing `START` mass on both Layer-0 $SO(3)$ heads at final query $t=L$ to $b \in \{0.44, 0.23, 0.13, 0.067, 0.036\}$ reproduces the entire long-context decay curve (`100.0% → 92.6% → 56.6% → 17.6% → 7.6%`, `1,419/1,536` broken; single-head `selected_head_final_t` drops to `15.8%`).
- **2×2 Causal Factorization at `170.7×` max training moves / `256×` `L=16` calibration (`L=4,080–4,096`, full constant-generator coverage; `V16-0` corrects pooled Grand Total cells to exact integer totals `88 / 188 / 848` of `1,848`):**

| Suite (`L`, Total $N$) | Live (err) | `snap32` only (err) | `START` restore only | `rand non-START` ctrl | **`snap32 + START` (both / sel)** | `exact + START` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`random`** (`L=4,096`, `768`) | `9.24%` (`11.6°`) | `9.51%` (`0.18°`) | **`99.48%`** (`+12.74` mrg) | `1.04%` | **`100.00%`** (`768/768`) / `94.66%` | `100.00%` |
| **`repeat_order3`** (`L=4,080`, `540`) | `1.48%` (`100.5°`) | `17.59%` (`4.11°`) | `2.41%` | — | **`99.81%`** (`539/540`) / `94.44%` | `100.00%` |
| **`repeat_order5`** (`L=4,080`, `360`) | `1.94%` (`106.1°`) | `3.89%` (`1.54°`) | `17.22%` | — | **`99.72%`** (`359/360`) / `90.00%` | `99.72%` |
| **`alt_inverse_g4g5`** (`L=4,096`, `180`) | `1.11%` (`128.1°`) | `3.33%` (`0.34°`) | `5.00%` | — | **`100.00%`** (`180/180`) / `95.00%` | `100.00%` |
| **Grand Total (`L=4,080–4,096`, `1,848`)** | `4.76%` (`88`) | `10.17%` (`188`) | `45.89%` (`848`) | — | **`99.89%` (`1,846 / 1,848`)** | `99.95%` |

- **Diagnostic Integration of Existing Dilution-Resistant Mechanisms (`V16-M1` pre-registered) & Post-Hoc (`v1.6.1`) Zero-Learning Fixed-Sink Baselines (zero `L=16` target-mass calibration, strictly geometry-free `l16_val_proto_acc > 10%` block selection matching `I_60` on `96/96` blocks across `12` distinct trained models [`15` JSON arm-seed entries]):**
  - `[Post-hoc]` `graded_so2_so3_cay2_fixed_sink` (`+0` learnable params, `83,036` params, `j=0` fixed): **`92.32%`** (`709/768`, `100.0 / 100.0 / 77.0%`, `ST=0.679`, ablation → `1.43%`) live at `L=4,096` and **`99.95%` (`1,847/1,848`)** with geometry-free `snap32` (`100.0%` random/ord5/alt, `99.81%` ord3).
  - `[Post-hoc]` `baseline_infer_fixed_sink` (`+0` learnable params, `0` training changes, `0` target calibration, `j=0` fixed): **`99.61%`** (`765/768`, `100.0 / 98.8 / 100.0%`, `ST=0.990`) live at `L=4,096` and **`100.00%` (`1,848/1,848`)** with geometry-free `snap32`.
  - `graded_so2_so3_cay2_ssmax` (`+4` scalars, position-agnostic): **`96.35%`** (`740/768`, `3/3`: `97.3 / 91.8 / 100.0%`, `ST=0.686`) live autonomous at `L=4,096` (ablation → `1.17%`) and **`99.08%` (`1,831/1,848`)** with geometry-free `snap32` (`100.0%` across all 3 ballistic suites).
  - `graded_so2_so3_cay2_anchor` (`+8` params, position-agnostic content key): discovers `START` **exclusively on the $I_{60}$-aligned Layer-0 head `h1`** (`9/12` blocks: `k_anc(START)=0.934` vs. `0.339` moves, $\beta\Delta k=+0.657 \in [+0.620, +0.694]$, `ST_h1=0.362`), whereas unaligned **`h0`** (`0/12` blocks) learns negative/near-zero contrast (`k_anc(START)=0.455` vs. `0.542` moves, $\beta\Delta k=-0.088$: `-0.181 / +0.013 / -0.094`, `ST_h0 < 0.0001`, two-head avg `ST = 0.181`); hits `91.41%` pooled (`702/768`, `PARTIAL` due to seed skew `75.8 / 98.4 / 100.0%`; ablation → `1.82%`) and **`99.03%` (`1,830/1,848`)** with geometry-free `snap32`.
  - *Positioning:* When the anchor is known to sit at fixed $j=0$, the zero-learning `+0`-param inference sink is strictly superior (`99.61%` live / `100.00%` + `snap32`); learned `SSMax` and `anchor` add value only when anchor positions are unknown or shift mid-stream, where `SSMax` avoids both $j=0$ hard-coding and `anchor`'s single-head bottleneck.

### 2.3 Complete Matched Wedge & Completed Joint $A_5$+MQAR (`V13-B3` + `V14-M4`)

| Arm (`d=64, L=2, H=4`, `3–5` Seeds) | `a5_comp` `L96 / L192` | Pure MQAR `K60` | `a5_mqar` `K16 / K60` | `s4_mqar` `K16 / K24` | `dyck2` `L96 / L160` | `pole` `U32` | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| `cope_baseline` (NeurIPS '24) | `0.017 / 0.018` | `0.947` | `0.105 / 0.047` | — | — | — | — |
| `liere_1d` (`LieRE`, ICML '25) | `0.018 / 0.017` | `0.308` | `0.102 / 0.041` | — | — | — | — |
| `so3_rope_static` (`SO(3)-RoPE`/`QuatRoPE`) | `0.014 / 0.016` | `0.584` | `0.105 / 0.049` | — | — | — | — |
| `geope_additive_qkv` (`GeoPE`, full `QKV`) | `0.017 / 0.013` | `0.801` | `0.091 / 0.038` | — | — | — | — |
| `pairwise_additive_qkv` ($O(T^2)$ prefix-canc.) | `0.018 / 0.014` *(ID `.162`)* | — | — | — | — | — | — |
| **`path_attn_qk`** (`PaTH`, NeurIPS '25) | `0.018 / 0.020` *(ID `.085`)* | `0.878` | `0.093 / 0.040` | — | — | — | — |
| `graded_so3_qk_only` (Scan, `Q/K` only) | `0.021 / 0.013` *(ID `.999`)* | `0.807` | `0.114 / 0.044` | — | — | — | — |
| `gdn_nope_head` (`2:2 NoPE`) | `0.034 / 0.015` | `0.991` | `0.108 / 0.054` | `0.396 / 0.389` | — | — | **`1.000 / 0.965`** |
| **`deltaproduct2_nope_layer`** (`1:1`, $n_h=2$) | `0.376 / 0.096` | **`1.000`** | `0.733 / 0.469` | — | — | — | `0.999 / 0.954` |
| **`deltaproduct2_nope_head`** (`2:2`, $n_h=2$) | `0.833 / 0.302` | `0.997` | `0.103 / 0.050` | — | — | — | **`1.000 / 0.961`** |
| **`Gauge-RoPE` (`2Ab+2QKV`)** | **`1.000 / 0.997`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `graded_124m_pure_na` (`1V+1Ab+2QKV`) | — | `0.945` | `0.901 / 0.712` | — | — | — | — |
| **`graded_4role_hybrid`** (`1V+1Ab+1QKV+1QK`) | **`1.000 / 0.988`** | `0.925` | `0.715 / 0.576` *(s2 `.995`)* | — | — | — | — |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` |

- **Generator-Order Control (`a5_double_swap`) & `PREREG_V13` Erratum:** Order-2 double transpositions flip the hierarchy (`deltaproduct2_nope_layer` `0.920 / 0.503` vs. `Gauge-RoPE` `0.018`), reflecting a joint interaction between $180^\circ$ involutions and softmax attention rather than the Cayley map alone (confirmed by preliminary companion checks in `gauge-gdn`). *Erratum:* `PREREG_V13_MECHANISTIC_CLOSURE.md` misprinted two prose generator tuples (closure size 10), whereas `gauge_rope/tasks.py`—already committed at `e00acf1` prior to all `v1.3` results—generated all 60 elements of $A_5$.

---

## 3. Stage 2: `124M` 8-Condition Factorial, True 3D Geometry & Head-Selective Knockouts (`V15-C1`), & 3-Arm Frozen `T=64`

| Condition (`124M`, `n=3`, Wall s) | Comb `85/15` ↓ | `FW 5M` ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` Adapted KV (`+vm` or YaRN / raw; ov/un) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`2 QKV`, `1,281s`)** | `3.2298 ± .0011` | `3.5099 ± .0010` | **`61.15 ± 1.27`** | `178.82 ± 6.81` | `1.6427 ± .0045` | `2.8650 ± .0095` | `3.5645 / 3.5436` | `.758/.784` (`.771`); raw `.776/.638` (`.707`) |
| **`4-Role Hybrid` (`1+1`, `1,271s`)** | `3.2306 ± .0025` | `3.5115 ± .0015` | `61.46 ± 1.08` | `177.68 ± 2.98` | `1.6384 ± .0083` | **`2.8582 ± .0115`** | `3.5578 / 3.5406` | `.628/`**`.943`** (`.785`); raw `.675/`**`.836`** (`.755`) |
| **`SO(3) Q/K-only` (`2 QK`, `1,271s`)** | `3.2278 ± .0018` | `3.5090 ± .0021` | `61.41 ± 1.96` | `173.05 ± 3.11` | **`1.6343 ± .0003`** | `2.8720 ± .0200` | **`3.5399 / 3.5266`** | `.781/.896` (`.839`); raw **`.828`**`/.750` (`.789`) |
| **`RoPE Wall-Time` (`8.8k`, `1,273s`)** | **`3.2190 ± .0052`** | **`3.4980 ± .0058`** | `62.25 ± 1.81` | **`169.68 ± 17.43`** | `1.6375 ± .0052` | `2.8920 ± .0297` | `6.370` (Stat `3.814` / Dyn `4.839`) | Stat **`.940/.958`** (**`.949`**); Dyn `.336/.930` (`.633`); raw `.091` |
| `RoPE Token-Match` (`7.6k`, `1,117s`) | `3.2507 ± .0078` | `3.5326 ± .0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± .0079` | `2.9439 ± .0285` | `6.329` (Stat `3.779` / Dyn `4.834`) | Stat **`.953/.958`** (**`.956`**); Dyn `.354/.943` (`.648`); raw `.086` |
| `GeoPE-Additive` (`1,185s`) | `3.2601 ± .0078` | `3.5414 ± .0081` | `64.04 ± 0.52` | `192.23 ± 2.94` | `1.6658 ± .0112` | `2.9495 ± .0347` | `3.5762 / 3.5603` | `.716/.914` (`.815`); raw `.768/.828` (`.798`) |
| `Conformal-Abelian` (`1,432s`) | `3.2955 ± .0121` | `3.5786 ± .0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± .0095` | `2.9969 ± .0380` | `3.5800 / 3.5703` | `.802/.927` (`.865`); raw `.833/.734` (`.784`) |
| `Exact-Twin` (`1,428s`) | `3.2955 ± .0679` | `3.5791 ± .0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± .0457` | `3.0054 ± .0938` | `3.6126 / 3.6032` | `.812/.901` (`.857`); raw `.844/.776` (`.810`) |

- **True 3D Geometry & Head-Selective Rank-1 Knockouts (`V15-C1`):** Replaces the confounded coordinate ratio `jk/i` (which equals `1.025` even on the 1D commuting counterexample $\boldsymbol{\omega}_t = a_t[1, 1.025, 1.025]^\top$). On disjoint `val_5M`, both `4-Role Hybrid` $SO(3)$ heads learn genuinely non-commuting 3D frames (**Slow `QKV` `h=10`**: `er = 2.017 ± 0.072`, `33.27°` geodesic commutator angle [`p90 = 104.9°`], `121.1°` holonomy divergence; **Fast `Q/K` `h=11`**: `er = 2.030 ± 0.049`, `50.82°` [`p90 = 134.1°`], `124.7°`). Under disjoint train-tail $\mathbf{u}_1$ (`|cos| = 0.9872`):
  - `slow_qkv_only_I2b`: positive `3/3` on every LM/code metric (`FW +0.0016`, `WT-103 +0.174 PPL`, `LAMBADA +1.381 PPL`, `Py All +0.0019`, `Py ≥12-ind +0.0054` — `3.4×` its FineWeb sensitivity).
  - `fast_qk_only_I2b`: carries `~91%` of FineWeb damage (`+0.0222` vs. `+0.0244` combined), `WT-103 +1.978`, `Py ≥12-ind +0.3281` (per-seed `+0.7693 / +0.0749 / +0.1400`, seed-0 `78.2%` share), `doc16k Q4 +0.0360`, with noisy `LAMBADA PPL` (`+0.240 ± 3.352`).
- **Matched Non-Commuting Perturbation Controls (`V16-C1`, `M1_swirl` `1.000×` pointwise L2/geodesic & `M2_rigid_so3` $\bar{\phi}=67.35^\circ$ Lie automorphism; deterministic `n=3` intervals in `v16_matched_perturbation_intervals.json`):** At `n=3` (paired sign-test floor `p=0.25`; exhaustive nonparametric bootstrap has discrete support over `3^3=27` ordered resamples / `10` unique multisets), `I2b` exceeds BOTH matched non-commuting perturbations on `3/3` seeds with paired `df=2` Student-`t` 95% CIs (`t_crit=4.3027`) strictly excluding `0` on `both_so3` and `fast_qk`: `both_so3` `FW 5M` paired diff `+0.0196` (`t95 [+0.0138, +0.0255]`, `boot27 [+0.0176, +0.0222]`, log-ratio `t95 [2.28, 12.09]×`) vs. `M1` and `+0.0194` (`[+0.0136, +0.0253]`, `[2.16, 11.84]×`) vs. `M2`; `WT-103` `+1.704` (`[+0.624, +2.783]`, `[3.11, 8.05]×`) / `+1.661` (`[+0.498, +2.824]`, `[3.99, 4.84]×`); `doc16k Q4` `+0.0310` (`[+0.0194, +0.0427]`, log-ratio `[0.83, 35.51]×`) / `+0.0339` (`[+0.0284, +0.0394]`, `[1.98, 25.95]×`). On `Slow QKV`, all `3/3` paired diffs are positive on `FW 5M`, `WT-103`, and `LAMBADA` (`+1.381` vs. `-0.198/+0.467`), but `df=2` `t`-95% CIs straddle `0` on `FW vs M1`, `WT-103`, and `LAMBADA` (`[-1.089, +4.247]` / `[-0.084, +1.911]`). On `Fast Q/K` `Py ≥12-ind`, `M1/M2` (`+0.305 / +0.306`) reproduce most of `I2b` (`+0.328`), isolating directional alignment sensitivity there. Bitwise `0.0` `mode="none"` `bf16` parity confirms identical kernel/op order to `GradedGaugeAttention124M.forward`.
- **3-Arm Unconfounded Frozen-Stream `T=64` (`V14-C2` + `V15-C1`):** Removing Value rotation slashes the Value-side shared-prefix cancellation penalty (`dGO` drops `+0.0329 → +0.0068 / +0.0083` on FineWeb) while keeping within-interval non-commutativity intact, lifting within-interval FineWeb share from `18.2%` (`Gauge-RoPE`) to **`50.8%`** (`4-Role Hybrid`, 1L `48.3%`) and **`56.5%`** (`SO(3) Q/K-only`, 1L `57.0%`; Python: `29.8% / 31.9% / 38.3%`).
- **Break-Even & Wall-Time Trade-Offs:** `4-Role Hybrid` beats `Q/K-only` on expected `+vm` `16k` retrieval below `23.4%` overwritten queries (and beats `Gauge-RoPE` below `55.0%`); equal-wall-time RoPE holds a `+1.36%` FineWeb PPL edge over `4-Role Hybrid` (`+1.11%` over `Q/K-only`).

---

## 4. Stage 4: `1.25B` GQA (`d_head = 128`) H100 Training, Symmetric Fused `T=1` Decode, & `64k` Precision

| Regime (`1.17B`–`1.22B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4`** | Symmetric Ratio |
| :--- | ---: | ---: | ---: |
| `16:4` Train `T = 1,024 / 4,096 / 16,384` (`tok/s`) | `73,966 / 63,929 / 43,913` | **`63,195 / 54,907 / 40,611`** | **`0.854× / 0.859× / 0.925×`** |
| `16:8` Train `T = 4,096` (`2`-timescale `SO(3)`) | `61,855` | **`52,353`** | **`0.846×`** |
| `16:4` `CUDAGraph` `T=1` `B=1` (Sym. Fused Triton) | `490.2` (`2.040 ms`) | **`431.2`** / **`452.2`** (+inproj) | **`0.880× / 0.922×`** *(vs `0.592×` unfused)* |
| `16:4` `CUDAGraph` `T=1` `B=32` (Sym. Fused Triton) | `7,340.5` (`4.359 ms`) | **`6,740.9`** (`4.747 ms`) | **`0.918×`** *(vs `0.697×` unfused)* |
| `16:8` `CUDAGraph` `T=1` `B=1 / B=32` (Sym. Fused Triton) | `469.5 / 4,989.5` | **`438.3 / 4,778.0`** (+inproj) | **`0.934× / 0.958×`** |

Live `T = 65,536` (`64k`, `84.01 ms`, `1.87 GB` VRAM): `361×` sharper Dekker `124+4` (`0.0168` vs. `6.0542` nats), hybrid `124 FP8 + 4 BF16` KV cosine **`0.999664`** (`+1.56%` KV memory vs. `0.4147` all-FP8), and `fast_cayley_quat_scan` `0.0634°` max $SO(3)$ drift / `4.00e-6` backward error vs. `fp64`.

---

## 5. Limitations, Exploratory Stage-3 Summary, & Full Record

See [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) (Sections 5–6 and Appendices A–E) and [`results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`](results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md) for expanded Related Work (including `GaugeAttention` [`arXiv:2506.07405`], `Tracking States or Tracking Cosets?` [`arXiv:2609.29951`], and `Brandoit et al.` [`arXiv:2609.32447`]), preliminary cross-family role-split implications from companion `O(1)` linear memory (`gauge-gdn`), per-seed tables across all `21` checkpoints, the full exploratory Stage-3 real-BPE transfer record, and the complete multi-wave `PASS / FAIL / WAIVER` Pre-Registration Scorecard through `v1.6`.

---

## Acknowledgments & AI Assistance Disclosure

The author conceived the research program, hypotheses, experimental design, and pre-registered falsification criteria, and takes full responsibility for all claims, proofs, code, and citations in this work. Large language model assistants (Google Gemini, OpenAI ChatGPT, and DeepSeek) were used during development for software engineering and Triton/PyTorch implementation assistance, ablation brainstorming, adversarial pre-submission auditing, and prose/LaTeX editing. All mathematical identities, unit tests, GPU experiment logs, figures, and bibliography entries were independently executed and verified against primary sources and committed raw artifacts.
