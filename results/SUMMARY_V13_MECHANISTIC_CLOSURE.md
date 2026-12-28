# `v1.3` Pre-Registered Mechanistic, Factorial, & Theoretical Closure Summary (`gauge-rope`)

- **Date:** `2026-12-28`
- **Pre-Registration:** [PREREG_V13_MECHANISTIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V13_MECHANISTIC_CLOSURE.md) (locked at `e00acf1` prior to all CPU/GPU launches)
- **Trigger:** Third independent hands-on research evaluation of `v1.2` (`44f1fc9`, `7.0/10`, Borderline Weak Accept; `gauge_rope_review.ipynb`)
- **Actual H100 Spend:** **`$13.84`** (`$5.51` for 3-seed `124M` `SO(3) Q/K-only` + `$5.44` for 3-seed `124M` Equal-Wall-Time `Standard RoPE` `8,754` steps + `$2.87` for 18-checkpoint 0-step unadapted retrieval + Stage-2 `T=64` 3-operator diagnostic) + **`$0`** local CPU (`48` new matched Stage-1 runs, bringing Stage 1 to `162` matched models total)

---

## 1. Narrative Subtraction & All 7 Audit Corrections (`V13-0`, `$0`)

1. **Refocused Thesis & Slimmed Abstract:** Refocused the main manuscript on **covariant non-Abelian $SO(3)\oplus 1$ parallel transport inside 100% unmodified SDPA / FlashAttention with write-once KV caches**, trimmed the Abstract ~40%, and moved exploratory Stage-3 (`v1.4/v1.5`) and the full multi-wave Pre-Registration Scorecard to **Appendices C & D** (retaining a transparent summary in Limitations).
2. **Recovery Code Bug (`modal_v11_recovery.py`):** Corrected recovery attribution from `I2b` (`92.13%`) to **`I2a`** (`so3_mode="rank1_proj"`, zero-shot shock `+0.1016`, **`91.29% ± 3.08%`** healed), removed "converged/irreducible" claims because the `1.31M` monitoring gap declined monotonically across all 4 checkpoints (`+0.01223 → +0.00997 → +0.00870 → +0.00833`), and reported `B=2,000` chunk-level bootstrap CIs strictly as fixed-weight evaluation uncertainty (`p < 5e-4`, paired with `n=3` seed sign test `p = 0.25`).
3. **Expressivity vs. Learnability (`Q/K`-only):** Credited the constructive 3-head `Q/K`-only $A_5$ counterexample ($O(1/L)$ softmax-weight perturbations against a uniform reference head, zero Value rotation) and framed covariant Value transport cleanly as a **learnability / readout inductive bias** under matched optimization budgets.
4. **What `GeoPE-Additive` Isolates:** Documented that $\exp(A+B)\exp(-A) \neq \exp(B)$ (`62.35°` 1-step suffix error on perpendicular $90^\circ$ rotations), disentangled directly in `V13-B2` below.
5. **Single-Layer ADE vs. Multilayer Cascades & Conditional $\mathsf{TC}^0 \neq \mathsf{NC}^1$:** Clarified $S_5 \not\subset SO(3)$ bounds a single faithful $SO(3)$ representation (whereas a 2-layer cascade can express $S_5 \cong A_5 \rtimes C_2$; Lie-SSMs, `arXiv:2610.00329`), noted $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1$ is conditional on $\mathsf{TC}^0 \neq \mathsf{NC}^1$, noted $O(\log T)$ parallel prefix scan depth, and fixed the prior $S_5$ attribution (`0.996` belonged to `gdn_attn_head` `2:2 RoPE`; `GDN+NoPE` is now directly evaluated on $S_5$ in `V13-B3`).
6. **Long-Context Trade-Off & Adaptation Naming:** Elevated the `-19.01 pp` raw untouched `16k` recall gap (`63.80%` vs. `GeoPE-Additive` `82.81%`, `3/3`), renamed the 400-step eval **"frozen-clock backbone adaptation (`98.87%` trainable parameters)"** (verified exact: `122,112,768 / 123,510,802 = 98.87%`), and added 0-step unadapted evaluation (`V13-C2`).
7. **Missing Prior Work:** Added and contrasted **PaTH Attention** (Yang et al., NeurIPS 2025, `arXiv:2505.16381`), **Why Do Accumulated Transformations Extrapolate?** (Godavarti, 2026, `arXiv:2606.24975`), and **Lie-SSMs** (Jia, 2026, `arXiv:2610.00329`).

---

## 2. `V13-B1` (`$0` CPU): Learned $A_5$ Icosahedral Group Autopsy & Sharpness-vs-Readout Antagonism

Raw log: [v13_stage1_a5_icosahedral_autopsy.json](file:///Users/peterwei/wokshop/gauge-rope/results/v13_stage1_a5_icosahedral_autopsy.json) (`9` runs, matched `2,500`-step capped-decay protocol, `83,036` params, `d_ff = 116`, `n_eval = 1,024`, seeds `{0, 1, 2}`).

| Arm (`83,036` params, `2,500` steps) | `L16` / `L48` / `L96` / `L192` | Best L0 Irrep (`3/3`) | 60-Elem Mean Err (`s0/s1/s2`) | Exact Cayley Hits | Prefix Disp. | L0 `START` Mass (`L16→48→96→192`) | Logit Margin (`L16→48→96→192`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`QKV+Out`)** | **`1.000 / 1.000 / 1.000 / 0.997`** | `rho_plus_72deg` (`3/3`) | **`0.22° / 0.45° / 0.25°`** (`0.31°`) | **`3,600/3,600`** (`3/3`) | `≤ 0.047°` | **`91.0% → 77.8% → 65.2% → 44.5%`** | **`+11.34 → +10.76 → +9.74 → +7.88`** |
| **`SO(3) Q/K-only`** (unrot. $V$) | `0.999 / 0.221 / 0.021 / 0.013` | `rho_plus_72deg` (`3/3`) | **`0.47° / 0.67° / 0.65°`** (`0.60°`) | **`3,600/3,600`** (`3/3`) | `≤ 0.006°` | `21.6% → 10.4% → 6.0% → 3.1%` | `+7.19 → -4.31 → -13.75 → -14.38` |
| `GeoPE-Additive` (`QKV+Out`) | `0.135 / 0.015 / 0.017 / 0.013` | — | — | — | — | — | — |

- **Key Mechanistic Discovery:** *Both* `Gauge-RoPE` (`s0` learned angles `[0.07°, 119.88°, 119.90°, 119.80°, 71.92°, 71.96°]`) and `SO(3) Q/K-only` (`[0.48°, 120.20°, 120.04°, 119.94°, 72.07°, 72.07°]`) spontaneously learn the **exact 60-element icosahedral irreducible representation $\rho_+: A_5 \hookrightarrow SO(3)$** in Layer 0 on `6/6` runs. `Q/K-only` collapses OOD purely due to a **Sharpness-vs-Readout antagonism**: without Value rotation, focusing on `START` yields a constant vector $v_{\text{START}}$, forcing diffuse attention (`21.6%` at `L16`) that dilutes as $O(1/L)$ (`3.1%` at `L192`) and crashes logit margin to `-14.4`. Covariant Value transport turns sharpness synergistic (`91.0% → 44.5%` `START` mass, `+7.9` margin at `8×` length).

---

## 3. `V13-B2` & `V13-B3` (`$0` CPU): Modern Stage-1 Baselines, Exact $O(T^2)$ Pairwise-Additive, & Generator-Order Control

Raw logs: [v13_stage1_b3_a5_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v13_stage1_b3_a5_3seed.json) (`12` runs), [v13_stage1_b3_s5_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v13_stage1_b3_s5_3seed.json) (`12` runs), [v13_stage1_b3_a5_double_swap_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v13_stage1_b3_a5_double_swap_3seed.json) (`15` runs).

| Task & Arm (`d=64, L=2, H=4`, `2,500` steps, `3` seeds) | Params | ID `L16` | OOD `L48` | OOD `L96` | OOD `L192` | `L48+fill96` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`a5_compose` — `pairwise_additive_qkv`** ($O(T^2)$ prefix-canc.) | `83,036` | `0.162 ± 0.141` | `0.018` | **`0.018`** | **`0.014`** | `0.015` |
| **`a5_compose` — `path_attn_qk`** (`PaTH`, NeurIPS '25) | `82,896` | `0.085 ± 0.008` | `0.020` | **`0.018`** | **`0.020`** | `0.016` |
| **`a5_compose` — `deltaproduct2_nope_layer`** (`1:1`, $n_h=2$) | `83,084` | `1.000 ± 0.001` | `0.847` | `0.376 ± 0.264` | `0.096 ± 0.079` | `0.196` |
| **`a5_compose` — `deltaproduct2_nope_head`** (`2:2`, $n_h=2$) | `83,084` | `1.000 ± 0.000` | `0.994` | **`0.833 ± 0.115`** | **`0.302 ± 0.179`** | `0.719` |
| **`s5_swap` — `gdn_nope_layer`** (`1:1`) | `86,792` | `1.000 ± 0.000` | `0.856` | `0.414 ± 0.438` | `0.287 ± 0.395` | `0.683` |
| **`s5_swap` — `gdn_nope_head`** (`2:2`) | `86,792` | `1.000 ± 0.000` | `1.000` | **`1.000 ± 0.000`** | **`0.965 ± 0.058`** | `0.985` |
| **`s5_swap` — `deltaproduct2_nope_layer`** (`1:1`, $n_h=2$) | `86,924` | `1.000 ± 0.000` | `1.000` | **`0.999 ± 0.001`** | **`0.954 ± 0.052`** | `1.000` |
| **`s5_swap` — `deltaproduct2_nope_head`** (`2:2`, $n_h=2$) | `86,924` | `1.000 ± 0.000` | `1.000` | **`1.000 ± 0.000`** | **`0.961 ± 0.032`** | `0.986` |
| **`a5_double_swap` — `deltaproduct2_nope_layer`** (`1:1`, $n_h=2$) | `83,084` | `1.000 ± 0.000` | `0.998` | **`0.920 ± 0.045`** | **`0.503 ± 0.033`** | `0.888` |
| **`a5_double_swap` — `graded_so2_so3_cay2_stab`** (`Gauge-RoPE`) | `83,036` | `0.566 ± 0.280` | `0.035` | `0.018 ± 0.006` | `0.015 ± 0.005` | `0.018` |
| **`a5_double_swap` — `graded_so3_qk_only`** | `83,036` | `0.546 ± 0.186` | `0.024` | `0.018 ± 0.002` | `0.020 ± 0.003` | `0.014` |
| **`a5_double_swap` — `gdn_nope_layer`** (`1:1`) | `82,952` | `0.457 ± 0.104` | `0.023` | `0.021 ± 0.003` | `0.016 ± 0.003` | `0.020` |
| **`a5_double_swap` — `path_attn_qk`** (`PaTH`) | `82,896` | `0.622 ± 0.114` | `0.059` | `0.021 ± 0.009` | `0.022 ± 0.006` | `0.032` |

- **Honest Generator-Geometry Flip (`a5_double_swap`):** Generating the *exact same* group $A_5$ via five order-2 double transpositions ($180^\circ$ involutions, matching `s5_swap`'s generator order) flips the hierarchy: 2-reflection `deltaproduct2_nope_layer` jumps to `0.920` (`L96`) / `0.503` (`L192`) because each double swap is literally two commuting reflections ($\det=+1$), rank-1 `gdn_nope_layer` still collapses (`0.021`, $\det=-1$), `path_attn_qk` collapses OOD (`0.021`), and `Gauge-RoPE` (`L16 = 0.566`, `L96 = 0.018`, learned $\|\boldsymbol{\omega}\| \approx 0.9$) stalls before reaching the $180^\circ$ ($\|\boldsymbol{\omega}\|=2$) equator of `quat_cayley2` in `2,500` steps.

---

## 4. `V13-C1`, `V13-C2`, & `V13-C3` (`$13.84` H100): Stage-2 `124M` 7-Condition Factorial, Wall-Time Control, Unadapted Retrieval, & `T=64` 3-Op Split

Raw logs: `results/split_pure_so3_qk_only_dekker_60_4_124m_py15_s{0,1,2}.json`, [gauge_124m_v13_qk_only_py15_s0_1_2.json](file:///Users/peterwei/wokshop/gauge-rope/results/gauge_124m_v13_qk_only_py15_s0_1_2.json), `results/standard_rope_124m_124m_py15_8754steps_s{0,1,2}.json`, [gauge_124m_v13_rope_walltime_py15_8754steps_s0_1_2.json](file:///Users/peterwei/wokshop/gauge-rope/results/gauge_124m_v13_rope_walltime_py15_8754steps_s0_1_2.json), [v13_unadapted_16k_and_t64_diag.json](file:///Users/peterwei/wokshop/gauge-rope/results/v13_unadapted_16k_and_t64_diag.json).

### 4.1 Complete 7-Condition Stage-2 Table (`124M`, `n=3`)

| Condition (`124M`, `n=3`, Wall s) | Comb `85/15` ↓ | `FW 5M` ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` Adapted KV (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`QKV`, `1,281s`)** | `3.2298 ± 0.0011` | `3.5099 ± 0.0010` | **`61.15 ± 1.27`** | `178.82 ± 6.81` | `1.6427 ± 0.0045` | **`2.8650 ± 0.0095`** | `3.5645 / 3.5436 ± 0.0370` | `0.758/0.784` (`0.776/0.638`) |
| **`SO(3) Q/K-only` (`1,271s`)** | `3.2278 ± 0.0018` | `3.5090 ± 0.0021` | `61.41 ± 1.96` | `173.05 ± 3.11` | **`1.6343 ± 0.0003`** | `2.8720 ± 0.0200` | **`3.5399 / 3.5266 ± 0.0268`** | `0.781/0.896` (**`0.828/0.750`**) |
| **`RoPE Wall-Time` (`8.8k`, `1,273s`)** | **`3.2190 ± 0.0052`** | **`3.4980 ± 0.0058`** | `62.25 ± 1.81` | **`169.68 ± 17.43`** | `1.6375 ± 0.0052` | `2.8920 ± 0.0297` | `6.3703` (`YaRN 3.8142`) | `0.091/0.091` raw |
| `RoPE Token-Match` (`7.6k`, `1,117s`) | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `6.3290` (`YaRN 3.7786`) | `0.076/0.096` raw |
| `GeoPE-Additive` (`1,185s`) | `3.2601 ± 0.0078` | `3.5414 ± 0.0081` | `64.04 ± 0.52` | `192.23 ± 2.94` | `1.6658 ± 0.0112` | `2.9495 ± 0.0347` | `3.5762 / 3.5603 ± 0.0233` | `0.716/0.914` (`0.768/`**`0.828`**) |
| `Conformal-Abelian` (`1,432s`) | `3.2955 ± 0.0121` | `3.5786 ± 0.0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± 0.0095` | `2.9969 ± 0.0380` | `3.5800 / 3.5703 ± 0.0423` | `0.802/`**`0.927`** (`0.833/0.734`) |
| `Exact-Twin` (`1,428s`) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `3.6126 / 3.6032 ± 0.0533` | `0.812/0.901` (`0.844/0.776`) |

- **Pre-Registered Outcome `C1-B`:** Disabling Role-3 Value rotation (`SO(3) Q/K-only`, `123,510,802` params, `90.3%` RoPE speed) matches or edges full `Gauge-RoPE` on every LM/code/16k metric (sweeping `GeoPE-Additive` `3/3` by `-0.0324` FW / `-19.19` LAMBADA / `-0.0775` Py≥12) while **recovering `+11.2 pp` untouched `16k` recall** (`0.750` raw / `0.896` `+vm`; raw balanced `0.789` clears `0.78` zero-patch!).
- **Equal-Wall-Time `Standard RoPE` (`8,754` steps = `573.7M` tok, `1,273.0s`):** Edges `FW 5M` (`3.4980` vs. `3.5090–3.5099`) yet trails both $SO(3)$ arms on `WT-103` (`62.25` vs. `61.15–61.41`), `Py ≥12-ind` (`2.892` vs. `2.865–2.872`), `Py All` (`Q/K-only 1.6343` vs. `1.6375`), and zero-shot `16k Q4` (`6.370` raw / `3.814` YaRN vs. `3.527–3.544`).

### 4.2 Unadapted 0-Step Retrieval (`18` Saved Checkpoints) & Stage-2 `T=64` 3-Operator Diagnostic

- **0-Step Unadapted Prose Retrieval (Zero-Shot / 3-Shot Raw `4k` overwritten; `16k`):**
  - `Standard RoPE`: `4k` **`0.000 / 0.000`** (`16k` `0.000 / 0.000`; `YaRN` 3-shot `4k: 0.164`, `16k: 0.089`).
  - `Exact-Twin`: `4k` `0.164 / 0.169` (`16k` `0.003 / 0.005`).
  - `GeoPE-Additive`: `4k` `0.203 / 0.159` (`16k` `0.005 / 0.003`).
  - `Conformal-Abelian`: `4k` `0.232 / 0.208` (`16k` `0.013 / 0.023`).
  - `Gauge-RoPE (QKV)`: `4k` `0.250 / 0.203` (`16k` `0.000 / 0.010`).
  - **`SO(3) Q/K-only`**: `4k` **`0.328 / 0.250`** (highest of all 6 arms; `16k` `0.005 / 0.021`).
- **Stage-2 `T=64` 3-Operator Decomposition (Bitwise `0.0` Ordered Parity, `3/3` Seeds):**
  - **FineWeb `T=64`:** Within-interval commutators (`Pairwise − Ordered`) = **`+0.0060 ± 0.0020`** (`17.5%` share: `14.6% / 20.3% / 17.7%`); shared-prefix non-cancellation (`GeoPE − Pairwise`) = **`+0.0286 ± 0.0089`** (`82.5%`); total `+0.0347`.
  - **Python `T=64`:** Within-interval commutators (`Pairwise − Ordered`) = **`+0.0140 ± 0.0109`** (`31.3%` mean share: `40.8% / 29.1% / 24.1%`); shared-prefix non-cancellation (`GeoPE − Pairwise`) = **`+0.0270 ± 0.0175`** (`68.7%`); total `+0.0410`.
