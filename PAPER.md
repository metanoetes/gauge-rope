# Non-Abelian Graded-Fiber Gauge Attention: Exact $SO(3)\oplus 1$ Parallel Transport Inside Unmodified FlashAttention

> **Release `v1.3` (`2026-12-28`):** Refocused mechanism, complexity-theory, and hardware-feasibility manuscript incorporating our complete `v1.3` mechanistic, factorial, and theoretical closure (`162` matched Stage-1 models including the learned $A_5$ icosahedral representation & Sharpness-vs-Readout autopsy, exact $O(T^2)$ `Pairwise-Additive`, `PaTH`, `DeltaProduct(2)+NoPE`, `GDN+NoPE` on $S_5$, and order-2 `a5_double_swap`; Stage-2 7-condition 3-seed `124M` factorial including `SO(3) Q/K-only`, Equal-Wall-Time `Standard RoPE`, 0-step unadapted retrieval, `T=64` 3-operator decomposition, and corrected `I2a` recovery; Stage-4 `1.25B` GQA `d_head = 128` H100 training, symmetric fused `T=1` Triton decode, and `64k` precision audit; plus exploratory Stage-3 `v1.4/v1.5` and our full `PASS / FAIL / WAIVER` Pre-Registration Scorecard in Appendices C & D). Every table cell is populated verbatim from committed raw JSON artifacts.

---

## Abstract

Standard rotary and Abelian positional mechanisms ($U(1) \cong SO(2)$) restrict Softmax attention to commutative relative phases, while recurrent state-tracking architectures trade associative memory for sequential matrix state. We introduce **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, embedding exact $SO(3)\oplus 1$ parallel transport—via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) and an $O(T)$ Lie-algebra backward pass—directly into **100% unmodified SDPA / FlashAttention** with write-once KV caches and $O(T)$ memory. Partitioning attention heads into **Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$**, and **head-pure zero-base $SO(3)\oplus 1$** roles yields three findings across mechanism, language-modeling, and hardware scales:

1. **Learned Icosahedral Geometry & Covariant Value Transport (Stage 1, `162` matched models):** Under matched `2,500`-step budgets on the non-solvable group $A_5$, *both* `Gauge-RoPE` (`QKV+Out`, `L192 = 0.997`) and non-Abelian `SO(3) Q/K-only` (`L192 = 0.013`) spontaneously discover the exact 60-element icosahedral irreducible representation $\rho_+: A_5 \hookrightarrow SO(3)$ (`0.31°` / `0.60°` mean error, `3,600/3,600` exact Cayley products across `6/6` runs). Autopsies reveal that covariant Value transport acts as a decisive optimization and readout inductive bias resolving a *Sharpness-vs-Readout antagonism* (`91% → 45%` `START` mass and `+11.3 → +7.9` logit margin vs. `22% → 3%` $O(1/L)$ dilution and `+7.2 → -14.4` collapse in `Q/K-only`), outperforming $O(T^2)$ prefix-canceling `Pairwise-Additive` (`0.014`), `PaTH` (`0.020`), `GDN+NoPE` (`0.015`, which achieves `1.000` on $S_5$), and 2-reflection `DeltaProduct(2)+NoPE` (`0.833` at $L_{96} \to 0.302$ at $L_{192}$).
2. **Controlled `124M` Factorial & Head-Allocation Law (Stage 2, `500.04M` tok, `7` conditions × `3` seeds):** A factorial decomposition isolates conformal stability (`5.7×` SD cut), `15` invariant $v_0$ lanes (`-0.0371` nats), shared-prefix cancellation vs. within-interval commutators (`T=64` diagnostic: `17.5%` FineWeb / `31.3%` Python pure commutators), and covariant Value rotation. Crucially, **`SO(3) Q/K-only`** matches full `Gauge-RoPE` on LM/code (`FW 5M` `3.5090` vs. `3.5099`; sweeping byte-identical `GeoPE-Additive` `3/3` by `-0.0324` FW / `-0.0775` Py ≥12-ind) while eliminating the Value-rotation recall penalty (`+11.2 pp` untouched `16k` recall: `0.750` raw / `0.896` `+vm`; `0.789` raw balanced vs. `Gauge-RoPE` `0.638 / 0.784`). Under equal H100 wall time (`8,754` steps), `Standard RoPE` edges `FW 5M` (`3.4980`) while trailing both $SO(3)$ arms on `WT-103`, deep Python indentation, and `16k` extrapolation (`6.370` raw / `3.814` YaRN vs. `3.527–3.544`).
3. **`1.25B` GQA H100 Systems (Stage 4):** Micro-tiled `Gauge-RoPE` achieves `85.9%–92.5%` of GQA RoPE training speed (`4k–16k`), `88.0%–95.8%` symmetric fused `T=1` `CUDAGraph` decode vs. fused GQA RoPE, `0.0634°` drift / `4.0e-6` backward error vs. `fp64` at `64k`, and `0.999664` cosine under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` KV memory). Exploratory real-BPE transfer and our full pre-registration audit appear in Limitations and Appendices.

---

## 1. Introduction & Core Mechanism

Standard RoPE applies a commutative $U(1) \cong SO(2)$ frame $R(\theta_t)$ to queries and keys so inner products depend only on relative phase $R(\theta_t)^\top R(\theta_s) = R(\theta_t - \theta_s)$. Under standard complexity assumptions ($\mathsf{TC}^0 \neq \mathsf{NC}^1$), fixed-depth Softmax Transformers fall in $\mathsf{TC}^0$ and fail to extrapolate non-solvable group word problems such as $A_5$ ($\mathsf{NC}^1$-complete by Barrington's theorem), whereas recurrent linear-attention models (`GDN`, `DeltaProduct`) trade associative recall for fixed-width recurrent state.

Replacing $SO(2)$ on dedicated head fibers with an **input-dependent orthogonal representation $T_{G_t} \in SO(3)\oplus 1$** generated by the causal left product $G_t = U_t U_{t-1} \cdots U_1 \in SU(2)$ via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_t/2)$ (`quat_cayley2`, $[1/1]$ Padé, $\kappa \equiv 1.0$; adjoint $SO(3)$ image $\mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}_t]_\times/2)^2$) yields exact **relative non-Abelian gauge invariance** inside 100% unmodified dot-product attention:
$$\langle T_{G_t^*} q_t,\, T_{G_s^*} k_s \rangle = \langle q_t,\, T_{G_t G_s^*} k_s \rangle, \qquad G_t G_s^* = U_t U_{t-1}\cdots U_{s+1},$$
optionally paired with **covariant value transport** $y_t = T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts}\, T_{G_s^*} v_s\right) = \sum_{s \le t} \alpha_{ts}\, T_{G_t G_s^*} v_s$ (toggled off in `Q/K-only` mode). Because $T_{G_s^*} k_s$ and $T_{G_s^*} v_s$ depend *only* on position $s$, the KV cache remains strictly write-once and immutable, attention remains 100% unmodified `F.scaled_dot_product_attention`, composition runs in $O(T)$ work / $O(\log T)$ parallel scan depth, and backward uses an exact $O(T)$ reverse cumsum in $\mathfrak{su}(2)$ (`< 4.0e-6` rel err vs. `fp64` at `64k`).

**Three Theoretical Clarifications:**
1. **Learnability vs. Expressivity (`Q/K`-only):** Under ideal real arithmetic with hard-coded icosahedral generators and zero decay, a constructive 3-head `Q/K`-only network can represent $A_5$ via $O(1/L)$ softmax-weight perturbations against a uniform reference head (zero Value rotation). Covariant Value transport is thus a **learnability / readout-margin inductive bias** that turns $O(1/L)$ weight perturbations into an $O(1)$ isometric vector rotation $T_{G_t} v_{\text{START}}$.
2. **Single-Layer ADE vs. Multilayer Semidirect Cascades:** $S_5 \not\subset SO(3)$ bounds a *single faithful $SO(3)$ representation*; a multilayer network can in principle express $S_5 \cong A_5 \rtimes C_2$ via a 2-layer cascade (parity + conjugated even moves, cf. Lie-SSMs, `arXiv:2610.00329`).
3. **What `GeoPE-Additive` Isolates:** Because $\exp(A+B)\exp(-A) \neq \exp(B)$ (`62.35°` 1-step suffix departure on perpendicular $90^\circ$ rotations), comparing `Gauge-RoPE` vs. `GeoPE-Additive` jointly tests exact shared-prefix cancellation, within-interval ordering, and optimization geometry—disentangled directly below via exact $O(T^2)$ prefix-canceling `Pairwise-Additive` $H_{t,s} = \exp(\sum_{j=s+1}^t \log U_j)$.

---

## 2. Stage 1: Learned Icosahedral Geometry, Readout Collapse, & Complete Architectural Wedge (`162` Models)

### 2.1 Mechanistic Autopsy: Both `QKV` and `Q/K`-Only Discover Exact $\rho_+: A_5 \hookrightarrow SO(3)$ (`V13-B1`)

Under a strictly matched `2,500`-step capped-decay protocol (`83,036` params, `d_ff = 116`, `n_eval = 1,024`, seeds `{0, 1, 2}`), extracting learned per-move Layer-0 step rotations across 64 random prefixes and aligning by orthogonal Procrustes $Q \in O(3)$ across all 60 group elements reveals:
- **`Gauge-RoPE` (`QKV+Out`, `L16/48/96/192 = 1.000 / 1.000 / 1.000 / 0.997`):** Learns exact $\rho_+$ (`s0` angles `[0.07°, 119.88°, 119.90°, 119.80°, 71.92°, 71.96°]`), 60-element mean error **`0.22° / 0.45° / 0.25°`** (`0.31°`), prefix dispersion `≤ 0.047°`, **`3,600/3,600`** exact Cayley hits (`3/3`). Layer-0 `START` attention mass stays anchored (**`91.0% → 77.8% → 65.2% → 44.5%`**), sustaining positive classifier logit margin (**`+11.34 → +10.76 → +9.74 → +7.88`**).
- **`SO(3) Q/K-only` (`L16/48/96/192 = 0.999 / 0.221 / 0.021 / 0.013`):** Also spontaneously discovers exact $\rho_+$ (`s0` angles `[0.48°, 120.20°, 120.04°, 119.94°, 72.07°, 72.07°]`), 60-element mean error **`0.47° / 0.67° / 0.65°`** (`0.60°`), prefix dispersion `≤ 0.006°`, **`3,600/3,600`** exact Cayley hits (`3/3`). Because unrotated $V$ yields a constant vector when attention concentrates on `START`, `Q/K-only` is trapped by a **Sharpness-vs-Readout antagonism**: `START` mass remains diffuse (`21.6%` at `L16`), dilutes as $O(1/L)$ (`10.4% → 6.0% → 3.1%`), and crashes logit margin from **`+7.19 → -4.31 → -13.75 → -14.38`**.

### 2.2 Complete Matched Wedge (`V13-B2`, `V13-B3`, & Prior Baselines)

| Arm (`d=64, L=2, H=4`, `3–5` Seeds) | `a5_comp` `L96 / L192` | Pure MQAR `K60` | `a5_mqar` `K16 / K60` | `s4_mqar` `K16 / K24` | `dyck2` `L96 / L160` | `pole` `U32` | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| `cope_baseline` (NeurIPS '24) | `0.017 / 0.018` | `0.947` | `0.105 / 0.047` | — | — | — | — |
| `liere_1d` (`LieRE`, ICML '25) | `0.018 / 0.017` | `0.308` | `0.102 / 0.041` | — | — | — | — |
| `so3_rope_static` (`SO(3)-RoPE`/`QuatRoPE`) | `0.014 / 0.016` | `0.584` | `0.105 / 0.049` | — | — | — | — |
| `geope_additive_qkv` (`GeoPE`, full `QKV`) | `0.017 / 0.013` | `0.801` | `0.091 / 0.038` | — | — | — | — |
| **`pairwise_additive_qkv`** ($O(T^2)$ prefix-canc.) | `0.018 / 0.014` *(ID `.162`)* | — | — | — | — | — | — |
| **`path_attn_qk`** (`PaTH`, NeurIPS '25) | `0.018 / 0.020` *(ID `.085`)* | — | — | — | — | — | — |
| `graded_so3_qk_only` (Scan, `Q/K` only) | `0.021 / 0.013` *(ID `.999`)* | `0.807` | `0.114 / 0.044` | — | — | — | — |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.502` | `0.119 / 0.049` | `0.423 / 0.396` | — | — | `0.948 / 0.801` |
| `gdn_attn_head` (`2:2 RoPE`) | `0.071 / 0.015` | `0.252` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | `0.996 / 0.941` |
| `gdn_nope_layer` (`1:1 NoPE`) | `0.014 / 0.018` | **`0.983`** | `0.107 / 0.051` | `0.712 / 0.696` | — | — | `0.414 / 0.287` |
| `gdn_nope_head` (`2:2 NoPE`) | `0.034 / 0.015` | **`0.991`** | `0.108 / 0.054` | `0.396 / 0.389` | — | — | **`1.000 / 0.965`** |
| **`deltaproduct2_nope_layer`** (`1:1`, $n_h=2$) | `0.376 / 0.096` | — | — | — | — | — | `0.999 / 0.954` |
| **`deltaproduct2_nope_head`** (`2:2`, $n_h=2$) | `0.833 / 0.302` | — | — | — | — | — | **`1.000 / 0.961`** |
| **`Gauge-RoPE` (`SO(3)`, `QKV+Out`)** | **`1.000 / 0.997`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `graded_so2_so3_larmor` ($\boldsymbol{\omega}_{\text{base}} \neq 0$) | `0.999 / 0.938` | `0.881` | `0.985 / 0.800` | — | — | — | — |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | — | `0.988 / 0.956` | `0.818` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` |

- **Generator-Order Control (`a5_double_swap`):** Generating $A_5$ via five order-2 double transpositions ($180^\circ$ involutions) flips the hierarchy: `deltaproduct2_nope_layer` jumps to **`0.920 / 0.503`** (`L96 / L192`, ID `1.000`), whereas rank-1 `gdn_nope_layer` (`0.021`), `path_attn_qk` (`0.021`), and `Gauge-RoPE` (`L16 = 0.566`, `L96 = 0.018`, stalling before the $\|\boldsymbol{\omega}\| = 2$ Cayley equator) fail OOD.
- **Head-Purity Ablation:** 100% head-pure $SO(3)$ adds **`+8.9 pp`** on joint $K=60$ $A_5$+MQAR (`0.623 → 0.712`) and cuts seed SD **`2.4×`** (`6×` on pure MQAR), directly motivating Layout C.

---

## 3. Stage 2: `124M` 7-Condition Factorial, Wall-Time Control, Unadapted Retrieval, & Causal Autopsy (`3` Seeds)

Six token-matched arms (`7,630` steps = `500.04M` tok, `~4` tok/param, `85%` FineWeb-Edu + `15%` Python) plus a seventh **equal-wall-time `Standard RoPE`** arm (`8,754` steps = `573.70M` tok, `1,273.0s` vs. `Gauge-RoPE` `1,281.3s` and `SO(3) Q/K-only` `1,271.1s`):

| Condition (`124M`, `n=3`, Wall s) | Comb `85/15` ↓ | `FW 5M` ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` Adapted KV (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` (`QKV`, `1,281s`)** | `3.2298 ± 0.0011` | `3.5099 ± 0.0010` | **`61.15 ± 1.27`** | `178.82 ± 6.81` | `1.6427 ± 0.0045` | **`2.8650 ± 0.0095`** | `3.5645 / 3.5436 ± 0.0370` | `0.758/0.784` (`0.776/0.638`) |
| **`SO(3) Q/K-only` (`1,271s`)** | `3.2278 ± 0.0018` | `3.5090 ± 0.0021` | `61.41 ± 1.96` | `173.05 ± 3.11` | **`1.6343 ± 0.0003`** | `2.8720 ± 0.0200` | **`3.5399 / 3.5266 ± 0.0268`** | `0.781/0.896` (**`0.828/0.750`**) |
| **`RoPE Wall-Time` (`8.8k`, `1,273s`)** | **`3.2190 ± 0.0052`** | **`3.4980 ± 0.0058`** | `62.25 ± 1.81` | **`169.68 ± 17.43`** | `1.6375 ± 0.0052` | `2.8920 ± 0.0297` | `6.3703` (`YaRN 3.8142`) | `0.091/0.091` raw |
| `RoPE Token-Match` (`7.6k`, `1,117s`) | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `6.3290` (`YaRN 3.7786`) | `0.076/0.096` raw |
| `GeoPE-Additive` (`1,185s`) | `3.2601 ± 0.0078` | `3.5414 ± 0.0081` | `64.04 ± 0.52` | `192.23 ± 2.94` | `1.6658 ± 0.0112` | `2.9495 ± 0.0347` | `3.5762 / 3.5603 ± 0.0233` | `0.716/0.914` (`0.768/`**`0.828`**) |
| `Conformal-Abelian` (`1,432s`) | `3.2955 ± 0.0121` | `3.5786 ± 0.0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± 0.0095` | `2.9969 ± 0.0380` | `3.5800 / 3.5703 ± 0.0423` | `0.802/`**`0.927`** (`0.833/0.734`) |
| `Exact-Twin` (`1,428s`) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `3.6126 / 3.6032 ± 0.0533` | `0.812/0.901` (`0.844/0.776`) |

- **Outcome `C1-B` Hybrid Head-Allocation Law:** `SO(3) Q/K-only` (`123,510,802` params, `90.3%` RoPE speed) matches or edges full `Gauge-RoPE` on LM/code/extrapolation (sweeping `GeoPE-Additive` `3/3` on every metric) while **recovering `+11.2 pp` raw (`75.0%`, `78.9%` raw balanced — clearing `78%` zero-patch!) and `+11.2 pp` `+vm` (`89.6%`, `3/3`) untouched `16k` recall**.
- **Unadapted 0-Step Retrieval (`18` checkpoints):** At `T=4k` raw (zero-shot / 3-shot), `Standard RoPE = 0.000 / 0.000`, `GeoPE-Additive = 0.203 / 0.159`, `Gauge-RoPE = 0.250 / 0.203`, and **`SO(3) Q/K-only = 0.328 / 0.250`**. At `T=16k`, all 6 `124M` base arms fall to `0.00–0.03` unadapted, explaining why 400-step frozen-clock backbone adaptation (`98.87%` trainable) is needed at `16k`.
- **Stage-2 `T=64` 3-Operator Split & Corrected `I2a` Recovery:** On identical learned $\boldsymbol{\omega}_t$ at `T=64`, within-interval commutators contribute `+0.0060` (`17.5%`) on FineWeb and `+0.0140` (`31.3%`; `40.8%` on `s0`) on Python, while exact shared-prefix cancellation contributes `+0.0286` (`82.5%`) / `+0.0270` (`68.7%`). In the `+1,000`-step recovery study (`modal_v11_recovery.py`, `so3_mode="rank1_proj"` = **`I2a`**), **`91.29% ± 3.08%`** of the `I2a` shock (`+0.1016`) heals while the `1.31M` monitoring gap is **still declining monotonically** (`+0.01223 → +0.00997 → +0.00870 → +0.00833`), leaving a step-1,000 residual of `+0.0082 ± 0.0006` `FW 5M` (fixed-weight `B=2,000` chunk bootstrap `p < 5e-4`; across-seed sign test `p = 0.25`).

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

See [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) (Sections 7–8 and Appendices A–E) and [`results/SUMMARY_V13_MECHANISTIC_CLOSURE.md`](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md) for expanded Related Work (including **PaTH**, **Godavarti 2026**, and **Lie-SSMs**), per-seed tables, the full exploratory Stage-3 real-BPE transfer record (`v1.4` confirmatory `0/4` `FAIL`; `v1.5` post-waiver `0/3` passing all 4 criteria, exploratory `2/3` OOD `85.2%/77.0%` vs. `0/3` `Twin`/`RoPE`), and the complete multi-wave `PASS / FAIL / WAIVER` Pre-Registration Scorecard.
