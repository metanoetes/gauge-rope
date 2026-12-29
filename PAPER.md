# Non-Abelian Graded-Fiber Gauge Attention: Representation Learning, Readout Accessibility, and Long-Horizon Drift Inside Unmodified FlashAttention

> **Release `v1.4` (`2026-12-28`):** Recentered mechanistic, factorial, and hardware-feasibility manuscript incorporating our complete `v1.4` causal readout, long-horizon drift (`L = 16..4,096`), and unified 4-role hybrid closure (`177` matched Stage-1 models including zero-leakage `L=16`-calibrated pre-attention probes, 2×3 causal generator substitution & cross-swap double dissociation, diffusive $O(\sqrt{L})$ vs. ballistic $O(L)$ drift stress tests through `L=4,096`, completed `6,000`-step joint $A_5$+MQAR for `PaTH`, `DeltaProduct(2)+NoPE`, and `graded_4role_hybrid`; Stage-2 8-condition 3-seed `124M` factorial including the unified **4-Role Hybrid** [`2V+8Ab+1 Slow QKV+1 Fast Q/K`], adapted `16k` Static/Dynamic YaRN in Table 2, 0-step unadapted retrieval across all `21` checkpoints, and unconfounded frozen-stream & single-layer `T=64` diagnostics; Stage-4 `1.25B` GQA H100 training, symmetric fused `T=1` Triton decode, and `64k` precision audit; plus exploratory Stage-3 `v1.4/v1.5` and our full `PASS / FAIL / WAIVER` Pre-Registration Scorecard in Appendices C & D). Every table cell is populated verbatim from committed raw JSON artifacts.

---

## Abstract

When sequence models fail to extrapolate algorithmic state over long horizons, is the failure caused by failing to learn the representation, accumulating geometric drift, or losing readout access to an intact internal computation? We investigate this question via **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, embedding exact $SO(3)\oplus 1$ parallel transport—via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) and an $O(T)$ Lie-algebra backward pass—directly into **100% unmodified SDPA / FlashAttention** with write-once KV caches and $O(T)$ memory. Across mechanism, language-modeling, and hardware scales, our experiments establish three findings:

1. **Representation vs. Readout Double Dissociation & Three-Regime Phase Diagram (Stage 1, `177` matched models):** Under matched `2,500`-step training on non-solvable $A_5$, *both* `Gauge-RoPE` (`QKV+Out`, `L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) spontaneously learn sub-degree approximate icosahedral representations (`0.31° / 0.60°` mean error across 60 elements, max `<= 1.44° << 12°` Cayley-table threshold). Direct causal interventions separate three failure regimes through `L = 4,096`:
   - *(i) Readout accessibility (`L = 16 → 192`):* when `Q/K-only`'s classifier collapses (`1.6%` at `L192`), an `L16`-calibrated frozen pre-attention probe decodes its Layer-0 holonomy at **`100.0%` through `L=512`** (`96.9%` at `L=2k`); `0.000°` exact $I_{60}$ generators give `0.0 pp` recovery on `Q/K-only` (`1.6%`), whereas cross-swapping `Q/K-only`'s *own imperfect learned generators* into `Gauge-RoPE`'s frozen covariant readout yields **`99.7%` at `L192`** (`3/3`).
   - *(ii) Diffusive vs. ballistic drift (`L = 192 → 1k`):* random words drift diffusively as $O(\sqrt{L})$ (`0.73° → 11.7°`, `100%` probe at `L=4k`), whereas coherent repetition drifts ballistically as $O(L)$ (`repeat_order3` crashes to `43.5%` at `L192` and `1.9%` at `L510`, rescued `+55.2 / +72.0 pp` by exact generators).
   - *(iii) Softmax `START` dilution (`L = 512 → 4k`):* random-word decay past `L=192` matches exact generators within `< 1 pp` (`79.5%` vs. `80.4%` at `L512`; `5.7%` vs. `6.3%` at `L4k`) as $\alpha_{t,0}$ drops `90.2% → 3.6%`.
   On completed `6,000`-step joint $A_5$+MQAR, `Gauge-RoPE` (`0.962/0.804`) outperforms `PaTH` (`0.093/0.040`), `GDN+NoPE` (`0.108/0.054`), and `DeltaProduct(2)+NoPE` (`0.733/0.469` layer / `0.103/0.050` head).
2. **Role-Specialization Hypothesis at `124M` (Stage 2, `8` conditions × `3` seeds, `500.04M` tok):** A unified **4-Role Hybrid** (`2V + 8Ab + 1 Slow QKV + 1 Fast Q/K`, `123,510,802` params) matches `FW 5M` (`3.5115` vs. `3.5099/3.5090`), sets the best deep Python indentation NLL across all 8 conditions (**`2.8582`**), retains isotropic 3D rotation (`slow_jk/i = 1.025`), and lifts `16k` untouched recall **`+19.8 pp` raw / `+15.9 pp` `+vm`** over `Gauge-RoPE` (`83.6% / 94.3%` vs. `63.8% / 78.4%`, with an overwritten-recall trade-off vs. `Q/K-only` and oracle Static YaRN). Unconfounded frozen-stream and single-layer `T=64` perturbations confirm `18%–21%` (FineWeb) / `29%–30%` (Python) within-interval commutator+cocycle sensitivity (`>95%` of Python `s0/s1` signal in Layer 0).
3. **`1.25B` GQA H100 Systems (Stage 4):** Micro-tiled `Gauge-RoPE` achieves `85.9%–92.5%` of GQA RoPE training speed (`4k–16k`), `88.0%–95.8%` symmetric fused `T=1` `CUDAGraph` decode, `0.0634°` drift / `4.0e-6` backward error vs. `fp64` at `64k`, and `0.999664` cosine under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` KV memory).

---

## 1. Core Mechanism & Theoretical Scope

Replacing $SO(2)$ on dedicated head fibers with an **input-dependent orthogonal representation $T_{G_t} \in SO(3)\oplus 1$** generated by the causal left product $G_t = U_t U_{t-1} \cdots U_1 \in SU(2)$ via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_t/2)$ (`quat_cayley2`, $[1/1]$ Padé, $\kappa \equiv 1.0$; adjoint $SO(3)$ image $\mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}_t]_\times/2)^2$) yields exact **relative non-Abelian gauge invariance** inside 100% unmodified dot-product attention:
$$\langle T_{G_t^*} q_t,\, T_{G_s^*} k_s \rangle = \langle q_t,\, T_{G_t G_s^*} k_s \rangle, \qquad G_t G_s^* = U_t U_{t-1}\cdots U_{s+1},$$
with a CTA-uniform per-head toggle for **covariant value transport** $y_t = T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts}\, T_{G_s^*} v_s\right) = \sum_{s \le t} \alpha_{ts}\, T_{G_t G_s^*} v_s$. Because $T_{G_s^*} k_s$ and $T_{G_s^*} v_s$ depend *only* on position $s$, the KV cache remains strictly write-once and immutable, attention remains 100% unmodified `F.scaled_dot_product_attention`, composition runs in $O(T)$ work / $O(\log T)$ parallel scan depth, and backward uses an exact $O(T)$ reverse cumsum in $\mathfrak{su}(2)$ (`< 4.0e-6` rel err vs. `fp64` at `64k`).

**Four Theoretical Clarifications:**
1. **Readout Inductive Bias vs. Expressivity (`Q/K-only`):** Under ideal real arithmetic with hard-coded icosahedral generators and zero decay, a constructive 3-head `Q/K-only` layer can represent $A_5$ via $O(1/L)$ softmax-weight perturbations against a uniform reference head. Covariant Value transport converts $O(1/L)$ weight perturbations into an isometric rotation $T_{G_t} v_{\text{START}}$, though its attention-weighted contribution $\alpha_{t,0} T_{G_t} v_{\text{START}}$ still scales with $\alpha_{t,0}$.
2. **Approximate Representation & the `< 12°` Cayley Threshold:** Distinct rotations of $I_{60} \subset SO(3)$ are separated by $\ge 72^\circ$; by the triangle inequality, any max element error $\epsilon < 12^\circ$ guarantees `3,600/3,600` nearest-neighbor Cayley hits on shortest words. Sub-degree angular residuals (`0.31° / 0.60°`) and long-horizon drift curves (`L = 16..4,096`) are therefore the diagnostic precision metrics.
3. **Single-Layer ADE vs. Multilayer Cascades:** $S_5 \not\subset SO(3)$ bounds a single faithful $SO(3)$ representation; a multilayer network can in principle express $S_5 \cong A_5 \rtimes C_2$ via a two-layer semidirect cascade (cf. Lie-SSMs, `arXiv:2610.00329`).
4. **Prefix Cancellation, Commutators, & Cocycle Consistency:** Because `Pairwise-Additive` $H_{t,s} = \exp(\sum_{j=s+1}^t \log U_j)$ drops within-interval ordering *and* breaks cocycle composition $G_{t,s}G_{s,r} = G_{t,r}$, comparing `Pairwise-Additive` vs. `Ordered` measures the joint effect of within-interval non-commutativity and transport consistency.

---

## 2. Centerpiece Discovery: Causal Readout Isolation, Three-Regime Drift/Dilution, & Stage-1 Wedge (`177` Models)

### 2.1 Zero-Leakage Pre-Attention Decoding (`V14-M1`) & 2×3 Causal Double Dissociation (`V14-M2`)

Under strictly matched `2,500`-step training (`83,036` params, `batch 64`, `lr_max = 3.5e-3`, `3` seeds), *both* `Gauge-RoPE` (`0.31°` mean err, max `0.94°`) and `SO(3) Q/K-only` (`0.60°` mean err, max `1.44°`; seed 2 spontaneously discovers *both* outer-automorphism irreps $\rho_-$ [`144°`] and $\rho_+$ [`72°`] in Layer 0) learn sub-degree approximate icosahedral representations. Calibrating a frozen pre-attention linear probe (`nn.Linear(9, 60)`) strictly at `L=16` (`1.000` val acc on `6/6`) and intervening on Layer-0 step rotations while holding downstream weights frozen yields a clean double dissociation:

| Host Model (Frozen Downstream) | Mode / Probe | `L=16` | `L=48` | `L=96` | **`L=192`** | `L=512` | `L=1,024` | `L=2,048` | `L=4,096` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE`** | Live classifier (err) | `1.000` (`0.7°`) | `1.000` (`1.3°`) | `1.000` (`1.8°`) | **`0.999`** (`2.5°`) | `0.795` (`4.1°`) | `0.484` (`5.9°`) | `0.195` (`8.3°`) | `0.057` (`11.7°`) |
| **`Gauge-RoPE`** | $L_{16}$ frozen pre-attn probe | `1.000` | `1.000` | `1.000` | **`1.000`** | `1.000` | `1.000` | `1.000` | **`1.000`** |
| **`Gauge-RoPE`** | `exact_sub_aligned` (`0.00°`) | `1.000` | `1.000` | `1.000` | **`1.000`** | `0.804` | `0.494` | `0.198` | `0.063` |
| **`Gauge-RoPE`** | **`cross_swap` (`Q/K`'s gen)** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.997`** (`6.5°`) | **`0.754`** | `0.423` | — | — |
| `SO(3) Q/K-only` | Live classifier (err) | `0.999` (`1.9°`) | `0.227` (`3.3°`) | `0.018` (`4.5°`) | `0.016` (`6.5°`) | `0.015` (`10.6°`) | `0.016` (`15.3°`) | `0.023` (`21.7°`) | `0.031` (`31.8°`) |
| `SO(3) Q/K-only` | **$L_{16}$ frozen pre-attn probe** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`0.995`** | **`0.969`** | `0.724` |
| `SO(3) Q/K-only` | `exact_sub_aligned` (`0.00°`) | `0.999` | `0.223` | `0.018` | **`0.016`** | `0.016` | `0.016` | `0.023` | `0.031` |
| `SO(3) Q/K-only` | `cross_swap` (`Gauge`'s gen, `s0,s1` $\rho_+$) | `0.998` | `0.161` | `0.016` | **`0.019`** | `0.018` | `0.020` | — | — |

- **Three-Regime Long-Horizon Phase Diagram (`V14-M3`, through `L = 4,096`):**
  1. **Readout accessibility (`L=16 → 192`):** `Q/K-only` holds `100.0%` internal accuracy while its classifier collapses (`1.6%`, best-head `START` mass `21.6% → 3.2%`, two-head avg `18.6% → 2.5%`); `Gauge-RoPE` anchors `START` (`91.0% → 44.5%` best-head; `61.9% → 29.1%` two-head avg).
  2. **Diffusive $O(\sqrt{L})$ vs. Ballistic $O(L)$ drift (`L=192 → 1,024`):** Random words cancel step bias diffusively ($0.73\sqrt{L/16} = 11.7^\circ$ at `L=4,096`). Coherent repetition adds bias linearly: `repeat_order3` crosses the `36°` Voronoi boundary at `L=192` (`37.2°`), crashing live `Gauge-RoPE` to **`43.5%` (`L192`) / `1.9%` (`L510`)** (and live pure `g_3^{192}` fails `2/3` seeds), rescued **`+55.2 / +72.0 pp`** to **`98.7% / 73.9%`** by exact $I_{60}$ generators (`+49.2 pp` on `repeat_order5`, `+34.4 pp` on `alt_inverse_g4g5`, `+21.7 pp` on `periodic_comm_g1g3` at `L~512`).
  3. **Softmax `START` dilution (`L=512 → 4,096`):** On random words, `Gauge-RoPE (live)` and `exact_sub_aligned` (`0.000°` drift) overlap within `< 1 pp` through `L=4,096` as `START` mass $\alpha_{t,0}$ drops `90.2% → 3.6%` (`62.0% → 2.4%` two-head avg).

### 2.2 Complete Matched Wedge & Completed Joint $A_5$+MQAR (`V13-B3` + `V14-M4`)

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

- **Generator-Order Control (`a5_double_swap`) & `PREREG_V13` Erratum:** Order-2 double transpositions flip the hierarchy (`deltaproduct2_nope_layer` `0.920 / 0.503` vs. `Gauge-RoPE` `0.018`, stalling before the $\|\boldsymbol{\omega}\| = 2$ equator). *Erratum:* `PREREG_V13_MECHANISTIC_CLOSURE.md` misprinted two prose generator tuples (closure size 10), whereas `gauge_rope/tasks.py`—already committed at `e00acf1` prior to all `v1.3` results—generated all 60 elements of $A_5$.

---

## 3. Stage 2: `124M` 8-Condition Factorial, Unified 4-Role Hybrid (`V14-C1`), & Unconfounded `T=64` (`V14-C2`)

Eight strictly matched `124M` conditions (`3` seeds, `85%` FineWeb-Edu + `15%` Python, `7,630` steps = `500.04M` tok; plus equal-wall-time `Standard RoPE` at `8,754` steps = `573.70M` tok):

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

- **Role-Specialization Hypothesis (`V14-C1` → Outcome `V14-C1A`):** Unified `123,510,802`-param **`4-Role Hybrid`** (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, GPU `fp32` Triton parity `1.23e-6`) matches `FW 5M` (`3.5115`), sets the **best `Py >=12-ind` (`2.8582`) across all 8 conditions**, retains active 3D rotation in the slow `QKV` head (`slow_jk_to_i_ratio = 1.025 ± 0.042`), and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`)** over `Gauge-RoPE`, while transparently exhibiting a seed-2 overwritten recall drop (`0.500/0.445`, balanced `0.755/0.785` vs. `SO(3) Q/K-only` `0.789/0.839` and oracle Static YaRN `0.949`).
- **Unconfounded Frozen-Stream & Single-Layer `T=64` (`V14-C2`):** Freezing all 12 layers' `(g_clk, g_na, omega_na)` streams to the clean `ordered` pass confirms `18.2%` (frozen all-layer) / `21.1%` (single-layer sum) on FineWeb and `29.8%` / `28.9%` on Python (`>95%` of Python `s0/s1` sensitivity in Layer 0 alone — zero upstream confound), measuring joint within-interval non-commutativity + cocycle transport consistency.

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

See [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) (Sections 7–8 and Appendices A–E) and [`results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md`](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md) for expanded Related Work, per-seed tables across all `21` checkpoints, the full exploratory Stage-3 real-BPE transfer record (`v1.4` confirmatory `0/4` `FAIL`; `v1.5` post-waiver `0/3` passing all 4 criteria, exploratory `2/3` OOD `85.2%/77.0%` vs. `0/3` `Twin`/`RoPE`), and the complete multi-wave `PASS / FAIL / WAIVER` Pre-Registration Scorecard.
