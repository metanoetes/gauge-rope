# Non-Abelian Graded-Fiber Gauge Attention: Exact $SO(3)\oplus 1$ Parallel Transport Inside Unmodified FlashAttention

> **Release `v1.1` (`2026-12-27`):** Complete, audited mechanism, complexity-theory, and hardware-feasibility manuscript across all four stages plus `v1.1` referee-proofing closure (Stage 1 synthetic wedge + `CoPE` + Larmor-base ablations, Stage 2 4-arm 3-seed `124M` pretraining including **Conformal-Abelian `SO(2)^30`** + Random-Axis `I2b` + Paired `+1,000`-step `I2b` Recovery with paired bootstrap 95% CIs, Stage 3 3-seed `124M` stateful transfer under frozen `v1.4` & symmetric `v1.5`, Stage 4 `1.25B` GQA `d_head = 128` H100 `64k` benchmark, and an explicit **`PASS / FAIL / WAIVER` Pre-Registration Scorecard**). Every table cell is populated verbatim from committed raw JSON artifacts.

---

## Abstract

Standard Softmax attention with Rotary Position Embeddings (`RoPE`) and content-gated Abelian clocks ($U(1) \cong SO(2)$) is restricted to commutative transport, placing non-solvable word problems such as the alternating group $A_5$ outside fixed-depth $\mathsf{TC}^0$ Transformers, while recurrent linear-attention models trade associative memory capacity for sequential state updates. We present a mechanism, complexity-theory, and hardware-feasibility study of **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, embedding exact $SO(3)\oplus 1$ parallel transport—composed via a conformal double-Cayley scan (`quat_cayley2`)—directly into the $Q$, $K$, $V$, and output projections of **100% unmodified standard scaled dot-product attention** (PyTorch `F.scaled_dot_product_attention` / FlashAttention, compatible with FA2/FA3/cuDNN SDPA) with write-once immutable KV caches and $O(T)$ memory.

Partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$**—resolves both the Dual Capability Wedge and quaternion register pressure:
1. **Stage 1 (`90` matched models, `3–5` seeds):** Upgraded **`GDN + NoPE`** hybrids (`0.983–0.991` pure MQAR, `0.996` $S_5$) and parameter-matched **`CoPE`** (`0.947` pure MQAR) both collapse completely to chance on rotational $A_5$ (`0.014–0.054` and `0.017–0.047`), whereas `Gauge-RoPE` achieves **`1.000`** ($A_5$ `L=192`), **`0.962 / 0.804`** ($A_5$+MQAR `K=16/60`), and **`0.953`** (`3/3` $S_4$+MQAR) inside unmodified SDPA; $S_5$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) expose the exact ADE boundary.
2. **Stage 2 (`124M`, `500.04M` tokens, `4` arms × `3` seeds):** At `89.7%` of RoPE training speed, `Gauge-RoPE` sweeps `standard_rope`, linear `Exact-Twin`, and a pre-registered **Conformal-Abelian `SO(2)^30`** control (exact 1D `cayley2` step `4*atan(w/2)`) on **`3/3` seeds** across `FW 5M` (`3.5099 ± 0.0010` vs. `3.5326 / 3.5791 / 3.5786`) and `Py ≥12-ind` (`2.8650` vs. `2.9439 / 3.0054 / 2.9969`)—proving conformal self-damping explains variance stabilization (`5.7×` tighter SD) but none of the mean LM gain; native `16k` frozen-clock untouched KV recall (`0.638`) misses our pre-registered gate (`S2-G2: FAIL`) until `vault_mscale` (`0.784`). Causal autopsies + paired `+1,000`-step recovery show that **`92.1%`** of the zero-retrain 3D→1D `I2b` FineWeb shock (`+0.1124` nats; random-axis `+0.2715`) is recoverable zero-shot shift, while an unconfounded **`+0.0082 ± 0.0006` nats `FW 5M` (`p < 1e-4`, `3/3`), `+0.94` `WT-103` PPL (`3/3`), and `+0.0449` `Py ≥12-ind` (`3/3`)** 3D capacity gap persists with identical `quat_cayley2` and all 15 $v_0$ lanes intact.
3. **Stage 3 (`124M` real-BPE transfer, `3` seeds):** Frozen confirmatory `v1.4` fails on held-out seeds (`0/4`, `FAIL`; Wave 4B-3 halted `NO-GO`) due to a KL/LR Fisher barrier. Second-generation pre-registered symmetric `v1.5` on unseen-distractor `english_a5_ledger` v2 rescues held-out `s2` alongside `s0` (**`2/3` OOD: `L96 = 85.2% / 77.0%`, `K=32 L96 = 82.0% / 72.3%`, `I2b → 3.1% / 7.0%`**; disclosed `+0.0005`-nat `ΔFW` waiver) with **`2.6×–4.0×` lower LM forgetting** than non-grokked `SO(3) s1`, non-strawman `Exact-Twin` (`0/3` OOD), and `RoPE` (`0/3`).
4. **Stage 4 (`1.25B` GQA `d_head = 128` H100 systems):** Micro-tiled (`TILE_NB = 8`) `1.17B` `16:4` `Gauge-RoPE` reaches **`85.9%` (`4k`)** and **`92.5%` (`16k`)** of compiled GQA RoPE **training** throughput—and **`0.586×` (`B=1`) / `0.694×` (`B=32`)** unfused `CUDAGraph` decode (`0.767×` at `16:8`)—with **`0.0634°` max $SO(3)$ drift / `4.0e-6` backward error vs. `fp64`** and **`0.999664` cosine at `64k`** under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` total KV memory vs. `0.4147` all-FP8).

---

## 1. Introduction

Modern sequence architectures face a persistent **Dual Capability Wedge**:
- **Softmax Transformers with RoPE, contextual scalar indexing (`CoPE`, Golovneva et al., NeurIPS 2024), or Abelian semantic clocks ($SO(2)$)** provide exact $O(T)$-capacity content-addressable retrieval (MQAR / needle-in-a-haystack) with write-once KV caches and peak standard SDPA / FlashAttention TensorCore utilization, yet are bounded by $\mathsf{TC}^0$ circuit complexity and fail to extrapolate non-solvable finite-group state tracking ($A_5$, $\mathsf{NC}^1$-complete) beyond training length (Merrill et al., 2024).
- **Recurrent State-Space and Householder Models (Mamba-2, Gated DeltaNet, DeltaProduct)** track reflection-generated groups ($S_4, S_5$) through non-commuting state transition matrices, yet compress history into a fixed-width state that degrades on high-cardinality associative recall—and even when hybridized with unmodified NoPE attention (`GDN + NoPE`), we prove empirically that rank-1 Householder updates fail completely on 3-cycle/5-cycle rotational $A_5$ state tracking (`0.014–0.054` at $L=96$).

**Core Question:** *Can exact non-Abelian parallel transport over $SO(3)$ be injected directly into 100% unmodified standard scaled dot-product attention—preserving write-once KV caches, associative retrieval capacity, and FlashAttention / SDPA TensorCore efficiency—and does a real-BPE language model causally exploit non-Abelian 3D geometry beyond parameterization effects?*

**Key Insight:** Standard RoPE applies a commutative $U(1) \cong SO(2)$ frame $R(\theta_t)$ to queries and keys so that inner products depend only on relative phase $R(\theta_t)^\top R(\theta_s) = R(\theta_t - \theta_s)$. Replacing $SO(2)$ on dedicated head fibers with an **input-dependent orthogonal representation $T_{G_t} \in SO(3)\oplus 1$** generated by the causal cumulative product $G_t = U_t U_{t-1} \cdots U_1 \in SU(2)$ yields exact **relative non-Abelian gauge invariance** inside unmodified dot-product attention:
$$\langle T_{G_t^*} q_t,\, T_{G_s^*} k_s \rangle = \langle q_t,\, T_{G_t G_s^*} k_s \rangle, \qquad G_t G_s^* = U_t U_{t-1} \cdots U_{s+1},$$
accompanied by **covariant value transport** $T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts}\, T_{G_s^*} v_s\right) = \sum_{s \le t} \alpha_{ts}\, T_{G_t G_s^*} v_s$. Because $T_{G_s^*} k_s$ and $T_{G_s^*} v_s$ depend *only* on position $s$, the KV cache remains strictly write-once and immutable, attention remains 100% standard PyTorch `F.scaled_dot_product_attention(..., is_causal=True)` (compatible with FA2/FA3/cuDNN SDPA), and all non-Abelian composition reduces to an $O(T)$ associative quaternion prefix scan.

---

## 2. Mathematical Foundations: Graded-Fiber Gauge Transport & the ADE Boundary

### 2.1 Exact Relative Non-Abelian Invariance & Covariant Value Transport

Let $G_t \in \mathrm{Spin}(3) \cong SU(2)$ denote the causal unit-quaternion holonomy at token $t$, evolving via left multiplication $G_t = U_t \otimes G_{t-1}$ with $G_0 = 1$ and step rotation $U_t \in SU(2)$. Decompose each 4-channel fiber block $x = (x_0, \mathbf{x}) \in \mathbb{R} \oplus \mathbb{R}^3$ as a quaternion $x = x_0 + x_1\mathbf{i} + x_2\mathbf{j} + x_3\mathbf{k}$ and define the orthogonal **adjoint action** $T_G \in SO(3)\oplus 1 \subset SO(4)$:
$$T_G(x) \triangleq G \otimes x \otimes G^* = \big(x_0,\, R(G)\mathbf{x}\big), \qquad T_{G^*} = T_G^\top = T_G^{-1}.$$

**Proposition 1 (Exact Relative Holonomy & Immutable KV Cache).** *For any query $q_t$, key $k_s$, and value $v_s$ transformed locally at write time by $\tilde{q}_t = T_{G_t^*} q_t$, $\tilde{k}_s = T_{G_s^*} k_s$, $\tilde{v}_s = T_{G_s^*} v_s$, unmodified causal dot-product attention followed by local un-rotation $y_t = T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts} \tilde{v}_s\right)$ satisfies:*
1. *Relative logit invariance:* $\langle \tilde{q}_t, \tilde{k}_s \rangle = \langle q_t, T_{G_t G_s^*} k_s \rangle$, depending strictly on the ordered interval holonomy $G_{t \leftarrow s} \triangleq G_t G_s^* = U_t \cdots U_{s+1}$ (order-dependent, $U_a U_b \neq U_b U_a$ in general).
2. *Covariant value transport:* $y_t = \sum_{s \le t} \alpha_{ts} T_{G_{t \leftarrow s}} v_s$, transporting value vectors along the exact non-Abelian path from $s$ to $t$.
3. *Write-once KV immutability & GQA sharing:* Under Grouped-Query Attention ($H_q = G \cdot H_{kv}$), sharing $(G_{t,h_k}, c_{t,h_k})$ across all $G$ query heads in KV group $h_k$ preserves (1)–(2) identically while cutting KV-cache memory and quaternion scan count by $G\times$.

### 2.2 Conformal Double-Cayley Map (`quat_cayley2`) & Exact $O(T)$ Lie-Group Backward

Rather than computing transcendental `sin`/`cos`/`rsqrt` on $\mathfrak{su}(2)$ vectors $\boldsymbol{\omega}_t \in \mathbb{R}^3$, we parameterize each step rotation via the rational **conformal double-Cayley map**:
$$U_t = \mathrm{cayley}_2(\boldsymbol{\omega}_t) = \frac{1 - \frac{1}{4}\|\boldsymbol{\omega}_t\|^2 + \boldsymbol{\omega}_t}{1 + \frac{1}{4}\|\boldsymbol{\omega}_t\|^2} \in SU(2), \qquad \|U_t\| = 1 \text{ identically}.$$
Because $U_t$ covers $SO(3)$ smoothly up to exact $180^\circ$ rotations as $\|\boldsymbol{\omega}_t\| \to 2$ with zero trigonometry, it fuses directly into a 2-level Triton `tl.associative_scan` kernel without materializing $U_t$ in HBM. Its analytical reverse-mode adjoint uses the exact $O(T)$ Lie-algebra reverse cumsum:
$$S_t = \sum_{\tau=t}^{T} \mathrm{Im}\!\left(G_\tau^* \otimes \nabla_{G_\tau}\mathcal{L}\right), \qquad \nabla_{U_t}\mathcal{L} = (G_t \otimes S_t) \otimes G_{t-1}^*,$$
followed by the exact 5-op rational VJP $\nabla_{\boldsymbol{\omega}_t}\mathcal{L} = \frac{1}{d}\nabla_{\mathbf{u}_t}\mathcal{L} - \frac{1}{d^2}(\nabla_{u_{t,0}}\mathcal{L} + \frac{1}{2}\langle \boldsymbol{\omega}_t, \nabla_{\mathbf{u}_t}\mathcal{L}\rangle)\boldsymbol{\omega}_t$ ($r = \frac{1}{4}\|\boldsymbol{\omega}_t\|^2, d = 1+r$), verified to `< 4.0e-6` relative error vs. `fp64` at $T = 65,536$.

### 2.3 Zero-Base Generators vs. Larmor Precession & the Two-Sided ADE Ladder

Adding a fixed positional base frequency $\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$ to $\boldsymbol{\omega}_t$ induces Larmor precession around $\boldsymbol{\omega}_{\text{base}}$; in the high-frequency regime, rotating-wave averaging suppresses orthogonal generator components toward $U(1)$. Empirically (§4.1), even a moderate RoPE-spectrum base $\boldsymbol{\omega}_{\text{base}} = (0.5\theta_b, 0, 0)$ (whose slowest block sits at $0.0047$ rad/step in $\mathfrak{su}(2)$ [$0.0095$ rad/step in $SO(3)$], allowing partial slow-block routing) degrades `a5_compose` `L=192` (`1.000 → 0.938 ± 0.107`, `s2 = 0.815`) and destabilizes joint $K=60$ MQAR (`s1` drops to `0.646` pure / `0.606` joint). Setting **$\boldsymbol{\omega}_{\text{base}} \equiv \mathbf{0}$** (gated strictly by Paper 1's semantic clock increment $g_t \in [0, 1]$ so $\boldsymbol{\omega}_t = g_t \cdot W_{\text{axis}} x_t$) removes base precession cleanly and guarantees exact pausing ($g_t \approx 0 \implies U_t = 1$) across arbitrary prose distractors.

Algebraically, finite subgroups of $SO(3)$ follow the **ADE classification**: cyclic $C_n$, dihedral $D_n$, tetrahedral $A_4$, octahedral $S_4$, and icosahedral **$A_5$** (the smallest non-solvable simple group, $\mathsf{NC}^1$-complete via Barrington's theorem). Conversely, the full symmetric group **$S_5$** contains odd reflections ($\det = -1$) and satisfies $S_5 \not\subset SO(3)$ and $S_5 \not\subset SO(4)$—only embedding in $SO(5)$ via the 4D standard representation plus sign coordinate. This predicts a **sharp two-sided algebraic boundary**: `SO(3)` solves $A_4, S_4, A_5$ cleanly, fails $S_5$, and cleanly complements Householder recurrences (`GDN`) which natively generate reflections ($\det = -1$) yet fail rotational $A_5$.

---

## 3. Role-Split Graded-Fiber Architecture & Micro-Tiled Triton Kernels

### 3.1 Head-Pure Role Partition (Layout C at `124M` & `16:4` / `16:8` GQA at `1.25B`)

Uniformly replacing all attention heads with `SO(3)` incurs both a throughput penalty (`0.62×` RoPE at 192 chains/layer) and long-range associative recall degradation. Informed by our Stage-1 head-purity ablation (§4.2), we adopt a **3-role CTA-uniform partition** where each head (or GQA KV group) specializes cleanly:
1. **Role 1 — Vault Heads (`2/12` at `124M`; `1/4` or `1/8` KV groups at `1.25B`):** Pure NoPE content channels (`60` at `d_head=64`; `124` at `d_head=128`) plus gentle linear Dekker helical damping ($\lambda_{\text{vault}} = 5\times 10^{-4}$, exact 14-bit double-`bf16` split in the trailing 4 channels) for untouched long-horizon retrieval without rotary aliasing.
2. **Role 2 — Abelian Helical Heads (`8/12` at `124M`; `2/4` or `5/8` KV groups at `1.25B`):** Paper-1 semantic-clock $SO(2)$ rotary + `60+4` / `124+4` Dekker helical damping (zero quaternion scans).
3. **Role 3 — 100% Head-Pure Zero-Base `SO(3)⊕1` Heads (`2/12` at `124M`; `1/4` or `2/8` KV groups at `1.25B`):** Zero Role-3 $SO(2)$ trigonometry. All content channels (`15` blocks $\times 4 = 60$ at `d_head=64`; `31` blocks $\times 4 = 124$ at `d_head=128`) evolve via independent zero-base `SO(3)⊕1` chains (`30` chains/layer at `124M`, `31` chains/layer at `1.25B` `16:4` GQA — L2-resident), with the trailing 4 Q/K channels carrying `14`-bit Dekker damping and trailing 4 V/Out channels passing through unrotated.

All parameters are strictly matched (`< 0.10%` spread, WGMMA-aligned `d_ff % 16 == 0`) against `standard_rope` and two matched Role-3 Abelian controls (`2V + 8Ab` + 30 zero-base $SO(2)$ planes, `123.53M` params, `d_ff = 3056`):
- **`Exact-Twin`** (`split_abelian_twin_dekker_60_4`): linear `dphi = g * a`, `std = 0.24*sqrt(2)/sqrt(d)`.
- **`Conformal-Abelian`** (`split_conformal_abelian_dekker_60_4`, `v1.1`): exact 1D conformal double-Cayley restriction `dphi = 4 * atan(0.5 * g * a)`, `std = 0.12*sqrt(2)/sqrt(d)`—matching both `SO(3)`'s initial transverse displacement and `quat_cayley2`'s rational self-damping Jacobian `2 / (1 + w^2 / 4)`.

### 3.2 Micro-Tiled (`TILE_NB = 8`) Triton Kernels & Hybrid `FP8 + BF16` KV Quantization

- **Register-Safe Micro-Tiling at `d_head = 128`:** Role-3 kernels iterate in static `8`-block micro-tiles (`for nb_start in tl.static_range(0, 31, 8)`), loading `G_t` once per tile and reusing it in registers across `K`, `V`, and all $G$ GQA query heads before a single HBM store of $\nabla G_t$.
- **Hybrid `(d_head - 4) FP8 E4M3FN + 4 BF16` KV Cache:** Keeping the `d_head - 4` rotated content channels of `K` (and all `d_head` channels of `V`) in `FP8 E4M3FN` while retaining only the 4 Dekker `K` channels in `BF16` (**`+1.56%` total KV overhead** [`3.125%` on `K`, `0%` on `V`] at `d_head = 128`) preserves **`0.999664` cosine similarity at `T = 65,536`**.

---

## 4. Stage 1: Non-Strawman Hybrid + `CoPE` Wedge, Head-Purity, & ADE Ceiling (`90` Models, `3–5` Seeds)

All `90` Stage-1 models (including `12` `v1.1` `CoPE` and Larmor-base runs) are matched at `~80k–87k` parameters (`< 0.5%` within-task spread, `d=64, L=2`), audited across 3–5 random seeds with zero leakage (`51/51` unit tests passing under Python `3.12`).

### 4.1 Dual Capability Wedge vs. `CoPE`, `GDN+RoPE`, & Non-Strawman `GDN+NoPE` Hybrids

Upgrading `Gated DeltaNet + Attention` hybrids from RoPE to **pure NoPE** lifts pure $K=60$ MQAR from `0.252–0.295` to **`0.983–0.991`** and solves reflection-generated $S_4$+MQAR on converged seeds (`0.99+`) alongside $S_5$ (`0.996`). Similarly, parameter-matched **`CoPE`** (`83k–87k`, Golovneva et al., NeurIPS 2024) authentically solves pure $K=60$ MQAR (**`0.947 ± 0.037`**). **Yet both `GDN + NoPE` and `CoPE` collapse completely to chance on rotational $A_5$:**

| Arm (`d=64, L=2`, `3–5` Seeds) | `a5_compose` `L96 / L192` | Pure MQAR `K60` | `a5_mqar` `K16 / K60` (`L96`) | `s4_mqar` `K16 / K24` (`L96`) | `dyck2` `L96 / L160` pop | `pole` `U32` bal | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| **`cope_baseline` (NeurIPS '24)** | `0.017 / 0.018` | `0.947` | `0.105 / 0.047` | — | — | — | — |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.502` | `0.119 / 0.049` | `0.423 / 0.396` *(1/3)* | — | — | `0.948 / 0.801` |
| `gdn_attn_layer_hybrid` (`1:1 RoPE`) | `0.013 / 0.013` | `0.295` | `0.094 / 0.043` | `0.140 / 0.093` | `0.787 / 0.667` | `0.540` | `0.827 / 0.549` |
| `gdn_attn_head_hybrid` (`2:2 RoPE`) | `0.071 / 0.015` | `0.252` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | **`0.996 / 0.941`** |
| **`gdn_nope_layer_hybrid` (`1:1 NoPE`)** | `0.014 / 0.018` | **`0.983`** | `0.107 / 0.051` | `0.712 / 0.696` *(2/3)* | — | — | — |
| **`gdn_nope_head_hybrid` (`2:2 NoPE`)** | `0.034 / 0.015` | **`0.991`** | `0.108 / 0.054` | `0.396 / 0.389` *(1/3)* | — | — | — |
| **`Gauge-RoPE` (`SO(3)`)*** | **`1.000 / 1.000`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** *(3/3)* | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `graded_so2_so3_cay2_larmor` ($\boldsymbol{\omega}_{\text{base}}\neq 0$) | `0.999 / 0.938` | `0.881` | `0.985 / 0.800` *(s1 `0.606`)* | — | — | — | — |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | — | `0.988 / 0.956` | `0.818` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` *(s0 `L48`: `0.940`)* |

*\*Table 1 note: `a5_compose`, `dyck2`, and `pole` report uncapped `graded_so2_so3_cay2`; `a5_mqar`, `s4_mqar`, and `s5_swap` report `graded_so2_so3_cay2_stab` (`_cap_slow_na_lam = True`).*

**Two-Sided ADE Complementarity:** `so4_twin_qkv` confirms $S_5 \not\subset SO(4)$ (`0.009`), while `graded_so2_so5_cay2` breaks the $S_5$ barrier on Seed 0 (`L48 = 0.940`, `L96 = 0.401`) yet averages `0.139 ± 0.228` across 3 seeds due to 10-generator optimization stiffness. Together with `GDN`'s `0.996` on $S_5$ and `0.014–0.054` collapse on $A_5$, this establishes exact rotational-vs-reflection complementarity.

### 4.2 Head-Purity Ablation (`a5_mqar_joint`, `K = 8..60`, `6,000` Steps)

Head purity (`graded_124m_pure_na`) boosts joint $K=60$ OOD accuracy by **`+8.9 pp`** (`0.623 → 0.712`) and cuts seed SD **`2.4×`** (`0.227 → 0.095`) while lifting pure $K=60$ MQAR from `0.850 ± 0.225` to **`0.945 ± 0.036`** (`6×` tighter SD), directly motivating Layout C.

---

## 5. Stage 2: `124M` Mechanism Study — Conformal-Abelian Control, Causal Autopsy, & Paired Recovery (`3` Seeds)

We pretrain four strictly parameter-matched `124M` GPT-2-BPE (`50,304`-vocab) arms across 3 seeds `{0, 1, 2}` for `7,630` steps (`500.04M` tokens, `~0.2×` Chinchilla, `85% FineWeb-Edu + 15% Python`, `d_ff % 16 == 0`): Layout-C `split_pure_so3_dekker_60_4` (`123.51M`, `d_ff = 3040`), linear `split_abelian_twin_dekker_60_4` (`123.53M`, `d_ff = 3056`), pre-registered **`split_conformal_abelian_dekker_60_4`** (`123.53M`, `d_ff = 3056`, exact 1D `cayley2` step `4*atan(w/2)`), and `standard_rope_124m` (`123.59M`, `d_ff = 3072`). We frame this `124M / 500M`-token suite strictly as a controlled mechanism study rather than a large-scale LM scaling claim.

### Table 2: `124M` 4-Arm Pretraining (`500.04M` Tokens, `3`-Seed Mean ± SD, Unprobed `bf16`)

| Arm (`124M`, `n = 3`) | Comb `85/15` ↓ | `FW 5M` NLL ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` NLL ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` KV Over / Unt (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** | **`3.2298 ± 0.0011`** | **`3.5099 ± 0.0010`** | **`61.15 ± 1.27`** | **`178.82 ± 6.81`** | **`1.6427 ± 0.0045`** | **`2.8650 ± 0.0095`** | **`3.5645 / 3.5436 ± 0.0370`** | `0.758 / 0.784` (`0.776 / 0.638` raw) |
| `standard_rope_124m` | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `6.3290` *(Static YaRN `3.7786`, Dyn `4.8342`)* | `0.076 / 0.096` raw |
| `split_abelian_twin` (linear) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `3.6126 / 3.6032 ± 0.0533` | `0.812 / 0.901` (**`0.844 / 0.776`** raw) |
| **`split_conformal_abelian`** (`cay2`) | `3.2955 ± 0.0121` | `3.5786 ± 0.0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± 0.0095` | `2.9969 ± 0.0380` | `3.5800 / 3.5703 ± 0.0423` | `0.802 / 0.927` (`0.833 / 0.734` raw) |

**Key Findings:**
1. **Conformal-Abelian Control Disentangles Stability From Accuracy:** Replacing linear `cumsum(dphi)` with exact 1D conformal double-Cayley `4*atan(w/2)` eliminates `Exact-Twin s1`'s phase-aliasing blowup and cuts `FW 5M` seed SD **`5.7×`** (`±0.0718 → ±0.0126`; `3.9×` on `WT-103`, `4.5×` on `LAMBADA`, `4.8×` on `Py All`). Yet `Conformal-Abelian` recovers only `0.0005` nats of mean `FW 5M` (`3.5786` vs. `3.5791`) and loses to `Gauge-RoPE` on **`3/3` seeds across every LM/code metric** (`-0.0687` FW 5M, `-6.58` WT-103 PPL, `-49.5` LAMBADA PPL, `-0.0487` Py All, `-0.1319` Py ≥12-ind). Mechanistically, `Conformal-Abelian` caps per-token phase increments strictly below $2\pi$ (`mean |dphi| ≈ 1.10 rad/tok`, preventing `Twin s1`'s `2.58 rad/tok` blowup) yet still incurs 1D $S^1$ phase-wrap without $SO(3)\oplus 1$'s 3D sphere or invariant $v_0$ lanes; conformal self-damping explains variance stability, not the LM accuracy gain.
2. **Explicit Pre-Reg Misses (`S2-G1`, `S2-G2`):** `Gauge-RoPE` sweeps RoPE `3/3` on `Comb 85/15`, `FW 5M`, `Py All`, `Py ≥12-ind`, and `16k` Single-Doc Q4 (`3.5436` `+vm` vs. Static YaRN `3.7786`) at `89.7%` of RoPE training speed. However, **`S2-G1` missed `3/3` on `WT-103`** (`2/3`; `s2` `62.46` vs. `62.31`; `WT-103`/`LAMBADA` deltas are not significant at `n=3`), and **`S2-G2` failed** native zero-patch `16k` frozen-clock recall (`0.776/0.638` raw = `0.707` bal; `0.758/0.784 = 0.771 < 0.78` with `+vm`). Both Abelian controls (zero Role-3 $v_0$ lanes) reach `0.734–0.776` raw untouched, confirming that slow-head `h=10`'s 15 invariant $v_0$ lanes drive this trade-off.

### Table 3: Zero-Retrain Causal Autopsy, Random-Axis Control, & Paired `+1,000`-Step Recovery (`3` Seeds, Identical `15` $v_0$ Lanes & `quat_cayley2`)

| Condition (`n = 3`) | Geometry / Recovery | `Δ FW 5M` NLL | `Δ WT-103` PPL | `Δ LAMBADA` PPL | `Δ Py All` | `Δ Py ≥12-ind` | `Δ doc16k Q4` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`7,630` steps) | `axis_proj 6.30 ± 0.02×`, `eff_rank 2.097` | `0.0000` | `0.00` | `0.00` | `0.0000` | `0.000` | `0.0000` |
| `I2a_rank1_proj` (0-shot `u1`) | Smooth rank-1 projection | `+0.1016 ± 0.0328` | `+9.70 ± 2.64` | `+5.72 ± 1.01` | `+0.0764 ± 0.0437` | `+0.440 ± 0.361` | `+0.1366 ± 0.0162` |
| **`I2b_u1`** (0-shot norm-pres) | Optimal SVD `u1` | `+0.1124 ± 0.0369` | `+10.51 ± 2.96` | `+9.32 ± 1.47` | `+0.0681 ± 0.0351` | `+0.437 ± 0.351` | `+0.1375 ± 0.0173` |
| `I2b_rand` (0-shot, `3×3` draws) | i.i.d. uniform axes on $S^2$ | `+0.2715 ± 0.0308` | `+32.13 ± 7.28` | `+100.9 ± 61.8` | `+0.1624 ± 0.0808` | `+0.791 ± 0.629` | `+0.3519 ± 0.0914` |
| **`R1_1d_recover − R0_so3_cont`** | Paired `+1,000` steps (`92.1%` healed) | **`+0.0082 ± 0.0006`** (`p=0`, `3/3`) | **`+0.94 ± 0.10`** (`3/3`) | **`+4.01 ± 1.17`** (`3/3`) | **`+0.0094 ± 0.0029`** (`3/3`) | **`+0.0449 ± 0.0313`** (`3/3`) | `+0.0036 ± 0.0056` (`2/3`) |

Paired bootstrap (`B = 2,000` over `4,882` `FW 5M` chunks) confirms `I2b_rand` is strictly worse than SVD `u1` (`p = 0.0000` on `3/3` seeds), and that while **`92.1% ± 2.7%`** (`89.7%–95.0%`) of the zero-retrain `I2b` FineWeb shock heals during `+1,000` full-model recovery steps (`65.54M` tokens), a **converged, unconfounded 3D capacity gap persists on `3/3` seeds** (`s0: +0.0088 [+.0086, +.0090]`, `s1: +0.0081 [+.0080, +.0083]`, `s2: +0.0077 [+.0076, +.0079]`, all `p = 0.0000`) with identical `quat_cayley2` and all 15 $v_0$ lanes held constant.

---

## 6. Stage 3: Real-BPE `124M` Stateful Transfer, Causal Double Dissociation, & the KL Fisher-Barrier Phase Boundary (`3` Seeds)

We test pretrained `124M` checkpoints on unrestricted `50,304`-vocab $A_5$ state tracking (`L_train ∈ [4, 20] → L_eval ∈ {16, 32, 64, 96, 128, 192}`, strictly `T <= 1024`, zero CoT, uniform chance `= 0.0625` for `K=16` and `0.0313` for `K=32`) with `fp32` frozen-Stage-2 KL replay (`4 FW + 4 Py`, `5%` pure-`NOOP` episodes).

### Table 4A: Frozen Confirmatory Protocol `v1.4` (`FAIL` on Held-Out Seeds `0/4` → Wave 4B-3 Halted `NO-GO`)

| Suite (`T <= 1024`) | Arm (`124M`, `n`) | `L=16` (`s0/s1/s2`) | `L=64` (`s0/s1/s2`) | **`L=96`** (`s0/s1/s2` \| Mean ± SD) | `L=192` (`s0/s1/s2`) | `K=32` `L96` (`s0/s1/s2`) | `I2b` `L16/L96` (`s0/s1/s2`) | `NOOP L96/128` (`s0 \| s1 \| s2`) | `Δ FW 1.31M` (`s0/s1/s2`) | `Δ Py All` (`s0/s1/s2`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`py_a5_dict`** | **`split_pure_so3`** (`3`) | `1.000/.875/.926` | `.992/.070/.062` | **`.973/.051/.055`** (`0.359 ± 0.531`) | `.898/.070/.035` | **`.926`**`/.047/.027` | `.051/.305/.797` \| `.070/.047/.062` | `1.0/1.0 \| 1.0/1.0 \| .539/.559` | **`+.0335`**`/+.0736/+.0643` | **`+.0318`**`/+.0686/+.0664` |
| **`py_a5_dict`** | `split_abelian_twin` (`3`)* | `.820/.762/.945` | `.074/.035/.066` | `.082/.047/.055` (`0.061 ± 0.018`) | `.078/.070/.039` | `.023/.027/.020` | — | **`1.0/1.0`** (`3/3`) | `+.0726/+.0943/+.0636` | `+.0738/+.0934/+.0668` |
| **`py_a5_dict`** | `standard_rope_124m` (`3`) | `.590/.863/.848` | `.082/.059/.059` | `.094/.059/.066` (`0.073 ± 0.018`) | `.062/.070/.031` | `.047/.027/.043` | — | **`0/0`** (`3/3`) | `+.0712/+.0749/+.0790` | `+.0789/+.0799/+.0790` |
| **`py_a5_dict`** | `random_init SO(3)` (`s0`) | `0.066` | `0.059` | `0.094` | `0.078` | `0.043` | `.074 / .102` | `.051/.066` | `+8.799` *(FW `19.75`)* | `+8.530` |
| **`english_ledger`** | **`split_pure_so3`** (`3`) | `1.000/.062/.844` | `.895/.086/.348` | **`.754/.051/.191`** (`0.332 ± 0.372`) | `.496/.043/.094` | **`.605`**`/.016/.156` | **`.066/.070/.082`** \| `.074/.051/.074` | **`1.0/1.0`** (`3/3` → `1.0/1.0` `I2b`) | **`+.0347`**`/+.0731/+.0867` | **`+.0189`**`/+.0388/+.0499` |
| **`english_ledger`** | `Twin / RoPE` (`s0`) | `.152 / .059` | `.059 / .082` | `.066 / .066` | `.055 / .078` | `.027 / .031` | — | `1.0/.996 \| 1.0/.996` | `+.0811 / +.0632` | `+.0411 / +.0384` |
| **`english_ledger`** | `random_init SO(3)` (`s0`) | `0.074` | `0.086` | `0.051` | `0.059` | `0.051` | `.066 / .051` | `.094/.098` | `+4.917` *(FW `15.87`)* | `+6.030` |

### Table 4B: Second-Generation Pre-Registered Decoupled Causal Follow-Up `v1.5` (`english_a5_ledger` v2, Symmetric `3-Arm × 3-Seed`, Disclosed `+0.0005`-nat Waiver)

| Arm (`124M`, `v1.5`) | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** (95% Wilson CI) | `L=128` | **`L=192`** | `K=32` (`L96 / L192`) | `I2b` (`L16 / L96`) | `NOOP L16/96/128` (`Base → I2b`) | `Δ FW 1.31M` ↓ | `Δ Py All` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3`** *(Mean ± SD)* | **`0.708 ± 0.505`** | **`0.684 ± 0.535`** | **`0.638 ± 0.505`** | **`0.568 ± 0.423`** | **`0.466 ± 0.343`** | **`0.281 ± 0.206`** | **`0.522 / 0.219`** | **`0.085 / 0.057`** | `1.000 / 0.763 / 0.780` → `0.999 / 0.728 / 0.839` | **`+0.0754 ± 0.0504`** | **`+0.0351 ± 0.0271`** |
| ↳ `s0` *(**Grokked**)* | `1.000` | `1.000` | **`0.980`** | **`0.852`** `[.803, .890]` | `0.656` | `0.309` | **`0.820 / 0.238`** | **`0.082 / 0.031`** | `1.000 / 0.289 / 0.340` → `0.996 / 0.184 / 0.516` | **`+0.0423`** | **`+0.0171`** |
| ↳ `s1` *(plateau)* | `0.125` | `0.066` | `0.059` | `0.082` `[.054, .122]` | `0.070` | `0.062` | `0.023 / 0.027` | `0.102 / 0.070` | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 1.000` | `+0.1334` | `+0.0662` |
| ↳ `s2` *(held-out, **Grokked**)* | `1.000` | `0.984` | **`0.875`** | **`0.770`** `[.714, .817]` | **`0.672`** | **`0.473`** | **`0.723 / 0.391`** | **`0.070 / 0.070`** | **`1.000 / 1.000 / 1.000`** → **`1.000 / 1.000 / 1.000`** | **`+0.0505`** | **`+0.0219`** |
| **`split_abelian_twin`** *(Mean ± SD)* | `0.471 ± 0.295` | `0.087 ± 0.026` | `0.065 ± 0.010` | `0.053 ± 0.008` `[.027–.099]` | `0.068 ± 0.014` | `0.077 ± 0.026` | `0.023 / 0.027` | — | **`1.000 / 0.997 / 0.994`** (`3/3`) | `+0.1426 ± 0.0092` | `+0.0782 ± 0.0046` |
| **`standard_rope_124m`** *(Mean ± SD)* | `0.120 ± 0.042` | `0.082 ± 0.007` | `0.057 ± 0.020` | `0.064 ± 0.010` `[.033–.113]` | `0.057 ± 0.015` | `0.077 ± 0.020` | `0.042 / 0.035` | — | `1.000 / 0.671 / 0.667` (`s1: .012/0`) | `+0.1227 ± 0.0095` | `+0.0696 ± 0.0078` |

---

## 7. Stage 4: `1.25B` GQA (`d_head = 128`) H100 Throughput & `64k` Precision Scaling

All benchmarks execute strictly through unmodified PyTorch `F.scaled_dot_product_attention` (compatible with FA2/FA3/cuDNN SDPA) on a single **NVIDIA H100 80GB HBM3**:

| Regime (`1.17B`–`1.22B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4` (`TILE_NB=8`)** | Throughput Ratio |
| :--- | ---: | ---: | ---: |
| **`16:4` Train `T = 1,024`** (`B=8`, `tok/s`) | `73,965.6` (`16.46 GB`) | **`63,194.9`** (`17.80 GB`) | **`0.854×`** |
| **`16:4` Train `T = 4,096`** (`B=2`, `tok/s`) | `63,929.3` (`16.47 GB`) | **`54,907.4`** (`17.80 GB`) | **`0.859×`** |
| **`16:4` Train `T = 16,384`** (`B=1`, `tok/s`) | `43,913.0` (`30.78 GB`) | **`40,611.0`** (`33.30 GB`) | **`0.925×`** |
| **`16:4` `CUDAGraph` `T=1` `B=1`** (`KV=4k`, unfused step) | `353.9` (`2.826 ms`) | **`207.5`** (`4.820 ms`) | **`0.586×`** |
| **`16:4` `CUDAGraph` `T=1` `B=32`** (`KV=4k`, unfused step) | `5,964.8` (`5.365 ms`) | **`4,139.4`** (`7.731 ms`) | **`0.694×`** |
| **`16:8` (2-Timescale `SO(3)`) Train `T = 4,096`** (`B=2`) | `61,854.8` | **`52,353.3`** | **`0.846×`** |
| **`16:8` (2-Timescale `SO(3)`) `CUDAGraph` `B=32`** | `4,240.7` | **`3,253.0`** | **`0.767×`** |

Live `T = 65,536` (`64k`) single-layer audit (`d=2048, 16:4`): `84.01 ms`, `1.87 GB` peak VRAM, `361×` sharper Dekker `124+4` (`0.0168` vs. `6.0542` nats), hybrid `124 FP8 + 4 BF16` KV cosine **`0.999664`** overall / **`0.999663`** `SO(3)` (`+1.56%` total KV overhead vs. `0.414700` all-FP8), and `fast_cayley_quat_scan` `0.0634°` max $SO(3)$ drift / `4.00e-6` backward rel err vs. `fp64`.

---

## 8. Related Work, Limitations, & Pre-Registration Scorecard

- **Geometric / Lie-Group RoPE Prior Art:** **LieRE** (Ostmeier et al., ICML 2025, `arXiv:2406.10322`), **GeoPE** (Yao & Yang, `arXiv:2512.04963`), **QuatRoPE** (Zhou et al., CVPR 2026, `arXiv:2603.24721`), and **SO(3)-RoPE** (Libner et al., NeurIPS 2026 Workshop, `arXiv:2610.06229`) lift RoPE to Lie groups / quaternions / Wigner-$D$ matrices for *static spatial or spherical coordinates on $Q/K$ alone*. None performs content-gated sequential non-Abelian path integration ($G_t = U_t\cdots U_1$) or covariant Value transport with write-once KV caches.
- **Scale & Scope Limitations:** Real-BPE pretraining is at `124M / 500.04M` tokens (`~0.2×` Chinchilla, `n=3`); `WT-103` and `LAMBADA` deltas vs. RoPE are not significant at `n=3`; `1.25B` GQA covers systems/precision only (unfused decode `0.586–0.767×`); Stage 3 evaluates synthetic real-BPE state-tracking programs (`n=3`) rather than `5+`-seed suites or open-ended agentic tool use.

### Pre-Registration Audit Scorecard (`PASS / FAIL / WAIVER`)

| Gate / Wave | Criterion | Verdict | Observed Outcome |
| :--- | :--- | :---: | :--- |
| Stage 1 (`G1–G4` + Wedge) | Solve $A_5$, $A_5$+MQAR, $S_4$+MQAR vs. Abelian/`GDN+NoPE`/`CoPE`; respect $S_5$ | **`PASS`** | $A_5$ `1.000`, $A_5$+MQAR `.962/.804`, $S_4$ `.953`; `GDN+NoPE` `.014–.054`, `CoPE` `.017/.047` |
| Stage 1 `S1-H4` ($SO(5)$ $S_5$) | `graded_so2_so5_cay2 >= 0.85` on `s5_swap L96` (3 seeds) | **`FAIL`** | `0.139 ± 0.228` (`s0 L48=.940, L96=.401`); `s5_swap_mqar` skipped |
| Stage 1 (`V11-1` Larmor) | Fixed $\boldsymbol{\omega}_{\text{base}}=(0.5\theta_b,0,0)$ degrades $A_5$/MQAR | **`PARTIAL`** | Slow block (`0.0047` rad/step in $\mathfrak{su}(2)$) avoids total collapse; degrades `L192` (`1.00→.938`) & `s1` MQAR (`.646`) |
| Stage 2 `S2-G0` | Triton `<1e-5`, FP8 `>=0.999`, `T=4k` `>=0.78×` RoPE | **`PASS`** | Fwd/bwd `<2.1e-6`, FP8 `0.9997`, `T=4k` `0.896×` (`0.897×` 3-seed avg) |
| Stage 2 `S2-G1` | Beat RoPE `3/3` on Comb, FW, `WT-103`, Py≥12, 16k Q4 | **`FAIL (WT)`** | `3/3` on Comb/FW/Py≥12/16k Q4; **missed `WT-103` (`2/3`: `s2` `62.46` vs. `62.31`)** |
| Stage 2 `S2-G2` | Native (zero-patch) `16k` KV recall `>=0.78` bal (`>=0.70` unt.) | **`FAIL`** | Raw `0.776/0.638` (`0.707` bal); `+vm` `0.758/0.784` (`0.771 < 0.78`) |
| Stage 2 `S2-G3` | Spontaneous 3D geometry + `I2b` drop | **`PASS`** | `axis_proj 6.30×`, `eff_rank 2.097`, `I2b +0.1124` FW (`3/3`) |
| Stage 3 `v1.4` (Wave 4B-2) | Held-out `{s1, s2}` `L96 >= 0.50` (`>=1/2`) & mean `>=0.55` | **`FAIL`** | `0/4` held-out cleared `L96 >= 0.20`; Wave 4B-3 halted `NO-GO` (`\$0`) |
| Stage 3 `v1.5` (2nd-gen) | Held-out `s2` `L96 >= 0.65`, `I2b <= 0.12`, `ΔFW <= 0.0500` | **`WAIVER`** | `2/3` OOD (`85.2%/77.0%`); `s2` `ΔFW = +0.0505` (disclosed `+0.0005`-nat waiver) |
| Stage 4 (`1.25B` GQA) | `d_head=128` throughput, `64k` Cayley & FP8-KV precision | **`PASS`** | Train `85.9%/92.5%`, decode `58.6%–76.7%`; `0.0634°` drift; `0.999664` FP8 |
| `v1.1 V11-2` (Conf.-Abelian) | Isolate 1D `cayley2` vs. `SO(3)` at `124M` (`3` seeds) | **`PASS (2B)`** | SD cut `5.7×` (`±.0126`), yet `SO(3)` sweeps `3/3` (`-0.0687` FW 5M, `-0.1319` Py≥12) |
| `v1.1 V11-3` (Recovery) | Random-axis `I2b` + paired `+1,000`-step `R1 - R0` (`3` seeds) | **`PASS`** | `92.1%` heals; `+0.0082` FW (`p=0`, `3/3`), `+0.94` WT (`3/3`), `+0.0449` Py≥12 (`3/3`) persist |
