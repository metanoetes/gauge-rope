# Non-Abelian Graded-Fiber Gauge Attention: Exact $SO(3)\oplus 1$ Parallel Transport Inside Unmodified FlashAttention-3

> **Drafting Status:** Sections `1–4` (Introduction, Theory, Architecture/Kernels, Stage 1 Synthetic Wedge) and Section `7` (Stage 4 `1.25B` GQA `64k` Systems Benchmark) are locked from completed, audited multi-seed / H100 artifacts (`85e6b56`). Sections `5` (Stage 2 `124M` Pretraining & Causal Autopsy) and `6` (Stage 3 `124M` Real-BPE Stateful Transfer) contain **empty 3-seed schemas** to be populated verbatim after Wave 4B (`PREREG_WAVE4B_CONFIRMATORY.md`) completes — zero premature narrative anchoring.

---

## Abstract

Standard Softmax attention with Rotary Position Embeddings (RoPE) and content-gated Abelian clocks ($U(1) \cong SO(2)$) are fundamentally limited to commutative transport, placing non-solvable word problems such as the alternating group $A_5$ outside fixed-depth $\mathsf{TC}^0$ transformers while recurrent linear-attention alternatives (e.g., Gated DeltaNet) trade associative memory capacity for sequential state updates. We introduce **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, a drop-in attention geometry that embeds exact $SO(3)\oplus 1$ non-Abelian parallel transport—composed via a conformal double-Cayley associative scan (`quat_cayley2`)—directly into the $Q$, $K$, $V$, and output projections of **100% unmodified Hopper FlashAttention-3**, preserving write-once immutable KV caches and $O(T)$ memory.

By partitioning attention heads into three clean functional roles—**Vault** (near-NoPE long-horizon associative memory with gentle Dekker decay), **Abelian $SO(2)$** (semantic-clock helical transport), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$**—the architecture resolves both the **Dual Capability Wedge** and the register-pressure bottleneck of uniform quaternion attention:
1. **Algebraic Expressivity & Non-Strawman Complementarity (Stage 1, 78 matched models, 3–5 seeds):** Even against upgraded **Gated DeltaNet + NoPE** hybrids (which lift pure $K=60$ MQAR from `0.25 → 0.991` and solve reflection-generated $S_4$ and $S_5$ [`0.996`]), `GDN + NoPE` collapses completely to chance on non-solvable rotational $A_5$ (`0.014–0.034` composition, `0.051–0.054` joint $A_5$+MQAR at $L=96$), whereas `Gauge-RoPE` achieves **`1.000`** ($A_5$ composition at $L=192$), **`0.962 / 0.804`** (joint $A_5$+MQAR $K=16/60$), and **`0.953`** ($3/3$ seeds on $S_4$+MQAR) inside a single FA3 kernel. Conversely, testing $S_5 \not\subset SO(3)$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) exposes the exact ADE complementarity boundary between rotational `SO(3)` gauge transport and Householder recurrences.
2. **Real-BPE `124M` Pretraining & Causal `SO(3)` Autopsy (Stage 2, 3 seeds):** Trained on `500.17M` tokens (`85% FineWeb-Edu + 15% Python`) at `89.7%` of same-GPU RoPE speed, `Gauge-RoPE` beats both `standard_rope` and its parameter-matched `Exact-Twin` Abelian control **`3/3` seeds** across every core LM, code, and `16k` metric: `FW 5M = 3.5099 ± 0.0010` vs. `3.5326 ± 0.0080` (RoPE) and `3.5791 ± 0.0718` (Twin), `Py ≥12-indent = 2.8650 ± 0.0095` vs. `2.9439` / `3.0054`, and zero-shot `16k` Single-Doc Q4 `3.5436 ± 0.0370` (`+vm`, beating oracle Static YaRN `3.7786` by `-0.235` nats and causal Dynamic YaRN `4.8342` by `-1.291` nats). Zero-retrain causal autopsies confirm `6.30 ± 0.02×` spontaneous `axis_proj` growth against `wd = 0.1`, full 3D rank (`eff_rank = 2.097 ± 0.027` FW / `1.950 ± 0.030` Py), and **`+0.1124 ± 0.0369` nats `FW 5M` / `+10.51 ± 2.96` `WT-103` PPL / `+0.437 ± 0.351` nats `Py ≥12-ind`** degradation under norm-preserving 3D→1D Abelianization (`I2b_rank1_normpres`, which leaves all 15 invariant $v_0$ lanes intact).
3. **Real-BPE `124M` Stateful Transfer, Double Dissociation, & `2×` Lower Forgetting (Stage 3, 3 seeds):** `[POPULATE AFTER WAVE 4B-2/4B-3]`
4. **`1.25B` GQA `d_head = 128` Hardware & `64k` Precision Scaling (Stage 4, H100):** Using micro-tiled (`TILE_NB = 8`) `124+4` Dekker Triton kernels with GQA group-shared transport (`16:4` and `16:8`), a `1.17B` `Gauge-RoPE` model achieves **`85.9%` (`T=4k`)** and **`92.5%` (`T=16k`)** of same-GPU compiled `standard_gqa_rope` throughput, **`0.063°` max $SO(3)$ angle drift / `4.0e-6` backward relative error vs. `fp64`** across `65,536` consecutive non-Abelian multiplications, and **`0.999664` cosine similarity** at `T = 65,536` under hybrid `124 FP8 + 4 BF16` KV quantization (vs. `0.4147` for naive all-FP8).

---

## 1. Introduction

Modern sequence architectures face a persistent **Dual Capability Wedge**:
- **Softmax Transformers with RoPE or Abelian semantic clocks ($SO(2)$)** provide exact $O(T)$-capacity content-addressable retrieval (MQAR / needle-in-a-haystack) with immutable KV caches and peak FlashAttention-3 TensorCore utilization, yet are bounded by $\mathsf{TC}^0$ circuit complexity and fail to extrapolate non-solvable finite-group state tracking ($A_5$, $\mathsf{NC}^1$-complete) beyond training length (Merrill et al., 2024).
- **Recurrent State-Space and Householder Models (Mamba-2, Gated DeltaNet, DeltaProduct)** track reflection-generated groups ($S_4, S_5$) through non-commuting state transition matrices, yet compress history into a fixed-width state that degrades on high-cardinality associative recall—and even when hybridized with unmodified NoPE attention (`GDN + NoPE`), we prove empirically that rank-1 Householder updates fail completely on 3-cycle/5-cycle rotational $A_5$ state tracking (`0.014–0.054` at $L=96$).

**Core Question:** *Can exact non-Abelian parallel transport over $SO(3)$ be injected directly into standard FlashAttention-3—preserving write-once KV caches, associative retrieval capacity, and Hopper TensorCore efficiency—and does a real-BPE language model spontaneously exploit non-Abelian curvature during natural language and code pretraining?*

**Key Insight:** Standard RoPE applies a commutative $U(1) \cong SO(2)$ frame $R(\theta_t)$ to queries and keys so that inner products depend only on relative phase $R(\theta_t)^\top R(\theta_s) = R(\theta_t - \theta_s)$. Replacing $SO(2)$ on dedicated head fibers with an **input-dependent orthogonal representation $T_{G_t} \in SO(3)\oplus 1$** generated by the causal cumulative product $G_t = U_t U_{t-1} \cdots U_1 \in SU(2)$ yields exact **relative non-Abelian gauge invariance** inside unmodified dot-product attention:
$$\langle T_{G_t^*} q_t,\, T_{G_s^*} k_s \rangle = \langle q_t,\, T_{G_t G_s^*} k_s \rangle, \qquad G_t G_s^* = U_t U_{t-1} \cdots U_{s+1},$$
accompanied by **covariant value transport** $T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts}\, T_{G_s^*} v_s\right) = \sum_{s \le t} \alpha_{ts}\, T_{G_t G_s^*} v_s$. Because $T_{G_s^*} k_s$ and $T_{G_s^*} v_s$ depend *only* on position $s$, the KV cache remains strictly write-once and immutable, attention remains 100% standard `F.scaled_dot_product_attention(..., is_causal=True)`, and all non-Abelian composition reduces to an $O(T)$ associative quaternion prefix scan.

---

## 2. Mathematical Foundations: Graded-Fiber Gauge Transport & the ADE Boundary

### 2.1 Exact Relative Non-Abelian Invariance & Covariant Value Transport

Let $G_t \in \mathrm{Spin}(3) \cong SU(2)$ denote the causal unit-quaternion holonomy at token $t$, evolving via left multiplication $G_t = U_t \otimes G_{t-1}$ with $G_0 = 1$ and step rotation $U_t \in SU(2)$. Decompose each 4-channel fiber block $x = (x_0, \mathbf{x}) \in \mathbb{R} \oplus \mathbb{R}^3$ as a quaternion $x = x_0 + x_1\mathbf{i} + x_2\mathbf{j} + x_3\mathbf{k}$ and define the orthogonal **adjoint action** $T_G \in SO(3)\oplus 1 \subset SO(4)$:
$$T_G(x) \triangleq G \otimes x \otimes G^* = \big(x_0,\, R(G)\mathbf{x}\big), \qquad T_{G^*} = T_G^\top = T_G^{-1}.$$

**Proposition 1 (Exact Relative Holonomy & Immutable KV Cache).** *For any query $q_t$, key $k_s$, and value $v_s$ transformed locally at write time by $\tilde{q}_t = T_{G_t^*} q_t$, $\tilde{k}_s = T_{G_s^*} k_s$, $\tilde{v}_s = T_{G_s^*} v_s$, unmodified causal dot-product attention followed by local un-rotation $y_t = T_{G_t}\!\left(\sum_{s \le t} \alpha_{ts} \tilde{v}_s\right)$ satisfies:*
1. *Relative logit invariance:* $\langle \tilde{q}_t, \tilde{k}_s \rangle = \langle q_t, T_{G_t G_s^*} k_s \rangle$, depending strictly on the path-ordered interval holonomy $G_{t \leftarrow s} \triangleq G_t G_s^* = U_t \cdots U_{s+1}$.
2. *Covariant value transport:* $y_t = \sum_{s \le t} \alpha_{ts} T_{G_{t \leftarrow s}} v_s$, transporting value vectors along the exact non-Abelian path from $s$ to $t$.
3. *Write-once KV immutability & GQA sharing:* Under Grouped-Query Attention ($H_q = G \cdot H_{kv}$), sharing $(G_{t,h_k}, c_{t,h_k})$ across all $G$ query heads in KV group $h_k$ preserves (1)–(2) identically while cutting KV-cache memory and quaternion scan count by $G\times$.

### 2.2 Conformal Double-Cayley Map (`quat_cayley2`) & Exact $O(T)$ Lie-Group Backward

Rather than computing transcendental `sin`/`cos`/`rsqrt` on $\mathfrak{su}(2)$ vectors $\boldsymbol{\omega}_t \in \mathbb{R}^3$, we parameterize each step rotation via the rational **conformal double-Cayley map**:
$$U_t = \mathrm{cayley}_2(\boldsymbol{\omega}_t) = \frac{1 - \frac{1}{4}\|\boldsymbol{\omega}_t\|^2 + \boldsymbol{\omega}_t}{1 + \frac{1}{4}\|\boldsymbol{\omega}_t\|^2} \in SU(2), \qquad \|U_t\| = 1 \text{ identically}.$$
Because $U_t$ covers $SO(3)$ smoothly up to exact $180^\circ$ rotations as $\|\boldsymbol{\omega}_t\| \to 2$ with zero trigonometry, it fuses directly into a 2-level Triton `tl.associative_scan` kernel without materializing $U_t$ in HBM. Its analytical reverse-mode adjoint uses the exact $O(T)$ Lie-algebra reverse cumsum:
$$S_t = \sum_{\tau=t}^{T} \mathrm{Im}\!\left(G_\tau^* \otimes \nabla_{G_\tau}\mathcal{L}\right), \qquad \nabla_{U_t}\mathcal{L} = (G_t \otimes S_t) \otimes G_{t-1}^*,$$
followed by a 5-FLOP rational VJP for $\mathrm{cayley}_2$, verified to `< 4.0e-6` relative error vs. `fp64` at $T = 65,536$.

### 2.3 Zero-Base Generators vs. Larmor Collapse & the Two-Sided ADE Ladder

A critical geometric pitfall in naive non-Abelian RoPE is adding a fixed positional base frequency $\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$ to $\boldsymbol{\omega}_t$. By the Baker–Campbell–Hausdorff / rotating-wave averaging effect, rapid Larmor precession around $\boldsymbol{\omega}_{\text{base}}$ suppresses orthogonal generator components and collapses non-Abelian commutators back to $U(1)$. Setting **$\boldsymbol{\omega}_{\text{base}} \equiv \mathbf{0}$** (gated strictly by Paper 1's semantic clock increment $g_t \in [0, 1]$ so $\boldsymbol{\omega}_t = g_t \cdot W_{\text{axis}} x_t$) eliminates Larmor collapse and lets `SO(3)` pause ($g_t \approx 0 \implies U_t = 1$) across arbitrary prose distractors.

Algebraically, finite subgroups of $SO(3)$ follow the **ADE classification**: cyclic $C_n$, dihedral $D_n$, tetrahedral $A_4$, octahedral $S_4$, and icosahedral **$A_5$** (the smallest non-solvable simple group, $\mathsf{NC}^1$-complete via Barrington's theorem). Conversely, the full symmetric group **$S_5$** contains odd reflections ($\det = -1$) and satisfies $S_5 \not\subset SO(3)$ and $S_5 \not\subset SO(4)$—only embedding in $SO(5)$ via the 4D standard representation plus sign coordinate. This predicts a **sharp two-sided algebraic boundary**: `SO(3)` solves $A_4, S_4, A_5$ cleanly, fails $S_5$, and cleanly complements Householder recurrences (`GDN`) which natively generate reflections ($\det = -1$) yet fail rotational $A_5$.

---

## 3. Role-Split Graded-Fiber Architecture & Micro-Tiled Triton Kernels

### 3.1 Head-Pure Role Partition (Layout C at `124M` & `16:4` / `16:8` GQA at `1.25B`)

Uniformly replacing all attention heads with `SO(3)` incurs both a throughput penalty (`0.62×` RoPE at 192 chains/layer) and a long-range associative recall degradation. Informed by our Stage-1 head-purity ablation (§4.2), we adopt a **3-role CTA-uniform partition** where each head (or GQA KV group) specializes cleanly:
1. **Role 1 — Vault Heads (`2/12` at `124M`; `1/4` or `1/8` KV groups at `1.25B`):** Pure NoPE content channels (`60` at `d_head=64`; `124` at `d_head=128`) plus gentle linear Dekker helical damping ($\lambda_{\text{vault}} = 5\times 10^{-4}$, exact 14-bit double-`bf16` split in the trailing 4 channels) for untouched long-horizon retrieval without rotary aliasing.
2. **Role 2 — Abelian Helical Heads (`8/12` at `124M`; `2/4` or `5/8` KV groups at `1.25B`):** Paper-1 semantic-clock $SO(2)$ rotary + `60+4` / `124+4` Dekker helical damping (zero quaternion scans).
3. **Role 3 — 100% Head-Pure Zero-Base `SO(3)⊕1` Heads (`2/12` at `124M`; `1/4` or `2/8` KV groups at `1.25B`):** Zero Role-3 $SO(2)$ trigonometry. All content channels (`15` blocks $\times 4 = 60$ at `d_head=64`; `31` blocks $\times 4 = 124$ at `d_head=128`) evolve via independent zero-base `SO(3)⊕1` chains (`30` chains/layer at `124M`, `31` chains/layer at `1.25B` `16:4` GQA — L2-resident), with the trailing 4 Q/K channels carrying `14`-bit Dekker damping and trailing 4 V/Out channels passing through unrotated.

All parameters are strictly matched (`< 0.10%` spread) against `standard_rope` and an **Exact-Twin Abelian Control** (`split_abelian_twin_dekker_60_4`: identical `2V + 8Ab` heads, replacing Role 3's 15 `SO(3)⊕1` blocks with 30 content-gated zero-base $SO(2)$ rotary planes initialized to matched per-step angular displacement `std = 0.24*sqrt(2)/sqrt(d)`), with WGMMA-aligned SwiGLU widths (`d_ff % 16 == 0`).

### 3.2 Micro-Tiled (`TILE_NB = 8`) Triton Kernels & Hybrid `FP8 + BF16` KV Quantization

- **Register-Safe Micro-Tiling at `d_head = 128`:** Naively vectorizing all `31` `SO(3)` blocks (`NA_LANES = 32`) inside a single Triton QKV/Out backward block causes severe LLVM register spilling. Instead, Role-3 kernels iterate in static `8`-block micro-tiles (`for nb_start in tl.static_range(0, 31, 8)`), loading `G_t` once per tile and reusing it in registers across `K`, `V`, and all $G$ GQA query heads (accumulating $\nabla G_t$ in registers before a single HBM store).
- **Hybrid `(d_head - 4) FP8 E4M3FN + 4 BF16` KV Cache:** Because Dekker helical coordinates grow linearly with context length (`max |z| = 4,470.5` at `64k`), naive all-channel FP8 quantization destroys attention scores (`0.4147` cosine). Keeping the `d_head - 4` rotated content channels in `FP8 E4M3FN` while retaining only the 4 Dekker channels in `BF16` (`6.25%` overhead at `d_head=128`) preserves **`0.999664` cosine similarity at `T = 65,536`**.

---

## 4. Stage 1: Non-Strawman Hybrid Wedge, Head-Purity Ablation, & ADE Ceiling (`78` Models, `3–5` Seeds)

All Stage-1 models are matched at `~83k–87k` parameters (`< 0.2%` spread, `d=64, L=2`), audited across 3–5 random seeds with zero leakage (`34/34` mathematical/causality unit tests passing).

### 4.1 Dual Capability Wedge vs. Pure, `GDN+RoPE`, & Non-Strawman `GDN+NoPE` Hybrids

Upgrading `Gated DeltaNet + Attention` hybrids from RoPE to **pure NoPE** removes every positional wrap artifact—lifting pure $K=60$ MQAR from `0.252–0.295` to **`0.983–0.991`** and letting `GDN+NoPE` solve reflection-generated $S_4$+MQAR on converged seeds (`0.99+`) alongside $S_5$ (`0.996`). **Yet `GDN + NoPE` still collapses completely to chance on rotational $A_5$:**

| Arm (`d=64, L=2`, `3–5` Seeds) | `a5_compose` `L96 / L192` | Pure MQAR `K60` | `a5_mqar` `K16 / K60` (`L96`) | `s4_mqar` `K16 / K24` (`L96`) | `dyck2` `L96 / L160` pop | `pole` `U32` bal | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.502` | `0.119 / 0.049` | `0.423 / 0.396` *(1/3)* | — | — | `0.948 / 0.801` |
| `gdn_attn_layer_hybrid` (`1:1 RoPE`) | `0.013 / 0.013` | `0.295` | `0.094 / 0.043` | `0.140 / 0.093` | `0.787 / 0.667` | `0.540` | `0.827 / 0.549` |
| `gdn_attn_head_hybrid` (`2:2 RoPE`) | `0.071 / 0.015` | `0.252` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | **`0.996 / 0.941`** |
| **`gdn_nope_layer_hybrid` (`1:1 NoPE`)** | `0.014 / 0.018` | **`0.983`** | `0.107 / 0.051` | `0.712 / 0.696` *(2/3: 0.99)* | — | — | — |
| **`gdn_nope_head_hybrid` (`2:2 NoPE`)** | `0.034 / 0.015` | **`0.991`** | `0.108 / 0.054` | `0.396 / 0.389` *(1/3: 0.99)* | — | — | — |
| **`graded_so2_so3_cay2_stab` (`SO(3)`)** | **`1.000 / 1.000`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** *(3/3)* | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | — | `0.988 / 0.956` | `0.818` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` *(s0 `L48`: `0.940`)* |

**Two-Sided ADE Complementarity:** `so4_twin_qkv` confirms $S_5 \not\subset SO(4)$ (`0.009`), while `graded_so2_so5_cay2` breaks the $S_5$ barrier on Seed 0 (`L48 = 0.940`, `L96 = 0.401`) yet averages only `0.139 ± 0.228` across 3 seeds due to 10-generator optimization stiffness. Together with `GDN`'s `0.996` on $S_5$ and `0.014–0.054` collapse on $A_5$, this establishes a clean algebraic complementarity between `SO(3)` gauge attention and Householder recurrences.

### 4.2 Head-Purity Ablation (`a5_mqar_joint`, `K = 8..60`, `6,000` Steps)

Comparing intra-head mixed (`50% SO(2) + 50% SO(3)`), NoPE-mixed (`50% NoPE + 50% SO(3)`), and **100% head-pure `SO(3)`** heads (`graded_124m_pure_na`) at exact matched compute confirms that **head purity boosts joint $K=60$ OOD accuracy by `+8.9 pp` (`0.623 → 0.712`) and cuts seed SD by `2.4×` (`0.227 → 0.095`)** while lifting pure $K=60$ MQAR from `0.850 ± 0.225` to **`0.945 ± 0.036`** (`6×` tighter SD), directly motivating Layout C for `124M` pretraining.

---

## 5. Stage 2: Real-BPE `124M` Pretraining & Causal `SO(3)` Autopsy (`3` Seeds)

We pretrain three strictly parameter-matched `124M` GPT-2-BPE (`50,304`-vocab) models across 3 random seeds `{0, 1, 2}` for `7,630` steps (`500.17M` tokens, `T_train = 1,024`, `85% FineWeb-Edu + 15% Python`, `d_ff % 16 == 0`): Layout-C `split_pure_so3_dekker_60_4` (`123.51M`, `d_ff = 3040`), `split_abelian_twin_dekker_60_4` (`123.53M`, `d_ff = 3056`), and `standard_rope_124m` (`123.59M`, `d_ff = 3072`).

### Table 2: `124M` `85% FineWeb-Edu + 15% Python` (`500.17M` Tokens, `3`-Seed Mean ± SD, Unprobed `bf16`)

| Arm (`124M`, `n = 3`) | Comb `85/15` ↓ | `FW 5M` NLL ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` NLL ↓ | `Py ≥12-ind` ↓ | `Py rep8` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` KV Over / Unt (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** | **`3.2298 ± 0.0011`** | **`3.5099 ± 0.0010`** | **`61.15 ± 1.27`** | **`178.82 ± 6.81`** | **`1.6427 ± 0.0045`** | **`2.8650 ± 0.0095`** | **`0.4277 ± 0.0015`** | **`3.5645 ± 0.0535` / `3.5436 ± 0.0370`** | `0.758 / 0.784` (`0.776 / 0.638` raw) |
| **`standard_rope_124m`** | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `0.4376 ± 0.0049` | `6.3290 ± 0.0812` *(Static YaRN `3.7786`, Dyn `4.8342`)* | `0.076 / 0.096` raw |
| **`split_abelian_twin_dekker_60_4`** | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `0.4494 ± 0.0149` | `3.6126 ± 0.0507` / `3.6032 ± 0.0533` | `0.813 / 0.901` (**`0.844 / 0.776`** raw) |

**Key Findings (3/3 Confirmatory Sweep & Conformal Stability):**
1. **Consistent `3/3` Gains Across LM, Code, & `16k` Extrapolation:** `split_pure_so3` beats both `standard_rope` and `split_abelian_twin` on `3/3` seeds across `Comb 85/15` (`-0.0209 ± 0.0067` vs. RoPE), `FW 5M` (`-0.0227 ± 0.0072` vs. RoPE; `-0.0237 / -0.1508 / -0.0331` vs. Twin), `Py All` (`-0.0108 ± 0.0042`), `Py ≥12-ind` (`-0.0789 ± 0.0298` vs. RoPE; `-0.1404` vs. Twin), `Py rep8` (`-0.0099`), and zero-shot `16k` Single-Doc Q4 (`3.5436` `+vm`, beating oracle Static YaRN `3.7786` by `-0.235` nats and causal Dynamic YaRN `4.8342` by `-1.291` nats) while running at **`89.7%` of same-GPU RoPE speed** (`418.9k / 344.8k` tok/s, `1.28×` faster than Exact-Twin at `T=4k`).
2. **Conformal `quat_cayley2` Prevents Unbounded-Phase Aliasing:** On Seed 1, `Exact-Twin` experienced an unbounded-phase aliasing spike (`L1 mean |dphi| = 2.580 rad/tok ≈ 148°/tok`, `L2 = 2.148 rad/tok`, `FW 5M = 3.6618`) because linear `cumsum(dphi)` into `cos/sin` retains an $O(1)$ non-saturating gradient past $\pi/2$. By contrast, `quat_cayley2`'s self-damping $O(1/\|\boldsymbol{\omega}\|^2)$ Jacobian locked `SO(3)` to **`±0.0010` nats `FW 5M` SD across all 3 seeds** (`3.5093 / 3.5110 / 3.5093`). Excluding `Twin s1`, `SO(3)` still cleanly beat both stable Twin seeds (`s0, s2`) on every LM/code metric (`FW 5M: -0.0237 / -0.0331`, `Py ≥12-ind: -0.1119 / -0.0576`).
3. **Honest `16k` Frozen-Clock KV Trade-Off:** With `vault_mscale`, `SO(3)` achieves `0.758 / 0.784` (`>= 0.75 / >= 0.70`) at `16k`, while raw untouched recall (`0.638`) trails `Exact-Twin` (`0.776` raw) because `SO(3)⊕1`'s 15 invariant $v_0$ lanes on slow head `h = 10` (`λ_10 ≈ 6×10^{-4}`) introduce mild stale-write competition under the 400-step frozen-clock probe.

### Table 3: Zero-Retrain Causal `SO(3)` Autopsy (`3`-Seed Mean ± SD, Native `λ_vault = 5e-4`)

To test whether `SO(3)` heads spontaneously learn non-Abelian 3D transport on real language/code—and to neutralize the `(1+3)` vs. `(2+2)` invariant-$v_0$ confound against `Exact-Twin`—we fit per-block principal axes $\mathbf{u}_1$ on a disjoint `train_505M` tail (`|cos(u1_train, u1_val)| = 0.9924 ± 0.0007`) and apply norm-preserving rank-1 Abelianization (`I2b_rank1_normpres`: $\boldsymbol{\omega} \mapsto \operatorname{sign}(\boldsymbol{\omega}\cdot\mathbf{u}_1)\|\boldsymbol{\omega}\|\mathbf{u}_1$), which **preserves every single invariant $v_0$ lane and exact rotation magnitude while collapsing ONLY 3D non-commutativity to 1D $SO(2)$**:

| Condition (`n = 3`) | `axis_proj` Growth | `eff_rank` (FW / Py) | `qcomm` (FW / Py) | `Δ FW 5M` NLL | `Δ WT-103` PPL | `Δ LAMBADA` PPL | `Δ Py ≥12-ind` | `Δ doc16k Q4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** (`λ_v = 5e-4`) | **`6.30 ± 0.02×`** | **`2.097 ± 0.027`** / **`1.950 ± 0.030`** | **`0.357 ± 0.032`** / **`0.270 ± 0.021`** | `0.0000` | `0.00` | `0.00` | `0.000` | `0.0000` |
| **`I2a_rank1_proj`** | — | — | — | `+0.1016 ± 0.0328` | `+9.70 ± 2.64` | `+5.72 ± 1.01` | `+0.440 ± 0.361` | `+0.1366 ± 0.0162` |
| **`I2b_rank1_normpres`** *(3D→1D)* | — | — | — | **`+0.1124 ± 0.0369`** | **`+10.51 ± 2.96`** | **`+9.32 ± 1.47`** | **`+0.437 ± 0.351`** | **`+0.1375 ± 0.0173`** |
| **`I1_zero_so3`** *(0 on `2/12` heads)* | — | — | — | `+1.1759 ± 0.5386` | `+311.5 ± 186.5` | `+4859 ± 3429` | `+2.180 ± 1.395` | `+1.2248 ± 0.5084` |

Collapsing ONLY 3D axis geometry (`I2b`, preserving all 15 $v_0$ lanes) degrades `FW 5M` by **`+0.1124 ± 0.0369` nats** (`5×` the advantage over RoPE, dropping `SO(3)` from `3.510 → 3.622`, far below RoPE `3.533` on `3/3` seeds), `WT-103` by `+10.51` PPL, `doc16k Q4` by `+0.1375` nats, and `Py All` (`+0.0681 ± 0.0351`, below both RoPE and Twin on `3/3` seeds; `Py ≥12-ind`: `+0.637 / +0.642 / +0.031`, where `s2` concentrated its strongest 3D off-axis holonomy in prose [`ΔFW = +0.1544`, `ΔWT = +13.88`]).

---

## 6. Stage 3: Real-BPE `124M` Stateful Transfer, Causal Double Dissociation, & Low-Forgetting Consolidation (`3` Seeds, Untouched `v1.4`)

> **`[PENDING WAVE 4B-2 & CONDITIONAL 4B-3 — DO NOT PRE-FILL UNTIL HELD-OUT SEEDS 1 & 2 COMPLETE]`**

### Table 4 (Schema): Unrestricted `50,304`-Vocab Top-1 Accuracy, `I2b` Double Dissociation, & LM Forgetting (`v1.4`: `w_kl = 0.25 → 1.60` @ `1600`, `50/50` FW/Py, `5%` Pure-NOOP)

| Suite (`T <= 1024` up to `L=192`) | Arm (`124M`) | `L=16` (ID) | `L=64` | `L=96` | `L=128` | `L=192` | `K=32` (`L96 / L192`) | `I2b` KO (`L16 / L96`) | `NOOP` `L16/96/128` (`Base → I2b`) | `Δ FW / Py` NLL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `py_a5_dict` *(primary 3-seed)* | `split_pure_so3` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` |
| `py_a5_dict` *(primary 3-seed)* | `split_abelian_twin` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | — | `[s0..s2]` | `[s0..s2]` |
| `py_a5_dict` *(primary 3-seed)* | `standard_rope_124m` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | — | `[s0..s2]` | `[s0..s2]` |
| `py_a5_dict` *(s0 scratch)* | `split_pure_so3` (`rand`) | `0.066` | `0.059` | `0.094` | `0.059` | `0.078` | `0.043 / 0.020` | `0.074 / 0.102` | `0.078/0.051/0.066` | `FW=19.75` |
| `english_a5_ledger` v2 *(prose + unseen FW distractors)* | `split_pure_so3` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` | `[s0..s2]` |
| `english_a5_ledger` v2 | `split_abelian_twin` | `[s0 / s0..s2]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | — | `[...]` | `[...]` |
| `english_a5_ledger` v2 | `standard_rope_124m` | `[s0 / s0..s2]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | — | `[...]` | `[...]` |
| `english_a5_ledger` v2 *(s0 scratch)* | `split_pure_so3` (`rand`) | `0.074` | `0.086` | `0.051` | `0.051` | `0.059` | `0.051 / 0.035` | `0.066 / 0.051` | `0.070/0.094/0.098` | `FW=15.87` |

---

## 7. Stage 4: `1.25B` GQA (`d_head = 128`) H100 Throughput & `64k` Precision Scaling

We benchmark our micro-tiled (`TILE_NB = 8`) `124+4` Dekker GQA implementation (`gauge_rope/graded_gqa_128.py`) on a single **NVIDIA H100 80GB HBM3** against strictly parameter-matched `standard_gqa_rope` (`24` layers, `d_model = 2048`, `H_q = 16`, `d_head = 128`, `d_ff % 16 == 0`) in both **`16:4` Llama-3 GQA** (`1.17B`, `1` Vault + `2` Abelian + `1` Pure 31-Block `SO(3)⊕1` KV group; `+0.0548%` param diff) and **`16:8` 2-Timescale GQA** (`1.22B`, `1` Vault + `5` Abelian + `2` Pure `SO(3)⊕1` KV groups; `-0.0888%` param diff).

- **Micro-Tiled Triton Numerical Parity (`fp32` vs. PyTorch reference):** `16:4` max rel err **`1.91e-6` fwd / `2.00e-7` bwd**; `16:8` **`3.81e-6` fwd / `2.20e-7` bwd** (exact pure-`fp32` KV-cache `T=1` decode vs. parallel prefill rel err `1.74e-7`).
- **Compiled Training & `CUDAGraph` Decode (Same-GPU H100, `bf16`):**

| Regime (`1.17B`–`1.22B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4` (`TILE_NB=8`)** | Throughput Ratio |
| :--- | ---: | ---: | ---: |
| **`16:4` Train `T = 1,024`** (`B=8`, `tok/s`) | `73,965.6` (`16.46 GB`) | **`63,194.9`** (`17.80 GB`) | **`0.854×`** |
| **`16:4` Train `T = 4,096`** (`B=2`, `tok/s`) | `63,929.3` (`16.47 GB`) | **`54,907.4`** (`17.80 GB`) | **`0.859×`** |
| **`16:4` Train `T = 16,384`** (`B=1`, `tok/s`) | `43,913.0` (`30.78 GB`) | **`40,611.0`** (`33.30 GB`) | **`0.925×`** |
| **`16:4` `CUDAGraph` `T=1` `B=1`** (`KV=4k`, eager step) | `353.9` (`2.826 ms`) | **`207.5`** (`4.820 ms`) | **`0.586×`** |
| **`16:4` `CUDAGraph` `T=1` `B=32`** (`KV=4k`, eager step) | `5,964.8` (`5.365 ms`) | **`4,139.4`** (`7.731 ms`) | **`0.694×`** |
| **`16:8` (2-Timescale `SO(3)`) Train `T = 4,096`** (`B=2`) | `61,854.8` | **`52,353.3`** | **`0.846×`** |
| **`16:8` (2-Timescale `SO(3)`) `CUDAGraph` `B=32`** | `4,240.7` | **`3,253.0`** | **`0.767×`** |

At `T = 16,384`, `Gauge-RoPE` reaches **`92.5%` of standard GQA RoPE** because $O(T^2)$ Hopper FA3 dominates while GQA amortizes the $O(T)$ quaternion scan `4×`. The conservative `CUDAGraph` decode gap (`+83–99 µs/layer`) reflects capturing unfused eager PyTorch `T=1` EMA/Cayley ops plus `BLOCK_T=32` prefill kernels; fusing the `T=1` update into a single decode kernel is standard inference engineering.

- **Live `T = 65,536` (`64k`) Precision & Hybrid `124 FP8 + 4 BF16` KV Audit (Single Layer, `d=2048, 16:4`):**
  - **Forward Latency & Memory:** **`84.01 ms`**, **`1.87 GB` peak VRAM** ($O(T)$ memory, zero `enable_gqa + attn_mask` OOM fallback).
  - **Dekker `124+4` vs. Single-`bf16` Decay Error (`t=65,535`, `max |z| = 4470.5`):** **`0.0168` nats** vs. `6.0542` nats (**`361×` sharper**).
  - **Hybrid `124 FP8 E4M3FN + 4 BF16` KV Cosine Similarity:** **`0.999664`** overall (**`0.999663`** on Pure `SO(3)` group) vs. **`0.414700`** for naive all-128 FP8.
  - **`64k` `fast_cayley_quat_scan` vs. Exact `fp64`:** `finite = True`, unit-norm drift **`1.80e-7`**, max $SO(3)$ rotation angle error **`0.0634°`** over `65,536` consecutive non-Abelian products, backward relative error **`4.00e-6`** (cosine **`1.0000000`**).

---

## 8. Limitations & Scope Boundaries

1. **Trained Pretraining Scale:** Real-BPE language model pretraining is conducted at `124M` parameters (`500.17M` tokens, `~0.2×` Chinchilla); `1.25B` GQA results establish hardware throughput, `CUDAGraph` decode, and `64k` numerical/FP8-KV scalability rather than `1.25B` pretraining perplexity.
2. **Algebraic Reflection Boundary ($S_5 \not\subset SO(3)$):** `SO(3)` solves all finite rotational groups ($A_4, S_4, A_5$) inside FA3 but cannot represent odd reflections ($S_5$: `0.007`), where Householder recurrences (`GDN`: `0.996`) complement `SO(3)`.
3. **Invariant $v_0$ Subspace Trade-Off & Stage-3 Synthetic Framing:** `[FINALIZE WITH 3-SEED NUMBERS AFTER WAVE 4B]`
