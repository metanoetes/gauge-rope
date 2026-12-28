# Non-Abelian Graded-Fiber Gauge Attention: Exact $SO(3)\oplus 1$ Parallel Transport Inside Unmodified FlashAttention

> **Release `v1.2` (`2026-12-28`):** Complete, audited mechanism, complexity-theory, and hardware-feasibility manuscript across all four stages plus `v1.1` & `v1.2` referee-proofing closures (`114` Stage-1 matched models including `CoPE`, `LieRE`, static `SO(3)-RoPE`, content-gated `GeoPE-Additive`, and sequential `SO(3)` `Q/K`-only; Stage-2 5-arm 3-seed `124M` pretraining including `Conformal-Abelian` and byte-identical `15`-$v_0$-lane `GeoPE-Additive` + Random-Axis `I2b` + Paired `+1,000`-step recovery; Stage-3 confirmatory `v1.4` `FAIL` & exploratory post-waiver `v1.5`; Stage-4 `1.25B` GQA `d_head = 128` H100 training, symmetric fused `T=1` Triton decode, and `64k` precision audit; and a complete **`PASS / FAIL / WAIVER` Pre-Registration Scorecard**). Every table cell is populated verbatim from committed raw JSON artifacts.

---

## Abstract

Standard Softmax attention with Rotary Position Embeddings (`RoPE`) and content-gated Abelian clocks ($U(1) \cong SO(2)$) is restricted to commutative transport, placing non-solvable word problems such as the alternating group $A_5$ outside fixed-depth $\mathsf{TC}^0$ Transformers, while recurrent linear-attention models trade associative memory capacity for sequential state updates. We present a mechanism, complexity-theory, and hardware-feasibility study of **Non-Abelian Graded-Fiber Gauge Attention (`Gauge-RoPE`)**, embedding exact $SO(3)\oplus 1$ parallel transport—composed via the conformal quaternion Cayley / inverse-stereographic map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`)—directly into the $Q$, $K$, $V$, and output projections of **100% unmodified standard scaled dot-product attention** (PyTorch `F.scaled_dot_product_attention` / FlashAttention, compatible with FA2/FA3/cuDNN SDPA) with write-once immutable KV caches and $O(T)$ memory.

Partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$**—resolves both the Dual Capability Wedge and quaternion register pressure:
1. **Stage 1 (`114` matched models, `3–5` seeds):** Upgraded **`GDN + NoPE`** hybrids (`0.983–0.991` pure MQAR, `0.996` $S_5$), **`CoPE`** (`0.947` MQAR), **`LieRE`** (`0.018` $A_5$), static **`SO(3)-RoPE`/`QuatRoPE`** (`0.014` $A_5$), content-gated **`GeoPE-Additive`** (full `QKV+Out`, `0.801` MQAR, `0.017` $A_5$), and sequential **`SO(3)` `Q/K`-only** (`0.999` ID `L16` → `0.021` `L96`, `0.807` MQAR) ALL collapse to chance on OOD rotational $A_5$—proving both multiplicative non-Abelian path integration and covariant Value transport are individually necessary. `Gauge-RoPE` achieves **`1.000`** ($A_5$ `L=192`), **`0.962 / 0.804`** ($A_5$+MQAR `K=16/60`), and **`0.953`** (`3/3` $S_4$+MQAR) inside unmodified SDPA; $S_5$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) expose the exact ADE boundary.
2. **Stage 2 (`124M`, `500.04M` tokens, `5` arms × `3` seeds):** A 3-step from-scratch decomposition isolates parameterization, invariant $v_0$ lanes, and non-Abelian commutators at `89.7%` of RoPE training speed: replacing linear `Exact-Twin` (`FW 5M` `3.5791 ± 0.0718`) with `Conformal-Abelian` (`3.5786 ± 0.0126`) cuts seed SD `5.7×` without mean gain (`-0.0005`); adding the `15` $v_0$ lanes + 3D sphere via byte-identical **`GeoPE-Additive`** ($\exp(\sum \log U_\tau)$, `3.5414 ± 0.0081`) recovers `-0.0371` nats (matching `standard_rope` `3.5326`); and restoring *only* non-Abelian commutators ($\prod U_\tau$) in **`Gauge-RoPE`** (`3.5099 ± 0.0010`) yields a **`3/3` sweep over `GeoPE-Additive` on every LM/code metric** (`-0.0316` `FW 5M`, `-2.88` `WT-103`, `-13.42` `LAMBADA`, `-0.0231` `Py All`, `-0.0844` `Py ≥12-ind`, `-0.0168` `doc16k Q4 +vm`). Native `16k` frozen-clock untouched recall (`0.638` vs. `GeoPE-Additive` `0.828`) misses our gate (`S2-G2: FAIL`) until `vault_mscale` (`0.784`). Paired `+1,000`-step `I2b` recovery heals `92.1%` of the zero-retrain shock (`+0.1124`; random-axis `+0.2715`), while a persistent **`+0.0082 ± 0.0006` `FW 5M` (`p < 1e-4`, `3/3`), `+0.94` `WT-103` (`3/3`), and `+0.0449` `Py ≥12-ind` (`3/3`)** 3D capacity gap remains.
3. **Stage 3 (`124M` real-BPE transfer, `3` seeds):** Frozen confirmatory `v1.4` fails on held-out seeds (`0/4`, `FAIL`; Wave 4B-3 halted `NO-GO`) due to a KL/LR Fisher barrier. Second-generation `v1.5` missed its literal Step-1 binary gate (`0/2`; `s2` `ΔFW = +0.0505`, overridden by a disclosed `+0.0005` waiver) and Step-2 `s0` failed preregistered `NOOP >= 0.95` (`0.289/0.340`), making `v1.5` strictly **exploratory post-waiver** (`0/3` pass all 4 criteria simultaneously); exploratorily, `v1.5` yields `2/3` `SO(3)` OOD (`L96 = 85.2% / 77.0%`, `K=32 L96 = 82.0% / 72.3%`, `I2b → 3.1% / 7.0%`) with `2.6×–4.0×` lower LM forgetting than non-grokked `SO(3) s1`, non-strawman `Exact-Twin` (`0/3` OOD), and `RoPE` (`0/3`).
4. **Stage 4 (`1.25B` GQA `d_head = 128` H100 systems):** Micro-tiled (`TILE_NB = 8`) `1.17B` `16:4` `Gauge-RoPE` reaches **`85.9%` (`4k`)** and **`92.5%` (`16k`)** of compiled GQA RoPE training throughput. Symmetric fused `T=1` Triton decode kernels (`fp32` parity `1.4e-5`) lift `CUDAGraph` decode from `0.592–0.764×` unfused to **`0.880×` (`0.922×` fused in-proj) at `16:4 B=1`, `0.918×` at `16:4 B=32`, and `0.883–0.958×` at `16:8`** vs. equally fused Triton GQA RoPE, with **`0.0634°` max $SO(3)$ drift / `4.0e-6` backward error vs. `fp64`** and **`0.999664` cosine at `64k`** under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` total KV memory vs. `0.4147` all-FP8).

---

## 1. Introduction

Modern sequence architectures face a persistent **Dual Capability Wedge**:
- **Softmax Transformers with RoPE, geometric/Lie-group spatial RoPE (`LieRE`, `GeoPE`, `QuatRoPE`, `SO(3)-RoPE`), contextual scalar indexing (`CoPE`, Golovneva et al., NeurIPS 2024), or Abelian semantic clocks ($SO(2)$)** provide exact $O(T)$-capacity content-addressable retrieval (MQAR / needle-in-a-haystack) with write-once KV caches and peak standard SDPA / FlashAttention TensorCore utilization, yet are bounded by $\mathsf{TC}^0$ circuit complexity and fail to extrapolate non-solvable finite-group state tracking ($A_5$, $\mathsf{NC}^1$-complete) beyond training length (Merrill et al., 2024).
- **Recurrent State-Space and Householder Models (Mamba-2, Gated DeltaNet, DeltaProduct)** track reflection-generated groups ($S_4, S_5$) through non-commuting state transition matrices, yet compress history into a fixed-width state that degrades on high-cardinality associative recall—and even when hybridized with unmodified NoPE attention (`GDN + NoPE`), we prove empirically that rank-1 Householder updates fail completely on 3-cycle/5-cycle rotational $A_5$ state tracking (`0.014–0.054` at $L=96$).

**Core Question:** *Can exact non-Abelian parallel transport over $SO(3)$ be injected directly into 100% unmodified standard scaled dot-product attention—preserving write-once KV caches, associative retrieval capacity, and FlashAttention / SDPA TensorCore efficiency—and does a real-BPE language model causally exploit non-Abelian 3D geometry beyond parameterization and invariant-subspace effects?*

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

### 2.2 Conformal Quaternion Cayley Map (`quat_cayley2`) & Exact $O(T)$ Lie-Group Backward

Rather than computing transcendental `sin`/`cos`/`rsqrt` on $\mathfrak{su}(2)$ vectors $\boldsymbol{\omega}_t \in \mathbb{R}^3$, we parameterize each step quaternion via the textbook **conformal quaternion Cayley / inverse-stereographic map** (the $[1/1]$ Padé approximant of $\exp(\boldsymbol{\omega}_t)$ in $\mathbb{H}$, implemented under symbol `quat_cayley2`):
$$U_t = \mathrm{Cay}_{\mathbb{H}}\!\left(\frac{\boldsymbol{\omega}_t}{2}\right) = \left(1 + \frac{\boldsymbol{\omega}_t}{2}\right)\left(1 - \frac{\boldsymbol{\omega}_t}{2}\right)^{-1} = \frac{1 - \frac{1}{4}\|\boldsymbol{\omega}_t\|^2 + \boldsymbol{\omega}_t}{1 + \frac{1}{4}\|\boldsymbol{\omega}_t\|^2} \in SU(2), \qquad \|U_t\| = 1 \text{ identically}.$$
This map is strictly conformal on $\mathbb{R}^3 \to S^3$ (global Jacobian condition number $\kappa \equiv 1.0$, zero trigonometry) and fuses directly into a 2-level Triton `tl.associative_scan` kernel without materializing $U_t$ in HBM. Because the adjoint double cover $\mathrm{Ad}: SU(2) \to SO(3)$ doubles the rotation angle ($R(\exp(\boldsymbol{\omega})) = \exp([2\boldsymbol{\omega}]_\times)$), this single Cayley map on $SU(2)$ induces the squared Cayley matrix $R(U_t) = \mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}_t]_\times / 2)^2 \in SO(3)$ (verified to `< 1e-14` in `fp64`), placing exact $180^\circ$ rotations smoothly on the finite equator $\|\boldsymbol{\omega}_t\| = 2$ and pushing the stereographic pole $(-1, \mathbf{0}) \in SU(2)$ to $360^\circ$ in $SO(3)$ (unlike a single $SO(3)$ matrix Cayley map, which has a pole at $180^\circ$). Its analytical reverse-mode adjoint uses the exact $O(T)$ Lie-algebra reverse cumsum:
$$S_t = \sum_{\tau=t}^{T} \mathrm{Im}\!\left(G_\tau^* \otimes \nabla_{G_\tau}\mathcal{L}\right), \qquad \nabla_{U_t}\mathcal{L} = (G_t \otimes S_t) \otimes G_{t-1}^*,$$
followed by the exact 5-op rational VJP $\nabla_{\boldsymbol{\omega}_t}\mathcal{L} = \frac{1}{d}\nabla_{\mathbf{u}_t}\mathcal{L} - \frac{1}{d^2}(\nabla_{u_{t,0}}\mathcal{L} + \frac{1}{2}\langle \boldsymbol{\omega}_t, \nabla_{\mathbf{u}_t}\mathcal{L}\rangle)\boldsymbol{\omega}_t$ ($r = \frac{1}{4}\|\boldsymbol{\omega}_t\|^2, d = 1+r$), verified to `< 4.0e-6` relative error vs. `fp64` at $T = 65,536$.

### 2.3 Zero-Base Generators vs. Larmor Precession & the Two-Sided ADE Ladder

Adding a fixed positional base frequency $\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$ to $\boldsymbol{\omega}_t$ induces Larmor precession around $\boldsymbol{\omega}_{\text{base}}$; in the high-frequency regime, rotating-wave averaging suppresses orthogonal generator components toward $U(1)$. Empirically (§4.1), even a moderate RoPE-spectrum base $\boldsymbol{\omega}_{\text{base}} = (0.5\theta_b, 0, 0)$ (whose slowest block sits at $0.0047$ rad/step in $\mathfrak{su}(2)$ [$0.0095$ rad/step in $SO(3)$], allowing partial slow-block routing) degrades `a5_compose` `L=192` (`1.000 → 0.938 ± 0.107`, `s2 = 0.815`) and destabilizes joint $K=60$ MQAR (`s1` drops to `0.646` pure / `0.606` joint). Setting **$\boldsymbol{\omega}_{\text{base}} \equiv \mathbf{0}$** (gated strictly by Paper 1's semantic clock increment $g_t \in [0, 1]$ so $\boldsymbol{\omega}_t = g_t \cdot W_{\text{axis}} x_t$) removes base precession cleanly and guarantees exact pausing ($g_t \approx 0 \implies U_t = 1$) across arbitrary prose distractors.

Algebraically, finite subgroups of $SO(3)$ follow the **ADE classification**: cyclic $C_n$, dihedral $D_n$, tetrahedral $A_4$, octahedral $S_4$, and icosahedral **$A_5$** (the smallest non-solvable simple group, $\mathsf{NC}^1$-complete via Barrington's theorem). Conversely, the full symmetric group **$S_5$** contains odd reflections ($\det = -1$) and satisfies $S_5 \not\subset SO(3)$ and $S_5 \not\subset SO(4)$—only embedding in $SO(5)$ via the 4D standard representation plus sign coordinate (where `so5_cayley2` genuinely squares the $5\times 5$ matrix Cayley map $\mathrm{Cay}_{SO(5)}(A/2)^2$). This predicts a **sharp two-sided algebraic boundary**: `SO(3)` solves $A_4, S_4, A_5$ cleanly, fails $S_5$, and cleanly complements Householder recurrences (`GDN`) which natively generate reflections ($\det = -1$) yet fail rotational $A_5$.

---

## 3. Role-Split Graded-Fiber Architecture & Micro-Tiled Triton Kernels

### 3.1 Head-Pure Role Partition (Layout C at `124M` & `16:4` / `16:8` GQA at `1.25B`)

Uniformly replacing all attention heads with `SO(3)` incurs both a throughput penalty (`0.62×` RoPE at 192 chains/layer) and long-range associative recall degradation. Informed by our Stage-1 head-purity ablation (§4.2), we adopt a **3-role CTA-uniform partition** where each head (or GQA KV group) specializes cleanly:
1. **Role 1 — Vault Heads (`2/12` at `124M`; `1/4` or `1/8` KV groups at `1.25B`):** Pure NoPE content channels (`60` at `d_head=64`; `124` at `d_head=128`) plus gentle linear Dekker helical damping ($\lambda_{\text{vault}} = 5\times 10^{-4}$, exact 14-bit double-`bf16` split in the trailing 4 channels) for untouched long-horizon retrieval without rotary aliasing.
2. **Role 2 — Abelian Helical Heads (`8/12` at `124M`; `2/4` or `5/8` KV groups at `1.25B`):** Paper-1 semantic-clock $SO(2)$ rotary + `60+4` / `124+4` Dekker helical damping (zero quaternion scans).
3. **Role 3 — 100% Head-Pure Zero-Base `SO(3)⊕1` Heads (`2/12` at `124M`; `1/4` or `2/8` KV groups at `1.25B`):** Zero Role-3 $SO(2)$ trigonometry. All content channels (`15` blocks $\times 4 = 60$ at `d_head=64`; `31` blocks $\times 4 = 124$ at `d_head=128`) evolve via independent zero-base `SO(3)⊕1` chains (`30` chains/layer at `124M`, `31` chains/layer at `1.25B` `16:4` GQA — L2-resident), with the trailing 4 Q/K channels carrying `14`-bit Dekker damping and trailing 4 V/Out channels passing through unrotated.

All `124M` arms are strictly parameter-matched (`< 0.10%` spread, WGMMA-aligned `d_ff % 16 == 0`) against `standard_rope` (`123.59M`, `d_ff = 3072`) and three matched Role-3 geometric controls:
- **`Exact-Twin`** (`split_abelian_twin_dekker_60_4`, `123.53M`, `d_ff = 3056`): 30 zero-base $SO(2)$ planes (`0` $v_0$ lanes), linear `dphi = g * a`, `std = 0.24*sqrt(2)/sqrt(d)`.
- **`Conformal-Abelian`** (`split_conformal_abelian_dekker_60_4`, `123.53M`, `d_ff = 3056`, `v1.1`): 30 zero-base $SO(2)$ planes (`0` $v_0$ lanes), exact 1D conformal Cayley restriction `dphi = 4 * atan(0.5 * g * a)`, `std = 0.12*sqrt(2)/sqrt(d)`.
- **`GeoPE-Additive`** (`split_geope_additive_dekker_60_4`, **`123,510,802` params, `d_ff = 3040`**, `v1.2`): **byte-for-byte identical** to `Gauge-RoPE` (`split_pure_so3_dekker_60_4`) in every parameter, initialization, `15` invariant $v_0$ lanes, per-step conformal self-damping, and covariant `Q/K/V/Out` Triton kernels—replacing *only* non-Abelian left multiplication $G_t = \prod_{\tau=1}^t U_\tau$ with `GeoPE`'s commutative Lie-algebra sum $G_t = \exp\!\big(\sum_{\tau=1}^t \log\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_\tau/2)\big)$ (identical to `Gauge-RoPE` at $T=1$ to `< 1e-15`, dropping *exclusively* the non-Abelian commutators $[\log U_a, \log U_b]$).

### 3.2 Micro-Tiled (`TILE_NB = 8`) Triton Kernels, Fused `T=1` Decode, & Hybrid `FP8 + BF16` KV Quantization

- **Register-Safe Micro-Tiling at `d_head = 128`:** Role-3 training kernels iterate in static `8`-block micro-tiles (`for nb_start in tl.static_range(0, 31, 8)`), loading `G_t` once per tile and reusing it in registers across `K`, `V`, and all $G$ GQA query heads before a single HBM store of $\nabla G_t$.
- **Symmetric Fused `T=1` Triton Decode Kernels (`v1.2`):** At $T=1$, all 31 blocks fit in a single 32-lane warp; fusing EMA update, novelty gate, clock increment, Dekker split, `quat_cayley2`, `quat_mul`, Q/K/V rotation, and direct `k_cache`/`v_cache` scatter into one CTA-uniform kernel (plus a dedicated `T=1` output un-rotation kernel) eliminates ~45 eager kernel launches/layer. For strict apples-to-apples fairness, we implement an identical fused `T=1` Triton RoPE + KV-scatter kernel for `Standard GQA RoPE`.
- **Hybrid `(d_head - 4) FP8 E4M3FN + 4 BF16` KV Cache:** Keeping the `d_head - 4` rotated content channels of `K` (and all `d_head` channels of `V`) in `FP8 E4M3FN` while retaining only the 4 Dekker `K` channels in `BF16` (**`+1.56%` total KV overhead** [`3.125%` on `K`, `0%` on `V`] at `d_head = 128`) preserves **`0.999664` cosine similarity at `T = 65,536`**.

---

## 4. Stage 1: Non-Strawman Hybrid, `CoPE`, & Geometric-RoPE Wedge + ADE Ceiling (`114` Models, `3–5` Seeds)

All `114` Stage-1 models (including `12` `v1.1` `CoPE`/Larmor runs and `24` `v1.2` geometric-RoPE runs) are matched at `~80k–87k` parameters (`< 1%` within-task spread, `d=64, L=2`), audited across 3–5 random seeds with zero leakage (`54/54` unit tests passing under Python `3.12`).

### 4.1 Dual Capability Wedge & Double Necessity Against `LieRE`, `GeoPE`, `QuatRoPE`, `SO(3)-RoPE`, `CoPE`, and `GDN+NoPE`

Upgrading `Gated DeltaNet + Attention` hybrids to pure NoPE lifts pure $K=60$ MQAR to `0.983–0.991` and solves $S_4$/$S_5$ (`0.996`), and **`CoPE`** solves pure $K=60$ MQAR (`0.947`). Likewise, all four matched geometric/Lie-group RoPE baselines—canonical 1D **`LieRE`** (`exp(t A_h)`), static **`SO(3)-RoPE`/`QuatRoPE`** (`exp(t w_{h,b})` on $Q/K$), content-gated **`GeoPE-Additive`** (full covariant `QKV+Out`, dropping only commutators), and sequential **`SO(3)` `Q/K`-only** (our exact non-Abelian quaternion scan $G_t = U_t \cdots U_1$ on $Q/K$ only)—**collapse completely to chance on OOD rotational $A_5$**:

| Arm (`d=64, L=2`, `3–5` Seeds) | `a5_compose` `L96 / L192` | Pure MQAR `K60` | `a5_mqar` `K16 / K60` (`L96`) | `s4_mqar` `K16 / K24` (`L96`) | `dyck2` `L96 / L160` pop | `pole` `U32` bal | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| `cope_baseline` (NeurIPS '24) | `0.017 / 0.018` | `0.947` | `0.105 / 0.047` | — | — | — | — |
| **`liere_1d`** (`LieRE`, ICML '25) | `0.018 / 0.017` | `0.308` *(K16 `.707`)* | `0.102 / 0.041` | — | — | — | — |
| **`so3_rope_static`** (`SO(3)-RoPE`/`QuatRoPE`) | `0.014 / 0.016` | `0.584` *(K16 `1.00`)* | `0.105 / 0.049` | — | — | — | — |
| **`geope_additive_qkv`** (`GeoPE`, full `QKV+Out`) | `0.017 / 0.013` | `0.801` *(K32 `.988`)* | `0.091 / 0.038` | — | — | — | — |
| **`graded_so3_qk_only`** (Non-Abelian scan, **`Q/K` only**) | `0.021 / 0.013` *(ID `L16 .999`)* | `0.807` *(K32 `.987`)* | `0.114 / 0.044` | — | — | — | — |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.502` | `0.119 / 0.049` | `0.423 / 0.396` *(1/3)* | — | — | `0.948 / 0.801` |
| `gdn_attn_layer_hybrid` (`1:1 RoPE`) | `0.013 / 0.013` | `0.295` | `0.094 / 0.043` | `0.140 / 0.093` | `0.787 / 0.667` | `0.540` | `0.827 / 0.549` |
| `gdn_attn_head_hybrid` (`2:2 RoPE`) | `0.071 / 0.015` | `0.252` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | **`0.996 / 0.941`** |
| `gdn_nope_layer_hybrid` (`1:1 NoPE`) | `0.014 / 0.018` | **`0.983`** | `0.107 / 0.051` | `0.712 / 0.696` *(2/3)* | — | — | — |
| `gdn_nope_head_hybrid` (`2:2 NoPE`) | `0.034 / 0.015` | **`0.991`** | `0.108 / 0.054` | `0.396 / 0.389` *(1/3)* | — | — | — |
| **`Gauge-RoPE` (`SO(3)`)*** | **`1.000 / 1.000`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** *(3/3)* | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `graded_so2_so3_cay2_larmor` ($\boldsymbol{\omega}_{\text{base}}\neq 0$) | `0.999 / 0.938` | `0.881` | `0.985 / 0.800` *(s1 `.606`)* | — | — | — | — |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | — | `0.988 / 0.956` | `0.818` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` *(s0 `L48`: `.940`)* |

*\*Table 1 note: `a5_compose`, `dyck2`, and `pole` report uncapped `graded_so2_so3_cay2`; `a5_mqar`, `s4_mqar`, and `s5_swap` report `graded_so2_so3_cay2_stab` (`_cap_slow_na_lam = True`).*

**Double Necessity & Two-Sided ADE Complementarity:** `geope_additive_qkv` (which retains covariant `QKV+Out` sandwich transport but drops commutators via $\exp(\sum \log U_\tau)$) collapses to `0.017 / 0.013` on `a5_compose` and `0.091 / 0.038` on `a5_mqar_joint`, while `graded_so3_qk_only` (which retains our exact non-Abelian multiplicative scan $G_t = U_t\cdots U_1$ on $Q/K$ only) learns `a5_compose` ID (`L16 = 0.999`) yet collapses completely OOD (`L48 = 0.221`, `L96 = 0.021`, `L192 = 0.013`; `a5_mqar = 0.114 / 0.044`). Thus **both** non-Abelian path integration **and** covariant Value transport are individually necessary to cross $\mathsf{TC}^0 \to \mathsf{NC}^1$. Meanwhile, `so4_twin_qkv` confirms $S_5 \not\subset SO(4)$ (`0.009`), `graded_so2_so5_cay2` breaks $S_5$ on Seed 0 (`L48 = 0.940`) yet averages `0.139 ± 0.228`, establishing rotational-vs-reflection complementarity with `GDN` (`0.996` $S_5$).

### 4.2 Head-Purity Ablation (`a5_mqar_joint`, `K = 8..60`, `6,000` Steps)

Head purity (`graded_124m_pure_na`) boosts joint $K=60$ OOD accuracy by **`+8.9 pp`** (`0.623 → 0.712`) and cuts seed SD **`2.4×`** (`0.227 → 0.095`) while lifting pure $K=60$ MQAR from `0.850 ± 0.225` to **`0.945 ± 0.036`** (`6×` tighter SD), directly motivating Layout C.

---

## 5. Stage 2: `124M` 5-Arm Mechanism Study — Complete 3-Step Decomposition, Causal Autopsy, & Paired Recovery (`3` Seeds)

We pretrain five strictly parameter-matched `124M` GPT-2-BPE (`50,304`-vocab) arms across 3 seeds `{0, 1, 2}` for `7,630` steps (`500.04M` tokens, `~0.2×` Chinchilla, `85% FineWeb-Edu + 15% Python`, `d_ff % 16 == 0`): Layout-C `split_pure_so3_dekker_60_4` (`123,510,802`, `d_ff = 3040`), byte-identical **`split_geope_additive_dekker_60_4`** (`123,510,802`, `d_ff = 3040`), linear `split_abelian_twin_dekker_60_4` (`123.53M`, `d_ff = 3056`), **`split_conformal_abelian_dekker_60_4`** (`123.53M`, `d_ff = 3056`), and `standard_rope_124m` (`123.59M`, `d_ff = 3072`). We frame this `124M / 500M`-token suite strictly as a controlled mechanism study rather than a large-scale LM scaling claim.

### Table 2: `124M` 5-Arm Pretraining (`500.04M` Tokens, `3`-Seed Mean ± SD, Unprobed `bf16`)

| Arm (`124M`, `n = 3`) | Comb `85/15` ↓ | `FW 5M` NLL ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ | `Py All` NLL ↓ | `Py ≥12-ind` ↓ | `doc16k Q4` (raw / `+vm`) ↓ | `16k` KV Over / Unt (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** ($\prod U_\tau$) | **`3.2298 ± 0.0011`** | **`3.5099 ± 0.0010`** | **`61.15 ± 1.27`** | **`178.82 ± 6.81`** | **`1.6427 ± 0.0045`** | **`2.8650 ± 0.0095`** | **`3.5645 / 3.5436 ± 0.0370`** | `0.758 / 0.784` (`0.776 / 0.638` raw) |
| **`split_geope_additive`** ($\exp\sum\log U_\tau$) | `3.2601 ± 0.0078` | `3.5414 ± 0.0081` | `64.04 ± 0.52` | `192.23 ± 2.94` | `1.6658 ± 0.0112` | `2.9495 ± 0.0347` | `3.5762 / 3.5603 ± 0.0233` | `0.716 / 0.914` (`0.768 /` **`0.828`** raw) |
| `standard_rope_124m` | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `6.3290` *(Static YaRN `3.7786`, Dyn `4.8342`)* | `0.076 / 0.096` raw |
| `split_abelian_twin` (linear) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `3.6126 / 3.6032 ± 0.0533` | `0.812 / 0.901` (`0.844 / 0.776` raw) |
| `split_conformal_abelian` (`4*atan`) | `3.2955 ± 0.0121` | `3.5786 ± 0.0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± 0.0095` | `2.9969 ± 0.0380` | `3.5800 / 3.5703 ± 0.0423` | `0.802 / 0.927` (`0.833 / 0.734` raw) |

**Key Findings (Complete 3-Step From-Scratch Decomposition):**
1. **Step 1 — Conformal Self-Damping (`Exact-Twin → Conformal-Abelian`):** Replacing linear `cumsum(dphi)` with exact 1D conformal Cayley `4*atan(w/2)` eliminates `Exact-Twin s1`'s phase-aliasing blowup and cuts `FW 5M` seed SD **`5.7×`** (`±0.0718 → ±0.0126`), yet recovers only `0.0005` nats of mean `FW 5M` (`3.5786` vs. `3.5791`).
2. **Step 2 — `15` Invariant $v_0$ Lanes + 3D Sphere (`Conformal-Abelian → GeoPE-Additive`):** Adding the `(1+3)` $v_0$-lane split and 3D quaternion sandwich while remaining strictly commutative ($\exp(\sum \log U_\tau)$) recovers **`-0.0371` nats `FW 5M` (`3/3`), `-3.70` `WT-103`, `-36.0` `LAMBADA`, `-0.0256` `Py All`, and `-0.0474` `Py ≥12-ind`**, bringing `GeoPE-Additive` right alongside `standard_rope` (`3.5414` vs. `3.5326` `FW 5M`; `64.04` vs. `64.46` `WT-103`).
3. **Step 3 — Pure Non-Abelian Commutators (`GeoPE-Additive → Gauge-RoPE SO(3)`):** Holding parameter count (`123,510,802`), `d_ff` (`3040`), initialization, all `15` $v_0$ lanes, conformal per-step self-damping, and QKV/Out Triton kernels **100% identical**—changing *exclusively* additive Lie-algebra accumulation to ordered non-Abelian multiplication—**`Gauge-RoPE` sweeps `GeoPE-Additive` on `3/3` seeds across every LM, code, and `16k` Q4 metric**: **`-0.0316 ± 0.0089` nats `FW 5M`** (`8.1×` tighter SD: `±0.0081 → ±0.0010`), **`-2.88 ± 1.61` `WT-103` PPL**, **`-13.42 ± 9.39` `LAMBADA` PPL**, **`-0.0231 ± 0.0068` `Py All`**, **`-0.0844 ± 0.0299` `Py ≥12-ind`**, and **`-0.0168` `doc16k Q4 (+vm)`** (Pre-Registered **Outcome `V12-2B`: PASS**).
4. **Explicit Pre-Reg Misses (`S2-G1`, `S2-G2`) & Self-Correction on Raw `16k` Untouched KV:** `Gauge-RoPE` sweeps RoPE `3/3` on `Comb 85/15`, `FW 5M`, `Py All`, `Py ≥12-ind`, and `16k` Single-Doc Q4 (`3.5436` `+vm` vs. Static YaRN `3.7786`) at `89.7%` of RoPE training speed. However, **`S2-G1` missed `3/3` on `WT-103`** (`2/3`; `s2` `62.46` vs. `62.31`; `WT-103`/`LAMBADA` vs. RoPE are not significant at `n=3`), and **`S2-G2` failed** native zero-patch `16k` frozen-clock recall (`0.776/0.638` raw = `0.707` bal; `0.758/0.784 = 0.771 < 0.78` with `+vm`). Notably, `GeoPE-Additive` shares all 15 $v_0$ lanes yet achieves **`0.828`** raw untouched (`0.914` `+vm`)—the highest of all 5 arms—refining our `v1.1` attribution: `Gauge-RoPE`'s `0.638` raw untouched dip reflects non-Abelian holonomy drift on slow head `h=10` under frozen-clock probing rather than the `15` $v_0$ lanes alone.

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

## 6. Stage 3: Real-BPE `124M` Stateful Transfer — Confirmatory `v1.4` (`FAIL`) & Exploratory Post-Waiver `v1.5` (`3` Seeds)

We test pretrained `124M` checkpoints on unrestricted `50,304`-vocab $A_5$ state tracking (`L_train ∈ [4, 20] → L_eval ∈ {16, 32, 64, 96, 128, 192}`, strictly `T <= 1024`, zero CoT, uniform chance `= 0.0625` for `K=16` and `0.0313` for `K=32`) with `fp32` frozen-Stage-2 KL replay (`4 FW + 4 Py`, `5%` pure-`NOOP` episodes). Because both confirmatory gates broke (`v1.4` `0/4` FAIL; `v1.5` literal Step-1 `0/2` FAIL overridden by a disclosed `+0.0005` waiver + Step-2 `s0` failing preregistered `NOOP >= 0.95`), we report `v1.4` first as a failed confirmatory test and `v1.5` strictly as **exploratory post-waiver mechanistic evidence**.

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

### Table 4B: Exploratory Post-Waiver Symmetric `v1.5` (`english_a5_ledger` v2, `3-Arm × 3-Seed`; `0/3` Clear All 4 Literal Gates)

| Arm (`124M`, `v1.5`) | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** (95% Wilson CI) | `L=128` | **`L=192`** | `K=32` (`L96 / L192`) | `I2b` (`L16 / L96`) | `NOOP L16/96/128` (`Base → I2b`) | `Δ FW 1.31M` ↓ | `Δ Py All` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3`** *(Mean ± SD)* | **`0.708 ± 0.505`** | **`0.684 ± 0.535`** | **`0.638 ± 0.505`** | **`0.568 ± 0.423`** | **`0.466 ± 0.343`** | **`0.281 ± 0.206`** | **`0.522 / 0.219`** | **`0.085 / 0.057`** | `1.000 / 0.763 / 0.780` → `0.999 / 0.728 / 0.839` | **`+0.0754 ± 0.0504`** | **`+0.0351 ± 0.0271`** |
| ↳ `s0` *(Grokked; **FAIL NOOP**)* | `1.000` | `1.000` | **`0.980`** | **`0.852`** `[.803, .890]` | `0.656` | `0.309` | **`0.820 / 0.238`** | **`0.082 / 0.031`** | `1.000 /` **`0.289 / 0.340`** → `0.996 / 0.184 / 0.516` | **`+0.0423`** | **`+0.0171`** |
| ↳ `s1` *(plateau)* | `0.125` | `0.066` | `0.059` | `0.082` `[.054, .122]` | `0.070` | `0.062` | `0.023 / 0.027` | `0.102 / 0.070` | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 1.000` | `+0.1334` | `+0.0662` |
| ↳ `s2` *(held-out; **`+0.0005` waiver**)* | `1.000` | `0.984` | **`0.875`** | **`0.770`** `[.714, .817]` | **`0.672`** | **`0.473`** | **`0.723 / 0.391`** | **`0.070 / 0.070`** | **`1.000 / 1.000 / 1.000`** → **`1.000 / 1.000 / 1.000`** | **`+0.0505`** | **`+0.0219`** |
| **`split_abelian_twin`** *(Mean ± SD)* | `0.471 ± 0.295` | `0.087 ± 0.026` | `0.065 ± 0.010` | `0.053 ± 0.008` `[.027–.099]` | `0.068 ± 0.014` | `0.077 ± 0.026` | `0.023 / 0.027` | — | **`1.000 / 0.997 / 0.994`** (`3/3`) | `+0.1426 ± 0.0092` | `+0.0782 ± 0.0046` |
| **`standard_rope_124m`** *(Mean ± SD)* | `0.120 ± 0.042` | `0.082 ± 0.007` | `0.057 ± 0.020` | `0.064 ± 0.010` `[.033–.113]` | `0.057 ± 0.015` | `0.077 ± 0.020` | `0.042 / 0.035` | — | `1.000 / 0.671 / 0.667` (`s1: .012/0`) | `+0.1227 ± 0.0095` | `+0.0696 ± 0.0078` |

---

## 7. Stage 4: `1.25B` GQA (`d_head = 128`) H100 Training, Symmetric Fused `T=1` Decode, & `64k` Precision Scaling

All benchmarks execute strictly through unmodified PyTorch `F.scaled_dot_product_attention` (compatible with FA2/FA3/cuDNN SDPA) on a single **NVIDIA H100 80GB HBM3**. For fair decode benchmarking (`v1.2`), both `standard_gqa_rope` and `graded_gqa_so3_124_4` are evaluated in unfused eager mode (`v1.1`) AND with **symmetric fused `T=1` Triton decode + direct KV-cache scatter kernels** (`fp32` parity `1.40e-5` / `1.54e-5` for `Gauge-RoPE`, `1.68e-5` / `1.27e-5` for `Standard GQA RoPE`):

| Regime (`1.17B`–`1.22B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4`** | Symmetric Ratio |
| :--- | ---: | ---: | ---: |
| **`16:4` Train `T = 1,024`** (`B=8`, `tok/s`) | `73,965.6` (`16.46 GB`) | **`63,194.9`** (`17.80 GB`) | **`0.854×`** |
| **`16:4` Train `T = 4,096`** (`B=2`, `tok/s`) | `63,929.3` (`16.47 GB`) | **`54,907.4`** (`17.80 GB`) | **`0.859×`** |
| **`16:4` Train `T = 16,384`** (`B=1`, `tok/s`) | `43,913.0` (`30.78 GB`) | **`40,611.0`** (`33.30 GB`) | **`0.925×`** |
| **`16:8` Train `T = 4,096`** (`B=2`, 2-timescale `SO(3)`) | `61,854.8` | **`52,353.3`** | **`0.846×`** |
| `16:4` `CUDAGraph` `T=1` `B=1` (unfused vs. unfused, `v1.1`) | `358.4` (`2.790 ms`) | `212.3` (`4.711 ms`) | `0.592×` |
| **`16:4` `CUDAGraph` `T=1` `B=1` (Sym. Fused Triton, `v1.2`)** | `490.2` (`2.040 ms`) | **`431.2`** (`2.319 ms`) / **`452.2`** (`2.211 ms` +inproj) | **`0.880×` / `0.922×`** |
| `16:4` `CUDAGraph` `T=1` `B=32` (unfused vs. unfused, `v1.1`) | `6,023.7` (`5.312 ms`) | `4,199.8` (`7.619 ms`) | `0.697×` |
| **`16:4` `CUDAGraph` `T=1` `B=32` (Sym. Fused Triton, `v1.2`)** | `7,340.5` (`4.359 ms`) | **`6,740.9`** (`4.747 ms`) / `6,523.7` (+inproj) | **`0.918×`** / `0.889×` |
| **`16:8` `CUDAGraph` `T=1` `B=1` (Sym. Fused Triton, `v1.2`)** | `469.5` (`2.130 ms`) | **`414.6`** (`2.412 ms`) / **`438.3`** (`2.282 ms` +inproj) | **`0.883×` / `0.934×`** |
| **`16:8` `CUDAGraph` `T=1` `B=32` (Sym. Fused Triton, `v1.2`)** | `4,989.5` (`6.413 ms`) | **`4,734.6`** (`6.759 ms`) / **`4,778.0`** (`6.697 ms` +inproj) | **`0.949×` / `0.958×`** |

Live `T = 65,536` (`64k`) single-layer audit (`d=2048, 16:4`): `84.01 ms`, `1.87 GB` peak VRAM, `361×` sharper Dekker `124+4` (`0.0168` vs. `6.0542` nats), hybrid `124 FP8 + 4 BF16` KV cosine **`0.999664`** overall / **`0.999663`** `SO(3)` (`+1.56%` total KV overhead vs. `0.414700` all-FP8), and `fast_cayley_quat_scan` `0.0634°` max $SO(3)$ drift / `4.00e-6` backward rel err vs. `fp64`.

---

## 8. Related Work, Limitations, & Pre-Registration Scorecard

- **Geometric / Lie-Group RoPE Prior Art:** **LieRE** (Ostmeier et al., ICML 2025, `arXiv:2406.10322`), **GeoPE** (Yao & Yang, `arXiv:2512.04963`), **QuatRoPE** (Zhou et al., CVPR 2026, `arXiv:2603.24721`), and **SO(3)-RoPE** (Libner et al., NeurIPS 2026 Workshop, `arXiv:2610.06229`) lift RoPE to Lie groups / quaternions / Wigner-$D$ matrices for *static spatial or spherical coordinates on $Q/K$ alone*. Our Stage-1 (`§4.1`) and Stage-2 (`§5`) head-to-head baselines confirm empirically that static `LieRE`/`SO(3)-RoPE`, content-gated additive `GeoPE` (`QKV+Out`), and even sequential non-Abelian `SO(3)` `Q/K`-only all collapse to chance on OOD $A_5$, while at `124M` `Gauge-RoPE` sweeps byte-identical `GeoPE-Additive` `3/3` on every LM and code metric (`-0.0316` `FW 5M`, `-0.0844` `Py ≥12-ind`).
- **Scale & Scope Limitations:** Real-BPE pretraining is at `124M / 500.04M` tokens (`~0.2×` Chinchilla, `n=3`); `WT-103` and `LAMBADA` deltas vs. RoPE are not significant at `n=3`; `1.25B` GQA covers systems/precision only; Stage-3 `v1.4` failed confirmatory held-out gates (`0/4`) and `v1.5` is strictly exploratory post-waiver (`0/3` pass all 4 literal criteria simultaneously) on synthetic real-BPE state-tracking programs rather than `5+`-seed suites or open-ended agentic tool use.

### Pre-Registration Audit Scorecard (`PASS / FAIL / WAIVER`)

| Gate / Wave | Criterion | Verdict | Observed Outcome |
| :--- | :--- | :---: | :--- |
| Stage 1 (`G1–G4` + Wedge) | Solve $A_5$, $A_5$+MQAR, $S_4$+MQAR vs. Abelian/`GDN+NoPE`/`CoPE`; respect $S_5$ | **`PASS`** | $A_5$ `1.000`, $A_5$+MQAR `.962/.804`, $S_4$ `.953`; `GDN+NoPE` `.014–.054`, `CoPE` `.017/.047` |
| Stage 1 `S1-H4` ($SO(5)$ $S_5$) | `graded_so2_so5_cay2 >= 0.85` on `s5_swap L96` (3 seeds) | **`FAIL`** | `0.139 ± 0.228` (`s0 L48=.940, L96=.401`); `s5_swap_mqar` skipped |
| Stage 1 (`V11-1` Larmor) | Fixed $\boldsymbol{\omega}_{\text{base}}=(0.5\theta_b,0,0)$ degrades $A_5$/MQAR | **`PARTIAL`** | Slow block (`0.0047` rad/step in $\mathfrak{su}(2)$) avoids total collapse; degrades `L192` (`1.00→.938`) & `s1` MQAR (`.646`) |
| `v1.2 V12-1` (Geom. RoPE) | Matched `LieRE`, `SO(3)-RoPE`, `GeoPE-Add.`, `SO(3) QK-only` fail OOD $A_5$ (`3` seeds) | **`PASS`** | All 4 collapse on OOD $A_5$ (`0.014–0.021` `L96`, `0.038–0.049` `K60` joint); proves double necessity |
| Stage 2 `S2-G0` | Triton `<1e-5`, FP8 `>=0.999`, `T=4k` `>=0.78×` RoPE | **`PASS`** | Fwd/bwd `<2.1e-6`, FP8 `0.9997`, `T=4k` `0.896×` (`0.897×` 3-seed avg) |
| Stage 2 `S2-G1` | Beat RoPE `3/3` on Comb, FW, `WT-103`, Py≥12, 16k Q4 | **`FAIL (WT)`** | `3/3` on Comb/FW/Py≥12/16k Q4; **missed `WT-103` (`2/3`: `s2` `62.46` vs. `62.31`)** |
| Stage 2 `S2-G2` | Native (zero-patch) `16k` KV recall `>=0.78` bal (`>=0.70` unt.) | **`FAIL`** | Raw `0.776/0.638` (`0.707` bal); `+vm` `0.758/0.784` (`0.771 < 0.78`) |
| Stage 2 `S2-G3` | Spontaneous 3D geometry + `I2b` drop | **`PASS`** | `axis_proj 6.30×`, `eff_rank 2.097`, `I2b +0.1124` FW (`3/3`) |
| `v1.1 V11-2` (Conf.-Abelian) | Isolate 1D conformal Cayley vs. `SO(3)` at `124M` (`3` seeds) | **`PASS (2B)`** | SD cut `5.7×` (`±.0126`), yet `SO(3)` sweeps `3/3` (`-0.0687` FW 5M, `-0.1319` Py≥12) |
| `v1.1 V11-3` (Recovery) | Random-axis `I2b` + paired `+1,000`-step `R1 - R0` (`3` seeds) | **`PASS`** | `92.1%` heals; `+0.0082` FW (`p=0`, `3/3`), `+0.94` WT (`3/3`), `+0.0449` Py≥12 (`3/3`) persist |
| `v1.2 V12-2` (`GeoPE-Add.`) | Byte-identical `15`-$v_0$-lane `GeoPE-Additive` vs. `SO(3)` at `124M` (`3` seeds) | **`PASS (2B)`** | `SO(3)` sweeps `3/3` on every metric (`-0.0316` FW 5M, `-2.88` WT, `-13.4` LAM, `-0.0844` Py≥12) |
| Stage 3 `v1.4` (Wave 4B-2) | Held-out `{s1, s2}` `L96 >= 0.50` (`>=1/2`) & mean `>=0.55` | **`FAIL`** | `0/4` held-out cleared `L96 >= 0.20`; Wave 4B-3 halted `NO-GO` (`\$0`) |
| Stage 3 `v1.5` (2nd-gen) | Held-out `{s1,s2}` (`>=1/2`): `L96 >= 0.65`, `I2b <= 0.12`, **`NOOP & I2b_NOOP >= 0.95`**, `ΔFW, ΔPy <= 0.0500` | **`FAIL → WAIVER (exploratory)`** | Literal Step-1: **`0/2`** (`s1` `0.082`; `s2` `ΔFW = +0.0505`, `+0.0005` waiver); Step-2 `s0` **fails `NOOP >= 0.95`** (`L96 = 0.289, L128 = 0.340`) → `0/3` pass all 4 criteria; exploratory `2/3` OOD (`85.2%/77.0%`) |
| Stage 4 (`1.25B` GQA) | `d_head=128` train/decode throughput, `64k` Cayley & FP8-KV precision | **`PASS`** | Train `85.9%/92.5%`; `0.0634°` drift; `0.999664` FP8; unfused decode `59.2%–76.4%` |
| `v1.2 V12-3` (Fused Decode) | Symmetric fused `T=1` Triton decode (`<1e-4` GPU `fp32` parity) vs. fused RoPE | **`PASS`** | `1.4e-5` parity; **`88.0%–92.2%`** (`16:4 B=1`), **`91.8%`** (`16:4 B=32`), **`88.3%–95.8%`** (`16:8`) |
