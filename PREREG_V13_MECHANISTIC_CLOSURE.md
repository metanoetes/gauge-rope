# Pre-Registration: `v1.3` Mechanistic, Factorial, & Theoretical Closure (`gauge-rope`)

- **Date Locked:** `2026-12-28` (prior to all `v1.3` code edits, CPU runs, and H100 GPU launches)
- **Baseline Commit:** `44f1fc9` (tag `v1.2`)
- **Triggering Audit:** Independent external research evaluation (`7/10`, Borderline Weak Accept; `gauge_rope_review.ipynb`), identifying 7 concrete theoretical/statistical/attribution/citation flaws plus 4 surgical high-leverage experiments.
- **Immutability Rule:** This file is frozen upon creation. Every pre-registered outcome (including null, parity, or trade-off outcomes) will be reported verbatim in the manuscript and summary dossier.

---

## 0. Narrative Refocus & Mandatory Audit Corrections (`V13-0`, \$0)

1. **Refocused Main-Text Thesis:** Center the paper on **covariant non-Abelian $SO(3)\oplus 1$ value transport inside 100% unmodified SDPA / FlashAttention with write-once KV caches**, supported by mechanistic representation analysis, controlled `124M` language-modeling factorial experiments, and `1.25B` GQA hardware benchmarks. Trim the abstract by ~40% and move exploratory Stage-3 (`v1.4`/`v1.5`) and the full multi-wave Pre-Registration Scorecard to the Appendix (retaining a transparent concise summary in main Limitations so zero failures are hidden).
2. **Seven Concrete Technical & Citation Corrections:**
   - **Recovery code mismatch ([modal_v11_recovery.py](modal_v11_recovery.py)):** Correctly identify the continued training intervention (`so3_mode="rank1_proj"`) as **`I2a`** (direct rank-1 projection, zero-shot shock `+0.1016`, **`91.29%`** recovered, not `I2b` `92.13%`). Remove "converged / irreducible" wording because the `1.31M` monitoring gap declined monotonically across all 4 checkpoints (`+0.01223 → +0.00997 → +0.00870 → +0.00833`). Report `B=2,000` chunk-level bootstrap CIs strictly as fixed-weight evaluation uncertainty (`p < 5e-4`, not `p < 1e-4`), paired with the `n=3` seed sign test (`p = 0.25`).
   - **Abstract / Figure 2A $S_5$ attribution:** Correctly attribute `0.996` $S_5$ accuracy to `gdn_attn_head` (`2:2 RoPE`), not `GDN+NoPE` (which is explicitly run on $S_5$ in `V13-B3` below).
   - **Expressive necessity vs. optimization inductive bias (`Q/K-only`):** Replace expressive-necessity claims with **learnability / optimization inductive bias under matched budgets** — explicitly crediting the constructive `Q/K-only` $A_5$ counterexample (via $O(1/T)$ softmax-weight differences against a reference head) and explaining how covariant Value transport turns an $O(1/T)$ noise-sensitive readout into an $O(1)$ isometric vector retrieval.
   - **What `GeoPE-Additive` isolates:** Explicitly note that $\exp(A+B)\exp(-A) \neq \exp(B)$ even for a single suffix step (`62.35°` departure on perpendicular $90^\circ$ rotations, leading $\tfrac{1}{2}[A,B]$ term), so `Gauge-RoPE` vs. `GeoPE-Additive` jointly tests exact shared-prefix cancellation + ordered transport + optimization geometry (disentangled in `V13-B2`).
   - **Single-layer ADE vs. multilayer semidirect cascade & conditional $\mathsf{TC}^0 \neq \mathsf{NC}^1$:** Clarify that $S_5 \not\subset SO(3)$ bounds a *single faithful $SO(3)$ representation*, whereas a 2-layer network can express $S_5 \cong A_5 \rtimes C_2$ (parity in layer 1 + conjugated even moves in layer 2; Lie-SSMs, `arXiv:2610.00329`). Explicitly note $\mathsf{TC}^0 \subsetneq \mathsf{NC}^1$ is conditional on $\mathsf{TC}^0 \neq \mathsf{NC}^1$, that our parallel prefix scan has $O(\log T)$ parallel circuit depth, and that `a5_compose` (3-/5-cycles) vs. `s5_swap` (order-2 swaps) differ in generator set (tested directly in `V13-B3`).
   - **Long-context trade-off & adaptation terminology:** Elevate the `-19.01 pp` raw untouched `16k` recall drop vs. `GeoPE-Additive` (`63.80%` vs. `82.81%`, `3/3` seeds) alongside `+vm` (`78.38%` vs. `91.41%`; balanced `77.08% < 78%`), and rename the 400-step retrieval evaluation **"frozen-clock backbone adaptation (`98.87%` trainable parameters)"** while adding 0-step unadapted evaluation (`V13-C2`).
   - **Missing prior work:** Cite and compare directly against **PaTH Attention** (Yang et al., NeurIPS 2025, `arXiv:2505.16381`), **Why Do Accumulated Transformations Extrapolate?** (Godavarti, 2026, `arXiv:2606.24975`), and **Non-Commutative Lie-Algebraic State-Space Models (Lie-SSMs)** (Jia, 2026, `arXiv:2610.00329`).

---

## 1. `V13-B1` — Learned $A_5$ Icosahedral Representation Autopsy & Matched `2,500`-Step Protocol (\$0 CPU)

- **Setup:** Retrain all 4 core Stage-1 $A_5$ arms under **identical** `2,500`-step capped-decay (`83,036` params for the 3 core quaternion arms; `d_model=64, L=2, H=4`, seeds `{0, 1, 2}`, `n_eval=1024`), eliminating the `1,500`-step uncapped vs. `2,500`-step capped discrepancy:
  1. `graded_so2_so3_cay2_stab` (Ordered Product + Covariant V)
  2. `graded_so3_qk_only` (Ordered Product, Q/K-only)
  3. `geope_additive_qkv` (Prefix-Dependent Lie-Sum + Covariant V)
  4. `pairwise_additive_qkv` (Exact $O(T^2)$ Prefix-Canceling Commutative Diagnostic + Covariant V, `V13-B2`)
- **Mechanistic Measurements (on all 3 seeds of `graded_so2_so3_cay2_stab` and `graded_so3_qk_only`):**
  1. Extract per-token learned step rotations $R(\text{move}_m) \in SO(3)$ (`m = 0..5`) across all layers (`L=0, 1`), $SO(3)$ heads (`h=2, 3`), and 4D blocks (`b=0..3`), averaged over 64 diverse prefixes to quantify **context-invariance** (std of $\boldsymbol{\omega}$ across prefixes).
  2. Check **icosahedral group-representation fidelity** on the best-aligned head/block:
     - Exact rotation angles vs. icosahedral conjugacy classes (`0°` for identity, `120°` for 3-cycles `m=1,2,3`, `72°` or `144°` for 5-cycles `m=4,5`).
     - Defining $A_5$ relations: $\|R(g_1)^3 - I\|_F$, $\|R(g_2)^3 - I\|_F$, $\|R(g_3)^3 - I\|_F$, $\|R(g_4)^5 - I\|_F$, $\|R(g_4)R(g_5) - I\|_F$, plus pairwise product orders from exact `A5_MUL`.
     - Optimal orthogonal Procrustes / conjugacy alignment $\min_{Q \in O(3)} \max_{g \in A_5} \angle(R_{\text{learned}}(g), Q \rho_{\text{ico}}(g) Q^\top)$ across all 60 group elements (and full `3,600`-product Cayley table agreement!).
  3. **Q/K-only OOD Collapse Diagnosis:** Measure the exact same generator alignment AND track attention-weight entropy, START-token attention mass, and final classifier logit margin across `L = 16, 48, 96, 192` for both `graded_so2_so3_cay2_stab` and `graded_so3_qk_only` to determine whether `Q/K-only` fails to learn the icosahedral generators cleanly or suffers $O(1/T)$ attention-readout decay.

---

## 2. `V13-B2` — Exact $O(T^2)$ Prefix-Canceling Additive Diagnostic (\$0 CPU + `<\$0.20` H100)

- **Stage-1 Arm (`pairwise_additive_qkv`):** Identical architecture & parameters (`83,036`) to `graded_so2_so3_cay2_stab` and `geope_additive_qkv`, replacing the $O(T)$ scan with explicit pairwise relative transforms $H_{t,s} = \exp\!\big(\sum_{j=s+1}^t \log \mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_j/2)\big)$ applied to both keys ($\langle q_t, T_{H_{t,s}} k_s \rangle$) and values ($\sum_{s \le t} \alpha_{ts} T_{H_{t,s}} v_s$). By construction, $H_{t,t-1} = \mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_t/2)$ has **`0.00°`** 1-step suffix deviation (exact prefix cancellation) while remaining strictly order-insensitive within every interval $(s, t]$.
  - **Pre-Registered Prediction:** `pairwise_additive_qkv` collapses to chance on OOD `a5_compose` (`L96 < 0.15`), cleanly proving within-interval non-Abelian ordering (not just shared-prefix cancellation) is required for $A_5$.
- **Stage-2 Short-Sequence (`T=64`) Operator Diagnostic (on saved `124M` `Gauge-RoPE` checkpoints, 3 seeds):** Evaluate FineWeb-Edu and Python NLL on identical learned step streams $\boldsymbol{\omega}_t$ under three operators in Role-3 heads:
  1. Ordered `Gauge-RoPE`: $G_{t,s} = U_t \cdots U_{s+1}$ (baseline)
  2. Prefix-canceling commutative `Pairwise-Additive`: $H_{t,s} = \exp(\sum_{j=s+1}^t \log U_j)$ (drops only within-interval commutators, keeps exact prefix cancellation)
  3. Prefix-dependent `GeoPE-Additive`: $\tilde{H}_{t,s} = \exp(\sum_{j=1}^t \log U_j)\exp(-\sum_{j=1}^s \log U_j)$ (drops both)
  - Cleanly partitions the zero-shot non-Abelian contribution at `T=64` into **shared-prefix cancellation** vs. **within-interval non-commutativity**.

---

## 3. `V13-B3` — Modern Non-Abelian & Householder Baselines + Generator-Matched $A_5$ (\$0 CPU)

All baselines are parameter-matched (`~82k–85k`, `d=64, L=2, H=4`, 3 seeds `{0, 1, 2}`):
1. **`deltaproduct2_nope_layer` (1:1 layer) & `deltaproduct2_nope_head` (2:2 head):** Faithful 2-reflection (`n_h = 2`) DeltaProduct recurrence (Siems et al., NeurIPS 2025: two consecutive normalized Householder updates per token with $\beta \in (0, 2)$ and decay $\alpha_t$, ShortConv4) hybridized with pure NoPE attention. Evaluated on `a5_compose` (`2,500` steps), `a5_mqar_joint` (`6,000` steps), and `s5_swap` (`2,500` steps).
   - *Honest Architectural Framing:* By Cartan–Dieudonné, 2 reflections generate $SO(3)$, so `DeltaProduct(2)+NoPE` may solve `a5_compose`/`a5_mqar_joint` via its recurrent SSM state. We report its exact score transparently and frame `Gauge-RoPE` by its distinct architectural class (**100% unmodified standard SDPA + write-once KV cache + covariant V transport**, zero recurrent matrix state).
2. **`path_attn_qk` (PaTH Attention, Yang et al., NeurIPS 2025, `arXiv:2505.16381`):** Faithful accumulated data-dependent Householder attention on `Q/K` (`H_{t,s} = \prod_{j=s+1}^t (I - \beta_j w_j w_j^\top)` with $\beta_j \in (0, 2)$, normalized $w_j$, applied to `Q/K` with unrotated `V` — computed exactly in causal $O(T^2)$ at Stage-1 lengths `T <= 256`, mathematically identical to the blockwise FlashAttention PaTH kernel). Evaluated on `a5_compose` (`2,500` steps) and `a5_mqar_joint` (`6,000` steps).
   - *Pre-Registered Prediction:* As a Q/K-only accumulated-transformation attention mechanism without covariant Value transport, `path_attn_qk` learns ID `a5_compose` or pure MQAR yet fails OOD `a5_compose` (`L96 < 0.25`), reinforcing our covariant-V learnability thesis across both $SO(3)$ and Householder groups.
3. **`gdn_nope_layer` & `gdn_nope_head` on `s5_swap` (`2,500` steps, 3 seeds):** Fills the missing Table 1 cells directly.
4. **Generator-Matched `a5_double_swap` (`2,500` steps, 3 seeds):** Generates $A_5$ using **5 order-2 double transpositions** (`(0,1)(2,3)`, `(0,2)(1,4)`, `(1,2)(3,4)`, `(0,3)(2,4)`, `(0,4)(1,3)` — every generator has order 2, i.e., $180^\circ$ rotations on the equator $\|\boldsymbol{\omega}\|=2$ of `quat_cayley2`!), matching the order-2 generator structure of `s5_swap`. Compares `graded_so2_so3_cay2_stab`, `graded_so3_qk_only`, `gdn_nope_layer`, `deltaproduct2_nope_layer`, and `path_attn_qk`.

---

## 4. `V13-C1` — Stage-2 `124M` 3-Seed Non-Abelian `Q/K-Only` Control (`~\$5.30` H100)

- **Arm:** `split_pure_so3_qk_only_dekker_60_4` (`role3_mode="so3_qk_only"`, exact **`123,510,802`** parameters, `d_ff = 3040`, byte-identical init, Vault, Abelian $SO(2)$, and Role-3 `fast_cayley_quat_scan` + Dekker `60+4` as `split_pure_so3_dekker_60_4` — removing **exclusively** Role-3 Value rotation and Role-3 Output un-rotation).
- **Protocol:** Exact Stage-2 `85%` FineWeb-Edu + `15%` Python (`7,630` steps = `500.04M` tok, seeds `{0, 1, 2}`), identical audit battery (`FW 5M`, `WT-103`, `LAMBADA`, `Py All`, `Py >=12-ind`, `doc16k` raw/`+vm`, frozen-clock backbone adaptation `16k` KV).
- **Pre-Registered Two-Sided Interpretation Rules:**
  - **Outcome `C1-A` (Covariant V drives LM gain + `16k` recall trade-off):** `Gauge-RoPE` beats `Q/K-only` `3/3` on `FW 5M` and `Py >=12-ind`, while `Q/K-only` achieves higher `16k` untouched recall (`> 0.72` raw vs. `0.638`).
  - **Outcome `C1-B` (`Q/K-only` matches LM without recall penalty):** `Q/K-only` matches `Gauge-RoPE` on `FW 5M` (within `±0.010` nats) while lifting `16k` untouched recall (`> 0.72` raw), establishing a clean architectural trade-off knob (covariant V for algorithmic state-tracking heads, `Q/K-only` for pure LM/retrieval).
  - **Outcome `C1-C` (Other):** Report exact per-seed table verbatim without post-hoc spin.

---

## 5. `V13-C2` — Unadapted `16k` Retrieval Eval & Short-Seq `T=64` Pairwise Diagnostic (`<\$0.50` H100)

- Evaluate all 6 saved `124M` arms (`split_pure_so3`, `split_pure_so3_qk_only`, `split_geope_additive`, `standard_rope`, `split_conformal_abelian`, `split_abelian_twin`) × 3 seeds at **0 adaptation steps (100% frozen pretrained weights)** on:
  1. Exact zero-shot `evaluate_bpe_long_context_kv` (`T = 1k, 4k, 8k, 16k`, `n=128`, raw & `+vm`/YaRN).
  2. Exact **3-shot in-context** unadapted multi-key KV recall (`T = 1k, 4k, 8k, 16k`, `n=128`, raw & `+vm`/YaRN, prepending 3 short synthetic format examples before the long document with zero weight updates) so base `124M` models understand the `KEY = VAL` cue format without 400 steps of SFT.
- Run the `V13-B2` short-sequence (`T=64`) 3-operator diagnostic on the 3 saved `split_pure_so3` checkpoints.

---

## 6. `V13-C3` — Equal-Wall-Time `124M` `Standard RoPE` Control (`8,754` Steps, `~\$5.50` H100)

- **Exact Wall-Time Budget:** `Gauge-RoPE` 3-seed mean `train_wall_sec = 1281.3 s` vs. `Standard RoPE` `1116.8 s` (`1281.3 / 1116.8 = 1.1473`). Train `standard_rope_124m` for **`8,754` steps** (`573.70M` tokens, cosine LR `6e-4 → 6e-5`, warmup `300`, seeds `{0, 1, 2}`), saving strictly to separate `*_8754steps_*` checkpoints & JSON logs (never overwriting `7,630`-step artifacts).
- **Pre-Registered Prediction:** Under equal H100 wall time, `Standard RoPE` is expected to reach near-parity with `Gauge-RoPE` on `FW 5M` (`~3.508–3.513` vs. `3.5099`), while still collapsing on zero-shot `16k` single-doc (`Q4 > 6.0` raw; `YaRN ~3.75` vs. `Gauge-RoPE 3.5436`). Stage-2 will accordingly be framed around **token-efficiency gains + equal-wall-time LM parity + zero `16k` collapse + algorithmic capability**.
