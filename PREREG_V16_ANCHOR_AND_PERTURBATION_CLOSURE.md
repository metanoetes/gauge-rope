# Pre-Registration: `v1.6` Errata, Autonomous Persistent Attention Anchor (`5a`), & 124M Matched Non-Commuting Perturbation Control (`5b`) (`gauge-rope`)

- **Date Locked:** `2026-12-29` (prior to all `v1.6` CPU and H100 GPU runs)
- **Baseline Commit:** `17cc808` (tag `v1.5`)
- **Triggering Audit:** Sixth independent research evaluation (`8.5/10` — Weak Accept to Accept; `Mechanistic evidence 9.5/10`, `Math 9.0/10`, `Scientific significance 9.0/10`), independently reconstructing the `v1.5` `1,846/1,848` (`99.89%`) cure and identifying three concrete polish/causal items to close cleanly prior to final submission freeze:
  1. **Part `A` (`V16-0`, `$0`):** Fix three minor pooled Grand Total rounding/integer-count discrepancies in the `L=4,080–4,096` table (`4.71% → 4.76%` [`88/1,848`], `10.06% → 10.17%` [`188/1,848`], `45.94% → 45.89%` [`848/1,848`]), replace `"256× train length"` with exact `"170.7× max training moves (24) / 256× L=16 calibration length"`, add Brandoit et al. (`arXiv:2609.32447`, *Length-Independent State Tracking Under a Parallel Scan*), and transparently disclose (i) `is_aligned` block selection’s dependence on exact $I_{60}$ generator error `< 5°` (alongside the exploratory `24/24` agreement of the geometry-free `L=16` validation accuracy rule `> 10%`), (ii) snap-boundary alignment on `random` (`0` moves post-snap vs. `21` and `5` moves post-snap on `repeat_order3/5` and `alt_inverse`) and identity-product structured suffixes, and (iii) seed-0 accounting for `78.2%` of the aggregate `fast_qk_only_I2b` deep-Python (`Py ≥12-ind`) delta (`+0.7693 / +0.0749 / +0.1400`).
  2. **Part `5a` (`V16-M1`, `$0` CPU):** Test whether `Gauge-RoPE` can **autonomously** prevent long-horizon softmax `START` dilution—trained strictly on `L ∈ [4, 24]` with **zero inference-time logit shifts** and **zero hard-coded `t == 0` special-casing**—inside 100% unmodified `F.scaled_dot_product_attention(..., is_causal=True)` with write-once KV caches.
  3. **Part `5b` (`V16-C1`, `~$0.40` H100):** Run **exact matched non-commuting perturbation controls** on the saved `124M` `4-Role Hybrid` checkpoints (`s0, s1, s2`) to separate **loss of non-commutativity** from **matched directional perturbation** inside zero-shot rank-1 knockout (`I2b`).
- **Immutability Rule:** This file is frozen upon commit before any `v1.6` CPU or H100 experiment executes. Every pre-registered outcome (positive, partial, or negative) will be reported verbatim in `results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md` and the final manuscript.

---

## 1. `V16-M1` (`5a`) — Autonomous Readout Stabilization via Learned Persistent Attention Anchor (`$0` CPU)

### Architectures (Parameter-Matched `d=64, L=2, H=4`, Identical `2,500`-Step `L ∈ [4, 24]` Training, 3 Seeds `{0, 1, 2}`)
1. **`graded_so2_so3_cay2_stab` (`Gauge-RoPE` Baseline):** Exact `v1.3–v1.5` deterministic reproduction (`83,036` params).
2. **`graded_so2_so3_cay2_anchor` (Learned Persistent Content Anchor — 100% Unmodified SDPA):**
   - Adds a single write-once persistent-anchor channel on the `SO(3)` heads inside `flash_spiral_sdpa`:
     $$k^{\mathrm{anc}}_{h,s} = \sigma\!\left(w_{\mathrm{anc},h}^\top x_s + b_{\mathrm{anc},h}\right) \in (0, 1), \qquad q^{\mathrm{anc}}_{h,t} = \beta_h \log(1 + t), \qquad \beta_h = \operatorname{softplus}(\theta_h),$$
     packed into unmodified `F.scaled_dot_product_attention(q_aug, k_aug, v_pad, is_causal=True)` with `q_aug` scaled by $\sqrt{D_{\mathrm{aug}}}$ on the anchor slot so the exact additive attention logit is $+\beta_h \log(1 + t)\, k^{\mathrm{anc}}_{h,s}$ (zero custom attention mask, zero `s == 0` index check, strictly write-once KV cache).
   - Initialization: `anchor_proj.weight ~ N(0, 0.02)`, `anchor_proj.bias = 0.0` (so at step 0, $k^{\mathrm{anc}}_{h,0} \approx k^{\mathrm{anc}}_{h,s} \approx 0.5$ identically across all tokens — gradient descent alone must discover *which* token is the anchor), and $\beta_h = 1.0$ (exact partition-function exponent for $c/(c+L)$, freely learnable during training).
3. **`graded_so2_so3_cay2_ssmax` (Learned Query $\log(1+t)$ Temperature Scaling / SSMax — 1 Scalar/Head):**
   - Scales `SO(3)` head queries before SDPA by $q_{\mathrm{na},h,t} \leftarrow \bigl(1 + s_h \log(1 + t)\bigr) q_{\mathrm{na},h,t}$ with learnable $s_h = \operatorname{softplus}(\psi_h)$ initialized at $s_h = 0.20$ (zero extra key channels, zero anchor projection, 100% unmodified SDPA).

### Pre-Registered Evaluations & Two-Sided Interpretation Criteria (`V16-M1`)
- **Zero-Regression & Parity Gate:** Exact `< 1e-4` forward parity between fast O(T)-final-layer evaluator and unmodified `model(x)`; ID/short OOD (`L=16, 48, 96, 192`, `L=48 + 96` filler) must remain `>= 0.98` across `3/3` seeds.
- **Autonomous Long-Horizon Random Words (`L ∈ {16, 48, 96, 192, 512, 1024, 2048, 4096}`, `n=512`/seed at `L <= 512`, `n=256`/seed = `768` total at `L >= 1024`; ZERO inference-time logit shifts, ZERO `snap32`):**
  - Log unmodified accuracy, true-label logit margin, Layer-0 `START` attention mass $\alpha_{t,0}$, pre-attention angular drift, learned `beta_h` / `s_h`, and learned `k_anchor` on `START` vs. move vs. filler tokens.
  - **Causal Anchor Ablation (`L=4,096`):** Zeroing `q_anchor` at inference on trained `graded_so2_so3_cay2_anchor` tests whether the learned anchor channel itself is causally necessary for `L=4,096` accuracy.
- **Autonomous Anchor + `snap32` on Ballistic Repeats (`L=4,080–4,096`, full 3-gen / 2-gen coverage = `1,848` words total, ZERO manual `START` logit restoration!):**
  - Combine unmodified autonomous forward pass with `L=16`-calibrated `snap32` (zero manual `START` shift).
- **Pre-Registered Decision Criteria (`V16-M1`):**
  - **Strong Pass (`Autonomous Dilution Elimination`):** An autonomous arm (`anchor` or `ssmax`) maintains `>= 90%` live accuracy (`3/3` seeds) on `random` `L=4,096` with **zero inference-time attention intervention** (vs. `9.24%` unmodified `Gauge-RoPE`), maintains `START` mass `>= 0.40` at `L=4,096`, separates learned `k_anchor(START) - k_anchor(move) >= 0.50` (for `anchor`), and achieves `>= 90%` pooled across all `1,848` `L=4,080–4,096` words when paired with `snap32` alone (zero manual `START` shift).
  - **Partial / Negative Outcome:** If training on `L ∈ [4, 24]` fails to drive $\beta_h \Delta k^{\mathrm{anc}} \ge 1$ or over-sharpens / degrades `L=4,096` (`< 90%`), report the exact learned exponents, `START` mass curves, and failure boundary verbatim.

---

## 2. `V16-C1` (`5b`) — 124M `4-Role Hybrid` Matched Non-Commuting Perturbation Controls (`~$0.40` H100)

### Problem Isolated
Zero-shot rank-1 norm-preserving projection (`I2b`: $\boldsymbol{\omega}_t \mapsto \operatorname{sign}(\boldsymbol{\omega}_t \cdot \mathbf{u}_1)\|\boldsymbol{\omega}_t\|\mathbf{u}_1$) simultaneously removes **non-commutativity** ($\mathrm{er} \to 1$, commutator angle $\to 0^\circ$) and introduces a **directional perturbation** $\|\boldsymbol{\omega}_t^{\mathrm{I2b}} - \boldsymbol{\omega}_t\|_2$ relative to frozen downstream `Q/K/V/O` weights.

### Two Exact Matched Non-Commuting Controls (Calibrated Strictly on Disjoint `train_505M.bin` Tail `32×1024`)
1. **`M1_swirl` (`matched_noncomm_swirl` — Pointwise Exact-Norm, Exact-Euclidean, Exact-$SO(3)$-Geodesic Non-Commuting Deflection):**
   $$\tilde{\boldsymbol{\omega}}_t^{\mathrm{swirl}} = \left|\hat{\mathbf{w}}_t \cdot \mathbf{u}_1\right| \boldsymbol{\omega}_t + \boldsymbol{\omega}_t \times \mathbf{u}_1 \qquad (\hat{\mathbf{w}}_t = \boldsymbol{\omega}_t / \|\boldsymbol{\omega}_t\|).$$
   Singularity-free in $\mathbb{R}^3$. Guarantees **at every individual token $(b, h, n, t)$**:
   - $\|\tilde{\boldsymbol{\omega}}_t^{\mathrm{swirl}}\| \equiv \|\boldsymbol{\omega}_t\| \equiv \|\boldsymbol{\omega}_t^{\mathrm{I2b}}\|$,
   - $\|\tilde{\boldsymbol{\omega}}_t^{\mathrm{swirl}} - \boldsymbol{\omega}_t\|_2 \equiv \|\boldsymbol{\omega}_t^{\mathrm{I2b}} - \boldsymbol{\omega}_t\|_2$,
   - $d_{SO(3)}\!\bigl(R(\tilde{\boldsymbol{\omega}}_t^{\mathrm{swirl}}), R(\boldsymbol{\omega}_t)\bigr) \equiv d_{SO(3)}\!\bigl(R(\boldsymbol{\omega}_t^{\mathrm{I2b}}), R(\boldsymbol{\omega}_t)\bigr)$,
   while retaining full 3D non-commuting geometry ($\mathrm{er} > 1.8$, non-trivial commutator angles).
2. **`M2_rigid_so3` (`matched_rigid_so3` — Exact Per-Block Lie-Algebra Automorphism $R(\mathbf{u}_1, \phi_{l,h,n}) \in SO(3)$):**
   Rotates every token in block $(l, h, n)$ rigidly around $\mathbf{u}_1$ by $\phi_{l,h,n} \in [0, \pi]$ solved in closed form on disjoint `train_505M.bin` so $\mathbb{E}[\|R\boldsymbol{\omega}_t - \boldsymbol{\omega}_t\|^2] \equiv \mathbb{E}[\|\boldsymbol{\omega}_t^{\mathrm{I2b}} - \boldsymbol{\omega}_t\|^2]$ while preserving **100% of 3D effective rank `er`, pairwise commutator angles, holonomy divergence, and $\boldsymbol{\omega}_t \cdot \mathbf{u}_1$ to `< 1e-12`**!

### Evaluation Matrix (`3` Saved `124M` `4-Role Hybrid` Seeds `{0, 1, 2}`, `bf16` Parity `< 1e-4`)
- **Geometry & Match Audit (`val_5M` & `val_python`):** Log realized `er`, `comm_angle_deg`, `holonomy_div_deg`, Euclidean perturbation ratio vs. `I2b`, and geodesic step perturbation ratio vs. `I2b` for `{baseline, I2b, M1_swirl, M2_rigid_so3}`.
- **Downstream Eval (`FW 5M`, `WT-103`, `LAMBADA`, `Py All`, `Py ≥12-ind`, `doc16k Q4 +vm`):**
  Evaluate `baseline` + `{slow_qkv_only (h=0), fast_qk_only (h=1), both_so3 (h=0,1)}` × `{I2b, M1_swirl, M2_rigid_so3}` (`10` conditions × `3` seeds).
- **Pre-Registered Two-Sided Interpretation (`V16-C1`):**
  - **Outcome `C1-NonComm` (`I2b > M1, M2`):** `I2b` incurs strictly larger `FW 5M` (and/or `Py ≥12-ind`) NLL damage than BOTH `M1_swirl` and `M2_rigid_so3` (`3/3` seeds) $\implies$ collapsing non-commutativity hurts *above and beyond* matched directional disruption even zero-shot.
  - **Outcome `C1-Directional` (`M1` or `M2 >= I2b`):** Equally-sized non-commuting directional perturbations cause comparable or larger zero-shot NLL damage than `I2b` $\implies$ **zero-shot `I2b` primarily reflects directional / basis mismatch of frozen weights** (not pure non-commutativity loss), validating the reviewer's methodological caution and centering our non-commutativity claim strictly on the **unconfounded frozen-stream `T=64` 3-operator diagnostic** (which holds directional basis fixed) and the **`+1,000`-step recovery study**.
