# Pre-Registration Addendum v1.2: Stage 3 Seed-0 Closure Pass (Frozen-KL Replay, `english_a5_ledger`, & Pure-NOOP Anchor)

- **Date:** `2026-12-27`
- **Amends:** [PREREG_STAGE3_STATEFUL_TRANSFER.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER.md) (`70721fc`) & [v1.1](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.1.md) (`c416fd2`)
- **Trigger:** Independent Fresh `Gemini Neon (XHigh)` Stage-3 Seed-0 Audit (`88ee0c2f`), verdict `POLISH_ENGLISH_AND_DFW_FIRST_THEN_DECIDE` (`~$1.50–$1.85` Seed-0 closure pass BEFORE spending `$12–$15` on Seeds `1, 2`).

---

## 1. Exact Diagnosed Mechanisms & 100% Symmetric Fixes

1. **Frozen-Stage-2 KL Trust-Region Replay (Closes `S3-G3` `ΔFW <= +0.05` & Post-Saturation Drift):**
   - Replace noisy 1-hot CE replay (`grad != 0` at $\theta_0$) with exact token-level forward KL to the frozen Stage-2 checkpoint:
     $$\mathcal{L} = \mathcal{L}_{\text{SFT}} + w_{\text{KL}} \cdot \mathrm{KL}\!\left(p_{\theta_0}(\cdot \mid x_{\text{lm}}) \,\|\, p_{\theta}(\cdot \mid x_{\text{lm}})\right)$$
   - `w_kl = 2.0`, `B_lm = 8` (`T = 1024`, exact `85%` FineWeb + `15%` Python), full-model SFT (all `124M` params trainable symmetrically across all 3 arms — zero LoRA/freeze handicap!), **`lr_max = 6e-5`** (matching Stage-2's final cosine LR), **`wd = 0.0`**, `steps = 3,000`.
   - At $\theta = \theta_0$, $\nabla_\theta \mathcal{L}_{\text{KL}} = 0$ identically (zero diffusion noise), forming an exact Fisher trust region around the Stage-2 language model.
2. **Natural-English Injective Codebook with FineWeb Distractors (`english_a5_ledger`, Closes `S3-G1b`):**
   - Replaces the 1-slot `english_a5` quotient (which suffered an exact Schur's Lemma $A_4$-stabilizer centroid collapse $\frac{1}{12}\sum_{h\in A_4}\rho_3(h)v_0 = \mathbf{0}$) with 100% natural-English prose codebook + moves (`"Code: gold is lamp, silver is drum, ... ."`, `" Rotate one."`, `" Rotate two."`, `" Rotate three."`, `" Cycle left."`, `" Cycle right."`, `" Wait."`) interleaved with **real FineWeb-Edu prose distractor sentences** (`T <= 960 <= 1024` even at `L = 192` and zero-shot OOD `K = 32`!).
3. **5% Pure-NOOP Training Episodes (`noop_episode_prob = 0.05`, Closes `L = 96/128` Double Dissociation):**
   - Symmetrically across all 3 arms during `py_a5_dict` and `english_a5_ledger` training, `5%` of episodes are pure-NOOP (`pass\n` / `" Wait."`, `L ∈ [4, 20]`) so every arm learns `ω(NOOP) ≈ 0` cleanly out to `L = 128+`.

---

## 2. Seed-0 Step-B Closure Wave (`5` Parallel H100 Jobs, `~$1.60–$1.85`) & Unlock Criteria

- **Jobs:** `split_pure_so3_dekker_60_4` & `standard_rope_124m` on `py_a5_dict`; all 3 arms (`split_pure_so3_dekker_60_4`, `split_abelian_twin_dekker_60_4`, `standard_rope_124m`) on `english_a5_ledger` (all `s0`, identical `lr_max = 6e-5, wd = 0.0, w_kl = 2.0, B_lm = 8, noop_ep = 0.05, 3,000` steps).
- **Binary Unlock Gate for Seeds `1, 2` + Stage 4 GQA `1.2B` + Bridge 3:**
  1. `py_a5_dict` (`split_pure_so3`): `L96/L128/L192 >= 0.95 / 0.93 / 0.85`, `K=32 L96 >= 0.90`, `I2b` collapses active `L16/L96 <= 0.10` while `pass`-only `L16/L96/L128` hold `>= 0.90` baseline and `>= 0.85` under `I2b`, AND **`ΔFW <= +0.05` and `ΔPy <= +0.05`** on the SAME checkpoint.
  2. `english_a5_ledger`: `split_pure_so3` beats both `split_abelian_twin` and `standard_rope` by **`>= +50 pp` at `L = 96, 128, 192`**, `I2b` collapses active `L96 >= 50 pp` while sparing `" Wait."`-only lookup, AND **`ΔFW <= +0.05` and `ΔPy <= +0.05`** on the SAME checkpoint.
