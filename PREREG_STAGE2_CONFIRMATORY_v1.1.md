# Pre-Registration Addendum v1.1: Stage 2 Option-B Seed-0-First Staging & Pre-Flight Fixes

- **Date:** `2026-12-27`
- **Amends:** `PREREG_STAGE2_CONFIRMATORY.md` (locked at `ac60446`; immutable original preserved intact)
- **Trigger:** Fresh independent `Gemini Neon (XHigh)` Pre-Flight Audit (`2e81f999`) executed BEFORE spending any GPU dollars.

---

## 1. Capital Staging Amendment (Option B: Seed-0-First PoC Gate)

Instead of committing `~$18+` upfront to all 3 seeds of Stage 2 before validating native `N_VAULT = 2, λ_vault = 5e-4` and `124M` Stage 3 stateful transfer, we stage execution cleanly without changing any training hyperparameter:

1. **Phase 1 (`S2-G0`, `~$0.30–$0.45` H100):** `triton-smoke --bench-arms split_pure_so3_dekker_60_4,split_abelian_twin_dekker_60_4`.
2. **Phase 2 (Stage 2 Seed 0 ONLY + Fixed Autopsy, `~$5.00–$5.50` H100):** Train `seed = 0` of `{split_pure_so3_dekker_60_4, split_abelian_twin_dekker_60_4, standard_rope_124m}` on `85% FineWeb-Edu + 15% Python` (`7,630` steps), run fixed autopsy on `split_pure_so3_dekker_60_4 s0`, and pass Fresh Neon XHigh Stage-2 Seed-0 Review.
3. **Phase 3 (Stage 3 Seed 0 Stateful Transfer PoC, `~$1.50–$2.50` H100):** Run real-BPE `124M` stateful transfer (`L_train = 4..24 → strict OOD L_eval = 64, 128, 192` + LM replay + `I2b` knockout) across the 3 saved `seed = 0` checkpoints.
4. **Phase 4 (Unlock Seeds `1, 2`, `~$11–$13` H100):** ONLY launch Stage 2 + Stage 3 Seeds `1, 2` (exact untouched hyperparameters, forming a clean 3-seed `{0, 1, 2}` confirmatory set) if Phase 3 passes `SO(3)` over `Exact-Twin` by `>= +35 pp` at strict OOD `L >= 96` and clears Fresh Neon XHigh review.

---

## 2. Pre-Flight Technical & Gate Clarifications (All Locked Before Any GPU Run)

1. **H100 WGMMA `d_ff` Alignment:** Stage-2 Layout-C/Twin `d_ff` is rounded down to a multiple of `16` (`3040` for `split_pure_so3_dekker_60_4` = `123,510,802` params, `-0.062%`; `3056` for `split_abelian_twin_dekker_60_4` = `123,529,234` params, `-0.047%` vs `123,587,328` `standard_rope_124m` — strictly `<= standard_rope_124m`, `< 0.08%` parity) to stay on H100 128-bit `bf16` Tensor Core fast paths.
2. **Exact-Twin Abelian Control Disclosure & Init Parity:**
   - `split_abelian_twin_dekker_60_4` initializes `axis_proj` at `std = 0.24 * sqrt(2) / sqrt(d_model) ≈ 0.3394 / sqrt(d_model)` to match `SO(3)⊕1`'s initial per-step unit-vector displacement (accounting for the 3D Gaussian norm $\sqrt{3}$ factor).
   - **Honest subspace note:** `SO(3)⊕1` acts on 15 × `(1 invariant + 3 rotated)` blocks (leaving 15/60 scalar coordinates invariant per head), whereas `SO(2)^30` acts on 30 × 2D commutative planes (0 invariant coordinates, 30 independent content-gated clocks). We report this `(1+3)` vs `(2+2)` decomposition explicitly rather than claiming subspace identity; Stage 3 $A_5$ / $S_4$ non-Abelian separation cannot arise from invariant scalar lanes.
3. **Non-Strawman `16k` RoPE Evaluation:** `standard_rope_124m` is evaluated at `16k` both **raw** AND with **zero-retrain static YaRN (`yarn`)** and **True Dynamic YaRN (`true_dynamic_yarn`)** (Peng et al., ICLR 2024; exact Paper-1 formulas).
4. **Corrected `S2-G0` Untrained `bf16` KV Parity Threshold:** Untrained random-init `50,304`-vocab models have near-tied logits where normal `bf16` rounding flips `3–6%` of argmaxes (`mean_abs_logit_diff ~ 0.0055`). Thus `S2-G0` requires `bf16_mean_abs_logit_diff < 0.02`, `bf16_max_abs_logit_diff < 0.15`, `bf16_top1_token_agreement >= 0.90` on random init, while retaining `bf16_top1_token_agreement >= 0.985` on **trained** Stage 2 checkpoints.
5. **Corrected `S2-G3` Non-Trivial Learned Non-Abelian Geometry Gate:** Because untrained random-init `SO(3)` already saturates Haar-uniform holonomy (`~131°` vs `126.48°`), `S2-G3` requires genuinely learned non-Abelian structure:
   - `axis_proj` Frobenius norm grows `>= 3.0×` above init against `weight_decay = 0.1`,
   - `quat_commutator_norm >= 0.25` (vs `~0.03` at init),
   - `effective_rank >= 1.85` (resisting collapse to 1D Abelian rotation), AND
   - Norm-preserving rank-1 Abelianization (`I2b`) degrades `5M` FW, `WT-103`, `LAMBADA`, and `Python All` simultaneously.
6. **Seed-0 Go/No-Go Thresholds (`Phase 2 -> Phase 3`):**
   - `split_pure_so3_dekker_60_4` matches `split_abelian_twin_dekker_60_4` (`<= +0.008` nats `FW 5M`, `<= +0.015` nats `Python All`) and beats `standard_rope_124m` on `FW 5M`, `WT-103`, Combined `85/15` NLL, and raw `16k` (while reporting `standard_rope + YaRN / True-Dynamic-YaRN` transparently).
   - Native (zero post-hoc patch!) `16k` frozen-clock prose recall hits `>= 0.75` overwritten AND `>= 0.70` untouched, with raw `n=64 16k Q4 <= 3.65`.
