# Pre-Registration: Stage 3 `v1.5` Two-Phase Decoupled Fisher-Barrier Causal Test (`gauge-rope`, Paper 2A)

- **Date:** `2026-12-27`
- **Builds On:** [PREREG_WAVE4B_CONFIRMATORY.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_WAVE4B_CONFIRMATORY.md) and [SUMMARY_STAGE3_3SEED.md](file:///Users/peterwei/wokshop/gauge-rope/results/SUMMARY_STAGE3_3SEED.md) (frozen `v1.4` 3-seed baseline; Wave 4B-3 halted `NO-GO`, `\$0.00`).
- **Endorsed By:** Two independent Fresh `Gemini Neon (XHigh)` reviewers (`971eea02` & `6f23aab2`), with `w_kl = 0.05` and noise-calibrated gate thresholds locked from `6f23aab2`'s quantitative KL/LR-integral stress-test.
- **Presentation Integrity Rule (Zero Suppression):** Frozen `v1.4` 3-seed results (`py_a5_dict` `3-arm × 3-seed` + `english_a5_ledger` `SO(3)` `3-seed`) MUST remain **FIRST and UNMODIFIED** as Table 4A in [PAPER.md](file:///Users/peterwei/wokshop/gauge-rope/PAPER.md). `v1.5` is reported strictly alongside it as Table 4B: a pre-registered causal test of the Phase-1 KL/LR Fisher-barrier hypothesis.
- **Hard Budget Cap:** **`\$1.56` Step-1 Gate** (`2` H100 jobs) → optional **`+\$4.95` Step-2 Symmetric Controls** (`7` H100 jobs) = **`\$6.51` absolute ceiling** (**zero `v1.6` retuning permitted**).

---

## 1. Scientific Hypothesis Being Tested

Frozen `v1.4` (`steps = 3000`, immediate cosine LR decay `1.2e-4 → 1.2e-5`, `w_kl = 0.25 → 1.60` ramping at step `1600`) exposed two distinct failure mechanisms on held-out seeds `{s1, s2}`:
1. **Basin-B MLP competition on distractor-free `py_a5_dict`** (`L_train <= 20`, where `Twin` hits `82–95%` at `L=16` and `SO(3) s2` converged to Basin B with `I2b L16 = 0.797`).
2. **KL/LR Fisher-barrier pinching on distractor-protected `english_a5_ledger` v2** (where unseen FineWeb distractors block Basin B: `Twin s0 L16 = 0.152`, `RoPE s0 = 0.059`, while `SO(3) s2` still broke into a pure `SO(3)` circuit late [`step 2500–3000`, `L16=0.844, L32=0.691, L64=0.348, I2b L16: 0.844 → 0.082`] even fighting `w_kl = 1.12 → 1.60` and decayed `lr = 1.97e-5 → 1.20e-5`, and `s1` ticked up at step `2500` before being clamped back down).

**Causal Prediction:** Keeping `english_a5_ledger` v2 (`L_train = [4, 20]`, 6 single-token verbs, disjoint `512/256` FineWeb distractors) **100% unchanged**, decoupling Phase-1 symmetry breaking (constant `lr = 1.2e-4`, loose KL leash `w_kl = 0.05`) from Phase-2 manifold consolidation (`cosine lr: 1.2e-4 → 1.2e-5`, linear ramp `w_kl: 0.05 → 1.60`) symmetrically across all arms will causally rescue held-out `SO(3)` seeds `{s1, s2}` to `L96 >= 0.65` with surgical `I2b` double dissociation and `ΔFW / ΔPy <= +0.05`, while `Exact-Twin` and `standard_rope` remain near chance at `L >= 64`.

---

## 2. Exact `v1.5` Protocol (100% Arm-Symmetric)

- **Suite:** `english_a5_ledger` v2 (`L_train ∈ [4, 20]`, `dict_k = 16`, `noop_episode_prob = 0.05`, `512` `train_fw_mm` vs. `256` `val_fw_mm` disjoint distractors — **zero task modifications**).
- **Schedule (`steps = 4000`, `sft_batch_size = 32`, `lm_batch_size = 8`, `50/50` deterministic `4 FW + 4 Py` `fp32` frozen-Stage-2 KL replay, `wd = 0.01`):**
  - **Phase 1 (`steps 1..2500` — Unclamped Symmetry Breaking):** linear warmup `1..100` to `lr_max = 1.2e-4`, then **constant `lr = 1.2e-4`** through step `2500` (`lr_decay_start_step = 2500`), constant weak KL leash **`w_kl = 0.05`** (`5×` looser than `v1.4`'s `0.25`, bounded Phase-1 drift).
  - **Phase 2 (`steps 2501..4000` — Manifold Consolidation):** cosine decay `lr: 1.2e-4 → 1.2e-5` over `1,500` steps, linear KL ramp **`w_kl: 0.05 → 1.60`** over `1,500` steps (`kl_ramp_start_step = 2500`, `kl_weight_end = 1.60`).

---

## 3. Two-Stage Gated Execution & Binary Kill-Switch

### Step 1 — Hard-Gated Causal Test (`\$1.56`, `2` parallel H100 jobs)
- **Runs:** `split_pure_so3_dekker_60_4` × `{s1, s2}` on `english_a5_ledger` v2 (`--mode v15-gate`).
- **Saved to:** `results/stage3_v15_gate_s1_2.json`.
- **Per-Seed Pass Definition (ALL criteria must hold simultaneously):**
  1. `final_eval["L96"]["final_acc"] >= 0.65` (`>10×` chance `0.0625`, accounting for end-ramp shear)
  2. `knockout_I2b["I2b_rank1_normpres"]["L16"]["final_acc"] <= 0.12` **AND** `["L96"]["final_acc"] <= 0.12` *(noise-calibrated for `n = 256` around `0.0625` chance)*
  3. `pure_lookup_noop_only` `L16, L96, L128 >= 0.95` **AND** `I2b_pure_lookup_noop_only` `L16, L96, L128 >= 0.95`
  4. `forgetting_audit["delta_fw_nats"] <= 0.05` **AND** `forgetting_audit["delta_py_nats"] <= 0.05`
- **Binary Gate Decision:**
  - **PASS (`>= 1 / 2` of `{s1, s2}` clears ALL 4 criteria):** Proceed to Step 2 (`+\$4.95`).
  - **FAIL (`0 / 2`):** **HARD STOP IMMEDIATELY at `\$1.56`** (`\$0.00` spent on Step 2; zero `v1.6` retuning), report the falsification of the Fisher-barrier hypothesis honestly, demote Stage 3 to a compact honest boundary subsection/Appendix, and close Paper 2A on Pillars 1, 2 (`3/3` + Causal Autopsy), and 4.

### Step 2 — Symmetric `3-Arm × 3-Seed` Controls (`\$0.00` OR `+\$4.95`, `7` parallel H100 jobs)
- **Runs (ONLY on Step-1 PASS):** `split_pure_so3_dekker_60_4` × `{s0}` (`1` job) + `split_abelian_twin_dekker_60_4` × `{s0, s1, s2}` (`3` jobs) + `standard_rope_124m` × `{s0, s1, s2}` (`3` jobs) on `english_a5_ledger` v2 (`--mode v15-controls`).
- **Saved to:** `results/stage3_v15_controls_s0_1_2.json`.
- **Closure:** Audit with a fresh `Gemini Neon (XHigh)` reviewer, update `SUMMARY_STAGE3_3SEED.md` and `PAPER.md` (with frozen `v1.4` Table 4A verbatim FIRST and symmetric `v1.5` Table 4B second), and close Paper 2A.
