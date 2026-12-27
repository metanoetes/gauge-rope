# Pre-Registration: Wave 4B Confirmatory Multi-Seed Closure (`gauge-rope`, Paper 2A)

- **Date:** `2026-12-27`
- **Builds On:** [PREREG_STAGE2_CONFIRMATORY_v1.1.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE2_CONFIRMATORY_v1.1.md), [PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md), and [PREREG_STAGE3_WAVE4A_AND_STAGE4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_WAVE4A_AND_STAGE4.md); recommended by Fresh `Gemini Neon (XHigh)` reviewer `b34b312f`.
- **Budget Cap (Staged Variant C):** **`$16.69` base / `$18.82` conditional ceiling / `$20.00` hard cap**.
- **Zero-Retune Confirmatory Lock:** Every Stage 2 and Stage 3 `v1.4` hyperparameter is **100% BYTE-IDENTICAL to Seed 0** so Seeds `{0, 1, 2}` form a clean, zero-post-selection 3-seed confirmatory set.

---

## 1. Wave 4B-1: Stage 2 + Causal `SO(3)` Autopsy (`s1, s2`, `~$12.08`)

- **Trigger:** Wait for live sibling process `helical-mrope` Stage 8B (`PID 83232`) to exit cleanly (zero Modal H100 concurrency contention).
- **Stage 2 Training (`6` parallel H100 jobs, `~$11.53`):**
  - Arms: `split_pure_so3_dekker_60_4`, `split_abelian_twin_dekker_60_4`, `standard_rope_124m`.
  - Seeds: `{1, 2}`, `7,630` steps (`500.17M` tokens, `85% FineWeb-Edu + 15% Python`), byte-identical to `s0`.
- **Causal `SO(3)` Autopsy (`2` parallel H100 jobs, `~$0.56`):**
  - `split_pure_so3_dekker_60_4` on `{s1, s2}`: Part A (`axis_proj` norm growth, `effective_rank`, `qcomm`), Part B (`I1`, `I2a`, `I2b_rank1_normpres` preserving native `λ_vault = 5e-4` and all 15 $v_0$ lanes), Part C (`16k` KV).
- **Audit Gate (`G-4B1`, Fresh `Gemini Neon (XHigh)` Review BEFORE Stage 3 Spend):**
  - Verify `3/3`-seed replication (`Mean ± SD`) on `FW 5M` (`SO(3) < Twin` & `SO(3) < RoPE`), `WT-103`, `LAMBADA PPL`, `Py >=12-indent`, `doc16k Q4`, AND `3/3`-seed `I2b_rank1_normpres` degradation (`ΔFW > +0.04`, `ΔPy >=12-ind > +0.20`, neutralizing the `(1+3)` vs `(2+2)` pretraining confound).

---

## 2. Wave 4B-2: Untouched `v1.4` Stage 3 Confirmatory Core (`s1, s2`, `~$4.61`)

- **Protocol (100% Untouched `v1.4`):** `steps=3000`, `lr_max=1.2e-4`, `wd=0.01`, `noop_episode_prob=0.05`, frozen `fp32` Stage-2 KL replay with deterministic `50/50` FW/Py (`4 FW + 4 Py`), linear ramp `w_kl = 0.25 -> 1.60` over steps `1601..3000`, disjoint `512` `train_fw_mm` vs. `256` `val_fw_mm` FineWeb distractors.
- **Jobs (`8` parallel H100 jobs — skips dead-flat scratch controls):**
  - `py_a5_dict`: all `3` pretrained arms (`SO(3)`, `Twin`, `RoPE`) × `{s1, s2}` (`6` jobs, `~$3.29`) → completes 100% symmetric `3-arm × 3-seed` primary headline table.
  - `english_a5_ledger` v2: `split_pure_so3_dekker_60_4` × `{s1, s2}` (`2` jobs, `~$1.32`) → directly tests `SO(3)`'s `step 1600` grokking stability across held-out seeds before spending on `Twin/RoPE`.

---

## 3. Conditional Wave 4B-3: Symmetric `english_a5_ledger` v2 Baselines (`$0.00` OR `~$2.13`)

- **Binary Trigger Rule:**
  - **RUN Wave 4B-3 (`4` jobs, `Twin + RoPE × {s1, s2}`, `~$2.13`, total `~$18.82 <= $20.00`):** IF AND ONLY IF `split_pure_so3` clears `english_a5_ledger` v2 cleanly on held-out seeds (`L96 >= 0.50` on `>= 1/2` of `{s1, s2}` **AND** 3-seed `{0, 1, 2}` `L96` mean `>= 0.55`).
  - **ELSE STOP at `$16.69`:** Lead Paper 2A with the 100% symmetric 3-seed `py_a5_dict` confirmatory table and report all 3 seeds of `english_a5_ledger` v2 honestly as a prose-with-unseen-distractors stress test documenting the `step 1600` KL-ramp timing boundary (zero `v1.5` post-hoc retuning).
