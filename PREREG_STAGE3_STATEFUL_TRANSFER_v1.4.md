# Pre-Registration Addendum v1.4: Hard-Capped 2-Job `SO(3)` Diagnostic Probe (Linear KL Consolidation Ramp & Bug-Fixed Single-Verb `english_a5_ledger`)

- **Date:** `2026-12-27`
- **Amends:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md) & [v1.3](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.3.md)
- **Trigger:** Independent Fresh `Gemini Neon (XHigh)` Step-B Audit (`7d66645d`), verdict **`RUN_TINY_SEED0_DIAGNOSTIC_FIRST`** (hard-capped 1-shot 2-job `SO(3)`-only probe, `~$1.05–$1.20`, before running Twin/RoPE controls or asking user approval for Seeds `1, 2`).

---

## 1. Two Code Bugs Fixed & Exact Mechanism Targeted

1. **Bug Fix #1 (`stage3_transfer.py` — Unfiltered Move-Token Collisions in FineWeb Distractors):**
   - `extract_fineweb_distractor_clauses()` previously failed to filter the discriminating move words (`"one"`, `"two"`, `"three"`, `"left"`, `"right"`).
   - Switch `english_a5_ledger` moves to 6 distinct single-token English prose verbs (`" Twist."`, `" Flip."`, `" Spin."`, `" Turn."`, `" Shift."`, `" Wait."` — each exact 2 tokens `[' Verb', '.']` with 100% symmetric plain `'.'` matching FineWeb distractors; zero artificial delimiter), AND ban all 6 verbs, their inflections, and exact BPE move/state/value token IDs from FineWeb distractors.
   - Keep `distractor_prob = 0.12` uniformly across ALL `L_eval` including `L = 192` (`K=32, L=192` uses only `514` prefix+move tokens, leaving `510` tokens of headroom under `T <= 1024`).
2. **Bug Fix #2 (`modal_stage3_transfer.py` — Strict Train/Eval FineWeb Distractor Split):**
   - Draw `train_fw_distractors` (`512` clauses) exclusively from `train_fw_mm` and strictly disjoint unseen `eval_fw_distractors` (`256` clauses, `exclude_clauses=set(train_fw_distractors)`) exclusively from `val_fw_mm`.
3. **Symmetric 1-Parameter Linear KL Consolidation Ramp (`50/50` FW/Py Split):**
   - Step B (`85/15` FW/Py at flat `w_kl = 2.0`) over-clamped FineWeb at `w_FW = 1.70` (`ΔFW = +0.0233`) while Python at `w_Py = 0.30` STILL cleared `ΔPy <= +0.0442`, pinning the high-Fisher `SO(3)` heads below their symmetry-breaking saddle (`rank23 = 0.1853` vs. `0.2155`).
   - Exact symmetric protocol (designed for identical 3-arm replication on Seeds `0, 1, 2` if passed):
     - `steps = 3,000`, `lr_max = 1.2e-4` (`warmup = 100`, cosine decay to `1.2e-5`), `weight_decay = 0.01`, `noop_episode_prob = 0.05`, `sft_batch_size = 32`, `L_train = [4, 20]`.
     - `replay_mode = "kl"` (`fp32` frozen Stage-2 `ref_model`), `B_lm = 8` with deterministic **`50/50` split (`4` FineWeb + `4` Python every step)**.
     - **Linear KL ramp:** `w_kl = 0.25` (`w_FW = w_Py = 0.125`) for steps `1..1600`, then linear ramp `0.25 -> 1.60` over steps `1601..3000` (ending at `w_FW = w_Py = 0.80`).
     - Log `train_fw_kl`, `train_py_kl`, `w_kl`, and `L16/L64/L96/L192` at steps `500, 1000, 1500, 1600, 2000, 2500, 3000`.

---

## 2. Hard-Capped 2-Job Probe (`SO(3)` `s0` ONLY, `~$1.05–$1.20`) & Hard Stop Rule

- **Jobs:** `split_pure_so3_dekker_60_4` (`s0`) on **(1) `py_a5_dict`** and **(2) `english_a5_ledger` v2** (skip Twin/RoPE until `SO(3)` passes!).
- **Binary Pass Criteria (on the SAME checkpoint):**
  1. `py_a5_dict`: `L96 / L128 / L192 >= 0.95 / 0.93 / 0.85`, `K=32 L96 >= 0.90`, `I2b` collapses active `L16/L96 <= 0.10` while `pass\n`-only `L16/L96/L128 >= 0.90` baseline & `>= 0.85` under `I2b`, AND **`ΔFW <= +0.05` & `ΔPy <= +0.05`**.
  2. `english_a5_ledger` v2 (unseen `val_fw_mm` distractors, `p=0.12` through `L=192`): `L96 / L128 / L192 >= 0.85 / 0.80 / 0.70`, `I2b` collapses active `L96` by `>= 50 pp` while `" Wait."`-only `L16/L96/L128 >= 0.90` baseline & `>= 0.85` under `I2b`, AND **`ΔFW <= +0.05` & `ΔPy <= +0.05`**.
- **Hard Stop Rule (Zero Sunk-Cost Spiral):**
  - If **BOTH** clear -> present complete Seed-0 diagnostic win + Fresh Neon XHigh audit to the user to approve symmetric Twin/RoPE controls + Seeds `1, 2` + Stage 4.
  - If **EITHER** misses -> **STOP ALL Stage-3 Seed-0 tinkering immediately** and present the honest Pareto frontier + Stage-2/3 Seed-0 dossier to the user.
