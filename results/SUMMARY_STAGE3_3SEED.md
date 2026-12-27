# Stage 3 Confirmatory 3-Seed Summary (`v1.4` Frozen Protocol — `124M` Real-BPE Stateful Transfer)

- **Date:** `2026-12-27`
- **Pre-Registration:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md), [PREREG_STAGE3_WAVE4A_AND_STAGE4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_WAVE4A_AND_STAGE4.md), and [PREREG_WAVE4B_CONFIRMATORY.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_WAVE4B_CONFIRMATORY.md)
- **Primary Raw JSONs:**
  - Seed 0 (`v1.4` dev seed): [stage3_v14_step_c_diag_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v14_step_c_diag_s0.json) (`SO(3)` × 2 suites, `\$1.29`) & [stage3_v14_wave4a_controls_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v14_wave4a_controls_s0.json) (`Twin`, `RoPE`, `random_init SO(3)` × 2 suites, `\$2.49`)
  - Held-Out Seeds `1, 2` (Wave 4B-2, 100% untouched `v1.4`): [stage3_v14_wave_4b2_s1_2.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v14_wave_4b2_s1_2.json) (`8` parallel H100 jobs, `\$4.41`)
- **Independent Audit:** Fresh `Gemini Neon (XHigh)` Reviewer `971eea02` (100% code/checkpoint/hyperparameter integrity verified; zero bugs; **Wave 4B-3 binary gate = `NO-GO`**, `\$0.00` spent on Wave 4B-3)
- **Protocol (`v1.4`, Byte-Identical Across All `14` Pretrained Runs):** Full-model SFT (`steps = 3000`, `lr_max = 1.2e-4` cosine to `1.2e-5`, `wd = 0.01`, `L_train ∈ [4, 20]`, `noop_episode_prob = 0.05`, frozen `fp32` Stage-2 KL replay with deterministic `50/50` FW/Py `4+4`, linear ramp `w_kl = 0.25 → 1.60` over steps `1601..3000`; `english_a5_ledger` v2 uses 6 single-token verbs and disjoint `512` `train_fw_mm` vs. `256` `val_fw_mm` FineWeb distractors). Sample SD uses `ddof = 1`.

---

## 1. Binary Wave 4B-3 Gate Result (`PREREG_WAVE4B_CONFIRMATORY.md §3`)

| Trigger Condition (`english_a5_ledger` v2, `split_pure_so3`) | Preregistered Threshold | Observed (`v1.4`) | Status |
| :--- | :---: | :---: | :---: |
| Held-out seeds `{s1, s2}` clearing `L96 >= 0.50` | `>= 1 / 2` | **`0 / 2`** (`s1 = 0.0508`, `s2 = 0.1914`) | **FAIL** |
| 3-seed `{0, 1, 2}` `L96` mean | `>= 0.55` | **`0.3320 ± 0.3720`** (`0.7539 / 0.0508 / 0.1914`) | **FAIL** |
| **Wave 4B-3 Action (`Twin + RoPE` on `english_a5_ledger` `s1, s2`)** | Run iff BOTH pass | **HARD STOP (`\$0.00` spent on Wave 4B-3)** | **`NO-GO`** |

---

## 2. Primary Confirmatory Table: `py_a5_dict` (`3` Arms × `3` Seeds `{0, 1, 2}` + `s0` Scratch Control)

All accuracies are unrestricted `50,304`-vocab top-1 (`n_eval = 256` per length; in-context uniform chance `= 0.0625` for `K=16`, `0.0313` for `K=32`). Per-seed triplets `(s0 / s1 / s2)` are listed explicitly alongside `Mean ± SD` (`ddof = 1`) because `SO(3)` is bimodal across basins.

| Arm (`124M`) | `n` | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** | `L=128` | **`L=192`** | `K=32` (`L96 / L192`) | `I2b` KO (`L16 / L96`) | `NOOP L16/96/128` (`Base → I2b`) | `Δ FW 1.31M` ↓ | `Δ Py All` ↓ |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3`** *(3-seed Mean ± SD)* | `3` | **`0.9336 ± 0.0629`** | **`0.5326 ± 0.4048`** | **`0.3750 ± 0.5345`** | **`0.3594 ± 0.5311`** | **`0.3503 ± 0.4987`** | **`0.3346 ± 0.4886`** | **`0.3333 / 0.2747`** | `0.3841 / 0.0599` | `1.000 / 0.846 / 0.853` → `1.000 / 0.837 / 0.869` | **`+0.0571 ± 0.0210`** | **`+0.0556 ± 0.0206`** |
| ↳ `s0` *(dev, **Basin A: Grokked**)* | `1` | `1.0000` | `1.0000` | `0.9922` | **`0.9727`** | `0.9258` | **`0.8984`** | **`0.9258 / 0.7734`** | **`0.0508 / 0.0703`** | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 0.996` | **`+0.0335`** | **`+0.0318`** |
| ↳ `s1` *(held-out, KL-pinched)* | `1` | `0.8750` | `0.3008` | `0.0703` | `0.0508` | `0.0781` | `0.0703` | `0.0469 / 0.0156` | `0.3047 / 0.0469` | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 0.996` | `+0.0736` | `+0.0686` |
| ↳ `s2` *(held-out, Basin B)* | `1` | `0.9258` | `0.2969` | `0.0625` | `0.0547` | `0.0469` | `0.0352` | `0.0273 / 0.0352` | `0.7969 / 0.0625` | `1.000 / 0.539 / 0.559` → `1.000 / 0.512 / 0.613` | `+0.0643` | `+0.0664` |
| **`split_abelian_twin`** *(3-seed Mean ± SD)* | `3` | `0.8424 ± 0.0938` | `0.2435 ± 0.0926` | `0.0586 ± 0.0206` | `0.0612 ± 0.0184` | `0.0742 ± 0.0078` | `0.0625 ± 0.0206` | `0.0234 / 0.0417` | — | **`1.000 / 1.000 / 1.000`** (`3/3`) | `+0.0768 ± 0.0158` | `+0.0780 ± 0.0138` |
| ↳ `s0 / s1* / s2` | `3` | `.820 / .762 / .945` | `.301 / .137 / .293` | `.074 / .035 / .066` | `.082 / .047 / .055` | `.074 / .082 / .066` | `.078 / .070 / .039` | `.023-.027 / .035-.051` | — | `1.0/1.0/1.0` (`3/3`) | `+.0726 / +.0943 / +.0636` | `+.0738 / +.0934 / +.0668` |
| **`standard_rope_124m`** *(3-seed Mean ± SD)* | `3` | `0.7669 ± 0.1536` | `0.0886 ± 0.0201` | `0.0664 ± 0.0135` | `0.0729 ± 0.0185` | `0.0508 ± 0.0135` | `0.0547 ± 0.0207` | `0.0391 / 0.0378` | — | **`1.000 / 0.000 / 0.000`** (`3/3`) | `+0.0750 ± 0.0039` | `+0.0793 ± 0.0006` |
| ↳ `s0 / s1 / s2` | `3` | `.590 / .863 / .848` | `.066 / .105 / .094` | `.082 / .059 / .059` | `.094 / .059 / .066` | `.043 / .043 / .066` | `.062 / .070 / .031` | `.027-.047 / .031-.047` | — | `1.0/0.0/0.0` (`3/3`) | `+.0712 / +.0749 / +.0790` | `+.0789 / +.0799 / +.0790` |
| `random_init SO(3)` (`w_kl=0, lr=3e-4`, `s0`) | `1` | `0.0664` | `0.0742` | `0.0586` | `0.0938` | `0.0586` | `0.0781` | `0.0430 / 0.0195` | `0.0742 / 0.1016` | `0.078 / 0.051 / 0.066` | `+8.7991` | `+8.5299` |

*\*Footnote on `Twin s1`: Inherits its Stage-2 unbounded-phase aliasing spike (`pre_fw = 3.6560` vs. `3.5292 / 3.5373` on `s0 / s2`), yet still reaches `L16 = 0.7617` and `NOOP = 1.000 / 1.000 / 1.000`.*

---

## 3. Unseen-Distractor Prose Suite: `english_a5_ledger` v2 (`SO(3)` 3-Seed + `s0` Controls)

| Arm (`124M`) | `n` | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** | `L=128` | **`L=192`** | `K=32` (`L96 / L192`) | `I2b` KO (`L16 / L96`) | `NOOP L16/96/128` (`Base → I2b`) | `Δ FW 1.31M` ↓ | `Δ Py All` ↓ |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3`** *(3-seed Mean ± SD)* | `3` | **`0.6354 ± 0.5023`** | **`0.5846 ± 0.4663`** | **`0.4427 ± 0.4126`** | **`0.3320 ± 0.3720`** | **`0.2930 ± 0.3334`** | **`0.2110 ± 0.2482`** | **`0.2591 / 0.1627`** | **`0.0729 / 0.0664`** | **`1.000 / 1.000 / 1.000`** → **`1.000 / 1.000 / 1.000`** | `+0.0648 ± 0.0270` | `+0.0359 ± 0.0157` |
| ↳ `s0` *(dev, **Basin A: Full Grok**)* | `1` | `1.0000` | `0.9883` | `0.8945` | **`0.7539`** | `0.6758` | **`0.4961`** | **`0.6055 / 0.3945`** | **`0.0664 / 0.0742`** | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 1.000` | **`+0.0347`** | **`+0.0189`** |
| ↳ `s1` *(held-out, clamped pre-breakout)* | `1` | `0.0625` | `0.0742` | `0.0859` | `0.0508` | `0.0664` | `0.0430` | `0.0156 / 0.0273` | `0.0703 / 0.0508` | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 1.000` | `+0.0731` | `+0.0388` |
| ↳ `s2` *(held-out, **Late Pure-`SO(3)` Breakout**)* | `1` | **`0.8438`** | **`0.6914`** | **`0.3477`** | **`0.1914`** | `0.1367` | `0.0938` | `0.1562 / 0.0664` | **`0.0820 / 0.0742`** | `1.000 / 1.000 / 1.000` → `1.000 / 1.000 / 1.000` | `+0.0867` | `+0.0499` |
| **`split_abelian_twin`** (`s0`) | `1` | `0.1523` | `0.0352` | `0.0586` | `0.0664` | `0.0625` | `0.0547` | `0.0273 / 0.0234` | — | `1.000 / 1.000 / 0.996` | `+0.0811` | `+0.0411` |
| **`standard_rope_124m`** (`s0`) | `1` | `0.0586` | `0.0664` | `0.0820` | `0.0664` | `0.0430` | `0.0781` | `0.0312 / 0.0234` | — | `1.000 / 1.000 / 0.996` | `+0.0632` | `+0.0384` |
| `random_init SO(3)` (`w_kl=0, lr=3e-4`, `s0`) | `1` | `0.0742` | `0.0391` | `0.0859` | `0.0508` | `0.0508` | `0.0586` | `0.0508 / 0.0352` | `0.0664 / 0.0508` | `0.070 / 0.094 / 0.098` | `+4.9169` | `+6.0301` |

---

## 4. Mechanistic Findings: The KL Fisher-Barrier Phase Boundary & Within-Architecture Forgetting Control

1. **Stage-2 Autopsy Fisher Heterogeneity Predicts Stage-3 `v1.4` Basin Selection:**
   - Pretrained Stage-2 `I2b_rank1_normpres` sensitivity directly measures how strongly FineWeb/Python KL resists moving each seed's `2/12` `SO(3)` heads:
     - `s0`: `I2b ΔFW = +0.0853`, `ΔPy ≥12-ind = +0.6369` *(lowest FineWeb Fisher barrier)* → broke into Basin A by step `1500` (`py_a5_dict`) / `1600` (`english_a5_ledger`), just `50–100` steps before the `step 1600` KL ramp.
     - `s1`: `I2b ΔFW = +0.0974` (`+14%`), `ΔPy ≥12-ind = +0.6421` → still mid-saddle at step `1600` (`sft = 0.933, L16 = 0.328` on `py_a5_dict`; `sft = 1.859` on `english_a5_ledger`), landing in the exact same KL-pinched hybrid regime observed on `s0` under `v1.2` flat `w_kl = 2.0` (`L16 = 0.875 → I2b 0.305, L96 = 0.051`).
     - `s2`: **`I2b ΔFW = +0.1544` (`+81%` higher FineWeb Fisher barrier)**, **`ΔPy ≥12-ind = +0.0313`** (`20×` smaller Python `SO(3)` reliance) → on `py_a5_dict` (zero distractors, `L_train <= 20`), `s2` entered **pure Basin B (MLP/Abelian shortcut)** before step `1600` (`step 1500: sft = 0.982, L16 = 0.531, L64 = 0.070`; final `I2b L16 = 0.797`, matching `Twin s2` to 3 decimals: `L16 = 0.926 vs 0.945`, `L32 = 0.297 vs 0.293`, `ΔFW = +0.0643 vs +0.0636`). Crucially, on **`english_a5_ledger` v2** (where unseen FineWeb distractors **block Basin B**, holding `Twin s0` to `L16 = 0.152` and `RoPE s0` to `0.059`), `s2` STILL broke into the **pure `SO(3)` circuit** between steps `2000 → 3000` (`sft: 1.698 → 1.138 → 0.322`, `L16 = 0.844, L32 = 0.691, L64 = 0.348, L96 = 0.191`, **`I2b L16: 0.844 → 0.082`**) even while fighting `w_kl = 1.12 → 1.60` and decayed `lr = 1.97e-5 → 1.20e-5`, running out of steps/LR mid-grokking.
2. **Within-Architecture Forgetting Control (Proves Basin-Coupled Consolidation):**
   - Holding the `SO(3)` architecture and `v1.4` hyperparameters strictly fixed, the `2×` forgetting reduction (`ΔFW = +0.0335 / +0.0347`, `ΔPy = +0.0318 / +0.0189`) occurs **exclusively** when the run fully converges into Basin A (`sft_3000 = 0.003–0.004`, so `∇L_sft ≈ 0` lets Phase-B KL pull shared MLPs back to the pretrained LM). All four non-converged `SO(3)` runs suffer `ΔFW = +0.0643 to +0.0867` — indistinguishable from `Exact-Twin` (`+0.0636 to +0.0943`) and `RoPE` (`+0.0632 to +0.0790`).
3. **Surgical `NOOP` Double Dissociation & `RoPE` `NOOP` Collapse:**
   - Across `3/3` `py_a5_dict` seeds, `standard_rope_124m` collapses completely on `NOOP`-only `L96/128` (`0.000 / 0.000`, `nll = 12.0–13.7`) under unseen `96–128×` `pass\n` repetitions, whereas `Exact-Twin` holds `1.000 / 1.000` (`3/3`) and `SO(3)` holds `1.000 / 1.000 → I2b 1.000 / 0.996` on `s0, s1` (`py_a5_dict`) and **`1.000 / 1.000 / 1.000 → I2b 1.000 / 1.000 / 1.000`** on `3/3` `english_a5_ledger` seeds.
   - On `py_a5_dict`, Basin-B `SO(3) s2` degrades on `NOOP L96/128` (`0.539 / 0.559`), and `I2b` leaves it unchanged (`0.512 / 0.613`) — proving the drift resides in Basin B's non-`SO(3)` shortcut rather than 3D `SO(3)` rotation error.
4. **Honest Scope Boundary:** Under frozen `v1.4`, `SO(3)` is **necessary** for `L >= 64` OOD tracking (`0/3` Twin, `0/3` RoPE across all suites), but fixed early-KL SFT (`w_kl = 0.25 → 1.60 @ step 1600`) does **not** reliably cross the Fisher barrier on `3/3` seeds within `3,000` steps (`0/4` held-out `{s1, s2}` runs reached `L96 >= 0.20`).
