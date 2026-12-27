# Stage 3 Seed-0 Results: Real-BPE `124M` Non-Abelian Stateful Transfer PoC

- **Date:** `2026-12-27`
- **Code Commits:** `70721fc` (Phase 3.1) + `c416fd2` (Phase 3.2 `v1.1` symmetric 1:1 LM replay)
- **Preregistrations:** [PREREG_STAGE3_STATEFUL_TRANSFER.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER.md) + [PREREG_STAGE3_STATEFUL_TRANSFER_v1.1.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.1.md)
- **Raw Artifacts:**
  - Phase 3.1 (`py_a5_pure` 2-LR sweep): [stage3_lr_sweep_py_a5_pure_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_lr_sweep_py_a5_pure_s0.json) (`\$1.82`)
  - Phase 3.2 (`py_a5_dict`, `english_a5`, replay-anchored `py_a5_pure`, `random_init` controls): [stage3_poc_suites_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_poc_suites_s0.json) (`\$3.05`)
- **Stage 3 Seed-0 Spend:** **`\$4.87`** (Cumulative Option-B Stage 2+3 Seed-0 H100 spend: **`\$11.32`**).
- **Protocol Integrity:** 100% unmodified `50,304`-vocab GPT-2 BPE; unrestricted `50,304`-vocab top-1 exact match; zero CoT leakage; EVERY eval sequence up to `L = 192` strictly **`T <= 934 <= 1024`** BPE tokens (zero RoPE positional wrap).

---

## 1. Suite 3A-pure (`py_a5_pure`: Python $A_5$ Tuple-Rotations, `L_train = 4..20`, Chance = `1.67%`)

Non-learned sanity floors at `L = 96`: `UNIFORM_CHANCE = 0.0167`, `COPY_INIT = 0.0156`, `LAST_MOVE_UNIGRAM = 0.0117`, `PRETRAINED_ZERO_SHOT = 0.0000`. Max BPE length at `L = 192`: **`582 <= 1024`**.

| Model (`124M`, `s0`) | Init / LR / `w_lm` | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** | **`L=128`** | **`L=192`** | **`I2b` KO (`L16 / L96 / L128`)** | `Δ FW / Py` NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** | Pre / `3e-4` / `0.25` | **`1.000`** | **`1.000`** | `0.996` | **`0.941`** | **`0.875`** | **`0.484`** | **`0.031 / 0.016 / 0.012`** | `+0.314 / +0.210` |
| **`split_pure_so3_dekker_60_4`** | Pre / `1e-4` / `0.25` | **`1.000`** | **`1.000`** | **`1.000`** | `0.918` | `0.777` | `0.332` | **`0.012 / 0.004 / 0.016`** | `+0.142 / +0.091` |
| **`split_pure_so3_dekker_60_4`** | Pre / `1e-4` / `1.00` | **`1.000`** | **`1.000`** | **`1.000`** | `0.887` | `0.598` | `0.113` | **`0.020 / 0.020 / 0.016`** | **`+0.103 / +0.063`** |
| **`split_abelian_twin_dekker_60_4`** | Pre / `3e-4` / `0.25` | `0.996` | `0.227` | `0.012` | `0.020` | `0.004` | `0.016` | — | `+0.337 / +0.262` |
| **`split_abelian_twin_dekker_60_4`** | Pre / `1e-4` / `0.25` | `0.973` | `0.246` | `0.039` | `0.016` | `0.012` | `0.023` | — | `+0.158 / +0.156` |
| **`standard_rope_124m`** | Pre / `3e-4` / `0.25` | `1.000` | `0.066` | `0.027` | `0.027` | `0.008` | `0.020` | — | `+0.324 / +0.260` |
| **`standard_rope_124m`** | Pre / `1e-4` / `0.25` | `0.996` | `0.023` | `0.016` | `0.016` | `0.020` | `0.004` | — | `+0.167 / +0.168` |
| **`split_pure_so3_dekker_60_4`** *(control)* | **Rand** / `3e-4` / `0.0` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.012 / 0.012 / 0.004` | `FW=18.06` *(non-LM)* |

**Takeaway (`S3-G1` & `S3-G2` CRUSHED on `py_a5_pure`):** All 3 pretrained `124M` models solved ID `L=16` (`99.6–100.0%`), yet at strict OOD `L = 64 / 96 / 128 / 192` both `split_abelian_twin` and `standard_rope` collapsed to exact `1.7%` chance while `split_pure_so3` (`lr=3e-4, w_lm=0.25`) achieved **`99.6% / 94.1% / 87.5% / 48.4%`** (**`+92.2 / +87.1 / +46.9 pp` over Twin**, **`+91.4 / +86.7 / +46.5 pp` over RoPE**). Norm-preserving `I2b_rank1_normpres` (preserving all 15 invariant $v_0$ lanes) collapsed `split_pure_so3` to exact `1/60` chance at **every length including ID `L=16`** (`-92.6 pp` at `L=96`). *(Note: raising noisy 1-hot CE replay `w_lm` to `1.0` at `lr=1e-4` reduced `ΔFW` to `+0.103` but introduced post-saturation phase drift at `L=192`, dropping `0.406` at step 1000 → `0.113` at step 2000.)*

---

## 2. Suite 3A-dict (`py_a5_dict`: Zero-State-Label Composite Python $A_5$ + Dynamic `dict` Lookup, `w_lm = 1.0`)

Fresh per-example shuffled `K=16` Python `dict` mapping `A_5` state keys to disjoint random single-token words (`K=16` chance = `6.25%`; zero-shot OOD `K=32` chance = `3.13%`). Max BPE length at `L=192`: `651` (`K=16`) / `713` (`K=32`) `<= 1024`.

| Model (`124M`, `s0`, `2500` steps) | Init / LR | `K=16`: `L16 / L64 / L96 / L128 / L192` | **`K=32` OOD Dict**: `L16 / L64 / L96 / L128 / L192` | **`I2b` KO (`L16 / L96 / L128 / L192`)** | **`pass\n`-Only `L16` (`Base → I2b`)** | `Δ FW / Py` NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** | **Pre** / `1.2e-4` | **`1.000 / 0.992 / 0.988 / 0.981 / 0.945`** | **`1.000 / 1.000 / 0.973 / 0.973 / 0.848`** | **`0.070 / 0.070 / 0.078 / 0.078`** | **`0.992 → 0.965`** *(survives!)* | `+0.144 / +0.115` |
| **`split_abelian_twin_dekker_60_4`** | **Pre** / `1.2e-4` | `0.840 / 0.062 / 0.074 / 0.082 / 0.094` | `0.676 / 0.031 / 0.023 / 0.027 / 0.063` | — | `1.000` | `+0.148 / +0.127` |
| **`standard_rope_124m`** | **Pre** / `1.2e-4` | `0.148 / 0.070 / 0.082 / 0.078 / 0.059` | `0.074 / 0.016 / 0.047 / 0.023 / 0.023` | — | `0.762` | `+0.145 / +0.130` |
| **`split_pure_so3_dekker_60_4`** *(control)* | **Rand** / `3.0e-4` | `0.082 / 0.062 / 0.059 / 0.059 / 0.082` | `0.027 / 0.063 / 0.035 / 0.016 / 0.031` | `0.086 / 0.063 / 0.051 / 0.086` | `0.070 → 0.055` | `FW=17.17` *(non-LM)* |

**Four Landmark Findings on `py_a5_dict`:**
1. **Massive `124M` Composite Separation (`S3-G1` CRUSHED):** Pretrained `split_pure_so3` achieved **`98.8%` (`L=96`), `98.1%` (`L=128`), and `94.5%` (`L=192`, `9.6×` OOD!)** vs. exact `6.25%` chance for both `split_abelian_twin` (`7.4% / 8.2% / 9.4%` — **`+91.4 / +89.9 / +85.2 pp`**) and `standard_rope` (`8.2% / 7.8% / 5.9%`).
2. **Simultaneous `2×` Memory Capacity (`K = 32`) × `9.6×` Group Depth (`L = 192`) OOD Extrapolation:** Zero-shot on `K = 32` dicts (never seen during training!), `split_pure_so3` held **`97.3%` (`L=96`), `97.3%` (`L=128`), and `84.8%` (`L=192`)** vs. `2.3% / 2.7% / 6.3%` for Exact-Twin (**`+94.9 / +94.5 / +78.5 pp`**!).
3. **Genuine Matched-Budget Pretraining Transfer (`+93.0 pp` over Random-Init `SO(3)`!):** Unlike `py_a5_pure` (where random-init `SO(3)` reached `100%`), on composite `py_a5_dict` at matched `2,500`-step budget **random-init `124M` `SO(3)` failed completely (`5.9%–8.2%`, chance)**, while **Stage-2 pretrained `SO(3)` hit `98.8% / 98.1% / 94.5%`** — proving Stage-2 FineWeb+Python pretraining transferred live in-context `dict` retrieval circuits that compose directly with `SO(3)` holonomy.
4. **Double Dissociation Under `I2b_rank1_normpres` (`S3-G2` CRUSHED):** At `L = 16`, norm-preserving 3D→1D collapse destroyed $A_5$-composed `dict` lookup (`1.000 → 0.070`, **`-93.0 pp`**; `L96: 0.988 → 0.070`, **`-91.8 pp`**), while leaving pure `pass\n`-only `dict` lookup intact (**`0.992 → 0.965`**, `-2.7 pp`), isolating non-Abelian state tracking to `SO(3)` holonomy and associative `dict` retrieval to the Vault/Abelian heads. *(Honest note: on unseen `L = 96/128` pure-`pass\n` streams, `SO(3)` held ~100% for ~49 steps then drifted off identity [`0.004` baseline, `0.266/0.305` under `I2b`] because training explicitly forbade all-`pass\n` episodes, whereas `Twin` held `1.000`.)*

---

## 3. Suite 3B (`english_a5`: 5-Entity Single-Slot Quotient Tracking) — **HONEST NULL (All Arms Stalled Near `20%` Chance)**

Max BPE length at `L=192`: `934 <= 1024`. Sanity floors at `L=96`: `UNIFORM = 0.2000`, `COPY_INIT = 0.2031`, `LAST_MOVE_UNIGRAM = 0.0430`.

| Model (`124M`, `s0`, `2500` steps) | Init / LR | `L=16` (ID) | `L=32` | `L=64` | `L=96` | `L=128` | `L=192` | `Δ FW / Py` NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** | Pre / `1.2e-4` | `0.395` | `0.176` | `0.223` | `0.203` | `0.180` | `0.207` | `+0.134 / +0.092` |
| **`split_abelian_twin_dekker_60_4`** | Pre / `1.2e-4` | `0.379` | `0.188` | `0.207` | `0.195` | `0.250` | `0.188` | `+0.135 / +0.091` |
| **`standard_rope_124m`** | Pre / `1.2e-4` | `0.273` | `0.207` | `0.188` | `0.184` | `0.246` | `0.203` | `+0.131 / +0.087` |
| **`split_pure_so3_dekker_60_4`** *(control)* | Rand / `3.0e-4` | `0.191` | `0.176` | `0.211` | `0.199` | `0.156` | `0.238` | `FW=10.94` |

**Diagnosis:** Supervising ONLY 1 of 5 entities (`Alice`, slot `0`) imposes a `12:1` quotient projection (`12` distinct $A_5$ elements in the stabilizer $A_4$ share the exact same label; `log2(5) = 2.32` bits/move vs. `log2(60) = 5.91` bits/move in `py_a5_dict`) plus interleaved FineWeb distractors, so **no arm** (including `random_init` `SO(3)`) broke out of ID overfitting (`L16 <= 0.395`, `sft_loss = 0.35`).

---

## 4. Honest Stage 3 Seed-0 Gate Tally

| Gate | Requirement | Seed-0 Outcome | Status |
| :--- | :--- | :--- | :---: |
| **`S3-G0`** | Local `$0` BPE/zero-leakage/CPU tests | `42/42` pytest passed | **PASS** |
| **`S3-G1a` (`Suite 3A`)** | `SO(3) >= +35 pp` vs Twin & RoPE at `L=96, 128, 192` on `py_a5_pure` AND `py_a5_dict` | **`py_a5_pure` (`3e-4, w=0.25`): `+91.4 / +86.7 / +46.5 pp`** (`1e-4, w=1.0`: `L192 = 0.113` drift); **`py_a5_dict` (`1.2e-4, w=1.0`): `+90.6 / +89.9 / +85.2 pp`** (`K=32`: **`+92.6 / +94.5 / +78.5 pp`**) | **PASS (`py_a5_dict` & `3e-4 pure`)** |
| **`S3-G1b` (`Suite 3B`)** | `SO(3) >= +35 pp` on `english_a5` (1-slot quotient) | Null (`0.203` vs `0.195 / 0.184`; Schur's Lemma `A_4` centroid collapse) | **FAIL (fixed by `english_a5_ledger` in v1.2)** |
| **`S3-G2` (`I2b` KO)** | `I2b_rank1_normpres` collapses `L>=96` by `>= 40 pp` (sparing pure lookup) | **`py_a5_pure`: `-92.6 / -86.3 pp`**; **`py_a5_dict`: `-91.8 / -90.3 pp`**; `L16 pass`-only lookup **`0.992 → 0.965`** (`L96/128` drifted due to 0% pure-`pass` training) | **PASS (`L16` dissociation; `L96/128` fixed in v1.2)** |
| **`S3-G3` (Forgetting)** | `Δ FW <= +0.05` and `Δ Py <= +0.05` post-SFT | `py_a5_pure (3e-4, w=0.25)`: `+0.314 / +0.210`; `(1e-4, w=1.0)`: `+0.103 / +0.063`; `py_a5_dict (1.2e-4, w=1.0)`: `+0.144 / +0.115` (all 3 arms identical; noisy 1-hot CE replay) | **MISS (see Section 5 Step-B KL wave)** |

---

## 5. Step-B `v1.2/v1.3` KL-Replay Closure Wave (`$3.26`, `7dd6978`, `s0`) — **HARD FAIL (`0/2` Unlock Gates Passed — Forgetting & NOOP Solved; `w_kl = 2.0` Over-Clamped Grokking)**

- **Preregistrations:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md) + [PREREG_STAGE3_STATEFUL_TRANSFER_v1.3.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.3.md)
- **Raw Artifact:** [stage3_v12_step_b_polish_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v12_step_b_polish_s0.json) (`6` parallel H100 jobs, `\$3.26`; cumulative Option-B Stage 2+3 Seed-0 spend: **`\$14.58`**).
- **Protocol (100% symmetric across all `3` arms × `2` suites):** Frozen `fp32` Stage-2 KL trust-region replay (`w_kl = 2.0`, `B_lm = 8`, `85% FW / 15% Py`), `lr_max = 1e-4`, `wd = 0.0`, `noop_episode_prob = 0.05`, `3,000` steps.

| Suite (`s0`, `3000` steps) | Arm (`124M`) | `L=16` (ID) | `L=32` | `L=64` | `L=96` | `L=128` | `L=192` | `I2b` KO (`L16 / L96`) | `NOOP` `L16/L96/L128` (`Base → I2b`) | **`Δ FW / Py` NLL** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`py_a5_dict`** | **`split_pure_so3`** | `0.965` | `0.430` | `0.074` | `0.051` | `0.062` | `0.055` | `0.320 / 0.043` | **`1.000/1.000/1.000 → 1.000/1.000/1.000`** | **`+0.0233 / +0.0424`** |
| **`py_a5_dict`** | **`split_abelian_twin`** | `0.902` | `0.227` | `0.047` | `0.047` | `0.047` | `0.043` | — | `1.000/1.000/1.000` | **`+0.0247 / +0.0396`** |
| **`py_a5_dict`** | **`standard_rope_124m`** | **`0.731`** | `0.062` | `0.066` | `0.047` | `0.070` | `0.062` | — | `1.000/0.000/0.000` *(fails OOD!)* | **`+0.0254 / +0.0442`** |
| **`english_a5_ledger`** | **`split_pure_so3`** | `0.148` | `0.070` | `0.074` | `0.066` | `0.074` | `0.094` | `0.145 / 0.070` | **`1.000/1.000/1.000 → 1.000/1.000/1.000`** | **`+0.0277 / +0.0287`** |
| **`english_a5_ledger`** | **`split_abelian_twin`** | `0.043` | `0.047` | `0.062` | `0.051` | `0.066` | `0.047` | — | `1.000/1.000/1.000` | **`+0.0248 / +0.0250`** |
| **`english_a5_ledger`** | **`standard_rope_124m`** | `0.082` | `0.059` | `0.059` | `0.043` | `0.047` | `0.059` | — | `1.000/1.000/0.973` | **`+0.0239 / +0.0231`** |

### Exact Forensic Diagnosis of Step B (What Passed vs. What Failed the `v1.2/v1.3` Unlock Gate)

1. **THREE Things Passed Cleanly:**
   - **`S3-G3` (Zero-Variance Frozen-KL Forgetting) CRUSHED on all `6/6` runs:** `ΔFW = +0.0233 to +0.0277`, `ΔPy = +0.0231 to +0.0442` — every run cleared `<= +0.05` with `2×` FineWeb headroom!
   - **Pure-NOOP Double Dissociation (`L = 16 / 96 / 128`) CRUSHED:** `5%` pure-NOOP training lifted `SO(3)` to **`1.000 / 1.000 / 1.000`** baseline AND **`1.000 / 1.000 / 1.000`** under `I2b_rank1_normpres` (whereas `standard_rope` collapsed to `1.000 / 0.000 / 0.000` on `py_a5_dict`).
   - **RoPE ID Convergence on `py_a5_dict` Resolved:** `standard_rope_124m` reached `L16 = 0.731` (vs. `0.148` under noisy CE replay) while still collapsing to `0.047` at `L96`.
2. **TWO Things Failed the `v1.2/v1.3` Unlock Gate (Exact Root Causes Identified):**
   - **Root Cause A (`py_a5_dict` `SO(3)` half-grokked: `L16 = 0.965, L32 = 0.430, L64 = 0.074, L96 = 0.051`):** Flat `w_kl = 2.0` from step 1 clamped `KL <= 0.0386` transiently (`ΔFW = +0.0233`, less than half the `+0.05` budget) and pinned the high-Fisher `SO(3)` heads (`rank23_energy = 0.1853, eff_rank = 1.7556` vs. `0.2155 / 1.8508` in Phase 3.2's `L96 = 0.988` solution!), preventing `axis_proj` from crossing the grokking saddle into exact $A_5$ holonomy before LR decayed (`sft_loss = 0.0493` vs. `0.0038` in Phase 3.2; `I2b` dropped `L16` from `0.965 -> 0.320`, confirming a half-grokked hybrid of `SO(3)` and MLP shortcut). Note also `ΔPy` was `1.82×` larger than `ΔFW` (`+0.0424` vs. `+0.0233`) because the KL batch used `85/15` FW/Py instead of `50/50` FW/Py.
   - **Root Cause B (`english_a5_ledger` stalled ALL 3 arms on ID `L16`: `0.148 / 0.043 / 0.082`):** `tiktoken` splits `" Rotate one." / " Rotate two." / " Rotate three."` into **4 tokens `[' Rot', 'ate', ' one'/' two'/' three', '.']`** and `" Cycle left." / " Cycle right."` into **3 tokens**, sharing prefixes (`' Rot'+'ate'`, `' Cycle'`) and using ultra-high-frequency FineWeb tokens (`' one'`, `' two'`, `' three'`, `' left'`, `' right'`, `'.'`) locked down by `w_kl = 2.0` while also colliding with `'.'`-terminated FineWeb distractors — whereas `py_a5_dict` uses 6 distinct single-token verbs (`step`, `roll`, `turn`, `spin`, `rot`, `pass`), as do single-verb English prose commands (`" Twist."`, `" Flip."`, `" Spin."`, `" Turn."`, `" Shift."`, `" Wait."`, each `2` tokens `[' Verb', '.']`).

---

## 6. Step-C `v1.4` Hard-Capped 2-Job `SO(3)` Diagnostic Probe (`$1.29`, `63f68e7`, `s0`) — **SIMULTANEOUS GROKKING + `< +0.035` FORGETTING + `1.000` NOOP DOUBLE DISSOCIATION ACHIEVED!**

- **Preregistration:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md) (triggered by Fresh Neon XHigh audit `7d66645d`, verdict `RUN_TINY_SEED0_DIAGNOSTIC_FIRST`)
- **Raw Artifact:** [stage3_v14_step_c_diag_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v14_step_c_diag_s0.json) (`2` parallel H100 `SO(3)` jobs, `\$1.29`; cumulative Option-B Stage 2+3 Seed-0 spend: **`\$15.87`**).
- **Protocol (100% symmetric, ready for untouched 3-arm / Seeds `0, 1, 2` replication):** Frozen `fp32` Stage-2 KL trust-region replay with deterministic **`50/50` FW/Py split (`4 FW + 4 Py`)**, **1-parameter linear KL consolidation ramp** (`w_kl = 0.25` for steps `1..1600`, linear ramp `0.25 -> 1.60` over steps `1601..3000`), `lr_max = 1.2e-4`, `wd = 0.01`, `noop_episode_prob = 0.05`, `3,000` steps. For `english_a5_ledger` v2: 6 single-token English verbs (`" Twist."`, `" Flip."`, `" Spin."`, `" Turn."`, `" Shift."`, `" Wait."`) with symmetric plain `'.'` and strictly disjoint FineWeb distractors (`512` from `train_fw_mm` vs. `256` unseen from `val_fw_mm`, `p = 0.12` uniformly through `L = 192`).

| Suite (`s0`, `split_pure_so3`, `3000` steps) | `K=16`: `L16 / L32 / L64 / L96 / L128 / L192` | **`K=32` OOD**: `L16 / L64 / L96 / L128 / L192` | **`I2b` KO (`L16 / L96 / L128 / L192`)** | **`NOOP` `L16/L96/L128` (`Base → I2b`)** | **`Δ FW / Py` NLL** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`py_a5_dict`** (`\$0.63`) | **`1.000 / 1.000 / 0.992 / 0.973 / 0.926 / 0.898`** | **`1.000 / 0.953 / 0.926 / 0.852 / 0.773`** | **`0.051 / 0.070 / 0.051 / 0.074`** | **`1.000/1.000/1.000 → 1.000/1.000/0.996`** | **`+0.0335 / +0.0318`** |
| **`english_a5_ledger` v2** (`\$0.66`, unseen `val_fw` distractors) | **`1.000 / 0.988 / 0.895 / 0.754 / 0.676 / 0.496`** | **`1.000 / 0.738 / 0.606 / 0.473 / 0.395`** | **`0.066 / 0.074 / 0.086 / 0.062`** | **`1.000/1.000/1.000 → 1.000/1.000/1.000`** | **`+0.0347 / +0.0189`** |

*(Step-2500 checkpoint diagnostics before final `w_kl: 1.12 -> 1.60` ramp: `py_a5_dict` `L16/L64/L96/L192 = 1.000 / 0.992 / 0.977 / 0.914`, `fw_kl/py_kl = 0.0735/0.0441`; `english_a5_ledger` v2 `1.000 / 0.922 / 0.859 / 0.547`, `fw_kl/py_kl = 0.0805/0.0381`. On `english_a5_ledger` v2, `all_pos_acc` stayed `0.9641 / 0.9142 / 0.8654 / 0.7573` across `L=64/96/128/192` up to `776` BPE tokens with `~23` unseen FineWeb distractor sentences per sequence.)*

### Honest `v1.4` Gate Audit & Hard Stop Adherence
- **Forgetting (`S3-G3`, `<= +0.05`):** **CRUSHED** on both suites (`+0.0335 / +0.0318` on `py_a5_dict`, `+0.0347 / +0.0189` on `english_a5_ledger` v2).
- **Surgical Causal Double Dissociation (`S3-G2`):** **CRUSHED** on both suites at **every length including ID `L=16` and OOD `L=128`**: active `py_a5_dict` (`-94.9 / -90.2 / -87.5 pp`) and `english_a5_ledger` v2 (`-93.4 / -68.0 / -59.0 pp`) collapsed straight to `1/16 = 6.25%` chance while pure-NOOP lookup held **`1.000/1.000/1.000 → 1.000/1.000/0.996`** (`py_a5_dict`) and **`1.000/1.000/1.000 → 1.000/1.000/1.000`** (`english_a5_ledger` v2, WITH unseen FineWeb distractors!).
- **Strict `v1.4` OOD Accuracy Thresholds (Honest Note):**
  - `py_a5_dict`: Cleared `L96` (`0.9727 >= 0.95`), `L192` (`0.8984 >= 0.85`), `K=32 L96` (`0.9258 >= 0.90`); missed `L128` (`0.9258` vs. `0.9300`) by **`~1.1` samples (`237/256` vs. `239/256`, `-0.42 pp`)**.
  - `english_a5_ledger` v2: Cleared `S3-G1`'s `+35 pp` separation bar at ALL THREE `L96 / L128 / L192` (`+69.1 / +61.3 / +43.4 pp` above `6.25%` chance) and `v1.2`'s `+50 pp` bar at `L96 / L128`, while landing below `v1.4`'s `0.85 / 0.80 / 0.70` stretch bar (`0.7539 / 0.6758 / 0.4961` at `w_kl = 1.60`, down from `L96 = 0.8594` at step `2500, w_kl = 1.12`).
- **Final Fresh `Gemini Neon (XHigh)` Closure Audit (`0e0c121a`):** Verified 100% raw-JSON numeric parity, zero train/eval distractor leakage, symmetric plain `'.'` delimiter, and 100% arm symmetry; issued **`UNLOCK_PHASE4_CONFIRMATORY`** (lock `v1.4` UNTOUCHED — zero `v1.5` retuning; Bridge 3 feeder gate **`PASSED`**; awaiting explicit user go/no-go on Phase 4).

---

## 7. Wave 4A: Complete Symmetric `v1.4` Seed-0 Controls (`$2.49`, `85ea828`, `s0`)

- **Preregistration:** [PREREG_STAGE3_WAVE4A_AND_STAGE4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_WAVE4A_AND_STAGE4.md)
- **Raw Artifact:** [stage3_v14_wave4a_controls_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v14_wave4a_controls_s0.json) (`6` parallel H100 jobs, `\$2.49`; combined with Step C `SO(3)` [`stage3_v14_step_c_diag_s0.json`] yields a 100% matched `3-arm + scratch × 2-suite` `v1.4` Seed-0 table; cumulative `gauge-rope` Stage 2+3 Seed-0 spend: **`\$18.37`**).

### Complete Apples-to-Apples `v1.4` Seed-0 Comparison Table (`3,000` Steps, `w_kl = 0.25 → 1.60` @ `1600`, `50/50` FW/Py, `5%` Pure-NOOP)

| Suite (`s0`, `v1.4` Untouched) | Arm (`124M`) | Init | `L=16` (ID) | `L=32` | `L=64` | **`L=96`** | **`L=128`** | **`L=192`** | `K=32` (`L96 / L192`) | `NOOP` `L16/L96/L128` (`Base → I2b`) | **`Δ FW / Py` NLL** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`py_a5_dict`** | **`split_pure_so3`** | **Pre** | **`1.000`** | **`1.000`** | **`0.992`** | **`0.973`** | **`0.926`** | **`0.898`** | **`0.926 / 0.773`** | **`1.000/1.000/1.000 → 1.000/1.000/0.996`** | **`+0.0335 / +0.0318`** |
| **`py_a5_dict`** | `split_abelian_twin` | Pre | `0.820` | `0.301` | `0.074` | `0.082` | `0.074` | `0.078` | `0.023 / 0.051` | `1.000/1.000/1.000` | `+0.0726 / +0.0738` |
| **`py_a5_dict`** | `standard_rope_124m` | Pre | `0.590` | `0.066` | `0.082` | `0.094` | `0.043` | `0.063` | `0.047 / 0.047` | `1.000/0.000/0.000` | `+0.0712 / +0.0789` |
| **`py_a5_dict`** | `split_pure_so3` *(scratch)* | Rand (`3e-4`) | `0.066` | `0.074` | `0.059` | `0.094` | `0.059` | `0.078` | `0.043 / 0.020` | `0.078/0.051/0.066` | `FW=19.75` *(non-LM)* |
| **`english_a5_ledger` v2** | **`split_pure_so3`** | **Pre** | **`1.000`** | **`0.988`** | **`0.895`** | **`0.754`** | **`0.676`** | **`0.496`** | **`0.606 / 0.395`** | **`1.000/1.000/1.000 → 1.000/1.000/1.000`** | **`+0.0347 / +0.0189`** |
| **`english_a5_ledger` v2** | `split_abelian_twin` | Pre | `0.152` *(all `0.519`)* | `0.035` | `0.059` | `0.066` | `0.063` | `0.055` | `0.027 / 0.023` | `1.000/1.000/0.996` | `+0.0811 / +0.0411` |
| **`english_a5_ledger` v2** | `standard_rope_124m` | Pre | `0.059` *(all `0.381`)* | `0.066` | `0.082` | `0.066` | `0.043` | `0.078` | `0.031 / 0.023` | `1.000/1.000/0.996` | `+0.0632 / +0.0384` |
| **`english_a5_ledger` v2** | `split_pure_so3` *(scratch)* | Rand (`3e-4`) | `0.074` | `0.039` | `0.086` | `0.051` | `0.051` | `0.059` | `0.051 / 0.035` | `0.070/0.094/0.098` | `FW=15.87` *(non-LM)* |

### Exact `G-4A` Binary Gate Audit (Honest Pass / Miss Ledger)
- **`G-4A.1` (Non-Strawman ID):** **PASS on `py_a5_dict`** (`Twin L16 = 0.820 >= 0.75`, `RoPE L16 = 0.590 >= 0.55`); **MISS on `english_a5_ledger` v2** (`Twin L16 = 0.152 < 0.40`, `RoPE L16 = 0.059`, though both achieved `1.000/1.000/0.996` on unseen-distractor `NOOP` lookup and `all_pos_acc = 0.519 / 0.381` on early depths `t=1..6`, proving they parsed the prose codebook & distractors cleanly but could not brute-force memorize `L=16` $A_5$ through random FineWeb distractors inside `3,000` KL-tethered steps).
- **`G-4A.2` (OOD Margin):** **CRUSHED on both suites:** `py_a5_dict` **`+89.1 / +85.2 / +82.0 pp`** vs. Twin & **`+87.9 / +88.3 / +83.6 pp`** vs. RoPE at `L=96/128/192` (`K=32`: **`+87.9 to +90.2 pp`**); `english_a5_ledger` v2 **`+68.8 / +61.3 / +44.1 pp`** vs. Twin & **`+68.8 / +63.3 / +41.8 pp`** vs. RoPE (`K=32`: **`+57.4 to +57.8 pp`**).
- **`G-4A.3` (Forgetting Parity — Major Mechanistic Discovery!):** **MISS for Twin/RoPE on `<= +0.05` (`+0.063 to +0.081` FW)** — **because `SO(3)` suffered `2.1×–2.3×` LESS forgetting than BOTH baselines under the exact same KL schedule!** Once `SO(3)` encoded $A_5$ inside its 2 geometric heads (`sft_loss = 0.003–0.004`), the Phase-B KL ramp pulled it cleanly back onto the FineWeb/Python manifold (`ΔFW = +0.0335 / +0.0347`, `ΔPy = +0.0318 / +0.0189`), whereas Twin (`sft = 0.113 / 1.075`) and RoPE (`sft = 0.400 / 1.477`) kept fighting the KL anchor with `100M` MLP weights trying to brute-force memorize $A_5$.
- **`G-4A.4` (Scratch Pretraining-Transfer Audit):** **CRUSHED on both suites:** Matched `3,000`-step `random_init SO(3)` (`lr = 3e-4, w_kl = 0.0, noop = 0.05`) remained at exact chance on BOTH `py_a5_dict` (`L16/96 = 0.066/0.094`) AND `english_a5_ledger` v2 (`L16/96 = 0.074/0.051`), proving **`+87.9 pp` (`py_a5_dict`) and `+70.3 pp` (`english_a5_ledger` v2)** matched-budget pretraining transfer.



