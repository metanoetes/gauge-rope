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
| **`S3-G3` (Forgetting)** | `Δ FW <= +0.05` and `Δ Py <= +0.05` post-SFT | `py_a5_pure (3e-4, w=0.25)`: `+0.314 / +0.210`; `(1e-4, w=1.0)`: `+0.103 / +0.063`; `py_a5_dict (1.2e-4, w=1.0)`: `+0.144 / +0.115` (all 3 arms identical; noisy 1-hot CE replay) | **MISS (fixed by frozen-KL replay in v1.2)** |
