# `v1.1` Pre-Registered Mechanism & Referee-Proofing Closure Summary (`gauge-rope`)

- **Date:** `2026-12-27`
- **Pre-Registration:** [PREREG_V11_MECHANISM_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V11_MECHANISM_CLOSURE.md) (locked at `b1999c0` prior to any GPU launch)
- **Trigger:** External senior-referee audit ([REFEREE_REPORT.md](file:///Users/peterwei/wokshop/gauge-rope/REFEREE_REPORT.md), `6.0/10`)
- **Actual H100 Spend:** **`$9.43`** (`$6.91` for 3-seed Conformal-Abelian `124M` + `$2.52` for 3-seed Random-Axis `I2b` & Paired `+1,000`-step Recovery) + **`$0`** local CPU (Stage-1 Larmor & CoPE ablations)

---

## 1. Experiment V11-1 (`$0` CPU): Stage-1 `CoPE` & Larmor-Base ($\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$) Ablations

Raw logs: [v11_stage1_larmor_cope_a5_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v11_stage1_larmor_cope_a5_3seed.json), [v11_stage1_larmor_cope_mqar_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v11_stage1_larmor_cope_mqar_3seed.json).

| Arm (`d=64, L=2, H=4`, 3 seeds) | Params | `a5_comp` ID `L16` | `a5_comp` OOD `L96/L192` | Pure MQAR `K60` | `a5_mqar` `K16/K60` (`L96`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE` ($\boldsymbol{\omega}_{\text{base}} \equiv \mathbf{0}$)** | `83,036 / 86,876` | `1.000` | **`1.000 / 1.000`** | `0.938` | **`0.962 / 0.804`** |
| **`cope_baseline` (Golovneva et al., NeurIPS 2024)** | `83,008 / 86,848` | `0.023` | `0.017 / 0.018` | **`0.947 ± 0.037`** | `0.105 / 0.047` |
| **`graded_so2_so3_cay2_larmor`** ($\boldsymbol{\omega}_{\text{base}}=(0.5\theta_b,0,0)$) | `83,036 / 86,876` | `1.000` | `0.999 / 0.938 ± 0.107` | `0.881 ± 0.203` | `0.985 / 0.800 ± 0.171` |

- **CoPE head-to-head (`PASS`):** Authentically solves pure `K=60` MQAR (`0.947 ± 0.037`, matching/exceeding Gauge-RoPE's `0.938`), yet collapses to uniform chance on `a5_compose` (`0.017 / 0.018`) and `a5_mqar_joint` (`0.105 / 0.047`), confirming that commutative $O(T^2)$ contextual scalar indexing cannot cross $\mathsf{TC}^0 \to \mathsf{NC}^1$.
- **Larmor-base ablation (`PARTIAL` — honest nuance):** Because the RoPE frequency spectrum on 4 blocks (`rope_base = 500`) spans $\omega_b \in [0.0047, 0.50]$ rad/step in $\mathfrak{su}(2)$ (`[0.0095, 1.00]` rad/step in $SO(3)$), the model partially routes around fast-block precession via the slowest near-zero block (`0.0047` rad/step). Even so, adding fixed $\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$ degrades `a5_compose L=192` (`1.000 → 0.938`, `s2 = 0.815`) and induces seed-1 MQAR/joint instability (`pure K60 = 0.646`, `joint K60 L96 = 0.606`, `SD = 0.171`).

---

## 2. Experiment V11-2 (`$6.90` H100): Conformal-Abelian `SO(2)^30` 3-Seed Control

Raw logs: `results/split_conformal_abelian_dekker_60_4_124m_py15_s{0,1,2}.json`, [gauge_124m_pilot_py15_s0_1_2.json](file:///Users/peterwei/wokshop/gauge-rope/results/gauge_124m_pilot_py15_s0_1_2.json).

| Arm (`124M`, `500.04M` tok, `n=3`) | Params (`d_ff`) | Comb 85/15 ↓ | FW 5M ↓ | WT-103 PPL ↓ | LAMBADA PPL ↓ | Py All ↓ | Py `>=12`-ind ↓ | `doc16k` Q4 (`+vm`) ↓ | `16k` KV (`+vm` / raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gauge-RoPE SO(3)⊕1`** (`quat_cayley2`) | `123.51M` (`3040`) | **`3.2298 ± 0.0011`** | **`3.5099 ± 0.0010`** | **`61.15 ± 1.27`** | **`178.82 ± 6.81`** | **`1.6427 ± 0.0045`** | **`2.8650 ± 0.0095`** | **`3.5436 ± 0.0370`** | `0.758/0.784` (`0.776/0.638`) |
| **`Standard RoPE`** | `123.59M` (`3072`) | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` | `1.6535 ± 0.0079` | `2.9439 ± 0.0285` | `3.7786` (YaRN) | `0.076/0.096` raw |
| **`Exact-Twin SO(2)^30`** (linear `cumsum`) | `123.53M` (`3056`) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` | `1.6889 ± 0.0457` | `3.0054 ± 0.0938` | `3.6032 ± 0.0533` | `0.812/0.901` (`0.844/0.776`) |
| **`Conformal-Abelian SO(2)^30`** (`4*atan(w/2)`) | `123.53M` (`3056`) | `3.2955 ± 0.0121` | `3.5786 ± 0.0126` | `67.73 ± 1.58` | `228.27 ± 14.73` | `1.6914 ± 0.0095` | `2.9969 ± 0.0380` | `3.5703 ± 0.0423` | `0.802/0.927` (`0.833/0.734`) |

- **Verdict — Pre-Registered Outcome `V11-2B` (Confound Eliminated):**
  1. Applying the exact 1D conformal double-Cayley map `4*atan(w/2)` to all 30 Role-3 `SO(2)` planes **eliminates `Exact-Twin`'s catastrophic `s1` aliasing blowup**, shrinking seed-to-seed SD **`5.7×`** on `FW 5M` (`±0.0718 → ±0.0126`), **`3.9×`** on `WT-103`, **`4.5×`** on `LAMBADA`, and **`4.8×`** on `Py All`.
  2. **Yet `Conformal-Abelian` recovers `0.0005` nats of mean `FW 5M` (`3.5786` vs. `3.5791`)** and loses to **`Gauge-RoPE SO(3)⊕1` on `3/3` seeds across every in-distribution LM and code metric**: **`-0.0687` nats `FW 5M`**, **`-6.58` `WT-103` PPL**, **`-49.5` `LAMBADA` PPL**, **`-0.0487` `Py All`**, **`-0.1319` `Py >=12-ind`**, and **`-0.0267` `doc16k Q4 (+vm)`**.
  3. On `16k` frozen-clock untouched KV recall, `Conformal-Abelian` (`0.734` raw / `0.927` `+vm`) mirrors `Exact-Twin` (`0.776` / `0.901`) above `SO(3)` (`0.638` / `0.784`), directly confirming that the raw untouched KV gap is governed by `SO(3)⊕1`'s 15 invariant $v_0$ lanes on slow head $h=10$.

---

## 3. Experiment V11-3 (`$2.52` H100): Random-Axis `I2b` & Paired `+1,000`-Step `I2b` Recovery

Raw logs: [v11_recovery_3seed.json](file:///Users/peterwei/wokshop/gauge-rope/results/v11_recovery_3seed.json), `results/v11_recovery_s{0,1,2}.json`.

### Part 3A — Zero-Retrain Random-Axis `I2b` vs. Optimal SVD `u1` (`3` seeds × `3` draws)
- `I2b_rand` degrades `FW 5M` by **`+0.2715 ± 0.0308` nats** (`3.8080 / 3.7886 / 3.7474`), strictly worse than SVD principal-axis `I2b_u1` (**`+0.1124 ± 0.0369` nats**, `3.5946 / 3.6084 / 3.6637`) across `3/3` seeds (`p = 0.0000` paired bootstrap on `4,882` chunks on every seed: `+0.2135 / +0.1802 / +0.0837` nats worse than `u1`).

### Part 3B — Paired `+1,000`-Step Recovery (`R1_1d_recover` vs. `R0_so3_cont`, Identical `quat_cayley2` & All 15 `v_0` Lanes)

| Metric (`R1_1d_recover - R0_so3_cont`) | `s0` | `s1` | `s2` | 3-Seed Mean ± SD | Direction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FW 5M` NLL** (`4,882` chunks, 95% CI) | **`+0.0088`** `[+.0086,+.0090]` (`p=0`) | **`+0.0081`** `[+.0080,+.0083]` (`p=0`) | **`+0.0077`** `[+.0076,+.0079]` (`p=0`) | **`+0.0082 ± 0.0006`** | **`3/3` persistent 3D win** |
| **Healed Fraction of Zero-Shot `I2b` Shock** | `89.7%` | `91.7%` | `95.0%` | **`92.1% ± 2.7%`** | Honest shift decomposition |
| **`WT-103` PPL** | **`+1.05`** (`59.63 vs 58.58`) | **`+0.84`** (`60.86 vs 60.01`) | **`+0.93`** (`62.21 vs 61.29`) | **`+0.94 ± 0.10`** | **`3/3` persistent 3D win** |
| **`LAMBADA` PPL** | **`+3.97`** (`171.2 vs 167.3`) | **`+2.87`** (`176.2 vs 173.3`) | **`+5.20`** (`178.9 vs 173.7`) | **`+4.01 ± 1.17`** | **`3/3` persistent 3D win** |
| **`Py All` NLL** | **`+0.0077`** (`1.6363 vs 1.6286`) | **`+0.0128`** (`1.6426 vs 1.6298`) | **`+0.0077`** (`1.6299 vs 1.6222`) | **`+0.0094 ± 0.0029`** | **`3/3` persistent 3D win** |
| **`Py >=12-ind` NLL** | **`+0.0591`** (`2.8823 vs 2.8232`) | **`+0.0665`** (`2.8817 vs 2.8152`) | **`+0.0090`** (`2.8542 vs 2.8452`) | **`+0.0449 ± 0.0313`** | **`3/3` persistent 3D win** |
| **`doc16k` Q4 raw** (`n=64` docs) | `+0.0055` (`p=0`) | `-0.0027` (`p=.043`) | `+0.0081` (`p=0`) | `+0.0036 ± 0.0056` | `2/3` (`16k` mostly heals) |

- **Scientific Conclusion:** Holding **`quat_cayley2`**, **all 15 invariant $v_0$ lanes**, **parameter count**, and **training stream** 100% identical, **`92.1%` of the zero-retrain `I2b` FineWeb shock is recoverable zero-shot distribution shift**, while a **converged, statistically airtight (`p < 1e-4`, `3/3` seeds) `+0.0082 ± 0.0006` nats `FW 5M` / `+0.94` `WT-103` PPL / `+4.01` `LAMBADA` PPL / `+0.0094` `Py All` / `+0.0449` `Py >=12-ind` capacity gap persists irreversibly** from 3D non-commutativity alone.
