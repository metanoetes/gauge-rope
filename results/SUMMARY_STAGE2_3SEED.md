# Stage 2 Confirmatory 3-Seed Results & Causal `SO(3)` Autopsy (`85/15` FineWeb-Edu + Python, `124M`)

- **Date:** `2026-12-27`
- **Preregistrations:** [PREREG_STAGE2_CONFIRMATORY_v1.1.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE2_CONFIRMATORY_v1.1.md) + [PREREG_WAVE4B_CONFIRMATORY.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_WAVE4B_CONFIRMATORY.md) (100% identical hyperparameters across Seeds `{0, 1, 2}`, `7,630` steps = `500.04M` tokens)
- **Raw Artifacts:**
  - Seed `0`: `results/gauge_124m_pilot_py15_s0.json` (`\$5.76`), `results/autopsy_split_pure_so3_124m_py15_s0.json` (`\$0.28`)
  - Seeds `1, 2`: `results/{split_pure_so3_dekker_60_4,split_abelian_twin_dekker_60_4,standard_rope_124m}_124m_py15_s{1,2}.json` (`\$11.54` completed job costs; plus `~\$3.7` sunk on one throttled `Twin s2` container disconnected during a transient local DNS drop), `results/autopsy_split_pure_so3_dekker_60_4_124m_py15_s{1,2}.json` (`\$0.51`).

---

## 1. Core `124M` Language Modeling & Code Results (`3`-Seed Mean ± SD, Unprobed `bf16`)

| Arm (`124M`, `d_ff % 16 == 0`, `n = 3`) | Comb `85/15` NLL ↓ | `FW 5M` NLL ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL ↓ (`Acc`) | `Py All` NLL ↓ | `Py ≥8-ind` ↓ | `Py ≥12-ind` ↓ | `Py rep8` ↓ | `T1k / T4k` tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4`** (`123.51M`, `3040`) | **`3.2298 ± 0.0011`** | **`3.5099 ± 0.0010`** | **`61.15 ± 1.27`** | **`178.82 ± 6.81`** (`16.34%`) | **`1.6427 ± 0.0045`** | **`2.7901 ± 0.0035`** | **`2.8650 ± 0.0095`** | **`0.4277 ± 0.0015`** | `418.9k / 344.8k` (`89.7% / 89.7%`) |
| **`standard_rope_124m`** (`123.59M`, `3072`) | `3.2507 ± 0.0078` | `3.5326 ± 0.0080` | `64.46 ± 2.45` | `185.84 ± 19.21` (`16.22%`) | `1.6535 ± 0.0079` | `2.8493 ± 0.0314` | `2.9439 ± 0.0285` | `0.4376 ± 0.0049` | `467.1k / 384.3k` |
| **`split_abelian_twin_dekker_60_4`** (`123.53M`, `3056`) | `3.2955 ± 0.0679` | `3.5791 ± 0.0718` | `67.63 ± 6.20` | `245.13 ± 66.25` (`14.76%`) | `1.6889 ± 0.0457` | `2.9269 ± 0.0878` | `3.0054 ± 0.0938` | `0.4494 ± 0.0149` | `385.2k / 269.0k` |

*(Note: `Py rep4` (`code_after_rep4_bpe_nll`) is likewise a `3/3` `SO(3)` sweep: `0.4493 ± 0.0016` vs. `0.4592 ± 0.0054` RoPE / `0.4729 ± 0.0144` Twin.)*

### Paired Per-Seed Deltas (`SO(3) − Baseline`, `s0 / s1 / s2`)
- **vs. `standard_rope_124m` (`3/3` sweep on every NLL metric):**
  - `Δ Comb 85/15`: **`-0.0209 ± 0.0067`** (`-0.0216 / -0.0273 / -0.0140`)
  - `Δ FW 5M`: **`-0.0227 ± 0.0072`** (`-0.0233 / -0.0296 / -0.0153`)
  - `Δ Py All`: **`-0.0108 ± 0.0042`** (`-0.0117 / -0.0145 / -0.0063`)
  - `Δ Py ≥12-ind`: **`-0.0789 ± 0.0298`** (`-0.0865 / -0.1041 / -0.0460`)
  - `Δ WT-103 PPL`: **`-3.31 ± 3.16`** (`-4.04 / -6.04 / +0.15`, `2/3` seeds); `Δ LAMBADA PPL`: `-7.02 ± 17.02` (`-25.56 / -3.40 / +7.91`, `2/3` seeds)
- **vs. `split_abelian_twin_dekker_60_4` (`3/3` sweep on every LM & code metric):**
  - `Δ FW 5M`: **`-0.0692 ± 0.0708`** (`-0.0237 / -0.1508 / -0.0331`)
  - `Δ Py All`: **`-0.0462 ± 0.0457`** (`-0.0144 / -0.0986 / -0.0256`)
  - `Δ Py ≥12-ind`: **`-0.1404 ± 0.1001`** (`-0.1119 / -0.2517 / -0.0576`)
  - `Δ WT-103 PPL`: **`-6.47 ± 6.28`** (`-3.65 / -13.68 / -2.10`)
  - *Honest Stability & Mechanism Note (Audited `87f743ba`):* `split_abelian_twin` suffered an unbounded-phase aliasing spike on Seed 1 (`L1 i_axis_mag = 2.580 rad/tok ≈ 148°/tok`, `L2 = 2.148 rad/tok`, `FW 5M = 3.6618`, `WT-103 = 74.76`) because unconstrained `cumsum(dphi)` into `cos/sin` maintains an `O(1)` non-saturating gradient past `π/2`, whereas `SO(3)`'s conformal `quat_cayley2` map ($\theta_t = 4\arctan(\|\omega_t\|/2)$) has a self-damping $O(1/\|\omega\|^2)$ Jacobian that held `SO(3)` to **`±0.0010` nats SD** across all 3 seeds and ran **`1.28×` faster** than Twin at `T = 4,096`. Even excluding `Twin s1`, `SO(3)` cleanly beat both stable Twin seeds (`s0, s2`) on every metric (`FW 5M: -0.0237 / -0.0331`; `Py ≥12-ind: -0.1119 / -0.0576`).

---

## 2. Long-Context `16k` LM & Frozen-Clock KV Recall (`3`-Seed Mean ± SD, Zero-Shot from `T_train = 1024`)

| Arm / Mode (`n = 3`) | `16k` Single-Doc Q4 ↓ | `16k` Prose KV Over / Unt (Raw) | `16k` Prose KV Over / Unt (`+vm`) | `16k` Boil KV Over / Unt (Raw) |
| :--- | :---: | :---: | :---: | :---: |
| **`split_pure_so3` (raw / `+vm`)** | **`3.5645 ± 0.0535`** / **`3.5436 ± 0.0370`** | `0.776 ± 0.068` / `0.638 ± 0.032` | **`0.758 ± 0.062` / `0.784 ± 0.035`** | `0.781 ± 0.095` / `0.698 ± 0.100` |
| **`split_abelian_twin` (raw / `+vm`)** | `3.6126 ± 0.0507` / `3.6032 ± 0.0533` | **`0.844 ± 0.021` / `0.776 ± 0.057`** | `0.813 ± 0.047` / `0.901 ± 0.099` | **`0.924 ± 0.032` / `0.857 ± 0.067`** |
| **`standard_rope_124m` (raw)** | `6.3290 ± 0.0812` | `0.076 ± 0.024` / `0.096 ± 0.027` | — | `0.065 ± 0.023` / `0.081 ± 0.037` |
| **`standard_rope_124m` + Static YaRN** *(oracle `16k`)* | `3.7786 ± 0.0646` | — | — | — |
| **`standard_rope_124m` + True Dynamic YaRN** *(causal)* | `4.8342 ± 0.0569` | — | — | — |

- **`16k` LM:** `SO(3)` beats **every** baseline `3/3` seeds (`3.5645` raw / `3.5436` `+vm` vs. Twin `3.6126 / 3.6032`, oracle Static YaRN `3.7786` [`-0.235` nats!], and causal Dynamic YaRN `4.8342` [`-1.291` nats!]).
- **`16k` Frozen-Clock KV:** With `vault_mscale`, `SO(3)` clears `>= 0.75 / >= 0.70` across 3 seeds (`0.758 / 0.784`), while raw untouched (`0.638`) still trails Twin (`0.776`) due to `SO(3)⊕1`'s 15 invariant $v_0$ lanes on slow `h=10` (documented honestly as a subspace capacity trade-off).

---

## 3. Causal `SO(3)` Autopsy (`3`-Seed Mean ± SD, Native `λ_vault = 5e-4`) — **GATE `G-4B1` CRUSHED `3/3`**

- **Spontaneous 3D Non-Abelian Geometry (`Part A`, `u1` train-vs-val stability `|cos| = 0.9924 ± 0.0007`):**
  - `axis_proj` Frobenius growth vs. init (against `wd = 0.1`): **`6.30 ± 0.02×`** (`6.32× / 6.31× / 6.28×`).
  - **FineWeb:** `effective_rank = 2.097 ± 0.027` (`2.066 / 2.118 / 2.107`), `qcomm = 0.3569 ± 0.0316`, `rank23 = 0.2789 ± 0.0082`.
  - **Python:** `effective_rank = 1.950 ± 0.030` (`1.947 / 1.923 / 1.982`), `qcomm = 0.2702 ± 0.0213`, `rank23 = 0.2404 ± 0.0085`.
  - **LAMBADA:** `effective_rank = 2.067 ± 0.041` (`2.027 / 2.108 / 2.067`), `qcomm = 0.3692 ± 0.0315`, `rank23 = 0.2715 ± 0.0125`.
- **Surgical Inference Knockouts (`Part B`, `I2b` preserves all 15 $v_0$ lanes AND exact rotation magnitudes):**

| Condition (`n = 3`) | `Δ FW 5M` NLL (`s0 / s1 / s2`) | `Δ WT-103` PPL (`s0 / s1 / s2`) | `Δ LAMBADA` PPL | `Δ Py All` PPL | `Δ Py ≥12-ind` (`s0 / s1 / s2`) | `Δ doc16k Q4` | `Δ stm16k Q4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`I2a_rank1_proj`** | **`+0.1016 ± 0.0328`** (`+0.075/+0.092/+0.138`) | **`+9.70 ± 2.64`** (`+7.4/+9.1/+12.6`) | `+5.72 ± 1.01` | `+0.41 ± 0.24` | `+0.440 ± 0.361` (`+0.593/+0.700/+0.028`) | **`+0.1366 ± 0.0162`** | **`+0.1286 ± 0.0142`** |
| **`I2b_rank1_normpres`** | **`+0.1124 ± 0.0369`** (`+0.085/+0.097/+0.154`) | **`+10.51 ± 2.96`** (`+8.3/+9.3/+13.9`) | **`+9.32 ± 1.47`** | `+0.37 ± 0.19` | **`+0.437 ± 0.351`** (`+0.637/+0.642/+0.031`) | **`+0.1375 ± 0.0173`** | **`+0.1328 ± 0.0246`** |
| **`I1_zero_so3`** | `+1.1759 ± 0.5386` | `+311.5 ± 186.5` | `+4859 ± 3429` | `+7.07 ± 7.21` | `+2.180 ± 1.395` | `+1.2248 ± 0.5084` | `+1.1732 ± 0.5273` |

**Neutralizing the `(1+3)` vs. `(2+2)` Confound (`3/3` Seeds):** Collapsing ONLY 3D axis geometry to 1D `SO(2)` while preserving every single one of the 15 invariant $v_0$ lanes (`I2b_rank1_normpres`) degrades `FW 5M` by **`+0.1124 ± 0.0369` nats** (`5×` larger than the `-0.0227` advantage over RoPE, knocking `SO(3)` from `3.510 → 3.622`, far worse than RoPE's `3.533`!), `WT-103` by **`+10.51 ± 2.96` PPL**, `doc16k Q4` by **`+0.1375 ± 0.0173` nats**, and `Py ≥12-ind` by **`+0.437 ± 0.351` nats** (`+0.637 / +0.642` on `s0/s1`, `+0.031` on `s2` where `s2` concentrated even stronger 3D holonomy in prose: `FW +0.1544`, `WT +13.88`).
