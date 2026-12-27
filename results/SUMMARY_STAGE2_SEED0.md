# Stage 2 Seed-0 Confirmatory Results & Causal `SO(3)` Autopsy (`85/15` FineWeb-Edu + Python)

- **Date:** `2026-12-27`
- **Code Commit:** `b2770ab` (Phase 0 P0/P1/P2 fixes applied before any GPU run)
- **Preregistration:** [PREREG_STAGE2_CONFIRMATORY.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE2_CONFIRMATORY.md) + [PREREG_STAGE2_CONFIRMATORY_v1.1.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE2_CONFIRMATORY_v1.1.md) (Option B: Seed-0-First PoC staging)
- **Raw Artifacts:**
  - Gate `S2-G0`: [h100_triton_smoke_bench.json](file:///Users/peterwei/wokshop/gauge-rope/results/h100_triton_smoke_bench.json) (`\$0.41`)
  - Seed-0 Trio: [gauge_124m_pilot_py15_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/gauge_124m_pilot_py15_s0.json) (`\$5.77` total = `\$1.88` `SO(3)` + `\$2.30` `Exact-Twin` + `\$1.59` `RoPE`)
  - Seed-0 Autopsy: [autopsy_split_pure_so3_124m_py15_s0.json](file:///Users/peterwei/wokshop/gauge-rope/results/autopsy_split_pure_so3_124m_py15_s0.json) (`\$0.28`)
- **Cumulative Phase 1–2 H100 Spend:** **`\$6.46`** (all 3 Seed-0 checkpoints saved on Modal `/cache/gauge_checkpoints/*_py15_7630steps_s0.pt`).

---

## 1. Gate `S2-G0` (Pre-Flight Kernel, FP8 KV, and H100 Throughput) — **PASS**

- **Triton 15-block pure `SO(3)` + Vault Dekker (`NA_LANES = 16`, zero Role-3 `SO(2)` trig):**
  - QKV max rel err: `fwd_q = 1e-7`, `fwd_k = 0.0`, `fwd_v = 1e-7`, `bwd_qkv = 2e-7`, `bwd_gl = 2e-7`, `bwd_c = 1e-7`, `bwd_lam = 1e-7`.
  - Out max rel err: `fwd_y = 2e-7`, `bwd_x = 2e-7`, `bwd_gl = 3e-7`, `bwd_c = 1e-7` (all `> 30×` tighter than `< 1e-5` gate).
- **Hybrid `60 FP8 + 4 BF16` KV cache at `T = 16,384` (Layout C):**
  - `vault_dekker = 0.999802` (`max |z| = 23.17`), `abelian_so2 = 0.999631`, `pure_so3_heads = 0.999618`, **`all_heads = 0.999657`** (`>= 0.999` PASS).
- **Same-GPU H100 Compiled Throughput (`d_ff % 16 == 0` WGMMA-aligned):**
  - `standard_rope_ref` (`123.59M`, `d_ff = 3072`): `T1k = 470,348 tok/s`, `T4k = 381,950 tok/s`.
  - **`split_pure_so3_dekker_60_4`** (`123.51M`, `d_ff = 3040`, `-0.062%`): **`T1k = 421,246 tok/s` (`0.8956×` RoPE)**, **`T4k = 342,132 tok/s` (`0.8958×` RoPE — `+11.6 pp` over `>= 0.78×` gate)**, `CUDAGraph` `B=1 = 550.0` / `B=32 = 13,023.2 tok/s`.

---

## 2. Stage 2 Seed-0 `124M` Results (`85% FineWeb-Edu + 15% Python`, `500.17M` Tokens)

### A. Core Language Modeling, Code & Efficiency (Unprobed `bf16` Checkpoints)

| Arm (`seed = 0`, `7,630` steps) | Params (`d_ff`) | Comb `85/15` NLL ↓ | `FW 5M` NLL (PPL) ↓ | `WT-103` PPL ↓ | `LAMBADA` PPL (Acc) | `Py All` NLL (PPL) ↓ | `Py ≥8-ind` ↓ | `Py ≥12-ind` ↓ | `Py rep8` ↓ | Trained `bf16` KV Top-1 | `T1k` / `T4k` tok/s | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4` (Layout C)** | `123.51M` (`3040`) | **`3.2300`** | **`3.5093`** (`33.43`) | **`59.92`** | **`177.28`** (`16.13%`) | **`1.6470`** (`5.19`) | **`2.7924`** | **`2.8745`** | **`0.4280`** | **`1.0000`** | `416.3k` / `339.8k` (`88.0%`/`87.0%`) | `\$1.88` |
| **`split_abelian_twin_dekker_60_4`** | `123.53M` (`3056`) | `3.2523` | `3.5330` (`34.23`) | `63.57` | `196.34` (**`16.24%`**) | `1.6614` (`5.27`) | `2.8926` | `2.9864` | `0.4460` | `0.9766` | `386.1k` / `268.7k` | `\$2.30` |
| **`standard_rope_124m`** | `123.59M` (`3072`) | `3.2515` | `3.5326` (`34.21`) | `63.95` | `202.84` (`15.72%`) | `1.6587` (`5.25`) | `2.8761` | `2.9610` | `0.4400` | `0.9766` | `472.9k` / `390.7k` | `\$1.59` |

**Headline Separation (`S2-G1` — STRONG PASS on Seed 0):**
`split_pure_so3_dekker_60_4` beat **BOTH** `standard_rope_124m` AND its own `split_abelian_twin_dekker_60_4` control across **every single LM and code perplexity metric** (`-0.0237` nats `FW 5M`, `-3.65` `WT-103` PPL, `-19.06` `LAMBADA` PPL, `-0.0144` nats `Py All`, **`-0.1119` nats `Py >=12-indent`** vs. Exact-Twin Abelian; `-0.0233` nats `FW 5M`, `-4.03` `WT-103` PPL, `-25.56` `LAMBADA` PPL, `-0.0865` nats `Py >=12-indent` vs. RoPE). Notice that `split_abelian_twin` and `standard_rope` effectively tied on `85/15` LM (`3.2523` vs `3.2515`), whereas `split_pure_so3` pulled cleanly ahead by **`-0.022` nats**.

### B. Long-Context `16k` LM & Frozen-Clock Multi-Key KV Overwrite Recall (`S2-G2` — MIXED / HONEST)

| Arm / Mode (`16k` zero-shot from `T_train = 1024`) | `16k` Stream Q4 ↓ | `16k` Single-Doc `n=64` Q4 (All) ↓ | `1k` Prose Over / Unt | `4k` Prose Over / Unt | `8k` Prose Over / Unt | `16k` Prose Over / Unt (Stale) | `16k` Boil Over / Unt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`split_pure_so3_dekker_60_4` (raw)** | **`3.5534`** | `3.6225` (`3.5956`) | `0.992 / 0.992` | `0.648 / 0.945` | `0.742 / 0.867` | `0.719 / 0.609` (`0.250`) | `0.680 / 0.656` |
| **`split_pure_so3_dekker_60_4` (`vault_mscale`)** | — | **`3.5848`** (**`3.5709`**) | — | `0.633 / 0.953` | `0.703 / 0.859` | `0.711 / 0.781` (`0.273`) | `0.625 / 0.852` |
| **`split_pure_so3_dekker_60_4` (autopsy Part-C raw probe)** | — | — | — | — | — | `0.656 / 0.734` (`0.344`) | `0.797 / 0.828` |
| **`split_abelian_twin_dekker_60_4` (raw)** | `3.5770` | `3.6232` (`3.5990`) | `0.992 / 1.000` | `0.867 / 0.984` | `0.883 / 0.805` | **`0.836 / 0.711`** (`0.125`) | **`0.891 / 0.844`** |
| **`split_abelian_twin_dekker_60_4` (`vault_mscale`)** | — | `3.6195` (`3.5962`) | — | `0.852 / 0.984` | `0.867 / 0.852` | `0.812 / 0.789` (`0.156`) | `0.859 / 0.906` |
| **`standard_rope_124m` (raw)** | `6.5115` | `6.2497` (`5.7122`) | `0.930 / 0.977` | `0.148 / 0.320` | `0.078 / 0.109` | `0.055 / 0.070` (`0.344`) | `0.039 / 0.039` |
| **`standard_rope_124m` + True Dynamic YaRN** *(causal)* | `5.1851` | `4.8655` (`4.5288`) | — | `0.352 / 0.914` | `0.250 / 0.867` | `0.320 / 0.930` (`0.680`) | `0.320 / 0.945` |
| **`standard_rope_124m` + Static YaRN** *(knows `L=16k`)* | `3.6177` | `3.7280` (`3.7526`) | — | `0.859 / 0.961` | `0.961 / 0.930` | `0.938 / 0.961` (`0.062`) | `0.945 / 0.969` |

**Honest Assessment of `S2-G2`:**
- **PASS on `16k` LM:** Raw `n=64 16k Q4 = 3.6225 <= 3.65` (`3.5848` with `vault_mscale`, beating Static YaRN's `3.7280` by **`-0.143` nats** and True Dynamic YaRN's `4.8655` by **`-1.281` nats**!).
- **NARROW MISS on raw `16k` Frozen-Clock Prose KV (`0.719 / 0.609` raw; `0.656 / 0.734` in independent autopsy probe vs. prereg `>= 0.75 / >= 0.70`):** Whereas `split_abelian_twin` hit `0.836 / 0.711` raw (`0.812 / 0.789` vm), `split_pure_so3` showed higher stale-write drag at `4k–16k` (`stale = 0.250–0.344` vs `0.125` Twin; `vault_mscale` recovered `16k` untouched to `0.781` -> `0.711 / 0.781`, balanced `0.746`). Root mechanism candidate: `SO(3)⊕1`'s 15 invariant NoPE scalar coordinates ($v_0$) on slow head `h = 10` (`λ_10 ≈ 0.0006`) act as a near-zero-decay unrotated memory channel, increasing stale-write competition under the 400-step frozen-clock probe (while simultaneously helping LM/code generalization).

---

## 3. Causal `SO(3)` Autopsy on Stage 2 `split_pure_so3_dekker_60_4 s0` (`S2-G3` — **PASS**)

- **Learned Non-Abelian Parameter Growth Against `wd = 0.1`:**
  - `axis_proj` Frobenius norm grew **`6.32×` above init** across all 12 layers (`min = 6.09×, max = 6.55×`, `1.14 → 6.93–7.45`; threshold `>= 3.0×` **PASS**).
  - Slow head `h = 10` `λ_10` stayed cleanly anchored at **`0.00052–0.00071`** (well below `0.002` cap); fast head `h = 11` learned `0.010–0.050`.
  - Mid-network layers `L6–L9` naturally slowed to `28°–47°/token` (`effective_rank = 2.12–2.21`), while `L0–L1` (`102°–140°`) and `L10–L11` (`157°`) executed high-angle non-Abelian transport (`qcomm = 0.46–0.80`).
- **Global Geometry (`Part A`, `u1` train-vs-val stability `|cos| = 0.9931`):**
  - **FineWeb:** `effective_rank = 2.066` (`>= 1.85` PASS), `qcomm = 0.3933` (`>= 0.25` PASS, `~12×` init), `rank23 = 0.2695`, `|sin| = 0.5646`.
  - **Python:** `effective_rank = 1.947` (`>= 1.85` PASS), `qcomm = 0.2911` (`>= 0.25` PASS), `rank23 = 0.2387`.
  - **LAMBADA:** `effective_rank = 2.027`, `qcomm = 0.4048`, `rank23 = 0.2589`.
- **Surgical Inference Knockouts (`Part B`, preserving native `λ_vault = 5e-4`):**

| Condition | `FW 5M` NLL (`Δ`) | `WT-103` PPL (`Δ`) | `LAMBADA` PPL / Acc | `Py All` PPL (`Δ`) | `Py ≥12-ind` NLL (`Δ`) | `doc16k Q4` (`Δ`) | `stm16k Q4` (`Δ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (native `λ_v=5e-4`)** | `3.5093` | `59.916` | `177.28 / 16.13%` | `5.19` | `2.874` | `3.6225` | `3.5534` |
| **`I2a_rank1_proj`** | `3.5844` (`+0.0751`) | `67.332` (`+7.42`) | `181.99 / 15.58%` | `5.70` (`+0.51`) | `3.467` (`+0.593`) | `3.7744` (`+0.1519`) | `3.6807` (`+0.1273`) |
| **`I2b_rank1_normpres`** *(3D→1D)* | `3.5946` (**`+0.0853`**) | `68.246` (**`+8.33`**) | `187.09 / 15.37%` | `5.69` (**`+0.50`**) | `3.511` (**`+0.637`**) | `3.7632` (**`+0.1407`**) | `3.6743` (**`+0.1209`**) |
| **`I1_zero_so3`** *(0 on `2/12` heads)* | `5.1158` (`+1.6065`) | `540.108` (`+480.2`) | `8455.4 / 0.00%` | `20.57` (`+15.38`) | `6.497` (`+3.623`) | `5.2616` (`+1.6391`) | `5.1857` (`+1.6323`) |

Every single metric degrades substantially under norm-preserving rank-1 Abelianization (`I2b`, which keeps the 15 invariant $v_0$ lanes AND exact rotation angles intact), with an especially sharp **`+0.637` nats hit on deep Python indentation (`>=12` spaces)** and **`+0.0853` nats on `FW 5M`**.
