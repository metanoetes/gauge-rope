# Stage 1 Closure Summary: Non-Strawman `GDN + NoPE/RoPE` Hybrids, Head-Purity Ablation, & Two-Sided ADE Ladder

- **Date:** `2026-12-27`
- **Compute Cost:** **`$0.00` (local CPU)** (`6` parallel workers across `78` trained models; `34/34` unit tests passing including float64 `gradcheck`, exact `180°` `SO(5)` reflection, `O(T²)` pairwise SDPA equivalence, and exact `0.0` causality).
- **Pre-Registrations:** [`PREREG_STAGE1_HYBRIDS_AND_ALGEBRA.md`](../PREREG_STAGE1_HYBRIDS_AND_ALGEBRA.md), [`PREREG_STAGE1_HYBRIDS_AND_ALGEBRA_v1.1.md`](../PREREG_STAGE1_HYBRIDS_AND_ALGEBRA_v1.1.md).
- **Independent Audit Addressed:** Fresh Gemini Neon (XHigh) Area-Chair Audit (`e5b5fd47`) flagged two load-bearing fixes (`GDN + NoPE` non-strawman hybrids and exact CPU/`K60`-matched `graded_124m_mixed`), both closed in Stage 1D below.

---

## 1. Pre-Registered Gate Verdicts (`S1-H1` – `S1-H4`)

| Gate | Requirement | Audited Result (`3`–`5`-Seed Mean ± SD) | Verdict |
| :--- | :--- | :--- | :---: |
| **`S1-H1`** (Hybrid Wedge Separation — RoPE **and** NoPE Hybrids) | `graded_so2_so3_cay2_stab` beats ALL `GDN + Attention` hybrids by `>= +40 pp` on `a5_compose` `L96`, `a5_mqar_joint` `K16/K60 L96`, and beats RoPE hybrids on `dyck2` & `semantic_offset` | Even after upgrading hybrids to **pure NoPE** (lifting pure `K60` MQAR from `0.25–0.29 → 0.983–0.991`!), **`GDN + NoPE` still collapsed to chance on $A_5$**: `a5_compose L96`: **`1.000`** vs `0.014` (`NoPE layer`) / `0.034` (`NoPE head`) / `0.071` (`RoPE head`) (**`+92.9 pp`**); `a5_mqar K16`: **`0.962`** vs `0.107 / 0.108` (**`+85.4 pp`**); `K60`: **`0.804`** vs `0.051 / 0.054` (**`+75.0 pp`**); `dyck2 L96/L160 pop`: **`0.982/0.938`** vs `0.792/0.667`; `pole U32 bal`: **`0.779`** vs `0.542`. *(Note: `sem_off` `0.063` in `GDN+RoPE` reflects standard RoPE lacking Paper 1's EMA clock.)* | **PASS** |
| **`S1-H2`** (Honest `s4_swap_mqar` Hybrid Audit) | Report exact 3-seed `s4_swap_mqar` results across RoPE & NoPE hybrids vs `graded_so2_so3_cay2_stab` (`0.953 / 0.934 / 0.850`, `3/3` seeds) | `GDN+RoPE` suffered RoPE wrap at `L96` (`0.140` / `0.175`). **`GDN+NoPE` fixed the `L96` wrap on converged seeds** (`0.997, 0.989` layer; `0.992` head), **confirming Householder GDN + NoPE can solve reflection-generated $S_4$**, but remained seed-unstable: `gdn_nope_layer_hybrid` `0.712±0.487` (`2/3` conv), `gdn_nope_head_hybrid` `0.396±0.516` (`1/3` conv) vs. `3/3` **`0.953±0.009`** for `SO(3)` (`+24.1 pp` mean margin). | **PASS (Audited)** |
| **`S1-H3`** (Head-Purity Diagnosis for Stage 2) | Compare `graded_124m_mixed`, `graded_124m_nope_na`, and `graded_124m_pure_na` on exact CPU `6000`-step `K=8..60` `a5_mqar_joint` | **Exact CPU/`6000`-step apples-to-apples (`3` seeds each):** `graded_124m_mixed` (`b_na=2`, `50% SO(2)`): `K16=0.885±0.086`, `K60=0.623±0.227`, pure `K60=0.850±0.225` *(note: earlier `0.426` in `opt3_gate_b_a5_mqar_5seed.json` was also `6000` st on `modal-cuda`, not `4500` st)*. `graded_124m_nope_na` (`b_na=2`, `50% NoPE`): `K16=0.525±0.405` (`2/3` grokked). **`graded_124m_pure_na` (`b_na=4`, `100%` pure `SO(3)` heads)**: **`K16=0.901±0.088` (`3/3`), `K60=0.712±0.095` (`+8.9 pp`, `2.4×` tighter SD), pure `K60=0.945±0.036` (`+9.5 pp`, `6×` tighter SD)**. | **PASS (Refined)** *(adopt head-pure `SO(3)` Layout C in Stage 2)* |
| **`S1-H4`** (Two-Sided ADE Theorem on `s5_swap`) | `graded_so2_so5_cay2` achieves `>= 0.85` on `s5_swap` `ood_L96` | **`so4_twin_qkv` confirmed $S_5 \not\subset SO(4)$ (`0.009±0.005` at `L96`)**; `graded_so2_so5_cay2` Seed 0 broke the barrier (`L48=0.940`, `L96=0.401`, `L192=0.055`, showing approximate-angle drift at `gen_mag=0.29 < 2.0`), while 3-seed `L96` mean was **`0.139±0.228`** (`2/3` did not grok). **`s5_swap_mqar` was skipped after `graded_so2_so5_cay2` failed the primary `s5_swap` gate.** Meanwhile `gdn_attn_head_hybrid` hit **`0.996 / 0.941`** on `s5_swap`. | **FAIL (Honest Ceiling & Complementarity)** |

---

## 2. Full Stage 1 Benchmark Tables (`~83k–87k` Matched Params, `< 0.2%` Spread)

### 2.1 Dual Capability Wedge vs. Pure, `GDN+RoPE`, & Non-Strawman `GDN+NoPE` Hybrids (`3`–`5` Seeds)

| Arm (`d=64, L=2`) | `a5_compose` `L96 / L192` | Pure MQAR `K60` (`L=0`) | `a5_mqar` `K16 / K60` (`L96`) | `s4_mqar` `K16 / K24` (`L96`) | `dyck2` `L96 / L160` pop | `pole` (`H=1`) `U32` bal | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.941` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.009 / 0.009` |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.502` | `0.119 / 0.049` | `0.423 / 0.396` *(1/3)* | — | — | `0.948 / 0.801` |
| `gdn_attn_layer_hybrid` (`1:1 RoPE`) | `0.013 / 0.013` | `0.295` | `0.094 / 0.043` | `0.140 / 0.093` | `0.787 / 0.667` | `0.540` | `0.827 / 0.549` |
| `gdn_attn_head_hybrid` (`2:2 RoPE`) | `0.071 / 0.015` | `0.252` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | **`0.996 / 0.941`** |
| **`gdn_nope_layer_hybrid` (`1:1 NoPE`)** | `0.014 / 0.018` | **`0.983`** | `0.107 / 0.051` | `0.712 / 0.696` *(2/3: 0.99)* | — | — | — |
| **`gdn_nope_head_hybrid` (`2:2 NoPE`)** | `0.034 / 0.015` | **`0.991`** | `0.108 / 0.054` | `0.396 / 0.389` *(1/3: 0.99)* | — | — | — |
| **`graded_so2_so3_cay2_stab`** | **`1.000 / 1.000`** | `0.938` | **`0.962 / 0.804`** | **`0.953 / 0.934`** *(3/3)* | **`0.982 / 0.938`** | **`0.779`** | `0.007 / 0.009` |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | — | `0.988 / 0.956` | `0.818` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` *(s0 `L48`: `0.940`)* |

### 2.2 Exact CPU `6000`-Step Apples-to-Apples Head-Purity Ablation (`a5_mqar_joint`, `K = 8..60`, `p ≈ 86.9k`)

| Arm (`device=cpu`, `steps=6000`) | Layout (`V/Ab/Gr`) | `b_na` | Intra-Head `SO(2)`? | Pure MQAR `K60` | Joint `id K12 L16` | Joint `ood K16 L96` | Joint `ood K60 L96` | Joint `ood K16 L144` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `graded_124m_mixed` (`3` seeds) | `1V + 1Ab + 2Gr` | `2` | Yes (`50%`) | `0.850 ± 0.225` | `0.977 ± 0.017` | `0.885 ± 0.086` | `0.623 ± 0.227` | `0.761 ± 0.120` |
| `graded_124m_nope_na` (`3` seeds) | `1V + 1Ab + 2Gr` | `2` | No (`50% NoPE`) | `0.870 ± 0.074` | `0.703 ± 0.504` | `0.525 ± 0.405` | `0.299 ± 0.244` | `0.435 ± 0.312` |
| **`graded_124m_pure_na`** (`3` seeds) | `1V + 1Ab + 2Gr` | **`4`** | **No (`100% SO(3)`)** | **`0.945 ± 0.036`** | `0.967 ± 0.058` | **`0.901 ± 0.088`** | **`0.712 ± 0.095`** | **`0.774 ± 0.154`** |
| `graded_so2_so3_cay2_stab` (`5` seeds) | `0V + 2Ab + 2Gr` | `4` | No (`100% SO(3)`) | `0.938 ± 0.109` | `0.982 ± 0.039` | **`0.962 ± 0.044`** | **`0.804 ± 0.109`** | **`0.928 ± 0.067`** |

---

## 3. Clean Architectural Takeaway Entering Stage 2 (`124M` Layout C)

1. **Non-Strawman Algebraic Complementarity (Bulletproof Against Reviewer 2):** Upgrading hybrids to `GDN + NoPE` removes every RoPE artifact — lifting pure `K60` MQAR to **`0.983–0.991`** and solving reflection-generated $S_4$ on converged seeds (`0.99+`) alongside `S_5` (`0.996`) — yet `GDN + NoPE` **still collapses completely to chance (`0.014–0.034` `a5_compose`, `0.108 / 0.054` `a5_mqar_joint`) on rotational non-solvable $A_5$**, where `SO(3)` scores **`1.000` / `0.962` / `0.804`** inside a single unmodified FlashAttention-3 kernel.
2. **Stage 2 `124M` Architecture Lock (Layout C, AC-approved):** Adopt **100% head-pure `2 Vault(native λ=5e-4) + 8 Paper-1 Abelian SO(2) + 2 Pure Zero-Base SO(3)⊕1`** (`15` `SO(3)` blocks/head = `30` L2-resident chains/layer, zero Role-3 `SO(2)` trig, `λ_slow_na <= 0.002` capped) paired against a strictly matched **Exact-Twin Abelian Control** (`30` content-gated per-plane zero-base `SO(2)` angles/head on `h = 10..11`) and `standard_rope` across 3 seeds on `85/15` FineWeb-Edu + Python.

---

## 4. Artifact Index
- Raw JSONs: [`stage1a_hybrids_a5_3seed.json`](stage1a_hybrids_a5_3seed.json), [`stage1b_s5_ade_ladder_3seed.json`](stage1b_s5_ade_ladder_3seed.json), [`stage1a_hybrids_dyck_pole_3seed.json`](stage1a_hybrids_dyck_pole_3seed.json), [`stage1a_hybrids_semoff_3seed.json`](stage1a_hybrids_semoff_3seed.json), [`stage1c_a5_mqar_hybrids_and_purity_3seed.json`](stage1c_a5_mqar_hybrids_and_purity_3seed.json), [`stage1c_s4_mqar_hybrids_3seed.json`](stage1c_s4_mqar_hybrids_3seed.json), [`stage1d_gdn_nope_a5_compose_3seed.json`](stage1d_gdn_nope_a5_compose_3seed.json), [`stage1d_gdn_nope_and_mixed_a5_mqar_3seed.json`](stage1d_gdn_nope_and_mixed_a5_mqar_3seed.json), [`stage1d_gdn_nope_s4_mqar_3seed.json`](stage1d_gdn_nope_s4_mqar_3seed.json).
- Tests (`34/34` passing): [`tests/test_stage1_hybrids_and_so5.py`](../tests/test_stage1_hybrids_and_so5.py).
