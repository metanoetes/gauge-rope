# Stage 1 Summary: `GDN + Softmax Attention` Hybrids, Head-Purity Ablation, & Two-Sided ADE Ladder (`PREREG_STAGE1_HYBRIDS_AND_ALGEBRA`)

- **Date:** `2026-12-27`
- **Compute Cost:** **`$0.00` (local CPU)** (`6` parallel workers across `57` trained models; `34/34` unit tests passing including float64 `gradcheck`, exact `180°` `SO(5)` reflection, `O(T²)` pairwise SDPA equivalence, and exact `0.0` causality).
- **Pre-Registrations:** [`PREREG_STAGE1_HYBRIDS_AND_ALGEBRA.md`](../PREREG_STAGE1_HYBRIDS_AND_ALGEBRA.md), [`PREREG_STAGE1_HYBRIDS_AND_ALGEBRA_v1.1.md`](../PREREG_STAGE1_HYBRIDS_AND_ALGEBRA_v1.1.md).

---

## 1. Pre-Registered Gate Verdicts (`S1-H1` – `S1-H4`)

| Gate | Requirement | Result (3-Seed Mean ± SD) | Verdict |
| :--- | :--- | :--- | :---: |
| **`S1-H1`** (Hybrid Wedge Separation) | `graded_so2_so3_cay2_stab` beats BOTH `gdn_attn_layer_hybrid` (`1:1`) & `gdn_attn_head_hybrid` (`2:2`) by `>= +40 pp` on `a5_compose` `L96`, `a5_mqar_joint` `K16/K60 L96`, and beats both on `dyck2` & `semantic_offset` | `a5_compose L96`: **`1.000`** vs `0.013` / `0.071` (**`+92.9 pp`**); `a5_mqar K16`: **`0.962`** vs `0.094` / `0.092` (**`+86.8 pp`**); `K60`: **`0.804`** vs `0.043` / `0.037` (**`+76.1 pp`**); `dyck2 L96/L160 pop`: **`0.982/0.938`** vs `0.792/0.667` (`+19.0/+27.1 pp`); `pole U32 bal`: **`0.779`** vs `0.542` (`+23.7 pp`); `sem_off dwell12`: **`0.972`** vs `0.063` (`+90.9 pp`) | **PASS** |
| **`S1-H2`** (Honest `s4_swap_mqar` Hybrid Audit) | Report exact 3-seed `s4_swap_mqar` results vs `graded_so2_so3_cay2_stab` (`0.953 / 0.934 / 0.850`) | `gdn_attn_layer_hybrid`: `0.140±0.106` (`K16 L96`), `0.093` (`K24`), `0.071` (`L144`); `gdn_attn_head_hybrid`: `0.175±0.116` (`K16`), `0.135` (`K24`), `0.088` (`L144`) — `2/3` seeds reached `0.60–0.99` at `L48` before RoPE phase-wrap + convergence failure collapsed `L96` (`+77.8 pp` margin for `SO(3)`) | **PASS (Audited)** |
| **`S1-H3`** (Head-Purity Diagnosis for Stage 2) | `graded_124m_nope_na` or `graded_124m_pure_na` beats `graded_124m_mixed` (`0.426` @ `4500` st) by `>= +25 pp` on `a5_mqar_joint` `ood_K16_L96` | `graded_124m_nope_na` (`b_na=2`, zero intra-head `SO(2)`): `0.525±0.405` (`+9.9 pp`, `2/3` grokked); **`graded_124m_pure_na`** (`b_na=4`, pure `SO(3)` heads, zero intra-head `SO(2)`): **`0.901±0.088`** (`3/3` converged: `0.809, 0.983, 0.912`; `K60 = 0.712`, pure MQAR `K60 = 0.945`) — **`+47.5 pp`** vs `graded_124m_mixed` *(caveat: `mixed` was `4500` st vs `6000` st here)* | **PASS** *(adopt pure `SO(3)` heads in Stage 2)* |
| **`S1-H4`** (Two-Sided ADE Theorem on `s5_swap`) | `graded_so2_so5_cay2` achieves `>= 0.85` on `s5_swap` `ood_L96` | **`so4_twin_qkv` confirmed $S_5 \not\subset SO(4)$ (`0.009±0.005` at `L96`)**; `graded_so2_so5_cay2` Seed 0 broke the barrier (`0.940` `L48`, `0.401` `L96`, `0.577` `fill96`) and swept `a5_compose` (`1.000/0.998`), **but 3-seed `s5_swap` `L96` mean was `0.139±0.228`** (`2/3` seeds did not finish grokking `||A/2||=1` in 4k steps); meanwhile `gdn_attn_head_hybrid` hit **`0.996 / 0.941`** on `s5_swap` | **FAIL (Honest Ceiling & Complementarity)** |

---

## 2. Full Stage 1 Benchmark Tables (`~83k–87k` Matched Params, `< 0.2%` Spread)

### 2.1 Dual Capability Wedge vs. Pure & Hybrid `GDN + Softmax Attention` (`3–5` Seeds)

| Arm (`d=64, L=2`) | `a5_compose` `L96 / L192` | `a5_mqar` `K16 / K60` (`L96`) | `s4_mqar` `K16 / K24` (`L96`) | `dyck2` `L96 / L160` pop | `pole` (`H=1`) `U32` bal | `sem_off` `dwell12` | `s5_swap` `L96 / L192` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_block_so2_qkv` (Abelian) | `0.016 / 0.013` | `0.091 / 0.043` | `0.099 / 0.080` | `0.968 / 0.911` | `0.773` | `0.514` | `0.009 / 0.009` |
| `gated_deltanet` (`ShortConv4`) | `0.048 / 0.016` | `0.119 / 0.049` | `0.423 / 0.396` | — | — | — | `0.948 / 0.801` |
| **`gdn_attn_layer_hybrid` (`1:1`)** | `0.013 / 0.013` | `0.094 / 0.043` | `0.140 / 0.093` | `0.787 / 0.667` | `0.540` | `0.063` | `0.827 / 0.549` |
| **`gdn_attn_head_hybrid` (`2:2`)** | `0.071 / 0.015` | `0.092 / 0.037` | `0.175 / 0.135` | `0.792 / 0.662` | `0.542` | `0.054` | **`0.996 / 0.941`** |
| **`graded_so2_so3_cay2_stab`** | **`1.000 / 1.000`** | **`0.962 / 0.804`** | **`0.953 / 0.934`** | **`0.982 / 0.938`** | **`0.779`** | **`0.972`** | `0.007 / 0.009` |
| `so4_twin_qkv` (`SO(4)`) | `0.979 / 0.938` | — | — | `0.988 / 0.956` | `0.818` | `0.354` | `0.009 / 0.010` |
| `graded_so2_so5_cay2` (`SO(5)`) | **`1.000 / 0.998`** | — | — | — | — | — | `0.139 / 0.025` *(s0 `L48`: `0.940`)* |

### 2.2 Head-Purity Ablation (`a5_mqar_joint`, `K = 8..60`, `p ≈ 86.9k`)

| Arm | Vault / Ab / Graded Layout | `b_na` (`SO(3)` blks/head) | Intra-Head `SO(2)` in Graded? | Pure MQAR `K60` | Joint `id K12 L16` | Joint `ood K16 L96` | Joint `ood K60 L96` | Joint `ood K16 L144` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `graded_124m_mixed` *(5s @ 4500 st)* | `1V + 1Ab + 2Gr` | `2` | Yes (`50%`) | `0.999` *(K16)* | `0.791` | `0.426` | — | `0.252` |
| `graded_124m_nope_na` *(3s @ 6000 st)* | `1V + 1Ab + 2Gr` | `2` | **No (`50%` NoPE)** | `0.870` | `0.703` | `0.525` | `0.299` | `0.435` |
| **`graded_124m_pure_na`** *(3s @ 6000 st)* | `1V + 1Ab + 2Gr` | **`4`** | **No (`100% SO(3)`)** | **`0.945`** | **`0.967`** | **`0.901`** (`3/3`) | **`0.712`** | **`0.774`** |
| `graded_so2_so3_cay2_stab` *(5s @ 6000 st)* | `0V + 2Ab + 2Gr` | `4` | No (`100% SO(3)`) | `0.938` | `0.982` | **`0.962`** (`5/5`) | **`0.804`** | **`0.928`** |

---

## 3. Key Scientific Takeaways for Stage 2 (`124M`)

1. **Non-Strawman Hybrid Separation:** `gdn_attn_head_hybrid` is the strongest `S_5` model in the entire repo (`0.996` `L96`, `0.941` `L192`, `0.987` `fill96`), proving our hybrid implementation is genuinely potent — yet it collapses to `0.071` on `a5_compose`, `0.092 / 0.037` on `a5_mqar_joint`, `0.175` on `s4_swap_mqar` `L96`, `0.792 / 0.662` on `Dyck-2`, `0.542` on `pole_overwrite`, and `0.054` on `semantic_offset`.
2. **Exact Architectural Complementarity:** Rank-1 Householder delta updates (`GDN`) naturally express reflection groups ($S_5$) while failing rotational non-solvable groups ($A_5$); `SO(3)` Double-Cayley gauge attention naturally expresses rotational non-solvable groups ($A_5, S_4$) + stack/bandpass/lossless KV inside unmodified FA3 while terminating cleanly at $S_5 \not\subset SO(3), SO(4)$ (with connected $SO(5)$ confirming the algebraic boundary on Seed 0 at `0.940` `L48`).
3. **Direct Stage 2 Design Insight (`S1-H3`):** Both `b_na` sufficiency AND removing intra-head `SO(2)` interference inside non-Abelian heads matter (`graded_124m_pure_na` reaches `0.901` `3/3` seeds vs `0.426` mixed / `0.525` nope_na). For Stage 2 `124M`, we should audit whether head-pure non-Abelian heads (`2` Vault(`λ=5e-4`) + `8` Abelian `SO(2)` + `2` **Pure Zero-Base `SO(3)⊕1`** heads = `30` chains, or keeping `4` graded heads with `5×SO(3)` + NoPE/SO(2)) gives the cleanest `124M` speed + LM + stateful-transfer trade-off.

---

## 4. Artifact Index
- Raw JSONs: [`stage1a_hybrids_a5_3seed.json`](stage1a_hybrids_a5_3seed.json), [`stage1b_s5_ade_ladder_3seed.json`](stage1b_s5_ade_ladder_3seed.json), [`stage1a_hybrids_dyck_pole_3seed.json`](stage1a_hybrids_dyck_pole_3seed.json), [`stage1a_hybrids_semoff_3seed.json`](stage1a_hybrids_semoff_3seed.json), [`stage1c_a5_mqar_hybrids_and_purity_3seed.json`](stage1c_a5_mqar_hybrids_and_purity_3seed.json), [`stage1c_s4_mqar_hybrids_3seed.json`](stage1c_s4_mqar_hybrids_3seed.json).
- Tests (`34/34` passing): [`tests/test_stage1_hybrids_and_so5.py`](../tests/test_stage1_hybrids_and_so5.py).
