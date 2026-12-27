# Pre-Registration: Stage 1 — Hybrid `GDN + Attention` Controls, Graded Head Purity, & Two-Sided ADE Algebraic Closure (`STAGE1_HYBRIDS_ALGEBRA`)

- **Date:** `2026-12-27`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope`
- **Compute Cost:** **`$0.00` (local CPU)** — zero paid GPU spend until Stage 1 passes and clears an independent Fresh Gemini Neon (XHigh) Area-Chair review.

---

## 1. Scientific Questions & Reviewer-2 Attacks Addressed

Prior runs (`78c07e2`) showed `graded_so2_so3_cay2_stab` beats *pure* Abelian attention (`per_block_so2_qkv`) and *pure* `ShortConv4` Gated DeltaNet (`gated_deltanet`) across `a5_compose`, `a5_mqar_joint` (`K=8..60`), `s4_swap_mqar`, `dyck2_stack`, `pole_overwrite`, and `semantic_offset`, while terminating on `s5_swap` (`0.7%`, because $S_5 \not\subset SO(3)$). Stage 1 tests three immediate Reviewer-2 objections before any `124M` confirmatory GPU spend:

1. **Q1 (Modern `GDN + Softmax Attention` Hybrids):** Do parameter-matched hybrids combining authentic `ShortConv4` Gated DeltaNet ($\beta \in (0, 2)$ Householder reflections) with causal RoPE Softmax Attention close the Dual Capability Wedge?
   - `gdn_attn_layer_hybrid`: 1:1 layer-interleaved hybrid (`L0 = ShortConv4 GDN`, `L1 = Standard RoPE Softmax Attention` — optimal ordering for tracking state in `L0` and retrieving KV prefix in `L1`).
   - `gdn_attn_head_hybrid`: 2:2 head-split hybrid per layer (`H//2` `ShortConv4 GDN` heads + `H//2` Standard RoPE Softmax Attention heads, mirroring `graded_so2_so3_cay2_stab`'s exact head partition).
2. **Q2 (Why `graded_124m_mixed` Dropped on OOD `A_5+MQAR`):** In `opt3_gate_b_a5_mqar_5seed.json`, `graded_124m_mixed` (1 Vault + 1 Abelian + 2 mixed `50% SO(2) + 50% SO(3)` heads) dropped to `0.426` on `ood_K16_L96` despite hitting `0.97–1.00` ID on 4/5 seeds. Hypothesis: mixing rotating `SO(2)` coordinates inside the *same* attention head as `SO(3)` causes OOD `SO(2)` phase-wrap interference on the `Q·K` softmax weights that read out `START`.
   - Test `graded_124m_nope_na` (1 Vault + 1 Abelian + 2 heads with `50% NoPE + 50% zero-base SO(3)+1`, identical `b_na=2` scan count as `graded_124m_mixed`!) and `graded_124m_pure_na` (1 Vault + 1 Abelian + 2 pure `100% zero-base SO(3)+1` heads) directly against `graded_124m_mixed` and `graded_so2_so3_cay2_stab`.
3. **Q3 (Two-Sided ADE Algebraic Theorem — Connected Double-Cayley `SO(5) ⊃ O(4)` on `S_5`):**
   - By the ADE classification and representation theory of $S_5$, $S_5$ has no faithful embedding in $SO(3)$ or $SO(4)$ (both 4D irreps have $\det = -1$ on transpositions), but embeds faithfully in $O(4) \hookrightarrow SO(5)$ via $Q \mapsto \operatorname{diag}(Q, \det Q)$.
   - Implement `graded_so2_so5_cay2`: exact smooth $C^\infty$ Double-Cayley transform $\operatorname{Cay}(A/2)^2 = [(I_5 - A/2)(I_5 + A/2)^{-1}]^2 \in SO(5)$ (hitting exact `180°` transposition involutions at finite $\|A/2\| = 1$, zero trig, zero discrete STE) with $O(\log T)$ associative prefix scan inside unmodified FlashAttention (`5D` `SO(5)` + `3D` NoPE per `8D` block on the non-Abelian heads).
   - Also evaluate `so4_twin_qkv` (existing `SO(4)` arm) on `s5_swap` to confirm the complete algebraic ladder: **`SO(2)` (`C_n`) < `SO(3)/SO(4)` (`A_5, S_4`; fails `S_5`) < `SO(5) ⊃ O(4)` (`A_5, S_4, S_5` + lossless `K=60` MQAR)**!

---

## 2. Strict Controls & Parameter Parity

- All arms run inside `GaugeCausalTransformer(d_model=64, n_layers=2, param_match=True)` with `|params - standard_rope| <= 2 * d_model` (`<= 128` params, `< 0.15%` spread) — generalized in `models.py` so layer-heterogeneous arms (`gdn_attn_layer_hybrid`) match total 2-layer parameters within `<= 2 * d_model` as well.
- Exact `0.0` causality verified by unit tests on all new arms; exact orthogonality (`||U^T U - I|| < 1e-6`, `det(U) = +1`), exact `180°` Double-Cayley surjectivity, and `O(T^2)` pairwise SDPA equivalence verified for `graded_so2_so5_cay2` and `graded_124m_nope_na` / `graded_124m_pure_na`.
- Same step budgets as prior locked runs (`steps=1500` on `a5_compose`, `dyck2_stack`, `pole_overwrite`, `semantic_offset`, `s5_swap`; `steps=4500` on `s4_swap_mqar` and `s5_swap_mqar`; `steps=6000` on `a5_mqar_joint` capacity cliff; `n_eval=1024`, `3` seeds `{0, 1, 2}`).

---

## 3. Pre-Registered Pass / Kill Gates (Locked Prior to Execution)

- **Gate S1-H1 (Hybrid Wedge Separation on `a5_compose` & `a5_mqar_joint`):**
  `graded_so2_so3_cay2_stab` (prior locked `1.000` / `0.962` `K16` / `0.804` `K60`) beats BOTH `gdn_attn_layer_hybrid` and `gdn_attn_head_hybrid` by **`>= +40 pp`** on `a5_compose` `ood_L96` and `a5_mqar_joint` `ood_K16_L96` & `ood_K60_L96`, AND matches or beats both hybrids on `dyck2_stack` `ood_L96_d12_pop` and `semantic_offset` `ood_dwell12_interior_k468`.
- **Gate S1-H2 (Honest `s4_swap_mqar` Hybrid Audit):**
  Report exact 3-seed `gdn_attn_layer_hybrid` and `gdn_attn_head_hybrid` performance on `s4_swap_mqar` (`ood_K16_L96`, `ood_K24_L96`, `ood_K16_L144`) vs. `graded_so2_so3_cay2_stab` (`0.953 / 0.934 / 0.850`, `3/3` seeds). Zero cherry-picking: if either hybrid matches `SO(3)` on `S_4`, record cleanly that `GDN+Attn` covers `S_4` via reflections while `SO(3)` uniquely covers `A_5` + single-kernel FA3.
- **Gate S1-H3 (Head-Purity Causal Diagnosis for Stage 2 `124M` Design):**
  If `graded_124m_nope_na` or `graded_124m_pure_na` beats `graded_124m_mixed` (`0.426` on `a5_mqar_joint` `ood_K16_L96`) by **`>= +25 pp`** across 3 seeds, adopt pure/NoPE-paired graded heads (no intra-head `SO(2)` interference inside `SO(3)` heads) in Stage 2's `124M` confirmatory architecture. Otherwise retain `graded_124m.py`'s existing intra-head layout.
- **Gate S1-H4 (Two-Sided ADE Theorem on `s5_swap` & `s5_swap_mqar`):**
  `graded_so2_so5_cay2` achieves **`>= 0.85`** on `s5_swap` `ood_L96` (vs. `0.007` `SO(3)` and `<= 0.05` `SO(4)` `so4_twin_qkv`), AND achieves **`>= 0.75`** on `s5_swap_mqar` `ood_K48_L96` / `ood_K60_L96` while beating both pure `gated_deltanet` and `gdn_attn_*_hybrid` at high `K` (or cleanly documenting any hybrid parity).

---

## 4. Stage-Gate Decision Rule
- After all Stage 1 runs finish and pass unit tests, invoke a **Fresh Gemini Neon (XHigh)** reviewer subagent to audit Stage 1 code, math, parameter parity, and numbers before proceeding to Stage 2 (`124M` H100 confirmatory).
