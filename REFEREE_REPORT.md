# Independent Adversarial Peer Review (`v1.0` @ `70c1cee`) & `v1.1` Author Response

- **Reviewed Release:** `metanoetes/gauge-rope` `v1.0` (`70c1cee`, `2026-12-27`)
- **Evaluation Standard:** Strict senior NeurIPS / ICML / ICLR referee audit (`deleg_4c4272ab`)
- **Initial Score & Verdict:** **`6.0 / 10` — Reject (Borderline), "very strong mechanism paper"**

---

## 1. Verbatim External Referee Report (`v1.0`)

### Verified Good
- **Core math verified analytically:** Conjugation action $T_G(x) = G \otimes x \otimes G^*$ is an orthogonal homomorphism, Kogge–Stone scan order is correct for the non-commutative product, $O(T)$ Lie-algebra backward matches the adjoint, and 2-channel helical damping is exact causal.
- **Data fidelity:** All sampled headline numbers (Stages 1–4, ~341 entries across 56 JSONs) match raw JSONs verbatim — no markdown-only claims.
- **Genuine falsification record:** `GDN+NoPE` collapses on $A_5$ (`0.014–0.054`), `SO(3)`/`SO(4)` fail $S_5$, `SO(5)` fails 3-seed (`0.139±0.228`), `random_init` `SO(3)` fails at chance, `Twin`/`RoPE` `0/3` OOD. Stage-4 systems numbers and `0.9997` cosine FP8 KV verified.

### Killers a Reviewer Will Hit
1. **Confounded Abelian control:** `"Exact-Twin"` differs from `SO(3)` in two ways: commutativity *and* parameterization (unbounded `cos/sin` `cumsum` that aliased on seed 1 vs. the conformal `quat_cayley2` map). So *"non-Abelian geometry improves LM pretraining"* is not isolated at the arm level; only the within-architecture `I2b` knockout (`+0.112` nats FW, `3/3` seeds) rescues the mechanism claim.
2. **Scale ceiling:** `124M / 500M` tokens (`~0.2×` Chinchilla), `n = 3`; `WT-103` and `LAMBADA` deltas not significant; `1.25B` model has systems numbers only, no perplexity.
3. **Prereg failures reframed, not labeled `FAIL`:**
   - `S2-G1` (`WT-103` `3/3`) hit `2/3`.
   - `S2-G2` required *native* `16k` recall `>= 0.78` with *"no post-hoc patch"* — raw `0.638`, patched `0.771`, still under.
   - `v1.5` schedule was designed after `v1.4` failed on held-out seeds and ran on a disclosed `+0.0005`-nat waiver.
4. **Decode throughput & FA3 marketing:** Decode is `0.586–0.694×` RoPE (`B=1` / `B=32`) while the abstract headlines `85.9–92.5%` *training* throughput. Also `"100% unmodified FlashAttention-3"` is marketing — code calls `F.scaled_dot_product_attention`, no explicit FA3 kernel code.
5. **Novelty & missing prior-art citations:** The local-gauge / write-once-KV factorization is genuinely new to the reviewer's knowledge; however, closest Lie/quaternion rotary prior art (cited by the reviewer as *"4D-RoPE (Su et al., Vidu 2024)"*) is uncited, and `CoPE` is never compared head-to-head.

### Missing Experiments Requested
1. **Conformal-Abelian control** (`SO(2)` planes through the same `quat_cayley2` map) — the single ablation that decides the geometry-vs-optimization question.
2. **Random-axis `I2b` + `I2b`-then-fine-tune recovery.**
3. `>= 1B` params / `>= 10B` tokens with perplexity, **or reframe as a pure mechanism paper.**
4. `5+` seeds for Stage-3 grokking; bootstrap CIs.
5. One non-synthetic transfer task; fixed-$\boldsymbol{\omega}_{\text{base}}$ Larmor-collapse ablation; quaternion-RoPE comparison.

*(Reviewer execution note: the referee could not re-run the 47 unit tests locally because its evaluation environment ran Python `3.14.9` with no `torch` wheel; math was verified statically by inspection.)*

---

## 2. Author Cross-Check & `v1.1` Remediation Plan

We accept **all five substantive critiques** and address them directly in **`v1.1`** under immutable pre-registration [PREREG_V11_MECHANISM_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V11_MECHANISM_CLOSURE.md), with two factual clarifications noted transparently:

1. **Test execution verification:** All `47/47` unit tests (plus new `v1.1` Conformal-Abelian, CoPE, and Larmor tests) execute and pass cleanly under Python `3.12` with PyTorch (`pytest -q tests/`).
2. **Closest Lie / Quaternion / `SO(3)` RoPE literature:** While *"4D-RoPE (Su et al., Vidu 2024)"* conflates RoFormer (Su et al.) with Vidu's spatiotemporal video DiT, literature review identifies **four genuinely closer geometric RoPE works** that we now cite and contrast explicitly in `v1.1`:
   - **LieRE** (Ostmeier et al., 2024, `arXiv:2406.10322`) — learned skew-symmetric $\mathfrak{so}(n)$ generators for static multi-dimensional spatial RoPE.
   - **GeoPE** (Yao et al., 2025, `arXiv:2512.04963`) — quaternion Lie-algebra geometric-mean 3D spatial positional encodings.
   - **SO(3)-RoPE** (Libner et al., 2026, `arXiv:2610.06229`) — unitary $SO(3)$ Wigner-$D$ spherical encodings inside FlashAttention.
   - **QuatRoPE** (CVPR) — 3D spatial object-relation rotary encodings.
   - *Distinction:* All four encode **static spatial/spherical coordinates on $Q/K$ only**; none performs **content-gated sequential non-Abelian path integration** ($G_t = U_t \cdots U_1$) or **covariant Value transport** ($T_{G_t}\sum_s \alpha_{ts} T_{G_s^*} v_s$) with write-once KV caches.

### Point-by-Point `v1.1` Closure Matrix
| Referee Critique | `v1.1` Action |
| :--- | :--- |
| Confounded `Exact-Twin` parameterization | **Pre-registered 3-seed `124M` H100 run** of `split_conformal_abelian_dekker_60_4` (exact 1D conformal double-Cayley `4*atan(w/2)` on all 30 Role-3 `SO(2)` planes, matched init & `123.53M` params). |
| Zero-shot distribution shift in `I2b` | **Pre-registered 3-seed H100 study** on saved Stage-2 `SO(3)` checkpoints: (a) **Random-axis `I2b`** (3 random axes × 3 seeds) vs. SVD `u1`, and (b) **Paired `+1,000`-step recovery** (`R1_1d_recover` locked to frozen `u1` with all 15 $v_0$ lanes & `quat_cayley2` intact vs. un-ablated `R0_so3_cont`). |
| Missing Larmor-collapse & CoPE baselines | **Local CPU Stage-1 head-to-heads** (3 seeds each): `graded_so2_so3_cay2_larmor` ($\boldsymbol{\omega}_{\text{base}} \neq 0$) and parameter-matched `cope_baseline` (Golovneva et al., NeurIPS 2024) on `a5_compose` and `a5_mqar_joint`. |
| `"FlashAttention-3"` marketing overclaim | Replaced everywhere (title, abstract, figures, prose) with **"Unmodified FlashAttention / Standard SDPA"** (`F.scaled_dot_product_attention`, compatible with FA2/FA3/cuDNN SDPA). |
| Decode throughput buried | Added `0.59–0.69×` unfused CUDAGraph decode (`B=1/32`) directly into the Abstract alongside `85.9–92.5%` training throughput. |
| Reframed prereg failures | Added an explicit **Pre-Registration Audit Scorecard Table** labeling every gate honestly (`PASS`, `FAIL`, `WAIVER`), including `S2-G1 (WT-103 3/3) = FAIL`, `S2-G2 (native 16k recall) = FAIL`, and `Stage-3 v1.4 = FAIL`. |
| Scale ceiling (`124M / 500M` tokens) | Explicitly reframed as a **mechanism, complexity-theory, and hardware-feasibility architecture paper**; added paired bootstrap / Wilson 95% CIs where sample units exist; left `>= 1B / 10B` pretraining and agentic tool-use benchmarks explicitly in Limitations / Future Work. |
