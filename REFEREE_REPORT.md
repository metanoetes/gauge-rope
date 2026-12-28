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

---

## 3. Second External Peer Review (`v1.1` @ `c7e7478`) & `v1.2` Closure

- **Reviewed Release:** `metanoetes/gauge-rope` `v1.1.1` (`c7e7478`, `2026-12-28`)
- **Score:** **`6.5 / 10`** (up from `6.0/10`: 51/51 tests re-run & pass, quickstart passes, ~45 headline cells match JSONs verbatim, Prop 1 exact to `4e-16`, scan matches sequential to `1e-15`, custom $O(T)$ backward passes `fp64` gradcheck, `Conformal-Abelian` closes the optimization confound, and `+1,000`-step recovery confirms `+0.0082`-nat persistent 3D gap).

### New Killers Identified in `v1.1`
1. **False math identity in docstring:** `quat_cayley2` is $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$, not $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)^2$ (deviation up to `0.94+`), and is the $[1/1]$ Padé / textbook quaternion Cayley / inverse-stereographic map rather than "double-Cayley" / `[2/2]` Padé on $SU(2)$.
2. **Stage-3 confirmatory chain & omitted `NOOP` criterion:** `v1.4` failed `0/4`; `v1.5`'s literal Step-1 binary gate failed `0/2` (HARD STOP overridden by `+0.0005` waiver); and grokked `s0` failed preregistered Criterion 3 (`NOOP >= 0.95`, observed `0.289` at `L96`), which was omitted from the Scorecard — making `"2/3 OOD"` strictly exploratory.
3. **Cited closest geometric RoPE works not run as baselines:** None of `LieRE`, `GeoPE`, `QuatRoPE`, or `SO(3)-RoPE` was benchmarked head-to-head.
4. **Scale & decode overhead:** `124M / 500M` tokens, `n=3`, durable recovery effect `+0.0082` nats; unfused decode `0.59–0.69×`.

### Point-by-Point `v1.2` Closure Matrix ([PREREG_V12_GEOMETRIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V12_GEOMETRIC_CLOSURE.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/results/SUMMARY_V12_GEOMETRIC_CLOSURE.md))
| `v1.1` Audit Killer | `v1.2` Action & Verified Outcome |
| :--- | :--- |
| False `quat_cayley2` docstring (`Cay(w/2)^2`, `[2/2]` Padé) & `"double-Cayley"` branding | **Fixed everywhere (`V12-0`):** Relabeled accurately as the conformal quaternion Cayley / inverse-stereographic map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ ($[1/1]$ Padé in $\mathbb{H}$, $\kappa \equiv 1.0$), noting its adjoint $SO(3)$ image equals $\mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}]_\times/2)^2$ via the double cover $SU(2)\to SO(3)$. Added `fp64` identity tests (`< 1e-14`) in `tests/test_v12_geometric_closure.py` (`54/54` tests passing). |
| Stage-3 `v1.5` Scorecard omitted `NOOP >= 0.95` & reframed exploratory post-waiver result | **Fixed everywhere (`V12-0`):** Scorecard now lists all 4 `v1.5` criteria (including `NOOP / I2b_NOOP >= 0.95`), relabels Verdict to **`FAIL → WAIVER (exploratory)`**, discloses `0/2` literal Step-1 pass (`s2` `ΔFW = +0.0505`) and `s0` FAIL on `NOOP` (`0.289/0.340`), and frames `v1.5` explicitly as exploratory post-waiver throughout paper, figures, and README. |
| `LieRE`, `GeoPE`, `QuatRoPE`, `SO(3)-RoPE` not run as baselines | **Closed at BOTH Stage 1 & Stage 2 (`V12-1`, `V12-2`):** Stage-1 (`24` matched models, `$0` CPU): `liere_1d` (`0.018`), `so3_rope_static` (`0.014`), content-gated `geope_additive_qkv` (`0.017`, full `QKV+Out`), and sequential `graded_so3_qk_only` (`0.999` ID → `0.021` `L96` / `0.044` `K60`) all collapse to chance on OOD $A_5$, proving **both** non-Abelian path integration and covariant Value transport are necessary. Stage-2 (`$5.29` H100, `124M`, `3` seeds): byte-identical **`split_geope_additive_dekker_60_4`** (`123,510,802` params, identical `15` $v_0$ lanes & conformal step) recovers `-0.0371` nats over `Conformal-Abelian` yet **loses `3/3` to `Gauge-RoPE` on every LM/code metric** (`-0.0316` `FW 5M`, `-2.88` `WT-103`, `-13.42` `LAMBADA`, `-0.0231` `Py All`, `-0.0844` `Py >=12-ind`, `-0.0168` `doc16k Q4 +vm`; Outcome **`V12-2B` PASS**). |
| Unfused decode `0.59–0.69×` & `124M` scale ceiling | **Decode closed symmetrically (`V12-3`, `$0.14` H100):** Implemented symmetric fused `T=1` Triton decode kernels for **both** `Gauge-RoPE` and `Standard GQA RoPE` (`fp32` parity `1.4e-5`). Same-GPU `CUDAGraph` decode jumps to **`0.880×` (`0.922×` fused in-proj) at `16:4 B=1`, `0.918×` at `16:4 B=32`, and `0.934–0.958×` at `16:8`** vs. equally fused Triton GQA RoPE (`+7.1 µs/layer` at `16:4 B=1`). `124M / 500M`-token scale remains transparently scoped as a mechanism/systems study in Limitations. |
