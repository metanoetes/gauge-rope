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

---

## 4. Third Independent Research Evaluation (`v1.2` @ `44f1fc9`) & `v1.3` Mechanistic, Factorial, & Theoretical Closure

- **Reviewed Release:** `metanoetes/gauge-rope` `v1.2` (`44f1fc9`, `2026-12-28`)
- **Evaluation:** Hands-on independent review with full independent NumPy verification (`8.88e-16` relative holonomy, `1.31e-10` finite-diff adjoint), independent matched 2,500-step synthetic replication (`99.41%` vs. `0.98%` Q/K-only at `L=192`), constructive `Q/K`-only $A_5$ counterexample, 15-run `124M` log reanalysis, and code-level audit (`gauge_rope_review.ipynb`).
- **Score & Verdict:** **`7.0 / 10` — Borderline Weak Accept** (Originality `8`, Math `8`, Rigor `7.5`, Empirical `7`, Engineering `9`, Reproducibility `9`, Theoretical Interpretation `5.5`, Writing `6`).

### Concrete Technical, Theoretical, & Empirical Issues Identified in `v1.2`
1. **Overclaimed expressive necessity of covariant Value transport (`Q/K`-only):** Reviewer constructed an explicit 3-head `Q/K`-only $SO(3)$ network with hard-coded icosahedral generators that represents $A_5$ via $O(1/L)$ softmax-weight perturbations against a uniform reference head (zero Value rotation), proving covariant $V$ is a **learnability / readout inductive bias**, not an absolute expressive impossibility.
2. **Recovery code mismatch (`I2a` vs. `I2b`), declining trajectory, and `p < 1e-4`:** `modal_v11_recovery.py` line 391 ran `so3_mode="rank1_proj"` = **`I2a`** (shock `+0.1016`, `91.29%` healed, not `I2b` `92.13%`), the `1.31M` monitoring gap declined monotonically across all 4 checkpoints (`+0.01223 → +0.00997 → +0.00870 → +0.00833`) so convergence remained open, and `B=2,000` chunk resamples measure fixed-weight uncertainty (`p < 5e-4`, paired with `n=3` sign test `p=0.25`).
3. **What `GeoPE-Additive` isolates:** $\exp(A+B)\exp(-A) \neq \exp(B)$ (`62.35°` 1-step suffix departure on perpendicular $90^\circ$ rotations), conflating shared-prefix cancellation with within-interval non-commutativity.
4. **Stage-2 missing controls:** Needed a **`124M` non-Abelian `Q/K`-only** arm (to test whether Value rotation drives the LM gain or the `-19.01 pp` `16k` untouched recall trade-off), an **equal-wall-time `Standard RoPE`** arm, and **0-step unadapted retrieval** alongside transparent renaming of the 400-step eval (`98.87%` trainable).
5. **Single-layer ADE vs. multilayer $S_5 \cong A_5 \rtimes C_2$, conditional $\mathsf{TC}^0 \neq \mathsf{NC}^1$, generator mismatch (`a5_compose` vs. `s5_swap`), & Fig 2A $S_5$ attribution (`gdn_attn_head` vs. `GDN+NoPE`).**
6. **Missing Stage-1 mechanistic autopsy & modern baselines:** Requested inspecting learned $A_5$ generator matrices, running `DeltaProduct(2)+NoPE` and `PaTH Attention`, and expanding Related Work with **PaTH Attention** (Yang et al., NeurIPS 2025), **Godavarti (2026)** (`arXiv:2606.24975`), and **Lie-SSMs** (Jia, 2026, `arXiv:2610.00329`).
7. **Writing & scope focus:** Abstract overstuffed; exploratory Stage-3 (`v1.4/v1.5`) diluted the centerpiece mechanism discovery.

### Point-by-Point `v1.3` Closure Matrix ([PREREG_V13_MECHANISTIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V13_MECHANISTIC_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/results/SUMMARY_V13_MECHANISTIC_CLOSURE.md))
| `v1.2` Review Critique | `v1.3` Action & Verified Outcome |
| :--- | :--- |
| Learned $A_5$ generator inspection & `Q/K`-only necessity overclaim (`V13-B1`) | **Mechanistic Discovery (`$0` CPU, matched `2,500`-step protocol):** *Both* `Gauge-RoPE` (`L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) spontaneously discover the exact 60-element icosahedral irrep $\rho_+: A_5 \hookrightarrow SO(3)$ (`0.31°` / `0.60°` mean error, **`3,600/3,600` exact Cayley products on `6/6` runs**, dispersion `≤ 0.05°`). Autopsy proves `Q/K`-only fails via a **Sharpness-vs-Readout antagonism** (`START` mass `22% → 3%`, logit margin `+7.2 → -14.4`) whereas covariant $V$ anchors `START` (`91% → 45%`, margin `+11.3 → +7.9`). Reframed cleanly as an optimization/readout inductive bias crediting the constructive counterexample. |
| `GeoPE-Additive` prefix-cancellation confound (`V13-B2`) | **Closed at BOTH Stage 1 & Stage 2:** Exact $O(T^2)$ prefix-canceling `pairwise_additive_qkv` collapses on $A_5$ (`0.018 / 0.014`), proving within-interval non-commutativity is essential for $A_5$. At Stage 2 (`T=64` on identical learned $\boldsymbol{\omega}_t$, `3/3` seeds), pure within-interval commutators contribute **`+0.0060` (`17.5%`) on FineWeb** and **`+0.0140` (`31.3%`; `40.8%` on `s0`) on Python**, while exact shared-prefix cancellation contributes `+0.0286` (`82.5%`) / `+0.0270` (`68.7%`). |
| Missing `DeltaProduct(2)+NoPE`, `PaTH`, `GDN+NoPE` on $S_5$, & generator control (`V13-B3`) | **Executed (`48` new matched Stage-1 runs, `162` total):** `path_attn_qk` (`PaTH`) collapses (`0.018 / 0.020`); `deltaproduct2_nope_head` reaches `0.833` on $A_5$ `L96` yet decays to `0.302` at `L192` (`1.000 / 0.961` on $S_5$); `gdn_nope_head` hits `1.000 / 0.965` on $S_5$ (fixing prior attribution). On order-2 `a5_double_swap`, `DeltaProduct(2)+NoPE` layer hybrid jumps to `0.920` (`L96`) / `0.503` (`L192`) while `Gauge-RoPE` (`0.018`) stalls before the $180^\circ$ ($\|\boldsymbol{\omega}\|=2$) Cayley equator — transparently validating generator-geometry alignment! |
| Missing `124M` `SO(3) Q/K-only` & equal-wall-time RoPE (`V13-C1/C3`) | **Outcome `C1-B` Breakthrough (`$13.84` H100 total):** Byte-identical `123,510,802`-param **`SO(3) Q/K-only`** matches full `Gauge-RoPE` on LM (`FW 5M` `3.5090` vs. `3.5099`; `Py All` `1.6343`; sweeps `GeoPE-Additive` `3/3` by `-0.0324` FW / `-0.0775` Py≥12) while **recovering `+11.2 pp` of `16k` untouched recall** (`0.750` raw / `0.896` `+vm`; `0.789` raw balanced — clearing `0.78` zero-patch!), yielding a clean hybrid head-allocation law. Equal-wall-time `RoPE` (`8,754` steps) edges `FW 5M` (`3.4980`) while trailing both $SO(3)$ arms on `WT-103`, `Py ≥12-ind`, and `16k` extrapolation (`6.370` raw / `3.814` YaRN vs. `3.527–3.544`). |
| Unadapted retrieval & `98.87%` adaptation transparency (`V13-C2`) | Renamed 400-step eval **"frozen-clock backbone adaptation (`98.87%` trainable)"**; ran 0-step unadapted zero-shot + 3-shot eval across all 18 checkpoints (`4k` raw: `SO(3) Q/K-only` leads `0.328/0.250` vs. `RoPE` `0.000`; `16k` unadapted `0.00–0.03` across all 6 `124M` arms). |
| `I2a` vs. `I2b` recovery bug, declining trajectory, `p < 1e-4`, missing citations, & narrative bloat (`V13-0`) | Fixed `I2a` (`91.29%` healed), removed "converged/irreducible" claims, reported `B=2,000` fixed-weight `p < 5e-4` + `n=3` sign test `p=0.25`, added **PaTH**, **Godavarti (2026)**, and **Lie-SSMs**, clarified multilayer $S_5 \cong A_5 \rtimes C_2$ & conditional $\mathsf{TC}^0 \neq \mathsf{NC}^1$, trimmed Abstract ~40%, and moved exploratory Stage-3 (`v1.4/v1.5`) & full Pre-Reg Scorecard to Appendices C & D. |

---

## 5. Fourth Independent Research Evaluation (`v1.3` @ `49d5c1e`) & `v1.4` Causal Readout, Drift, & 4-Role Hybrid Closure

- **Reviewed Release:** `metanoetes/gauge-rope` `v1.3` (`49d5c1e`, `2026-12-28`)
- **Evaluation:** Independent recalculation of all new `v1.3` results, generator group-closure enumeration, triangle-inequality analysis of nearest-neighbor Cayley accuracy, and an independent repeated-generator stress calculation (`gauge_rope_v13_review.ipynb`).
- **Score & Verdict:** **`7.5 / 10` — Weak Accept** (Originality `8.5`, Math `8`, Rigor `8.5`, Empirical `7.5`, Engineering `9`, Reproducibility `9`, Theoretical Interpretation `7`, Writing `7`). Highlighted the discovery that *both* `Gauge-RoPE` and `SO(3) Q/K-only` learn the icosahedral representation as the centerpiece finding and recommended recentering the manuscript around it.

### Concrete Critiques, Gaps, & Reporting Discrepancies Identified in `v1.3`
1. **Causality of readout collapse not yet proven by intervention:** Attention diagnostics supported the readout explanation, but two decisive experiments were missing: (a) directly decoding the accumulated rotations before attention on `Q/K-only` when its classifier fails, and (b) independently intervening on the accumulated rotations vs. frozen downstream readout (`exact_sub` and cross-swap).
2. **"Exact" learned group overstatement & long-horizon drift:** Because distinct elements of $I_{60}$ are separated by $\ge 72^\circ$, the triangle inequality guarantees `3,600/3,600` nearest-neighbor Cayley hits whenever $\max_g \epsilon < 12^\circ$. Furthermore, using the extracted seed-1 mean order-3 generator ($119.624^\circ$), applying $R^{192}$ drifts by $64 \times 1.127^\circ = 72.13^\circ$ (closer to a wrong element than identity). Requested live stress tests through `L = 4096` (repeated generators & alternating inverses) and replacing learned generators with exact aligned generators to separate angular drift from `START`-mass dilution (distinguishing norm preservation of $T_{G_t}$ from $\alpha_{t,0}$ magnitude, and reporting two-head vs. best-head `START` mass).
3. **"Head-allocation law" premature without training the unified 4-role hybrid:** Requested training a single unified model combining Vault, Abelian, Slow `SO(3) QKV`, and Fast `SO(3) Q/K-only` heads.
4. **Stage-2 `T=64` 3-operator confound & cocycle consistency:** `forward_124m_short_operator_diagnostic` recomputed rotations from modified activations after Layer 0, confounding upstream stream divergence; additionally `pairwise_additive` violates cocycle composition $G_{t,s}G_{s,r}=G_{t,r}$.
5. **Missing Table 2 Static & Dynamic YaRN adapted `16k` retrieval, omitted `PaTH`/`DeltaProduct(2)` joint `A5+MQAR` runs, `PREREG_V13` written double-swap erratum, and Appendix E Stage-1 hyperparameter mismatch (`batch 128, lr 3e-3` vs. executed `batch 64, lr 3.5e-3`).**

### Point-by-Point `v1.4` Closure Matrix ([PREREG_V14_CAUSAL_READOUT_CLOSURE.md](PREREG_V14_CAUSAL_READOUT_CLOSURE.md), [SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md))
| `v1.3` Review Critique | `v1.4` Action & Verified Outcome |
| :--- | :--- |
| Directly decode accumulated rotations before attention (`V14-M1`, `$0` CPU) | **`PASS (3/3)`:** On `SO(3) Q/K-only`, where live classifier collapses (`99.9% → 22.7% → 1.8% → 1.6%` at `L=16..192`), an `L=16`-calibrated frozen pre-attention linear probe decodes Layer-0 holonomy at **`100.0%` through `L=512`** (`99.5%` at `L=1024`, `96.9%` at `L=2048`, `72.4%` at `L=4096`), and `Gauge-RoPE`'s pre-attention probe stays **`100.0%` at `L=4096`**. |
| Intervene independently on rotations vs. frozen readout (`V14-M2`, `$0` CPU) | **`PASS (3/3)` Double Dissociation:** Injecting `0.000°` exact $I_{60}$ generators into `Q/K-only` gives **`0.00 pp` recovery** (`1.56%` vs `1.56%` at `L=192`); cross-swapping `Q/K-only`'s *own imperfect learned rotations* (`6.49°` err) into `Gauge-RoPE`'s frozen covariant readout yields **`99.74%` at `L=192`** (`3/3` seeds)! Bonus algebraic discovery: `Q/K-only` `s2` spontaneously learned *both* outer-automorphism irreps $\rho_-$ (`144°`) and $\rho_+$ (`72°`) inside Layer 0. |
| Characterize long-horizon drift through `L=4096` & separate drift vs. dilution (`V14-M3`, `$0` CPU) | **Three-Regime Phase Diagram Verified:** Random words drift diffusively as $0.73\sqrt{L/16}$ (`11.7°` at `L=4096`), and `Gauge-RoPE (live)` matches `exact_sub_aligned` (`0.000°`) within `<1 pp` (`79.5% vs 80.4%` at `L=512`; `5.7% vs 6.3%` at `L=4096`), proving `>98%` of random-word decay past `L=192` is softmax `START` dilution ($\alpha_{t,0}: 90.2\% \to 3.6\%$). Structured repetition drifts ballistically as $O(L)$: live `repeat_order3` crashes to `43.5%` (`L192`, `37.2°`) / `1.9%` (`L510`) and live pure `g_3^{192}` fails `2/3` seeds — rescued **`+55.2 / +72.0 pp`** (`98.7% / 73.9%`) by exact generators (and `+49.2 pp` `repeat_order5`, `+34.4 pp` `alt_inverse`, `+21.7 pp` `periodic_comm` at `L~512`). |
| Complete omitted `PaTH`/`DeltaProduct(2)` joint `A5+MQAR` + Stage-1 4-role hybrid (`V14-M4`, `$0` CPU) | **Completed (`6,000` steps, `3` seeds):** `path_attn_qk` (`0.093/0.040`) and `deltaproduct2_nope_head` (`0.103/0.050`) collapse on joint $A_5$+MQAR; `deltaproduct2_nope_layer` reaches `0.733/0.469` (trails `Gauge-RoPE` `0.962/0.804` and `graded_124m_pure_na` `0.901/0.712`). Stage-1 `graded_4role_hybrid` solves `a5_compose` (`L192 = 0.988`, `3/3`) and reaches `0.995` pure MQAR + `0.995` joint `K60 L96` on `s2`, with higher seed variance (`0.576 ± 0.423`) from halving `QKV` heads. |
| Train the unified `124M` 4-role hybrid (`V14-C1`, `\$5.47` H100) | **Outcome `V14-C1A` (with honest caveat):** Byte-identical `123,510,802`-param `split_4role_so3_hybrid_dekker_60_4` (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, GPU `fp32` Triton parity `1.23e-6`) matches `FW 5M` (`3.5115` vs `3.5099/3.5090`), sets the **best `Py >=12-ind` (`2.8582`) across all 8 conditions**, preserves isotropic 3D rotation (`slow_jk/i = 1.025`), and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`, highest non-RoPE arm)** over `Gauge-RoPE`, while transparently disclosing lower seed-2 overwritten recall (`0.500/0.445`, balanced `0.755/0.785` vs `Q/K-only` `0.789/0.839`). |
| Unconfound Stage-2 `T=64` diagnostic & qualify cocycle consistency (`V14-C2`, `\$0.44` H100) | **Verified:** Frozen-stream all-layer (`18.2%` FW / `29.8%` Py) and single-layer-at-a-time sum (`21.1%` FW / `28.9%` Py) reproduce the end-to-end split (`17.5% / 31.3%`), with **`>95%` of Python `s0, s1` sensitivity in Layer 0 alone** (zero upstream confound). Explicitly qualified that `pairwise_additive` also violates cocycle composition $G_{t,s}G_{s,r}=G_{t,r}$, so within-interval deltas measure joint non-commutativity + transport consistency. |
| All 5 `V14-0` errata, YaRN Table 2 inclusion, & manuscript recentering | **All 5 fixed:** Recentered Title/Abstract/Section 4 around representation-vs-readout & 3-regime drift/dilution; replaced "exact" with "sub-degree approximate" + `<12°` threshold; reported both best-block-head and two-head-avg `START` mass; added adapted `16k` Static YaRN (`94.9%/95.6%` bal) and Dynamic YaRN (`63.3%/64.8%` bal) into main Table 3 & Fig 4C; documented formal `PREREG_V13` double-swap prose erratum (`tasks.py` committed at `e00acf1` generated full 60-element $A_5$); fixed Appendix E (`batch 64`, `lr_max 3.5e-3`); framed 4-role split as the *role-specialization hypothesis*. |
