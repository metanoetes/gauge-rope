# Pre-Registration: `v1.2` Geometric Baselines, Exact-Math Closure, & Fused Decode (`gauge-rope`)

- **Date:** `2026-12-28`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope` (builds non-destructively on `v1.1.1` @ `c7e7478`; all prior `PREREG*.md` files remain untouched)
- **Trigger:** External senior-referee audit of `v1.1` (`c7e7478`, `6.5/10`) identifying four concrete gaps:
  1. False docstring identity on `quat_cayley2` (`Cay(w/2)^2`, `[2/2] Pade`) and `"double-Cayley"` naming for the textbook $SU(2)$ Cayley / inverse-stereographic map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$.
  2. Stage-3 `v1.5` scorecard omitting preregistered Criterion 3 (`NOOP / I2b_NOOP >= 0.95`, which grokked `s0` failed at `0.289 / 0.340`) and presenting post-waiver `2/3 OOD` without explicit exploratory framing.
  3. None of the four cited closest geometric RoPE works (`LieRE`, `GeoPE`, `QuatRoPE`, `SO(3)-RoPE`) executed as matched baselines.
  4. `1.25B` GQA unfused `T=1` `CUDAGraph` decode overhead (`0.586–0.694×` RoPE) alongside the disclosed `124M / 500M`-token scale ceiling.
- **Hard Budget Cap:** **`<= $8.00` Modal H100** (`~$6.90` for 3-seed Stage-2 `124M` `GeoPE-Additive` control + `~$0.50` for Stage-4 fused `T=1` Triton decode benchmark) + **`$0` local CPU** (Stage-1 `LieRE` / `SO(3)-RoPE` / `GeoPE-Additive` / `SO(3) QK-only` 3-seed baselines).

---

## 1. Experiment V12-0 (`$0`): Exact-Math & Scorecard Governance Remediation

1. **Exact Cayley Identity & Naming:**
   - Replace `"conformal double-Cayley"`, `"[2/2] Pade"`, and `"Cay(omega/2)^2"` for `quat_cayley2` everywhere in code, tests, paper, and README with the exact mathematical identity:
     $$U(\boldsymbol{\omega}) = \mathrm{Cay}_{\mathbb{H}}\!\left(\frac{\boldsymbol{\omega}}{2}\right) = \left(1 + \frac{\boldsymbol{\omega}}{2}\right)\left(1 - \frac{\boldsymbol{\omega}}{2}\right)^{-1} = \frac{1 - \frac{1}{4}\|\boldsymbol{\omega}\|^2 + \boldsymbol{\omega}}{1 + \frac{1}{4}\|\boldsymbol{\omega}\|^2} \in SU(2),$$
     the textbook **conformal quaternion Cayley / inverse-stereographic map** ($[1/1]$ Padé approximant of $\exp(\boldsymbol{\omega})$ in $\mathbb{H}$, global Jacobian condition number $\kappa \equiv 1.0$). Note cleanly in one sentence that via the 2-to-1 double cover $\mathrm{Ad}: SU(2) \to SO(3)$, its induced 3D rotation satisfies $R(U) = \mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}]_\times / 2)^2$, placing $180^\circ$ rotations on the finite equator $\|\boldsymbol{\omega}\| = 2$ and pushing the stereographic pole to $360^\circ$ in $SO(3)$ (whereas `so5_cayley2` genuinely squares the $5\times 5$ matrix Cayley map $\mathrm{Cay}_{SO(5)}(A/2)^2$).
   - Keep the Python symbol `quat_cayley2` for backwards compatibility and add explicit `fp64` unit tests verifying both `|quat_cayley2(w) - Cay_H(w/2)| < 1e-14` and `|R(quat_cayley2(w)) - Cay_SO3([w]_x/2)^2| < 1e-14`.
2. **Complete Stage-3 `v1.5` Scorecard & Exploratory Framing:**
   - Update the Pre-Registration Audit Scorecard (`PAPER.md`, `paper/main.tex`) so the `Stage 3 v1.5` row explicitly lists **all 4 preregistered criteria** (`L96 >= 0.65`, `I2b <= 0.12`, **`NOOP / I2b_NOOP >= 0.95`**, `ΔFW, ΔPy <= 0.0500`), sets Verdict to **`FAIL → WAIVER (exploratory)`**, records **`0/2` literal Step-1 gate pass** (`s1` plateau `0.082`; `s2` `ΔFW = +0.0505` overridden by disclosed `+0.0005` waiver) AND **`s0` FAIL on `NOOP >= 0.95`** (`L96 = 0.289, L128 = 0.340`, `I2b_NOOP = 0.184 / 0.516`), so literally `0/3` seeds cleared all 4 criteria simultaneously.
   - Explicitly label Stage-3 `v1.5` as **exploratory post-waiver evidence** across Abstract, §6, §8, and README.

---

## 2. Experiment V12-1 (`$0` Local CPU): Stage-1 Geometric/Lie-Group RoPE Baselines

All four new Stage-1 arms are strictly parameter-matched (`d=64, L=2, H=4`, `~83k–87k` params, `< 1%` spread via `compute_matched_dff`), evaluated across **3 seeds (`{0, 1, 2}`)** on **`a5_compose`** (`2,500` steps) and **`a5_mqar_joint`** (`4,500` steps, `K=16/60`) under the exact Stage-1 harness:

1. **`liere_1d` (`LieRE`, Ostmeier et al., ICML 2025):** Per-head learned dense skew-symmetric generator $A_h = W_h - W_h^\top \in \mathfrak{so}(d_h)$ ($d_h = 16$, initialized to match RoPE frequency scale), applying $R_{h,t} = \exp(t A_h) \in SO(d_h)$ via `torch.matrix_exp` to $Q$ and $K$ ($q_t' = R_{h,t}^\top q_t$, $k_s' = R_{h,s}^\top k_s$).
2. **`so3_rope_static` (Static `SO(3)-RoPE` / `QuatRoPE`, Libner et al., 2026; Zhou et al., CVPR 2026):** Per-head, per-block learned static 3D rotation generator $\boldsymbol{\omega}_{\text{base},h,b} \in \mathfrak{su}(2)$, applying $G_{h,b,t} = \exp(t \boldsymbol{\omega}_{\text{base},h,b}) \in SU(2)$ via $T_{G_t^*}$ to $Q$ and $K$ only (unmodified SDPA, static 1D index $t$).
3. **`geope_additive_qkv` (Content-Gated Additive `GeoPE` / `QuatRoPE`, Yao & Yang, 2025):** Byte-for-byte identical to `graded_so2_so3_cay2_stab` (2 Abelian `SO(2)` heads + 2 Pure `SO(3)⊕1` heads, identical zero-base 3D generator projection, identical conformal step map $\tilde{\boldsymbol{\omega}}_\tau = \log\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_\tau/2)$, and identical covariant $Q/K/V/\text{Out}$ sandwich action), replacing **only** non-Abelian multiplicative path integration ($G_t = \prod_{\tau=1}^t U_\tau$) with commutative Lie-algebra addition:
   $$\boldsymbol{\Omega}_t = \sum_{\tau=1}^t \log\mathrm{Cay}_{\mathbb{H}}\!\left(\frac{\boldsymbol{\omega}_\tau}{2}\right), \qquad G_t = \exp(\boldsymbol{\Omega}_t) \in SU(2).$$
4. **`graded_so3_qk_only` (Sequential `SO(3)-RoPE` / `QuatRoPE`, $Q/K$-Only Ablation):** Byte-for-byte identical to `graded_so2_so3_cay2_stab` (same 2 Abelian + 2 Pure `SO(3)⊕1` heads AND the exact same non-Abelian multiplicative quaternion scan $G_t = U_t \cdots U_1$), applied to Role-3 **$Q$ and $K$ only** (leaving Role-3 $V$ and output unrotated) to isolate covariant Value transport.

### Pre-Registered Stage-1 Predictions
- `liere_1d`, `so3_rope_static`, and `geope_additive_qkv` are strictly commutative/order-independent in $\mathfrak{so}(d_h)$ or $\mathfrak{su}(2)$, so all three will fail non-solvable rotational $A_5$ extrapolation (`ood_L96 <= 0.15` on `a5_compose` and `a5_mqar_joint`), while `geope_additive_qkv` retains strong pure `K=60` MQAR (`>= 0.85`).
- `graded_so3_qk_only` (non-Abelian $Q/K$ without covariant $V$ transport) will degrade substantially on OOD `L=96/192` relative to full covariant `QKV+Out` `Gauge-RoPE` (`1.000` / `0.962/0.804`).

---

## 3. Experiment V12-2 (`~$6.90` Modal H100): Stage-2 `124M` `GeoPE-Additive` 3-Seed Control

### Exact Specification (`split_geope_additive_dekker_60_4`)
Closes BOTH the remaining `15` $v_0$-lane subspace confound (left open by `Conformal-Abelian`'s `0` $v_0$ lanes) AND the Stage-2 geometric-RoPE baseline question simultaneously:

- **Byte-for-byte identical** to `split_pure_so3_dekker_60_4`: `123,512,338` params (`d_ff = 3040`), `2` Vault ($\lambda_{\text{vault}}=5\times 10^{-4}$) + `8` Abelian `SO(2)` + `2` Pure 15-block `SO(3)⊕1` heads (**identical 15 invariant $v_0$ lanes + 45 3D-rotated channels**), identical `axis_proj` shape & init (`0.12 / sqrt(d)`), identical `60+4` Dekker damping, identical covariant $Q/K/V/\text{Out}$ Triton kernels (`_graded_qkv_60_4_fwd_op`, `_graded_out_64_fwd_op`).
- **Sole mathematical difference:** Replace non-Abelian left-product scan $G_t = \prod_{\tau=1}^t \mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}_\tau/2)$ with conformal Lie-algebra additive accumulation (`GeoPE` geometric mean / first-order BCH, dropping **only** the Lie commutators $[\log U_a, \log U_b]$):
  $$\tilde{\boldsymbol{\omega}}_\tau = \frac{2\arctan(\frac{1}{2}\|\boldsymbol{\omega}_\tau\|)}{\|\boldsymbol{\omega}_\tau\|}\boldsymbol{\omega}_\tau, \qquad \boldsymbol{\Omega}_t = \sum_{\tau=1}^t \tilde{\boldsymbol{\omega}}_\tau, \qquad G_t = \mathrm{quat\_exp}(\boldsymbol{\Omega}_t) \in SU(2).$$
- **Exact Single-Step & Collinear Equivalence:** At $T=1$ (or for any collinear generator sequence), `quat_exp(log_quat_cayley(w)) == quat_cayley2(w)` to `< 1e-15`, matching `Gauge-RoPE`'s per-step conformal self-damping Jacobian identically.
- **Exact Training & Audit Parity:** Trained on the exact same `85% FineWeb-Edu + 15% Python` corpus (`7,630` steps, `500.04M` tokens, seeds `{0, 1, 2}`, identical `np.random.default_rng` data samplers, AdamW `lr=6e-4 -> 6e-5`, `wd=0.1`, full Stage-2 evaluation suite).

### Pre-Registered Interpretive Outcomes (Zero Goalpost-Moving)
- **Outcome V12-2A (`GeoPE-Additive` matches `Gauge-RoPE` within `<= 0.003` nats on `FW 5M` and `<= 0.015` nats on `Py >=12-ind`):** Report honestly that at `124M / 500M` tokens, the from-scratch arm-level LM advantage over `Conformal-Abelian` (`-0.0687`) and `RoPE` (`-0.0227`) is driven primarily by the `(1+3)` invariant-$v_0$ split + 3D sphere embedding (`GeoPE`-style), while the causal non-Abelian commutator effect in `124M` pretraining is bounded by the `+0.0082`-nat paired recovery gap (`R1 − R0`) plus $\mathsf{NC}^1$ state tracking (Stages 1 & 3).
- **Outcome V12-2B (`Gauge-RoPE` beats `GeoPE-Additive` on `3/3` seeds by `>= 0.005` nats on `FW 5M` and/or `>= 0.020` nats on `Py >=12-ind`):** Establishes from scratch — with zero $v_0$-lane confound and zero conformal-parameterization confound — that non-commutative path integration alone drives a reproducible `124M` LM/code improvement.
- **Outcome V12-2C (Intermediate / mixed, e.g., `0.003–0.005` nats or `2/3` seeds):** Report exact per-seed values and differences verbatim without claiming a sweep.

---

## 4. Experiment V12-3 (`~$0.50` Modal H100): Stage-4 Fused `T=1` Triton Decode Kernel (`1.17B` / `1.22B` GQA)

- Replace the ~45 eager PyTorch `T=1` decode ops + `BLOCK_T=32` prefill kernels + `index_copy_` cache scatters in `GradedGaugeGQAAttention128.forward_with_kv_cache` with two specialized `T=1` Triton decode kernels:
  1. `_graded_gqa128_decode_step_qkv_kernel`: fuses EMA update, novelty gate, clock increment, Dekker split, `quat_cayley2`, `quat_mul` + `quat_normalize`, Q/K/V role rotations, and direct in-place `k_cache`/`v_cache` scatter at `pos_tensor` (zero intermediate KV allocation, zero host sync, 100% identical `state_dict`).
  2. `_graded_gqa128_decode_out_kernel`: specialized `T=1` output un-rotation reading `clock_state` and `gl_state` directly.
- **Pre-Flight Parity Gate:** `fp32` `T=1` fused Triton decode must match exact parallel prefill and existing PyTorch `T=1` reference to `< 1e-5` relative error on GPU for both `16:4` and `16:8` GQA.
- **Reporting:** Report same-GPU H100 `CUDAGraph` `T=1` decode (`KV=4096`, `B=1` & `B=32`) for both unfused (`v1.1`) and fused (`v1.2`) alongside `standard_gqa_rope`, regardless of final speedup ratio.

---

## 5. Pre-Flight Verification Before Launching Any Run
1. `pytest -q tests/` passes 100%, including new `tests/test_v12_geometric_closure.py` verifying:
   - Exact `fp64` identities `quat_cayley2(w) == Cay_H(w/2)`, `R(quat_cayley2(w)) == Cay_SO3([w]_x/2)^2`, and `quat_exp(log_quat_cayley(w)) == quat_cayley2(w)` (plus smooth zero-grad at `w = 0`),
   - Causality, parameter matching, and gradient flow for all 4 Stage-1 geometric RoPE baselines (`liere_1d`, `so3_rope_static`, `geope_additive_qkv`, `graded_so3_qk_only`),
   - Exact `123,512,338` param parity (`d_ff = 3040`), single-step equivalence to `SO(3)`, non-commutative divergence at `T >= 2`, write-once KV-cache prefill == `T=1` decode parity, and backward gradient flow for `split_geope_additive_dekker_60_4`.
2. Commit `PREREG_V12_GEOMETRIC_CLOSURE.md` and pre-flight tested code BEFORE launching Stage-1 or Modal H100 runs.
