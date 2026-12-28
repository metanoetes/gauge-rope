# Pre-Registration: `v1.1` Mechanism & Referee-Proofing Closure (`gauge-rope`)

- **Date:** `2026-12-27`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope` (builds non-destructively on `v1.0` @ `70c1cee`; all prior `PREREG*.md` files remain untouched)
- **Trigger:** External senior-referee audit ([REFEREE_REPORT.md](file:///Users/peterwei/wokshop/gauge-rope/REFEREE_REPORT.md), `6.0/10` borderline reject)
- **Budget Cap:** **`<= $9.50` Modal H100** (`~$6.50–$7.00` for 3-seed Conformal-Abelian `124M` + `~$1.50–$2.00` for 3-seed Random-Axis `I2b` & Paired `+1,000`-step Recovery) + **`$0` local CPU** (Stage-1 Larmor-collapse & CoPE baselines).

---

## 1. Experiment V11-1 (`$0` CPU): Stage-1 Larmor-Collapse & CoPE Head-to-Head Ablations

All Stage-1 arms remain strictly parameter-matched (`d=64, L=2, H=4`, `~81k–83k` params, `< 0.5%` spread), evaluated across **3 seeds (`{0, 1, 2}`)** on `a5_compose` (`2,500` steps) and `a5_mqar_joint` (`4,500` steps, `K=16/60`, exact same evaluation harness as Stage 1):

1. **`graded_so2_so3_cay2_larmor` (Remark 1 Empirical Test):** Byte-for-byte identical to `graded_so2_so3_cay2` (head-graded 2 Abelian `SO(2)` + 2 `SO(3)⊕1` heads), EXCEPT adding a fixed positional base angular vector $\boldsymbol{\omega}_{\text{base}} = (g_{\text{na},t} \cdot \theta_b,\; 0,\; 0)$ along the quaternion $i$-axis on every `SO(3)` block using geometric RoPE frequencies $\theta_b = 10000^{-2b/d_{\text{head}}}$ (matching Paper 1's non-zero base frequency).
   - **Pre-Registered Prediction (Remark 1):** Fixed $\boldsymbol{\omega}_{\text{base}} \neq \mathbf{0}$ induces Larmor precession and rotating-wave averaging of orthogonal $(j, k)$ components, materially degrading `a5_compose` OOD `L=96/192` and `a5_mqar_joint` OOD `L=96` relative to zero-base `graded_so2_so3_cay2` (`1.000` / `0.962/0.804`).
2. **`cope_baseline` (Golovneva et al., NeurIPS 2024):** Parameter-matched Contextual Position Embedding baseline: per-head content gates $g_{ij} = \sigma(q_i^\top k_j / \sqrt{d_h})$, reverse-cumulative causal positions $p_{ij} = \sum_{k=j}^{i} g_{ik}$ clipped to $[0, p_{\max}]$, linear interpolation into learned per-head position embeddings $e[p_{ij}]$ added to attention logits ($O(T^2)$ logit bias, incompatible with unmodified SDPA).
   - **Pre-Registered Prediction:** Because CoPE is commutative 1D scalar positional indexing, it cannot extrapolate non-solvable rotational $A_5$ beyond training length (`ood_L96 <= 0.15` on `a5_compose` and `a5_mqar_joint`).

---

## 2. Experiment V11-2 (`~$6.75` H100): Conformal-Abelian `SO(2)^30` 3-Seed Control

### Exact Mathematical Specification (`split_conformal_abelian_dekker_60_4`)
To isolate **non-Abelian geometry ($[A, B] \neq 0$)** from **conformal double-Cayley parameterization (`quat_cayley2` self-damping)** at the Stage-2 `124M` pretraining arm level:

- **Byte-for-byte identical** to `split_abelian_twin_dekker_60_4` (`123,529,234` params, `d_ff = 3056`, `-0.047%` vs. `standard_rope_124m`, `2` Vault $\lambda_{\text{vault}}=5\times 10^{-4}$ + `8` Abelian `SO(2)` + `2` Role-3 `SO(2)^{30}` heads, split-depth L0–L1 EMA / L2–L11 linear clocks, `60+4` Dekker damping, capped $\lambda_{10} \le 0.002$).
- **Exact 1D Conformal Double-Cayley Step Map:** On each of the `30` Role-3 `SO(2)` planes, compute the raw generator $\omega_{t,p} = g_{\text{na},t} \cdot a_{t,p}$ and apply the exact 1D restriction of `quat_cayley2` under conjugation $T_U(v) = U v U^*$:
  $$\Delta\phi_{t,p} = 4\arctan\!\left(\frac{\omega_{t,p}}{2}\right) \in (-2\pi, 2\pi), \qquad \frac{\partial \Delta\phi_{t,p}}{\partial \omega_{t,p}} = \frac{2}{1 + \frac{1}{4}\omega_{t,p}^2}, \qquad \phi_{t,p} = \sum_{s=1}^{t} \Delta\phi_{s,p}.$$
- **Exact Initialization Parity:** `axis_proj` initialized with $\text{std} = 0.12\sqrt{2} / \sqrt{d_{\text{model}}}$, matching:
  1. `SO(3)`'s exact transverse generator variance ($\frac{2}{3} \cdot 3 \cdot 0.12^2 = 2 \cdot 0.12^2$),
  2. `Exact-Twin`'s exact initial angular step scale ($\Delta\phi \approx 2\omega \implies \text{std} = 0.24\sqrt{2}/\sqrt{d_{\text{model}}}$), and
  3. `quat_cayley2`'s exact rational self-damping Jacobian $O(1/(1 + \omega^2/4))$.
- **Exact Training & Audit Parity:** Trained on the exact same `85% FineWeb-Edu + 15% Python` corpus (`7,630` steps, `500.04M` tokens, identical seeds `{0, 1, 2}`, identical `np.random.default_rng` data samplers, AdamW `lr=6e-4 -> 6e-5`, `wd=0.1`, full Stage-2 evaluation suite).

### Pre-Registered Interpretive Outcomes (No Goalpost-Moving)
- **Outcome V11-2A (Pure Parameterization Win):** `Conformal-Abelian` eliminates `Twin s1` aliasing AND matches/beats `SO(3)` (`FW 5M <= 3.513` and `Py >=12-ind <= 2.875` mean across 3 seeds).
  - *Required Reporting:* Conclude honestly that Stage-2's `124M` pretraining gain over `Exact-Twin` was driven by conformal double-Cayley self-damping rather than 3D non-commutativity, restricting the non-Abelian claim strictly to $\mathsf{NC}^1$ state tracking (Stages 1 & 3) and post-hoc 3D reliance (`I2b`).
- **Outcome V11-2B (Dual Contribution — Parameterization + Geometry):** `Conformal-Abelian` eliminates `Twin s1` aliasing (`FW 5M SD <= 0.015`, beats linear `Exact-Twin` mean), YET `SO(3)` still beats `Conformal-Abelian` on `3/3` seeds on `FW 5M` (margin `>= 0.008` nats) and/or `Py >=12-ind` (margin `>= 0.025` nats).
  - *Required Reporting:* Report exact quantitative decomposition: how many nats came from `cayley2` self-damping (`Exact-Twin -> Conformal-Abelian`) vs. residual 3D non-Abelian / `(1+3)` geometry (`Conformal-Abelian -> SO(3)`).
- **Outcome V11-2C (Mixed / Ambiguous):** Any intermediate result (e.g., `2/3` seeds or `< 0.008` nats separation) is reported verbatim with exact per-seed differences and paired CIs, explicitly stating that Stage-2 arm-level LM differences between `SO(3)` and `Conformal-Abelian` are within noise or partial.

---

## 3. Experiment V11-3 (`~$1.55` H100): Random-Axis `I2b` & Paired `+1,000`-Step `I2b` Recovery

Executed across **all 3 saved Stage-2 `split_pure_so3_dekker_60_4` checkpoints (`s0, s1, s2`)** on `/cache/gauge_checkpoints/`:

### Part 3A — Zero-Retrain Random-Axis `I2b` Control (`3` seeds × `3` random axis draws)
- For each seed `s ∈ {0, 1, 2}` and draw `r ∈ {0, 1, 2}` (`torch.Generator().manual_seed(9000 + 100*s + r)`), draw i.i.d. uniform unit axes $\mathbf{u}_{\text{rand}} \in S^2$ per `(layer, head, block)` and evaluate norm-preserving rank-1 Abelianization `I2b_rand` on `FW 5M`, `WT-103`, `LAMBADA`, `Py All`, `Py >=12-ind`, and `doc16k_n64 Q4` (raw).
- Directly compares optimal SVD principal axis $\mathbf{u}_1$ (`I2b_u1`) against random fixed axes (`I2b_rand`).

### Part 3B — Paired `+1,000`-Step Recovery (`R1_1d_recover` vs. `R0_so3_cont`, `3` seeds)
Starting from the exact same saved `7,630`-step `split_pure_so3_dekker_60_4` checkpoint (`s ∈ {0, 1, 2}`), run two paired `+1,000`-step (`65.54M`-token) continuations on `85% FineWeb-Edu + 15% Python` training shards (fresh deterministic sampler seeds `7000 + 31*s` / `8000 + 31*s`, `lr = 6e-5` with 50-step linear warmup → cosine `2e-5`, `wd = 0.1`):
1. **`R0_so3_cont` (Un-ablated `SO(3)` Continuation):** Standard full 3D `SO(3)⊕1` forward/backward.
2. **`R1_1d_recover` (Frozen-`u1` 1D-Abelian Recovery):** Every Role-3 block generator $\boldsymbol{\omega}_t \in \mathbb{R}^3$ is hard-projected onto its frozen calibrated SVD principal axis $\mathbf{u}_1$ via smooth projection $\boldsymbol{\omega}_{t,\text{1D}} = (\boldsymbol{\omega}_t \cdot \mathbf{u}_1)\mathbf{u}_1$ (`u1` frozen, zero grad). This locks Role-3 strictly inside the 1D commutative subgroup $SO(2)_{\mathbf{u}_1} \subset SO(3)$ while holding **all 15 invariant $v_0$ lanes**, **exact `quat_cayley2`**, **exact parameter count**, and **full-model trainability** 100% identical to `R0_so3_cont`.

### Pre-Registered Interpretive Outcomes
- Report exact **step-0 zero-shot shock** (`I2a` & `I2b`), **step-250 / 500 / 1,000 recovery trajectory**, **recovery fraction**, and **final persistent gap** $\Delta_{\text{rec}} = \text{NLL}(R1_{1000}) - \text{NLL}(R0_{1000})$ across all 3 seeds on `FW 5M`, `WT-103`, `LAMBADA`, `Py All`, `Py >=12-ind`, and `doc16k Q4` (raw) + paired bootstrap 95% CIs across the `4,882` `FW 5M` 1k-token chunks and `64` `doc16k` documents!
  - If $\Delta_{\text{rec}}$ heals to `<= 0.003` nats on `FW 5M`, report honestly that the `+0.1124`-nat `I2b` drop is primarily **zero-shot feature-entanglement / distribution shift** rather than irreversible 3D LM capacity loss.
  - If $\Delta_{\text{rec}} > 0$ persists cleanly across `3/3` seeds after `1,000` full-model adaptation steps (despite identical `v_0` lanes and identical `quat_cayley2`), report the exact persistent 3D representational gap alongside the healed distribution-shift fraction!

---

## 4. Pre-Flight Gates Before Launching H100 Jobs

Before any GPU dollar is spent:
1. Local CPU unit tests pass (`pytest -q tests/`), including new tests verifying:
   - `split_conformal_abelian_dekker_60_4` matches `quat_cayley2((0, 0, w))` + `parallel_quat_scan` + `quat_act_so3` on the `(x, y)` plane to `< 1e-6`,
   - Exact parameter parity (`123,529,234`, identical to `Exact-Twin`, `< 0.05%` below `standard_rope_124m`),
   - Exact write-once KV-cache prefill == `T=1` decode parity (`< 1e-5` in `fp32`),
   - Exact rank-1 frozen-`u1` recovery wrapper gradient flow (`u1` receives zero grad; `axis_proj` receives non-zero grad strictly along `u1`; `omega_1d × u1 == 0` identically),
   - Exact Stage-1 `cope_baseline` and `graded_so2_so3_cay2_larmor` causality & parameter matching.
2. Commit `REFEREE_REPORT.md` and `PREREG_V11_MECHANISM_CLOSURE.md` BEFORE launching Modal GPU jobs.
