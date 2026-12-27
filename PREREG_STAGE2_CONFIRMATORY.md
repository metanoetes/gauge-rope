# Pre-Registration: Stage 2 — `124M` 3-Seed `85/15` Prose+Code Confirmatory Closure (Layout C Pure-`SO(3)` vs. Exact-Twin Abelian vs. RoPE)

- **Date:** `2026-12-27`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope`
- **Governing Audit:** Approved architecture from Fresh Gemini Neon (XHigh) Area-Chair Review (`e5b5fd47`) after closing Stage 1D (`80858ce`).
- **Budget Cap:** **`~$16.00` Modal H100** (`~$0.15–$0.35` pre-flight Triton/kernel smoke + `9 × ~$1.75` = `~$15.75` for `3` arms × `3` seeds `{0, 1, 2}`). Must pass pre-flight Gate `S2-G0` before launching training, and must clear a Fresh Gemini Neon (XHigh) Stage-2 Area-Chair review before launching Stage 3 (`124M` stateful transfer).

---

## 1. Locked `124M` Architecture Trio (`12L, d=768, H=12, d_head=64`, `< 0.02%` Param Parity)

All three arms train on the exact same `85% FineWeb-Edu + 15% Python` corpus (`7,630` steps × `65,536` tok/step = `500.17M` tokens/run, `T_train = 1024`, `bf16` autocast with lossless `fp32` rotary/clock/damping params, identical `np.random.default_rng(1000 + 31 * seed)` & `2000 + 31 * seed` samplers, identical AdamW `lr = 6e-4 → 6e-5`, `wd = 0.1` excluding 1D params):

1. **`standard_rope_124m` (`123.59M`, `d_ff = 3072`):** Standard Paper-1 causal RoPE Transformer baseline (`rope_base = 10,000`).
2. **`split_abelian_twin_dekker_60_4` (`<= 123.59M`, Exact-Twin Abelian Control):**
   - `h = 0..1` (`N_VAULT = 2`): Unrotated Vault heads with **native trained-in linear Dekker decay `λ_vault = 5e-4`** (`c_v = 1..T`, zero `SO(2)` trig, zero grad).
   - `h = 2..9` (`N_ABELIAN = 8`): Pure Paper-1 Abelian `SO(2)` helical heads (`h = 2..3` hard-zero `ε = 0` for exact bandpass; `h = 4..9` learnable `ε` spanning `0.02 → 0.85`; `λ` spanning `0.0008 → 0.055`; `60+4` Dekker).
   - `h = 10..11` (`N_TWIN = 2`): **Content-Gated Per-Plane Zero-Base Abelian `SO(2)^30`** heads (`axis_proj: 768 → 2 × 30 = 60`, `std = 0.24 / sqrt(768)` matching `SO(3)`'s factor-of-2 conjugation angle scale; `Δφ_{t,p} = g_{na,t} · a_{t,p}`; cumulative commutative `cumsum(Δφ)` scan; Q/K+V/Out 2D rotary transport on `ch 0..59`; `60+4` Dekker on Q/K `ch 60..63`; raw copy on V/Out `ch 60..63`; `h = 10` hard-zero `ε = 0` + capped `λ_10 = 0.002 · sigmoid(η)` init `0.0005`; `h = 11` `ε_init = 0.65`, `λ_init = 0.025`).
   - Split-depth clocks: L0–L1 causal EMA novelty (`d_gate = 32`); L2–L11 1-float linear gate.
3. **`split_pure_so3_dekker_60_4` (`<= 123.59M`, Flagship Layout C — 100% Head-Pure Zero-Base `SO(3)⊕1`):**
   - Byte-for-byte identical `h = 0..1` Vault (`λ_vault = 5e-4`), `h = 2..9` Paper-1 Abelian `SO(2)`, split-depth clocks, `ε`/`λ` schedule, capped `λ_10 <= 0.002`, Dekker `60+4`, and raw V/Out `ch 60..63`.
   - `h = 10..11` (`N_GRADED = 2`, `n_na_blocks = 15`, `30` L2-resident quaternion chains/layer): **100% Pure Zero-Base `SO(3)⊕1`** across all `ch 0..59` (`axis_proj: 768 → 2 × 15 × 3 = 90`, `std = 0.12 / sqrt(768)`), fused conformal double-Cayley `quat_cayley2` Triton scan (`NA_LANES = 16`, Role-3 `SO(2)` trig completely bypassed). Any separation vs. `split_abelian_twin_dekker_60_4` is strictly isolated to non-commutativity `[A, B] ≠ 0`.

---

## 2. Pre-Registered Binary Pass / Kill Gates (`S2-G0` – `S2-G4`)

- **`S2-G0` (Pre-Flight Kernel & Systems Gate — MUST PASS BEFORE TRAINING):**
  - Local CPU unit tests + `torch.library.opcheck(..., test_utils="ALL")` pass for `n_na_blocks = 15` (`NA_LANES = 16`) and `vault_lambda = 5e-4` (plus backward compatibility with `n_na_blocks = 5, vault_lambda = 0.0`).
  - H100 `--mode triton-smoke` (`~$0.15–$0.35`): fwd/bwd max rel err `< 1e-5`, `T = 16k` hybrid `60 FP8 + 4 BF16` KV cosine `>= 0.999`, `bf16` prefill == decode top-1 agreement `>= 0.985`, and `split_pure_so3_dekker_60_4` compiled H100 `T = 4096` throughput `>= 0.78×` same-GPU `standard_rope_124m`.
- **`S2-G1` (Zero Non-Abelian LM/Code Tax & Clean 3-Seed Win Over RoPE):**
  - Across `3/3` seeds (`{0, 1, 2}`), `split_pure_so3_dekker_60_4` beats `standard_rope_124m` on: Combined `85/15` NLL (`0.85 * FW_5M + 0.15 * Py_All`), `5M` FineWeb NLL, `WT-103` PPL, `Python >=12`-indent NLL, and `n=64 16k Q4`.
  - Relative to `split_abelian_twin_dekker_60_4`, 3-seed mean `split_pure_so3_dekker_60_4` incurs `<= +0.005` nats on `5M` FW and `<= +0.010` nats on `Python All` (zero LM/code tax).
- **`S2-G2` (Native `16k` Long-Context & Frozen-Clock KV Recall — Zero Post-Hoc Patch):**
  - `split_pure_so3_dekker_60_4` achieves 3-seed mean `n=64 16k Q4 <= 3.65` (raw) AND native (no post-hoc `I3` patch!) `16k` frozen-clock prose balanced recall `>= 0.78` with both `overwritten >= 0.75` and `untouched >= 0.70`.
- **`S2-G3` (Spontaneous 3D Non-Abelian Holonomy on Real Prose+Code):**
  - Autopsy on Stage 2 `split_pure_so3_dekker_60_4` (`seed = 0`, `~$0.45`) confirms genuine non-Abelian geometry (`effective_rank >= 1.85`, `holonomy_deg(t=1023) >= 90°`) AND norm-preserving rank-1 Abelianization (`I2b`) degrades `5M` FW, `WT-103`, `LAMBADA`, and `Python All` simultaneously.
- **`S2-G4` (Independent Audit Before Stage 3):**
  - Save all `9` Stage 2 checkpoints cleanly to Modal volume `/cache/gauge_checkpoints/`, write audited `results/SUMMARY_STAGE2.md`, commit, and obtain `GO_STAGE_3` from a Fresh Gemini Neon (XHigh) Area-Chair Reviewer before running Stage 3 stateful transfer.
