# Pre-Registration: Option 2 Staged Execution — Wave 4A (`v1.4` Seed-0 Controls) & Wave 4C (`1.25B` GQA `d_head=128` Systems Bench)

- **Date:** `2026-12-27`
- **Amends / Builds On:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.4.md) (`63f68e7`), audited by Fresh `Gemini Neon (XHigh)` reviewers `0e0c121a` and `d5726efb`
- **Budget Cap (Option 2):** `~$3.30` expected, **`$4.00` hard cap** — strictly staged BEFORE deciding on Wave 4B (`$19.03`, Seeds `1, 2`) vs. portfolio alternatives (`helical-mrope` Stage 8).
- **Zero-Retune Rule:** `v1.4` hyperparameters (`lr_max=1.2e-4`, `wd=0.01`, `w_kl=0.25 -> 1.60` linearly over steps `1601..3000`, deterministic `50/50` FW/Py `fp32` KL, `noop_episode_prob=0.05`, `3,000` steps) are **FROZEN UNTOUCHED**.

---

## 1. Wave 4A: Seed-0 `v1.4` Controls (`6` Parallel H100 Jobs, `~$2.66`)

Completes the exact apples-to-apples `3-arm × 2-suite + scratch` Seed-0 matrix alongside `stage3_v14_step_c_diag_s0.json`:
1. **Pretrained `split_abelian_twin_dekker_60_4` (`s0`):** `py_a5_dict` and `english_a5_ledger` v2 (exact untouched `v1.4`).
2. **Pretrained `standard_rope_124m` (`s0`):** `py_a5_dict` and `english_a5_ledger` v2 (exact untouched `v1.4`).
3. **Matched `3,000`-step `random_init SO(3)` (`s0`):** `py_a5_dict` and `english_a5_ledger` v2 (`lr_max=3e-4`, `wd=0.01`, `w_kl=0.0`, `noop_episode_prob=0.05` — strongest non-strawman scratch baseline).

### Binary Gates (`G-4A.1` – `G-4A.4`)
- **`G-4A.1` (Non-Strawman ID):** `Exact-Twin L16 >= 0.75` (`py_a5_dict`) and `>= 0.40` (`english_a5_ledger` v2); `RoPE L16 >= 0.55` (`py_a5_dict`).
- **`G-4A.2` (OOD Margin):** `SO(3)` (`stage3_v14_step_c_diag_s0.json`) beats BOTH Twin and RoPE by **`>= +50 pp`** (`L=96/128/192`) on `py_a5_dict` and **`>= +35 pp`** (`L=96/128/192`) on `english_a5_ledger` v2, with Twin/RoPE near `1/16 = 6.25%` chance at `L >= 96`.
- **`G-4A.3` (Forgetting Parity):** Twin and RoPE also achieve `ΔFW <= +0.05` and `ΔPy <= +0.05`.
- **`G-4A.4` (Scratch Framing Audit):** Inspect `random_init SO(3)` at `L96`: `<= 0.20` preserves the pretraining-transfer headline; `>= 0.50` flags reframing to low-forgetting capability acquisition (`< +0.035` nats vs. scratch LM collapse).

---

## 2. Wave 4C: Stage 4 `1.25B` GQA (`d_head = 128`) H100 Systems & `64k` Precision Bench (`~$0.30–$0.80`)

- **Primary Backbone (Exact Paper-1 `modal_gqa_v21_bench.py` match):** `24` layers, `d_model = 2048`, `H_q = 16`, `H_kv = 4` (`4:1` GQA), `d_head = 128`, SwiGLU `d_ff % 16 == 0` (`param_match=True`, `< 0.05%` spread vs. `standard_gqa_rope`), role split **`1` Vault (`λ=5e-4`) + `2` Abelian `SO(2)` + `1` Pure 31-block `SO(3)⊕1` KV group** (shared `(G_t, c_t)` per GQA group for exact relative gauge invariance!).
- **Secondary Diagnostic Row (2-Timescale `SO(3)` GQA):** Same `24L, d=2048, H_q=16, d_head=128` with `H_kv = 8` (`2:1` GQA: `1` Vault + `5` Abelian + `2` Pure 31-block `SO(3)⊕1` KV groups).
- **Kernel Hygiene (`PREFLIGHT_CHECKLIST.md` §1.5):**
  - Micro-tiled `124+4` GQA Triton kernels (`8`-block `SO(3)` tiles inside the kernel loop so `31` blocks never trigger `NA_LANES = 32` register spilling).
  - Exact `fp32` forward, backward (`< 1e-5` rel err), and `T = 1` KV-cache decode vs. parallel prefill parity.
  - Explicit `torch.cuda.CUDAGraph()` `T = 1` decode (`B = 1` and `B = 32`, `KV = 4,096`) with zero `enable_gqa=True` + mask footguns.
  - Live `T = 65,536` (`64k`) single-layer FA3 pass auditing: (i) `124+4` Dekker vs. single-`bf16` decay error, (ii) hybrid `124 FP8 E4M3FN + 4 BF16` KV attention cosine vs. full `bf16` reference (`>= 0.999`), and (iii) `64k` `cayley_quat_scan` forward/backward precision vs. `fp64`.

### Binary Gate (`G-4C`)
- Triton fwd & bwd max rel error `< 1e-5` (and `T=1` decode vs. prefill parity `< 1e-4`),
- Compiled `1.25B` `T = 4,096` training throughput **`>= 0.78×` same-GPU `standard_gqa_rope`** (halt & re-tile if `< 0.75×`),
- Captured `CUDAGraph` `T = 1` decode (`B = 1, 32`) running cleanly,
- `T = 65,536` hybrid `124 FP8 + 4 BF16` KV cosine **`>= 0.999`** with finite, audited `cayley_quat_scan` precision.

---

## 3. Hard Stop After Wave 4A + Wave 4C

After BOTH Wave 4A and Wave 4C complete, convene a fresh `Gemini Neon (XHigh)` reviewer to audit `G-4A` and `G-4C`, then **PAUSE** for explicit user approval before committing `$19.03` to Wave 4B (Seeds `1, 2`) vs. `helical-mrope` Stage 8.
