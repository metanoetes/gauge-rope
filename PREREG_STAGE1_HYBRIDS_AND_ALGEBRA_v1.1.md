# Pre-Registration Addendum: Stage 1 v1.1 — Exact Step-Budget Parity With Locked Baselines

- **Date:** `2026-12-27`
- **Amends:** `PREREG_STAGE1_HYBRIDS_AND_ALGEBRA.md` (locked verbatim; zero gates or criteria changed)

## Exact Step-Budget Alignment (Prior to Viewing Any Results)

To ensure exact apples-to-apples parity with the already-locked baseline JSONs in `results/`:
- `a5_compose`: **`steps = 2500`** (matching `results/step1_gdn_conv_a5_compose_3seed.json`, strictly more generous to `GDN + Attn` hybrids than `1500`).
- `semantic_offset`: **`steps = 2000`** (matching `results/opt3_gate_g4_2000_3seed.json`).
- `s5_swap`: **`steps = 4000`** (matching `results/opt3_s5_swap_3seed.json` and `results/step1_gdn_conv_s5_swap_3seed.json`).
- `dyck2_stack` & `pole_overwrite`: **`steps = 1500`** (unchanged).
- `s4_swap_mqar` & `s5_swap_mqar`: **`steps = 4500`** (unchanged).
- `a5_mqar_joint`: **`steps = 6000`** (unchanged, matching `results/step1_a5_mqar_capacity_5seed.json`).

All pre-registered gates (`S1-H1` through `S1-H4`), arms, parameter-matching constraints (`<= 2 * d_model`), and the post-Stage-1 Fresh Gemini Neon (XHigh) review gate remain strictly unchanged.
