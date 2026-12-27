# Pre-Registration Addendum v1.1: Stage 3 Phase 3.2 Replay Weight Adjustment

- **Date:** `2026-12-27`
- **Amends:** [PREREG_STAGE3_STATEFUL_TRANSFER.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER.md) (`70721fc`; immutable original preserved intact)
- **Empirical Trigger from Phase 3.1 (`stage3_lr_sweep_py_a5_pure_s0.json`, `\$1.82`):**
  - **`S3-G1` & `S3-G2` CRUSHED on `py_a5_pure`:**
    - `split_pure_so3_dekker_60_4`: `L64 = 1.000 (1e-4) / 0.996 (3e-4)`, **`L96 = 0.918 / 0.941`**, **`L128 = 0.777 / 0.875`**, **`L192 = 0.332 / 0.484`** (vs. `split_abelian_twin_dekker_60_4` `L96 = 0.016 / 0.019`, `L128 = 0.012 / 0.004`, and `standard_rope_124m` `L96 = 0.016 / 0.027`, `L128 = 0.019 / 0.008` -> **`+91.4 to +92.2 pp` separation at `L=96`**, **`+86.7 to +87.1 pp` at `L=128`**!).
    - `I2b_rank1_normpres` knockout collapsed `split_pure_so3` to exact `1/60 = 1.67%` chance across EVERY length (`L16: 1.000 -> 0.012/0.031`, `L96: 0.941 -> 0.016`, `L128: 0.875 -> 0.012`).
  - **Fluency Replay Diagnosis (`S3-G3`):** With `lm_replay_weight = 0.25` and `B_lm = 8`, ALL three arms drifted on `FW 1.31M` (`+0.142` to `+0.167` at `lr=1e-4`; `+0.314` to `+0.337` at `lr=3e-4`, with `SO(3)` forgetting *least* of the three) because `0.25` replay weight is too light against full-model SFT when `lr_max > 6e-5` (Stage-2's final cosine LR).

## Phase 3.2 Symmetric Protocol Lock
- Upgrade replay symmetrically across ALL 3 pretrained arms to **`lm_replay_weight = 1.0`, `lm_batch_size = 12`** (`85%` FineWeb + `15%` Python replay) with `lr_max = 1e-4` (`2,000` steps) for the replay-anchored `py_a5_pure` fluency verification and `lr_max = 1.2e-4` (`2,500` steps) for `py_a5_dict` and `english_a5` (100% identical across `split_pure_so3_dekker_60_4`, `split_abelian_twin_dekker_60_4`, and `standard_rope_124m`), plus `random_init` `split_pure_so3_dekker_60_4` controls (`lr_max = 3e-4`, `lm_replay_weight = 0.0`) on all 3 suites.
- All binary kill-gates (`S3-G1 >= +35 pp` at `L=96, 128, 192`; `S3-G2 >= 40 pp` `I2b` collapse; `S3-G3 dFW <= +0.05`, `dPy <= +0.05`) remain completely unchanged.
