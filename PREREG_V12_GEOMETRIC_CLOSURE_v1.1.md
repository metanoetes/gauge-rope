# Pre-Registration Erratum `v1.1` (Pre-Launch): Exact Parameter Count for `V12-2` (`gauge-rope`)

- **Date:** `2026-12-28` (prior to launching any `v1.2` Stage-1 or Modal H100 run)
- **Clarifies (Zero Protocol Change):** [PREREG_V12_GEOMETRIC_CLOSURE.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_V12_GEOMETRIC_CLOSURE.md)
- **Typo Fix Only:** The exact parameter count of both `split_pure_so3_dekker_60_4` and `split_geope_additive_dekker_60_4` (`d_ff = 3040`) is **`123,510,802`** (`-0.0619%` vs. `standard_rope_124m` `123,587,328`; exact 0-param difference between `SO(3)` and `GeoPE-Additive`), rather than `123,512,338` typed in `PREREG_V12_GEOMETRIC_CLOSURE.md`. All arms, schedules, budgets, and interpretive criteria remain 100% unchanged.
