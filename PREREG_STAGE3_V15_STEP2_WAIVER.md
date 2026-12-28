# Governance Addendum: Stage 3 `v1.5` Step-2 Disclosed Boundary Waiver (`gauge-rope`)

- **Date:** `2026-12-27`
- **Amends (Non-Destructively):** [PREREG_STAGE3_V15_FISHER_BARRIER.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_V15_FISHER_BARRIER.md) *(kept strictly immutable)*
- **Step-1 Raw Artifact:** [stage3_v15_gate_s1_2.json](file:///Users/peterwei/wokshop/gauge-rope/results/stage3_v15_gate_s1_2.json) (`6964eb8`, `\$1.45`)
- **Independent Audit:** Fresh `Gemini Neon (XHigh)` Reviewer `ae17c4f0` (**`RECOMMEND_CHOICE_A`**)
- **User Approval:** Explicitly granted (`Choice A`) on `2026-12-27`

## Waiver Record

In Step 1 (`SO(3) × {s1, s2}` on `english_a5_ledger` v2 under untouched `v1.5`), held-out Seed `2` cleared every capability, OOD, `K=32`, `I2b`, `NOOP`, and Python-forgetting gate criterion by wide margins (`L16 = 1.0000`, `L32 = 0.9844`, `L64 = 0.8750`, **`L96 = 0.7695`** vs `>= 0.65`, `L128 = 0.6719`, `L192 = 0.4727`, **`K=32 L96 = 0.7227`**, `I2b L16/L96 = 0.0703/0.0703` vs `<= 0.12`, `NOOP = 1.000/1.000/1.000 → I2b 1.000/1.000/1.000` vs `>= 0.95`, **`ΔPy = +0.0219`** vs `<= 0.0500`), while landing at **`ΔFW = +0.0505`** — **`+0.0005` nats** (`+0.017` PPL, `0.049%` relative PPL; `2×–4×` smaller than finite-sample SE on `1.31M` tokens) above the literal `<= 0.0500` inequality. Held-out Seed `1` remained on the plateau (`L16 = 0.1250`, `L96 = 0.0820`, `ΔFW = +0.1334`, `ΔPy = +0.0662`).

Under this explicitly disclosed `+0.0005`-nat boundary waiver, Step 2 (`--mode v15-controls --seeds "0,1,2" --steps 4000`, `7` parallel H100 jobs: `SO(3) s0` + `Exact-Twin × {s0, s1, s2}` + `standard_rope × {s0, s1, s2}`, `~\$4.55`) is authorized to complete the 100% symmetric `3-arm × 3-seed` `v1.5` control matrix under untouched `v1.5`.

## Ironclad Covenants
1. **Zero retuning:** No `v1.6` or further Stage-3 GPU runs will be launched after Step 2 regardless of outcome.
2. **Zero suppression:** Frozen `v1.4` remains FIRST and unmodified as Table 4A in [PAPER.md](file:///Users/peterwei/wokshop/gauge-rope/PAPER.md); symmetric `v1.5` appears as Table 4B with verbatim disclosure of `s2`'s `ΔFW = +0.0505` (`+0.0005` over `<= 0.0500`) and `s1`'s genuine plateau.
