# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

[![Release](https://img.shields.io/badge/release-v1.4-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.4` (`2026-12-28`):** Causal readout isolation, long-horizon drift phase diagram (`L = 16..4,096`), and unified 4-role hybrid closure addressing every critique from the fourth independent hands-on research evaluation (`7.5/10`, Weak Accept; [`REFEREE_REPORT.md`](REFEREE_REPORT.md)) under immutable pre-registration ([`PREREG_V14_CAUSAL_READOUT_CLOSURE.md`](PREREG_V14_CAUSAL_READOUT_CLOSURE.md)):
> - **Centerpiece Causal Discovery — Representation vs. Readout Double Dissociation (`V14-M1/M2`, `$0` CPU):** Both `Gauge-RoPE` (`QKV+Out`, `L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) learn sub-degree approximate icosahedral representations of $A_5$ (`0.31° / 0.60°` mean err, max `≤ 1.44° ≪ 12°` Cayley threshold; `s2` `Q/K-only` spontaneously discovers *both* outer-automorphism irreps $\rho_-$ and $\rho_+$ in Layer 0). Zero-leakage `L=16`-calibrated pre-attention probes decode `Q/K-only`'s internal holonomy at **`100.0%` through `L=512`** (`96.9%` at `L=2,048`) while its live classifier sits at `1.6%`. Injecting `0.000°`-drift exact $I_{60}$ generators gives **`0.0 pp`** recovery on `Q/K-only` (`1.6%`), whereas cross-swapping `Q/K-only`'s *own imperfect learned rotations* into `Gauge-RoPE`'s frozen covariant readout yields **`99.7%` at `L=192`** (`3/3` seeds)!
> - **Three-Regime Long-Horizon Phase Diagram Through `L = 4,096` (`V14-M3`, `$0` CPU):** Separates (1) *readout accessibility* (`L=16 → 192`), (2) *diffusive $O(\sqrt{L})$ vs. ballistic $O(L)$ drift* (`Gauge-RoPE` random words follow $0.73\sqrt{L/16} = 11.7^\circ$ with `100%` pre-attn probe at `L=4k`, whereas coherent repetition crashes `repeat_order3` to `43.5%` [`L192`] / `1.9%` [`L510`], rescued **`+55.2 / +72.0 pp`** by exact $I_{60}$ generators), and (3) *softmax `START` dilution* (random-word decay past `L=192` matches `0.000°` exact generators within `< 1 pp` through `L=4,096` as $\alpha_{t,0}$ drops `90.2% → 3.6%`).
> - **Completed Joint `A5+MQAR` & Unified 4-Role Hybrid at Stage 1 & Stage 2 (`V14-M4`, `V14-C1`, `V14-C2`):** Closing `PREREG_V13` confirms `PaTH` (`0.093/0.040`) and `DeltaProduct(2) Head` (`0.103/0.050`) collapse on joint $A_5$+MQAR while `DeltaProduct(2) Layer` reaches `0.733/0.469` (trails `Gauge-RoPE` `0.962/0.804`). At `124M`, our byte-identical unified **`4-Role Hybrid`** (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, GPU `fp32` Triton parity `1.23e-6`) meets **Outcome `V14-C1A`**: matches `FW 5M` (`3.5115`), achieves the **best `Py ≥12-ind` (`2.8582`) across all 8 conditions**, preserves active 3D rotation (`slow_jk/i = 1.025`), and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`)** over `Gauge-RoPE` (disclosing a seed-2 overwritten recall trade-off vs. `Q/K-only` and oracle Static YaRN, now shown directly in Table 3 & Fig 4C). Unconfounded frozen-stream & single-layer `T=64` perturbations confirm `18%–21%` FW / `29%–30%` Py within-interval commutator+cocycle share (`>95%` of Py `s0/s1` signal in Layer 0).
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) with a per-head covariant Value toggle—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (`F.scaled_dot_product_attention` / FlashAttention) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Causal Readout Isolation, 3-Regime Drift, & Wedge** | `177` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md), [SUMMARY_STAGE1.md](results/SUMMARY_STAGE1.md)) | Both `Gauge-RoPE` (`L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) learn sub-degree approx. $I_{60}$ (`0.31° / 0.60°` err). `L16` pre-attn probe decodes collapsed `Q/K-only` at **`100.0%` through `L=512`** (`96.9%` at `L=2k`); `0°` exact gen gives `0.0 pp` gain on `Q/K-only`, while `Gauge-RoPE` running on `Q/K-only`'s own learned gen hits **`99.7%` at `L=192`** (`3/3`). Through `L=4,096`: random words drift diffusively ($O(\sqrt{L})$, decay = `<1 pp` from exact gen → pure `START` dilution), while `repeat_order3` drifts ballistically ($O(L)$, `+55.2 / +72.0 pp` exact rescue). Completed joint `A5+MQAR`: `Gauge-RoPE` `0.962/0.804` vs. `DeltaProduct(2)` layer `0.733/0.469`, head `0.103/0.050`, `PaTH` `0.093/0.040`, `GDN+NoPE` `0.108/0.054`. |
| **Stage 2: `124M` 8-Condition Factorial & Role-Specialization Hypothesis** | `500.04M` tok (`573.7M` wall-time RoPE), `8` conditions × `3` seeds ([SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md), [SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md)) | **Outcome `V14-C1A`:** Unified **`4-Role Hybrid`** (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, `FW 5M 3.5115`) sets the **best `Py ≥12-ind` (`2.8582`) across all 8 conditions**, maintains active 3D rotation (`slow_jk/i = 1.025`), and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`)** over `Gauge-RoPE` (`63.8%/78.4%`), with an overwritten-recall trade-off vs. `SO(3) Q/K-only` (`0.789/0.839` bal) and fixed-horizon oracle Static YaRN (`0.949/0.956` bal, worse Q4 `3.814` vs. `3.527–3.544`). Equal-wall-time `RoPE` (`8,754` steps) edges `FW 5M` (`3.4980`) while trailing on `WT-103`, `Py ≥12-ind`, and `16k` Q4. Unconfounded frozen-stream / single-layer `T=64` confirms `18%–21%` FW / `29%–30%` Py within-interval share (`>95%` of Py `s0/s1` in L0). |
| **Stage 4: `1.25B` GQA (`d_head = 128`) H100 & `64k` Systems Scaling** | `1.17B` (`16:4`) & `1.22B` (`16:8`) GQA on H100 ([SUMMARY_STAGE4_GQA_1P25B.md](results/SUMMARY_STAGE4_GQA_1P25B.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](results/SUMMARY_V12_GEOMETRIC_CLOSURE.md)) | Micro-tiled (`TILE_NB = 8`) Triton training reaches **`85.9%` (`4k`) / `92.5%` (`16k`)** of GQA RoPE. Symmetric fused `T=1` Triton decode (`fp32` parity `1.4e-5`) reaches **`0.880–0.922×` (`16:4 B=1`), `0.918×` (`16:4 B=32`), and `0.883–0.958×` (`16:8`)** vs. fused Triton GQA RoPE, with **`0.0634°` drift / `4.0e-6` bwd rel err vs. `fp64`** and **`0.999664` cosine at `64k`** under hybrid `124 FP8 + 4 BF16` KV (`+1.56%` total KV overhead). |
| **Appendix C–D: Exploratory Stage-3 Real-BPE Transfer & Scorecard** | Unrestricted `50,304`-vocab $A_5$ (`3` seeds) ([SUMMARY_STAGE3_3SEED.md](results/SUMMARY_STAGE3_3SEED.md)) | Confirmatory `v1.4` fails held-out (`0/4`, `FAIL`; Wave 4B-3 halted `NO-GO`). Follow-up `v1.5` missed literal Step-1 (`0/2`; `s2` `ΔFW = +0.0505`, disclosed `+0.0005` waiver) and Step-2 `s0` failed `NOOP >= 0.95` (`0.289/0.340`), making `v1.5` strictly exploratory (`0/3` pass all 4 criteria; exploratorily `2/3` OOD `85.2%/77.0%`, `I2b → 3.1%/7.0%` vs. `0/3` `Twin`/`RoPE`). |

---

## Quickstart (<3s on CPU)

```bash
pip install -e ".[dev]"
python quickstart.py
```

`quickstart.py` verifies `quat_cayley2` ($\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$) non-commutativity and exact unit norm, relative holonomy invariance inside standard dot-product attention, Layout-C (`d_head = 64`) forward execution, and Stage-4 GQA (`d_head = 128`) write-once KV-cache `T=1` decode vs. parallel prefill parity.

## Running Tests & Reproducing Figures / Paper

```bash
# Full mathematical, Cayley identity, v1.3/v1.4 causal & 4-role hybrid, causality, Layout-C, Stage-3, and Stage-4 unit-test suite (62/62 passing on Linux / Python 3.12)
pytest -q tests/

# Run Stage-1 causal readout isolation & L=4096 drift stress suite (CPU)
python analyze_v14_causal_readout_and_drift.py

# Regenerate all 6 vector PDF/PNG paper figures directly from committed raw JSONs
python paper/generate_figures.py

# Recompile paper/gauge_rope.pdf (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex && mv main.pdf gauge_rope.pdf
```

## Repository Layout

- [`gauge_rope/`](gauge_rope/) — Core PyTorch & Triton implementations:
  - [`layers.py`](gauge_rope/layers.py) — `quat_cayley2` ($\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$), `log_quat_cayley`, $O(T)$ Lie-algebra backward, `SO(3)`/`SO(4)`/`SO(5)`, `graded_4role_hybrid`, `GDN+NoPE`, `DeltaProduct(2)+NoPE`, `PaTH`, `Pairwise-Additive` $O(T^2)$, `CoPE`, `LieRE`, static `SO(3)-RoPE`, `GeoPE-Additive`, `SO(3) Q/K-only`, and Larmor-base ablations.
  - [`graded_124m.py`](gauge_rope/graded_124m.py) — `124M` Layout-C & unified `4-Role Hybrid` (`split_4role_so3_hybrid_dekker_60_4`, `Gauge-RoPE`, `SO(3) Q/K-only`, `GeoPE-Additive`, `Conformal-Abelian`, `Exact-Twin`, `Standard RoPE`) and CTA-uniform per-head `N_NA_V_HEADS` fused 2-level Triton `tl.associative_scan` kernels.
  - [`graded_gqa_128.py`](gauge_rope/graded_gqa_128.py) — `1.25B` GQA `d_head = 128` micro-tiled (`TILE_NB = 8`) Triton training kernels, symmetric fused `T=1` Triton decode kernels, and hybrid `124 FP8 + 4 BF16` KV quantization.
  - [`stage3_transfer.py`](gauge_rope/stage3_transfer.py) — Zero-leakage real-BPE `py_a5_dict` and `english_a5_ledger` v2 benchmarks.
- [`analyze_v14_causal_readout_and_drift.py`](analyze_v14_causal_readout_and_drift.py) & [`analyze_v13_a5_icosahedral_autopsy.py`](analyze_v13_a5_icosahedral_autopsy.py) — Zero-leakage `L=16` pre-attention probes, 2×3 causal generator-substitution & cross-swap suite, `L=4,096` drift stress tests, and 60-element icosahedral Procrustes autopsy.
- [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4 and `v1.1`–`v1.4` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — Four external peer evaluations (`v1.0`–`v1.3`), immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Representation Learning, Readout Accessibility, and Long-Horizon Drift Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.4}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
