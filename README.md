# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

[![Release](https://img.shields.io/badge/release-v1.3-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.3` (`2026-12-28`):** Mechanistic, factorial, and theoretical closure addressing every critique from the third independent hands-on research evaluation (`7.0/10`, Borderline Weak Accept; [`REFEREE_REPORT.md`](REFEREE_REPORT.md)) under immutable pre-registration ([`PREREG_V13_MECHANISTIC_CLOSURE.md`](PREREG_V13_MECHANISTIC_CLOSURE.md)):
> - **Hero Mechanistic Discovery — Learned Icosahedral Group & Sharpness-vs-Readout Antagonism (`V13-B1`, `$0` CPU):** Under matched `2,500`-step budgets (`83,036` params, `3` seeds), *both* `Gauge-RoPE` (`QKV+Out`, `L192 = 0.997`) and non-Abelian `SO(3) Q/K-only` (`L192 = 0.013`) spontaneously discover the exact 60-element icosahedral irrep $\rho_+: A_5 \hookrightarrow SO(3)$ (`0.31°` / `0.60°` mean error, **`3,600/3,600` exact Cayley hits across `6/6` runs**, prefix dispersion `≤ 0.05°`). Autopsies show covariant Value transport acts as an optimization/readout inductive bias resolving a *Sharpness-vs-Readout antagonism* (`91% → 45%` `START` mass and `+11.3 → +7.9` margin vs. `22% → 3%` $O(1/L)$ dilution and `+7.2 → -14.4` collapse in `Q/K-only`).
> - **Modern Baselines, Exact $O(T^2)$ Prefix-Canceling Control, & Generator-Geometry Flip (`V13-B2/B3`, `162` matched Stage-1 models):** Exact $O(T^2)$ `pairwise_additive_qkv` (`0.014`) and `PaTH Attention` (`path_attn_qk`, `0.020`) collapse on OOD $A_5$; 2-reflection `DeltaProduct(2)+NoPE` hits `0.833` at $L_{96}$ yet decays to `0.302` at $L_{192}$ (and `1.000 / 0.961` on $S_5$, alongside `GDN+NoPE` `1.000 / 0.965`). On order-2 `a5_double_swap`, `DeltaProduct(2)+NoPE` layer hybrid jumps to `0.920 / 0.503` while `Gauge-RoPE` stalls before the $180^\circ$ ($\|\boldsymbol{\omega}\|=2$) Cayley equator (`0.018`), exposing generator-geometry alignment transparently.
> - **Stage-2 `124M` 7-Condition Factorial — Outcome `C1-B` Head-Allocation Law (`V13-C1/C2/C3`):** Byte-identical `123,510,802`-param **`SO(3) Q/K-only`** matches full `Gauge-RoPE` on LM (`FW 5M` `3.5090` vs. `3.5099`; `Py All` `1.6343`; sweeping `GeoPE-Additive` `3/3` by `-0.0324` FW / `-0.0775` Py≥12) while **recovering `+11.2 pp` of `16k` untouched recall** (`0.750` raw / `0.896` `+vm`; `0.789` raw balanced — clearing `0.78` zero-patch!). Equal-wall-time `Standard RoPE` (`8,754` steps) edges `FW 5M` (`3.4980`) while trailing both $SO(3)$ arms on `WT-103`, `Py ≥12-ind`, and `16k` extrapolation (`6.370` raw / `3.814` YaRN vs. `3.527–3.544`). Stage-2 `T=64` 3-operator decomposition partitions zero-shot gains into `17.5%` (FineWeb) / `31.3%` (Python) pure within-interval commutators vs. `82.5%` / `68.7%` exact shared-prefix cancellation.
> - **Audit & Narrative Refocus (`V13-0`):** Corrected recovery labeling to `I2a` (`91.29%` healed, monitoring gap still declining at `+1,000` steps; fixed-weight chunk `p < 5e-4`, `n=3` sign test `p=0.25`); renamed 400-step retrieval to *frozen-clock backbone adaptation (`98.87%` trainable)* with 0-step unadapted benchmarks across all 18 checkpoints; added **PaTH**, **Godavarti (2026)**, and **Lie-SSMs** citations; trimmed Abstract ~40%; and moved exploratory Stage-3 (`v1.4/v1.5`) & full Pre-Reg Scorecard to Appendices C & D.
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`)—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (`F.scaled_dot_product_attention` / FlashAttention) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Learned Icosahedral Geometry & Architectural Wedge** | `162` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_STAGE1.md](results/SUMMARY_STAGE1.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](results/SUMMARY_V12_GEOMETRIC_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md)) | Both `Gauge-RoPE` (`L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) discover exact $\rho_+: A_5 \hookrightarrow SO(3)$ (`0.31° / 0.60°` error, `3,600/3,600` Cayley hits on `6/6` runs); covariant Value transport resolves the Sharpness-vs-Readout antagonism (`91%→45%` START mass vs. `22%→3%`). Exact $O(T^2)$ `Pairwise-Additive` (`0.014`), `PaTH` (`0.020`), `LieRE` (`0.018`), `GeoPE-Additive` (`0.013`), `CoPE` (`0.018`), and `GDN+NoPE` (`0.015`, `S_5 = 1.000/0.965`) collapse on OOD $A_5$; `DeltaProduct(2)+NoPE` hits `0.833` at $L_{96}$ yet decays to `0.302` at $L_{192}$ (while flipping to `0.920 / 0.503` on order-2 `a5_double_swap`, where `Gauge-RoPE` stalls before the $180^\circ$ equator). |
| **Stage 2: `124M` 7-Condition Factorial, Wall-Time Control, & Causal Autopsy** | `500.04M` tok (`573.7M` wall-time RoPE), `7` conditions × `3` seeds ([SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md), [SUMMARY_V11_MECHANISM_CLOSURE.md](results/SUMMARY_V11_MECHANISM_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md)) | **Outcome `C1-B` Head-Allocation Law:** `SO(3) Q/K-only` (`FW 5M 3.5090`, `Py All 1.6343`, `doc16k Q4 +vm 3.5266`) matches full `Gauge-RoPE` (`3.5099`) on LM—sweeping byte-identical `GeoPE-Additive` (`3.5414`) `3/3` on every metric—while **recovering `+11.2 pp` `16k` untouched recall** (`0.750` raw / `0.896` `+vm`; `0.789` raw balanced vs. `Gauge-RoPE` `0.638/0.784`). Equal-wall-time `RoPE` (`8,754` steps) edges `FW 5M` (`3.4980`) while trailing on `WT-103`, `Py ≥12-ind`, and `16k` Q4 (`6.370` raw / `3.814` YaRN). `T=64` 3-op diagnostic splits gains into `17.5%` FW / `31.3%` Py within-interval commutators vs. `82.5%` / `68.7%` shared-prefix cancellation. Corrected `+1,000`-step `I2a` recovery heals `91.29%` (still declining at step `1,000`; residual `+0.0082` FW, chunk `p < 5e-4`, sign `p=0.25`). |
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
# Full mathematical, Cayley identity, icosahedral/v1.3, causality, Layout-C, Stage-3, and Stage-4 unit-test suite (58/58 passing, Python 3.12)
pytest -q tests/

# Run Stage-1 icosahedral representation & Sharpness-vs-Readout autopsy (CPU)
python analyze_v13_a5_icosahedral_autopsy.py

# Regenerate all 5 vector PDF/PNG paper figures directly from committed raw JSONs
python paper/generate_figures.py

# Recompile paper/gauge_rope.pdf (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex && mv main.pdf gauge_rope.pdf
```

## Repository Layout

- [`gauge_rope/`](gauge_rope/) — Core PyTorch & Triton implementations:
  - [`layers.py`](gauge_rope/layers.py) — `quat_cayley2` ($\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$), `log_quat_cayley`, $O(T)$ Lie-algebra backward, `SO(3)`/`SO(4)`/`SO(5)`, `GDN+NoPE`, `DeltaProduct(2)+NoPE`, `PaTH`, `Pairwise-Additive` $O(T^2)$, `CoPE`, `LieRE`, static `SO(3)-RoPE`, `GeoPE-Additive`, `SO(3) Q/K-only`, and Larmor-base ablations.
  - [`graded_124m.py`](gauge_rope/graded_124m.py) — `124M` Layout-C (`Gauge-RoPE`, `SO(3) Q/K-only`, `GeoPE-Additive`, `Conformal-Abelian`, `Exact-Twin`, `Standard RoPE`) and fused 2-level Triton `tl.associative_scan` kernels.
  - [`graded_gqa_128.py`](gauge_rope/graded_gqa_128.py) — `1.25B` GQA `d_head = 128` micro-tiled (`TILE_NB = 8`) Triton training kernels, symmetric fused `T=1` Triton decode kernels, and hybrid `124 FP8 + 4 BF16` KV quantization.
  - [`stage3_transfer.py`](gauge_rope/stage3_transfer.py) — Zero-leakage real-BPE `py_a5_dict` and `english_a5_ledger` v2 benchmarks.
- [`analyze_v13_a5_icosahedral_autopsy.py`](analyze_v13_a5_icosahedral_autopsy.py) — Exact 60-element icosahedral Procrustes / Cayley autopsy and attention-margin probe.
- [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4, `v1.1`, `v1.2`, and `v1.3` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — Three external peer evaluations (`v1.0`, `v1.1`, `v1.2`), immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Exact {$SO(3)\oplus 1$} Parallel Transport Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.3}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
