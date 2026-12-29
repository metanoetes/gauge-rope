# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

[![Release](https://img.shields.io/badge/release-v1.5-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.5` (`2026-12-28`):** Direct causal attention-dilution isolation, zero-training `L=4,080–4,096` adaptive drift stabilization (`99.89%` across `1,848` words at `256×` training length!), same-network Value-transport-only ablation, and true 3D covariance/commutator + head-selective knockout closure addressing every critique from the fifth independent hands-on research evaluation (`8.0/10`, Accept with revisions; `Mechanistic insight 9.0/10`; [`REFEREE_REPORT.md`](REFEREE_REPORT.md)) under immutable pre-registration ([`PREREG_V15_DILUTION_AND_GEOMETRY_CLOSURE.md`](PREREG_V15_DILUTION_AND_GEOMETRY_CLOSURE.md)):
> - **Direct Causal Proof of Softmax `START` Dilution & Same-Network Value Ablation (`V15-M1a/b`, `$0` CPU):** The 1-parameter dilution law $\alpha_{\mathrm{START}}(L) = c/(c+L)$ ($c = 147.93$, fit strictly at $L{=}16$) predicts all seven unseen horizons $L{=}48\text{..}4{,}096$ within **`0.831 pp` max error**. Restoring `START` mass via exact logit shift $\Delta z = \operatorname{logit}(b) - \operatorname{logit}(a)$ rescues unmodified live `Gauge-RoPE` at `L=4,096` (`768` random words) from `9.25%` → **`99.48%`** (`+90.23 pp`, `694` rescued / `1` broken, margin `-4.63 → +8.11`) and **`100.00%`** with exact generators, while boosting a matched random non-`START` token yields **`1.04%`**. Suppressing `START` mass at zero-drift `L=16` (`100.0%`) to $b \in \{0.44..0.036\}$ mirrors long-context decay point-for-point (`100% → 7.6%`, `1,419/1,536` broken). Inside trained `Gauge-RoPE` with exact Layer-0 $\alpha_{t,s}$ bitwise frozen, disabling Value transport alone crashes `L=16..192` to **`1.4%–2.5%`** (chance), while disabling $Q/K$ rotation leaves **`99.8%–100.0%`**.
> - **Full Constant-Generator Coverage & Zero-Training `4k` Cure (`V15-M2a/b`, `$0` CPU):** Closing `PREREG_V14`'s `L=2,040/4,080` single-generator subsampling (evaluating ALL 3 order-3 moves = `540` cases and ALL 2 order-5 moves = `360` cases uniformly) and pairing periodic `L=16`-prototype geodesic snapping (`K=32`, zero exact generators, zero OOD data, zero retraining) with `START`-mass restoration yields a textbook 2×2 causal factorization at `256×` training length (`L=4,080–4,096`): **`1,846 / 1,848` (`99.89%`)** across `random` (`100.00%`), `repeat_order3` (`99.81%`), `repeat_order5` (`99.72%`), and `alt_inverse_g4g5` (`100.00%`), plus exact paired `repeat_order3` `L=192` drift–readout coexistence (`196/540` `probe_right_and_clf_wrong`).
> - **`124M` 4-Role Hybrid True 3D Geometry, Head-Selective Knockouts, & 3-Arm Frozen `T=64` (`V15-C1`, `$0.60` H100):** Replaces the confounded coordinate ratio `jk/i` (refuted by a 1D commuting counterexample) with direct $3\times 3$ Gram SVD, pairwise commutator angles, and head-selective rank-1 knockouts (`disjoint train_505M` $\mathbf{u}_1$, $|\cos|{=}0.9872$). Both heads learn genuinely non-commuting 3D frames (**Slow `QKV` `h=10`**: `er = 2.017`, `33.27°` commutator angle, `3/3` positive `I2b` across every LM/code benchmark, dominating `LAMBADA PPL +1.38`; **Fast `Q/K` `h=11`**: `er = 2.030`, `50.82°`, carrying `~91%` of FineWeb `I2b` damage `+0.0222` vs. `+0.0016`). Removing Value rotation eliminates the Value-side shared-prefix cancellation penalty, raising unconfounded frozen-stream `T=64` within-interval FineWeb share from `18.2%` (`Gauge-RoPE`) to **`50.8%`** (`4-Role Hybrid`) and **`56.5%`** (`SO(3) Q/K-only`).
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) with a per-head covariant Value toggle—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (`F.scaled_dot_product_attention` / FlashAttention) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Causal Readout, Dilution Isolation, `4k` Cure, & Wedge** | `177` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md](results/SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md), [SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md), [SUMMARY_V13_MECHANISTIC_CLOSURE.md](results/SUMMARY_V13_MECHANISTIC_CLOSURE.md)) | Both `Gauge-RoPE` (`L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) learn sub-degree approx. $I_{60}$ (`0.31° / 0.60°` err). `L16` pre-attn probe decodes collapsed `Q/K-only` at **`100.0%` through `L=512`** (`96.9%` at `L=2k`); `0°` exact gen gives `0.0 pp` gain on `Q/K-only`, while `Gauge-RoPE` running on `Q/K-only`'s compatible learned gen hits **`99.7%` at `L=192`**; frozen-$\alpha$ same-net No-$V$ crashes to **`1.4%–2.5%`** vs. No-$Q/K$ **`99.8%–100.0%`**. Exact $\Delta z$ `START` restoration rescues `L=4,096` live random words `9.3% → 99.5%` (`1.0%` non-`START` ctrl) while `L=16` suppression mirrors decay (`100% → 7.6%`). Zero-training `L=16` `snap32 + START` achieves **`99.89%` (`1,846/1,848`)** across random and full-coverage ballistic repeats at `L=4,080–4,096` (`256×` train length). Joint `A5+MQAR`: `Gauge-RoPE` `0.962/0.804` vs. `DeltaProduct(2)` layer `0.733/0.469`, head `0.103/0.050`, `PaTH` `0.093/0.040`, `GDN+NoPE` `0.108/0.054`. |
| **Stage 2: `124M` 8-Condition Factorial, True 3D Geometry, & Head-Selective Knockouts** | `500.04M` tok (`573.7M` wall-time RoPE), `8` conditions × `3` seeds ([SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md](results/SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md), [SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md), [SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md)) | **Unified `4-Role Hybrid`** (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, `FW 5M 3.5115`) sets the **best `Py ≥12-ind` (`2.8582`) across all 8 conditions** and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`)** over `Gauge-RoPE` (outperforming `Q/K-only` below `23.4%` overwritten queries; oracle Static YaRN leads fixed-horizon recall at `94.9%` bal despite worse Q4 `3.814` vs. `3.527–3.544`). Equal-wall-time `RoPE` (`8,754` steps) holds a `+1.36%` FW PPL edge (`3.4980`) while trailing on `WT-103`, `Py ≥12-ind`, and `16k` Q4. **`V15-C1` True 3D Audit:** Slow `QKV` `er = 2.017`, `33.27°` comm., `3/3` positive `I2b` (`FW +0.0016`, `LAMBADA +1.381 PPL`, `Py ≥12 +0.0054`); Fast `Q/K` `er = 2.030`, `50.82°`, `~91%` FW `I2b` (`+0.0222`). Frozen `T=64` within-interval FW share jumps from `18.2%` (`Gauge-RoPE`) to **`50.8%`** (`4-Role Hybrid`) and **`56.5%`** (`SO(3) Q/K-only`). |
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
# Full mathematical, Cayley identity, v1.3/v1.4/v1.5 causal & 4-role hybrid, causality, Layout-C, Stage-3, and Stage-4 unit-test suite (66/66 passing on Linux / Python 3.12)
pytest -q tests/

# Run Stage-1 causal START-mass restoration/suppression, V-only ablation, & snap32 stabilization suite (CPU)
python analyze_v15_causal_dilution_and_stabilization.py

# Run Stage-2 124M 4-Role Hybrid true 3D geometry, head-selective knockouts, & frozen T=64 (Modal H100)
modal run modal_v15_hybrid_geometry_audit.py

# Regenerate all 7 vector PDF/PNG paper figures directly from committed raw JSONs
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
- [`analyze_v15_causal_dilution_and_stabilization.py`](analyze_v15_causal_dilution_and_stabilization.py), [`analyze_v14_causal_readout_and_drift.py`](analyze_v14_causal_readout_and_drift.py), & [`analyze_v13_a5_icosahedral_autopsy.py`](analyze_v13_a5_icosahedral_autopsy.py) — Exact logit-shift `START`-mass restoration/suppression, same-network Value-only ablation, `L=16`-prototype `snap32` stabilization, zero-leakage pre-attention probes, 2×3 causal double dissociation, `L=4,096` drift stress tests, and 60-element icosahedral Procrustes autopsy.
- [`modal_v15_hybrid_geometry_audit.py`](modal_v15_hybrid_geometry_audit.py), [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4 and `v1.1`–`v1.5` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — Five external peer evaluations (`v1.0`–`v1.4`), immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Representation Learning, Readout Accessibility, and Long-Horizon Drift Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.5}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
