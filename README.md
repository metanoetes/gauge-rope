# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

> [!IMPORTANT]
> **Consolidated Successor Repository (`2026-12-29`):** Active development and the unified $O(T)$ + $O(1)$ non-Abelian $SO(3)\oplus 1$ manuscript (`Gauge-RoPE` + `Gauge-GDN`, strictly symmetric 3-seed $360^\circ$ panoramas, and live H100 $T{=}1$ decode scaling) now live in **[`metanoetes/gauge-sequence-models`](https://github.com/metanoetes/gauge-sequence-models)**. This repository is preserved immutably at `v1.6.2` as the standalone `Gauge-RoPE` provenance archive (all Stage 1–4 code, `PREREG_*.md` files, `71/71` unit tests, and raw JSON artifacts remain intact).

[![Release](https://img.shields.io/badge/release-v1.6.2-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.6.2` (`2026-12-29`):** Final frozen release incorporating `v1.6` errata (`V16-0`), **autonomous unmodified-SDPA readout stabilization** (`V16-M1` / `5a`, `$0` CPU) plus **post-hoc (`v1.6.1`) zero-learning `+0`-param fixed-sink controls**, and **`124M` matched non-commuting perturbation controls** (`V16-C1` / `5b`, `$0.995` H100) with deterministic `df=2` `t`-95% / exhaustive `27`-resample bootstrap intervals, addressing the sixth independent research evaluation (`8.5/10`; [`REFEREE_REPORT.md`](REFEREE_REPORT.md)) and subsequent adversarial audits under immutable pre-registration ([`PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`](PREREG_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md), [`SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md`](results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md)):
> - **Diagnostic Integration of Existing Dilution-Resistant Attention Mechanisms (`V16-M1`) & Post-Hoc Zero-Learning Fixed Sinks (`$0` CPU):** Adapting Nakanishi (2025) `SSMax` query $\log(1+t)$ scaling (`+4` scalars) and a sink-inspired content key (`anchor`, `+8` params, cf. Xiao et al. 2024; Qiu et al. 2025) alongside **post-hoc (`v1.6.1`) zero-learning `+0`-param `j=0` fixed-sink baselines** (`v16_stage1_fixed_sink_baseline.json`) inside unmodified SDPA (trained strictly on `L ∈ [4, 24]`): zero-learning `j=0` fixed sinks already reach **`99.61%`** live / **`100.00%` (`1,848/1,848`)** w/ geometry-free `snap32` when applied at inference to frozen baselines, and **`92.32%`** live (`100/100/77.0%`, ablation → `1.43%`) / **`99.95%` (`1,847/1,848`)** w/ `snap32` when trained—strictly superior when $j=0$ is fixed. Learned position-agnostic `SSMax` (`+4` scalars: **`96.35%`** live `3/3`, `ST=0.686`, ablation → `1.17%`, **`99.08%`** w/ `snap32`) and `anchor` (`+8` params, `h1`-only: `k_anc(START)=0.934` vs. `0.339` moves, $\beta\Delta k=+0.657$; unaligned `h0` $\beta\Delta k=-0.088 \in [-0.181, +0.013]$, `ST_h0<0.0001`, two-head avg `ST = 0.181`; `91.41%` pooled `PARTIAL` / **`99.03%`** w/ `snap32`) add value only when anchor positions are unknown or shift mid-stream, where `SSMax` avoids both $j=0$ hard-coding and `anchor`'s single-head bottleneck (`l16_val_proto_acc > 10%` matches exact $I_{60}$ alignment on **`96/96` blocks across all `12` distinct trained `v1.6` models [`15` JSON arm-seed entries]**).
> - **`124M` Matched Non-Commuting Perturbation Controls (`V16-C1`, `$0.995` H100):** Comparing `I2b` rank-1 knockout on saved `4-Role Hybrid` checkpoints against two exact norm- and geodesic-matched non-commuting controls (`M1_swirl`, `1.000×` pointwise L2/geodesic; `M2_rigid_so3`, $\bar{\phi}=67.35^\circ$ Lie automorphism; deterministic `df=2` `t`-95% CIs & exhaustive `27`-resample bootstrap in `results/v16_matched_perturbation_intervals.json`) confirms `I2b` exceeds BOTH controls on `3/3` seeds with paired-diff `t`-95% CIs excluding `0` on `both_so3`/`fast_qk` `FW 5M` (`+0.0196`, `t95 [+0.0138, +0.0255]`, log-ratio `t95 [2.28, 12.09]×`), `WT-103` (`+1.704`, `[+0.624, +2.783]`), and `doc16k Q4` (`+0.0310`, `[+0.0194, +0.0427]`); Slow `QKV` is `3/3` positive directionally (`t95` straddles `0`), while Fast `Q/K` deep Python (`+0.328` vs. `+0.305/+0.306`, seed-0 `78.2%` share) isolates directional alignment sensitivity.
> - **Errata & Reproducible Provenance (`V16-0`):** Corrected 3 pooled `L=4k` table cells to exact integer totals (`4.76% / 10.17% / 45.89%` = `88 / 188 / 848` of `1,848`), clarified `L=4,096` as `170.7×` max training moves (`24`) / `256×` `L=16` calibration length, added reproducible `results/v16_dilution_and_drift_fits.json` (both `v14` `c=147.93`/`0.831 pp` and `v15` `c=151.54`/`0.811 pp`, plus slopes `0.5085/0.4981/0.4996`), cited Brandoit et al. (`arXiv:2609.32447`), Nakanishi (`arXiv:2501.19399`), Xiao et al. (ICLR 2024), and Qiu et al. (NeurIPS 2025 Oral), and documented `v1.5` `is_aligned` selection and snap-phase/suffix boundaries transparently.
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.6`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via the conformal quaternion Cayley map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`) with a per-head covariant Value toggle—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (`F.scaled_dot_product_attention` / FlashAttention) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Causal Readout, Dilution Isolation, `4k` Cure, & Wedge** | `2`-layer `~80k–87k`-param models, `n=3–5` seeds/arm (`186` distinct runs = `114+48+15+9` new `v1.6` arms, plus paired baseline re-runs; [SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md](results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md), [SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md](results/SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md), [SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md](results/SUMMARY_V14_CAUSAL_READOUT_CLOSURE.md)) | Both `Gauge-RoPE` (`L192 = 0.997`) and `SO(3) Q/K-only` (`L192 = 0.013`) learn sub-degree approx. $I_{60}$ (`0.31° / 0.60°` err). `L16` pre-attn probe decodes collapsed `Q/K-only` at **`100.0%` through `L=512`** (`96.9%` at `L=2k`); `0°` exact gen gives `0.0 pp` gain on `Q/K-only`, while `Gauge-RoPE` running on `Q/K-only`'s compatible learned gen hits **`99.7%` at `L=192`**; frozen-$\alpha$ same-net No-$V$ crashes to **`1.4%–2.5%`** vs. No-$Q/K$ **`99.8%–100.0%`**. Exact $\Delta z$ `START` restoration rescues `L=4,096` live random words `9.24% → 99.48%` (`1.04%` non-`START` ctrl) while `L=16` suppression mirrors decay (`100% → 7.6%`). Zero-training `L=16` `snap32 + START` achieves **`99.89%` (`1,846/1,848`)** across random and full-coverage ballistic repeats at `L=4,080–4,096` (`170.7×` max train / `256×` cal); integrating Nakanishi `SSMax` (`+4` sc, pos-agnostic) reaches **`96.35%`** live (`3/3`) and **`99.08%`** w/ geometry-free `snap32` (`96/96` block match), `anchor` (`h1`-only, `h0` $\beta\Delta k=-0.181\text{..}+0.013$) reaches `91.41%` pooled (`PARTIAL`) / **`99.03%`** w/ `snap32`, and zero-learning `+0`-param `j=0` fixed sinks reach **`92.32%` / `99.95%`** (trained) and **`99.61%` / `100.00%`** (inference-only). Joint `A5+MQAR`: `Gauge-RoPE` `0.962/0.804` vs. `DeltaProduct(2)` layer `0.733/0.469`, head `0.103/0.050`, `PaTH` `0.093/0.040`, `GDN+NoPE` `0.108/0.054`. |
| **Stage 2: `124M` 8-Condition Factorial, True 3D Geometry, & Matched Controls** | `500.04M` tok (`573.7M` wall-time RoPE), `8` conditions × `3` seeds ([SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md](results/SUMMARY_V16_ANCHOR_AND_PERTURBATION_CLOSURE.md), [SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md](results/SUMMARY_V15_DILUTION_AND_GEOMETRY_CLOSURE.md), [SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md)) | **Unified `4-Role Hybrid`** (`2V+8Ab+1 Slow QKV+1 Fast Q/K`, `FW 5M 3.5115`) yields the lowest point-estimate `Py ≥12-ind` (`2.8582 ± .0115`, within seed noise of `Gauge-RoPE` `2.8650 ± .0095`) and lifts `16k` untouched recall **`+19.8 pp` raw (`83.6%`) / `+15.9 pp` `+vm` (`94.3%`)** over `Gauge-RoPE` (outperforming `Q/K-only` below `23.4%` overwritten queries; oracle Static YaRN leads fixed-horizon recall at `94.9%` bal despite worse Q4 `3.814` vs. `3.527–3.544`). Equal-wall-time `RoPE` (`8,754` steps) holds a `+1.36%` FW PPL edge (`3.4980`) while trailing on `WT-103`, `Py ≥12-ind`, and `16k` Q4. **`V15-C1` + `V16-C1` Audit:** Slow `QKV` `er = 2.017`, `33.27°` comm., `3/3` positive `I2b`; Fast `Q/K` `er = 2.030`, `50.82°`, `~91%` FW `I2b` (`+0.0222`). Matched non-commuting controls (`M1_swirl`, `M2_rigid_so3`; `v16_matched_perturbation_intervals.json`) confirm `I2b` exceeds both `3/3` seeds with `df=2` paired `t`-95% CIs excluding `0` on `both_so3`/`fast_qk` `FW 5M` (`+0.0196`, `[+0.0138,+0.0255]`, log-ratio `[2.28,12.1]×`), `WT-103`, and `16k Q4` (Slow `QKV` `3/3` positive, `t95` straddles `0`), while isolating directional alignment on Fast `Q/K` `Py ≥12-ind` (`+.328` vs `+.305/+.306`). Frozen `T=64` within-interval FW share jumps from `18.2%` (`Gauge-RoPE`) to **`50.8%`** (`4-Role Hybrid`) and **`56.5%`** (`SO(3) Q/K-only`). |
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
# Full unit-test suite (71/71 passing on Linux / Python 3.12)
pytest -q tests/

# Run Stage-1 v1.6 autonomous anchor / SSMax + zero-learning fixed-sink baselines (CPU)
python analyze_v16_autonomous_anchor.py
python analyze_v16_fixed_sink_baseline.py
python analyze_v16_matched_perturbation_intervals.py

# Run Stage-2 v1.6 124M matched non-commuting perturbation audit (Modal H100)
modal run modal_v16_matched_perturbation_audit.py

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
- [`analyze_v16_autonomous_anchor.py`](analyze_v16_autonomous_anchor.py), [`analyze_v16_fixed_sink_baseline.py`](analyze_v16_fixed_sink_baseline.py), [`analyze_v16_dilution_and_drift_fits.py`](analyze_v16_dilution_and_drift_fits.py), [`analyze_v16_matched_perturbation_intervals.py`](analyze_v16_matched_perturbation_intervals.py), [`analyze_v15_causal_dilution_and_stabilization.py`](analyze_v15_causal_dilution_and_stabilization.py), [`analyze_v14_causal_readout_and_drift.py`](analyze_v14_causal_readout_and_drift.py), & [`analyze_v13_a5_icosahedral_autopsy.py`](analyze_v13_a5_icosahedral_autopsy.py) — Autonomous `SSMax`/sink integration, post-hoc `+0`-param fixed-sink controls, deterministic fit & `n=3` CI derivation, exact logit-shift `START`-mass restoration/suppression, same-network Value-only ablation, `L=16`-prototype `snap32` stabilization, zero-leakage pre-attention probes, 2×3 causal double dissociation, `L=4,096` drift stress tests, and 60-element icosahedral Procrustes autopsy.
- [`modal_v16_matched_perturbation_audit.py`](modal_v16_matched_perturbation_audit.py), [`modal_v15_hybrid_geometry_audit.py`](modal_v15_hybrid_geometry_audit.py), [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4 and `v1.1`–`v1.6.2` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — Six external peer evaluations (`v1.0`–`v1.5`), immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Representation Learning, Readout Accessibility, and Long-Horizon Drift Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.6.2}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
