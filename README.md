# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

[![Release](https://img.shields.io/badge/release-v1.2-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.2` (`2026-12-28`):** Geometric-baseline, exact-math, scorecard-governance, and symmetric fused-decode closure addressing all critiques from the second external senior peer review (`6.5/10`, [`REFEREE_REPORT.md`](REFEREE_REPORT.md)) under immutable pre-registration ([`PREREG_V12_GEOMETRIC_CLOSURE.md`](PREREG_V12_GEOMETRIC_CLOSURE.md)):
> - **Exact Cayley Math (`V12-0`):** Fixed `quat_cayley2` docstring & naming everywhere to the exact textbook conformal quaternion Cayley / inverse-stereographic map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ ($[1/1]$ Padé of $\exp$ in $\mathbb{H}$, $\kappa \equiv 1.0$; adjoint $SO(3)$ image $\mathrm{Cay}_{SO(3)}([\boldsymbol{\omega}]_\times/2)^2$ via the double cover $SU(2) \to SO(3)$), verified to `< 1e-14` in `fp64`.
> - **Stage-1 Geometric RoPE Baselines (`V12-1`, `24` new matched models, `114` total):** Head-to-head `LieRE` (`liere_1d`), static `SO(3)-RoPE`/`QuatRoPE` (`so3_rope_static`), content-gated additive `GeoPE` (`geope_additive_qkv`, full `QKV+Out`), and sequential `SO(3)` `Q/K`-only (`graded_so3_qk_only`) prove **both** non-Abelian path integration **and** covariant Value transport are individually necessary for OOD $A_5$.
> - **Stage-2 `124M` 3-Seed `GeoPE-Additive` Control (`V12-2`, `5` arms × `3` seeds):** Byte-identical `123,510,802`-param control (`15` $v_0$ lanes + conformal log step, dropping *only* commutators $[A,B]$) closes the remaining $v_0$-lane confound and delivers a complete 3-step decomposition: `Gauge-RoPE` sweeps `GeoPE-Additive` **`3/3` seeds on every LM/code metric** (`-0.0316` `FW 5M`, `-2.88` `WT-103`, `-13.42` `LAMBADA`, `-0.0231` `Py All`, `-0.0844` `Py ≥12-ind`).
> - **Stage-3 Governance & Exploratory Framing (`V12-0`):** Scorecard now lists all 4 `v1.5` criteria (including omitted `NOOP / I2b_NOOP >= 0.95`, which `s0` failed at `0.289/0.340`), relabels `v1.5` **`FAIL → WAIVER (exploratory)`**, and frames `v1.5` explicitly as exploratory post-waiver evidence.
> - **Stage-4 Symmetric Fused `T=1` Triton Decode (`V12-3`):** Symmetric fused `T=1` Triton decode kernels for **both** `Gauge-RoPE` and `Standard GQA RoPE` (`fp32` parity `1.4e-5`) lift `1.17B`/`1.22B` `CUDAGraph` decode from `0.59–0.76×` unfused to **`0.880–0.922×` (`16:4 B=1`), `0.918×` (`16:4 B=32`), and `0.934–0.958×` (`16:8`)** of equally fused Triton GQA RoPE (`+7.1 µs/layer` at `16:4 B=1`).
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via the conformal quaternion Cayley / inverse-stereographic map $\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$ (`quat_cayley2`)—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (PyTorch `F.scaled_dot_product_attention` / FlashAttention, compatible with FA2/FA3/cuDNN SDPA) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Synthetic Wedge, `CoPE`, Geometric RoPE, & ADE Boundary** | `114` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_STAGE1.md](results/SUMMARY_STAGE1.md), [SUMMARY_V11_MECHANISM_CLOSURE.md](results/SUMMARY_V11_MECHANISM_CLOSURE.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](results/SUMMARY_V12_GEOMETRIC_CLOSURE.md)) | Upgraded **`GDN + NoPE`** (`0.983–0.991` MQAR, `0.996` $S_5$), **`CoPE`** (`0.947` MQAR), **`LieRE`** (`0.018`), static **`SO(3)-RoPE`/`QuatRoPE`** (`0.014`), content-gated **`GeoPE-Additive` (full `QKV+Out`)** (`0.801` MQAR, `0.017` $A_5$), and sequential **`SO(3)` `Q/K`-only** (`0.999` ID `L16` → `0.021` `L96`, `0.807` MQAR) ALL collapse to chance on OOD rotational $A_5$, proving both non-Abelian path integration and covariant Value transport are individually necessary. `Gauge-RoPE` achieves **`1.000`** ($A_5$ `L=192`), **`0.962 / 0.804`** ($A_5$+MQAR `K=16/60`), and **`0.953`** (`3/3` $S_4$+MQAR) inside unmodified SDPA; $S_5$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) expose the exact ADE boundary. |
| **Stage 2: `124M` 5-Arm Mechanism Study (`GeoPE-Additive`, `Conformal-Abelian`, & Paired Recovery)** | `500.04M` tokens (`85%` FW + `15%` Py), `5` arms × `3` seeds ([SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md), [SUMMARY_V11_MECHANISM_CLOSURE.md](results/SUMMARY_V11_MECHANISM_CLOSURE.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](results/SUMMARY_V12_GEOMETRIC_CLOSURE.md)) | Complete 3-step from-scratch decomposition (`FW 5M` NLL): linear `Exact-Twin` (`3.5791 ± 0.0718`) → `Conformal-Abelian` (`3.5786 ± 0.0126`, `5.7×` tighter SD) → byte-identical `15`-$v_0$-lane **`GeoPE-Additive`** (`3.5414 ± 0.0081`, `-0.0371`) → **`Gauge-RoPE SO(3)` (`3.5099 ± 0.0010`)**, sweeping `GeoPE-Additive` **`3/3` seeds on every metric** (`-0.0316` `FW 5M`, `-2.88` `WT-103`, `-13.42` `LAMBADA`, `-0.0231` `Py All`, `-0.0844` `Py ≥12-ind`, `-0.0168` `doc16k Q4 +vm`) and beating `standard_rope` (`3.5326`) `3/3` on `Comb/FW/Py/16k` at `89.7%` training speed. *(Honest pre-reg misses: `S2-G1 WT-103` `2/3` `FAIL`; `S2-G2` native `16k` KV `0.638` raw / `0.771` `+vm` `FAIL`.)* Paired `+1,000`-step `I2b` recovery heals `92.1%` of zero-shot shift while leaving a persistent **`+0.0082 ± 0.0006` `FW 5M` (`p < 1e-4`, `3/3`), `+0.94` `WT-103`, `+0.0449` `Py ≥12-ind`** 3D gap. |
| **Stage 3: `124M` Real-BPE Stateful Transfer (Confirmatory `v1.4` `FAIL` & Exploratory `v1.5`)** | Unrestricted `50,304`-vocab $A_5$ (`L_train ∈ [4,20] → L=192`, zero CoT), `3` seeds ([SUMMARY_STAGE3_3SEED.md](results/SUMMARY_STAGE3_3SEED.md)) | Frozen confirmatory `v1.4` fails held-out seeds (`0/4`, `FAIL`; Wave 4B-3 halted `NO-GO`). Second-generation `v1.5` missed its literal Step-1 binary gate (`0/2`; `s2` `ΔFW = +0.0505` overridden by disclosed `+0.0005` waiver) and Step-2 `s0` failed preregistered `NOOP >= 0.95` (`0.289/0.340`), making `v1.5` strictly **exploratory post-waiver** (`0/3` pass all 4 criteria simultaneously). Exploratorily, `v1.5` achieves `2/3` `SO(3)` OOD (`L96 = 85.2% / 77.0%`, `K=32 L96 = 82.0% / 72.3%`, `I2b → 3.1% / 7.0%`) with `2.6×–4.0×` lower LM forgetting than non-grokked `SO(3) s1`, non-strawman `Exact-Twin` (`0/3` OOD), and `RoPE` (`0/3`). |
| **Stage 4: `1.25B` GQA (`d_head = 128`) H100 & `64k` Systems Scaling** | `1.17B` (`16:4`) & `1.22B` (`16:8`) GQA on H100 ([SUMMARY_STAGE4_GQA_1P25B.md](results/SUMMARY_STAGE4_GQA_1P25B.md), [SUMMARY_V12_GEOMETRIC_CLOSURE.md](results/SUMMARY_V12_GEOMETRIC_CLOSURE.md)) | Micro-tiled (`TILE_NB = 8`) Triton kernels reach **`85.9%` (`4k`) / `92.5%` (`16k`)** of compiled GQA RoPE **training** throughput. Symmetric fused `T=1` Triton decode kernels (`fp32` parity `1.4e-5`) lift `CUDAGraph` decode from `0.592–0.764×` unfused (`v1.1`) to **`0.880×` (`0.922×` fused in-proj) at `16:4 B=1`, `0.918×` at `16:4 B=32`, and `0.883–0.958×` at `16:8`** vs. equally fused Triton GQA RoPE, with **`0.0634°` max $SO(3)$ drift / `4.0e-6` bwd rel err vs. `fp64`** across `65,536` products, `361×` sharper `124+4` Dekker decay, and **`0.999664` cosine at `64k`** (`+1.56%` total KV overhead vs. `0.4147` all-FP8). |

---

## Quickstart (<3s on CPU)

```bash
pip install -e ".[dev]"
python quickstart.py
```

`quickstart.py` verifies `quat_cayley2` ($\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$) non-commutativity and exact unit norm, relative holonomy invariance inside standard dot-product attention, Layout-C (`d_head = 64`) forward execution, and Stage-4 GQA (`d_head = 128`) write-once KV-cache `T=1` decode vs. parallel prefill parity.

## Running Tests & Reproducing Figures / Paper

```bash
# Full mathematical, Cayley identity, causality, Layout-C, v1.1, v1.2 geometric-baseline, Stage-3, and Stage-4 GQA unit-test suite (54/54 passing, Python 3.12)
pytest -q tests/

# Regenerate all 5 vector PDF/PNG paper figures directly from committed raw JSONs
python paper/generate_figures.py

# Recompile paper/gauge_rope.pdf (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex && mv main.pdf gauge_rope.pdf
```

## Repository Layout

- [`gauge_rope/`](gauge_rope/) — Core PyTorch & Triton implementations:
  - [`layers.py`](gauge_rope/layers.py) — `quat_cayley2` ($\mathrm{Cay}_{\mathbb{H}}(\boldsymbol{\omega}/2)$), `log_quat_cayley`, $O(T)$ Riemannian Lie-algebra backward, `SO(3)`/`SO(4)`/`SO(5)`, `GDN+NoPE`, `CoPE`, `LieRE`, static `SO(3)-RoPE`, `GeoPE-Additive`, `SO(3) QK-only`, and Larmor-base ablations.
  - [`graded_124m.py`](gauge_rope/graded_124m.py) — `124M` Layout-C (`2V + 8Ab + 2Pure-SO(3)`), `GeoPE-Additive` (`15` $v_0$ lanes), `Exact-Twin`, `Conformal-Abelian` (`4*atan(w/2)`), and fused 2-level Triton `tl.associative_scan` kernels.
  - [`graded_gqa_128.py`](gauge_rope/graded_gqa_128.py) — `1.25B` GQA `d_head = 128` micro-tiled (`TILE_NB = 8`) Triton training kernels, symmetric fused `T=1` Triton decode kernels (`Gauge-RoPE` & `Standard GQA RoPE`), and hybrid `124 FP8 + 4 BF16` KV quantization.
  - [`stage3_transfer.py`](gauge_rope/stage3_transfer.py) — Zero-leakage real-BPE `py_a5_dict` and `english_a5_ledger` v2 benchmarks.
- [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4, `v1.1`, and `v1.2` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — External peer reviews (`v1.0` & `v1.1`), immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Exact {$SO(3)\oplus 1$} Parallel Transport Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.2}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
