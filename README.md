# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention

[![Release](https://img.shields.io/badge/release-v1.1-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.1` (`2026-12-27`):** Mechanism, complexity-theory, and hardware-feasibility closure addressing all critiques from independent senior peer review ([`REFEREE_REPORT.md`](REFEREE_REPORT.md)) under immutable pre-registration ([`PREREG_V11_MECHANISM_CLOSURE.md`](PREREG_V11_MECHANISM_CLOSURE.md)): adds 3-seed **Conformal-Abelian `SO(2)^30`** (`4*atan(w/2)`) control, 3-seed **Random-Axis `I2b` + Paired `+1,000`-step `I2b` Recovery** with paired bootstrap 95% CIs, Stage-1 **`CoPE`** and **Larmor-base** ablations, an explicit **`PASS / FAIL / WAIVER` Pre-Registration Scorecard**, full decode disclosure, and Lie-group/quaternion RoPE literature positioning (`LieRE`, `GeoPE`, `QuatRoPE`, `SO(3)-RoPE`).
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via conformal double-Cayley `quat_cayley2`—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified standard scaled dot-product attention** (PyTorch `F.scaled_dot_product_attention` / FlashAttention, compatible with FA2/FA3/cuDNN SDPA) with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Synthetic Wedge, `CoPE`, & ADE Boundary** | `90` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_STAGE1.md](results/SUMMARY_STAGE1.md), [SUMMARY_V11_MECHANISM_CLOSURE.md](results/SUMMARY_V11_MECHANISM_CLOSURE.md)) | Upgraded **`GDN + NoPE`** hybrids (`0.983–0.991` pure MQAR, `0.996` $S_5$) and parameter-matched **`CoPE`** (`0.947` pure MQAR) both collapse to chance on rotational $A_5$ (`0.014–0.054` / `0.017–0.047`). `Gauge-RoPE` achieves **`1.000`** ($A_5$ `L=192`), **`0.962 / 0.804`** ($A_5$+MQAR `K=16/60`), and **`0.953`** (`3/3` $S_4$+MQAR) inside unmodified SDPA; $S_5$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) expose the exact ADE boundary. |
| **Stage 2: `124M` Mechanism Study, Conformal-Abelian Control, & Paired Recovery** | `500.04M` tokens (`85%` FW + `15%` Py), `4` arms × `3` seeds ([SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md), [SUMMARY_V11_MECHANISM_CLOSURE.md](results/SUMMARY_V11_MECHANISM_CLOSURE.md)) | Beats `standard_rope`, linear `Exact-Twin`, and pre-registered **`Conformal-Abelian SO(2)^30`** (`4*atan(w/2)`) **`3/3` seeds** on `FW 5M` (`3.5099 ± 0.0010` vs. `3.5326 / 3.5791 / 3.5786`) and `Py ≥12-ind` (`2.8650` vs. `2.9439 / 3.0054 / 2.9969`) at **`89.7%`** of RoPE training speed — proving conformal `cayley2` explains variance stability (`5.7×` tighter SD) but none of the mean LM win. *(Honest pre-reg misses: `S2-G1 WT-103` `2/3` `FAIL`; `S2-G2` native `16k` KV `0.638` raw / `0.771` `+vm` `FAIL`.)* Paired **`+1,000`-step `I2b` recovery** (identical `quat_cayley2` & all 15 $v_0$ lanes) shows `92.1%` of the zero-shot `I2b` FineWeb shock (`+0.1124`; random-axis `+0.2715`) heals under fine-tuning, while a persistent **`+0.0082 ± 0.0006` nats `FW 5M` (`p < 1e-4`, `3/3`), `+0.94` `WT-103` PPL (`3/3`), and `+0.0449` `Py ≥12-ind` (`3/3`)** 3D capacity gap remains. |
| **Stage 3: `124M` Real-BPE Stateful Transfer & Low Forgetting** | Unrestricted `50,304`-vocab $A_5$ (`L_train ∈ [4,20] → L=192`, zero CoT), `3` seeds ([SUMMARY_STAGE3_3SEED.md](results/SUMMARY_STAGE3_3SEED.md)) | Frozen confirmatory `v1.4` fails held-out seeds (`0/4`, `FAIL`; Wave 4B-3 halted `NO-GO`). Second-generation pre-registered symmetric `v1.5` on unseen-distractor `english_a5_ledger` v2 rescues held-out `s2` alongside `s0`: **`2/3` `SO(3)` full OOD (`L96 = 85.2% / 77.0%`, `K=32 L96 = 82.0% / 72.3%`, `I2b → 3.1% / 7.0%`; disclosed `+0.0005`-nat waiver)** with **`2.6×–4.0×` lower LM forgetting** than non-grokked `SO(3) s1`, non-strawman `Exact-Twin` (`0/3` OOD), and `RoPE` (`0/3`). |
| **Stage 4: `1.25B` GQA (`d_head = 128`) H100 & `64k` Systems Scaling** | `1.17B` (`16:4`) & `1.22B` (`16:8`) GQA on H100 ([SUMMARY_STAGE4_GQA_1P25B.md](results/SUMMARY_STAGE4_GQA_1P25B.md)) | Micro-tiled (`TILE_NB = 8`) Triton kernels reach **`85.9%` (`4k`) / `92.5%` (`16k`)** of compiled GQA RoPE **training** throughput and **`0.586×` (`B=1`) / `0.694×` (`B=32`)** unfused `CUDAGraph` decode (`0.767×` at `16:8`), with **`0.0634°` max $SO(3)$ drift / `4.0e-6` bwd rel err vs. `fp64`** across `65,536` products, `361×` sharper `124+4` Dekker decay, and **`0.999664` cosine at `64k`** (`+1.56%` total KV overhead vs. `0.4147` all-FP8). |

---

## Quickstart (<3s on CPU)

```bash
pip install -e ".[dev]"
python quickstart.py
```

`quickstart.py` verifies `quat_cayley2` non-commutativity and exact unit norm, relative holonomy invariance inside standard dot-product attention, Layout-C (`d_head = 64`) forward execution, and Stage-4 GQA (`d_head = 128`) write-once KV-cache `T=1` decode vs. parallel prefill parity.

## Running Tests & Reproducing Figures / Paper

```bash
# Full mathematical, causality, Layout-C, v1.1 Conformal-Abelian/Recovery/CoPE, Stage-3, and Stage-4 GQA unit-test suite (51/51 passing, Python 3.12)
pytest -q tests/

# Regenerate all 5 vector PDF/PNG paper figures directly from committed raw JSONs
python paper/generate_figures.py

# Recompile paper/gauge_rope.pdf (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex && mv main.pdf gauge_rope.pdf
```

## Repository Layout

- [`gauge_rope/`](gauge_rope/) — Core PyTorch & Triton implementations:
  - [`layers.py`](gauge_rope/layers.py) — `quat_cayley2`, $O(T)$ Riemannian Lie-algebra backward, `SO(3)`/`SO(4)`/`SO(5)`, `GDN+NoPE`, `CoPE`, and Larmor-base ablations.
  - [`graded_124m.py`](gauge_rope/graded_124m.py) — `124M` Layout-C (`2V + 8Ab + 2Pure-SO(3)`), `Exact-Twin`, `Conformal-Abelian` (`4*atan(w/2)`), and fused 2-level Triton `tl.associative_scan` kernels.
  - [`graded_gqa_128.py`](gauge_rope/graded_gqa_128.py) — `1.25B` GQA `d_head = 128` micro-tiled (`TILE_NB = 8`) Triton kernels + hybrid `124 FP8 + 4 BF16` KV quantization.
  - [`stage3_transfer.py`](gauge_rope/stage3_transfer.py) — Zero-leakage real-BPE `py_a5_dict` and `english_a5_ledger` v2 benchmarks.
- [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_v11_recovery.py`](modal_v11_recovery.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4 and `v1.1` raw JSON logs and audited `SUMMARY_*.md` dossiers.
- [`REFEREE_REPORT.md`](REFEREE_REPORT.md) & `PREREG_*.md` — Independent peer review, immutable pre-registration documents, and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Exact {$SO(3)\oplus 1$} Parallel Transport Inside Unmodified {FlashAttention}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.1}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
