# `gauge-rope` — Non-Abelian Graded-Fiber Gauge Attention (`SO(3)⊕1`) Inside Unmodified FlashAttention-3

[![Release](https://img.shields.io/badge/release-v1.0-teal.svg)](PAPER.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Release `v1.0` (`2026-12-27`):** Complete paper, vector figures, Triton kernels, 3-seed real-BPE `124M` pretraining + Causal `SO(3)` Autopsy, symmetric 3-seed Stage-3 stateful transfer (`v1.4` + `v1.5`), and `1.25B` GQA `d_head = 128` H100 `64k` systems benchmark — all backed by immutable pre-registrations and committed raw JSON logs.
> - **Compiled Paper PDF:** [`paper/gauge_rope.pdf`](paper/gauge_rope.pdf) ([LaTeX source](paper/main.tex) · [Markdown manuscript](PAPER.md) · [Figure generator](paper/generate_figures.py))
> - **Companion Papers:** Paper 1A [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (1D Abelian $SO(2)$, `v0.6.0`) · Paper 1B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) ($2\text{D}{+}T$ video world models & physical KV eviction, `v1.0`)

---

## Key Results at a Glance

By partitioning attention heads into three CTA-uniform roles—**Vault** (NoPE + 14-bit Dekker decay), **Abelian $SO(2)$** (semantic clock), and **100% Head-Pure Zero-Base $SO(3)\oplus 1$** via conformal double-Cayley `quat_cayley2`—`Gauge-RoPE` embeds exact non-Abelian parallel transport into **100% unmodified Hopper FlashAttention-3** with write-once immutable KV caches and $O(T)$ memory:

| Stage | Scope & Artifact | Verified Headline Result |
| :--- | :--- | :--- |
| **Stage 1: Synthetic Wedge & ADE Boundary** | `78` matched models (`~80k–87k`), `3–5` seeds ([SUMMARY_STAGE1.md](results/SUMMARY_STAGE1.md)) | Upgraded **`GDN + NoPE`** hybrids lift pure $K=60$ MQAR to `0.983–0.991` and solve $S_4/S_5$ (`0.996`), yet collapse to chance on rotational $A_5$ (`0.014–0.054`). `Gauge-RoPE` achieves **`1.000`** ($A_5$ `L=192`), **`0.962 / 0.804`** ($A_5$+MQAR `K=16/60`), and **`0.953`** (`3/3` $S_4$+MQAR) inside FA3; $S_5$ (`0.007`) and $SO(5)$ (`0.139 ± 0.228`) expose the exact ADE rotational-vs-reflection boundary. |
| **Stage 2: Real-BPE `124M` Pretraining & Causal `SO(3)` Autopsy** | `500.04M` tokens (`85%` FineWeb-Edu + `15%` Python), `3` seeds ([SUMMARY_STAGE2_3SEED.md](results/SUMMARY_STAGE2_3SEED.md)) | Beats both `standard_rope` and its Abelian `Exact-Twin` **`3/3` seeds** on every in-distribution LM/code NLL and `16k` Single-Doc LM metric (`FW 5M = 3.5099 ± 0.0010` vs. `3.5326 / 3.5791`; `Py ≥12-ind = 2.8650 ± 0.0095` vs. `2.9439 / 3.0054`; `doc16k Q4 +vm = 3.5436`, `-0.235` nats over oracle Static YaRN) at **`89.7%` of RoPE speed** (`1.28×` faster than `Exact-Twin` at `4k`, preventing `Twin s1`'s phase-aliasing spike). Zero-retrain causal autopsies verify **`6.30 ± 0.02×`** `axis_proj` growth, `eff_rank = 2.097`, and **`+0.1124` `FW 5M` / `+10.51` `WT-103` PPL / `+0.437` `Py ≥12-ind`** degradation under norm-preserving 3D→1D `I2b` knockout (leaving all 15 $v_0$ lanes intact). |
| **Stage 3: Real-BPE `124M` Stateful Transfer & Low Forgetting** | Unrestricted `50,304`-vocab $A_5$ (`L_train ∈ [4,20] → L=192`, zero CoT), `3` seeds ([SUMMARY_STAGE3_3SEED.md](results/SUMMARY_STAGE3_3SEED.md)) | Frozen `v1.4` exposes the KL/LR Fisher barrier (`1/3` full OOD + `1/3` late pure-`SO(3)` breakout vs. `0/3` Twin/RoPE; Wave 4B-3 `NO-GO`). Pre-registered symmetric `v1.5` on unseen-distractor `english_a5_ledger` v2 rescues held-out `s2` alongside `s0`: **`2/3` `SO(3)` full OOD grokking (`L96 = 85.2% / 77.0%`, `K=32 L96 = 82.0% / 72.3%`, `I2b L96 → 3.1% / 7.0%`)** with **`2.6×–4.0×` lower LM forgetting** (`ΔFW = +0.0423 / +0.0505`, `ΔPy = +0.0171 / +0.0219`) than non-grokked `SO(3) s1` (`+0.1334 / +0.0662`), non-strawman `Exact-Twin` (`L16 = 67.6% / 60.5%`, `0/3` OOD `5.3%`, `+0.1426`), and `RoPE` (`0/3`, `6.4%`, `+0.1227`). |
| **Stage 4: `1.25B` GQA (`d_head = 128`) H100 & `64k` Scaling** | `1.17B` (`16:4`) & `1.22B` (`16:8`) GQA on H100 ([SUMMARY_STAGE4_GQA_1P25B.md](results/SUMMARY_STAGE4_GQA_1P25B.md)) | Micro-tiled (`TILE_NB = 8`) Triton kernels reach **`85.9%` (`4k`) / `92.5%` (`16k`)** of compiled `standard_gqa_rope`, **`0.0634°` max $SO(3)$ drift / `4.0e-6` bwd rel err vs. `fp64`** across `65,536` consecutive non-Abelian products, `361×` sharper `124+4` Dekker decay (`0.0168` vs. `6.054` nats), and **`0.999664` cosine at `64k`** with only **`+1.56%` total KV overhead** (`124 FP8 + 4 BF16` `K`, `128 FP8` `V` vs. `0.4147` naive all-FP8). |

---

## Quickstart (<3s on CPU)

```bash
pip install -e ".[dev]"
python quickstart.py
```

`quickstart.py` verifies `quat_cayley2` non-commutativity and exact unit norm, relative holonomy invariance inside standard dot-product attention, Layout-C (`d_head = 64`) forward execution, and Stage-4 GQA (`d_head = 128`) write-once KV-cache `T=1` decode vs. parallel prefill parity.

## Running Tests & Reproducing Figures / Paper

```bash
# Full mathematical, causality, Layout-C, Stage-3, and Stage-4 GQA CPU unit-test suite
pytest -q tests/

# Regenerate all 5 vector PDF/PNG paper figures directly from committed raw JSONs
python paper/generate_figures.py

# Recompile paper/gauge_rope.pdf (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex && mv main.pdf gauge_rope.pdf
```

## Repository Layout

- [`gauge_rope/`](gauge_rope/) — Core PyTorch & Triton implementations:
  - [`layers.py`](gauge_rope/layers.py) — `quat_cayley2`, $O(T)$ Riemannian Lie-algebra backward, `SO(3)`/`SO(4)`/`SO(5)` synthetic & GDN+NoPE hybrids.
  - [`graded_124m.py`](gauge_rope/graded_124m.py) — `124M` Layout-C (`2V + 8Ab + 2Pure-SO(3)`) + `Exact-Twin` + fused 2-level Triton `tl.associative_scan` kernels.
  - [`graded_gqa_128.py`](gauge_rope/graded_gqa_128.py) — `1.25B` GQA `d_head = 128` micro-tiled (`TILE_NB = 8`) Triton kernels + hybrid `124 FP8 + 4 BF16` KV quantization.
  - [`stage3_transfer.py`](gauge_rope/stage3_transfer.py) — Zero-leakage real-BPE `py_a5_dict` and `english_a5_ledger` v2 benchmarks.
- [`modal_gauge_124m.py`](modal_gauge_124m.py), [`modal_autopsy_124m.py`](modal_autopsy_124m.py), [`modal_stage3_transfer.py`](modal_stage3_transfer.py), [`modal_stage4_gqa_1p25b.py`](modal_stage4_gqa_1p25b.py) — Reproducible Modal H100 runners.
- [`paper/`](paper/) — `main.tex`, `references.bib`, `generate_figures.py`, vector `figures/`, and compiled [`gauge_rope.pdf`](paper/gauge_rope.pdf).
- [`results/`](results/) — All committed Stage 1–4 raw JSON logs and audited `SUMMARY_STAGE*.md` dossiers.
- `PREREG_*.md` — Immutable pre-registration documents and disclosed [`PREREG_STAGE3_V15_STEP2_WAIVER.md`](PREREG_STAGE3_V15_STEP2_WAIVER.md).

## Citation

```bibtex
@misc{wei2026gaugerope,
  title={Non-Abelian Graded-Fiber Gauge Attention: Exact {$SO(3)\oplus 1$} Parallel Transport Inside Unmodified {FlashAttention-3}},
  author={Wei, Peter},
  year={2026},
  howpublished={\url{https://github.com/metanoetes/gauge-rope}},
  note={Release v1.0}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
