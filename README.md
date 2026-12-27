# `gauge-rope` — Non-Abelian Graded Fiber Gauge Attention (`SO(2) + SO(3)`) Inside Unmodified FlashAttention-3

> **Status:** **ACTIVE PAPER 2A TRACK (`2026-12-26`)** — All 4 pre-registered synthetic gates (`G1–G4`) passed via Graded Fiber (`SO(2) + Zero-Base SO(3)⊕1`), dual capability wedge & exact algebraic boundary (`A_5 / S_4` vs. `S_5`) established against both Abelian attention and authentic `ShortConv4` Gated DeltaNet (`K = 8..60`), and `124M` `FineWeb-Edu` H100 pilot + zero-retrain causal `SO(3)` autopsy completed (`$4.01` H100 + `~$1.50` Modal synthetic; `$0` local CPU for `G1–G4` and `K=8..60` sweeps).

---

## 1. Core Thesis & Graded Fiber Architecture

Paper 1 (`state-gated-rope`) replaced RoPE's token-index metronome with a causal Abelian `SO(2)` helix + Value rotation + 14-bit Dekker damping inside unmodified Hopper FlashAttention-3. Because `SO(2)` commutes, any fixed-depth Abelian Transformer remains trapped inside $TC^0$ and collapses to chance on non-solvable non-Abelian state tracking ($A_5$, $S_4$).

`gauge-rope` lifts rotary transport to 4D block-diagonal **Non-Abelian Orthogonal Gauge Transport** via unit quaternions ($S^3 \cong SU(2)$, acting via sign-invariant $SO(3) \oplus 1$: $T_g(v) = g \otimes v \otimes \bar{g}$), computed in exact $O(\log T)$ associative prefix scan depth while preserving **100% unmodified `is_causal=True` FlashAttention-3** and **write-once immutable KV caches**.

### Role-Split Graded Fiber (`graded_124m.py`, `20` L2-Resident Chains/Layer)
Uniform `SO(3)` / `SO(4)` passed `G1–G3` but failed `G4` (`semantic_offset` bandpass `0.35–0.43` vs. `0.95` Paper 1) and ran at `0.46–0.65×` H100 speed (`192` chains/layer). Partitioning heads and blocks cleanly solved both:
- **Vault Heads (`h = 0..2`, `N = 3`):** Pure NoPE (`Φ = 0, λ = 0`, zero scans, optional `I3` Dekker decay `λ_vault = 5×10⁻⁴` or `vault_mscale`).
- **Abelian Helical Heads (`h = 3..7`, `N = 5`):** Pure Paper-1 `SO(2)` rotary + `60+4` Dekker double-`bf16` damping (`ε = 0` on `h = 3..4` for exact `G4` bandpass; discourse + syntactic rulers on `h = 5..7`).
- **Graded Non-Abelian Heads (`h = 8..11`, `N = 4`):** `20` Abelian `SO(2)` pairs + **`5` Pure Zero-Base `SO(3)⊕1` blocks** (`ω_base = 0`, zero Larmor precession) using conformal double-Cayley **`quat_cayley2`** (zero trig, zero `rsqrt`, 5-op analytical VJP fused directly into Triton 2-level `tl.associative_scan` — `9.6×` fewer chains: `192 → 20` chains/layer) + `60+4` Dekker Q/K channels.

---

## 2. Synthetic Pre-Registered Gates `G1–G4` (`~83k` Matched Params, 3 Seeds, `$0` CPU)

| Arm (`~83k` params, 3 seeds) | **G1** `a5_compose` `L96 / L192` ↑ | **G2** `dyck2` `L96 / L160` pop ↑ | **G3** `pole_ov` (`H=1`) `U32` bal ↑ | **G4** `sem_offset` `dwell12 k468` ↑ (`1500` / `2000` st) |
|---|---:|---:|---:|---:|
| `standard_rope` | `0.020 / 0.021` | `0.784 / 0.653` | `0.159` | `0.043` / — |
| `paper1_so2_helical` | `0.015 / 0.020` | `0.775 / 0.646` | `0.375` | `0.946` / `0.993` |
| `per_block_so2_qkv` (Abelian ctrl) | `0.016 / 0.013` | `0.968 / 0.911` | `0.773` | `0.514` / — |
| `so4_qk_only` (no `V`-transport) | `0.204 / 0.072` | `0.881 / 0.762` | `0.655` | `0.376` / — |
| `su2_left_qkv` (uniform) | `0.159 / 0.028` | `0.989 / 0.959` | `0.812` | `0.435` / — |
| `so3_globe_qkv` (uniform) | `1.000 / 0.998` | `0.983 / 0.944` | `0.814` | `0.400` / — |
| `so4_twin_qkv` (uniform) | `0.979 / 0.938` | `0.988 / 0.956` | `0.818` | `0.354` / — |
| **`graded_so2_so3_cay2` (`_stab`)** | **`1.000 / 1.000`** | **`0.982 / 0.938`** | **`0.779`** | **`0.933` / `0.972`** (`mixed: 0.996`) |

- **All 4 Pre-Registered Gates PASS simultaneously** with Graded Fiber: `+98.5 pp` over Paper 1 & `+79.6 pp` over `so4_qk_only` on `A_5` (`G1`, proving Non-Abelian × Value-Transport synergy), `+20.7 pp` on `Dyck-2` (`G2`), `+40.5 pp` on single-head `pole_overwrite` (`G3`), and full recovery of Paper 1's bandpass (`0.972–0.996`, `G4`).

---

## 3. Dual Capability Wedge vs. Abelian Attention & Authentic `ShortConv4` Gated DeltaNet

Evaluating parameter-matched (`~85–87k`, `L = 2, d = 64`) architectures across composite non-Abelian state tracking + lossless associative recall (`a5_mqar_joint` with `K = 8..60` keys, zero state-ID labels; `s4_swap_mqar` 4-register swaps + KV recall; and `s5_swap` 5-register swaps) maps the exact theoretical boundary:

| Benchmark & Split | `per_block_so2_qkv` (Abelian Attn) | Authentic `ShortConv4` `gated_deltanet` | **`graded_so2_so3_cay2_stab`** |
|---|---:|---:|---:|
| `a5_compose` OOD `L96 / L192` (`3s`) | `0.016 / 0.013` | `0.048 / 0.016` | **`1.000 / 1.000`** |
| `a5_mqar_joint` pure MQAR `K16 / K32 / K60` | `1.000 / 0.992 / 0.941` | `0.979 / 0.822 / 0.502` *(cliff)* | **`1.000 / 0.972 / 0.938`** (`5s`) |
| `a5_mqar_joint` **Joint `K16 / K24 / K48 / K60` (`L96`)** | `0.091 / 0.078 / 0.042 / 0.043` | `0.119 / 0.093 / 0.058 / 0.049` | **`0.962 / 0.932 / 0.853 / 0.804`** (`5/5s`) |
| `a5_mqar_joint` **Joint `K16, L144`** | `0.080` | `0.117` | **`0.928`** (`5s`) |
| `s4_swap_mqar` **Joint `K16 / K24` (`L96`)** (`S_4 ⊂ SO(3)`) | `0.099 / 0.080` | `0.423 / 0.396` *(1/3 conv)* | **`0.953 / 0.934`** (`3/3s`, `L144: 0.850`) |
| `s5_swap` OOD `L96 / L192` (`S_5 ⊄ SO(3)`) | `0.009 / 0.009` | **`0.948 / 0.801`** | `0.007 / 0.009` *(exact algebraic ceiling)* |

- **Clean algebraic law:** Graded `SO(3)` gauge attention simultaneously beats Abelian attention (breaking $TC^0$ on $A_5$ and $S_4$) AND authentic `ShortConv4` Gated DeltaNet (avoiding linear recurrence's fixed-matrix associative-recall cliff at `K = 32..60` and $A_5$ OOD failure), while honestly terminating on $S_5$ (`|S_5| = 120`, mathematically non-embeddable in `SO(3)` without 4D Householder/reflection geometry).

---

## 4. `124M` `FineWeb-Edu` H100 Pilot (`$1.98`), Systems Bench (`$0.46`), & Zero-Retrain Causal Autopsy (`$0.53`)

### 4.1 Hardware Throughput & Hybrid FP8 KV-Cache Audit (`h100_graded_124m_bench.json`)
- **H100 80GB Compiled Throughput (`123.58M` params, `d_ff = 3062`, `20` chains/layer):** `375k–409k tok/s` (`T = 1k`, **`81.2%–83.0%`** of same-GPU standard RoPE) and `316k–333k tok/s` (`T = 4k`, **`82.9%–83.5%`**); `CUDAGraph` `T = 1` decode hits **`548 tok/s` (`B = 1`)** and **`12,200 tok/s` (`B = 32`)**.
- **Hybrid `60 FP8 + 4 BF16` Dekker KV Cache:** At `T = 16,384`, naive all-FP8 degrades attention cosine to `0.472–0.659`, whereas keeping just the 4 Dekker channels in `bf16` preserves **`0.99965`** cosine similarity across all head classes.

### 4.2 `124M` `500M`-Token Pilot & Zero-Retrain Causal `SO(3)` Autopsy (`autopsy_split_graded_124m_s0.json`)
Trained `split_graded_so2_so3_dekker_60_4` (`123.58M` params, `seed = 0`, `7,630` steps = `500M` `FineWeb-Edu` tokens, `$1.98`):

| Condition (`124M` Checkpoint, `seed = 0`) | `5M` FW NLL (`PPL`) ↓ | `WT-103` PPL ↓ | `LAMBADA` Acc (`PPL`) ↑ | Python PPL ↓ | `n=64 16k Q4` ↓ | `16k` Frozen Prose Ov/Un ↑ |
|---|---:|---:|---:|---:|---:|---:|
| **`split_graded` Baseline** *(raw / `+vm`)* | **`3.4559` (`31.69`)** | `60.39` | **`18.77%` (`134.47`)** | `26.98` | `3.592` (`3.561`) | `0.500 /` **`0.992`** |
| `I1_zero_so3` (zero `SO(3)` blocks) | `4.8772` (`131.26`) | `687.15` | `0.21%` (`4624.5`) | `280.66` | `5.569` | — |
| `I2a_rank1_proj` (Abelianize to 1D `SO(2)`) | `3.5106` (`33.47`) | `65.03` | `17.62%` (`141.59`) | `28.04` | `3.661` | — |
| `I2b_rank1_normpres` (exact angle, 1D axis) | `3.5194` (`33.76`) | `65.81` | `17.27%` (`147.54`) | `27.78` | `3.672` | — |
| `I3_vault_decay_5e4` (zero-retrain `λ_v=5e-4`) | `3.4561` (`31.69`) | `60.49` | `18.77%` (`134.49`) | `27.01` | **`3.542`** | `0.773 / 0.836` |
| **`I3_vault_decay_5e4` (active during probe)** | `3.4561` (`31.69`) | `60.49` | `18.77%` (`134.49`) | `27.01` | **`3.542`** | **`0.930 / 0.805`** *(boiler `0.891/0.828`)* |

- **Part A — Real Language Learns Genuine 3D Non-Abelian Geometry:** Across `FineWeb-Edu`, `Python`, and `LAMBADA`, the 20 `SO(3)` blocks never collapsed to Abelian `SO(2)`: **`effective_rank = 2.14`** (`2.00` Python, `2.11` LAMBADA), **`rank23_energy = 29.5%`**, **`quat_commutator_norm = 0.511`** (`0.617` fast heads), and **exact vs. Abelianized path-order holonomy divergence = `125.5°`** (`t = 1023`, already `105.6°` at `t = 16`).
- **Part B — Non-Abelian Axes Are Causally Load-Bearing:** Even preserving exact per-token rotation magnitudes (`I2b_rank1_normpres`), collapsing 3D rotation axes onto their top principal 1D `SO(2)` axis degraded every benchmark (`+0.064` nats FW, `+5.4` PPL WT-103, `-1.5 pp` / `+13.1` PPL LAMBADA, `+0.080` `16k Q4`).
- **Part C — Vault Decay `I3` Cures the `16k` Overwrite Trade-Off:** Baseline's pure-NoPE vault achieved `99.2%` untouched / `50.0%` overwritten `16k` prose recall; adding `λ_vault = 5×10⁻⁴` improved `16k doc Q4` (`-0.050` nats) and lifted `16k` recall to **`77.3% / 83.6%` zero-retrain** and **`93.0% / 80.5%` prose (`6.25%` stale err) / `89.1% / 82.8%` boilerplate** with `I3` active during the frozen-clock probe—beating every Paper-1 streaming arm on balanced `16k` recall.

---

## 5. Artifacts & Next Steps
- Pre-registration: [`PREREG.md`](PREREG.md)
- Core engines & tests: [`gauge_rope/graded_124m.py`](gauge_rope/graded_124m.py) · [`gauge_rope/layers.py`](gauge_rope/layers.py) · [`modal_gauge_124m.py`](modal_gauge_124m.py) · [`modal_autopsy_124m.py`](modal_autopsy_124m.py) · [`tests/`](tests/)
- All 25 result JSONs: [`results/`](results/)
- **Next milestone:** 3-seed `124M` confirmatory comparison with `λ_vault = 5×10⁻⁴` trained in (plus `85/15` prose+code & optional `O(4)` / reflection extension test for $S_5$) once Paper 1 `v0.5.0` grants are submitted.
