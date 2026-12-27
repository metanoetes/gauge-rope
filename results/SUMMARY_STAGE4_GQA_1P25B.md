# Stage 4 (Wave 4C) — `1.25B` GQA (`d_head = 128`, `124+4` Dekker) Pure `SO(3)⊕1` H100 Systems Benchmark

- **GPU:** `NVIDIA H100 80GB HBM3` · **Wall Time:** `1232.79s` (**`\$1.47`**)
- **Primary Backbone (`16:4` GQA):** `24L, d=2048, H_q=16, H_kv=4, d_head=128`, `1` Vault + `2` Abelian + `1` Pure 31-Block `SO(3)⊕1` KV group
- **Parameter Parity (`16:4`):** `standard_gqa_rope` `1,166,379,008` (`d_ff=5504`) vs. `graded_gqa_so3_124_4` `1,167,018,272` (`d_ff=5472`, diff `0.0548%`)
- **Micro-Tiled (`TILE_NB=8`) Triton Parity (`fp32`):** `16:4` fwd `1.91e-06` / bwd `2.00e-07`; `16:8` fwd `3.81e-06` / bwd `2.20e-07`; `T=1` decode vs. prefill max `|Δ logit|` = `0.0209179`

## 1. `1.25B` GQA Training (`torch.compile` `bf16`) & `CUDAGraph` `T = 1` Decode (`KV = 4,096`)

| Regime (`1.25B` GQA `d_head=128` on H100) | `standard_gqa_rope` | **`graded_gqa_so3_124_4` (Micro-Tiled `TILE_NB=8`)** | Ratio |
|---|---:|---:|---:|
| **`16:4` Train `T = 1,024`** (`B=8`, `tok/s`) | `73,965.6` (`16.46 GB`) | **`63,194.9`** (`17.8 GB`) | **`0.854×`** |
| **`16:4` Train `T = 4,096`** (`B=2`, `tok/s`) | `63,929.3` (`16.47 GB`) | **`54,907.4`** (`17.8 GB`) | **`0.859×`** |
| **`16:4` Train `T = 16,384`** (`B=1`, `tok/s`) | `43,913.0` (`30.78 GB`) | **`40,611.0`** (`33.3 GB`) | **`0.925×`** |
| **`16:4` `CUDAGraph` `B=1`** (`KV=4k`, `tok/s`) | `353.9` (`2.826 ms`) | **`207.5`** (`4.82 ms`) | **`0.586×`** |
| **`16:4` `CUDAGraph` `B=32`** (`KV=4k`, `tok/s`) | `5,964.8` (`5.365 ms`) | **`4,139.4`** (`7.731 ms`) | **`0.694×`** |
| **`16:8` (2-Timescale `SO(3)`) Train `T = 4,096`** (`B=2`) | `61,854.8` | **`52,353.3`** | **`0.846×`** |
| **`16:8` (2-Timescale `SO(3)`) `CUDAGraph` `B=32`** | `4,240.7` | **`3,253.0`** | **`0.767×`** |

## 2. Live `T = 65,536` (`64k`) Single-Layer FA3, Hybrid `124 FP8 + 4 BF16` KV, & `cayley_quat_scan` Precision

- **64k Forward:** `84.01 ms`, Peak VRAM `1.87 GB`, max `|z_dekker| = 4470.5`
- **Dekker `124+4` vs. Single-`bf16` Logit Error (`t=65,535`):** **`0.016775` nats** vs. `6.0542` nats
- **64k Hybrid `124 FP8 + 4 BF16` KV Cosine:** **`0.999664`** (Pure `SO(3)` group: **`0.999663`**) vs. Naive All-128 FP8: `0.414700`
- **64k `fast_cayley_quat_scan` vs. `fp64`:** finite=`True`, unit-norm drift=`1.80e-07`, max `SO(3)` angle err=`0.0634°`, bwd rel err=`4.00e-06` (cos `1.0000000`)
