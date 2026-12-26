# Pre-Registration & Architecture Spec: Non-Abelian Helical Gauge Attention (`gauge-rope`)

- **Date:** `2026-12-25`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope` (clean sibling repo; Paper 1 `state-gated-rope` remains frozen at `v0.4.0`)
- **Paper 2 Hypothesis:** Lifting Paper 1's 2D Abelian rotary transport ($SO(2)^{d/2}$) to 4D block-diagonal **Non-Abelian Orthogonal Gauge Transport** ($SU(2)_L$, $SO(3) \oplus 1$, or $SO(4) = (SU(2)_L \times SU(2)_R)/\mathbb{Z}_2$) breaks the $TC^0$ expressivity wall of Abelian Transformers (achieving $NC^1$-complete non-Abelian state tracking via $A_5 \subset SO(3)$) while preserving **100% unmodified `is_causal=True` FlashAttention**, **write-once immutable KV caches**, **orthogonal Value phase transport**, and **helical damping**.

---

## 1. Geometric & Algebraic Specification

Partition each attention head $d_{\text{head}}$ (divisible by `4`) into $B_4 = d_{\text{head}} / 4$ four-dimensional blocks, identifying each $\mathbb{R}^4$ block with the quaternion algebra $\mathbb{H} = \{v_0 + v_1 \mathbf{i} + v_2 \mathbf{j} + v_3 \mathbf{k}\}$.

### 1.1 Causal Step Generator & Exact $O(\log T)$ Associative Scan
At token $t$, each head $h$ and block $b$ produces an axis-angle Lie-algebra increment $\omega_{t,h,b} \in \mathbb{R}^3$ modulated by a role-adaptive novelty gate (unifying repeat-freezing filler invariance $\epsilon \to 0$ and consecutive-move counting $\epsilon \to 1$):

$$g_{t,h} = \epsilon_h + (1 - \epsilon_h)\, g_{t,h}^{\text{EMA}} \in (0, 1], \qquad \omega_{t,h,b} = g_{t,h} \cdot a_{t,h,b}(x_t),$$

mapped onto the unit 3-sphere $S^3 \cong SU(2)$ via the exact smooth exponential map (Taylor-regularized for $\|\omega\| < 10^{-3}$ so gradients at $\omega = 0$ are finite and smooth):

$$u_{t,h,b} = \exp(\omega_{t,h,b}) = \left(\cos\|\omega\|,\; \frac{\sin\|\omega\|}{\|\omega\|}\,\omega\right) \in SU(2).$$

Because Hamilton multiplication $\otimes$ is associative, the cumulative causal gauge state

$$G_{0,h,b} = u_{0,h,b}, \qquad G_{t,h,b} = u_{t,h,b} \otimes G_{t-1,h,b} = u_{t,h,b} \otimes \cdots \otimes u_{0,h,b}$$

is computed in exact **$O(\log T)$ parallel depth** via a Kogge-Stone associative prefix scan (renormalized to unit length per doubling step for zero norm drift), with **$O(1)$ inference state** ($4$ or $8$ floats per 4D block).

### 1.2 Unmodified FlashAttention & Write-Once KV-Cache Factorization
For any orthogonal block action $T_G \in O(4)$ satisfying $T_{G_2} \circ T_{G_1} = T_{G_2 G_1}$ and $T_G^\top = T_{G^{-1}}$:

$$\tilde{q}_m = T_{G_m}^\top(q_m), \qquad \tilde{k}_n = T_{G_n}^\top(k_n), \qquad \tilde{v}_n = T_{G_n}^\top(v_n), \qquad o_m = T_{G_m}\!\left(\sum_{n \le m} \alpha_{m,n} \tilde{v}_n\right).$$

Orthogonality guarantees exact causal relative non-Abelian holonomy on **both** QK inner products and Value aggregation:

$$\langle \tilde{q}_m, \tilde{k}_n \rangle = \langle q_m,\; T_{u_m \cdots u_{n+1}}(k_n) \rangle, \qquad o_m = \sum_{n \le m} \alpha_{m,n}\, T_{u_m \cdots u_{n+1}}(v_n),$$

with zero retroactive KV-cache mutation and 100% compatibility with `F.scaled_dot_product_attention(..., is_causal=True)` plus Paper 1's 2-channel (or 14-bit Dekker 4-channel) helical damping $-\lambda_h (C_m - C_n)$.

### 1.3 Exact 4D Group Representation Ladder
1. **`su2_left_qkv` ($SU(2)_L$, 1 quaternion/block):** $T_g(v) = g \otimes v$. Non-Abelian ($2I \subset SU(2)$ is $NC^1$-complete), isoclinic (rotates both orthogonal planes together), outputs all 4 quaternion components directly from a single reference vector $v_0 = (1, 0, 0, 0)$.
2. **`so3_globe_qkv` ($SO(3) \oplus 1$, 1 quaternion/block):** $T_g(v) = g \otimes v \otimes \bar{g}$. Literal 3D globe rotation on $(v_1, v_2, v_3)$ with a real **fixed pole axis** (leaves vectors along $\hat{n}$ invariant while flipping the orthogonal plane $180^\circ$) plus an unrotated NoPE channel $v_0$, sign-invariant under $g \leftrightarrow -g$.
3. **`so4_twin_qkv` ($SO(4) = (SU(2)_L \times SU(2)_R)/\mathbb{Z}_2$, 2 quaternions/block):** $T_{(g^L, g^R)}(v) = g^L \otimes v \otimes \overline{g^R}$ with $G_t^L = u_t^L \otimes G_{t-1}^L$ and $G_t^R = u_t^R \otimes G_{t-1}^R$. Strictly nests Paper 1's `SO(2) × SO(2)` (two independent 2D rotary frequencies per 4D block) when the $\mathbf{j}, \mathbf{k}$ axes are zero, while unlocking full 4D non-Abelian holonomy and **fixed-2D-plane selective erasure** when turned on.

---

## 2. Six-Arm Parameter-Matched Experimental Design

All 6 arms use the exact same 2-layer pre-norm `RMSNorm` + GELU MLP causal Transformer (`d_model = 64`, `n_layers = 2`, strictly parameter-matched within `< 0.5%` via per-arm `d_ff` adjustment; `n_heads = 4` on Benchmarks 1, 2, 4, and **`n_heads = 1`** on Benchmark 3):

| Arm | Geometry | Value Transport | Helical Fog | Causal Role in Factorial |
|---|---|---:|---:|---|
| `standard_rope` | Fixed index $SO(2)$ | No | No | Standard Transformer baseline |
| `paper1_so2_helical` | Paper 1 EMA $SO(2)$ | Yes | Yes | Paper 1 Abelian champion baseline |
| `so4_qk_only` | Twin-Gyro $SO(4)$ | **No** | Yes | Isolates Non-Abelian $\times$ Value Transport synergy |
| `su2_left_qkv` | Left Quaternion $SU(2)_L$ | Yes | Yes | Minimal 1-quat non-Abelian action |
| `so3_globe_qkv` | 3D Globe $SO(3) \oplus 1$ | Yes | Yes | Fixed-pole 3D rotation + invariant lane |
| `so4_twin_qkv` | Twin-Gyro $SO(4)$ | Yes | Yes | Full 4D group nesting Paper 1's $SO(2)^2$ |

---

## 3. Four Diagnostic Benchmarks

1. **`a5_compose` (Non-Abelian $A_5$ Word Problem — The $NC^1$ Barrier):**
   - Exact 60-element alternating group $A_5$ (rotational symmetries of the regular icosahedron, smallest non-solvable group; chance = `1.67%`).
   - Sequence: `START` followed by $L$ moves drawn from 5 fixed non-commuting generators of $A_5$ (plus optional `IDENTITY` / filler). Multi-position causal supervision during training over `L = 1 .. 24`; evaluated at ID `L = 16` and strict OOD **`L = 48` (`2×`), `L = 96` (`4×`), `L = 192` (`8×`)**, plus `L = 48 + 96` filler.
2. **`dyck2_stack` (Order-Sensitive Two-Type Nested Brackets + Filler):**
   - Two bracket types `()` and `[]` interleaved with neutral filler tokens; task predicts the exact **top-of-stack opening bracket** (or `EMPTY` when balanced: 3 classes; plus an auxiliary variant predicting the top-2 stack signature: 7 classes, chance `14.3%`) across random nesting paths.
   - Train up to length `L = 32` (max depth `6`); evaluate OOD at `L = 96` (`3×`, depth up to `12`) and `L = 160` (`5×`, depth up to `16`) and with `3×` filler bursts.
3. **`pole_overwrite` (Single-Head Selective Multi-Key Overwrite — `n_heads = 1`):**
   - Strict **`n_heads = 1`** (`d_model = 64, d_head = 64`, `16` 4D blocks) so Paper 1 cannot offload untouched facts onto a spare vault head.
   - 4 initial keys (2 active + 2 untouched), trained at `U = 6..10` overwrites (`filler = 16..32`), evaluated OOD at **`U = 24` and `U = 48`** novel overwrites (`filler = 64, 128`) on both overwritten latest-value accuracy and untouched early-fact retention.
4. **`semantic_offset` (Paper 1 Bandpass Regression Check):**
   - Exact variable-dwell semantic-offset recall (`n_states = 16`, ID `max_dwell = 5` → OOD `max_dwell = 12`, interior offsets `k ∈ {4, 6, 8}`), confirming zero regression of Paper 1's `99%` bandpass capability.

---

## 4. Pre-Registered Pass / Kill Gates (Locked Prior to Training)

Evaluated across **3 random seeds (`0, 1, 2`)** (`n_eval = 1,024` per split):

- **Gate G1 (Decisive — $NC^1$ Non-Abelian Separation on `a5_compose`):**
  At least one of `{su2_left_qkv, so3_globe_qkv, so4_twin_qkv}` reaches **`>= 0.85`** accuracy at OOD `L = 96` (`4×`) and **`>= 0.70`** at OOD `L = 192` (`8×`), beating both `standard_rope` and `paper1_so2_helical` by **`>= +40 pp`**, AND beating `so4_qk_only` by **`>= +30 pp`** (proving Value-transport synergy).
- **Gate G2 (Order-Sensitive Nested Stack on `dyck2_stack`):**
  Winning gauge arm beats `paper1_so2_helical` and `standard_rope` by **`>= +15 pp`** on OOD `L = 96` top-2 stack signature tracking.
- **Gate G3 (Single-Head Pole Protection on `pole_overwrite`, `n_heads = 1`):**
  Winning gauge arm beats `paper1_so2_helical` by **`>= +10 pp`** on OOD `U = 32` balanced accuracy `0.5 * (overwritten + untouched)`.
- **Gate G4 (Zero Paper-1 Regression on `semantic_offset`):**
  `so4_twin_qkv` reaches **`>= 0.95`** on OOD `dwell12` interior `k ∈ {4, 6, 8}`.
- **Hard Kill Rule:** If **Gate G1 fails** across all 3 non-Abelian arms (`< 0.85` at OOD `L = 96` or `< +40 pp` margin over Paper 1), **abort Paper 2A** and pivot to Paper 2B (Dynamic-Horizon Zoom + Signed Elevator + Llama Retrofit).
