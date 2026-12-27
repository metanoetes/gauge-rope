# Pre-Registration: Stage 3 Seed-0 — Real-BPE `124M` Non-Abelian Stateful Transfer PoC

- **Date:** `2026-12-27`
- **Repository:** `/Users/peterwei/wokshop/gauge-rope`
- **Governing Audit:** Approved by Fresh `Gemini Neon (XHigh)` Stage-2 Seed-0 Review (`7c63bc69`, verdict `GO_STAGE_3_SEED0`) and workspace [PREFLIGHT_CHECKLIST.md](file:///Users/peterwei/wokshop/PREFLIGHT_CHECKLIST.md).
- **Budget Cap (Stage 3 Seed-0 PoC):** **`~$2.00–$2.50` Modal H100** (Phase 3.1 2-LR sweep on `py_a5_pure`: `~$0.80`; Phase 3.2 `py_a5_dict` + `english_a5` + `random_init` controls + `I2b` knockouts + forgetting audits: `~$1.30–$1.60`).
- **Strategic Role:** This Seed-0 PoC is the **binary unlock gate** for BOTH:
  1. Unlocking Stage 2 + Stage 3 **Seeds `1, 2`** (`~$11–$13`) to finalize Paper 2A (`7.5–8.0/10`), AND
  2. Clearing the `gauge-rope` feeder half of **Bridge 3** (`gauge-worldline` Paper 3 in [PREFLIGHT_CHECKLIST.md](file:///Users/peterwei/wokshop/PREFLIGHT_CHECKLIST.md)).

---

## 1. Anti-Confound Design Rules (Zero Positional Wrap, Zero CoT Leakage, Zero Handicap)

1. **100% Unmodified GPT-2 BPE Vocabulary (`50,304` tokens) & Strict `T <= 1024` Budget:**
   - Every evaluation length up to **`L_eval = 192` moves** MUST fit strictly inside **`T <= 1024` GPT-2 BPE tokens** so `standard_rope_124m` experiences **zero RoPE positional wrap**. Any separation is strictly algorithmic ($NC^1$ vs. $TC^0$), never positional extrapolation.
2. **Zero Chain-of-Thought Leakage:**
   - Inputs `x` contain ONLY the initial binding/prefix and move stream — NEVER intermediate state tokens.
   - Multi-position causal supervision is applied at every move-boundary delimiter token `pos(t)` (`\n` or `.`) directly through the unmodified `50,304`-vocab `lm_head` (non-boundary positions masked to `-100`). Evaluation measures **unrestricted `50,304`-vocab top-1 exact match** at the final boundary `pos(L)`.
3. **Strict $TC^0$ Depth-Trap Defense Against `12L` Abelian Tree-Reduction:**
   - Train strictly on **`L_train ∈ [4, 20]` moves** (with `0–20%` NOOP/filler), and evaluate strictly OOD at **`L_eval ∈ {16 (ID), 32, 64, 96, 128, 192}`** (`4.8×–9.6×` move-count extrapolation, all within `T <= 1024`).
4. **Symmetric Per-Arm Best LR (Zero Handicap):**
   - Phase 3.1 runs a symmetric 2-point LR sweep (`lr_max ∈ {1e-4, 3e-4}`) on `py_a5_pure` across all 3 saved Stage-2 `seed = 0` checkpoints (`split_pure_so3_dekker_60_4`, `split_abelian_twin_dekker_60_4`, `standard_rope_124m`).
   - Phase 3.2 runs every arm at **its own best LR** (by `L = 96` OOD accuracy, tie-broken by `L = 64`, then `L = 16` ID accuracy) so neither Exact-Twin nor RoPE is handicapped.
5. **Mandatory Non-Learned Sanity Floors (`PREFLIGHT_CHECKLIST.md §1.4`):**
   - Every suite reports `UNIFORM_CHANCE`, `COPY_INIT` (predict initial state/item), `LAST_MOVE_UNIGRAM`, and `PRETRAINED_ZERO_SHOT` (before SFT).

---

## 2. Three Real-BPE Transfer Suites & Mechanistic Controls

1. **Suite 3A-pure (`py_a5_pure`) — Real-BPE Python $A_5$ Tuple-Rotations (`3` tok/move):**
   - Prefix: `s = (0, 1, 2, 3, 4)\n` (`14` BPE tokens).
   - 5 valid Python $A_5$ generators + `pass\n` NOOP: `rot()\n` `(0 1 2)`, `spin()\n` `(1 2 3)`, `turn()\n` `(2 3 4)`, `roll()\n` `(0 1 2 3 4)`, `step()\n` `(4 3 2 1 0)`, `pass\n` `id` (verified generating all `60` elements of $A_5$; `L = 192` fits in `<= 590` tokens).
   - Target at every `\n` boundary `pos(t)`: fixed bijection from the `60` elements of $A_5$ to `60` distinct single-token space-prefixed GPT-2 BPE words (chance `= 1.67%`).
2. **Suite 3A-dict (`py_a5_dict`) — Composite Python $A_5$ + Dynamic `dict` Lookup (Zero State-ID Labels):**
   - Prefix: `d = {k_1: v_1, ..., k_16: v_16}\ns = (0, 1, 2, 3, 4)\n` (`K_train = 16` distinct $A_5$ keys mapped to fresh random single-token words from a **disjoint** 64-word pool; `s_L ∈ d` guaranteed, dict entries randomly shuffled).
   - Supervise every move boundary `pos(t)` where `s_t ∈ d` to predict `" " + d[s_t]` (`16`-way in-context chance `= 6.25%`).
   - Evaluate at `K = 16` (ID dict size) AND `K = 32` (OOD dict size, `L = 192 <= 724` tokens) PLUS a **pure-lookup `pass\n`-only control (`L = 128` NOOPs)** to test double dissociation under `I2b`!
3. **Suite 3B (`english_a5`) — Natural-English 5-Entity $A_5$ Cycle Tracking with FineWeb Distractors:**
   - Prefix binds 5 people to 5 fresh random single-token objects from a 32-word pool (`"Alice: gold, Bob: silver, Carol: ruby, Dave: jade, Eve: opal."`), followed by natural-English $A_5$ moves (`" Shift A B C."`, `" Shift B C D."`, `" Shift C D E."`, `" Cycle left."`, `" Cycle right."`, `" Wait."`) interleaved with real FineWeb-Edu short distractor sentences (strictly capped to `T <= 1024` even at `L = 192`).
   - Target at every move-ending `.`: single BPE token of the object currently held by `Alice` (slot `0`; `5`-way in-context chance `= 20.0%`; provably $NC^1$-complete since $A_5$ is simple).
4. **Suite 3C (Causal Knockout, Pretraining Control & Forgetting Audit):**
   - **`I2b_rank1_normpres` Knockout:** Fit `u1` on Stage-3 eval batches (and also test Stage-2 FineWeb `u1`), apply norm-preserving 3D→1D Abelianization on SFT'd `split_pure_so3` (preserving ALL 15 invariant $v_0$ lanes!). Must collapse `L >= 96` $A_5$ accuracy while sparing pure `pass\n`-only `dict` lookup!
   - **`random_init` `124M` `split_pure_so3` Control:** Identical SFT steps/LR from scratch to separate pretraining transfer from architecture alone.
   - **Catastrophic Forgetting Audit:** Re-evaluate `FW 1.31M` and `Py All` NLL on every SFT'd checkpoint.

---

## 3. SFT Optimization Protocol

- **Full-model SFT** (all parameters trainable, including `axis_proj` and `u_proj`), `steps = 2,000` (eval logged at `500, 1000, 1500, 2000`), `AdamW (0.9, 0.95)`, `wd = 0.01` on 2D params (`0.0` on 1D params), `100`-step linear warmup + cosine decay to `0.1 × lr_max`, grad clip `1.0`.
- **Replay Mixture:** Each step computes `B_sft = 32` task sequences (`T <= 256`, `L_train ∈ [4, 20]`) + `B_lm = 8` exact `85% FineWeb-Edu + 15% Python` replay sequences (`T = 1024`), minimizing `L_sft + 0.25 * L_lm_replay`.

---

## 4. Binary Pass / Kill Gates (`S3-G1` – `S3-G3`, Required to Unlock Seeds `1, 2` & Bridge 3)

- **`S3-G1` (Primary $NC^1$ Separation at `124M`):** On **both** Suite 3A (`py_a5_pure` AND `py_a5_dict`) and Suite 3B (`english_a5`), `split_pure_so3_dekker_60_4 s0` beats **both** `split_abelian_twin_dekker_60_4 s0` and `standard_rope_124m s0` (each at its own best LR) by **`>= +35 pp` at strict OOD `L = 96` and `L = 128`** (and retains `>= +35 pp` at `L = 192`).
- **`S3-G2` (Zero-Confound `I2b` Knockout):** Norm-preserving rank-1 Abelianization (`I2b_rank1_normpres`, preserving all 15 $v_0$ lanes) collapses SFT'd `split_pure_so3` at `L >= 96` by **`>= 40 pp`** (while preserving pure `pass\n`-only `dict` lookup).
- **`S3-G3` (Fluency Preservation):** Post-SFT `FW 1.31M` NLL degrades by `<= +0.05` nats (`<= 3.555`) and `Py All` NLL degrades by `<= +0.05` nats (`<= 1.697`).
- **Pre-Flight Local Gate (`S3-G0`, `$0`):** All unit tests in `tests/test_stage3_transfer.py` pass before touching Modal H100.
