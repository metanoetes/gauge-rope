# Pre-Registration Addendum v1.3: Pre-Run Step-B Refinement (`lr_max = 1e-4`, Exact `fp32` Reference KL, Full Symmetric `3 × 2` Matrix)

- **Date:** `2026-12-27`
- **Amends:** [PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md) (recorded **prior** to launching the Step-B H100 wave)

## Pre-Run Refinements (Zero Post-Hoc Changes)

1. **`lr_max = 1e-4` (`3,000` steps, `wd = 0.0`, `w_kl = 2.0`, `B_lm = 8`):**
   - Inspecting Phase 3.2's `py_a5_dict` learning curve showed `split_pure_so3` reached `L16 = 0.992 / L96 = 0.984` over `2,500` steps at `lr_max = 1e-4` ($\int \text{lr}\,dt = 0.1375$), while `standard_rope_124m` was still steadily descending (`sft_loss = 3.43 -> 1.06`) and under-converged on ID `L16`. Lowering `lr_max` to `6e-5` ($\int \text{lr}\,dt = 0.099$) would under-train both `english_a5_ledger` and `standard_rope`. Meanwhile, Phase 3.2's `+0.14` nat `ΔFW` was identical across all arms (including non-converged RoPE), proving it was pure 1-hot CE minibatch diffusion noise — which vanishes identically under frozen-Stage-2 KL replay ($\nabla_\theta \mathrm{KL}|_{\theta_0} = 0$). Keeping `lr_max = 1e-4` over `3,000` steps with `w_kl = 2.0, wd = 0.0` maximizes fair ID convergence across all arms while locking the Fisher trust region (`ΔFW <= +0.05`).
2. **Exact `fp32` Frozen Reference Weights (`ref_model`):**
   - Load both trainable `model` and frozen `ref_model` in `torch.float32` master weights under `bf16` autocast so step-0 forward KL is identically `0.0000` with zero `bf16` weight quantization offset in `RMSNorm`/`axis_proj`.
3. **Full Symmetric `3 × 2` Matrix (`6` Parallel H100 Jobs, `~$2.10–$2.30`):**
   - Include `split_abelian_twin_dekker_60_4` on `py_a5_dict` alongside `split_pure_so3_dekker_60_4` and `standard_rope_124m` (all 3 arms × `{py_a5_dict, english_a5_ledger}` under the exact same `v1.3` KL-replay + `5%` pure-NOOP protocol) so Table 4 has zero cross-protocol mismatch.
4. **Unlock Criteria:** Identical to [PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md](file:///Users/peterwei/wokshop/gauge-rope/PREREG_STAGE3_STATEFUL_TRANSFER_v1.2.md) Section 2.
