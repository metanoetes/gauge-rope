"""v1.1 Pre-Registered Mechanism Closure Runner (`modal_v11_recovery.py`):

Experiment V11-3 across all 3 saved Stage-2 `split_pure_so3_dekker_60_4` checkpoints (`s0, s1, s2`):
  - Part 3A: Zero-retrain Random-Axis I2b Control (`3` seeds x `3` i.i.d. uniform unit axes on S^2)
    vs. optimal SVD principal-axis `I2b_u1`.
  - Part 3B: Paired `+1,000`-step (`65.54M` tokens) fine-tune recovery on `85% FW + 15% Py`:
      * `R0_so3_cont`:   un-ablated full 3D `SO(3)+1` continuation.
      * `R1_1d_recover`: Role-3 `SO(3)` generator hard-projected onto frozen SVD axis `u1`
                         (`omega_1d = (omega . u1) * u1`, locking Role-3 to commutative `SO(2)_{u1}`,
                         preserving all 15 invariant `v_0` lanes, exact `quat_cayley2`, and full-model weights).
  - Exact paired bootstrap 95% CIs (`B = 2,000`) on `4,882` FW 5M chunks and `64` 16k single docs.

Usage:
  MODAL_CONFIG_PATH=/Users/peterwei/wokshop/state-gated-rope/.modal.toml \
    /Users/peterwei/wokshop/state-gated-rope/.venv/bin/modal run modal_v11_recovery.py --seeds 0,1,2
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope.graded_124m import GradedGaugeBPETransformer124M
from modal_autopsy_124m import (
    eval_lambada_batched,
    eval_structured_code_fast,
    fit_rank1_calibration_axes,
    graded_intervention_context,
    precompute_python_stratification_masks,
    prepare_lambada_examples,
)
from modal_gauge_124m import (
    FP32_CKPT_PARAM_SUFFIXES,
    H100_RATE_PER_SEC,
    build_124m_model,
    build_bpe_indentation_tables,
    eval_full_disjoint_shard,
    evaluate_lm_loss_131m,
    load_saved_gauge_checkpoint,
    serialize_gauge_state_dict,
)


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Reusable Helpers (Unit-Tested Locally on CPU)
# ---------------------------------------------------------------------------


def sample_random_unit_axes(
    shape: Tuple[int, ...],
    seed: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample deterministic i.i.d. uniform unit vectors on S^2 with trailing dim == 3."""
    if shape[-1] != 3:
        raise ValueError(f"Expected trailing dim 3, got shape={shape}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn(shape, generator=gen, dtype=torch.float64)
    norms = torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp(min=1e-12)
    u = (g / norms).to(device=device, dtype=torch.float32)
    return u


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap 95% percentile CI on `mean(a - b)` across aligned sample units."""
    a_arr = np.asarray(a, dtype=np.float64).reshape(-1)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {a_arr.shape} vs {b_arr.shape}")
    diff = a_arr - b_arr
    n = diff.size
    rng = np.random.default_rng(int(seed))
    # Chunk bootstrap draws to keep memory tiny even for n=4882, n_boot=2000
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value testing H0: mean == 0
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "n_units": int(n),
        "mean_diff": round(obs, 6),
        "se": round(float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "p_two_sided": round(p_two, 6),
    }


def snapshot_bf16_eval_model(
    fp32_model: GradedGaugeBPETransformer124M,
    device: str | torch.device = "cuda",
) -> GradedGaugeBPETransformer124M:
    """Create exact bf16-GEMM + fp32-clock/decay evaluation snapshot matching Stage-2 checkpoint eval."""
    sd = serialize_gauge_state_dict(fp32_model)
    m_eval = build_124m_model(fp32_model.arm, copy.deepcopy(fp32_model.cfg))
    assert isinstance(m_eval, GradedGaugeBPETransformer124M)
    m_eval.load_state_dict(sd, strict=True)
    m_eval = m_eval.to(device=device)
    for name, p in m_eval.named_parameters():
        if name.endswith(FP32_CKPT_PARAM_SUFFIXES):
            p.data = p.data.float()
        else:
            p.data = p.data.to(torch.bfloat16)
    m_eval.eval()
    m_eval.set_vault_mscale(False, orig_max_len=1024)
    return m_eval


@torch.no_grad()
def eval_disjoint_shard_per_chunk(
    model: GradedGaugeBPETransformer124M,
    tokens: np.ndarray,
    seq_len: int = 1024,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Exact Stage-2 disjoint shard NLL returning both summary dict and per-chunk float64 NLL array."""
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    chunk_losses = np.empty(n_chunks, dtype=np.float64)
    for start in range(0, n_chunks, batch_size):
        end = min(n_chunks, start + batch_size)
        xs = np.stack([tokens[i * seq_len : (i + 1) * seq_len] for i in range(start, end)]).astype(np.int64)
        ys = np.stack([tokens[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in range(start, end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        logits, _, _ = model(x)
        # Per-token cross-entropy averaged per chunk in fp32
        B_cur = x.shape[0]
        tok_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            reduction="none",
        ).view(B_cur, seq_len)
        chunk_losses[start:end] = tok_loss.mean(dim=1).cpu().numpy().astype(np.float64)
    mean_nll = float(chunk_losses.mean())
    summary = {
        "nll_nats": round(mean_nll, 4),
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "n_tokens": int(n_chunks * seq_len),
        "n_chunks": int(n_chunks),
    }
    return summary, chunk_losses


@torch.no_grad()
def eval_single_doc_16k_per_doc(
    model: GradedGaugeBPETransformer124M,
    docs16k: np.ndarray,
    device: str = "cuda",
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Exact Stage-2 n=64 16k single-doc evaluation returning summary dict and per-doc Q4 NLL array."""
    model.eval()
    n_docs, full_len = docs16k.shape
    seq_len = full_len - 1
    q_len = seq_len // 4
    q_per_doc = np.empty((n_docs, 4), dtype=np.float64)
    for i in range(n_docs):
        x = torch.from_numpy(docs16k[i, :-1].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(docs16k[i, 1:].astype(np.int64)).unsqueeze(0).to(device)
        logits, _, _ = model(x)
        tok_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            reduction="none",
        )
        for q in range(4):
            s0 = q * q_len
            s1 = (q + 1) * q_len if q < 3 else seq_len
            q_per_doc[i, q] = float(tok_loss[s0:s1].mean().item())
    q_means = [round(float(q_per_doc[:, q].mean()), 4) for q in range(4)]
    summary = {
        "n_docs": int(n_docs),
        "seq_len": int(seq_len),
        "quarter_means_nats": q_means,
    }
    return summary, q_per_doc[:, 3].copy()


# ---------------------------------------------------------------------------
# 2. Modal H100 Runner
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("gauge-rope-v11-recovery")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("gauge_rope", "modal_gauge_124m", "modal_autopsy_124m")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=3600)
    def run_v11_recovery_for_seed(
        seed: int = 0,
        recovery_steps: int = 1000,
        n_rand_axes: int = 3,
    ) -> Dict[str, Any]:
        """Run Part 3A (Random-Axis I2b) + Part 3B (Paired R0 vs R1 +1,000-step recovery) for one seed."""
        import tiktoken
        from datasets import load_dataset

        torch.set_float32_matmul_precision("high")
        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        data_vol.reload()

        ckpt_path = Path(f"/cache/gauge_checkpoints/split_pure_so3_dekker_60_4_124m_py15_7630steps_s{seed}.pt")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing Stage-2 checkpoint: {ckpt_path}")

        print(f"[v1.1 Recovery s{seed}] GPU={gpu_name} | Loading {ckpt_path.name}", flush=True)
        model_bf16 = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.bfloat16)
        assert isinstance(model_bf16, GradedGaugeBPETransformer124M)
        model_bf16.set_vault_mscale(False, orig_max_len=1024)

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        py_train_mm = np.memmap(cache_dir / "train_python_85M_preflight.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs16k = np.load(cache_dir / "val_single_doc_16k_n64.npy")

        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        lambada_examples = prepare_lambada_examples(enc, lambada_rows)
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)
        py_precomp = precompute_python_stratification_masks(code_mm, indent_tables, seq_len=1024, max_chunks=1800)

        # Calibrate disjoint u1 axes identically to modal_autopsy_124m.py
        cal_offset = len(train_mm) - 32 * 1024 - 1
        cal_slice = np.asarray(train_mm[cal_offset : cal_offset + 32 * 1024], dtype=np.uint16)
        u1_axes, u1_meta = fit_rank1_calibration_axes(
            model_bf16, cal_slice, n_chunks=32, seq_len=1024, batch_size=8, device="cuda"
        )
        u1_axes = u1_axes.detach().to("cuda", dtype=torch.float32)

        def _eval_full(
            m: GradedGaugeBPETransformer124M,
            so3_mode: str = "none",
            axes: Optional[torch.Tensor] = None,
            tag: str = "",
        ) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
            te0 = time.time()
            with graded_intervention_context(m, so3_mode=so3_mode, u1_axes=axes, lam_vault=0.0):
                fw_sum, fw_chunks = eval_disjoint_shard_per_chunk(m, val_mm, seq_len=1024, batch_size=32, device="cuda")
                wt_sum = eval_full_disjoint_shard(m, wt_tokens, seq_len=1024, device="cuda")
                lam_sum = eval_lambada_batched(m, lambada_examples, batch_size=32, device="cuda")
                py_sum = eval_structured_code_fast(m, py_precomp, device="cuda")
                d16_sum, d16_q4 = eval_single_doc_16k_per_doc(m, docs16k, device="cuda")
            out = {
                "fineweb_full_5M": fw_sum,
                "wikitext103": wt_sum,
                "lambada": lam_sum,
                "python_code": py_sum,
                "doc16k_n64_raw": d16_sum,
                "wall_sec": round(time.time() - te0, 2),
            }
            print(
                f"  [{tag:20s}] FW5M={fw_sum['nll_nats']:.4f} | WT103={wt_sum['ppl']:.2f} | "
                f"LAM={lam_sum['lambada_ppl']:.1f} | PyAll={py_sum['code_all_nll']:.4f} | "
                f"Py12={py_sum['code_first_tok_indent12_nll']:.4f} | d16Q4={d16_sum['quarter_means_nats'][3]:.4f} ({out['wall_sec']:.1f}s)",
                flush=True,
            )
            return out, fw_chunks, d16_q4

        # ------------------------------------------------------------------
        # PART 3A: Zero-Retrain Baseline, I2a_u1, I2b_u1, & Random-Axis I2b
        # ------------------------------------------------------------------
        print(f"\n[Part 3A s{seed}] Zero-retrain baseline, I2a_u1, I2b_u1, and {n_rand_axes} random-axis I2b draws...", flush=True)
        base_res, base_fw, base_d16 = _eval_full(model_bf16, "none", None, f"s{seed}:base_step0")
        i2a_res, i2a_fw, i2a_d16 = _eval_full(model_bf16, "rank1_proj", u1_axes, f"s{seed}:I2a_u1")
        i2b_u1_res, i2b_u1_fw, i2b_u1_d16 = _eval_full(model_bf16, "rank1_normpres", u1_axes, f"s{seed}:I2b_u1")

        rand_runs: List[Dict[str, Any]] = []
        rand_fw_list: List[np.ndarray] = []
        rand_d16_list: List[np.ndarray] = []
        for r in range(n_rand_axes):
            r_seed = 9000 + 100 * seed + r
            u_rand = sample_random_unit_axes(tuple(u1_axes.shape), seed=r_seed, device="cuda")
            abs_cos_u1 = float((u_rand * u1_axes).sum(dim=-1).abs().mean().item())
            r_res, r_fw, r_d16 = _eval_full(model_bf16, "rank1_normpres", u_rand, f"s{seed}:I2b_rand{r}")
            r_res["axis_seed"] = r_seed
            r_res["mean_abs_cos_to_u1"] = round(abs_cos_u1, 4)
            r_res["ci_vs_i2b_u1_fw5m"] = paired_bootstrap_ci(r_fw, i2b_u1_fw, n_boot=2000, seed=100 + r)
            r_res["ci_vs_i2b_u1_doc16k_q4"] = paired_bootstrap_ci(r_d16, i2b_u1_d16, n_boot=2000, seed=200 + r)
            rand_runs.append(r_res)
            rand_fw_list.append(r_fw)
            rand_d16_list.append(r_d16)

        mean_rand_fw = np.mean(np.stack(rand_fw_list, axis=0), axis=0)
        mean_rand_d16 = np.mean(np.stack(rand_d16_list, axis=0), axis=0)
        part_3a = {
            "u1_calibration_meta": u1_meta,
            "baseline_step0": base_res,
            "I2a_u1_step0": i2a_res,
            "I2b_u1_step0": i2b_u1_res,
            "I2b_u1_vs_base_fw5m_ci": paired_bootstrap_ci(i2b_u1_fw, base_fw, n_boot=2000, seed=301),
            "I2b_u1_vs_base_doc16k_q4_ci": paired_bootstrap_ci(i2b_u1_d16, base_d16, n_boot=2000, seed=302),
            "I2b_rand_draws": rand_runs,
            "I2b_rand_mean_vs_I2b_u1_fw5m_ci": paired_bootstrap_ci(mean_rand_fw, i2b_u1_fw, n_boot=2000, seed=303),
            "I2b_rand_mean_vs_I2b_u1_doc16k_q4_ci": paired_bootstrap_ci(mean_rand_d16, i2b_u1_d16, n_boot=2000, seed=304),
            "I2b_rand_mean_summary": {
                "fw5m_nll": round(float(np.mean([x["fineweb_full_5M"]["nll_nats"] for x in rand_runs])), 4),
                "wt103_ppl": round(float(np.mean([x["wikitext103"]["ppl"] for x in rand_runs])), 3),
                "lambada_ppl": round(float(np.mean([x["lambada"]["lambada_ppl"] for x in rand_runs])), 2),
                "py_all_nll": round(float(np.mean([x["python_code"]["code_all_nll"] for x in rand_runs])), 4),
                "py_indent12_nll": round(float(np.mean([x["python_code"]["code_first_tok_indent12_nll"] for x in rand_runs])), 4),
                "doc16k_q4_nll": round(float(np.mean([x["doc16k_n64_raw"]["quarter_means_nats"][3] for x in rand_runs])), 4),
            },
        }
        del model_bf16
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # PART 3B: Paired +1,000-Step Recovery (R0_so3_cont vs R1_1d_recover)
        # ------------------------------------------------------------------
        def _run_continuation(arm_tag: str, lock_u1: bool) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
            t_c0 = time.time()
            m_fp32 = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.float32)
            assert isinstance(m_fp32, GradedGaugeBPETransformer124M)
            m_fp32.set_vault_mscale(False, orig_max_len=1024)

            decay_p = [p for n, p in m_fp32.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.endswith("omega_base")]
            nodecay_p = [p for n, p in m_fp32.named_parameters() if p.requires_grad and (p.dim() < 2 or n.endswith("omega_base"))]
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=6e-5,
                betas=(0.9, 0.95),
                fused=True,
            )

            seq_len = 1024
            micro_bs = 32
            grad_accum = 2
            python_mix_frac = 0.15
            lr_max, lr_min = 6e-5, 2e-5
            warmup = min(50, max(1, recovery_steps // 10))
            amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

            # Fresh disjoint deterministic sampler seeds identical across R0 and R1!
            rng = np.random.default_rng(7000 + 31 * seed)
            py_rng = np.random.default_rng(8000 + 31 * seed)
            max_start = max(1, len(train_mm) - seq_len - 2)
            max_py_start = max(1, len(py_train_mm) - seq_len - 2)

            so3_mode = "rank1_proj" if lock_u1 else "none"
            axes_arg = u1_axes if lock_u1 else None
            trajectory: List[Dict[str, Any]] = []
            running_loss = 0.0

            print(f"\n[Part 3B s{seed}] Launching {arm_tag} (lock_u1={lock_u1}, steps={recovery_steps})...", flush=True)
            with graded_intervention_context(m_fp32, so3_mode=so3_mode, u1_axes=axes_arg, lam_vault=0.0):
                m_fp32.train()
                for step in range(1, recovery_steps + 1):
                    if step <= warmup:
                        lr = lr_max * (step / warmup)
                    else:
                        prog = (step - warmup) / max(1, recovery_steps - warmup)
                        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                    for pg in opt.param_groups:
                        pg["lr"] = lr

                    opt.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    for _ in range(grad_accum):
                        is_py = py_rng.random(micro_bs) < python_mix_frac
                        n_py = int(is_py.sum())
                        n_fw = micro_bs - n_py
                        parts_x: List[np.ndarray] = []
                        parts_y: List[np.ndarray] = []
                        if n_fw > 0:
                            fw_starts = rng.integers(0, max_start, size=n_fw)
                            parts_x.append(np.stack([train_mm[s : s + seq_len] for s in fw_starts]))
                            parts_y.append(np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in fw_starts]))
                        if n_py > 0:
                            py_starts = py_rng.integers(0, max_py_start, size=n_py)
                            parts_x.append(np.stack([py_train_mm[s : s + seq_len] for s in py_starts]))
                            parts_y.append(np.stack([py_train_mm[s + 1 : s + 1 + seq_len] for s in py_starts]))
                        x = torch.from_numpy(np.concatenate(parts_x, axis=0).astype(np.int64)).to("cuda", non_blocking=True)
                        y = torch.from_numpy(np.concatenate(parts_y, axis=0).astype(np.int64)).to("cuda", non_blocking=True)
                        with amp:
                            _, loss, _ = m_fp32(x, targets=y)
                        assert loss is not None
                        (loss / grad_accum).backward()
                        step_loss += float(loss.item()) / grad_accum

                    torch.nn.utils.clip_grad_norm_(m_fp32.parameters(), 1.0)
                    opt.step()
                    running_loss += step_loss

                    if step in (250, 500, recovery_steps) or (step % 250 == 0):
                        avg_l = running_loss / 250.0
                        running_loss = 0.0
                        m_fp32.eval()
                        with torch.no_grad(), amp:
                            fw131 = evaluate_lm_loss_131m(m_fp32, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda")
                        m_fp32.train()
                        rec_pt = {
                            "step": int(step),
                            "lr": round(lr, 8),
                            "train_loss": round(avg_l, 4),
                            "fw_1_31M_nll": fw131["val_loss_nats"],
                            "wall_sec": round(time.time() - t_c0, 1),
                        }
                        trajectory.append(rec_pt)
                        print(
                            f"  [{arm_tag} s{seed}] step {step:4d}/{recovery_steps} | train={avg_l:.4f} | "
                            f"FW1.31M={fw131['val_loss_nats']:.4f} | lr={lr:.2e} ({rec_pt['wall_sec']:.1f}s)",
                            flush=True,
                        )

            train_sec = round(time.time() - t_c0, 2)
            # Evaluate bf16-snapped model identically to Stage-2 unprobed eval
            m_eval = snapshot_bf16_eval_model(m_fp32, device="cuda")
            del m_fp32, opt
            torch.cuda.empty_cache()

            final_res, final_fw, final_d16 = _eval_full(m_eval, so3_mode, axes_arg, f"s{seed}:{arm_tag}_end")
            del m_eval
            torch.cuda.empty_cache()
            return (
                {
                    "arm_tag": arm_tag,
                    "lock_u1": lock_u1,
                    "recovery_steps": int(recovery_steps),
                    "train_wall_sec": train_sec,
                    "trajectory": trajectory,
                    "final_eval": final_res,
                },
                final_fw,
                final_d16,
            )

        r0_res, r0_fw, r0_d16 = _run_continuation("R0_so3_cont", lock_u1=False)
        r1_res, r1_fw, r1_d16 = _run_continuation("R1_1d_recover", lock_u1=True)

        # Compute exact paired bootstrap CIs & recovery fractions
        ci_r1_vs_r0_fw = paired_bootstrap_ci(r1_fw, r0_fw, n_boot=2000, seed=401)
        ci_r1_vs_r0_d16 = paired_bootstrap_ci(r1_d16, r0_d16, n_boot=2000, seed=402)
        shock_i2b_fw = i2b_u1_res["fineweb_full_5M"]["nll_nats"] - base_res["fineweb_full_5M"]["nll_nats"]
        shock_i2a_fw = i2a_res["fineweb_full_5M"]["nll_nats"] - base_res["fineweb_full_5M"]["nll_nats"]
        gap_rec_fw = r1_res["final_eval"]["fineweb_full_5M"]["nll_nats"] - r0_res["final_eval"]["fineweb_full_5M"]["nll_nats"]
        gap_rec_py = r1_res["final_eval"]["python_code"]["code_all_nll"] - r0_res["final_eval"]["python_code"]["code_all_nll"]
        gap_rec_py12 = r1_res["final_eval"]["python_code"]["code_first_tok_indent12_nll"] - r0_res["final_eval"]["python_code"]["code_first_tok_indent12_nll"]
        gap_rec_wt = r1_res["final_eval"]["wikitext103"]["ppl"] - r0_res["final_eval"]["wikitext103"]["ppl"]
        gap_rec_d16 = r1_res["final_eval"]["doc16k_n64_raw"]["quarter_means_nats"][3] - r0_res["final_eval"]["doc16k_n64_raw"]["quarter_means_nats"][3]

        total_sec = round(time.time() - t0, 2)
        out = {
            "seed": int(seed),
            "gpu": gpu_name,
            "ckpt_path": str(ckpt_path),
            "recovery_steps": int(recovery_steps),
            "n_rand_axes": int(n_rand_axes),
            "part_3a_random_axis": part_3a,
            "part_3b_recovery": {
                "R0_so3_cont": r0_res,
                "R1_1d_recover": r1_res,
                "paired_deltas_R1_minus_R0": {
                    "delta_fw5m_nll": round(gap_rec_fw, 5),
                    "delta_wt103_ppl": round(gap_rec_wt, 3),
                    "delta_py_all_nll": round(gap_rec_py, 5),
                    "delta_py_indent12_nll": round(gap_rec_py12, 5),
                    "delta_doc16k_q4_nll": round(gap_rec_d16, 5),
                    "shock_i2b_fw5m": round(shock_i2b_fw, 5),
                    "shock_i2a_fw5m": round(shock_i2a_fw, 5),
                    "healed_frac_vs_i2b_fw5m": round(1.0 - gap_rec_fw / max(1e-9, shock_i2b_fw), 4),
                    "healed_frac_vs_i2a_fw5m": round(1.0 - gap_rec_fw / max(1e-9, shock_i2a_fw), 4),
                    "fw5m_bootstrap_ci": ci_r1_vs_r0_fw,
                    "doc16k_q4_bootstrap_ci": ci_r1_vs_r0_d16,
                },
            },
            "total_wall_sec": total_sec,
            "est_usd": round(total_sec * H100_RATE_PER_SEC, 4),
        }
        res_dir = Path("/cache/gauge_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / f"v11_recovery_s{seed}.json").write_text(json.dumps(out, indent=2))
        data_vol.commit()
        print(
            f"\n[DONE s{seed}] R1-R0 FW5M={gap_rec_fw:+.4f} (95% CI [{ci_r1_vs_r0_fw['ci95_lo']:+.4f}, {ci_r1_vs_r0_fw['ci95_hi']:+.4f}], p={ci_r1_vs_r0_fw['p_two_sided']:.4f}) | "
            f"Py12={gap_rec_py12:+.4f} | WT103={gap_rec_wt:+.2f} | d16Q4={gap_rec_d16:+.4f} | healed={1.0 - gap_rec_fw/max(1e-9, shock_i2b_fw):.1%} | ${out['est_usd']:.3f}",
            flush=True,
        )
        return out

    @app.local_entrypoint()
    def main(
        seeds: str = "0,1,2",
        recovery_steps: int = 1000,
        n_rand_axes: int = 3,
    ) -> None:
        seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Launching {len(seed_list)} parallel H100 v1.1 recovery runs (seeds={seed_list}, steps={recovery_steps}, n_rand={n_rand_axes})...", flush=True)
        call_args = [(s, recovery_steps, n_rand_axes) for s in seed_list]
        results = list(run_v11_recovery_for_seed.starmap(call_args))
        for r in results:
            p = out_dir / f"v11_recovery_s{r['seed']}.json"
            p.write_text(json.dumps(r, indent=2))
        agg_path = out_dir / "v11_recovery_3seed.json"
        agg_path.write_text(json.dumps(results, indent=2))
        total_usd = sum(float(r["est_usd"]) for r in results)
        print(f"\n=== v1.1 Recovery Summary (Total H100 spend: ${total_usd:.2f}) ===")
        for r in results:
            d = r["part_3b_recovery"]["paired_deltas_R1_minus_R0"]
            ra = r["part_3a_random_axis"]["I2b_rand_mean_summary"]
            u1 = r["part_3a_random_axis"]["I2b_u1_step0"]
            print(
                f"  s{r['seed']} | I2b_u1 FW={u1['fineweb_full_5M']['nll_nats']:.4f} vs I2b_rand FW={ra['fw5m_nll']:.4f} | "
                f"R1-R0 FW={d['delta_fw5m_nll']:+.4f} [{d['fw5m_bootstrap_ci']['ci95_lo']:+.4f},{d['fw5m_bootstrap_ci']['ci95_hi']:+.4f}] | "
                f"Py12={d['delta_py_indent12_nll']:+.4f} | WT={d['delta_wt103_ppl']:+.2f} | d16Q4={d['delta_doc16k_q4_nll']:+.4f} | "
                f"healed={d['healed_frac_vs_i2b_fw5m']*100:.1f}%"
            )
        print(f"Saved -> {agg_path}")
