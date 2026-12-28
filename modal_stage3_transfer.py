"""Stage 3 Seed-0 Real-BPE 124M Non-Abelian Stateful Transfer PoC Modal H100 Runner.

Tests whether pretrained 124M Layout-C `split_pure_so3_dekker_60_4` cleanly separates from its
`split_abelian_twin_dekker_60_4` control and `standard_rope_124m` on strict OOD A_5 stateful transfer
(`L_train = 4..20 -> L_eval = 16, 32, 64, 96, 128, 192`, strictly `T <= 1024` BPE tokens, zero CoT leakage),
while preserving FineWeb/Python LM fluency (`L_sft + 0.25 * L_lm_replay`) and collapsing cleanly under
norm-preserving rank-1 Abelianization (`I2b_rank1_normpres`).

Usage:
  # Phase 3.1: Symmetric 2-LR sweep {1e-4, 3e-4} on py_a5_pure across all 3 Stage-2 s0 checkpoints (~$0.80)
  modal run modal_stage3_transfer.py --mode lr-sweep

  # Phase 3.2: Run py_a5_dict + english_a5 + random_init controls at each arm's winning LR (~$1.35)
  modal run modal_stage3_transfer.py --mode full-poc --arm-lrs "split_pure_so3_dekker_60_4=3e-4,split_abelian_twin_dekker_60_4=3e-4,standard_rope_124m=3e-4"
"""

from __future__ import annotations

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
from gauge_rope.stage3_transfer import (
    VALID_STAGE3_SUITES,
    Stage3TokenBundle,
    build_stage3_token_bundle,
    compute_non_learned_sanity_floors,
    extract_fineweb_distractor_clauses,
    generate_stage3_batch,
)
from modal_autopsy_124m import (
    eval_structured_code_fast,
    graded_intervention_context,
    precompute_python_stratification_masks,
    uncentered_svd_metrics_from_gram,
)
from modal_gauge_124m import (
    H100_RATE_PER_SEC,
    build_124m_model,
    build_bpe_indentation_tables,
    evaluate_lm_loss_131m,
    load_saved_gauge_checkpoint,
)

STAGE3_ARMS = (
    "split_pure_so3_dekker_60_4",
    "split_abelian_twin_dekker_60_4",
    "standard_rope_124m",
)
DEFAULT_EVAL_LENGTHS = (16, 32, 64, 96, 128, 192)


@torch.no_grad()
def evaluate_stage3_suite(
    model: torch.nn.Module,
    suite: str,
    bundle: Stage3TokenBundle,
    eval_lengths: Sequence[int] = DEFAULT_EVAL_LENGTHS,
    n_eval: int = 256,
    batch_size: int = 32,
    dict_k: int = 16,
    noop_only: bool = False,
    device: str = "cuda",
    fineweb_distractors: Optional[Sequence[Tuple[int, ...]]] = None,
    seed_offset: int = 0,
) -> Dict[str, Any]:
    """Evaluate unrestricted 50,304-vocab top-1 accuracy, in-pool acc, all-boundary acc, and NLL across L_eval."""
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    out: Dict[str, Any] = {}
    for L in eval_lengths:
        rng = np.random.default_rng(50000 + 131 * int(L) + 17 * int(dict_k) + (1000 if noop_only else 0) + seed_offset)
        final_correct = 0
        inpool_correct = 0
        final_nll_sum = 0.0
        final_total = 0
        all_pos_correct = 0
        all_pos_total = 0
        max_tok_seen = 0

        eff_bs = max(1, min(batch_size, 16 if L >= 128 else batch_size))
        n_done = 0
        while n_done < n_eval:
            cur_bs = min(eff_bs, n_eval - n_done)
            batch = generate_stage3_batch(
                suite=suite,
                bundle=bundle,
                batch_size=cur_bs,
                l_min=int(L),
                l_max=int(L),
                rng=rng,
                noop_prob=0.10 if not noop_only else 1.0,
                dict_k=dict_k,
                distractor_prob=0.12 if (suite == "english_a5_ledger" or L <= 128) else 0.04,
                noop_only=noop_only,
                max_seq_len=1024,
                device=device,
                fineweb_distractors=fineweb_distractors,
            )
            max_tok_seen = max(max_tok_seen, int(batch.x.shape[1]))
            with amp:
                logits, _, _ = model(batch.x)
            lg_f = logits.float()
            b_idx = torch.arange(cur_bs, device=device)
            f_lg = lg_f[b_idx, batch.final_pos, :]  # (B, V)
            f_preds = f_lg.argmax(dim=-1)
            final_correct += int((f_preds == batch.final_target).sum().item())
            final_nll_sum += float(F.cross_entropy(f_lg, batch.final_target, reduction="sum").item())

            # Diagnostic in-context candidate accuracy
            pool_t = torch.from_numpy(batch.valid_pool_ids).to(device=device, dtype=torch.long)  # (B, P)
            pool_lg = torch.gather(f_lg, dim=-1, index=pool_t)
            pool_best_tid = torch.gather(pool_t, dim=-1, index=pool_lg.argmax(dim=-1, keepdim=True)).squeeze(-1)
            inpool_correct += int((pool_best_tid == batch.final_target).sum().item())

            # All supervised boundary positions accuracy
            sup_mask = batch.y != -100
            if sup_mask.any():
                all_preds = lg_f[sup_mask].argmax(dim=-1)
                all_pos_correct += int((all_preds == batch.y[sup_mask]).sum().item())
                all_pos_total += int(sup_mask.sum().item())

            final_total += cur_bs
            n_done += cur_bs

        key = f"L{L}"
        out[key] = {
            "final_acc": round(final_correct / max(1, final_total), 4),
            "in_pool_acc": round(inpool_correct / max(1, final_total), 4),
            "all_pos_acc": round(all_pos_correct / max(1, all_pos_total), 4),
            "final_nll": round(final_nll_sum / max(1, final_total), 4),
            "max_bpe_len": int(max_tok_seen),
            "n_eval": int(final_total),
        }
    return out


def run_stage3_sft_core(
    model: torch.nn.Module,
    suite: str,
    bundle: Stage3TokenBundle,
    train_fw_mm: Optional[np.ndarray],
    train_py_mm: Optional[np.ndarray],
    val_fw_mm: Optional[np.ndarray],
    py_precomp: Optional[Dict[str, np.ndarray]],
    steps: int = 2000,
    lr_max: float = 3e-4,
    sft_batch_size: int = 32,
    lm_batch_size: int = 8,
    lm_replay_weight: float = 0.25,
    replay_mode: str = "ce",  # "ce" | "kl"
    ref_model: Optional[torch.nn.Module] = None,
    weight_decay: float = 0.01,
    noop_episode_prob: float = 0.0,
    lm_py_frac: float = 0.15,
    kl_ramp_start_step: int = 0,
    kl_weight_end: Optional[float] = None,
    lr_decay_start_step: int = 0,
    l_train_min: int = 4,
    l_train_max: int = 20,
    eval_lengths: Sequence[int] = DEFAULT_EVAL_LENGTHS,
    eval_every: int = 500,
    extra_eval_steps: Sequence[int] = (),
    n_eval_mid: int = 128,
    n_eval_final: int = 256,
    device: str = "cuda",
    seed: int = 0,
    fineweb_distractors: Optional[Sequence[Tuple[int, ...]]] = None,
    eval_fineweb_distractors: Optional[Sequence[Tuple[int, ...]]] = None,
    use_compile: bool = True,
) -> Dict[str, Any]:
    """Core SFT + replay (CE or frozen-Stage-2 KL trust region) + OOD eval + I2b knockout + forgetting audit."""
    if replay_mode not in ("ce", "kl"):
        raise ValueError(f"Unknown replay_mode {replay_mode!r}; expected 'ce' or 'kl'")
    if replay_mode == "kl" and lm_replay_weight > 0.0 and ref_model is None:
        raise ValueError("replay_mode='kl' with lm_replay_weight > 0 requires ref_model!")
    eval_dist = eval_fineweb_distractors if eval_fineweb_distractors is not None else fineweb_distractors
    extra_eval_set = {int(s) for s in extra_eval_steps}
    t0 = time.time()
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    # 1. Pre-SFT zero-shot & baseline LM audit
    zeroshot_eval = evaluate_stage3_suite(
        model,
        suite=suite,
        bundle=bundle,
        eval_lengths=(eval_lengths[0], eval_lengths[-1]),
        n_eval=min(64, n_eval_final),
        batch_size=min(16, sft_batch_size),
        device=device,
        fineweb_distractors=eval_dist,
        seed_offset=7,
    )
    pre_fw = (
        evaluate_lm_loss_131m(model, val_fw_mm, seq_len=1024, batch_size=32, n_batches=40, device=device)
        if val_fw_mm is not None
        else None
    )
    pre_py = eval_structured_code_fast(model, py_precomp, device=device) if py_precomp is not None else None

    # 2. Optimizer: full-model SFT (all params trainable symmetrically across every arm)
    for p in model.parameters():
        p.requires_grad_(True)
    decay_p = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr_max,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )

    train_model = torch.compile(model) if (use_compile and device.startswith("cuda")) else model
    ref_eval_model: Optional[torch.nn.Module] = None
    if ref_model is not None:
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_eval_model = torch.compile(ref_model) if (use_compile and device.startswith("cuda")) else ref_model
    rng_sft = np.random.default_rng(
        7000 + 37 * seed + (0 if suite == "py_a5_pure" else 101 if suite == "py_a5_dict" else 211 if suite == "english_a5" else 313)
    )
    rng_fw = np.random.default_rng(8000 + 37 * seed)
    rng_py = np.random.default_rng(9000 + 37 * seed)

    warmup = min(100, max(1, steps // 10))
    decay_start = max(warmup, int(lr_decay_start_step))
    lr_min = 0.1 * lr_max
    max_fw_start = max(1, len(train_fw_mm) - 1026) if train_fw_mm is not None else 0
    max_py_start = max(1, len(train_py_mm) - 1026) if train_py_mm is not None else 0
    pad_train_len = 288 if suite == "english_a5_ledger" else (256 if suite != "py_a5_pure" else 128)

    curve: List[Dict[str, Any]] = []
    run_sft_loss = 0.0
    run_lm_loss = 0.0
    run_fw_kl = 0.0
    run_fw_cnt = 0
    run_py_kl = 0.0
    run_py_cnt = 0
    steps_since_log = 0
    train_model.train()

    for step in range(1, steps + 1):
        if step <= warmup:
            lr = lr_max * (step / warmup)
        elif step <= decay_start:
            lr = lr_max
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if kl_weight_end is not None and kl_ramp_start_step > 0 and step > kl_ramp_start_step:
            ramp_frac = min(1.0, (step - kl_ramp_start_step) / max(1, steps - kl_ramp_start_step))
            w_cur = lm_replay_weight + ramp_frac * (kl_weight_end - lm_replay_weight)
        else:
            w_cur = lm_replay_weight

        opt.zero_grad(set_to_none=True)
        batch = generate_stage3_batch(
            suite=suite,
            bundle=bundle,
            batch_size=sft_batch_size,
            l_min=l_train_min,
            l_max=l_train_max,
            rng=rng_sft,
            noop_prob=0.12,
            dict_k=16,
            distractor_prob=0.15,
            noop_episode_prob=noop_episode_prob,
            max_seq_len=1024,
            pad_to_len=pad_train_len,
            device=device,
            fineweb_distractors=fineweb_distractors,
        )
        with amp:
            logits_sft, _, _ = train_model(batch.x)
            loss_sft = F.cross_entropy(
                logits_sft.reshape(-1, logits_sft.size(-1)),
                batch.y.reshape(-1),
                ignore_index=-100,
            )
            total_loss = loss_sft

            if w_cur > 0.0 and train_fw_mm is not None and lm_batch_size > 0:
                if train_py_mm is not None:
                    if lm_py_frac == 0.5 and lm_batch_size >= 2:
                        n_py = lm_batch_size // 2
                    else:
                        n_py = int((rng_py.random(lm_batch_size) < lm_py_frac).sum())
                    n_fw = lm_batch_size - n_py
                    px, py = [], []
                    if n_fw > 0:
                        fs = rng_fw.integers(0, max_fw_start, size=n_fw)
                        px.append(np.stack([train_fw_mm[s : s + 1024] for s in fs]))
                        py.append(np.stack([train_fw_mm[s + 1 : s + 1025] for s in fs]))
                    if n_py > 0:
                        ps = rng_py.integers(0, max_py_start, size=n_py)
                        px.append(np.stack([train_py_mm[s : s + 1024] for s in ps]))
                        py.append(np.stack([train_py_mm[s + 1 : s + 1025] for s in ps]))
                    x_lm = torch.from_numpy(np.concatenate(px, axis=0).astype(np.int64)).to(device, non_blocking=True)
                    y_lm = torch.from_numpy(np.concatenate(py, axis=0).astype(np.int64)).to(device, non_blocking=True)
                else:
                    n_fw, n_py = lm_batch_size, 0
                    fs = rng_fw.integers(0, max_fw_start, size=lm_batch_size)
                    x_lm = torch.from_numpy(np.stack([train_fw_mm[s : s + 1024] for s in fs]).astype(np.int64)).to(device)
                    y_lm = torch.from_numpy(np.stack([train_fw_mm[s + 1 : s + 1025] for s in fs]).astype(np.int64)).to(device)
                if replay_mode == "kl":
                    assert ref_eval_model is not None
                    with torch.no_grad():
                        ref_lg, _, _ = ref_eval_model(x_lm)
                    cur_lg, _, _ = train_model(x_lm)
                    V_sz = cur_lg.size(-1)
                    log_p_ref = F.log_softmax(ref_lg.float(), dim=-1)
                    log_p_cur = F.log_softmax(cur_lg.float(), dim=-1)
                    loss_lm = F.kl_div(
                        log_p_cur.reshape(-1, V_sz),
                        log_p_ref.reshape(-1, V_sz),
                        log_target=True,
                        reduction="batchmean",
                    )
                    with torch.no_grad():
                        if n_fw > 0:
                            run_fw_kl += float(
                                F.kl_div(
                                    log_p_cur[:n_fw].reshape(-1, V_sz),
                                    log_p_ref[:n_fw].reshape(-1, V_sz),
                                    log_target=True,
                                    reduction="batchmean",
                                ).item()
                            )
                            run_fw_cnt += 1
                        if n_py > 0:
                            run_py_kl += float(
                                F.kl_div(
                                    log_p_cur[n_fw:].reshape(-1, V_sz),
                                    log_p_ref[n_fw:].reshape(-1, V_sz),
                                    log_target=True,
                                    reduction="batchmean",
                                ).item()
                            )
                            run_py_cnt += 1
                else:
                    _, loss_lm, _ = train_model(x_lm, targets=y_lm)
                    assert loss_lm is not None
                total_loss = loss_sft + w_cur * loss_lm
                run_lm_loss += float(loss_lm.item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_sft_loss += float(loss_sft.item())
        steps_since_log += 1

        if (eval_every > 0 and step % eval_every == 0) or (step in extra_eval_set) or step == steps:
            denom = max(1, steps_since_log)
            avg_sft = run_sft_loss / denom
            avg_lm = run_lm_loss / denom
            avg_fw_kl = (run_fw_kl / run_fw_cnt) if run_fw_cnt > 0 else None
            avg_py_kl = (run_py_kl / run_py_cnt) if run_py_cnt > 0 else None
            run_sft_loss = 0.0
            run_lm_loss = 0.0
            run_fw_kl = 0.0
            run_fw_cnt = 0
            run_py_kl = 0.0
            run_py_cnt = 0
            steps_since_log = 0
            mid_lens = [L for L in (eval_lengths[0], 64, 96, eval_lengths[-1]) if L in eval_lengths]
            mid_lens = list(dict.fromkeys(mid_lens))
            ev_mid = evaluate_stage3_suite(
                model,
                suite=suite,
                bundle=bundle,
                eval_lengths=mid_lens,
                n_eval=n_eval_mid,
                batch_size=min(32, sft_batch_size),
                device=device,
                fineweb_distractors=eval_dist,
                seed_offset=step,
            )
            row: Dict[str, Any] = {
                "step": step,
                "lr": round(lr, 7),
                "w_kl": round(w_cur, 4),
                "train_sft_loss": round(avg_sft, 4),
                "train_lm_loss": round(avg_lm, 4),
                "acc": {k: v["final_acc"] for k, v in ev_mid.items()},
                "wall_sec": round(time.time() - t0, 1),
            }
            if avg_fw_kl is not None:
                row["train_fw_kl"] = round(avg_fw_kl, 4)
            if avg_py_kl is not None:
                row["train_py_kl"] = round(avg_py_kl, 4)
            curve.append(row)
            kl_str = (
                f"fw_kl={avg_fw_kl:.4f} py_kl={avg_py_kl:.4f}"
                if (avg_fw_kl is not None and avg_py_kl is not None)
                else f"lm={avg_lm:.3f}"
            )
            print(
                f"  [{getattr(model, 'arm', 'model')} | {suite} | w={w_cur:.2f}] "
                f"step {step:4d}/{steps} | sft_loss={avg_sft:.4f} | {kl_str} | acc={row['acc']} ({row['wall_sec']:.0f}s)",
                flush=True,
            )
            train_model.train()

    # 3. Final full evaluation across all L_eval (cast bf16 on CUDA for parity)
    model.eval()
    final_eval = evaluate_stage3_suite(
        model,
        suite=suite,
        bundle=bundle,
        eval_lengths=eval_lengths,
        n_eval=n_eval_final,
        batch_size=min(32, sft_batch_size),
        dict_k=16,
        device=device,
        fineweb_distractors=eval_dist,
        seed_offset=0,
    )

    # Extra Suite 3A-dict / 3B-ledger OOD dict size (K=32) + pure-lookup NOOP-only control (double dissociation!)
    extra_eval: Dict[str, Any] = {}
    if suite in ("py_a5_dict", "english_a5_ledger"):
        extra_eval["dict_K32_ood"] = evaluate_stage3_suite(
            model,
            suite=suite,
            bundle=bundle,
            eval_lengths=[L for L in (16, 64, 96, 128, 192) if L in eval_lengths],
            n_eval=n_eval_final,
            batch_size=min(32, sft_batch_size),
            dict_k=32,
            device=device,
            fineweb_distractors=eval_dist,
            seed_offset=33,
        )
        extra_eval["pure_lookup_noop_only"] = evaluate_stage3_suite(
            model,
            suite=suite,
            bundle=bundle,
            eval_lengths=[L for L in (16, 96, 128) if L in eval_lengths],
            n_eval=n_eval_final,
            batch_size=min(32, sft_batch_size),
            dict_k=16,
            noop_only=True,
            device=device,
            fineweb_distractors=eval_dist,
            seed_offset=44,
        )

    # 4. Suite 3C: Norm-preserving rank-1 Abelianization knockout (`I2b_rank1_normpres`, preserves all 15 v0 lanes!)
    i2b_eval: Optional[Dict[str, Any]] = None
    if isinstance(model, GradedGaugeBPETransformer124M) and getattr(model.cfg, "role3_mode", "so3") == "so3":
        # Fit u1 calibration axes directly on held-out Stage-3 eval batches (so I2b finds the BEST 1D axis for this task!)
        rng_cal = np.random.default_rng(123456)
        cal_len = min(128, max(eval_lengths))
        cal_batch = generate_stage3_batch(
            suite=suite,
            bundle=bundle,
            batch_size=16,
            l_min=cal_len,
            l_max=cal_len,
            rng=rng_cal,
            dict_k=16,
            device=device,
            fineweb_distractors=eval_dist,
        )
        n_L = model.cfg.n_layers
        h_gr = model.blocks[0].attn.n_graded
        n_blk = model.blocks[0].attn.n_na_blocks
        grams = torch.zeros((n_L, h_gr, n_blk, 3, 3), dtype=torch.float64, device=device)

        def _cap_om(li: int, om: torch.Tensor) -> None:
            w = om.double()
            grams[li] += torch.einsum("bhnti,bhntj->hnij", w, w)

        with torch.no_grad(), graded_intervention_context(model, so3_mode="none", capture_omega_fn=_cap_om):
            with amp:
                model(cal_batch.x, last_only=True)
        svd_task = uncentered_svd_metrics_from_gram(grams.cpu())
        u1_task = svd_task["u1"]
        cal_meta = {
            "n_seqs": int(cal_batch.x.shape[0]),
            "seq_len": int(cal_batch.x.shape[1]),
            "global_rank23_energy": round(float(svd_task["rank23_energy"].mean().item()), 4),
            "global_effective_rank": round(float(svd_task["effective_rank"].mean().item()), 4),
        }

        ko_lens = [L for L in (16, 64, 96, 128, 192) if L in eval_lengths]
        with graded_intervention_context(model, so3_mode="rank1_normpres", u1_axes=u1_task, lam_vault=0.0):
            i2b_main = evaluate_stage3_suite(
                model,
                suite=suite,
                bundle=bundle,
                eval_lengths=ko_lens,
                n_eval=n_eval_final,
                batch_size=min(32, sft_batch_size),
                dict_k=16,
                device=device,
                fineweb_distractors=eval_dist,
                seed_offset=0,
            )
            i2b_noop = None
            if suite in ("py_a5_dict", "english_a5_ledger"):
                i2b_noop = evaluate_stage3_suite(
                    model,
                    suite=suite,
                    bundle=bundle,
                    eval_lengths=[L for L in (16, 96, 128) if L in eval_lengths],
                    n_eval=n_eval_final,
                    batch_size=min(32, sft_batch_size),
                    dict_k=16,
                    noop_only=True,
                    device=device,
                    fineweb_distractors=eval_dist,
                    seed_offset=44,
                )
        i2b_eval = {
            "task_u1_cal_meta": cal_meta,
            "I2b_rank1_normpres": i2b_main,
            "I2b_pure_lookup_noop_only": i2b_noop,
        }

    # 5. Post-SFT Catastrophic Forgetting Audit
    post_fw = (
        evaluate_lm_loss_131m(model, val_fw_mm, seq_len=1024, batch_size=32, n_batches=40, device=device)
        if val_fw_mm is not None
        else None
    )
    post_py = eval_structured_code_fast(model, py_precomp, device=device) if py_precomp is not None else None

    wall_sec = round(time.time() - t0, 2)
    return {
        "suite": suite,
        "arm": getattr(model, "arm", "unknown"),
        "steps": steps,
        "lr_max": lr_max,
        "l_train_range": [l_train_min, l_train_max],
        "zeroshot_pre_sft": zeroshot_eval,
        "training_curve": curve,
        "final_eval": final_eval,
        "extra_eval": extra_eval,
        "knockout_I2b": i2b_eval,
        "forgetting_audit": {
            "pre_fw_1_31M": pre_fw,
            "post_fw_1_31M": post_fw,
            "delta_fw_nats": (
                round(post_fw["val_loss_nats"] - pre_fw["val_loss_nats"], 4)
                if (pre_fw and post_fw)
                else None
            ),
            "pre_py": pre_py,
            "post_py": post_py,
            "delta_py_nats": (
                round(post_py["code_all_nll"] - pre_py["code_all_nll"], 4)
                if (pre_py and post_py)
                else None
            ),
        },
        "wall_sec": wall_sec,
        "est_usd": round(wall_sec * H100_RATE_PER_SEC, 4),
    }


# ---------------------------------------------------------------------------
# Modal H100 Entrypoints
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("gauge-rope-stage3-transfer")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "numpy")
        .add_local_python_source("gauge_rope")
        .add_local_python_source("modal_gauge_124m")
        .add_local_python_source("modal_autopsy_124m")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=3600)
    def run_stage3_transfer_job(
        arm: str,
        suite: str,
        lr_max: float,
        seed: int = 0,
        steps: int = 2000,
        from_random_init: bool = False,
        python_mix_frac: float = 0.15,
        lm_replay_weight: float = 0.25,
        lm_batch_size: int = 8,
        replay_mode: str = "ce",
        weight_decay: float = 0.01,
        noop_episode_prob: float = 0.0,
        lm_py_frac: float = 0.15,
        kl_ramp_start_step: int = 0,
        kl_weight_end: Optional[float] = None,
        extra_eval_steps: Sequence[int] = (),
        lr_decay_start_step: int = 0,
    ) -> Dict[str, Any]:
        """Run one full Stage 3 transfer job on H100 (SFT + CE/KL replay + OOD eval + I2b knockout + forgetting)."""
        import tiktoken

        torch.set_float32_matmul_precision("high")
        data_vol.reload()
        enc = tiktoken.get_encoding("gpt2")
        bundle = build_stage3_token_bundle(enc)

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_fw_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        train_py_mm = np.memmap(cache_dir / "train_python_85M_preflight.bin", dtype=np.uint16, mode="r")
        val_fw_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        val_py_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        py_precomp = precompute_python_stratification_masks(val_py_mm, indent_tables, seq_len=1024, max_chunks=400)
        train_fw_distractors: Optional[List[Tuple[int, ...]]] = None
        eval_fw_distractors: Optional[List[Tuple[int, ...]]] = None
        if suite in ("english_a5", "english_a5_ledger"):
            train_fw_distractors = extract_fineweb_distractor_clauses(train_fw_mm, enc, n_clauses=512, seed=31415)
            eval_fw_distractors = extract_fineweb_distractor_clauses(
                val_fw_mm, enc, n_clauses=256, seed=271828, exclude_clauses=set(train_fw_distractors)
            )
            assert set(train_fw_distractors).isdisjoint(set(eval_fw_distractors)), "Train/eval FineWeb distractor overlap!"

        torch.manual_seed(seed)
        np.random.seed(seed)

        ref_model: Optional[torch.nn.Module] = None
        if from_random_init:
            model = build_124m_model(arm).to(device="cuda", dtype=torch.float32)
            ckpt_label = "random_init"
        else:
            mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0.0 else ""
            ckpt_path = Path(f"/cache/gauge_checkpoints/{arm}_124m{mix_tag}_7630steps_s{seed}.pt")
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing Stage 2 checkpoint: {ckpt_path}")
            # Load both trainable and frozen reference in fp32 master weights so step-0 KL is identically 0 under bf16 autocast!
            model = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.float32)
            if replay_mode == "kl" and (lm_replay_weight > 0.0 or (kl_weight_end or 0.0) > 0.0):
                ref_model = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.float32)
            ckpt_label = str(ckpt_path)

        res = run_stage3_sft_core(
            model=model,
            suite=suite,
            bundle=bundle,
            train_fw_mm=train_fw_mm,
            train_py_mm=train_py_mm,
            val_fw_mm=val_fw_mm,
            py_precomp=py_precomp,
            steps=steps,
            lr_max=lr_max,
            sft_batch_size=32,
            lm_batch_size=lm_batch_size,
            lm_replay_weight=lm_replay_weight if not from_random_init else 0.0,
            replay_mode=replay_mode if not from_random_init else "ce",
            ref_model=ref_model,
            weight_decay=weight_decay,
            noop_episode_prob=noop_episode_prob,
            lm_py_frac=lm_py_frac,
            kl_ramp_start_step=kl_ramp_start_step if not from_random_init else 0,
            kl_weight_end=kl_weight_end if not from_random_init else None,
            lr_decay_start_step=lr_decay_start_step,
            l_train_min=4,
            l_train_max=20,
            eval_lengths=DEFAULT_EVAL_LENGTHS,
            eval_every=500,
            extra_eval_steps=extra_eval_steps,
            n_eval_mid=128,
            n_eval_final=256,
            device="cuda",
            seed=seed,
            fineweb_distractors=train_fw_distractors,
            eval_fineweb_distractors=eval_fw_distractors,
            use_compile=True,
        )
        res["init_source"] = ckpt_label
        res["from_random_init"] = from_random_init
        res["replay_mode"] = replay_mode if not from_random_init else "none"
        res["lm_replay_weight"] = lm_replay_weight if not from_random_init else 0.0
        res["kl_ramp_start_step"] = kl_ramp_start_step if not from_random_init else 0
        res["kl_weight_end"] = kl_weight_end if not from_random_init else None
        res["lr_decay_start_step"] = int(lr_decay_start_step)
        res["lm_py_frac"] = lm_py_frac
        res["lm_batch_size"] = lm_batch_size if not from_random_init else 0
        res["weight_decay"] = weight_decay
        res["noop_episode_prob"] = noop_episode_prob
        res["seed"] = seed
        res["n_train_distractors"] = len(train_fw_distractors) if train_fw_distractors else 0
        res["n_eval_distractors"] = len(eval_fw_distractors) if eval_fw_distractors else 0
        res["sanity_floors_L96"] = compute_non_learned_sanity_floors(suite, bundle, l_eval=96, n_eval=512)
        res["gpu"] = torch.cuda.get_device_name(0)

        out_dir = Path("/cache/gauge_results/stage3")
        out_dir.mkdir(parents=True, exist_ok=True)
        ramp_tag = f"_to{kl_weight_end:.2f}" if kl_weight_end is not None else ""
        ds_tag = f"_ds{lr_decay_start_step}" if lr_decay_start_step > 0 else ""
        tag = f"{arm}_{'rand' if from_random_init else 'pre'}_{suite}_{replay_mode}_lr{lr_max:.1e}_w{lm_replay_weight:.2f}{ramp_tag}{ds_tag}_s{seed}"
        (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2))
        data_vol.commit()
        return res

    @app.local_entrypoint()
    def main(
        mode: str = "lr-sweep",
        seed: int = 0,
        seeds: str = "",
        steps: int = 2000,
        arm_lrs: str = "",
        suites: str = "py_a5_dict,english_a5",
        lm_replay_weight: float = 1.0,
        lm_batch_size: int = 12,
        rand_lr: float = 3e-4,
        include_pure_replay_check: bool = True,
    ) -> None:
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)

        if mode in ("v15-gate", "v15-controls"):
            # Stage 3 v1.5 Pre-Registered Two-Phase Decoupled Fisher-Barrier Causal Test (english_a5_ledger v2):
            # Phase 1 (steps 1..2500): warmup 100, constant lr=1.2e-4, weak KL leash w_kl=0.05 (50/50 FW/Py)
            # Phase 2 (steps 2501..4000): cosine lr=1.2e-4->1.2e-5, linear KL ramp w_kl=0.05->1.60
            lr_v15 = 1.2e-4
            steps_v15 = int(steps) if steps > 0 else 4000
            jobs_v15: List[Tuple[Any, ...]] = []
            if mode == "v15-gate":
                seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [1, 2]
                for s in seed_list:
                    jobs_v15.append(
                        (
                            "split_pure_so3_dekker_60_4",
                            "english_a5_ledger",
                            lr_v15,
                            s,
                            steps_v15,
                            False,
                            0.15,
                            0.05,
                            8,
                            "kl",
                            0.01,
                            0.05,
                            0.50,
                            2500,
                            1.60,
                            (2500,),
                            2500,
                        )
                    )
                out_p = out_dir / f"stage3_v15_gate_s{'_'.join(str(s) for s in seed_list)}.json"
            else:
                seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [0, 1, 2]
                if 0 in seed_list:
                    jobs_v15.append(
                        (
                            "split_pure_so3_dekker_60_4",
                            "english_a5_ledger",
                            lr_v15,
                            0,
                            steps_v15,
                            False,
                            0.15,
                            0.05,
                            8,
                            "kl",
                            0.01,
                            0.05,
                            0.50,
                            2500,
                            1.60,
                            (2500,),
                            2500,
                        )
                    )
                for s in seed_list:
                    for arm in ("split_abelian_twin_dekker_60_4", "standard_rope_124m"):
                        jobs_v15.append(
                            (
                                arm,
                                "english_a5_ledger",
                                lr_v15,
                                s,
                                steps_v15,
                                False,
                                0.15,
                                0.05,
                                8,
                                "kl",
                                0.01,
                                0.05,
                                0.50,
                                2500,
                                1.60,
                                (2500,),
                                2500,
                            )
                        )
                out_p = out_dir / f"stage3_v15_controls_s{'_'.join(str(s) for s in seed_list)}.json"

            print(
                f"Launching {len(jobs_v15)} parallel Stage 3 v1.5 {mode} jobs on english_a5_ledger v2 "
                f"(steps={steps_v15}, const lr={lr_v15:.1e} & w_kl=0.05 to 2500 -> cosine & w_kl=1.60, 50/50 FW/Py, wd=0.01, noop=0.05)...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs_v15))
            out_p.write_text(json.dumps(results, indent=2))
            print(f"\n=== Stage 3 v1.5 {mode} Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            n_gate_pass = 0
            for r in results:
                fe = r["final_eval"]
                k32 = r["extra_eval"].get("dict_K32_ood", {})
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(16/96/128)={ko['L16']['final_acc']:.3f}/{ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                np_b = r["extra_eval"].get("pure_lookup_noop_only", {})
                np_k = r["knockout_I2b"]["I2b_pure_lookup_noop_only"] if (r["knockout_I2b"] and r["knockout_I2b"].get("I2b_pure_lookup_noop_only")) else None
                np_s = (
                    f" | NOOP(16/96/128)={np_b['L16']['final_acc']:.3f}/{np_b['L96']['final_acc']:.3f}/{np_b['L128']['final_acc']:.3f}"
                    if np_b
                    else ""
                )
                if np_k:
                    np_s += f"->I2b({np_k['L16']['final_acc']:.3f}/{np_k['L96']['final_acc']:.3f}/{np_k['L128']['final_acc']:.3f})"
                k32_s = f" | K32(96/192)={k32['L96']['final_acc']:.3f}/{k32['L192']['final_acc']:.3f}" if k32 else ""
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                total_usd += r["est_usd"]
                gate_tag = ""
                if mode == "v15-gate" and ko is not None and np_b and np_k:
                    ok = (
                        fe["L96"]["final_acc"] >= 0.65
                        and ko["L16"]["final_acc"] <= 0.12
                        and ko["L96"]["final_acc"] <= 0.12
                        and min(np_b["L16"]["final_acc"], np_b["L96"]["final_acc"], np_b["L128"]["final_acc"]) >= 0.95
                        and min(np_k["L16"]["final_acc"], np_k["L96"]["final_acc"], np_k["L128"]["final_acc"]) >= 0.95
                        and dfw <= 0.05
                        and dpy <= 0.05
                    )
                    n_gate_pass += int(ok)
                    gate_tag = f" | GATE={'PASS' if ok else 'FAIL'}"
                print(
                    f"  [s{r['seed']}] {r['suite']:17s} | {r['arm']:30s} | "
                    f"L16={fe['L16']['final_acc']:.3f} L32={fe['L32']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{k32_s}{ko_s}{np_s} | dFW/Py={dfw:+.4f}/{dpy:+.4f}{gate_tag} (${r['est_usd']:.2f})"
                )
            if mode == "v15-gate":
                print(f"Step-1 Gate Verdict: {n_gate_pass}/{len(results)} PASS -> {'GO STEP-2 CONTROLS' if n_gate_pass >= 1 else 'HARD STOP ($0 STEP-2)'}")
            print(f"Total {mode} H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode in ("wave-4b2", "wave-4b3"):
            # Wave 4B-2 / 4B-3 Confirmatory Held-Out Seeds (100% Untouched v1.4!)
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [1, 2]
            lr_v14 = 1.2e-4
            steps_v14 = int(steps) if steps > 0 else 3000
            jobs_w: List[Tuple[Any, ...]] = []
            if mode == "wave-4b2":
                # 8 jobs (~$4.61): py_a5_dict all 3 arms x seeds + english_a5_ledger v2 SO(3)-only x seeds
                for s in seed_list:
                    for arm in STAGE3_ARMS:
                        jobs_w.append(
                            (arm, "py_a5_dict", lr_v14, s, steps_v14, False, 0.15, 0.25, 8, "kl", 0.01, 0.05, 0.50, 1600, 1.60, (1600,))
                        )
                    jobs_w.append(
                        ("split_pure_so3_dekker_60_4", "english_a5_ledger", lr_v14, s, steps_v14, False, 0.15, 0.25, 8, "kl", 0.01, 0.05, 0.50, 1600, 1.60, (1600,))
                    )
            else:
                # Conditional Wave 4B-3 (4 jobs, ~$2.13): english_a5_ledger v2 Twin + RoPE x seeds
                for s in seed_list:
                    for arm in ("split_abelian_twin_dekker_60_4", "standard_rope_124m"):
                        jobs_w.append(
                            (arm, "english_a5_ledger", lr_v14, s, steps_v14, False, 0.15, 0.25, 8, "kl", 0.01, 0.05, 0.50, 1600, 1.60, (1600,))
                        )
            seed_tag = "_".join(str(s) for s in seed_list)
            print(
                f"Launching {len(jobs_w)} parallel Stage 3 v1.4 {mode} jobs (seeds={seed_list}, untouched v1.4: "
                f"lr={lr_v14:.1e}, w_kl=0.25->1.60 @1600, 50/50 FW/Py, wd=0.01, noop=0.05)...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs_w))
            out_p = out_dir / f"stage3_v14_{mode.replace('-', '_')}_s{seed_tag}.json"
            out_p.write_text(json.dumps(results, indent=2))
            print(f"\n=== Stage 3 v1.4 {mode} Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                k32 = r["extra_eval"].get("dict_K32_ood", {})
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(16/96/128)={ko['L16']['final_acc']:.3f}/{ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                np_b = r["extra_eval"].get("pure_lookup_noop_only", {})
                np_k = r["knockout_I2b"]["I2b_pure_lookup_noop_only"] if (r["knockout_I2b"] and r["knockout_I2b"].get("I2b_pure_lookup_noop_only")) else None
                np_s = (
                    f" | NOOP(16/96/128)={np_b['L16']['final_acc']:.3f}/{np_b['L96']['final_acc']:.3f}/{np_b['L128']['final_acc']:.3f}"
                    if np_b
                    else ""
                )
                if np_k:
                    np_s += f"->I2b({np_k['L16']['final_acc']:.3f}/{np_k['L96']['final_acc']:.3f}/{np_k['L128']['final_acc']:.3f})"
                k32_s = f" | K32(96/192)={k32['L96']['final_acc']:.3f}/{k32['L192']['final_acc']:.3f}" if k32 else ""
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                total_usd += r["est_usd"]
                print(
                    f"  [s{r['seed']}] {r['suite']:17s} | {r['arm']:30s} | "
                    f"L16={fe['L16']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{k32_s}{ko_s}{np_s} | dFW/Py={dfw:+.4f}/{dpy:+.4f} (${r['est_usd']:.2f})"
                )
            print(f"Total {mode} H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode == "wave-4a-controls":
            # Wave 4A Seed-0 v1.4 Controls (6 parallel H100 jobs, ~$2.66):
            # 4 untouched v1.4 Twin/RoPE controls + 2 matched 3,000-step random_init SO(3) (lr=3e-4, w_kl=0, noop=0.05)
            lr_pre = 1.2e-4
            lr_rand = 3e-4
            steps_4a = int(steps) if steps > 0 else 3000
            jobs_4a: List[Tuple[Any, ...]] = []
            for suite_name in ("py_a5_dict", "english_a5_ledger"):
                for arm in ("split_abelian_twin_dekker_60_4", "standard_rope_124m"):
                    jobs_4a.append(
                        (arm, suite_name, lr_pre, seed, steps_4a, False, 0.15, 0.25, 8, "kl", 0.01, 0.05, 0.50, 1600, 1.60, (1600,))
                    )
                jobs_4a.append(
                    ("split_pure_so3_dekker_60_4", suite_name, lr_rand, seed, steps_4a, True, 0.15, 0.0, 0, "ce", 0.01, 0.05, 0.50, 0, None, (1600,))
                )
            print(
                f"Launching {len(jobs_4a)} parallel Wave 4A Seed-0 v1.4 control jobs "
                f"(Twin/RoPE untouched v1.4 + 3000-step random_init SO(3) @ lr={lr_rand:.1e})...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs_4a))
            out_p = out_dir / f"stage3_v14_wave4a_controls_s{seed}.json"
            out_p.write_text(json.dumps(results, indent=2))
            print("\n=== Stage 3 v1.4 Wave 4A Seed-0 Controls Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                k32 = r["extra_eval"].get("dict_K32_ood", {})
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(16/96/128)={ko['L16']['final_acc']:.3f}/{ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                np_b = r["extra_eval"].get("pure_lookup_noop_only", {})
                np_s = (
                    f" | NOOP(16/96/128)={np_b['L16']['final_acc']:.3f}/{np_b['L96']['final_acc']:.3f}/{np_b['L128']['final_acc']:.3f}"
                    if np_b
                    else ""
                )
                k32_s = f" | K32(96/192)={k32['L96']['final_acc']:.3f}/{k32['L192']['final_acc']:.3f}" if k32 else ""
                tag = "rand" if r["from_random_init"] else "pre "
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                dfw_s = f"{dfw:+.4f}/{dpy:+.4f}" if (dfw is not None and dpy is not None) else "n/a"
                total_usd += r["est_usd"]
                print(
                    f"  [{tag}] {r['suite']:17s} | {r['arm']:30s} | "
                    f"L16={fe['L16']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{k32_s}{ko_s}{np_s} | dFW/Py={dfw_s} (${r['est_usd']:.2f})"
                )
            print(f"Total Wave 4A H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode == "step-c-diag":
            # Stage 3 v1.4 Hard-Capped 2-Job SO(3) Diagnostic Probe (~$1.05-$1.20):
            # Linear KL consolidation ramp (0.25 -> 1.60 from step 1601..3000), 50/50 FW/Py, lr=1.2e-4, wd=0.01, 5% NOOP
            lr_c = 1.2e-4
            steps_c = int(steps) if steps > 0 else 3000
            jobs_c: List[Tuple[Any, ...]] = [
                ("split_pure_so3_dekker_60_4", suite_name, lr_c, seed, steps_c, False, 0.15, 0.25, 8, "kl", 0.01, 0.05, 0.50, 1600, 1.60, (1600,))
                for suite_name in ("py_a5_dict", "english_a5_ledger")
            ]
            print(
                f"Launching {len(jobs_c)} parallel Stage 3 v1.4 Step-C SO(3) diagnostic jobs "
                f"({steps_c} steps, lr={lr_c:.1e}, w_kl=0.25->1.60 @1600, 50/50 FW/Py, wd=0.01)...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs_c))
            out_p = out_dir / f"stage3_v14_step_c_diag_s{seed}.json"
            out_p.write_text(json.dumps(results, indent=2))
            print("\n=== Stage 3 v1.4 Step-C SO(3) Diagnostic Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                k32 = r["extra_eval"].get("dict_K32_ood", {})
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(16/96/128)={ko['L16']['final_acc']:.3f}/{ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                np_b = r["extra_eval"].get("pure_lookup_noop_only", {})
                np_k = r["knockout_I2b"]["I2b_pure_lookup_noop_only"] if (r["knockout_I2b"] and r["knockout_I2b"].get("I2b_pure_lookup_noop_only")) else None
                np_s = (
                    f" | NOOP(16/96/128)={np_b['L16']['final_acc']:.3f}/{np_b['L96']['final_acc']:.3f}/{np_b['L128']['final_acc']:.3f}"
                    if np_b
                    else ""
                )
                if np_k:
                    np_s += f"->I2b({np_k['L16']['final_acc']:.3f}/{np_k['L96']['final_acc']:.3f}/{np_k['L128']['final_acc']:.3f})"
                k32_s = f" | K32(96/192)={k32['L96']['final_acc']:.3f}/{k32['L192']['final_acc']:.3f}" if k32 else ""
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                total_usd += r["est_usd"]
                print(
                    f"  {r['suite']:17s} | {r['arm']:30s} | "
                    f"L16={fe['L16']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{k32_s}{ko_s}{np_s} | dFW/Py={dfw:+.4f}/{dpy:+.4f} (${r['est_usd']:.2f})"
                )
            print(f"Total Step-C H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode == "step-b-polish":
            # Stage 3 v1.2 Seed-0 Closure Wave: full symmetric 3-arm x 2-suite matrix under frozen-Stage-2 KL replay
            # (w_kl=2.0, B_lm=8, lr_max=1e-4, wd=0.0, noop_ep=0.05, 3000 steps)
            lr_b = 1e-4
            steps_b = int(steps) if steps > 0 else 3000
            jobs_b: List[Tuple[Any, ...]] = [
                (arm, suite_name, lr_b, seed, steps_b, False, 0.15, 2.0, 8, "kl", 0.0, 0.05)
                for suite_name in ("py_a5_dict", "english_a5_ledger")
                for arm in STAGE3_ARMS
            ]
            print(
                f"Launching {len(jobs_b)} parallel Stage 3 v1.2 Step-B KL-replay closure jobs ({steps_b} steps, lr={lr_b:.1e}, w_kl=2.0)...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs_b))
            out_p = out_dir / f"stage3_v12_step_b_polish_s{seed}.json"
            out_p.write_text(json.dumps(results, indent=2))
            print("\n=== Stage 3 v1.2 Step-B Closure Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(L16/L96/L128)={ko['L16']['final_acc']:.3f}/{ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                np_b = r["extra_eval"].get("pure_lookup_noop_only", {})
                np_k = r["knockout_I2b"]["I2b_pure_lookup_noop_only"] if (r["knockout_I2b"] and r["knockout_I2b"].get("I2b_pure_lookup_noop_only")) else None
                np_s = (
                    f" | NOOP(16/96/128)={np_b['L16']['final_acc']:.3f}/{np_b['L96']['final_acc']:.3f}/{np_b['L128']['final_acc']:.3f}"
                    if np_b
                    else ""
                )
                if np_k:
                    np_s += f"->I2b({np_k['L16']['final_acc']:.3f}/{np_k['L96']['final_acc']:.3f}/{np_k['L128']['final_acc']:.3f})"
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                total_usd += r["est_usd"]
                print(
                    f"  {r['suite']:17s} | {r['arm']:30s} | "
                    f"L16={fe['L16']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{ko_s}{np_s} | dFW/Py={dfw:+.4f}/{dpy:+.4f} (${r['est_usd']:.2f})"
                )
            print(f"Total Step-B H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode == "lr-sweep":
            # Phase 3.1: symmetric 2-LR sweep {1e-4, 3e-4} on py_a5_pure across all 3 Stage-2 s0 checkpoints
            jobs = [(arm, "py_a5_pure", lr, seed, steps, False, 0.15, 0.25, 8) for arm in STAGE3_ARMS for lr in (1e-4, 3e-4)]
            print(f"Launching {len(jobs)} parallel Stage 3.1 LR-sweep jobs on H100 (py_a5_pure, {steps} steps)...", flush=True)
            results = list(run_stage3_transfer_job.starmap(jobs))
            out_p = out_dir / f"stage3_lr_sweep_py_a5_pure_s{seed}.json"
            out_p.write_text(json.dumps(results, indent=2))

            print("\n=== Stage 3.1 LR Sweep Summary (py_a5_pure, Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(L96/L128)={ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                total_usd += r["est_usd"]
                print(
                    f"  {r['arm']:30s} lr={r['lr_max']:.0e} | "
                    f"L16={fe['L16']['final_acc']:.3f} L32={fe['L32']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{ko_s} | dFW={dfw:+.4f} (${r['est_usd']:.2f})"
                )
            print(f"Total Phase 3.1 H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        if mode == "full-poc":
            if not arm_lrs:
                raise ValueError("Pass --arm-lrs 'arm1=lr1,arm2=lr2,arm3=lr3'")
            lr_map: Dict[str, float] = {}
            for pair in arm_lrs.split(","):
                k, v = pair.strip().split("=")
                lr_map[k.strip()] = float(v.strip())
            suite_list = [s.strip() for s in suites.split(",") if s.strip()]
            for s in suite_list:
                if s not in VALID_STAGE3_SUITES:
                    raise ValueError(f"Unknown suite {s!r}")

            jobs: List[Tuple[Any, ...]] = []
            # Optional replay-anchored py_a5_pure fluency check for SO(3)
            if include_pure_replay_check:
                jobs.append(("split_pure_so3_dekker_60_4", "py_a5_pure", 1e-4, seed, 2000, False, 0.15, lm_replay_weight, lm_batch_size))
            # Pretrained arms on requested suites
            for s in suite_list:
                for arm in STAGE3_ARMS:
                    jobs.append((arm, s, lr_map[arm], seed, steps, False, 0.15, lm_replay_weight, lm_batch_size))
            # Random-init 124M SO(3) control on py_a5_pure + all requested suites
            rand_suites = list(dict.fromkeys(["py_a5_pure"] + suite_list))
            for s in rand_suites:
                jobs.append(("split_pure_so3_dekker_60_4", s, rand_lr, seed, steps, True, 0.15, 0.0, 0))

            print(
                f"Launching {len(jobs)} parallel Stage 3.2 PoC jobs on H100 ({steps} steps, w_lm={lm_replay_weight}, B_lm={lm_batch_size})...",
                flush=True,
            )
            results = list(run_stage3_transfer_job.starmap(jobs))
            out_p = out_dir / f"stage3_poc_suites_s{seed}.json"
            out_p.write_text(json.dumps(results, indent=2))

            print("\n=== Stage 3.2 PoC Suites Summary (Unrestricted 50k-Vocab Top-1) ===")
            total_usd = 0.0
            for r in results:
                fe = r["final_eval"]
                ko = r["knockout_I2b"]["I2b_rank1_normpres"] if r["knockout_I2b"] else None
                ko_s = f" | I2b(L96/L128)={ko['L96']['final_acc']:.3f}/{ko['L128']['final_acc']:.3f}" if ko else ""
                tag = "rand" if r["from_random_init"] else "pre "
                dfw = r["forgetting_audit"]["delta_fw_nats"]
                dpy = r["forgetting_audit"]["delta_py_nats"]
                dfw_s = f"{dfw:+.4f}/{dpy:+.4f}" if (dfw is not None and dpy is not None) else "n/a"
                total_usd += r["est_usd"]
                print(
                    f"  [{tag}] {r['suite']:10s} | {r['arm']:30s} lr={r['lr_max']:.1e} | "
                    f"L16={fe['L16']['final_acc']:.3f} L64={fe['L64']['final_acc']:.3f} "
                    f"L96={fe['L96']['final_acc']:.3f} L128={fe['L128']['final_acc']:.3f} L192={fe['L192']['final_acc']:.3f}"
                    f"{ko_s} | dFW/Py={dfw_s} (${r['est_usd']:.2f})"
                )
            print(f"Total Phase 3.2 H100 cost: ${total_usd:.2f} | Saved -> {out_p}")
            return

        raise ValueError(f"Unknown mode {mode!r}; expected 'lr-sweep', 'full-poc', 'step-b-polish', 'step-c-diag', 'wave-4a-controls', 'wave-4b2', 'wave-4b3', 'v15-gate', or 'v15-controls'")
