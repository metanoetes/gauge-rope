"""Parallel falsification benchmark runner for Paper 2A (`gauge-rope`).

Runs the 6 parameter-matched arms across the 4 pre-registered benchmarks (`a5_compose`,
`dyck2_stack`, `pole_overwrite`, `semantic_offset`) with strict ID/OOD separation and
saves per-seed JSON + markdown summary tables to `results/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gauge_rope import (
    A5_MQAR_VOCAB,
    A5_ORDER,
    CONTENT_VOCAB,
    DYCK2_CLASSES,
    S4_MQAR_VOCAB,
    S5_MQAR_VOCAB,
    S5_ORDER,
    TOTAL_VOCAB,
    VALID_MODEL_ARMS,
    CausalGaugeAttentionArm,
    GaugeCausalTransformer,
    generate_a5_batch,
    generate_a5_double_swap_batch,
    generate_a5_mqar_joint_batch,
    generate_a5_mqar_warmup_batch,
    generate_dyck2_batch,
    generate_pole_overwrite_batch,
    generate_s4_mqar_joint_batch,
    generate_s4_mqar_warmup_batch,
    generate_s5_batch,
    generate_s5_mqar_joint_batch,
    generate_s5_mqar_warmup_batch,
    generate_semantic_offset_batch,
)

ALL_ARMS = list(VALID_MODEL_ARMS)
ALL_TASKS = [
    "a5_compose",
    "a5_double_swap",
    "dyck2_stack",
    "pole_overwrite",
    "semantic_offset",
    "a5_mqar_joint",
    "s4_swap_mqar",
    "s5_swap",
    "s5_swap_mqar",
]


def set_seed(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def _task_spec(task: str) -> Tuple[int, int, int]:
    """Return `(n_classes, n_heads, vocab_size)` for each benchmark."""
    if task in ("a5_compose", "a5_double_swap"):
        return A5_ORDER, 4, TOTAL_VOCAB
    if task == "dyck2_stack":
        return DYCK2_CLASSES, 4, TOTAL_VOCAB
    if task == "pole_overwrite":
        return CONTENT_VOCAB, 1, TOTAL_VOCAB  # Strict single-head pole-protection stress test!
    if task == "semantic_offset":
        return CONTENT_VOCAB, 4, TOTAL_VOCAB
    if task == "a5_mqar_joint":
        return CONTENT_VOCAB, 4, A5_MQAR_VOCAB
    if task == "s4_swap_mqar":
        return CONTENT_VOCAB, 4, S4_MQAR_VOCAB
    if task == "s5_swap":
        return S5_ORDER, 4, TOTAL_VOCAB
    if task == "s5_swap_mqar":
        return CONTENT_VOCAB, 4, S5_MQAR_VOCAB
    raise ValueError(f"Unknown task {task!r}")


@torch.no_grad()
def evaluate_a5(model: GaugeCausalTransformer, device: str, n_eval: int = 1024, double_swap: bool = False) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128
    gen_fn = generate_a5_double_swap_batch if double_swap else generate_a5_batch

    specs = [
        ("id_L16", 16, 0),
        ("ood_L48", 48, 0),
        ("ood_L96", 96, 0),
        ("ood_L192", 192, 0),
        ("ood_L48_fill96", 48, 96),
    ]
    for name, n_moves, flen in specs:
        correct_final = 0
        total = 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y = gen_fn(cur_bs, n_moves=n_moves, rng=eval_rng, filler_len=flen, device=device)
            logits, _ = model(x)  # final position only
            preds = logits.argmax(dim=-1)
            correct_final += int((preds == y[:, -1]).sum().item())
            total += cur_bs
        results[name] = round(correct_final / total, 4)

    # Diagnostic: inspect non-Abelian (j, k) vs Abelian (i) Lie algebra usage on OOD L48
    diag_rng = np.random.default_rng(7777)
    x_d, _ = gen_fn(16, n_moves=48, rng=diag_rng, filler_len=0, device=device)
    _, diags = model(x_d, return_diagnostics=True)
    if diags and "jk_nonabelian_mag" in diags[0]:
        results["L0_i_mag"] = round(float(diags[0]["i_axis_mag"].item()), 4)
        results["L0_jk_nonabelian_mag"] = round(float(diags[0]["jk_nonabelian_mag"].item()), 4)
    return results


@torch.no_grad()
def evaluate_dyck2(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    specs = [
        ("id_L32_d6", 32, 6, 0.25),
        ("ood_L96_d12", 96, 12, 0.25),
        ("ood_L160_d16", 160, 16, 0.25),
        ("ood_L96_fill60", 96, 10, 0.60),
    ]
    for name, slen, mdepth, fprob in specs:
        all_corr, all_tot = 0, 0
        pop_corr, pop_tot = 0, 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y, after_close = generate_dyck2_batch(
                cur_bs, seq_len=slen, max_depth=mdepth, rng=eval_rng, filler_prob=fprob, device=device
            )
            logits, _ = model(x, return_all_positions=True)
            preds = logits.argmax(dim=-1)
            # Exclude START token at pos 0
            match = preds[:, 1:] == y[:, 1:]
            all_corr += int(match.sum().item())
            all_tot += match.numel()
            ac = after_close[:, 1:]
            if ac.any():
                pop_corr += int(match[ac].sum().item())
                pop_tot += int(ac.sum().item())
        results[f"{name}_all"] = round(all_corr / max(1, all_tot), 4)
        results[f"{name}_pop"] = round(pop_corr / max(1, pop_tot), 4)
    return results


@torch.no_grad()
def evaluate_pole_overwrite(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    conds = [
        ("id_U8_rep", 8, 24, "rep"),
        ("ood_U24_nonrep", 24, 64, "nonrep"),
        ("ood_U32_nonrep", 32, 64, "nonrep"),
        ("ood_U32_rep", 32, 128, "rep"),
        ("ood_U48_nonrep", 48, 96, "nonrep"),
    ]
    for label, n_upd, flen, mode in conds:
        split_accs = {}
        for split in ("overwritten", "untouched"):
            correct = 0
            stale_hits = 0
            total = 0
            cur_bs = min(bs, max(1, n_eval))
            n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
            for _ in range(n_batches):
                ob = generate_pole_overwrite_batch(
                    cur_bs,
                    n_updates=n_upd,
                    filler_len=flen,
                    mode=mode,
                    rng=eval_rng,
                    n_keys=4,
                    query_split=split,
                    n_queries=1,
                    device=device,
                )
                logits, _ = model(ob.x)
                preds = logits.argmax(dim=-1).cpu().tolist()
                ys = ob.y.cpu().tolist()
                for b_i, (p, y_true) in enumerate(zip(preds, ys)):
                    if p == y_true:
                        correct += 1
                    elif p in ob.stale_vals[b_i]:
                        stale_hits += 1
                    total += 1
            acc = round(correct / total, 4)
            split_accs[split] = acc
            results[f"{label}_{split}_acc"] = acc
            if split == "overwritten":
                results[f"{label}_stale_err"] = round(stale_hits / total, 4)
        results[f"{label}_bal_acc"] = round(0.5 * (split_accs["overwritten"] + split_accs["untouched"]), 4)
    return results


@torch.no_grad()
def evaluate_semantic_offset(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    specs = [
        ("fixed1_all", 1, (1, 2, 4, 6, 8), True),
        ("id_dwell5_interior_k468", 5, (4, 6, 8), False),
        ("ood_dwell12_all", 12, (1, 2, 4, 6, 8), False),
        ("ood_dwell12_interior_k468", 12, (4, 6, 8), False),
    ]
    for tag, mdw, k_list, fixed in specs:
        correct, total = 0, 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y, _ = generate_semantic_offset_batch(
                cur_bs, max_dwell=mdw, rng=eval_rng, allowed_offsets=k_list, fixed_dwell=fixed, device=device
            )
            preds = model(x)[0].argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += cur_bs
        results[tag] = round(correct / total, 4)
    return results


@torch.no_grad()
def evaluate_a5_mqar_joint(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    # Pure lossless MQAR (L=0) capacity cliff across K = 8..60 keys
    for tag, nk in (
        ("id_K8_L0_mqar", 8),
        ("ood_K16_L0_mqar", 16),
        ("ood_K24_L0_mqar", 24),
        ("ood_K32_L0_mqar", 32),
        ("ood_K48_L0_mqar", 48),
        ("ood_K60_L0_mqar", 60),
    ):
        corr, tot = 0, 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y_seq = generate_a5_mqar_warmup_batch(cur_bs, n_keys=nk, n_queries=nk, rng=eval_rng, device=device)
            logits, _ = model(x, return_all_positions=True)
            mask = y_seq != -100
            corr += int((logits.argmax(dim=-1)[mask] == y_seq[mask]).sum().item())
            tot += int(mask.sum().item())
        results[tag] = round(corr / max(1, tot), 4)

    # Composite A_5 + lossless KV recall across ID, OOD horizons, and high-K capacity cliff
    specs = [
        ("id_K12_L16", 12, 16, 0),
        ("ood_K12_L48", 12, 48, 0),
        ("ood_K12_L96", 12, 96, 0),
        ("ood_K16_L96", 16, 96, 0),
        ("ood_K24_L96", 24, 96, 0),
        ("ood_K48_L96", 48, 96, 0),
        ("ood_K60_L96", 60, 96, 0),
        ("ood_K16_L144", 16, 144, 0),
        ("ood_K16_L48_fill64", 16, 48, 64),
    ]
    for name, n_keys, n_moves, flen in specs:
        correct_final = 0
        total = 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, _, final_y = generate_a5_mqar_joint_batch(
                cur_bs, n_keys=n_keys, n_moves=n_moves, rng=eval_rng, filler_len=flen, device=device
            )
            logits, _ = model(x)  # final position only
            preds = logits.argmax(dim=-1)
            correct_final += int((preds == final_y).sum().item())
            total += cur_bs
        results[name] = round(correct_final / total, 4)

    diag_rng = np.random.default_rng(7777)
    x_d, _, _ = generate_a5_mqar_joint_batch(16, n_keys=16, n_moves=48, rng=diag_rng, filler_len=0, device=device)
    _, diags = model(x_d, return_diagnostics=True)
    if diags and "jk_nonabelian_mag" in diags[0]:
        results["L0_i_mag"] = round(float(diags[0]["i_axis_mag"].item()), 4)
        results["L0_jk_nonabelian_mag"] = round(float(diags[0]["jk_nonabelian_mag"].item()), 4)
    return results


@torch.no_grad()
def evaluate_s4_swap_mqar(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    for tag, nk in (("id_K8_L0_mqar", 8), ("ood_K16_L0_mqar", 16), ("ood_K24_L0_mqar", 24)):
        corr, tot = 0, 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y_seq = generate_s4_mqar_warmup_batch(cur_bs, n_keys=nk, n_queries=nk, rng=eval_rng, device=device)
            logits, _ = model(x, return_all_positions=True)
            mask = y_seq != -100
            corr += int((logits.argmax(dim=-1)[mask] == y_seq[mask]).sum().item())
            tot += int(mask.sum().item())
        results[tag] = round(corr / max(1, tot), 4)

    specs = [
        ("id_K12_L16", 12, 16, 0),
        ("ood_K12_L48", 12, 48, 0),
        ("ood_K12_L96", 12, 96, 0),
        ("ood_K16_L96", 16, 96, 0),
        ("ood_K20_L96", 20, 96, 0),
        ("ood_K24_L96", 24, 96, 0),
        ("ood_K16_L144", 16, 144, 0),
        ("ood_K16_L48_fill64", 16, 48, 64),
    ]
    for name, n_keys, n_moves, flen in specs:
        correct_final = 0
        total = 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, _, final_y = generate_s4_mqar_joint_batch(
                cur_bs, n_keys=n_keys, n_moves=n_moves, rng=eval_rng, filler_len=flen, device=device
            )
            logits, _ = model(x)
            preds = logits.argmax(dim=-1)
            correct_final += int((preds == final_y).sum().item())
            total += cur_bs
        results[name] = round(correct_final / total, 4)

    diag_rng = np.random.default_rng(7777)
    x_d, _, _ = generate_s4_mqar_joint_batch(16, n_keys=16, n_moves=48, rng=diag_rng, filler_len=0, device=device)
    _, diags = model(x_d, return_diagnostics=True)
    if diags and "jk_nonabelian_mag" in diags[0]:
        results["L0_i_mag"] = round(float(diags[0]["i_axis_mag"].item()), 4)
        results["L0_jk_nonabelian_mag"] = round(float(diags[0]["jk_nonabelian_mag"].item()), 4)
    return results


@torch.no_grad()
def evaluate_s5_swap(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    specs = [
        ("id_L16", 16, 0),
        ("ood_L48", 48, 0),
        ("ood_L96", 96, 0),
        ("ood_L192", 192, 0),
        ("ood_L48_fill96", 48, 96),
    ]
    for name, n_moves, flen in specs:
        correct_final = 0
        total = 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y = generate_s5_batch(cur_bs, n_moves=n_moves, rng=eval_rng, filler_len=flen, device=device)
            logits, _ = model(x)
            preds = logits.argmax(dim=-1)
            correct_final += int((preds == y[:, -1]).sum().item())
            total += cur_bs
        results[name] = round(correct_final / total, 4)

    diag_rng = np.random.default_rng(7777)
    x_d, _ = generate_s5_batch(16, n_moves=48, rng=diag_rng, filler_len=0, device=device)
    _, diags = model(x_d, return_diagnostics=True)
    if diags and "jk_nonabelian_mag" in diags[0]:
        results["L0_i_mag"] = round(float(diags[0]["i_axis_mag"].item()), 4)
        results["L0_jk_nonabelian_mag"] = round(float(diags[0]["jk_nonabelian_mag"].item()), 4)
    if diags and "so5_gen_mag" in diags[0]:
        results["L0_so5_gen_mag"] = round(float(diags[0]["so5_gen_mag"].item()), 4)
    return results


@torch.no_grad()
def evaluate_s5_swap_mqar(model: GaugeCausalTransformer, device: str, n_eval: int = 1024) -> Dict[str, Any]:
    model.eval()
    eval_rng = np.random.default_rng(9999)
    results: Dict[str, Any] = {}
    bs = 128

    for tag, nk in (
        ("id_K12_L0_mqar", 12),
        ("ood_K24_L0_mqar", 24),
        ("ood_K48_L0_mqar", 48),
        ("ood_K60_L0_mqar", 60),
    ):
        corr, tot = 0, 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, y_seq = generate_s5_mqar_warmup_batch(cur_bs, n_keys=nk, n_queries=nk, rng=eval_rng, device=device)
            logits, _ = model(x, return_all_positions=True)
            mask = y_seq != -100
            corr += int((logits.argmax(dim=-1)[mask] == y_seq[mask]).sum().item())
            tot += int(mask.sum().item())
        results[tag] = round(corr / max(1, tot), 4)

    specs = [
        ("id_K16_L16", 16, 16, 0),
        ("ood_K16_L48", 16, 48, 0),
        ("ood_K16_L96", 16, 96, 0),
        ("ood_K24_L96", 24, 96, 0),
        ("ood_K48_L96", 48, 96, 0),
        ("ood_K60_L96", 60, 96, 0),
        ("ood_K16_L144", 16, 144, 0),
        ("ood_K16_L48_fill64", 16, 48, 64),
    ]
    for name, n_keys, n_moves, flen in specs:
        correct_final = 0
        total = 0
        cur_bs = min(bs, max(1, n_eval))
        n_batches = max(1, (n_eval + cur_bs - 1) // cur_bs)
        for _ in range(n_batches):
            x, _, final_y = generate_s5_mqar_joint_batch(
                cur_bs, n_keys=n_keys, n_moves=n_moves, rng=eval_rng, filler_len=flen, device=device
            )
            logits, _ = model(x)
            preds = logits.argmax(dim=-1)
            correct_final += int((preds == final_y).sum().item())
            total += cur_bs
        results[name] = round(correct_final / total, 4)

    diag_rng = np.random.default_rng(7777)
    x_d, _, _ = generate_s5_mqar_joint_batch(16, n_keys=16, n_moves=48, rng=diag_rng, filler_len=0, device=device)
    _, diags = model(x_d, return_diagnostics=True)
    if diags and "so5_gen_mag" in diags[0]:
        results["L0_so5_gen_mag"] = round(float(diags[0]["so5_gen_mag"].item()), 4)
    return results


def train_and_eval_job(job: Tuple[Any, ...]) -> Dict[str, Any]:
    task, arm, seed, steps, batch_size, device, n_eval = job[:7]
    d_model = int(job[7]) if len(job) > 7 else 64
    n_layers = int(job[8]) if len(job) > 8 else 2
    base_d_ff = int(round(2.5 * d_model))
    if device == "cpu":
        torch.set_num_threads(1)
    t0 = time.time()
    rng = set_seed(2000 * (1 + ALL_TASKS.index(task)) + 31 * seed)

    n_classes, n_heads, vocab_size = _task_spec(task)
    model = GaugeCausalTransformer(
        vocab_size=vocab_size,
        n_classes=n_classes,
        arm=arm,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        base_d_ff=base_d_ff,
        param_match=True,
        rope_base=500.0,
    ).to(device)

    lr_max = 3.5e-3 if d_model <= 64 else 2.5e-3
    lr_min = 0.1 * lr_max
    warmup = max(40, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-2)

    loss_curve: List[float] = []
    running_loss = 0.0
    s1 = int(0.22 * steps)
    s2 = int(0.42 * steps)

    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            lr = lr_max * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if task in ("a5_compose", "a5_double_swap"):
            # Train on lengths 4..24 with occasional identity/filler tokens (25% of batches)
            n_moves = int(rng.integers(4, 25))
            flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
            gen_fn = generate_a5_double_swap_batch if task == "a5_double_swap" else generate_a5_batch
            x, y = gen_fn(batch_size, n_moves=n_moves, rng=rng, filler_len=flen, device=device)
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, n_classes), y[:, 1:].reshape(-1))

        elif task == "dyck2_stack":
            slen = int(rng.choice([16, 24, 32]))
            mdepth = 4 if step <= s1 else 6
            x, y, _ = generate_dyck2_batch(
                batch_size, seq_len=slen, max_depth=mdepth, rng=rng, filler_prob=0.25, device=device
            )
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, n_classes), y[:, 1:].reshape(-1))

        elif task == "pole_overwrite":
            if step <= s1:
                n_upd, flen = 0, 0
            elif step <= s2:
                n_upd, flen = 4, int(rng.choice([0, 8, 16]))
            else:
                n_upd, flen = int(rng.choice([6, 8, 10])), int(rng.choice([16, 24, 32]))
            mode = "rep" if (step % 2 == 0) else "nonrep"
            ob = generate_pole_overwrite_batch(
                batch_size,
                n_updates=n_upd,
                filler_len=flen,
                mode=mode,
                rng=rng,
                n_keys=4,
                n_queries=4,
                device=device,
            )
            logits, _ = model(ob.x, query_positions=ob.q_positions)
            loss = F.cross_entropy(logits.reshape(-1, n_classes), ob.y.reshape(-1))

        elif task == "semantic_offset":
            max_dw = 1 if (step <= int(0.15 * steps) or step % 5 == 0) else 5
            x, y, _ = generate_semantic_offset_batch(
                batch_size, max_dwell=max_dw, rng=rng, allowed_offsets=(1, 2, 4, 6, 8), fixed_dwell=(max_dw == 1), device=device
            )
            logits, _ = model(x)
            loss = F.cross_entropy(logits, y)

        elif task == "a5_mqar_joint":
            # Pure 64-way value retrieval supervision (zero state-ID labels!)
            # Stage 1 (0..15%): multi-query K=8..12 MQAR warm-up so every arm groks the 60-key KV table to ~1.00
            # Stage 2 (15..35%): short A_5 chains (1..8 moves, K=12) + 20% MQAR refresh
            # Stage 3 (35..100%): full ID chains (4..24 moves, K=12..16, periodic NOOP filler) + 15% MQAR refresh
            if step <= int(0.15 * steps):
                nk = 8 if step <= int(0.11 * steps) else 12
                x, y_seq = generate_a5_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
            elif step <= int(0.35 * steps):
                if step % 5 == 0:
                    x, y_seq = generate_a5_mqar_warmup_batch(batch_size, n_keys=12, n_queries=12, rng=rng, device=device)
                else:
                    n_moves = int(rng.integers(1, 9))
                    x, y_seq, _ = generate_a5_mqar_joint_batch(
                        batch_size, n_keys=12, n_moves=n_moves, rng=rng, filler_len=0, device=device
                    )
            else:
                if step % 7 == 0:
                    nk = int(rng.choice([8, 12, 16]))
                    x, y_seq = generate_a5_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
                else:
                    nk = int(rng.choice([12, 16]))
                    n_moves = int(rng.integers(4, 25))
                    flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
                    x, y_seq, _ = generate_a5_mqar_joint_batch(
                        batch_size, n_keys=nk, n_moves=n_moves, rng=rng, filler_len=flen, device=device
                    )
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(
                logits.reshape(-1, n_classes), y_seq.reshape(-1), ignore_index=-100
            )

        elif task == "s4_swap_mqar":
            # Exact mirror of a5_mqar_joint over octahedral group S_4 (24 states, pure 2-register swaps, K in {8,12,16})
            if step <= int(0.15 * steps):
                nk = 8 if step <= int(0.11 * steps) else 12
                x, y_seq = generate_s4_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
            elif step <= int(0.35 * steps):
                if step % 5 == 0:
                    x, y_seq = generate_s4_mqar_warmup_batch(batch_size, n_keys=12, n_queries=12, rng=rng, device=device)
                else:
                    n_moves = int(rng.integers(1, 9))
                    x, y_seq, _ = generate_s4_mqar_joint_batch(
                        batch_size, n_keys=12, n_moves=n_moves, rng=rng, filler_len=0, device=device
                    )
            else:
                if step % 7 == 0:
                    nk = int(rng.choice([8, 12, 16]))
                    x, y_seq = generate_s4_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
                else:
                    nk = int(rng.choice([8, 12, 16]))
                    n_moves = int(rng.integers(4, 25))
                    flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
                    x, y_seq, _ = generate_s4_mqar_joint_batch(
                        batch_size, n_keys=nk, n_moves=n_moves, rng=rng, filler_len=flen, device=device
                    )
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(
                logits.reshape(-1, n_classes), y_seq.reshape(-1), ignore_index=-100
            )

        elif task == "s5_swap":
            # Identical training protocol to a5_compose over 120-element full symmetric group S_5
            n_moves = int(rng.integers(4, 25))
            flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
            x, y = generate_s5_batch(batch_size, n_moves=n_moves, rng=rng, filler_len=flen, device=device)
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(logits[:, 1:].reshape(-1, n_classes), y[:, 1:].reshape(-1))

        elif task == "s5_swap_mqar":
            # Exact mirror of a5_mqar_joint over S_5 (120 states; K=16..24 gives ~15-20% step hit rate matching A_5)
            if step <= int(0.15 * steps):
                nk = 12 if step <= int(0.11 * steps) else 16
                x, y_seq = generate_s5_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
            elif step <= int(0.35 * steps):
                if step % 5 == 0:
                    x, y_seq = generate_s5_mqar_warmup_batch(batch_size, n_keys=16, n_queries=16, rng=rng, device=device)
                else:
                    n_moves = int(rng.integers(1, 9))
                    x, y_seq, _ = generate_s5_mqar_joint_batch(
                        batch_size, n_keys=24, n_moves=n_moves, rng=rng, filler_len=0, device=device
                    )
            else:
                if step % 7 == 0:
                    nk = int(rng.choice([12, 16, 24]))
                    x, y_seq = generate_s5_mqar_warmup_batch(batch_size, n_keys=nk, n_queries=nk, rng=rng, device=device)
                else:
                    nk = int(rng.choice([16, 24]))
                    n_moves = int(rng.integers(4, 25))
                    flen = int(rng.integers(0, 13)) if (step % 4 == 0) else 0
                    x, y_seq, _ = generate_s5_mqar_joint_batch(
                        batch_size, n_keys=nk, n_moves=n_moves, rng=rng, filler_len=flen, device=device
                    )
            logits, _ = model(x, return_all_positions=True)
            loss = F.cross_entropy(
                logits.reshape(-1, n_classes), y_seq.reshape(-1), ignore_index=-100
            )
        else:
            raise ValueError(f"Unknown task {task!r}")

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += float(loss.item())
        if step % max(1, steps // 10) == 0:
            loss_curve.append(round(running_loss / max(1, steps // 10), 4))
            running_loss = 0.0

    if task == "a5_compose":
        metrics = evaluate_a5(model, device=device, n_eval=n_eval, double_swap=False)
    elif task == "a5_double_swap":
        metrics = evaluate_a5(model, device=device, n_eval=n_eval, double_swap=True)
    elif task == "dyck2_stack":
        metrics = evaluate_dyck2(model, device=device, n_eval=n_eval)
    elif task == "pole_overwrite":
        metrics = evaluate_pole_overwrite(model, device=device, n_eval=n_eval)
    elif task == "semantic_offset":
        metrics = evaluate_semantic_offset(model, device=device, n_eval=n_eval)
    elif task == "a5_mqar_joint":
        metrics = evaluate_a5_mqar_joint(model, device=device, n_eval=n_eval)
    elif task == "s4_swap_mqar":
        metrics = evaluate_s4_swap_mqar(model, device=device, n_eval=n_eval)
    elif task == "s5_swap":
        metrics = evaluate_s5_swap(model, device=device, n_eval=n_eval)
    elif task == "s5_swap_mqar":
        metrics = evaluate_s5_swap_mqar(model, device=device, n_eval=n_eval)

    gate_stats: Dict[str, Any] = {}
    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        eps_t = attn.get_epsilons() if hasattr(attn, "get_epsilons") else None
        if eps_t is not None:
            gate_stats[f"L{li}_eps"] = [round(v, 3) for v in eps_t.detach().cpu().tolist()]
        lam_t = attn.get_lambdas() if hasattr(attn, "get_lambdas") else None
        if lam_t is not None:
            gate_stats[f"L{li}_lams"] = [round(v, 4) for v in lam_t.detach().cpu().tolist()]
        if hasattr(attn, "alpha_proj") and hasattr(attn, "beta_proj"):
            gate_stats[f"L{li}_alpha_bias"] = [
                round(v, 4) for v in torch.sigmoid(attn.alpha_proj.bias).detach().cpu().tolist()
            ]
            gate_stats[f"L{li}_beta_bias"] = [
                round(v, 4) for v in (2.0 * torch.sigmoid(attn.beta_proj.bias)).detach().cpu().tolist()
            ]

    elapsed = round(time.time() - t0, 2)
    print(
        f"[DONE] task={task:15s} arm={arm:18s} seed={seed} ({elapsed:5.1f}s) "
        f"params={model.count_parameters()} loss_end={loss_curve[-1]:.4f} metrics={json.dumps(metrics)}",
        flush=True,
    )
    return {
        "task": task,
        "arm": arm,
        "seed": seed,
        "n_heads": n_heads,
        "d_ff": model.d_ff,
        "params": model.count_parameters(),
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_sec": elapsed,
        "loss_curve": loss_curve,
        "metrics": metrics,
        "gate_stats": gate_stats,
    }


def aggregate_results(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in runs:
        grouped.setdefault(r["task"], {}).setdefault(r["arm"], []).append(r)

    summary: Dict[str, Any] = {}
    for task, by_arm in grouped.items():
        summary[task] = {}
        for arm, arm_runs in by_arm.items():
            metric_keys = list(arm_runs[0]["metrics"].keys())
            agg_m: Dict[str, Any] = {"n_seeds": len(arm_runs), "params": arm_runs[0]["params"], "d_ff": arm_runs[0]["d_ff"]}
            for k in metric_keys:
                vals = [ar["metrics"][k] for ar in arm_runs]
                agg_m[k] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 4),
                    "per_seed": vals,
                }
            summary[task][arm] = agg_m
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    parser.add_argument("--arms", nargs="+", default=ALL_ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=str, default="results/falsification_3seed.json")
    args = parser.parse_args()

    jobs = [
        (task, arm, seed, args.steps, args.batch_size, args.device, args.n_eval, args.d_model, args.n_layers)
        for task in args.tasks
        for arm in args.arms
        for seed in args.seeds
    ]

    print(
        f"Launching {len(jobs)} runs across tasks={args.tasks}, arms={len(args.arms)}, "
        f"seeds={args.seeds}, steps={args.steps}, workers={args.workers}, device={args.device}",
        flush=True,
    )
    t0 = time.time()
    runs: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for j in jobs:
            runs.append(train_and_eval_job(j))
    else:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for res in ex.map(train_and_eval_job, jobs):
                runs.append(res)

    total_sec = round(time.time() - t0, 2)
    payload = {
        "config": vars(args),
        "total_wall_sec": total_sec,
        "summary": aggregate_results(runs),
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {len(runs)} runs in {total_sec:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
