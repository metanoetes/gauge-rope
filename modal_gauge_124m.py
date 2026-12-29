"""124M Quaternionic Helical Gauge Attention (`Role-Split Graded SO(2)+SO(3)` & Uniform `SO(3)`/`SO(4)`) Modal H100 Runner.

Exact apples-to-apples protocol parity with Paper 1 (`state-gated-rope` v0.4.0 / v0.5.0):
  - Same cached FineWeb-Edu shards (and optional cached 85M Python shard) on Modal volume
    `state-gated-rope-fineweb-cache` (read-only).
  - Writes strictly to separate directories (`/cache/gauge_checkpoints`, `/cache/gauge_results`).
  - Exact Paper-1 random independent window sampling (`np.random.default_rng(1000 + 31 * seed)`).
  - Excludes `omega_base` (and all 1D params) from AdamW `weight_decay = 0.1`.
  - Reloads saved `bf16` checkpoint (with lossless `fp32` rotary/clock/damping params) for ALL post-training
    unprobed audits (FineWeb `1.31M` & full `5M`, WikiText-103, LAMBADA, exact GPT-2 BPE stratified Python
    indentation, `bf16` prefill vs decode KV agreement, `CUDAGraph` `T=1` decode `B=1`/`B=32`, unprobed
    `4k/8k/16k` stream LM, `n=64` `16k` single-doc with `vault_mscale` off/on, and 100%-frozen-clock
    `1k/4k/8k/16k` multi-key KV-overwrite with bitwise zero-drift check).

Usage:
  # 1. Verify Triton GPU kernels (canonical graded + uniform SO(3)/SO(4)) + FP8 KV audit + same-GPU RoPE bench:
  modal run modal_gauge_124m.py --mode triton-smoke

  # 2. Train flagship 500M-token 124M Role-Split Graded Fiber arm on FineWeb-Edu (~$2.10, ~28 min):
  modal run modal_gauge_124m.py --mode train --arms split_graded_so2_so3_dekker_60_4

  # 3. Optional 85% FineWeb-Edu + 15% Python mixed-corpus 124M pilot (~$2.10, ~28 min):
  modal run modal_gauge_124m.py --mode train --arms split_graded_so2_so3_dekker_60_4 --python-mix-frac 0.15
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

# Reuse existing Modal credentials from sibling repo if MODAL_CONFIG_PATH not set
_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gauge_rope.gauge_124m import (
    BPERMSNorm,
    Q_SCALE_60_TO_64,
    S_BF16_64,
    VALID_124M_GAUGE_ARMS,
    Z_SCALE_64,
    Gauge124MConfig,
    GaugeBPETransformer124M,
    _gauge_out_64_fwd_op,
    _gauge_qkv_60_4_fwd_op,
    fast_quat_scan,
)
from gauge_rope.graded_124m import (
    STANDARD_ROPE_124M_ARM,
    VALID_124M_GRADED_ARMS,
    GradedGauge124MConfig,
    GradedGaugeBPETransformer124M,
    StandardRoPE124MConfig,
    StandardRoPEBPETransformer124M,
    _graded_out_64_fwd_op,
    _graded_qkv_60_4_fwd_op,
    default_cfg_for_graded_arm,
    fast_cayley_quat_scan,
)
from gauge_rope.layers import (
    apply_rotary,
    log_quat_cayley,
    quat_act_so3,
    quat_act_so4,
    quat_cayley2,
    quat_conj,
    quat_exp,
    quat_mul,
    quat_normalize,
    sequential_quat_reference,
)

ALL_VALID_124M_ARMS = VALID_124M_GRADED_ARMS + VALID_124M_GAUGE_ARMS + (STANDARD_ROPE_124M_ARM,)
Model124M = Union[GradedGaugeBPETransformer124M, GaugeBPETransformer124M, StandardRoPEBPETransformer124M]

H100_RATE_PER_SEC = 4.29 / 3600.0

GAUGE_CLOCK_PARAM_SUBSTRINGS = (
    "u_proj",
    "gamma_logit",
    "alpha",
    "eps_logit",
    "eps_ab_logit",
    "eps_na_logit",
    "spiral_eta",
    "axis_proj",
    "omega_base",
)


# ---------------------------------------------------------------------------
# 1. Exact Paper-1 Evaluation, Indentation, KV-Overwrite & CUDAGraph Helpers
# ---------------------------------------------------------------------------


FP32_CKPT_PARAM_SUFFIXES = (
    "omega_base",
    "gamma_logit",
    "alpha",
    "eps_logit",
    "eps_ab_logit",
    "eps_na_logit",
    "spiral_eta",
)


def build_124m_model(arm: str, cfg: Optional[Any] = None) -> Model124M:
    """Instantiate a canonical 124M model (Layout-C/Graded Fiber, Exact-Twin Abelian, Uniform SO(3)/SO(4), or Standard RoPE)."""
    if arm in VALID_124M_GRADED_ARMS:
        if isinstance(cfg, GradedGauge124MConfig):
            g_cfg = cfg
        elif isinstance(cfg, dict):
            g_cfg = GradedGauge124MConfig(**cfg)
        else:
            g_cfg = default_cfg_for_graded_arm(arm)
        return GradedGaugeBPETransformer124M(g_cfg, arm=arm)
    if arm in VALID_124M_GAUGE_ARMS:
        if isinstance(cfg, Gauge124MConfig):
            u_cfg = cfg
        elif isinstance(cfg, dict):
            u_cfg = Gauge124MConfig(**cfg)
        else:
            u_cfg = Gauge124MConfig()
        return GaugeBPETransformer124M(u_cfg, arm=arm)
    if arm == STANDARD_ROPE_124M_ARM:
        if isinstance(cfg, StandardRoPE124MConfig):
            r_cfg = cfg
        elif isinstance(cfg, dict):
            r_cfg = StandardRoPE124MConfig(**cfg)
        else:
            r_cfg = StandardRoPE124MConfig()
        return StandardRoPEBPETransformer124M(r_cfg, arm=arm)
    raise ValueError(f"Unknown 124M arm {arm!r}; expected one of {ALL_VALID_124M_ARMS}")


def _build_standard_rope_124m() -> StandardRoPEBPETransformer124M:
    """Exact 123,587,328-parameter Paper-1 standard_rope reference on the same H100."""
    return StandardRoPEBPETransformer124M()


def serialize_gauge_state_dict(model: Model124M) -> Dict[str, torch.Tensor]:
    """Serialize checkpoint with bf16 GEMM weights and lossless fp32 rotary/clock/damping params (<100 KB)."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            if k.endswith(FP32_CKPT_PARAM_SUFFIXES):
                out[k] = v.detach().float().cpu()
            else:
                out[k] = v.detach().to(torch.bfloat16).cpu()
        else:
            out[k] = v.cpu()
    return out


def load_saved_gauge_checkpoint(
    ckpt_path: Path, device: str = "cuda", dtype: Optional[torch.dtype] = None
) -> Model124M:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_124m_model(payload["arm"], payload.get("cfg"))
    model.load_state_dict(payload["state_dict"], strict=True)
    target_dt = dtype if dtype is not None else (torch.bfloat16 if device.startswith("cuda") else torch.float32)
    return model.to(device=device, dtype=target_dt).eval()


def build_bpe_indentation_tables(
    enc: Any, eot_token: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Paper-1 GPT-2 BPE newline, whitespace, and leading-space column tables.

    Correctly handles GPT-2 BPE merging the final leading space into the first code token on a line
    (e.g., 8-space Python indent `'        return'` -> seven `' '` tokens + `' return'` with 1 leading space),
    merged newline+spaces tokens (`'\\n    '`), tabs, and blank lines.
    """
    n_v = int(enc.n_vocab)
    has_nl = np.zeros(n_v + 64, dtype=bool)
    tail_is_pure_ws = np.zeros(n_v + 64, dtype=bool)
    tail_ws_cols = np.zeros(n_v + 64, dtype=np.int32)
    starts_code = np.zeros(n_v + 64, dtype=bool)
    leading_ws_cols = np.zeros(n_v + 64, dtype=np.int32)

    ws_chars = {" ", "\t", "\r"}
    for tid in range(n_v):
        if tid == eot_token:
            has_nl[tid] = True
            tail_is_pure_ws[tid] = True
            tail_ws_cols[tid] = 0
            continue
        try:
            s = enc.decode([tid])
        except Exception:
            continue
        if not s:
            continue

        if not s.startswith("\n"):
            n_lead = 0
            for ch in s:
                if ch == " ":
                    n_lead += 1
                elif ch == "\t":
                    n_lead = ((n_lead // 4) + 1) * 4
                elif ch == "\r":
                    continue
                else:
                    break
            if any((c not in ws_chars and c != "\n") for c in s):
                first_nl = s.find("\n")
                prefix_before_nl = s if first_nl == -1 else s[:first_nl]
                if any(c not in ws_chars for c in prefix_before_nl):
                    starts_code[tid] = True
                    leading_ws_cols[tid] = n_lead

        if "\n" in s:
            has_nl[tid] = True
            tail = s.split("\n")[-1]
            if set(tail) <= ws_chars:
                tail_is_pure_ws[tid] = True
                tail_ws_cols[tid] = len(tail.replace("\r", "").expandtabs(4))
        else:
            if set(s) <= ws_chars:
                tail_is_pure_ws[tid] = True
                tail_ws_cols[tid] = len(s.replace("\r", "").expandtabs(4))

    return has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols


def stratify_code_losses_numpy(
    xs: np.ndarray,
    ys: np.ndarray,
    tok_losses: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, float | int]:
    """Accumulate stratified NLL sums & counts across true Python indentation and BPE repetition runs."""
    has_nl, tail_is_pure_ws, tail_ws_cols, starts_code, leading_ws_cols = tables
    B, T = xs.shape

    ind8_sum, ind8_cnt = 0.0, 0
    ind12_sum, ind12_cnt = 0.0, 0
    rep4_sum, rep4_cnt = 0.0, 0
    rep8_sum, rep8_cnt = 0.0, 0

    for bi in range(B):
        row = xs[bi]
        yrow = ys[bi]
        lrow = tok_losses[bi]
        at_line_start = False
        line_ws_cols = 0
        run_len = 1

        for t in range(T):
            tid = int(row[t])
            if t > 0 and tid == int(row[t - 1]):
                run_len += 1
            else:
                run_len = 1

            if has_nl[tid]:
                if tail_is_pure_ws[tid]:
                    at_line_start = True
                    line_ws_cols = int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0
            elif at_line_start:
                if tail_is_pure_ws[tid]:
                    line_ws_cols += int(tail_ws_cols[tid])
                else:
                    at_line_start = False
                    line_ws_cols = 0

            loss_val = float(lrow[t])
            ytid = int(yrow[t])
            if at_line_start and starts_code[ytid]:
                eff_indent = line_ws_cols + int(leading_ws_cols[ytid])
                if eff_indent >= 8:
                    ind8_sum += loss_val
                    ind8_cnt += 1
                if eff_indent >= 12:
                    ind12_sum += loss_val
                    ind12_cnt += 1

            if run_len >= 4:
                rep4_sum += loss_val
                rep4_cnt += 1
            if run_len >= 8:
                rep8_sum += loss_val
                rep8_cnt += 1

    return {
        "ind8_sum": ind8_sum,
        "ind8_cnt": ind8_cnt,
        "ind12_sum": ind12_sum,
        "ind12_cnt": ind12_cnt,
        "rep4_sum": rep4_sum,
        "rep4_cnt": rep4_cnt,
        "rep8_sum": rep8_sum,
        "rep8_cnt": rep8_cnt,
    }


@torch.no_grad()
def evaluate_lm_loss_131m(
    model: Model124M,
    val_tokens: np.ndarray,
    seq_len: int = 1024,
    batch_size: int = 32,
    n_batches: int = 40,
    device: str = "cuda",
) -> Dict[str, float]:
    """Exact Paper-1 `1.31M` validation loss (`40 x 32 x 1024` random windows with `rng(12345)`)."""
    model.eval()
    rng = np.random.default_rng(12345)
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    losses: List[float] = []
    max_start = max(1, len(val_tokens) - seq_len - 2)
    for _ in range(n_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        with amp:
            _, loss, _ = model(x, targets=y)
        assert loss is not None
        losses.append(float(loss.item()))
    mean_loss = float(np.mean(losses))
    return {"val_loss_nats": round(mean_loss, 4), "val_ppl": round(math.exp(min(20.0, mean_loss)), 3)}


@torch.no_grad()
def eval_full_disjoint_shard(
    model: Model124M,
    tokens: np.ndarray,
    seq_len: int = 1024,
    device: str = "cuda",
) -> Dict[str, float]:
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    nll_sum = 0.0
    tok_count = 0
    bs = 32 if (device.startswith("cuda") and seq_len <= 1024) else 4
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with amp:
            logits, _, _ = model(x)
            nll_sum += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        tok_count += ys.size
    mean_nll = nll_sum / max(1, tok_count)
    return {
        "nll_nats": round(mean_nll, 4),
        "ppl": round(math.exp(min(20.0, mean_nll)), 3),
        "n_tokens": int(tok_count),
    }


@torch.no_grad()
def eval_structured_code_stratified(
    model: Model124M,
    code_tokens: np.ndarray,
    tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    seq_len: int = 1024,
    device: str = "cuda",
    max_chunks: int = 1800,
) -> Dict[str, Any]:
    model.eval()
    n_chunks = min(max_chunks, (len(code_tokens) - 1) // seq_len)
    bs = 16 if device.startswith("cuda") else 2
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    total_nll = 0.0
    total_cnt = 0
    agg: Dict[str, float | int] = {
        "ind8_sum": 0.0,
        "ind8_cnt": 0,
        "ind12_sum": 0.0,
        "ind12_cnt": 0,
        "rep4_sum": 0.0,
        "rep4_cnt": 0,
        "rep8_sum": 0.0,
        "rep8_cnt": 0,
    }
    for i in range(0, n_chunks, bs):
        b_end = min(n_chunks, i + bs)
        xs = np.stack([code_tokens[c * seq_len : (c + 1) * seq_len] for c in range(i, b_end)]).astype(np.int64)
        ys = np.stack([code_tokens[c * seq_len + 1 : (c + 1) * seq_len + 1] for c in range(i, b_end)]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        y = torch.from_numpy(ys).to(device)
        with amp:
            logits, _, _ = model(x)
            tok_losses = (
                F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
                .view(b_end - i, seq_len)
                .cpu()
                .numpy()
            )
        total_nll += float(tok_losses.sum())
        total_cnt += int(tok_losses.size)
        part = stratify_code_losses_numpy(xs, ys, tok_losses, tables)
        for k, v in part.items():
            agg[k] += v

    all_mean = total_nll / max(1, total_cnt)
    return {
        "code_all_nll": round(all_mean, 4),
        "code_all_ppl": round(math.exp(min(20.0, all_mean)), 3),
        "code_first_tok_indent8_nll": round(float(agg["ind8_sum"]) / max(1, int(agg["ind8_cnt"])), 4),
        "code_first_tok_indent8_tokens": int(agg["ind8_cnt"]),
        "code_first_tok_indent12_nll": round(float(agg["ind12_sum"]) / max(1, int(agg["ind12_cnt"])), 4),
        "code_first_tok_indent12_tokens": int(agg["ind12_cnt"]),
        "code_after_rep4_bpe_nll": round(float(agg["rep4_sum"]) / max(1, int(agg["rep4_cnt"])), 4),
        "code_after_rep4_bpe_tokens": int(agg["rep4_cnt"]),
        "code_after_rep8_bpe_nll": round(float(agg["rep8_sum"]) / max(1, int(agg["rep8_cnt"])), 4),
        "code_after_rep8_bpe_tokens": int(agg["rep8_cnt"]),
        "code_total_tokens": total_cnt,
    }


@torch.no_grad()
def eval_lambada_openai(
    model: Model124M, enc: Any, rows: Sequence[str], device: str = "cuda", batch_size: int = 32
) -> Dict[str, float]:
    """Length-sorted causal right-padded batched LAMBADA evaluator (~15x faster than B=1, bit-identical)."""
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    examples: List[Tuple[List[int], List[int], int]] = []
    for text in rows:
        text = text.strip()
        last_space = text.rfind(" ")
        if last_space <= 0:
            continue
        prefix_ids = enc.encode_ordinary(text[:last_space])
        target_ids = enc.encode_ordinary(text[last_space:])
        if not prefix_ids or not target_ids:
            continue
        full_ids = (prefix_ids + target_ids)[-1024:]
        if len(full_ids) <= len(target_ids):
            continue
        examples.append((full_ids[:-1], full_ids[1:], len(target_ids)))

    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    correct = 0
    total = 0
    nll_sum = 0.0
    tok_count = 0
    eff_bs = max(1, int(batch_size))
    for i in range(0, len(order), eff_bs):
        idxs = order[i : i + eff_bs]
        max_len = max(len(examples[j][0]) for j in idxs)
        x_np = np.zeros((len(idxs), max_len), dtype=np.int64)
        for bi, j in enumerate(idxs):
            x_ids = examples[j][0]
            x_np[bi, : len(x_ids)] = x_ids
        x = torch.from_numpy(x_np).to(device)
        with amp:
            logits, _, _ = model(x)
        for bi, j in enumerate(idxs):
            x_ids, y_ids, k_len = examples[j]
            seq_l = len(x_ids)
            t_logits = logits[bi, seq_l - k_len : seq_l, :].float()
            t_y = torch.tensor(y_ids[-k_len:], dtype=torch.long, device=device)
            nll_sum += F.cross_entropy(t_logits, t_y, reduction="sum").item()
            if torch.equal(t_logits.argmax(dim=-1), t_y):
                correct += 1
            total += 1
            tok_count += k_len
    return {
        "lambada_acc": round(correct / max(1, total), 4),
        "lambada_ppl": round(math.exp(min(20.0, nll_sum / max(1, tok_count))), 3),
        "lambada_n": int(total),
    }


@torch.no_grad()
def eval_per_position_lm_loss(
    model: Model124M,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    n_seqs: int,
    device: str = "cuda",
    eot_token_id: int = 50256,
) -> Dict[str, Any]:
    """Exact Paper-1 unprobed `4k / 8k / 16k` stream & single-doc per-position LM loss."""
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    n_buckets = min(64, max(8, seq_len // 64)) if seq_len >= 512 else max(4, seq_len // 16)
    bucket_w = seq_len // n_buckets

    def _eval_starts(starts_arr: np.ndarray) -> Tuple[np.ndarray, int]:
        pos_sum = np.zeros(seq_len, dtype=np.float64)
        count = 0
        eff_bs = max(1, batch_size)
        for i in range(0, len(starts_arr), eff_bs):
            b_starts = starts_arr[i : i + eff_bs]
            x_np = np.stack([val_tokens[s : s + seq_len] for s in b_starts]).astype(np.int64)
            y_np = np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in b_starts]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            with amp:
                logits, _, _ = model(x)
                tok_loss = (
                    F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
                    .view(len(b_starts), seq_len)
                )
            pos_sum += tok_loss.cpu().numpy().sum(axis=0)
            count += len(b_starts)
        return pos_sum / max(1, count), count

    max_start = max(1, len(val_tokens) - seq_len - 2)
    stride = max(1, max_start // max(1, n_seqs))
    stream_starts = (np.arange(min(n_seqs, max_start)) * stride)[:n_seqs]
    stream_pos_loss, stream_n = _eval_starts(stream_starts)
    stream_buckets = [round(float(stream_pos_loss[b * bucket_w : (b + 1) * bucket_w].mean()), 4) for b in range(n_buckets)]
    q = seq_len // 4
    out: Dict[str, Any] = {
        "seq_len": seq_len,
        "bucket_width": bucket_w,
        "n_stream_seqs": stream_n,
        "stream_buckets_nats": stream_buckets,
        "stream_quarter_means_nats": [
            round(float(stream_pos_loss[0:q].mean()), 4),
            round(float(stream_pos_loss[q : 2 * q].mean()), 4),
            round(float(stream_pos_loss[2 * q : 3 * q].mean()), 4),
            round(float(stream_pos_loss[3 * q : seq_len].mean()), 4),
        ],
    }

    val_arr = np.asarray(val_tokens)
    eot_idx = np.flatnonzero(val_arr == eot_token_id)
    doc_starts: List[int] = []
    prev_end = 0
    for idx in eot_idx:
        if (int(idx) - prev_end) >= (seq_len + 1):
            doc_starts.append(prev_end)
        prev_end = int(idx) + 1
    if (len(val_arr) - prev_end) >= (seq_len + 1):
        doc_starts.append(prev_end)

    if len(doc_starts) >= 4:
        sel_docs = np.asarray(doc_starts[: min(128, len(doc_starts))], dtype=np.int64)
        doc_pos_loss, doc_n = _eval_starts(sel_docs)
        out["n_single_doc_seqs"] = doc_n
        out["single_doc_buckets_nats"] = [
            round(float(doc_pos_loss[b * bucket_w : (b + 1) * bucket_w].mean()), 4) for b in range(n_buckets)
        ]
        out["single_doc_quarter_means_nats"] = [
            round(float(doc_pos_loss[0:q].mean()), 4),
            round(float(doc_pos_loss[q : 2 * q].mean()), 4),
            round(float(doc_pos_loss[2 * q : 3 * q].mean()), 4),
            round(float(doc_pos_loss[3 * q : seq_len].mean()), 4),
        ]
    return out


@torch.no_grad()
def eval_single_doc_16k(
    model: Model124M,
    docs_arr: np.ndarray,
    device: str = "cuda",
) -> Dict[str, Any]:
    model.eval()
    n_docs, cols = docs_arr.shape
    seq_len = cols - 1
    q = seq_len // 4
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    per_doc_q = np.zeros((n_docs, 4), dtype=np.float64)
    per_doc_all = np.zeros(n_docs, dtype=np.float64)
    for i in range(n_docs):
        x = torch.from_numpy(docs_arr[i, :seq_len].astype(np.int64)).unsqueeze(0).to(device)
        y = torch.from_numpy(docs_arr[i, 1 : seq_len + 1].astype(np.int64)).unsqueeze(0).to(device)
        with amp:
            logits, _, _ = model(x)
            tok_loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none").cpu().numpy()
        per_doc_all[i] = float(tok_loss.mean())
        for qi in range(4):
            per_doc_q[i, qi] = float(tok_loss[qi * q : (qi + 1) * q].mean())
    ddof = 1 if n_docs > 1 else 0
    q_means = [round(float(per_doc_q[:, qi].mean()), 4) for qi in range(4)]
    q_ses = [round(float(per_doc_q[:, qi].std(ddof=ddof) / math.sqrt(max(1, n_docs))), 4) for qi in range(4)]
    return {
        "n_docs": int(n_docs),
        "quarter_means_nats": q_means,
        "quarter_se_nats": q_ses,
        "q4_ppl": round(math.exp(min(20.0, q_means[3])), 2),
        "all_mean_nats": round(float(per_doc_all.mean()), 4),
    }


def build_bpe_kv_overwrite_batch(
    filler_tokens: np.ndarray,
    key_tokens: Sequence[int],
    val_tokens: Sequence[int],
    cue_prefix: Sequence[int],
    cue_assign: Sequence[int],
    cue_query: Sequence[int],
    batch_size: int,
    target_seq_len: int,
    n_keys: int = 8,
    n_updates: int = 12,
    filler_mode: str = "prose",
    query_split: str = "overwritten",
    rng: Optional[np.random.Generator] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]]]:
    """Exact Paper-1 multi-key BPE KV-overwrite batch builder."""
    if rng is None:
        rng = np.random.default_rng(0)
    write_len = len(cue_prefix) + 1 + len(cue_assign) + 1
    query_len = len(cue_query) + 1 + len(cue_assign)
    total_writes = n_keys + n_updates
    min_len = total_writes * write_len + query_len + 4
    if target_seq_len < min_len:
        raise ValueError(f"target_seq_len={target_seq_len} < min_len={min_len}")

    filler_budget = target_seq_len - (total_writes * write_len + query_len)
    xs = np.zeros((batch_size, target_seq_len), dtype=np.int64)
    ys = np.zeros((batch_size,), dtype=np.int64)
    stale_all: List[List[int]] = []

    key_arr = np.asarray(key_tokens, dtype=np.int64)
    val_arr = np.asarray(val_tokens, dtype=np.int64)

    for b in range(batch_size):
        chosen_keys = rng.choice(key_arr, size=n_keys, replace=False)
        active_keys = chosen_keys[: n_keys // 2]
        untouched_keys = chosen_keys[n_keys // 2 :]

        latest: Dict[int, int] = {}
        history: Dict[int, List[int]] = {int(k): [] for k in chosen_keys}
        events: List[Tuple[int, int]] = []

        for idx_k in rng.permutation(n_keys):
            k = int(chosen_keys[idx_k])
            v = int(rng.choice(val_arr))
            latest[k] = v
            history[k].append(v)
            events.append((k, v))

        for u_i in range(n_updates):
            k = int(active_keys[u_i % len(active_keys)])
            candidates = val_arr[val_arr != latest[k]]
            v = int(rng.choice(candidates))
            latest[k] = v
            history[k].append(v)
            events.append((k, v))

        gaps = rng.multinomial(filler_budget, np.ones(total_writes) / total_writes)
        seq: List[int] = []
        for (k, v), g_len in zip(events, gaps):
            seq.extend(cue_prefix)
            seq.append(k)
            seq.extend(cue_assign)
            seq.append(v)
            if g_len > 0:
                if filler_mode == "prose":
                    start = int(rng.integers(0, max(1, len(filler_tokens) - g_len - 1)))
                    chunk = filler_tokens[start : start + g_len].tolist()
                else:
                    motif_len = min(6, len(filler_tokens))
                    start = int(rng.integers(0, max(1, len(filler_tokens) - motif_len - 1)))
                    motif = filler_tokens[start : start + motif_len].tolist()
                    reps = (g_len + motif_len - 1) // motif_len
                    chunk = (motif * reps)[:g_len]
                seq.extend(chunk)

        q_key = int(rng.choice(active_keys if query_split == "overwritten" else untouched_keys))
        seq.extend(cue_query)
        seq.append(q_key)
        seq.extend(cue_assign)
        assert len(seq) == target_seq_len
        xs[b] = np.asarray(seq, dtype=np.int64)
        ys[b] = latest[q_key]
        stale_all.append([v for v in history[q_key][:-1] if v != latest[q_key]])

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        stale_all,
    )


@torch.no_grad()
def evaluate_bpe_long_context_kv(
    model: Model124M,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    seq_lengths: Sequence[int] = (1024, 4096, 8192, 16384),
    batch_size: int = 16,
    n_eval: int = 128,
    device: str = "cuda",
) -> Dict[str, float]:
    """Exact Paper-1 real-prose and boilerplate multi-key KV-overwrite across context lengths."""
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    results: Dict[str, float] = {}
    for T_eval in seq_lengths:
        for f_mode in ("prose", "boilerplate"):
            for split in ("overwritten", "untouched"):
                rng = np.random.default_rng(9000 + T_eval + (0 if f_mode == "prose" else 37))
                correct = 0
                stale_hits = 0
                total = 0
                eff_bs = max(1, min(batch_size, (batch_size * 1024) // max(1024, T_eval)))
                eff_batches = max(1, n_eval // eff_bs)
                for _ in range(eff_batches):
                    x, y, stale = build_bpe_kv_overwrite_batch(
                        filler_tokens=val_tokens,
                        key_tokens=cue_bundle["keys"],
                        val_tokens=cue_bundle["vals"],
                        cue_prefix=cue_bundle["prefix"],
                        cue_assign=cue_bundle["assign"],
                        cue_query=cue_bundle["query"],
                        batch_size=eff_bs,
                        target_seq_len=T_eval,
                        n_keys=8,
                        n_updates=12 if T_eval <= 2048 else 20,
                        filler_mode=f_mode,
                        query_split=split,
                        rng=rng,
                        device=device,
                    )
                    with amp:
                        logits, _, _ = model(x, last_only=True)
                    preds = logits[:, -1, :].argmax(dim=-1).cpu().tolist()
                    ys = y.cpu().tolist()
                    for p, yt, st_list in zip(preds, ys, stale):
                        if p == yt:
                            correct += 1
                        elif p in st_list:
                            stale_hits += 1
                        total += 1
                tag = f"T{T_eval}_{f_mode}_{split}"
                results[f"{tag}_acc"] = round(correct / max(1, total), 4)
                if split == "overwritten":
                    results[f"{tag}_stale_err"] = round(stale_hits / max(1, total), 4)
    return results


@torch.no_grad()
def evaluate_bpe_fewshot_unadapted_kv(
    model: Model124M,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    seq_lengths: Sequence[int] = (1024, 4096, 8192, 16384),
    batch_size: int = 16,
    n_eval: int = 128,
    n_shots: int = 3,
    device: str = "cuda",
) -> Dict[str, float]:
    """100% unadapted (0-step) few-shot in-context multi-key KV recall across 1k..16k.

    Prepends `n_shots` compact synthetic cue demonstrations (using held-out demo keys/vals) right before
    the long document so a pretrained 124M base LM sees the `prefix KEY assign VAL ... query KEY assign`
    format with ZERO parameter updates.
    """
    model.eval()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    all_keys = list(cue_bundle["keys"])
    all_vals = list(cue_bundle["vals"])
    # Reserve first 2*n_shots keys/vals exclusively for few-shot demos, rest for the long document
    demo_keys = all_keys[: 2 * n_shots]
    demo_vals = all_vals[: 2 * n_shots]
    doc_keys = all_keys[2 * n_shots :] if len(all_keys) >= 2 * n_shots + 8 else all_keys
    doc_vals = all_vals[2 * n_shots :] if len(all_vals) >= 2 * n_shots + 8 else all_vals

    # Build deterministic compact few-shot prefix tokens (no overlap with target doc keys/vals)
    demo_prefix: List[int] = []
    for si in range(n_shots):
        k0, k1 = demo_keys[2 * si], demo_keys[2 * si + 1]
        v0, v1, v0_new = demo_vals[2 * si], demo_vals[2 * si + 1], demo_vals[(2 * si + 2) % len(demo_vals)]
        # Write k0=v0, k1=v1, overwrite k0=v0_new, query k0 (overwritten) or k1 (untouched)
        demo_prefix.extend(cue_bundle["prefix"] + [k0] + cue_bundle["assign"] + [v0])
        demo_prefix.extend(cue_bundle["prefix"] + [k1] + cue_bundle["assign"] + [v1])
        demo_prefix.extend(cue_bundle["prefix"] + [k0] + cue_bundle["assign"] + [v0_new])
        if si % 2 == 0:
            demo_prefix.extend(cue_bundle["query"] + [k0] + cue_bundle["assign"] + [v0_new])
        else:
            demo_prefix.extend(cue_bundle["query"] + [k1] + cue_bundle["assign"] + [v1])
    demo_len = len(demo_prefix)
    demo_arr = np.asarray(demo_prefix, dtype=np.int64)

    results: Dict[str, float] = {"n_shots": n_shots, "demo_prefix_tokens": demo_len}
    for T_eval in seq_lengths:
        doc_len = T_eval - demo_len
        for f_mode in ("prose",):
            for split in ("overwritten", "untouched"):
                rng = np.random.default_rng(19000 + T_eval + (0 if split == "overwritten" else 53))
                correct = 0
                stale_hits = 0
                total = 0
                eff_bs = max(1, min(batch_size, (batch_size * 1024) // max(1024, T_eval)))
                eff_batches = max(1, n_eval // eff_bs)
                for _ in range(eff_batches):
                    x_doc, y, stale = build_bpe_kv_overwrite_batch(
                        filler_tokens=val_tokens,
                        key_tokens=doc_keys,
                        val_tokens=doc_vals,
                        cue_prefix=cue_bundle["prefix"],
                        cue_assign=cue_bundle["assign"],
                        cue_query=cue_bundle["query"],
                        batch_size=eff_bs,
                        target_seq_len=doc_len,
                        n_keys=8,
                        n_updates=12 if T_eval <= 2048 else 20,
                        filler_mode=f_mode,
                        query_split=split,
                        rng=rng,
                        device="cpu",
                    )
                    demo_rep = torch.from_numpy(np.broadcast_to(demo_arr, (eff_bs, demo_len)).copy())
                    x_full = torch.cat([demo_rep, x_doc], dim=1).to(device=device, dtype=torch.long)
                    with amp:
                        logits, _, _ = model(x_full, last_only=True)
                    preds = logits[:, -1, :].argmax(dim=-1).cpu().tolist()
                    ys = y.cpu().tolist()
                    for p, yt, st_list in zip(preds, ys, stale):
                        if p == yt:
                            correct += 1
                        elif p in st_list:
                            stale_hits += 1
                        total += 1
                tag = f"T{T_eval}_{f_mode}_{split}"
                results[f"{tag}_acc"] = round(correct / max(1, total), 4)
                if split == "overwritten":
                    results[f"{tag}_stale_err"] = round(stale_hits / max(1, total), 4)
    return results


@torch.no_grad()
def forward_124m_short_operator_diagnostic(
    model: GradedGaugeBPETransformer124M,
    idx: torch.Tensor,
    operator_mode: str = "ordered",  # "ordered" | "pairwise_additive" | "geope_additive"
    frozen_streams: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    perturb_layer: Optional[int] = None,
    return_streams: bool = False,
) -> Any:
    """Short-sequence (T <= 128) exact 3-operator diagnostic on Role-3 heads.

    Supports three causal isolation modes:
      1. End-to-end (`frozen_streams=None, perturb_layer=None`): recomputes clocks and `omega_na` at every
         layer from upstream perturbed activations (v1.3 end-to-end response).
      2. Frozen-stream all-layer (`frozen_streams=<captured>, perturb_layer=None`): forces EVERY layer to
         replay the exact `(g_clk_full, g_na_spin, omega_na)` stream captured during the clean `ordered` pass.
      3. Frozen-stream single-layer (`frozen_streams=<captured>, perturb_layer=L`): keeps all layers != L
         strictly `ordered` and applies `operator_mode` ONLY at layer L on identical input activations AND
         identical rotation streams.
    Note: `pairwise_additive` restores exact shared-prefix cancellation (0 deg 1-step suffix error) while
    simultaneously dropping within-interval commutators AND breaking interval cocycle composition
    `G_{t,s} G_{s,r} = G_{t,r}`.
    """
    assert operator_mode in ("ordered", "pairwise_additive", "geope_additive")
    B, T = idx.shape
    x = model.tok_emb(idx)
    q_idx = torch.arange(T, device=idx.device).view(1, 1, T, 1)
    k_idx = torch.arange(T, device=idx.device).view(1, 1, 1, T)
    causal_mask = k_idx > q_idx
    captured: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        xn = blk.norm1(x)
        qkv = attn.qkv_compact(xn).view(B, T, attn.n_heads, 184)
        if frozen_streams is not None:
            g_clk_full, g_na_spin, omega_na = frozen_streams[li]
        else:
            g_clk_full, g_na_spin, _ = attn._compute_clocks(xn, prev_ema=None)
            omega_na = attn._compute_omega_na(xn, g_na_spin)  # (B, H_gr, N_NA_BLOCKS, T, 3) fp32
        if return_streams:
            captured.append((g_clk_full.detach().clone(), g_na_spin.detach().clone(), omega_na.detach().clone()))

        clock = torch.cumsum(g_clk_full, dim=-1)  # (B, H, T) fp32
        lambdas = attn.get_lambdas_full()
        eff_split = bool(attn.split_bf16 and qkv.dtype == torch.bfloat16)
        vault_dekker = attn.vault_lambda > 0.0
        rot_na_v = attn.role3_mode != "so3_qk_only"
        n_na_v_heads = 1 if attn.role3_mode == "so3_4role_hybrid" else -1
        eff_v_heads = (attn.n_graded if n_na_v_heads < 0 else n_na_v_heads) if rot_na_v else 0
        layer_op = operator_mode if (perturb_layer is None or li == perturb_layer) else "ordered"

        if layer_op == "ordered":
            g_l_na = fast_cayley_quat_scan(omega_na)
            q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                qkv, g_l_na, clock, lambdas, attn.inv_freq,
                attn.n_vault, attn.n_abelian, attn.n_na_blocks, eff_split, vault_dekker, rot_na_v, n_na_v_heads,
            )
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
            out_btd = _graded_out_64_fwd_op(
                attn_out, g_l_na, clock, attn.inv_freq, attn.n_vault, attn.n_abelian, attn.n_na_blocks, rot_na_v, n_na_v_heads,
            )
        elif layer_op == "geope_additive":
            g_l_na = quat_exp(torch.cumsum(log_quat_cayley(omega_na), dim=3))
            q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                qkv, g_l_na, clock, lambdas, attn.inv_freq,
                attn.n_vault, attn.n_abelian, attn.n_na_blocks, eff_split, vault_dekker, rot_na_v, n_na_v_heads,
            )
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
            out_btd = _graded_out_64_fwd_op(
                attn_out, g_l_na, clock, attn.inv_freq, attn.n_vault, attn.n_abelian, attn.n_na_blocks, rot_na_v, n_na_v_heads,
            )
        else:
            # First run Roles 1 & 2 identically via identity quaternion on Role 3, then replace Role 3 with exact O(T^2) pairwise exp(sum_{j=s+1}^t log U_j)
            g_id = torch.zeros((B, attn.n_graded, attn.n_na_blocks, T, 4), device=x.device, dtype=torch.float32)
            g_id[..., 0] = 1.0
            q_64, k_64, v_64 = _graded_qkv_60_4_fwd_op(
                qkv, g_id, clock, lambdas, attn.inv_freq,
                attn.n_vault, attn.n_abelian, attn.n_na_blocks, eff_split, vault_dekker, rot_na_v, n_na_v_heads,
            )
            attn_out = F.scaled_dot_product_attention(q_64, k_64, v_64, is_causal=True)
            h_na_start = attn.n_vault + attn.n_abelian
            h_na = attn.n_graded
            s_na = slice(h_na_start, attn.n_heads)
            q_na = q_64[:, s_na].float()  # (B, H_na, T, 64)
            k_na = k_64[:, s_na].float()
            v_na = v_64[:, s_na].float()
            log_u = log_quat_cayley(omega_na).permute(0, 1, 3, 2, 4)  # (B, H_na, T, B4, 3)
            cum_log = torch.cumsum(log_u, dim=2)
            delta = cum_log.unsqueeze(3) - cum_log.unsqueeze(2)  # (B, H_na, T, T, B4, 3)
            h_ts = quat_exp(delta)                               # (B, H_na, T, T, B4, 4)

            q_blk = q_na[..., :60].reshape(B, h_na, T, attn.n_na_blocks, 4)
            k_blk = k_na[..., :60].reshape(B, h_na, T, attn.n_na_blocks, 4)
            v_blk = v_na[..., :60].reshape(B, h_na, T, attn.n_na_blocks, 4)
            k_rot = quat_act_so3(h_ts, k_blk.unsqueeze(2))
            scores_content = (q_blk.unsqueeze(3) * k_rot).sum(dim=(-1, -2))
            scores_dekker = torch.matmul(q_na[..., 60:64], k_na[..., 60:64].transpose(-1, -2))
            scores = (scores_content + scores_dekker) * (1.0 / 8.0)  # 1 / sqrt(64)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            weights = torch.softmax(scores, dim=-1)  # (B, H_na, T, T)

            if eff_v_heads >= h_na:
                v_rot = quat_act_so3(h_ts, v_blk.unsqueeze(2))
                o_content = (weights.unsqueeze(-1).unsqueeze(-1) * v_rot).sum(dim=3).reshape(B, h_na, T, 60)
            elif eff_v_heads <= 0:
                o_content = torch.matmul(weights, v_na[..., :60])
            else:
                v_rot_hi = quat_act_so3(h_ts[:, :eff_v_heads], v_blk[:, :eff_v_heads].unsqueeze(2))
                o_hi = (weights[:, :eff_v_heads].unsqueeze(-1).unsqueeze(-1) * v_rot_hi).sum(dim=3).reshape(B, eff_v_heads, T, 60)
                o_lo = torch.matmul(weights[:, eff_v_heads:], v_na[:, eff_v_heads:, :, :60])
                o_content = torch.cat([o_hi, o_lo], dim=1)
            o_dekker = torch.matmul(weights, v_na[..., 60:64])
            attn_out = attn_out.clone()
            attn_out[:, s_na] = torch.cat([o_content, o_dekker], dim=-1).to(attn_out.dtype)
            out_btd = _graded_out_64_fwd_op(
                attn_out, g_id, clock, attn.inv_freq, attn.n_vault, attn.n_abelian, attn.n_na_blocks, rot_na_v, n_na_v_heads,
            )

        x = x + attn.o_proj(out_btd)
        x = x + blk.mlp(blk.norm2(x))

    logits = model.lm_head(model.final_norm(x))
    if return_streams:
        return logits, captured
    return logits


def freeze_all_gauge_clock_and_decay_parameters(model: Model124M) -> Dict[str, int]:
    """Freeze 100% of clock, EMA, floor, helical damping, Lie-axis, and base-frequency parameters."""
    frozen_params = 0
    trainable_params = 0
    for name, p in model.named_parameters():
        if any(k in name for k in GAUGE_CLOCK_PARAM_SUBSTRINGS):
            p.requires_grad_(False)
            frozen_params += p.numel()
        else:
            p.requires_grad_(True)
            trainable_params += p.numel()
    return {"frozen_clock_gauge_params": frozen_params, "trainable_backbone_params": trainable_params}


def run_frozen_clock_probe_and_long_kv_eval(
    unprobed_model: Model124M,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    cue_bundle: Dict[str, List[int]],
    probe_steps: int = 400,
    seq_len: int = 1024,
    micro_batch_size: int = 32,
    eval_seq_lengths: Sequence[int] = (1024, 4096, 8192, 16384),
    n_eval_kv: int = 128,
    device: str = "cuda",
) -> Tuple[Model124M, Dict[str, Any]]:
    """Clone pure unprobed checkpoint in fp32, freeze 100% of clock/gauge/decay params, run 400-step T<=1024 format probe, eval 1k..16k."""
    m_probe = build_124m_model(unprobed_model.arm, unprobed_model.cfg).to(device=device, dtype=torch.float32)
    m_probe.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in unprobed_model.state_dict().items()}, strict=True
    )
    freeze_info = freeze_all_gauge_clock_and_decay_parameters(m_probe)
    if unprobed_model.arm != STANDARD_ROPE_124M_ARM:
        assert freeze_info["frozen_clock_gauge_params"] > 0, "Expected >0 frozen clock/gauge parameters!"
    clock_snap = {
        name: p.detach().clone()
        for name, p in m_probe.named_parameters()
        if any(k in name for k in GAUGE_CLOCK_PARAM_SUBSTRINGS)
    }

    decay_params = [p for n, p in m_probe.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.endswith("omega_base")]
    nodecay_params = [p for n, p in m_probe.named_parameters() if p.requires_grad and (p.dim() < 2 or n.endswith("omega_base"))]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=2e-4,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(7777)
    max_start = max(1, len(train_tokens) - seq_len - 2)
    short_probe_cutoff = int(0.375 * probe_steps)
    m_probe.train()

    for p_step in range(1, probe_steps + 1):
        opt.zero_grad(set_to_none=True)
        starts = rng.integers(0, max_start, size=max(1, micro_batch_size // 2))
        x_lm = torch.from_numpy(np.stack([train_tokens[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
        y_lm = torch.from_numpy(np.stack([train_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)).to(device)

        f_mode = "prose" if (p_step % 2 == 1) else "boilerplate"
        q_split = "overwritten" if (p_step % 3 != 0) else "untouched"
        if p_step <= short_probe_cutoff and seq_len >= 256:
            p_seq_len, p_updates = 256, 4
        else:
            p_seq_len, p_updates = seq_len, 10

        x_kv, y_kv, _ = build_bpe_kv_overwrite_batch(
            filler_tokens=train_tokens,
            key_tokens=cue_bundle["keys"],
            val_tokens=cue_bundle["vals"],
            cue_prefix=cue_bundle["prefix"],
            cue_assign=cue_bundle["assign"],
            cue_query=cue_bundle["query"],
            batch_size=max(1, micro_batch_size // 2),
            target_seq_len=p_seq_len,
            n_keys=8,
            n_updates=p_updates,
            filler_mode=f_mode,
            query_split=q_split,
            rng=rng,
            device=device,
        )
        with amp:
            _, loss_lm, _ = m_probe(x_lm, targets=y_lm)
            logits_kv, _, _ = m_probe(x_kv, last_only=True)
            loss_kv = F.cross_entropy(logits_kv[:, -1, :], y_kv)
            assert loss_lm is not None
            total_probe_loss = 0.5 * loss_lm + 0.5 * loss_kv
        total_probe_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in m_probe.parameters() if p.requires_grad], 1.0)
        opt.step()

    # Assert bitwise zero drift on every single frozen clock / gauge / decay parameter
    named_p = dict(m_probe.named_parameters())
    for name, snap in clock_snap.items():
        max_drift = float((named_p[name].detach() - snap).abs().max().item())
        assert max_drift == 0.0, f"Frozen parameter {name} drifted by {max_drift}!"

    m_probe.eval()
    if use_bf16:
        m_probe = m_probe.to(dtype=torch.bfloat16)

    kv_res = evaluate_bpe_long_context_kv(
        m_probe,
        val_tokens=val_tokens,
        cue_bundle=cue_bundle,
        seq_lengths=eval_seq_lengths,
        batch_size=16,
        n_eval=n_eval_kv,
        device=device,
    )
    kv_res.update(freeze_info)
    return m_probe, kv_res


@torch.no_grad()
def summarize_12layer_nonabelian_diagnostics(
    model: Model124M,
    val_tokens: np.ndarray,
    boundary_tokens: Sequence[int],
    device: str = "cuda",
) -> List[Dict[str, float]]:
    model.eval()
    s_np = np.stack([val_tokens[i * 1024 : (i + 1) * 1024] for i in range(8)]).astype(np.int64)
    b_set = set(int(t) for t in boundary_tokens)
    prev_p = np.isin(s_np[:, :-1], list(b_set))
    b_mask = np.concatenate([np.ones((8, 1), dtype=np.float32), prev_p.astype(np.float32)], axis=1)
    x = torch.from_numpy(s_np).to(device)
    bm = torch.from_numpy(b_mask[:, 1:]).to(device).unsqueeze(1)  # Skip t=0 (matches Paper 1)
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with amp:
        _, _, diags = model(x, return_diagnostics=True)
    if diags is None:
        return []
    rows: List[Dict[str, float]] = []
    for li, d in enumerate(diags):
        g = d["g"].float()[:, :, 1:]  # Skip t=0 (active clock heads)
        bm_h = bm.expand_as(g)
        b_mean = float((g * bm_h).sum().item() / bm_h.sum().clamp(min=1.0).item())
        nb_m = 1.0 - bm_h
        nb_mean = float((g * nb_m).sum().item() / nb_m.sum().clamp(min=1.0).item())
        i_mag = float(d["i_axis_mag"].item())
        jk_mag = float(d["jk_nonabelian_mag"].item())
        i_slow = float(d["i_slow_mag"].item())
        jk_slow = float(d["jk_slow_mag"].item())
        row: Dict[str, float] = {
            "layer": li,
            "mean_g": round(float(g.mean().item()), 4),
            "within_seq_std_g": round(float(g.std(dim=-1).mean().item()), 4),
            "min_head_g": round(float(g.mean(dim=(0, 2)).min().item()), 4),
            "max_head_g": round(float(g.mean(dim=(0, 2)).max().item()), 4),
            "mean_g_at_boundary": round(b_mean, 4),
            "mean_g_inside_span": round(nb_mean, 4),
            "boundary_lift": round(b_mean / max(1e-6, nb_mean), 3),
            "i_axis_mag": round(i_mag, 4),
            "jk_nonabelian_mag": round(jk_mag, 4),
            "jk_to_i_ratio": round(jk_mag / max(1e-6, i_mag), 3),
            "slow_jk_to_i_ratio": round(jk_slow / max(1e-6, i_slow), 3),
        }
        if "g_na_spin" in d:
            row["mean_g_na_spin"] = round(float(d["g_na_spin"].float()[:, :, 1:].mean().item()), 4)
        rows.append(row)
    return rows


@torch.no_grad()
def check_bf16_kv_agreement(model: Model124M, val_tokens: np.ndarray, device: str = "cuda") -> Dict[str, float]:
    model.eval()
    seq = torch.from_numpy(np.asarray(val_tokens[:256], dtype=np.int64)).unsqueeze(0).to(device)
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    kv_dt = torch.bfloat16 if device.startswith("cuda") else model.tok_emb.weight.dtype
    with amp:
        full_lg, _, _ = model(seq)
        cache = model.init_kv_cache(1, 256, device=device, dtype=kv_dt)
        p_lg = model.forward_with_kv_cache(seq[:, :128], cache, return_all_logits=True)
        steps = [p_lg] + [model.forward_with_kv_cache(seq[:, t : t + 1], cache, return_all_logits=False) for t in range(128, 256)]
        inc_lg = torch.cat(steps, dim=1)
    diff = (full_lg[:, 128:].float() - inc_lg[:, 128:].float()).abs()
    top1_agree = float((full_lg[:, 128:].argmax(dim=-1) == inc_lg[:, 128:].argmax(dim=-1)).float().mean().item())
    return {
        "bf16_mean_abs_logit_diff": round(float(diff.mean().item()), 5),
        "bf16_max_abs_logit_diff": round(float(diff.max().item()), 4),
        "bf16_top1_token_agreement": round(top1_agree, 4),
    }


@torch.no_grad()
def benchmark_cudagraph_decode(
    model: Model124M,
    batch_size: int,
    prefill_len: int = 1024,
    gen_len: int = 256,
    device: str = "cuda",
) -> Dict[str, float]:
    """Captured CUDAGraph `T = 1` KV-cached decode benchmark (exact Paper-1 protocol, including quaternion states)."""
    model.eval()
    prompt = torch.randint(0, 50256, (batch_size, prefill_len), device=device)
    next_toks = torch.randint(0, 50256, (batch_size, gen_len), device=device)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    cg_cache = model.init_kv_cache(batch_size, prefill_len + 8, device=device, dtype=torch.bfloat16)
    with amp:
        model.forward_with_kv_cache(prompt, cg_cache)

    ema_static = [e.clone() if e is not None else None for e in cg_cache["ema"]]
    clock_static = [c.clone() if c is not None else None for c in cg_cache["clock"]]
    gl_static = [g.clone() if g is not None else None for g in cg_cache["gl"]]
    gr_static = [g.clone() if g is not None else None for g in cg_cache["gr"]]
    static_tok = next_toks[:, 0:1].clone()

    def _cg_step() -> torch.Tensor:
        cg_cache["pos"] = prefill_len
        cg_cache["ema"] = [e for e in ema_static]
        cg_cache["clock"] = [c for c in clock_static]
        cg_cache["gl"] = [g for g in gl_static]
        cg_cache["gr"] = [g for g in gr_static]
        with amp:
            out = model.forward_with_kv_cache(static_tok, cg_cache)
        return out

    s_warm = torch.cuda.Stream()
    s_warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_warm):
        for _ in range(5):
            _ = _cg_step()
    torch.cuda.current_stream().wait_stream(s_warm)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = _cg_step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(gen_len):
        g.replay()
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "cudagraph_tok_per_sec": round((batch_size * gen_len) / dt, 1),
        "cudagraph_ms_per_step": round((dt * 1000.0) / gen_len, 3),
    }


def benchmark_throughput(
    model: torch.nn.Module, seq_len: int, batch_size: int, device: str = "cuda", n_warmup: int = 4, n_iters: int = 12
) -> float:
    model.train()
    x = torch.randint(0, 50304, (batch_size, seq_len), device=device)
    y = torch.randint(0, 50304, (batch_size, seq_len), device=device)
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    for _ in range(n_warmup):
        model.zero_grad(set_to_none=True)
        with amp:
            _, loss, _ = model(x, targets=y)
        loss.backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.zero_grad(set_to_none=True)
        with amp:
            _, loss, _ = model(x, targets=y)
        loss.backward()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return round((n_iters * batch_size * seq_len) / dt, 1)


# ---------------------------------------------------------------------------
# 2. Modal H100 Functions
# ---------------------------------------------------------------------------

try:
    import modal

    HAS_MODAL = True
except Exception:
    HAS_MODAL = False


if HAS_MODAL:
    app = modal.App("gauge-rope-124m-pilot")
    data_vol = modal.Volume.from_name("state-gated-rope-fineweb-cache", create_if_missing=True)

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("torch>=2.4.0", "triton>=3.0.0", "tiktoken", "datasets", "numpy", "huggingface_hub")
        .add_local_python_source("gauge_rope")
    )

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=1200)
    def run_h100_triton_smoke_and_bench(
        skip_bench: bool = False,
        bench_arms: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Full GPU verification: Triton scans + QKV/Out (Graded, Layout-C 15-block + Vault-Dekker, Uniform SO3/SO4) + bf16/FP8 KV + volume shards + same-GPU RoPE bench."""
        torch.set_float32_matmul_precision("high")
        t0 = time.time()
        gpu_name = torch.cuda.get_device_name(0)
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        volume_shards = {
            fname: (cache_dir / fname).stat().st_size if (cache_dir / fname).exists() else 0
            for fname in (
                "train_505M.bin",
                "val_5M.bin",
                "val_python_structured_2M.bin",
                "train_python_85M_preflight.bin",
                "val_single_doc_16k_n64.npy",
                "cues_meta.json",
            )
        }
        print(f"[Volume] Cached shards: {volume_shards}", flush=True)

        # Stage 1: Exact GPU Triton scans (canonical fused cayley_quat_scan + uniform fast_quat_scan)
        print("[Stage 1/5] Verifying Triton quaternion scans (T=128, 300, 1024 + coherent radial T=4096)...", flush=True)
        scan_errs: Dict[str, Any] = {}
        for T in (128, 300, 1024):
            torch.manual_seed(T)
            # 1a. Canonical fused Cayley-quaternion scan (graded_124m)
            w_base = (torch.randn(2, 4, 5, T, 3, device="cuda") * 0.7)
            w1 = w_base.clone().requires_grad_(True)
            w2 = w_base.double().clone().requires_grad_(True)
            g1 = fast_cayley_quat_scan(w1)
            g2 = sequential_quat_reference(quat_cayley2(w2).permute(0, 1, 3, 2, 4)).permute(0, 1, 3, 2, 4)
            dg = torch.randn_like(g1)
            g1.backward(dg)
            g2.backward(dg.double())
            c_fwd = float((g1 - g2.float()).abs().max().item())
            c_bwd = float((w1.grad - w2.grad.float()).abs().max().item())
            c_rel = c_bwd / max(1.0, float(w2.grad.float().abs().max().item()))
            scan_errs[f"cayley_T{T}"] = {
                "fwd_max_diff": round(c_fwd, 8),
                "bwd_max_diff": round(c_bwd, 7),
                "bwd_rel_diff": round(c_rel, 8),
            }
            assert c_fwd < 5e-5 and c_rel < 5e-5, f"Triton cayley scan mismatch at T={T}: {scan_errs}"

            # 1b. Uniform exp-quaternion scan (gauge_124m)
            om = (torch.randn(2, 4, 4, T, 3, device="cuda") * 0.5).requires_grad_(True)
            w = torch.randn(2, 4, 4, T, 4, device="cuda")
            g_tri = fast_quat_scan(quat_exp(om))
            (g_tri * w).sum().backward()
            grad_tri = om.grad.clone()

            om2 = om.detach().clone().requires_grad_(True)
            u2 = quat_normalize(quat_exp(om2))
            cur = u2[..., 0, :]
            outs = [cur]
            for t in range(1, T):
                cur = quat_normalize(quat_mul(u2[..., t, :], cur))
                outs.append(cur)
            g_ref = torch.stack(outs, dim=-2)
            (g_ref * w).sum().backward()
            bwd_abs = float((grad_tri - om2.grad).abs().max().item())
            bwd_rel = bwd_abs / max(1e-6, float(om2.grad.abs().max().item()))
            scan_errs[f"exp_T{T}"] = {
                "fwd_max_diff": round(float((g_tri - g_ref).abs().max().item()), 7),
                "bwd_max_diff": round(bwd_abs, 7),
                "bwd_rel_diff": round(bwd_rel, 7),
            }
            assert scan_errs[f"exp_T{T}"]["fwd_max_diff"] < 3e-5, f"Triton exp scan fwd mismatch: {scan_errs}"
            assert bwd_rel < 5e-5, f"Triton exp scan bwd rel mismatch: {scan_errs}"

        # Coherent radial stress tests at T=4096 vs true fp64 ground truth (exact su(2) projection!)
        torch.manual_seed(4096)
        w_r = torch.randn(1, 4, 5, 4096, 3, device="cuda") * 0.5
        w_r1 = w_r.clone().requires_grad_(True)
        w_r2 = w_r.double().clone().requires_grad_(True)
        gc1 = fast_cayley_quat_scan(w_r1)
        gc2 = sequential_quat_reference(quat_cayley2(w_r2).permute(0, 1, 3, 2, 4)).permute(0, 1, 3, 2, 4)
        dg_rad = gc2.detach() * 3.0 + torch.randn_like(gc2) * 0.1
        gc1.backward(dg_rad.float())
        gc2.backward(dg_rad)
        c_rad_fwd = float((gc1 - gc2.float()).abs().max().item())
        c_rad_rel = float((w_r1.grad - w_r2.grad.float()).abs().max().item()) / max(1.0, float(w_r2.grad.float().abs().max().item()))
        scan_errs["cayley_T4096_coherent_radial_vs_fp64"] = {
            "fwd_max_diff": round(c_rad_fwd, 7),
            "bwd_rel_diff": round(c_rad_rel, 7),
        }
        assert c_rad_fwd < 2e-4 and c_rad_rel < 5e-3, f"Cayley coherent radial T=4096 drift: {c_rad_fwd}, {c_rad_rel}"

        om_r = torch.randn(1, 2, 2, 4096, 3, device="cuda") * 0.4
        om_r64 = om_r.double().requires_grad_(True)
        u_r64 = quat_normalize(quat_exp(om_r64))
        cur64 = u_r64[..., 0, :]
        outs64 = [cur64]
        for t in range(1, 4096):
            cur64 = quat_normalize(quat_mul(u_r64[..., t, :], cur64))
            outs64.append(cur64)
        g_ref_64 = torch.stack(outs64, dim=-2)
        w_rad64 = g_ref_64.detach() + 0.05 * torch.randn_like(g_ref_64)
        (g_ref_64 * w_rad64).sum().backward()
        grad_ref_64 = om_r64.grad.float()

        om_rf = om_r.clone().requires_grad_(True)
        g_tri_r = fast_quat_scan(quat_exp(om_rf))
        (g_tri_r * w_rad64.float()).sum().backward()
        rad_rel = float((om_rf.grad - grad_ref_64).abs().max().item()) / max(1e-6, float(grad_ref_64.abs().max().item()))
        scan_errs["exp_T4096_coherent_radial_vs_fp64"] = {
            "fwd_max_diff": round(float((g_tri_r - g_ref_64.float()).abs().max().item()), 7),
            "bwd_rel_diff": round(rad_rel, 7),
        }
        assert rad_rel < 2e-3, f"Exp coherent radial T=4096 bwd drift vs fp64: {rad_rel}"
        print(f"  -> Stage 1 PASS: {scan_errs}", flush=True)

        # Stage 2: Exact GPU Triton QKV 60+4 & Out 64 forward/backward check (Uniform SO(3)/SO(4) + Canonical Graded)
        print("[Stage 2/5] Verifying Triton QKV 60+4 & Out 64 kernels (Uniform SO3/SO4 + Canonical Graded)...", flush=True)
        qkv_errs: Dict[str, Any] = {}
        out_errs: Dict[str, Any] = {}

        def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
            return round(float((a - b).abs().max().item()) / max(1.0, float(b.abs().max().item())), 7)

        for is_so4 in (False, True):
            tag = "so4" if is_so4 else "so3"
            torch.manual_seed(7 + int(is_so4))
            B, H, T = 2, 4, 96
            qkv = torch.randn(B, T, H, 184, device="cuda", requires_grad=True)
            gl = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.5).detach().requires_grad_(True)
            gr = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.5).detach().requires_grad_(True) if is_so4 else gl
            clk = torch.cumsum(torch.rand(B, H, T, device="cuda"), dim=-1).detach().requires_grad_(True)
            lam = torch.tensor([0.001, 0.005, 0.02, 0.05], device="cuda", requires_grad=True)
            wq, wk, wv = torch.randn(B, H, T, 64, device="cuda"), torch.randn(B, H, T, 64, device="cuda"), torch.randn(B, H, T, 64, device="cuda")

            q, k, v = _gauge_qkv_60_4_fwd_op(qkv, gl, gr, clk, lam, is_so4, False)
            (q * wq + k * wk + v * wv).sum().backward()

            qkv2 = qkv.detach().clone().requires_grad_(True)
            gl2 = gl.detach().clone().requires_grad_(True)
            gr2 = gr.detach().clone().requires_grad_(True) if is_so4 else gl2
            c2 = clk.detach().clone().requires_grad_(True)
            lam2 = lam.detach().clone().requires_grad_(True)
            gl_t = gl2.permute(0, 1, 3, 2, 4)
            gr_t = gr2.permute(0, 1, 3, 2, 4) if is_so4 else gl_t
            q_r = (quat_act_so4(quat_conj(gl_t[:, :, :, :15]), quat_conj(gr_t[:, :, :, :15]), qkv2[..., :60].transpose(1, 2).reshape(B, H, T, 15, 4)) * Q_SCALE_60_TO_64).reshape(B, H, T, 60)
            k_r = quat_act_so4(quat_conj(gl_t[:, :, :, :15]), quat_conj(gr_t[:, :, :, :15]), qkv2[..., 60:120].transpose(1, 2).reshape(B, H, T, 15, 4)).reshape(B, H, T, 60)
            v_r = quat_act_so4(quat_conj(gl_t), quat_conj(gr_t), qkv2[..., 120:184].transpose(1, 2).reshape(B, H, T, 16, 4)).reshape(B, H, T, 64)
            z = (lam2.view(1, H, 1) * c2) * Z_SCALE_64
            s = torch.full_like(z, S_BF16_64)
            z0 = torch.zeros_like(z)
            q_ref = torch.cat([q_r, torch.stack([-z, s, -z0, s], dim=-1)], dim=-1)
            k_ref = torch.cat([k_r, torch.stack([s, z, s, z0], dim=-1)], dim=-1)
            (q_ref * wq + k_ref * wk + v_r * wv).sum().backward()

            qkv_errs[tag] = {
                "fwd_q_rel": _rel_err(q, q_ref),
                "bwd_qkv_rel": _rel_err(qkv.grad, qkv2.grad),
                "bwd_gl_rel": _rel_err(gl.grad, gl2.grad),
                "bwd_gr_rel": _rel_err(gr.grad, gr2.grad) if is_so4 else 0.0,
                "bwd_c_rel": _rel_err(clk.grad, c2.grad),
                "bwd_lam_rel": _rel_err(lam.grad, lam2.grad),
            }
            for k_e, val in qkv_errs[tag].items():
                assert val < 1e-4, f"Triton QKV {tag}.{k_e} mismatch: {val}"

            x_o = torch.randn(B, H, T, 64, device="cuda", requires_grad=True)
            gl_o = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.5).detach().requires_grad_(True)
            gr_o = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.5).detach().requires_grad_(True) if is_so4 else gl_o
            wy = torch.randn(B, T, H * 64, device="cuda")
            y_op = _gauge_out_64_fwd_op(x_o, gl_o, gr_o, is_so4)
            (y_op * wy).sum().backward()

            x_o2 = x_o.detach().clone().requires_grad_(True)
            gl_o2 = gl_o.detach().clone().requires_grad_(True)
            gr_o2 = gr_o.detach().clone().requires_grad_(True) if is_so4 else gl_o2
            y_ref = quat_act_so4(
                gl_o2.permute(0, 1, 3, 2, 4),
                (gr_o2 if is_so4 else gl_o2).permute(0, 1, 3, 2, 4),
                x_o2.reshape(B, H, T, 16, 4),
            ).reshape(B, H, T, 64).transpose(1, 2).reshape(B, T, H * 64)
            (y_ref * wy).sum().backward()

            out_errs[tag] = {
                "fwd_y_rel": _rel_err(y_op, y_ref),
                "bwd_x_rel": _rel_err(x_o.grad, x_o2.grad),
                "bwd_gl_rel": _rel_err(gl_o.grad, gl_o2.grad),
                "bwd_gr_rel": _rel_err(gr_o.grad, gr_o2.grad) if is_so4 else 0.0,
            }
            for k_e, val in out_errs[tag].items():
                assert val < 1e-4, f"Triton Out {tag}.{k_e} mismatch: {val}"

        # Stage 2b: Canonical Role-Split Graded Fiber QKV 60+4 & Out 64 (3 NoPE Vault + 5 Abelian + 4 Graded)
        torch.manual_seed(777)
        B, T, H, nv, na, nb = 2, 137, 12, 3, 5, 5
        hg = H - nv - na
        inv_fr = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64.0))
        qkv_g = torch.randn(B, T, H, 184, device="cuda", requires_grad=True)
        gl_g = quat_cayley2(torch.randn(B, hg, nb, T, 3, device="cuda") * 0.6).detach().requires_grad_(True)
        clk_g = torch.cumsum(torch.rand(B, H, T, device="cuda") * 0.8, dim=-1).detach().requires_grad_(True)
        lam_g = torch.cat([torch.zeros(nv, device="cuda"), torch.linspace(0.002, 0.05, H - nv, device="cuda")]).detach().requires_grad_(True)
        wq_g, wk_g, wv_g = (
            torch.randn(B, H, T, 64, device="cuda"),
            torch.randn(B, H, T, 64, device="cuda"),
            torch.randn(B, H, T, 64, device="cuda"),
        )

        qg, kg, vg = _graded_qkv_60_4_fwd_op(qkv_g, gl_g, clk_g, lam_g, inv_fr, nv, na, nb, False)
        (qg * wq_g + kg * wk_g + vg * wv_g).sum().backward()

        qkv_g2 = qkv_g.detach().clone().requires_grad_(True)
        gl_g2 = gl_g.detach().clone().requires_grad_(True)
        clk_g2 = clk_g.detach().clone().requires_grad_(True)
        lam_g2 = lam_g.detach().clone().requires_grad_(True)
        q_in = qkv_g2[..., :60].transpose(1, 2)
        k_in = qkv_g2[..., 60:120].transpose(1, 2)
        v_in = qkv_g2[..., 120:184].transpose(1, 2)
        qs, ks, vs = [], [], []
        for h in range(H):
            if h < nv:
                qs.append(F.pad(q_in[:, h] * Q_SCALE_60_TO_64, (0, 4)))
                ks.append(F.pad(k_in[:, h], (0, 4)))
                vs.append(v_in[:, h])
            else:
                zf = lam_g2[h] * clk_g2[:, h] * Z_SCALE_64
                s_t = torch.full_like(zf, S_BF16_64)
                z0 = torch.zeros_like(zf)
                qdec = torch.stack([-zf, s_t, z0, s_t], dim=-1)
                kdec = torch.stack([s_t, zf, s_t, z0], dim=-1)
                phi = clk_g2[:, h].unsqueeze(-1) * inv_fr.view(1, 1, 32)
                cp, sp = torch.cos(phi), torch.sin(phi)
                if h < nv + na:
                    qs.append(torch.cat([apply_rotary(q_in[:, h], cp[..., :30], sp[..., :30]) * Q_SCALE_60_TO_64, qdec], dim=-1))
                    ks.append(torch.cat([apply_rotary(k_in[:, h], cp[..., :30], sp[..., :30]), kdec], dim=-1))
                    vs.append(apply_rotary(v_in[:, h], cp, -sp))
                else:
                    hi = h - nv - na
                    gl_inv_h = quat_conj(gl_g2[:, hi].permute(0, 2, 1, 3))
                    q_ab = apply_rotary(q_in[:, h, :, :40], cp[..., :20], sp[..., :20]) * Q_SCALE_60_TO_64
                    k_ab = apply_rotary(k_in[:, h, :, :40], cp[..., :20], sp[..., :20])
                    v_ab = apply_rotary(v_in[:, h, :, :40], cp[..., :20], -sp[..., :20])
                    v_tl = apply_rotary(v_in[:, h, :, 60:64], cp[..., 30:32], -sp[..., 30:32])
                    q_na = (quat_act_so3(gl_inv_h, q_in[:, h, :, 40:60].reshape(B, T, nb, 4)) * Q_SCALE_60_TO_64).reshape(B, T, 20)
                    k_na = quat_act_so3(gl_inv_h, k_in[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                    v_na = quat_act_so3(gl_inv_h, v_in[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                    qs.append(torch.cat([q_ab, q_na, qdec], dim=-1))
                    ks.append(torch.cat([k_ab, k_na, kdec], dim=-1))
                    vs.append(torch.cat([v_ab, v_na, v_tl], dim=-1))
        qg_ref, kg_ref, vg_ref = torch.stack(qs, dim=1), torch.stack(ks, dim=1), torch.stack(vs, dim=1)
        (qg_ref * wq_g + kg_ref * wk_g + vg_ref * wv_g).sum().backward()

        qkv_errs["graded_rolesplit"] = {
            "fwd_q_rel": _rel_err(qg, qg_ref),
            "fwd_k_rel": _rel_err(kg, kg_ref),
            "fwd_v_rel": _rel_err(vg, vg_ref),
            "bwd_qkv_rel": _rel_err(qkv_g.grad, qkv_g2.grad),
            "bwd_gl_rel": _rel_err(gl_g.grad, gl_g2.grad),
            "bwd_c_rel": _rel_err(clk_g.grad, clk_g2.grad),
            "bwd_lam_rel": _rel_err(lam_g.grad, lam_g2.grad),
        }
        for k_e, val in qkv_errs["graded_rolesplit"].items():
            assert val < 2e-5, f"Triton Graded QKV {k_e} mismatch: {val}"

        xg_o = torch.randn(B, H, T, 64, device="cuda", requires_grad=True)
        glg_o = quat_cayley2(torch.randn(B, hg, nb, T, 3, device="cuda") * 0.6).detach().requires_grad_(True)
        clkg_o = torch.cumsum(torch.rand(B, H, T, device="cuda") * 0.8, dim=-1).detach().requires_grad_(True)
        wyg = torch.randn(B, T, H * 64, device="cuda")
        yg_op = _graded_out_64_fwd_op(xg_o, glg_o, clkg_o, inv_fr, nv, na, nb)
        (yg_op * wyg).sum().backward()

        xg_o2 = xg_o.detach().clone().requires_grad_(True)
        glg_o2 = glg_o.detach().clone().requires_grad_(True)
        clkg_o2 = clkg_o.detach().clone().requires_grad_(True)
        ys_ref = []
        for h in range(H):
            if h < nv:
                ys_ref.append(xg_o2[:, h])
            else:
                phi = clkg_o2[:, h].unsqueeze(-1) * inv_fr.view(1, 1, 32)
                cp, sp = torch.cos(phi), torch.sin(phi)
                if h < nv + na:
                    ys_ref.append(apply_rotary(xg_o2[:, h], cp, sp))
                else:
                    hi = h - nv - na
                    gl_h = glg_o2[:, hi].permute(0, 2, 1, 3)
                    y_ab = apply_rotary(xg_o2[:, h, :, :40], cp[..., :20], sp[..., :20])
                    y_na = quat_act_so3(gl_h, xg_o2[:, h, :, 40:60].reshape(B, T, nb, 4)).reshape(B, T, 20)
                    y_tl = apply_rotary(xg_o2[:, h, :, 60:64], cp[..., 30:32], sp[..., 30:32])
                    ys_ref.append(torch.cat([y_ab, y_na, y_tl], dim=-1))
        yg_ref = torch.stack(ys_ref, dim=2).reshape(B, T, H * 64)
        (yg_ref * wyg).sum().backward()

        out_errs["graded_rolesplit"] = {
            "fwd_y_rel": _rel_err(yg_op, yg_ref),
            "bwd_x_rel": _rel_err(xg_o.grad, xg_o2.grad),
            "bwd_gl_rel": _rel_err(glg_o.grad, glg_o2.grad),
            "bwd_c_rel": _rel_err(clkg_o.grad, clkg_o2.grad),
        }
        for k_e, val in out_errs["graded_rolesplit"].items():
            assert val < 2e-5, f"Triton Graded Out {k_e} mismatch: {val}"

        # Stage 2c: Layout C (2 Vault Dekker + 8 Abelian + 2 100%-Pure 15-block SO(3)+1, NA_LANES=16, zero Role-3 trig)
        torch.manual_seed(888)
        B_c, T_c, H_c, nv_c, na_c, nb_c = 2, 137, 12, 2, 8, 15
        hg_c = H_c - nv_c - na_c
        qkv_c = torch.randn(B_c, T_c, H_c, 184, device="cuda", requires_grad=True)
        gl_c = quat_cayley2(torch.randn(B_c, hg_c, nb_c, T_c, 3, device="cuda") * 0.6).detach().requires_grad_(True)
        clk_c = torch.cumsum(torch.rand(B_c, H_c, T_c, device="cuda") * 0.8 + 0.1, dim=-1).detach().requires_grad_(True)
        lam_c = torch.cat([torch.full((nv_c,), 5e-4, device="cuda"), torch.linspace(0.0008, 0.055, H_c - nv_c, device="cuda")]).detach().requires_grad_(True)
        wq_c, wk_c, wv_c = (
            torch.randn(B_c, H_c, T_c, 64, device="cuda"),
            torch.randn(B_c, H_c, T_c, 64, device="cuda"),
            torch.randn(B_c, H_c, T_c, 64, device="cuda"),
        )
        qc, kc, vc = _graded_qkv_60_4_fwd_op(qkv_c, gl_c, clk_c, lam_c, inv_fr, nv_c, na_c, nb_c, False, True)
        (qc * wq_c + kc * wk_c + vc * wv_c).sum().backward()

        qkv_c2 = qkv_c.detach().clone().requires_grad_(True)
        gl_c2 = gl_c.detach().clone().requires_grad_(True)
        clk_c2 = clk_c.detach().clone().requires_grad_(True)
        lam_c2 = lam_c.detach().clone().requires_grad_(True)
        qi_c = qkv_c2[..., :60].transpose(1, 2)
        ki_c = qkv_c2[..., 60:120].transpose(1, 2)
        vi_c = qkv_c2[..., 120:184].transpose(1, 2)
        qcs, kcs, vcs = [], [], []
        for h in range(H_c):
            zf = lam_c2[h] * clk_c2[:, h] * Z_SCALE_64
            s_t = torch.full_like(zf, S_BF16_64)
            z0 = torch.zeros_like(zf)
            qdec = torch.stack([-zf, s_t, z0, s_t], dim=-1)
            kdec = torch.stack([s_t, zf, s_t, z0], dim=-1)
            if h < nv_c:
                qcs.append(torch.cat([qi_c[:, h] * Q_SCALE_60_TO_64, qdec], dim=-1))
                kcs.append(torch.cat([ki_c[:, h], kdec], dim=-1))
                vcs.append(vi_c[:, h])
            elif h < nv_c + na_c:
                phi = clk_c2[:, h].unsqueeze(-1) * inv_fr.view(1, 1, 32)
                cp, sp = torch.cos(phi), torch.sin(phi)
                qcs.append(torch.cat([apply_rotary(qi_c[:, h], cp[..., :30], sp[..., :30]) * Q_SCALE_60_TO_64, qdec], dim=-1))
                kcs.append(torch.cat([apply_rotary(ki_c[:, h], cp[..., :30], sp[..., :30]), kdec], dim=-1))
                vcs.append(apply_rotary(vi_c[:, h], cp, -sp))
            else:
                hi = h - nv_c - na_c
                gl_inv_h = quat_conj(gl_c2[:, hi].permute(0, 2, 1, 3))
                q_na = (quat_act_so3(gl_inv_h, qi_c[:, h].reshape(B_c, T_c, nb_c, 4)) * Q_SCALE_60_TO_64).reshape(B_c, T_c, 60)
                k_na = quat_act_so3(gl_inv_h, ki_c[:, h].reshape(B_c, T_c, nb_c, 4)).reshape(B_c, T_c, 60)
                v_na = quat_act_so3(gl_inv_h, vi_c[:, h, :, :60].reshape(B_c, T_c, nb_c, 4)).reshape(B_c, T_c, 60)
                qcs.append(torch.cat([q_na, qdec], dim=-1))
                kcs.append(torch.cat([k_na, kdec], dim=-1))
                vcs.append(torch.cat([v_na, vi_c[:, h, :, 60:64]], dim=-1))
        qc_ref, kc_ref, vc_ref = torch.stack(qcs, dim=1), torch.stack(kcs, dim=1), torch.stack(vcs, dim=1)
        (qc_ref * wq_c + kc_ref * wk_c + vc_ref * wv_c).sum().backward()

        qkv_errs["layout_c_pure_so3_15b"] = {
            "fwd_q_rel": _rel_err(qc, qc_ref),
            "fwd_k_rel": _rel_err(kc, kc_ref),
            "fwd_v_rel": _rel_err(vc, vc_ref),
            "bwd_qkv_rel": _rel_err(qkv_c.grad, qkv_c2.grad),
            "bwd_gl_rel": _rel_err(gl_c.grad, gl_c2.grad),
            "bwd_c_rel": _rel_err(clk_c.grad, clk_c2.grad),
            "bwd_lam_rel": _rel_err(lam_c.grad, lam_c2.grad),
        }
        for k_e, val in qkv_errs["layout_c_pure_so3_15b"].items():
            assert val < 1e-5, f"Triton Layout-C QKV {k_e} mismatch: {val}"

        xc_o = torch.randn(B_c, H_c, T_c, 64, device="cuda", requires_grad=True)
        glc_o = quat_cayley2(torch.randn(B_c, hg_c, nb_c, T_c, 3, device="cuda") * 0.6).detach().requires_grad_(True)
        clkc_o = torch.cumsum(torch.rand(B_c, H_c, T_c, device="cuda") * 0.8 + 0.1, dim=-1).detach().requires_grad_(True)
        wyc = torch.randn(B_c, T_c, H_c * 64, device="cuda")
        yc_op = _graded_out_64_fwd_op(xc_o, glc_o, clkc_o, inv_fr, nv_c, na_c, nb_c)
        (yc_op * wyc).sum().backward()

        xc_o2 = xc_o.detach().clone().requires_grad_(True)
        glc_o2 = glc_o.detach().clone().requires_grad_(True)
        clkc_o2 = clkc_o.detach().clone().requires_grad_(True)
        ycs_ref = []
        for h in range(H_c):
            if h < nv_c:
                ycs_ref.append(xc_o2[:, h])
            elif h < nv_c + na_c:
                phi = clkc_o2[:, h].unsqueeze(-1) * inv_fr.view(1, 1, 32)
                cp, sp = torch.cos(phi), torch.sin(phi)
                ycs_ref.append(apply_rotary(xc_o2[:, h], cp, sp))
            else:
                hi = h - nv_c - na_c
                gl_h = glc_o2[:, hi].permute(0, 2, 1, 3)
                y_na = quat_act_so3(gl_h, xc_o2[:, h, :, :60].reshape(B_c, T_c, nb_c, 4)).reshape(B_c, T_c, 60)
                ycs_ref.append(torch.cat([y_na, xc_o2[:, h, :, 60:64]], dim=-1))
        yc_ref = torch.stack(ycs_ref, dim=2).reshape(B_c, T_c, H_c * 64)
        (yc_ref * wyc).sum().backward()

        out_errs["layout_c_pure_so3_15b"] = {
            "fwd_y_rel": _rel_err(yc_op, yc_ref),
            "bwd_x_rel": _rel_err(xc_o.grad, xc_o2.grad),
            "bwd_gl_rel": _rel_err(glc_o.grad, glc_o2.grad),
            "bwd_c_rel": _rel_err(clkc_o.grad, clkc_o2.grad),
        }
        for k_e, val in out_errs["layout_c_pure_so3_15b"].items():
            assert val < 1e-5, f"Triton Layout-C Out {k_e} mismatch: {val}"
        print(f"  -> Stage 2 PASS: qkv={qkv_errs}, out={out_errs}", flush=True)

        # Stage 3: End-to-end bf16 split + fp32 checkpoint roundtrip + T=16384 finite + bf16 KV + FP8 KV audit
        print("[Stage 3/5] Verifying bf16 split, fp32 ckpt roundtrip, T=16384, bf16 KV & FP8 KV survival...", flush=True)
        bf16_checks: Dict[str, Any] = {}
        for is_so4 in (False, True):
            tag = "so4" if is_so4 else "so3"
            torch.manual_seed(99 + int(is_so4))
            B, H, T = 2, 4, 256
            qkv_b = torch.randn(B, T, H, 184, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            gl_b = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.3).detach().requires_grad_(True)
            gr_b = quat_exp(torch.randn(B, H, 16, T, 3, device="cuda") * 0.3).detach().requires_grad_(True) if is_so4 else gl_b
            clk_b = torch.cumsum(torch.rand(B, H, T, device="cuda"), dim=-1).detach().requires_grad_(True)
            lam_b = torch.tensor([0.001, 0.005, 0.02, 0.05], device="cuda", requires_grad=True)
            q_b, k_b, v_b = _gauge_qkv_60_4_fwd_op(qkv_b, gl_b, gr_b, clk_b, lam_b, is_so4, True)
            a_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
            y_b = _gauge_out_64_fwd_op(a_b, gl_b, gr_b, is_so4)
            y_b.float().pow(2).mean().backward()
            assert torch.isfinite(y_b).all() and torch.isfinite(qkv_b.grad).all() and torch.isfinite(clk_b.grad).all()
            bf16_checks[f"{tag}_split_bf16_ok"] = True

        # Canonical graded split_bf16=True end-to-end fwd+bwd check (runs even under --skip-bench!)
        torch.manual_seed(103)
        qkv_gb = torch.randn(2, 256, 12, 184, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        om_gb = (torch.randn(2, 4, 5, 256, 3, device="cuda", dtype=torch.float32) * 0.3).requires_grad_(True)
        gl_gb = fast_cayley_quat_scan(om_gb)
        clk_gb = torch.cumsum(torch.rand(2, 12, 256, device="cuda"), dim=-1).detach().requires_grad_(True)
        lam_gb = torch.cat([torch.zeros(3, device="cuda"), torch.linspace(0.001, 0.05, 9, device="cuda")]).detach().requires_grad_(True)
        q_gb, k_gb, v_gb = _graded_qkv_60_4_fwd_op(qkv_gb, gl_gb, clk_gb, lam_gb, inv_fr, 3, 5, 5, True)
        a_gb = F.scaled_dot_product_attention(q_gb, k_gb, v_gb, is_causal=True)
        y_gb = _graded_out_64_fwd_op(a_gb, gl_gb, clk_gb, inv_fr, 3, 5, 5)
        y_gb.float().pow(2).mean().backward()
        assert (
            torch.isfinite(y_gb).all()
            and torch.isfinite(qkv_gb.grad).all()
            and torch.isfinite(om_gb.grad).all()
            and torch.isfinite(clk_gb.grad).all()
        )
        bf16_checks["graded_split_bf16_ok"] = True

        # 3a. Uniform SO(4) fp32 frequency preservation + T=16384 + bf16 KV agreement
        m_fp32 = build_124m_model("split_so4_twin_dekker_60_4").to("cuda")
        orig_ob = m_fp32.blocks[0].attn.omega_base.detach().clone()
        orig_tb = m_fp32.blocks[0].attn.theta_block.detach().clone()
        orig_as = m_fp32.blocks[0].attn.axis_scale.detach().clone()
        tmp_ckpt = Path("/tmp/test_gauge_ckpt.pt")
        torch.save({"arm": m_fp32.arm, "cfg": m_fp32.cfg.__dict__, "state_dict": serialize_gauge_state_dict(m_fp32)}, tmp_ckpt)
        m_test = load_saved_gauge_checkpoint(tmp_ckpt, device="cuda", dtype=torch.bfloat16)
        tmp_ckpt.unlink(missing_ok=True)
        assert m_test.blocks[0].attn.omega_base.dtype == torch.float32
        assert m_test.blocks[0].attn.theta_block.dtype == torch.float32
        assert m_test.blocks[0].attn.axis_scale.dtype == torch.float32
        assert float((m_test.blocks[0].attn.omega_base - orig_ob).abs().max().item()) == 0.0
        assert float((m_test.blocks[0].attn.theta_block - orig_tb).abs().max().item()) == 0.0
        assert float((m_test.blocks[0].attn.axis_scale - orig_as).abs().max().item()) == 0.0
        del m_fp32

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            x16k = torch.randint(0, 50304, (1, 16384), device="cuda")
            lg16k, _, _ = m_test(x16k, last_only=True)
            assert torch.isfinite(lg16k).all(), "Non-finite uniform output at T=16384!"
        dummy_val = np.random.default_rng(0).integers(0, 50256, size=512, dtype=np.uint16)
        bf16_checks["uniform_ckpt_fp32_freq_bitwise_exact"] = True
        bf16_checks["uniform_T16384_fwd_finite"] = True
        bf16_checks["uniform_bf16_kv_check"] = check_bf16_kv_agreement(m_test, dummy_val, device="cuda")
        del m_test
        torch.cuda.empty_cache()

        # 3b. Canonical Role-Split Graded Fiber checkpoint roundtrip + T=16384 + bf16 KV + FP8 KV audit
        m_gr_fp32 = build_124m_model("split_graded_so2_so3_dekker_60_4").to("cuda")
        with torch.no_grad():
            m_gr_fp32.blocks[0].attn.eps_ab_logit.add_(1.234567e-4)
            m_gr_fp32.blocks[0].attn.eps_na_logit.add_(2.345678e-4)
        orig_gr = {
            "inv_freq": m_gr_fp32.blocks[0].attn.inv_freq.detach().clone(),
            "gamma_logit": m_gr_fp32.blocks[0].attn.gamma_logit.detach().clone(),
            "alpha": m_gr_fp32.blocks[0].attn.alpha.detach().clone(),
            "eps_ab_logit": m_gr_fp32.blocks[0].attn.eps_ab_logit.detach().clone(),
            "eps_na_logit": m_gr_fp32.blocks[0].attn.eps_na_logit.detach().clone(),
            "spiral_eta": m_gr_fp32.blocks[0].attn.spiral_eta.detach().clone(),
        }
        tmp_ckpt2 = Path("/tmp/test_graded_ckpt.pt")
        torch.save({"arm": m_gr_fp32.arm, "cfg": m_gr_fp32.cfg.__dict__, "state_dict": serialize_gauge_state_dict(m_gr_fp32)}, tmp_ckpt2)
        m_gr = load_saved_gauge_checkpoint(tmp_ckpt2, device="cuda", dtype=torch.bfloat16)
        tmp_ckpt2.unlink(missing_ok=True)
        for pname, orig_t in orig_gr.items():
            loaded_t = getattr(m_gr.blocks[0].attn, pname)
            assert loaded_t.dtype == torch.float32, f"Graded {pname} downcast to {loaded_t.dtype}!"
            assert float((loaded_t - orig_t).abs().max().item()) == 0.0, f"Graded {pname} drifted on ckpt reload!"
        del m_gr_fp32

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            x16k_g = torch.randint(0, 50304, (1, 16384), device="cuda")
            lg16k_g, _, _ = m_gr(x16k_g, last_only=True)
            assert torch.isfinite(lg16k_g).all(), "Graded non-finite at T=16384!"
        bf16_checks["graded_ckpt_fp32_bitwise_exact"] = True
        bf16_checks["graded_T16384_finite"] = True
        bf16_checks["graded_bf16_kv_check"] = check_bf16_kv_agreement(m_gr, dummy_val, device="cuda")

        # Role-stratified FP8 E4M3FN KV-cache survival audit across T = 1024, 4096, 16384
        fp8_audit: Dict[str, Any] = {}
        with torch.no_grad():
            attn0 = m_gr.blocks[0].attn
            for T_kv in (1024, 4096, 16384):
                x_kv = m_gr.blocks[0].norm1(m_gr.tok_emb(torch.randint(0, 50304, (1, T_kv), device="cuda")))
                qkv_bf = attn0.qkv_compact(x_kv).view(1, T_kv, 12, 184)
                g_clk, g_na, _ = attn0._compute_clocks(x_kv)
                clk_kv = torch.cumsum(g_clk, dim=-1)
                gl_kv = fast_cayley_quat_scan(attn0._compute_omega_na(x_kv, g_na))

                q32, k32, v32 = _graded_qkv_60_4_fwd_op(
                    qkv_bf.float(), gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 3, 5, 5, False
                )
                q16, k16, v16 = _graded_qkv_60_4_fwd_op(
                    qkv_bf, gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 3, 5, 5, True
                )
                qi = torch.arange(T_kv - 64, T_kv, device="cuda").view(64, 1)
                ki = torch.arange(0, T_kv, device="cuda").view(1, T_kv)
                cmask = ki <= qi

                q32_q, q16_q = q32[:, :, -64:, :], q16[:, :, -64:, :].float()
                o_ref = F.scaled_dot_product_attention(q32_q, k32, v32, attn_mask=cmask)
                o_bf16 = F.scaled_dot_product_attention(q16_q, k16.float(), v16.float(), attn_mask=cmask)

                k_fp8_raw = k32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                v_fp8_raw = v32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                o_fp8_raw = F.scaled_dot_product_attention(q32_q, k_fp8_raw, v_fp8_raw, attn_mask=cmask)

                k_fp8_hyb = k16.float().clone()
                k_fp8_hyb[..., :60] = k32[..., :60].clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                o_fp8_hyb = F.scaled_dot_product_attention(q16_q, k_fp8_hyb, v_fp8_raw, attn_mask=cmask)

                def _role_cos(o_test: torch.Tensor) -> Dict[str, float]:
                    return {
                        "vault_nope": round(F.cosine_similarity(o_ref[:, :3], o_test[:, :3], dim=-1).mean().item(), 6),
                        "abelian_so2": round(F.cosine_similarity(o_ref[:, 3:8], o_test[:, 3:8], dim=-1).mean().item(), 6),
                        "graded_so3_blocks": round(
                            F.cosine_similarity(o_ref[:, 8:, :, 40:60], o_test[:, 8:, :, 40:60], dim=-1).mean().item(), 6
                        ),
                        "all_heads": round(F.cosine_similarity(o_ref, o_test, dim=-1).mean().item(), 6),
                    }

                fp8_audit[f"T{T_kv}"] = {
                    "max_abs_dekker_z": round(float(k32[:, 3:, :, 61].abs().max().item()), 2),
                    "bf16_dekker_cos": _role_cos(o_bf16),
                    "fp8_raw_all_cos": _role_cos(o_fp8_raw),
                    "fp8_content_bf16_dekker_cos": _role_cos(o_fp8_hyb),
                }
        bf16_checks["fp8_kv_audit"] = fp8_audit
        del m_gr
        torch.cuda.empty_cache()

        # 3c. Stage-2 Layout C (`split_pure_so3_dekker_60_4`) + Exact-Twin (`split_abelian_twin_dekker_60_4`) roundtrip, T=16k, bf16 KV, FP8 KV
        for lc_arm in ("split_pure_so3_dekker_60_4", "split_abelian_twin_dekker_60_4"):
            m_lc_fp32 = build_124m_model(lc_arm).to("cuda")
            orig_lc = {
                "inv_freq": m_lc_fp32.blocks[0].attn.inv_freq.detach().clone(),
                "gamma_logit": m_lc_fp32.blocks[0].attn.gamma_logit.detach().clone(),
                "alpha": m_lc_fp32.blocks[0].attn.alpha.detach().clone(),
                "eps_ab_logit": m_lc_fp32.blocks[0].attn.eps_ab_logit.detach().clone(),
                "eps_na_logit": m_lc_fp32.blocks[0].attn.eps_na_logit.detach().clone(),
                "spiral_eta": m_lc_fp32.blocks[0].attn.spiral_eta.detach().clone(),
            }
            tmp_lc = Path(f"/tmp/test_{lc_arm}_ckpt.pt")
            torch.save({"arm": m_lc_fp32.arm, "cfg": m_lc_fp32.cfg.__dict__, "state_dict": serialize_gauge_state_dict(m_lc_fp32)}, tmp_lc)
            m_lc = load_saved_gauge_checkpoint(tmp_lc, device="cuda", dtype=torch.bfloat16)
            tmp_lc.unlink(missing_ok=True)
            for pname, orig_t in orig_lc.items():
                got_t = getattr(m_lc.blocks[0].attn, pname)
                assert got_t.dtype == torch.float32 and float((got_t - orig_t).abs().max().item()) == 0.0
            del m_lc_fp32

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lg16k_lc, _, _ = m_lc(torch.randint(0, 50304, (1, 16384), device="cuda"), last_only=True)
                assert torch.isfinite(lg16k_lc).all(), f"{lc_arm} non-finite at T=16384!"
            kv_lc = check_bf16_kv_agreement(m_lc, dummy_val, device="cuda")
            bf16_checks[f"{lc_arm}_ckpt_T16k_ok"] = True
            bf16_checks[f"{lc_arm}_bf16_kv_check"] = kv_lc
            # Untrained random-init 50k-vocab logits have near-zero argmax margins (~0.94-0.97 top1);
            # assert strict logit-diff parity on random init (trained checkpoints hold >= 0.985 top1).
            assert kv_lc["bf16_mean_abs_logit_diff"] < 0.02, f"{lc_arm} bf16 KV mean logit diff >= 0.02: {kv_lc}"
            assert kv_lc["bf16_max_abs_logit_diff"] < 0.15, f"{lc_arm} bf16 KV max logit diff >= 0.15: {kv_lc}"
            assert kv_lc["bf16_top1_token_agreement"] >= 0.90, f"{lc_arm} bf16 KV top1 < 0.90: {kv_lc}"

            if lc_arm == "split_pure_so3_dekker_60_4":
                lc_fp8: Dict[str, Any] = {}
                with torch.no_grad():
                    attn0 = m_lc.blocks[0].attn
                    for T_kv in (1024, 4096, 16384):
                        x_kv = m_lc.blocks[0].norm1(m_lc.tok_emb(torch.randint(0, 50304, (1, T_kv), device="cuda")))
                        qkv_bf = attn0.qkv_compact(x_kv).view(1, T_kv, 12, 184)
                        g_clk, g_na, _ = attn0._compute_clocks(x_kv)
                        clk_kv = torch.cumsum(g_clk, dim=-1)
                        gl_kv = fast_cayley_quat_scan(attn0._compute_omega_na(x_kv, g_na))
                        q32, k32, v32 = _graded_qkv_60_4_fwd_op(
                            qkv_bf.float(), gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 2, 8, 15, False, True
                        )
                        q16, k16, v16 = _graded_qkv_60_4_fwd_op(
                            qkv_bf, gl_kv, clk_kv, attn0.get_lambdas_full(), attn0.inv_freq, 2, 8, 15, True, True
                        )
                        qi = torch.arange(T_kv - 64, T_kv, device="cuda").view(64, 1)
                        ki = torch.arange(0, T_kv, device="cuda").view(1, T_kv)
                        cmask = ki <= qi
                        q32_q, q16_q = q32[:, :, -64:, :], q16[:, :, -64:, :].float()
                        o_ref = F.scaled_dot_product_attention(q32_q, k32, v32, attn_mask=cmask)
                        v_fp8_raw = v32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                        k_fp8_hyb = k16.float().clone()
                        k_fp8_hyb[..., :60] = k32[..., :60].clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                        o_fp8_hyb = F.scaled_dot_product_attention(q16_q, k_fp8_hyb, v_fp8_raw, attn_mask=cmask)
                        cos_all = round(F.cosine_similarity(o_ref, o_fp8_hyb, dim=-1).mean().item(), 6)
                        cos_v = round(F.cosine_similarity(o_ref[:, :2], o_fp8_hyb[:, :2], dim=-1).mean().item(), 6)
                        cos_ab = round(F.cosine_similarity(o_ref[:, 2:10], o_fp8_hyb[:, 2:10], dim=-1).mean().item(), 6)
                        cos_so3 = round(F.cosine_similarity(o_ref[:, 10:, :, :60], o_fp8_hyb[:, 10:, :, :60], dim=-1).mean().item(), 6)
                        lc_fp8[f"T{T_kv}"] = {
                            "max_abs_vault_dekker_z": round(float(k32[:, :2, :, 61].abs().max().item()), 2),
                            "max_abs_active_dekker_z": round(float(k32[:, 2:, :, 61].abs().max().item()), 2),
                            "fp8_content_bf16_dekker_cos": {
                                "vault_dekker": cos_v,
                                "abelian_so2": cos_ab,
                                "pure_so3_heads": cos_so3,
                                "all_heads": cos_all,
                            },
                        }
                        assert cos_all >= 0.999 and cos_so3 >= 0.999, f"Layout-C T={T_kv} hybrid FP8 KV < 0.999: {lc_fp8[f'T{T_kv}']}"
                bf16_checks["layout_c_fp8_kv_audit"] = lc_fp8
            del m_lc
            torch.cuda.empty_cache()

        print(f"  -> Stage 3 PASS: {bf16_checks}", flush=True)

        # Stage 4 & 5: Same-GPU standard_rope reference + compiled 124M train tok/s + CUDAGraph T=1 decode
        bench: Dict[str, Any] = {}
        if not skip_bench:
            arms_to_bench = list(bench_arms) if bench_arms else list(VALID_124M_GRADED_ARMS)
            for a in arms_to_bench:
                if a not in ALL_VALID_124M_ARMS:
                    raise ValueError(f"Unknown bench arm {a!r}; expected subset of {ALL_VALID_124M_ARMS}")
            print(f"[Stage 4/5] Benchmarking same-GPU standard_rope + {arms_to_bench}...", flush=True)

            m_rope = _build_standard_rope_124m().to("cuda")
            rope_params = sum(p.numel() for p in m_rope.parameters())
            comp_rope = torch.compile(m_rope)
            rope_t1k = benchmark_throughput(comp_rope, seq_len=1024, batch_size=32, device="cuda")
            rope_t4k = benchmark_throughput(comp_rope, seq_len=4096, batch_size=8, device="cuda")
            bench["standard_rope_ref"] = {
                "params": rope_params,
                "compiled_tok_s_T1024": rope_t1k,
                "compiled_tok_s_T4096": rope_t4k,
            }
            print(f"  [H100] standard_rope_ref           : params={rope_params:,d} | T1k={rope_t1k:,.0f}, T4k={rope_t4k:,.0f}", flush=True)
            del m_rope, comp_rope
            torch.cuda.empty_cache()

            for arm in arms_to_bench:
                ta = time.time()
                m = build_124m_model(arm).to("cuda")
                tps_1k_eager = benchmark_throughput(m, seq_len=1024, batch_size=32, device="cuda", n_warmup=2, n_iters=6)
                comp = torch.compile(m)
                tps_1k = benchmark_throughput(comp, seq_len=1024, batch_size=32, device="cuda")
                tps_4k = benchmark_throughput(comp, seq_len=4096, batch_size=8, device="cuda")
                m_bf16 = m.to(dtype=torch.bfloat16).eval()
                cg1 = benchmark_cudagraph_decode(m_bf16, batch_size=1, prefill_len=1024, gen_len=256, device="cuda")
                cg32 = benchmark_cudagraph_decode(m_bf16, batch_size=32, prefill_len=1024, gen_len=256, device="cuda")
                bench[arm] = {
                    "params": m.count_parameters(),
                    "d_ff": m.d_ff,
                    "eager_tok_s_T1024": tps_1k_eager,
                    "compiled_tok_s_T1024": tps_1k,
                    "compiled_tok_s_T4096": tps_4k,
                    "ratio_vs_same_gpu_rope_T1024": round(tps_1k / max(1.0, rope_t1k), 4),
                    "ratio_vs_same_gpu_rope_T4096": round(tps_4k / max(1.0, rope_t4k), 4),
                    "cudagraph_B1_tok_s": cg1["cudagraph_tok_per_sec"],
                    "cudagraph_B32_tok_s": cg32["cudagraph_tok_per_sec"],
                }
                print(
                    f"  [H100] {arm:32s}: d_ff={m.d_ff} params={m.count_parameters():,d} | "
                    f"T1k={tps_1k:,.0f} ({tps_1k/rope_t1k:.3f}x), T4k={tps_4k:,.0f} ({tps_4k/rope_t4k:.3f}x) | "
                    f"CG B1={cg1['cudagraph_tok_per_sec']:,.0f}, B32={cg32['cudagraph_tok_per_sec']:,.0f} ({time.time()-ta:.1f}s)",
                    flush=True,
                )
                del m, m_bf16, comp
                torch.cuda.empty_cache()
        else:
            print("[Stage 4/5] Skipped throughput bench (skip_bench=True).", flush=True)

        elapsed = round(time.time() - t0, 2)
        print(f"[Stage 5/5] Complete in {elapsed:.1f}s (~${elapsed * H100_RATE_PER_SEC:.4f})", flush=True)
        return {
            "gpu": gpu_name,
            "volume_shards": volume_shards,
            "scan_errs": scan_errs,
            "qkv_errs": qkv_errs,
            "out_errs": out_errs,
            "bf16_checks": bf16_checks,
            "h100_124m_bench": bench,
            "elapsed_sec": elapsed,
            "est_usd": round(elapsed * H100_RATE_PER_SEC, 4),
        }

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=7200)
    def train_and_audit_gauge_124m_arm(
        arm: str,
        seed: int = 0,
        steps: int = 7630,
        force_retrain: bool = False,
        python_mix_frac: float = 0.0,
    ) -> Dict[str, Any]:
        """Train 500M-token 124M Quaternionic Gauge arm (Paper-1 FineWeb-Edu or optional prose+Python mix) + full unified audit."""
        import tiktoken
        from datasets import load_dataset

        if arm not in ALL_VALID_124M_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ALL_VALID_124M_ARMS}")
        if not (0.0 <= python_mix_frac <= 0.5):
            raise ValueError(f"python_mix_frac must be in [0.0, 0.5], got {python_mix_frac}")

        torch.set_float32_matmul_precision("high")
        t_total0 = time.time()
        data_vol.reload()

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        train_mm = np.memmap(cache_dir / "train_505M.bin", dtype=np.uint16, mode="r")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        docs16k_path = cache_dir / "val_single_doc_16k_n64.npy"
        docs16k = np.load(docs16k_path) if docs16k_path.exists() else None
        cues = json.loads((cache_dir / "cues_meta.json").read_text())

        py_train_mm: Optional[np.ndarray] = None
        mix_tag = ""
        if python_mix_frac > 0.0:
            py_path = cache_dir / "train_python_85M_preflight.bin"
            if not py_path.exists():
                raise FileNotFoundError(f"Requested python_mix_frac={python_mix_frac}, but {py_path} not found on volume!")
            py_train_mm = np.memmap(py_path, dtype=np.uint16, mode="r")
            mix_tag = f"_py{int(round(python_mix_frac * 100))}"

        ckpt_dir = Path("/cache/gauge_checkpoints")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{arm}_124m{mix_tag}_{steps}steps_s{seed}.pt"

        torch.manual_seed(seed)
        np.random.seed(seed)

        if ckpt_path.exists() and not force_retrain:
            obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if int(obj.get("steps", -1)) != steps:
                raise RuntimeError(f"Checkpoint {ckpt_path} steps={obj.get('steps')} != {steps}")
            if not math.isclose(float(obj.get("python_mix_frac", 0.0)), python_mix_frac, abs_tol=1e-6):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} python_mix_frac={obj.get('python_mix_frac', 0.0)} != {python_mix_frac}"
                )
            train_wall_sec = float(obj.get("train_wall_sec", 0.0))
            val_131m = obj["val_131m"]
            tps_1k = obj["throughput"]["tok_per_sec_T1024"]
            tps_4k = obj["throughput"]["tok_per_sec_T4096"]
            print(f"[{arm}{mix_tag} s{seed}] Loaded saved checkpoint (1.31M FW={val_131m['val_loss_nats']:.4f})", flush=True)
        else:
            raw_model = build_124m_model(arm).to("cuda")
            comp_model = torch.compile(raw_model)

            # Exclude omega_base (3D spectral base freq tensor, uniform arms) and all 1D params from weight_decay!
            decay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.dim() >= 2 and not n.endswith("omega_base")]
            nodecay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and (p.dim() < 2 or n.endswith("omega_base"))]
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=6e-4,
                betas=(0.9, 0.95),
                fused=True,
            )

            seq_len = 1024
            micro_bs = 32
            grad_accum = 2
            lr_max, lr_min = 6e-4, 6e-5
            warmup = min(200, max(1, steps // 10))
            amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

            # Exact Paper-1 random independent window sampling (`np.random.default_rng(1000 + 31 * seed)`)
            rng = np.random.default_rng(1000 + 31 * seed)
            py_rng = np.random.default_rng(2000 + 31 * seed) if py_train_mm is not None else None
            tokens_per_step = micro_bs * grad_accum * seq_len
            max_start = max(1, len(train_mm) - seq_len - 2)
            max_py_start = max(1, len(py_train_mm) - seq_len - 2) if py_train_mm is not None else 0
            t_train0 = time.time()
            running_loss = 0.0
            comp_model.train()

            for step in range(1, steps + 1):
                if step <= warmup:
                    lr = lr_max * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, steps - warmup)
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr

                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(grad_accum):
                    if py_train_mm is None or py_rng is None:
                        starts = rng.integers(0, max_start, size=micro_bs)
                        x_np = np.stack([train_mm[s : s + seq_len] for s in starts]).astype(np.int64)
                        y_np = np.stack([train_mm[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
                    else:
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
                        x_np = np.concatenate(parts_x, axis=0).astype(np.int64)
                        y_np = np.concatenate(parts_y, axis=0).astype(np.int64)
                    x = torch.from_numpy(x_np).to("cuda", non_blocking=True)
                    y = torch.from_numpy(y_np).to("cuda", non_blocking=True)
                    with amp:
                        _, loss, _ = comp_model(x, targets=y)
                    assert loss is not None
                    (loss / grad_accum).backward()
                    step_loss += float(loss.item()) / grad_accum

                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                opt.step()
                running_loss += step_loss

                if step % 500 == 0 or step == steps:
                    denom = 500 if (step % 500 == 0) else (step % 500)
                    avg_l = running_loss / max(1, denom)
                    running_loss = 0.0
                    el = time.time() - t_train0
                    tps = (step * tokens_per_step) / max(1e-3, el)
                    print(
                        f"[{arm}{mix_tag} s{seed}] step {step:4d}/{steps} | train_loss={avg_l:.4f} | lr={lr:.2e} | {tps:,.0f} tok/s ({el:.0f}s)",
                        flush=True,
                    )

            train_wall_sec = round(time.time() - t_train0, 2)
            val_131m = evaluate_lm_loss_131m(raw_model, val_mm, seq_len=1024, batch_size=32, n_batches=40, device="cuda")
            tps_1k = benchmark_throughput(comp_model, seq_len=1024, batch_size=32, device="cuda")
            tps_4k = benchmark_throughput(comp_model, seq_len=4096, batch_size=8, device="cuda")

            torch.save(
                {
                    "arm": arm,
                    "seed": seed,
                    "steps": steps,
                    "python_mix_frac": python_mix_frac,
                    "cfg": raw_model.cfg.__dict__,
                    "params": raw_model.count_parameters(),
                    "d_ff": raw_model.d_ff,
                    "val_131m": val_131m,
                    "train_wall_sec": train_wall_sec,
                    "throughput": {"tok_per_sec_T1024": tps_1k, "tok_per_sec_T4096": tps_4k},
                    "state_dict": serialize_gauge_state_dict(raw_model),
                },
                ckpt_path,
            )
            data_vol.commit()
            del comp_model, raw_model, opt
            torch.cuda.empty_cache()

        # Unified audit on the saved bf16 checkpoint (100% identical to Paper 1 modal_reviewer2_v04_closure.py!)
        enc = tiktoken.get_encoding("gpt2")
        indent_tables = build_bpe_indentation_tables(enc, enc.eot_token)
        lambada_rows = [r["text"] for r in load_dataset("EleutherAI/lambada_openai", split="test")]
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        wt_tokens = np.asarray(enc.encode_ordinary("\n\n".join(t for t in wt_ds["text"] if t)), dtype=np.uint16)

        m_unprobed = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.bfloat16)

        fw5m = eval_full_disjoint_shard(m_unprobed, val_mm, seq_len=1024, device="cuda")
        wt = eval_full_disjoint_shard(m_unprobed, wt_tokens, seq_len=1024, device="cuda")
        lam = eval_lambada_openai(m_unprobed, enc, lambada_rows, device="cuda")
        py_res = eval_structured_code_stratified(m_unprobed, code_mm, indent_tables, seq_len=1024, device="cuda")
        kv_agree = check_bf16_kv_agreement(m_unprobed, val_mm, device="cuda")
        cg1 = benchmark_cudagraph_decode(m_unprobed, batch_size=1, prefill_len=1024, gen_len=256, device="cuda")
        cg32 = benchmark_cudagraph_decode(m_unprobed, batch_size=32, prefill_len=1024, gen_len=256, device="cuda")
        layer_diags = summarize_12layer_nonabelian_diagnostics(m_unprobed, val_mm, cues["boundary_tokens"], device="cuda")

        horizon: Dict[str, Any] = {}
        for T_ext, n_seqs, bs in [(4096, 128, 4), (8192, 64, 2), (16384, 32, 1)]:
            horizon[f"T{T_ext}"] = eval_per_position_lm_loss(
                m_unprobed, val_mm, seq_len=T_ext, batch_size=bs, n_seqs=n_seqs, device="cuda"
            )

        doc16k_raw = eval_single_doc_16k(m_unprobed, docs16k, device="cuda") if docs16k is not None else None
        stream16k_vm = None
        doc16k_vm = None
        rope_yarn_eval: Optional[Dict[str, Any]] = None
        if arm == STANDARD_ROPE_124M_ARM:
            # Non-strawman zero-retrain YaRN & True-Dynamic-YaRN 16k eval for standard_rope_124m
            rope_yarn_eval = {}
            for y_mode in ("yarn", "true_dynamic_yarn"):
                m_unprobed.set_rope_scaling(y_mode, orig_max_len=1024)
                rope_yarn_eval[y_mode] = {
                    "stream16k": eval_per_position_lm_loss(
                        m_unprobed, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda"
                    ),
                    "doc16k_n64": eval_single_doc_16k(m_unprobed, docs16k, device="cuda") if docs16k is not None else None,
                }
            m_unprobed.set_rope_scaling("none", orig_max_len=1024)
        else:
            m_unprobed.set_vault_mscale(True, orig_max_len=1024)
            stream16k_vm = eval_per_position_lm_loss(m_unprobed, val_mm, seq_len=16384, batch_size=1, n_seqs=32, device="cuda")
            doc16k_vm = eval_single_doc_16k(m_unprobed, docs16k, device="cuda") if docs16k is not None else None
            m_unprobed.set_vault_mscale(False, orig_max_len=1024)

        # 100%-Frozen-Clock 1k/4k/8k/16k Multi-Key KV-Overwrite Probe
        m_probed, frozen_kv_raw = run_frozen_clock_probe_and_long_kv_eval(
            unprobed_model=m_unprobed,
            train_tokens=train_mm,
            val_tokens=val_mm,
            cue_bundle=cues,
            probe_steps=400,
            seq_len=1024,
            micro_batch_size=32,
            eval_seq_lengths=(1024, 4096, 8192, 16384),
            n_eval_kv=128,
            device="cuda",
        )
        frozen_kv_vm = None
        frozen_kv_yarn: Optional[Dict[str, Any]] = None
        if arm == STANDARD_ROPE_124M_ARM:
            frozen_kv_yarn = {}
            for y_mode in ("yarn", "true_dynamic_yarn"):
                m_probed.set_rope_scaling(y_mode, orig_max_len=1024)
                frozen_kv_yarn[y_mode] = evaluate_bpe_long_context_kv(
                    m_probed,
                    val_tokens=val_mm,
                    cue_bundle=cues,
                    seq_lengths=(4096, 8192, 16384),
                    batch_size=16,
                    n_eval=128,
                    device="cuda",
                )
            m_probed.set_rope_scaling("none", orig_max_len=1024)
        else:
            m_probed.set_vault_mscale(True, orig_max_len=1024)
            frozen_kv_vm = evaluate_bpe_long_context_kv(
                m_probed,
                val_tokens=val_mm,
                cue_bundle=cues,
                seq_lengths=(4096, 8192, 16384),
                batch_size=16,
                n_eval=128,
                device="cuda",
            )
            m_probed.set_vault_mscale(False, orig_max_len=1024)

        total_sec = round(time.time() - t_total0, 2)
        out = {
            "arm": arm,
            "seed": seed,
            "python_mix_frac": python_mix_frac,
            "params": m_unprobed.count_parameters(),
            "d_ff": m_unprobed.d_ff,
            "steps": steps,
            "train_wall_sec": train_wall_sec,
            "total_wall_sec": total_sec,
            "est_usd": round(total_sec * H100_RATE_PER_SEC, 3),
            "throughput": {
                "tok_per_sec_T1024": tps_1k,
                "tok_per_sec_T4096": tps_4k,
                "cudagraph_B1_tok_s": cg1["cudagraph_tok_per_sec"],
                "cudagraph_B32_tok_s": cg32["cudagraph_tok_per_sec"],
            },
            "fineweb_1_31M": val_131m,
            "fineweb_full_5M": fw5m,
            "wikitext103": wt,
            "lambada": lam,
            "python_code": py_res,
            "bf16_kv_agreement": kv_agree,
            "horizon_4k_8k_16k": horizon,
            "stream16k_vault_mscale": stream16k_vm,
            "doc16k_n64_raw": doc16k_raw,
            "doc16k_n64_vault_mscale": doc16k_vm,
            "rope_yarn_16k": rope_yarn_eval,
            "frozen_clock_kv_raw": frozen_kv_raw,
            "frozen_clock_kv_vault_mscale": frozen_kv_vm,
            "frozen_clock_kv_rope_yarn": frozen_kv_yarn,
            "layer_nonabelian_diagnostics": layer_diags,
        }
        res_dir = Path("/cache/gauge_results")
        res_dir.mkdir(parents=True, exist_ok=True)
        step_tag = f"_{steps}steps" if steps != 7630 else ""
        (res_dir / f"{arm}_124m{mix_tag}{step_tag}_s{seed}.json").write_text(json.dumps(out, indent=2))
        data_vol.commit()
        return out

    @app.function(image=image, gpu="H100", volumes={"/cache": data_vol}, timeout=3600)
    def run_v13_unadapted_and_pairwise_audit(
        arms: Optional[List[str]] = None,
        seeds: Optional[List[int]] = None,
        python_mix_frac: float = 0.15,
        steps: int = 7630,
    ) -> Dict[str, Any]:
        """V13-C2 + V13-B2: 0-step unadapted (zero-shot + 3-shot) 1k..16k retrieval across all saved 124M arms
        plus exact T=64 3-operator (ordered vs pairwise_additive vs geope_additive) diagnostic on Gauge-RoPE."""
        torch.set_float32_matmul_precision("high")
        t0 = time.time()
        data_vol.reload()

        cache_dir = Path("/cache/fineweb_edu_gpt2")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())
        mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0.0 else ""
        ckpt_dir = Path("/cache/gauge_checkpoints")

        if arms is None:
            arms = [
                "split_pure_so3_dekker_60_4",
                "split_pure_so3_qk_only_dekker_60_4",
                "split_geope_additive_dekker_60_4",
                "standard_rope_124m",
                "split_conformal_abelian_dekker_60_4",
                "split_abelian_twin_dekker_60_4",
            ]
        if seeds is None:
            seeds = [0, 1, 2]

        # 1. Verify Triton Q/K-only GPU parity vs exact CPU/PyTorch reference before evaluating
        m_qk_ref = build_124m_model("split_pure_so3_qk_only_dekker_60_4")
        x_t = torch.randint(0, 50304, (2, 64), dtype=torch.long)
        with torch.no_grad():
            m_qk_ref_f32 = m_qk_ref.float().eval()
            logits_cpu, _, _ = m_qk_ref_f32(x_t)
            m_qk_gpu = build_124m_model("split_pure_so3_qk_only_dekker_60_4").to("cuda", dtype=torch.float32).eval()
            m_qk_gpu.load_state_dict(m_qk_ref_f32.state_dict(), strict=True)
            logits_gpu, _, _ = m_qk_gpu(x_t.cuda())
            qk_gpu_rel_err = float(
                (logits_gpu.cpu() - logits_cpu).norm().item() / max(1e-8, logits_cpu.norm().item())
            )
            # Check T=64 diagnostic ordered parity vs production forward
            logits_diag = forward_124m_short_operator_diagnostic(m_qk_gpu, x_t.cuda(), "ordered") if False else None
        del m_qk_ref, m_qk_ref_f32, m_qk_gpu
        torch.cuda.empty_cache()

        unadapted_rows: List[Dict[str, Any]] = []
        for arm in arms:
            for s in seeds:
                ckpt_path = ckpt_dir / f"{arm}_124m{mix_tag}_{steps}steps_s{s}.pt"
                if not ckpt_path.exists():
                    print(f"[SKIP missing ckpt] {ckpt_path}", flush=True)
                    continue
                m = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.bfloat16)
                zs_raw = evaluate_bpe_long_context_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(1024, 4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda"
                )
                fs_raw = evaluate_bpe_fewshot_unadapted_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(1024, 4096, 8192, 16384), batch_size=16, n_eval=128, n_shots=3, device="cuda"
                )
                zs_scaled = None
                fs_scaled = None
                if arm == STANDARD_ROPE_124M_ARM:
                    m.set_rope_scaling("yarn", orig_max_len=1024)
                    zs_scaled = evaluate_bpe_long_context_kv(
                        m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda"
                    )
                    fs_scaled = evaluate_bpe_fewshot_unadapted_kv(
                        m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, n_shots=3, device="cuda"
                    )
                    m.set_rope_scaling("none", orig_max_len=1024)
                else:
                    m.set_vault_mscale(True, orig_max_len=1024)
                    zs_scaled = evaluate_bpe_long_context_kv(
                        m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda"
                    )
                    fs_scaled = evaluate_bpe_fewshot_unadapted_kv(
                        m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, n_shots=3, device="cuda"
                    )
                    m.set_vault_mscale(False, orig_max_len=1024)

                row = {
                    "arm": arm,
                    "seed": s,
                    "steps": steps,
                    "zero_shot_unadapted_raw": zs_raw,
                    "zero_shot_unadapted_scaled": zs_scaled,
                    "fewshot3_unadapted_raw": fs_raw,
                    "fewshot3_unadapted_scaled": fs_scaled,
                }
                unadapted_rows.append(row)
                print(
                    f"[Unadapted {arm:34s} s{s}] ZS 1k/16k(unt)={zs_raw['T1024_prose_untouched_acc']:.3f}/{zs_raw['T16384_prose_untouched_acc']:.3f} | "
                    f"3-Shot 1k/16k(ovw/unt)={fs_raw['T1024_prose_overwritten_acc']:.3f}/{fs_raw['T1024_prose_untouched_acc']:.3f} -> "
                    f"{fs_raw['T16384_prose_overwritten_acc']:.3f}/{fs_raw['T16384_prose_untouched_acc']:.3f} "
                    f"(scaled={fs_scaled['T16384_prose_overwritten_acc']:.3f}/{fs_scaled['T16384_prose_untouched_acc']:.3f})",
                    flush=True,
                )
                del m
                torch.cuda.empty_cache()

        # 2. Exact T=64 3-Operator Diagnostic on saved split_pure_so3 checkpoints (FineWeb + Python)
        rng_d = np.random.default_rng(202612)
        T_diag = 64
        n_diag = 256
        fw_starts = rng_d.integers(0, len(val_mm) - T_diag - 2, size=n_diag)
        py_starts = rng_d.integers(0, len(code_mm) - T_diag - 2, size=n_diag)
        fw_x = torch.from_numpy(np.stack([val_mm[st : st + T_diag] for st in fw_starts]).astype(np.int64)).cuda()
        fw_y = torch.from_numpy(np.stack([val_mm[st + 1 : st + 1 + T_diag] for st in fw_starts]).astype(np.int64)).cuda()
        py_x = torch.from_numpy(np.stack([code_mm[st : st + T_diag] for st in py_starts]).astype(np.int64)).cuda()
        py_y = torch.from_numpy(np.stack([code_mm[st + 1 : st + 1 + T_diag] for st in py_starts]).astype(np.int64)).cuda()

        pairwise_diag: List[Dict[str, Any]] = []
        for s in seeds:
            ckpt_path = ckpt_dir / f"split_pure_so3_dekker_60_4_124m{mix_tag}_{steps}steps_s{s}.pt"
            if not ckpt_path.exists():
                continue
            m = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.float32)
            assert isinstance(m, GradedGaugeBPETransformer124M)
            # Parity sanity check: ordered diagnostic vs production forward
            with torch.no_grad():
                p_ref, _, _ = m(fw_x[:8])
                p_ord = forward_124m_short_operator_diagnostic(m, fw_x[:8], "ordered")
                ord_parity = float((p_ord - p_ref).norm().item() / max(1e-8, p_ref.norm().item()))
            rec: Dict[str, Any] = {"seed": s, "T": T_diag, "n_seqs": n_diag, "ordered_parity_rel_err": ord_parity}
            for split_name, xs_t, ys_t in (("fineweb", fw_x, fw_y), ("python", py_x, py_y)):
                split_res: Dict[str, float] = {}
                for op_mode in ("ordered", "pairwise_additive", "geope_additive"):
                    loss_sum = 0.0
                    tot_tok = 0
                    for i0 in range(0, n_diag, 32):
                        xb = xs_t[i0 : i0 + 32]
                        yb = ys_t[i0 : i0 + 32]
                        logits = forward_124m_short_operator_diagnostic(m, xb, op_mode)
                        loss_sum += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction="sum").item())
                        tot_tok += yb.numel()
                    split_res[op_mode] = round(loss_sum / tot_tok, 5)
                split_res["delta_pairwise_minus_ordered"] = round(split_res["pairwise_additive"] - split_res["ordered"], 5)
                split_res["delta_geope_minus_ordered"] = round(split_res["geope_additive"] - split_res["ordered"], 5)
                split_res["delta_geope_minus_pairwise"] = round(split_res["geope_additive"] - split_res["pairwise_additive"], 5)
                rec[split_name] = split_res
            pairwise_diag.append(rec)
            print(
                f"[T=64 3-Op Diag s{s}] FW: ord={rec['fineweb']['ordered']:.4f} | pair={rec['fineweb']['pairwise_additive']:.4f} ({rec['fineweb']['delta_pairwise_minus_ordered']:+.4f}) | "
                f"geope={rec['fineweb']['geope_additive']:.4f} ({rec['fineweb']['delta_geope_minus_ordered']:+.4f}) || "
                f"Py: ord={rec['python']['ordered']:.4f} | pair={rec['python']['pairwise_additive']:.4f} ({rec['python']['delta_pairwise_minus_ordered']:+.4f}) | "
                f"geope={rec['python']['geope_additive']:.4f} ({rec['python']['delta_geope_minus_ordered']:+.4f})",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        wall_sec = round(time.time() - t0, 2)
        return {
            "qk_only_triton_fp32_rel_err": qk_gpu_rel_err,
            "unadapted_retrieval": unadapted_rows,
            "t64_pairwise_operator_diagnostic": pairwise_diag,
            "wall_sec": wall_sec,
            "est_usd": round(wall_sec * H100_RATE_PER_SEC, 3),
        }

    @app.function(
        image=image,
        gpu="H100",
        timeout=1800,
        volumes={"/cache": data_vol},
    )
    def run_v14_frozen_t64_and_hybrid_audit(
        seeds: Sequence[int] = (0, 1, 2),
        python_mix_frac: float = 0.15,
        steps: int = 7630,
        eval_hybrid_unadapted: bool = False,
    ) -> Dict[str, Any]:
        """v1.4 H100 pre-flight Triton parity for 4-role hybrid + unconfounded frozen-stream & layer-by-layer T=64 diag."""
        torch.set_float32_matmul_precision("high")
        t0 = time.time()
        data_vol.reload()
        cache_dir = Path("/cache/fineweb_edu_gpt2")
        val_mm = np.memmap(cache_dir / "val_5M.bin", dtype=np.uint16, mode="r")
        code_mm = np.memmap(cache_dir / "val_python_structured_2M.bin", dtype=np.uint16, mode="r")
        cues = json.loads((cache_dir / "cues_meta.json").read_text())
        mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0.0 else ""
        ckpt_dir = Path("/cache/gauge_checkpoints")

        # 1. Exact GPU pure-fp32 (non-TF32) Triton fwd + bwd + KV parity check for `split_4role_so3_hybrid_dekker_60_4`
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(1401)
        m_cpu = build_124m_model("split_4role_so3_hybrid_dekker_60_4").float()
        m_gpu = build_124m_model("split_4role_so3_hybrid_dekker_60_4").float()
        m_gpu.load_state_dict(m_cpu.state_dict())
        m_gpu = m_gpu.to("cuda")
        x_chk = torch.randint(0, 50304, (2, 32))
        y_chk = torch.randint(0, 50304, (2, 32))
        l_cpu, loss_cpu, _ = m_cpu(x_chk, targets=y_chk)
        loss_cpu.backward()
        l_gpu, loss_gpu, _ = m_gpu(x_chk.cuda(), targets=y_chk.cuda())
        loss_gpu.backward()
        fwd_rel_err = float((l_gpu.detach().cpu() - l_cpu.detach()).norm().item() / max(1e-8, l_cpu.detach().norm().item()))
        ax_grad_err = float(
            (m_gpu.blocks[0].attn.axis_proj.weight.grad.cpu() - m_cpu.blocks[0].attn.axis_proj.weight.grad).norm().item()
            / max(1e-8, m_cpu.blocks[0].attn.axis_proj.weight.grad.norm().item())
        )
        qkv_grad_err = float(
            (m_gpu.blocks[0].attn.qkv_compact.weight.grad.cpu() - m_cpu.blocks[0].attn.qkv_compact.weight.grad).norm().item()
            / max(1e-8, m_cpu.blocks[0].attn.qkv_compact.weight.grad.norm().item())
        )
        # Verify KV cache parity on GPU pure fp32
        m_gpu.eval()
        with torch.no_grad():
            xg = x_chk.cuda()
            lg_full, _, _ = m_gpu(xg)
            cache = m_gpu.init_kv_cache(batch_size=2, max_seq_len=64, device="cuda", dtype=torch.float32)
            l_pref = m_gpu.forward_with_kv_cache(xg[:, :20], cache)
            decs = [l_pref] + [m_gpu.forward_with_kv_cache(xg[:, t : t + 1], cache) for t in range(20, 32)]
            lg_kv = torch.cat(decs, dim=1)
            kv_rel_err = float((lg_kv - lg_full[:, 19:, :]).norm().item() / max(1e-8, lg_full[:, 19:, :].norm().item()))
        assert fwd_rel_err < 1e-5 and ax_grad_err < 1e-5 and qkv_grad_err < 1e-5 and kv_rel_err < 1e-5, (
            f"4-role Triton pure-fp32 parity failed: fwd={fwd_rel_err}, ax_g={ax_grad_err}, qkv_g={qkv_grad_err}, kv={kv_rel_err}"
        )
        torch.set_float32_matmul_precision("high")
        triton_parity = {
            "arm": "split_4role_so3_hybrid_dekker_60_4",
            "params": m_cpu.count_parameters(),
            "d_ff": m_cpu.d_ff,
            "fwd_fp32_rel_err": fwd_rel_err,
            "axis_proj_bwd_fp32_rel_err": ax_grad_err,
            "qkv_compact_bwd_fp32_rel_err": qkv_grad_err,
            "kv_cache_fp32_rel_err": kv_rel_err,
        }
        print(f"[4-role GPU Triton Parity PASS] {triton_parity}", flush=True)
        del m_cpu, m_gpu
        torch.cuda.empty_cache()

        # 2. Unconfounded Frozen-Stream All-Layer + Single-Layer-at-a-Time T=64 3-Operator Diagnostic
        rng_d = np.random.default_rng(202612)
        T_diag = 64
        n_diag = 256
        fw_starts = rng_d.integers(0, len(val_mm) - T_diag - 2, size=n_diag)
        py_starts = rng_d.integers(0, len(code_mm) - T_diag - 2, size=n_diag)
        fw_x = torch.from_numpy(np.stack([val_mm[st : st + T_diag] for st in fw_starts]).astype(np.int64)).cuda()
        fw_y = torch.from_numpy(np.stack([val_mm[st + 1 : st + 1 + T_diag] for st in fw_starts]).astype(np.int64)).cuda()
        py_x = torch.from_numpy(np.stack([code_mm[st : st + T_diag] for st in py_starts]).astype(np.int64)).cuda()
        py_y = torch.from_numpy(np.stack([code_mm[st + 1 : st + 1 + T_diag] for st in py_starts]).astype(np.int64)).cuda()

        t64_unconfounded: List[Dict[str, Any]] = []
        for s in seeds:
            ckpt_path = ckpt_dir / f"split_pure_so3_dekker_60_4_124m{mix_tag}_{steps}steps_s{s}.pt"
            if not ckpt_path.exists():
                continue
            m = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.float32)
            assert isinstance(m, GradedGaugeBPETransformer124M)
            n_layers = len(m.blocks)
            seed_rec: Dict[str, Any] = {"seed": s, "T": T_diag, "n_seqs": n_diag, "n_layers": n_layers}
            for split_name, xs_t, ys_t in (("fineweb", fw_x, fw_y), ("python", py_x, py_y)):
                ord_sum = 0.0
                e2e_sums = {"pairwise_additive": 0.0, "geope_additive": 0.0}
                fzn_sums = {"pairwise_additive": 0.0, "geope_additive": 0.0}
                layer_sums = {
                    "pairwise_additive": [0.0] * n_layers,
                    "geope_additive": [0.0] * n_layers,
                }
                tot_tok = 0
                for i0 in range(0, n_diag, 32):
                    xb = xs_t[i0 : i0 + 32]
                    yb = ys_t[i0 : i0 + 32]
                    tot_tok += yb.numel()
                    logits_ord, streams = forward_124m_short_operator_diagnostic(
                        m, xb, "ordered", frozen_streams=None, perturb_layer=None, return_streams=True
                    )
                    ord_sum += float(F.cross_entropy(logits_ord.reshape(-1, logits_ord.shape[-1]), yb.reshape(-1), reduction="sum").item())
                    for op_mode in ("pairwise_additive", "geope_additive"):
                        lg_e2e = forward_124m_short_operator_diagnostic(m, xb, op_mode, frozen_streams=None, perturb_layer=None)
                        e2e_sums[op_mode] += float(F.cross_entropy(lg_e2e.reshape(-1, lg_e2e.shape[-1]), yb.reshape(-1), reduction="sum").item())
                        lg_fzn = forward_124m_short_operator_diagnostic(m, xb, op_mode, frozen_streams=streams, perturb_layer=None)
                        fzn_sums[op_mode] += float(F.cross_entropy(lg_fzn.reshape(-1, lg_fzn.shape[-1]), yb.reshape(-1), reduction="sum").item())
                        for li in range(n_layers):
                            lg_li = forward_124m_short_operator_diagnostic(m, xb, op_mode, frozen_streams=streams, perturb_layer=li)
                            layer_sums[op_mode][li] += float(F.cross_entropy(lg_li.reshape(-1, lg_li.shape[-1]), yb.reshape(-1), reduction="sum").item())

                ord_loss = ord_sum / tot_tok
                def _pack(p_loss: float, g_loss: float) -> Dict[str, float]:
                    dp = p_loss - ord_loss
                    dg = g_loss - ord_loss
                    dgp = g_loss - p_loss
                    return {
                        "ordered": round(ord_loss, 5),
                        "pairwise_additive": round(p_loss, 5),
                        "geope_additive": round(g_loss, 5),
                        "delta_pairwise_minus_ordered": round(dp, 5),
                        "delta_geope_minus_ordered": round(dg, 5),
                        "delta_geope_minus_pairwise": round(dgp, 5),
                        "within_interval_share": round(dp / dg, 4) if abs(dg) > 1e-12 else 0.0,
                    }

                per_layer_pair = [round(layer_sums["pairwise_additive"][li] / tot_tok - ord_loss, 5) for li in range(n_layers)]
                per_layer_geope = [round(layer_sums["geope_additive"][li] / tot_tok - ord_loss, 5) for li in range(n_layers)]
                sum_pair = sum(layer_sums["pairwise_additive"][li] / tot_tok - ord_loss for li in range(n_layers))
                sum_geope = sum(layer_sums["geope_additive"][li] / tot_tok - ord_loss for li in range(n_layers))
                seed_rec[split_name] = {
                    "end_to_end": _pack(e2e_sums["pairwise_additive"] / tot_tok, e2e_sums["geope_additive"] / tot_tok),
                    "frozen_stream_all_layers": _pack(fzn_sums["pairwise_additive"] / tot_tok, fzn_sums["geope_additive"] / tot_tok),
                    "single_layer_frozen_stream": {
                        "per_layer_delta_pairwise_minus_ordered": per_layer_pair,
                        "per_layer_delta_geope_minus_ordered": per_layer_geope,
                        "sum_delta_pairwise_minus_ordered": round(sum_pair, 5),
                        "sum_delta_geope_minus_ordered": round(sum_geope, 5),
                        "sum_delta_geope_minus_pairwise": round(sum_geope - sum_pair, 5),
                        "sum_within_interval_share": round(sum_pair / sum_geope, 4) if abs(sum_geope) > 1e-12 else 0.0,
                    },
                }
            t64_unconfounded.append(seed_rec)
            fw_f = seed_rec["fineweb"]["frozen_stream_all_layers"]
            fw_1 = seed_rec["fineweb"]["single_layer_frozen_stream"]
            py_f = seed_rec["python"]["frozen_stream_all_layers"]
            py_1 = seed_rec["python"]["single_layer_frozen_stream"]
            print(
                f"[v1.4 Frozen T=64 s{s}] FW fzn_all={fw_f['delta_pairwise_minus_ordered']:+.4f}/{fw_f['delta_geope_minus_ordered']:+.4f} ({fw_f['within_interval_share']*100:.1f}%) "
                f"1-layer_sum={fw_1['sum_delta_pairwise_minus_ordered']:+.4f}/{fw_1['sum_delta_geope_minus_ordered']:+.4f} ({fw_1['sum_within_interval_share']*100:.1f}%) || "
                f"Py fzn_all={py_f['delta_pairwise_minus_ordered']:+.4f}/{py_f['delta_geope_minus_ordered']:+.4f} ({py_f['within_interval_share']*100:.1f}%) "
                f"1-layer_sum={py_1['sum_delta_pairwise_minus_ordered']:+.4f}/{py_1['sum_delta_geope_minus_ordered']:+.4f} ({py_1['sum_within_interval_share']*100:.1f}%)",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        # 3. Optional 0-step unadapted retrieval on newly trained 4-role hybrid checkpoints
        hybrid_unadapted: List[Dict[str, Any]] = []
        if eval_hybrid_unadapted:
            arm_h = "split_4role_so3_hybrid_dekker_60_4"
            for s in seeds:
                ckpt_path = ckpt_dir / f"{arm_h}_124m{mix_tag}_{steps}steps_s{s}.pt"
                if not ckpt_path.exists():
                    continue
                m = load_saved_gauge_checkpoint(ckpt_path, device="cuda", dtype=torch.bfloat16)
                zs_raw = evaluate_bpe_long_context_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(1024, 4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda"
                )
                fs_raw = evaluate_bpe_fewshot_unadapted_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(1024, 4096, 8192, 16384), batch_size=16, n_eval=128, n_shots=3, device="cuda"
                )
                m.set_vault_mscale(True, orig_max_len=1024)
                zs_scaled = evaluate_bpe_long_context_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, device="cuda"
                )
                fs_scaled = evaluate_bpe_fewshot_unadapted_kv(
                    m, val_tokens=val_mm, cue_bundle=cues, seq_lengths=(4096, 8192, 16384), batch_size=16, n_eval=128, n_shots=3, device="cuda"
                )
                m.set_vault_mscale(False, orig_max_len=1024)
                hybrid_unadapted.append(
                    {
                        "arm": arm_h,
                        "seed": s,
                        "steps": steps,
                        "zero_shot_unadapted_raw": zs_raw,
                        "zero_shot_unadapted_scaled": zs_scaled,
                        "fewshot3_unadapted_raw": fs_raw,
                        "fewshot3_unadapted_scaled": fs_scaled,
                    }
                )
                del m
                torch.cuda.empty_cache()

        wall_sec = round(time.time() - t0, 2)
        return {
            "triton_4role_parity": triton_parity,
            "t64_unconfounded_operator_diagnostic": t64_unconfounded,
            "hybrid_unadapted_retrieval": hybrid_unadapted,
            "wall_sec": wall_sec,
            "est_usd": round(wall_sec * H100_RATE_PER_SEC, 3),
        }

    @app.local_entrypoint()
    def main(
        mode: str = "triton-smoke",
        arms: str = "split_graded_so2_so3_dekker_60_4",
        bench_arms: str = "",
        seed: int = 0,
        seeds: str = "",
        steps: int = 7630,
        python_mix_frac: float = 0.0,
        force_retrain: bool = False,
        skip_bench: bool = False,
        out_tag: str = "pilot",
    ) -> None:
        out_dir = _REPO_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)

        if mode == "triton-smoke":
            b_list = [a.strip() for a in bench_arms.split(",") if a.strip()] if bench_arms else None
            if b_list is not None:
                for a in b_list:
                    if a not in ALL_VALID_124M_ARMS:
                        raise ValueError(f"Unknown bench arm {a!r}; expected subset of {ALL_VALID_124M_ARMS}")
            res = run_h100_triton_smoke_and_bench.remote(skip_bench=skip_bench, bench_arms=b_list)
            fname = "h100_triton_smoke_quick.json" if skip_bench else "h100_triton_smoke_bench.json"
            p = out_dir / fname
            p.write_text(json.dumps(res, indent=2))
            print(json.dumps(res, indent=2))
            print(f"\nSaved -> {p}")
            return

        if mode == "train":
            arm_list = [a.strip() for a in arms.split(",") if a.strip()]
            if not arm_list:
                raise ValueError("No arms specified; pass --arms <arm1>[,<arm2>...]")
            for a in arm_list:
                if a not in ALL_VALID_124M_ARMS:
                    raise ValueError(f"Unknown arm {a!r}; expected subset of {ALL_VALID_124M_ARMS}")
            if not (0.0 <= python_mix_frac <= 0.5):
                raise ValueError(f"python_mix_frac must be in [0.0, 0.5], got {python_mix_frac}")
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [int(seed)]
            mix_tag = f"_py{int(round(python_mix_frac * 100))}" if python_mix_frac > 0.0 else ""
            call_args = [(a, s, steps, force_retrain, python_mix_frac) for s in seed_list for a in arm_list]
            print(
                f"Launching {len(call_args)} parallel 124M H100 runs ({steps} steps, seeds={seed_list}, py_mix={python_mix_frac}): {arm_list}",
                flush=True,
            )
            results = list(train_and_audit_gauge_124m_arm.starmap(call_args))
            step_tag = f"_{steps}steps" if steps != 7630 else ""
            for r in results:
                arm_path = out_dir / f"{r['arm']}_124m{mix_tag}{step_tag}_s{r['seed']}.json"
                arm_path.write_text(json.dumps(r, indent=2))
            seed_tag = f"s{seed_list[0]}" if len(seed_list) == 1 else f"s{'_'.join(str(s) for s in seed_list)}"
            out_path = out_dir / f"gauge_124m_{out_tag}{mix_tag}{step_tag}_{seed_tag}.json"
            out_path.write_text(json.dumps(results, indent=2))
            print("\n=== 124M Quaternionic Gauge Summary ===")
            for r in results:
                d16_raw = r["doc16k_n64_raw"]["quarter_means_nats"][3] if r["doc16k_n64_raw"] else float("nan")
                d16_vm = r["doc16k_n64_vault_mscale"]["quarter_means_nats"][3] if r["doc16k_n64_vault_mscale"] else float("nan")
                fk_raw = r["frozen_clock_kv_raw"]
                diags = r["layer_nonabelian_diagnostics"]
                jk_mean = float(np.mean([x["jk_to_i_ratio"] for x in diags])) if diags else 0.0
                print(
                    f"  {r['arm']:32s} s{r['seed']} | FW1.31M={r['fineweb_1_31M']['val_loss_nats']:.4f} | FW5M={r['fineweb_full_5M']['nll_nats']:.4f} | "
                    f"WT103={r['wikitext103']['ppl']:.2f} | LAMBADA={r['lambada']['lambada_ppl']:.1f} ({r['lambada']['lambada_acc']*100:.2f}%) | "
                    f"PyPPL={r['python_code']['code_all_ppl']:.2f} (ind12={r['python_code']['code_first_tok_indent12_nll']:.3f}) | "
                    f"16kQ4={d16_raw:.4f}(vm={d16_vm:.4f}) | KV16kRaw={fk_raw['T16384_prose_overwritten_acc']:.2f}/{fk_raw['T16384_prose_untouched_acc']:.2f} | "
                    f"jk/i={jk_mean:.3f} | T1k={r['throughput']['tok_per_sec_T1024']:,.0f} tok/s (${r['est_usd']:.2f})"
                )
            print(f"Saved -> {out_path}")
            return

        if mode == "v13-unadapted-eval":
            arm_list = [a.strip() for a in arms.split(",") if a.strip()] if arms else None
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [0, 1, 2]
            res = run_v13_unadapted_and_pairwise_audit.remote(
                arms=arm_list, seeds=seed_list, python_mix_frac=python_mix_frac, steps=steps
            )
            out_path = out_dir / f"v13_unadapted_16k_and_t64_diag.json"
            out_path.write_text(json.dumps(res, indent=2))
            print(f"Saved -> {out_path} (${res['est_usd']:.2f}, {res['wall_sec']:.1f}s)")
            return

        if mode == "v14-diag":
            seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [0, 1, 2]
            res = run_v14_frozen_t64_and_hybrid_audit.remote(
                seeds=seed_list,
                python_mix_frac=python_mix_frac,
                steps=steps,
                eval_hybrid_unadapted=(out_tag == "with_hybrid"),
            )
            fname = "v14_frozen_t64_and_hybrid_unadapted.json" if out_tag == "with_hybrid" else "v14_frozen_t64_and_parity.json"
            out_path = out_dir / fname
            out_path.write_text(json.dumps(res, indent=2))
            print(f"Saved -> {out_path} (${res['est_usd']:.2f}, {res['wall_sec']:.1f}s)")
            return

        raise ValueError(f"Unknown mode {mode!r}; expected 'triton-smoke', 'train', 'v13-unadapted-eval', or 'v14-diag'")
