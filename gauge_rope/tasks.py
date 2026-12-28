"""Pre-registered diagnostic benchmarks for Non-Abelian Helical Gauge Attention (`gauge-rope`).

1. `a5_compose`: Exact 60-element alternating group A_5 word composition (NC^1-complete, non-solvable).
2. `dyck2_stack`: Order-sensitive two-type nested bracket stack-top2 signature tracking with filler.
3. `pole_overwrite`: Single-head (`n_heads=1`) selective multi-key overwrite + untouched retention.
4. `semantic_offset`: Paper-1 variable-dwell bandpass semantic-offset recall regression sanity check.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

CONTENT_VOCAB = 64
QUERY_TOK = 64
OFFSET_BASE_TOK = 65  # 65..72
START_TOK = 73
TOTAL_VOCAB = 80


# ---------------------------------------------------------------------------
# 1. Exact Alternating Group A_5 (60 rotational symmetries of an icosahedron)
# ---------------------------------------------------------------------------


def _is_even_perm(p: Tuple[int, ...]) -> bool:
    inv = 0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                inv += 1
    return (inv % 2) == 0


def _build_a5_table() -> Tuple[List[Tuple[int, ...]], np.ndarray, List[int]]:
    elems = [p for p in itertools.permutations(range(5)) if _is_even_perm(p)]
    assert len(elems) == 60
    idx_map = {p: i for i, p in enumerate(elems)}
    mul = np.empty((60, 60), dtype=np.int64)
    # Left multiplication: (p o q)[i] = p[q[i]]
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            comp = tuple(p[q[k]] for k in range(5))
            mul[i, j] = idx_map[comp]

    # 5 non-commuting generators + identity (index 0)
    gen_perms = [
        (0, 1, 2, 3, 4),  # 0: identity / NOOP
        (1, 2, 0, 3, 4),  # 1: 3-cycle (0 1 2)
        (0, 2, 3, 1, 4),  # 2: 3-cycle (1 2 3)
        (0, 1, 3, 4, 2),  # 3: 3-cycle (2 3 4)
        (1, 2, 3, 4, 0),  # 4: 5-cycle (0 1 2 3 4)
        (4, 0, 1, 2, 3),  # 5: 5-cycle inverse (0 4 3 2 1)
    ]
    gen_ids = [idx_map[p] for p in gen_perms]
    return elems, mul, gen_ids


A5_ELEMS, A5_MUL, A5_GENS = _build_a5_table()
A5_ORDER = 60
A5_IDENTITY = A5_GENS[0]
# Token IDs for A5 moves: 0 = NOOP/filler, 1..5 = 5 non-commuting generators
A5_NUM_MOVES = 6


def _build_a5_double_swap_gens() -> List[int]:
    """5 order-2 double-transposition generators (180-deg rotations) generating all 60 elements of A_5."""
    idx_map = {p: i for i, p in enumerate(A5_ELEMS)}
    gen_perms = [
        (0, 1, 2, 3, 4),  # 0: identity / NOOP
        (1, 0, 3, 2, 4),  # 1: (0 1)(2 3)  order 2
        (2, 3, 0, 1, 4),  # 2: (0 2)(1 3)  order 2
        (0, 2, 1, 4, 3),  # 3: (1 2)(3 4)  order 2
        (3, 1, 4, 0, 2),  # 4: (0 3)(2 4)  order 2
        (4, 2, 1, 3, 0),  # 5: (0 4)(1 2)  order 2
    ]
    return [idx_map[p] for p in gen_perms]


A5_DOUBLE_SWAP_GENS = _build_a5_double_swap_gens()


def generate_a5_double_swap_batch(
    batch_size: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate batch of A_5 composition sequences using strictly order-2 double-transposition generators.

    Matches the order-2 generator structure of `s5_swap` while staying strictly inside rotational A_5 <= SO(3).
    """
    total_steps = n_moves + filler_len
    seq_len = 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)
    xs[:, 0] = START_TOK
    ys[:, 0] = A5_IDENTITY

    for b in range(batch_size):
        moves = rng.integers(1, A5_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            tok_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            tok_arr = moves

        state = A5_IDENTITY
        for t in range(total_steps):
            tok = int(tok_arr[t])
            xs[b, t + 1] = tok
            state = int(A5_MUL[A5_DOUBLE_SWAP_GENS[tok], state])
            ys[b, t + 1] = state

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


def generate_a5_batch(
    batch_size: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate batch of A_5 word composition sequences `[START, tok_1, ..., tok_T]`.

    Returns:
        x: (B, 1 + n_moves + filler_len) long token IDs.
        y: (B, 1 + n_moves + filler_len) exact cumulative A_5 state ID in [0, 59] at every position.
    """
    total_steps = n_moves + filler_len
    seq_len = 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)
    xs[:, 0] = START_TOK
    ys[:, 0] = A5_IDENTITY

    for b in range(batch_size):
        moves = rng.integers(1, A5_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            # Randomly interleave identity/filler bursts between real A_5 moves
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            tok_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            tok_arr = moves

        state = A5_IDENTITY
        for t in range(total_steps):
            tok = int(tok_arr[t])
            xs[b, t + 1] = tok
            state = int(A5_MUL[A5_GENS[tok], state])
            ys[b, t + 1] = state

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# 2. Order-Sensitive Nested Two-Type Stack (`dyck2_stack`)
# ---------------------------------------------------------------------------
# Tokens: 0 = '(', 1 = ')', 2 = '[', 3 = ']', 4..11 = 8 neutral filler tokens
DYCK_OPEN_A = 0
DYCK_CLOSE_A = 1
DYCK_OPEN_B = 2
DYCK_CLOSE_B = 3
DYCK_FILLER_START = 4
DYCK_FILLER_END = 12
# Top-2 stack signature classes (order-sensitive!):
# 0: EMPTY, 1: '(', 2: '[', 3: '((', 4: '([', 5: '[(', 6: '[['
DYCK2_CLASSES = 7


def _stack_top2_class(stack: List[int]) -> int:
    if len(stack) == 0:
        return 0
    if len(stack) == 1:
        return 1 if stack[-1] == 0 else 2
    a, b = stack[-2], stack[-1]
    return 3 + 2 * a + b


def generate_dyck2_batch(
    batch_size: int,
    seq_len: int,
    max_depth: int,
    rng: np.random.Generator,
    filler_prob: float = 0.25,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate order-sensitive Dyck-2 bracket streams with filler bursts.

    Returns:
        x: (B, 1 + seq_len) tokens starting with START_TOK.
        y: (B, 1 + seq_len) top-2 stack signature in [0..6] at every position.
        after_close_mask: (B, 1 + seq_len) bool mask marking positions immediately after a closing
                          bracket that exposes a buried outer bracket (the true non-local test!).
    """
    full_len = 1 + seq_len
    xs = np.empty((batch_size, full_len), dtype=np.int64)
    ys = np.empty((batch_size, full_len), dtype=np.int64)
    after_close = np.zeros((batch_size, full_len), dtype=bool)
    xs[:, 0] = START_TOK
    ys[:, 0] = 0

    for b in range(batch_size):
        stack: List[int] = []
        t = 0
        while t < seq_len:
            if rng.random() < filler_prob:
                # Neutral filler burst (1..4 tokens) leaving stack unchanged
                burst = min(seq_len - t, int(rng.integers(1, 5)))
                ftok = int(rng.integers(DYCK_FILLER_START, DYCK_FILLER_END))
                for _ in range(burst):
                    xs[b, t + 1] = ftok
                    ys[b, t + 1] = _stack_top2_class(stack)
                    t += 1
                continue

            depth = len(stack)
            if depth == 0:
                do_push = True
            elif depth >= max_depth:
                do_push = False
            else:
                do_push = bool(rng.random() < 0.55)

            if do_push:
                btype = int(rng.integers(0, 2))
                stack.append(btype)
                xs[b, t + 1] = DYCK_OPEN_A if btype == 0 else DYCK_OPEN_B
                ys[b, t + 1] = _stack_top2_class(stack)
            else:
                popped = stack.pop()
                xs[b, t + 1] = DYCK_CLOSE_A if popped == 0 else DYCK_CLOSE_B
                ys[b, t + 1] = _stack_top2_class(stack)
                if len(stack) >= 1:
                    after_close[b, t + 1] = True
            t += 1

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(after_close).to(device=device),
    )


# ---------------------------------------------------------------------------
# 3. Single-Head Selective Multi-Key Overwrite (`pole_overwrite`)
# ---------------------------------------------------------------------------


def _distribute_lengths(total_len: int, n_slots: int, rng: np.random.Generator) -> np.ndarray:
    if total_len <= 0:
        return np.zeros(n_slots, dtype=np.int64)
    if n_slots == 1:
        return np.array([total_len], dtype=np.int64)
    cuts = np.sort(rng.integers(0, total_len + 1, size=n_slots - 1))
    return np.diff(np.concatenate(([0], cuts, [total_len])))


def _make_distractor_span(length: int, pool: np.ndarray, mode: str, rng: np.random.Generator) -> List[int]:
    if length <= 0:
        return []
    if mode == "rep":
        out: List[int] = []
        while len(out) < length:
            rem = length - len(out)
            burst = rem if rem <= 8 else int(rng.integers(8, min(28, rem) + 1))
            tok = int(pool[rng.integers(0, len(pool))])
            out.extend([tok] * burst)
        return out[:length]
    elif mode == "nonrep":
        out = []
        prev = -1
        for _ in range(length):
            tok = int(pool[rng.integers(0, len(pool))])
            if tok == prev:
                tok = int(pool[(int(np.where(pool == tok)[0][0]) + 1) % len(pool)])
            out.append(tok)
            prev = tok
        return out
    raise ValueError(f"Unknown distractor mode {mode!r}")


@dataclass
class OverwriteBatch:
    x: torch.Tensor
    y: torch.Tensor
    is_overwritten: torch.Tensor
    stale_vals: List[List[int]]
    q_positions: Optional[torch.Tensor] = None


def generate_pole_overwrite_batch(
    batch_size: int,
    n_updates: int,
    filler_len: int,
    mode: str,
    rng: np.random.Generator,
    n_keys: int = 4,
    query_split: str = "mixed",
    n_queries: int = 1,
    device: str = "cpu",
) -> OverwriteBatch:
    """Single-head selective overwrite: 2 active keys overwritten heavily while 2 untouched keys persist."""
    prefix_len = 2 * n_keys + 2 * n_updates + filler_len
    tail_len = 2 if n_queries == 1 else (3 * n_queries - 1)
    seq_len = prefix_len + tail_len
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, n_queries), dtype=np.int64)
    is_ov = np.zeros((batch_size, n_queries), dtype=bool)
    stale_list: List[List[int]] = []
    all_toks = np.arange(CONTENT_VOCAB)
    half = n_keys // 2

    for b in range(batch_size):
        keys = rng.choice(all_toks, size=n_keys, replace=False)
        init_vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        distractor_pool = np.setdiff1d(all_toks, keys, assume_unique=True)

        active_keys = keys[:half]
        untouched_keys = keys[half:]
        history: Dict[int, List[int]] = {int(k): [int(v)] for k, v in zip(keys, init_vals)}

        seq: List[int] = []
        for idx in rng.permutation(n_keys):
            seq.append(int(keys[idx]))
            seq.append(int(init_vals[idx]))

        update_key_seq: List[int] = []
        if n_updates >= half:
            update_key_seq.extend([int(k) for k in rng.permutation(active_keys)])
            rem = n_updates - half
            if rem > 0:
                update_key_seq.extend([int(active_keys[i]) for i in rng.integers(0, half, size=rem)])
            rng.shuffle(update_key_seq)
        else:
            update_key_seq = [int(active_keys[i]) for i in rng.integers(0, half, size=n_updates)]

        slot_lens = _distribute_lengths(filler_len, max(1, n_updates), rng)
        if n_updates == 0 and filler_len > 0:
            seq.extend(_make_distractor_span(filler_len, distractor_pool, mode, rng))

        for u_idx, uk in enumerate(update_key_seq):
            prev_vals = set(history[uk])
            cand = int(rng.integers(0, CONTENT_VOCAB))
            while cand in prev_vals:
                cand = (cand + 1) % CONTENT_VOCAB
            history[uk].append(cand)
            seq.append(uk)
            seq.append(cand)
            if slot_lens[u_idx] > 0:
                seq.extend(_make_distractor_span(int(slot_lens[u_idx]), distractor_pool, mode, rng))

        if n_queries == 1:
            if query_split == "overwritten":
                choose_ov = True
            elif query_split == "untouched":
                choose_ov = False
            else:
                choose_ov = bool(rng.integers(0, 2) == 0)
            qk = int(active_keys[rng.integers(0, len(active_keys))]) if (choose_ov and len(active_keys) > 0) else int(untouched_keys[rng.integers(0, len(untouched_keys))])
            q_keys = [qk]
        else:
            n_ov = min(n_queries // 2, len(active_keys))
            n_un = min(n_queries - n_ov, len(untouched_keys))
            ov_sel = rng.choice(active_keys, size=n_ov, replace=False)
            un_sel = rng.choice(untouched_keys, size=n_un, replace=False)
            q_keys = [int(k) for k in np.concatenate([ov_sel, un_sel])]
            rng.shuffle(q_keys)

        for qi_pos, qk in enumerate(q_keys):
            seq.append(QUERY_TOK)
            seq.append(qk)
            ys[b, qi_pos] = history[qk][-1]
            is_ov[b, qi_pos] = len(history[qk]) > 1
            if qi_pos < n_queries - 1:
                seq.append(history[qk][-1])
        xs[b] = seq
        stale_list.append(history[q_keys[0]][:-1])

    x_t = torch.from_numpy(xs).to(device=device, dtype=torch.long)
    if n_queries == 1:
        return OverwriteBatch(
            x=x_t,
            y=torch.from_numpy(ys[:, 0]).to(device=device, dtype=torch.long),
            is_overwritten=torch.from_numpy(is_ov[:, 0]).to(device=device),
            stale_vals=stale_list,
            q_positions=None,
        )
    q_pos = torch.tensor([prefix_len + 3 * q + 1 for q in range(n_queries)], device=device, dtype=torch.long)
    return OverwriteBatch(
        x=x_t,
        y=torch.from_numpy(ys).to(device=device, dtype=torch.long),
        is_overwritten=torch.from_numpy(is_ov).to(device=device),
        stale_vals=stale_list,
        q_positions=q_pos,
    )


# ---------------------------------------------------------------------------
# 4. Paper-1 Regression Check: Bandpass Semantic-Offset Recall
# ---------------------------------------------------------------------------


def generate_semantic_offset_batch(
    batch_size: int,
    max_dwell: int,
    rng: np.random.Generator,
    n_states: int = 16,
    allowed_offsets: Tuple[int, ...] = (1, 2, 4, 6, 8),
    fixed_dwell: bool = False,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if fixed_dwell:
        total_tokens = n_states * max_dwell
    else:
        min_tot = n_states
        max_tot = n_states * max_dwell
        low = max(min_tot, int(round(n_states * (1 + max_dwell) * 0.35)))
        high = min(max_tot, int(round(n_states * (1 + max_dwell) * 0.75)))
        total_tokens = int(rng.integers(low, high + 1))

    seq_len = total_tokens + 1
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size,), dtype=np.int64)
    ks = np.empty((batch_size,), dtype=np.int64)
    all_toks = np.arange(CONTENT_VOCAB)

    for b in range(batch_size):
        states = rng.choice(all_toks, size=n_states, replace=False)
        if fixed_dwell:
            dwells = np.full(n_states, max_dwell, dtype=np.int64)
        else:
            extra = _distribute_lengths(total_tokens - n_states, n_states, rng)
            dwells = 1 + extra

        seq: List[int] = []
        for s_tok, dw in zip(states, dwells):
            seq.extend([int(s_tok)] * int(dw))

        k = int(allowed_offsets[rng.integers(0, len(allowed_offsets))])
        seq.append(OFFSET_BASE_TOK + (k - 1))
        xs[b] = seq
        ys[b] = int(states[n_states - 1 - k])
        ks[b] = k

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(ks).to(device=device, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# 5. Composite Moat Benchmark: Non-Abelian A_5 State-Indexed Associative Recall (`a5_mqar_joint`)
# ---------------------------------------------------------------------------
# Tokens (disjoint ranges, zero collisions):
#   0..63   : 64 value tokens
#   64..123 : 60 A_5 state-key tokens (KEY(s) = 64 + s)
#   124..129: 6 A_5 move tokens (124 = NOOP/filler, 125..129 = 5 non-commuting generators)
#   130     : START_CHAIN token
A5_MQAR_KEY_BASE = 64
A5_MQAR_MOVE_BASE = 124
A5_MQAR_START_TOK = 130
A5_MQAR_VOCAB = 136


def generate_a5_mqar_warmup_batch(
    batch_size: int,
    n_keys: int,
    n_queries: int,
    rng: np.random.Generator,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure K-key, Q-query MQAR over the 60 A_5 key tokens (zero state-ID labels, 64-way value targets).

    Sequence: `[KEY(s_1), VAL(v_1), ..., KEY(s_K), VAL(v_K), START, KEY(q_1), ..., KEY(q_Q)]`.
    """
    assert 1 <= n_keys <= A5_ORDER
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + n_queries
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        keys = rng.choice(A5_ORDER, size=n_keys, replace=False)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        for ki in range(n_keys):
            xs[b, 2 * ki] = A5_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = A5_MQAR_START_TOK
        q_idx = rng.choice(n_keys, size=n_queries, replace=(n_queries > n_keys))
        for qi, slot in enumerate(q_idx):
            xs[b, prefix_len + 1 + qi] = A5_MQAR_KEY_BASE + int(keys[slot])
            ys[b, prefix_len + 1 + qi] = int(vals[slot])
    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


def generate_a5_mqar_joint_batch(
    batch_size: int,
    n_keys: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate composite A_5 + lossless KV associative recall sequences.

    Sequence: `[KEY(s_1), VAL(v_1), ..., KEY(s_K), VAL(v_K), START, move_1, ..., move_L]`
    where `(s_1..s_K)` are K distinct random A_5 states bound to fresh random values `v_i in [0..63]`,
    and the move sequence starts from `START` (`s_0 = A5_IDENTITY`), updates
    `s_t = g(move_t) * s_{t-1}`, and ends at `s_final` guaranteed to belong to `{s_1..s_K}`
    (uniformly across all K prefix slots — zero positional bias).

    Supervision (`y_seq`, `final_y`): pure 64-way value retrieval at every move position whose
    cumulative A_5 state hits one of the K prefix keys (guaranteed hit at the final position).
    Zero state-ID auxiliary labels!
    """
    assert 1 <= n_keys <= A5_ORDER
    assert n_moves >= 1 and filler_len >= 0
    total_steps = n_moves + filler_len
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    final_y = np.empty((batch_size,), dtype=np.int64)

    for b in range(batch_size):
        moves = rng.integers(1, A5_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            move_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            move_arr = moves

        states = np.empty(total_steps, dtype=np.int64)
        st = A5_IDENTITY
        for t in range(total_steps):
            st = int(A5_MUL[A5_GENS[int(move_arr[t])], st])
            states[t] = st
        s_final = int(states[-1])

        # Build K distinct A_5 keys guaranteed to include s_final at a uniformly random prefix slot
        other_pool = np.delete(np.arange(A5_ORDER, dtype=np.int64), s_final)
        other_keys = rng.choice(other_pool, size=n_keys - 1, replace=False)
        keys = np.concatenate([np.array([s_final], dtype=np.int64), other_keys])
        rng.shuffle(keys)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        kv_map = {int(k): int(v) for k, v in zip(keys, vals)}

        for ki in range(n_keys):
            xs[b, 2 * ki] = A5_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = A5_MQAR_START_TOK
        xs[b, prefix_len + 1 :] = A5_MQAR_MOVE_BASE + move_arr

        for t in range(total_steps):
            s_t = int(states[t])
            if s_t in kv_map:
                ys[b, prefix_len + 1 + t] = kv_map[s_t]
        final_y[b] = kv_map[s_final]

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(final_y).to(device=device, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# 6. Non-Icosahedral Octahedral Group S_4 (24 Elements, Pure 2-Register Swaps + MQAR)
# ---------------------------------------------------------------------------


def _build_s4_table() -> Tuple[List[Tuple[int, ...]], np.ndarray, List[int]]:
    elems = list(itertools.permutations(range(4)))
    assert len(elems) == 24
    idx_map = {p: i for i, p in enumerate(elems)}
    mul = np.empty((24, 24), dtype=np.int64)
    # Left multiplication: (p o q)[k] = p[q[k]]
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            comp = tuple(p[q[k]] for k in range(4))
            mul[i, j] = idx_map[comp]

    # 0 = NOOP/identity, 1..6 = ALL 6 pairwise order-2 register swaps
    gen_perms = [
        (0, 1, 2, 3),  # 0: identity / NOOP
        (1, 0, 2, 3),  # 1: swap (0, 1)
        (2, 1, 0, 3),  # 2: swap (0, 2)
        (3, 1, 2, 0),  # 3: swap (0, 3)
        (0, 2, 1, 3),  # 4: swap (1, 2)
        (0, 3, 2, 1),  # 5: swap (1, 3)
        (0, 1, 3, 2),  # 6: swap (2, 3)
    ]
    gen_ids = [idx_map[p] for p in gen_perms]
    return elems, mul, gen_ids


S4_ELEMS, S4_MUL, S4_GENS = _build_s4_table()
S4_ORDER = 24
S4_IDENTITY = S4_GENS[0]
S4_NUM_MOVES = 7  # 0 = NOOP/filler, 1..6 = 6 pairwise register swaps

# Disjoint vocab for s4_swap_mqar:
#   0..63  : 64 value tokens
#   64..87 : 24 S_4 state-key tokens (KEY(s) = 64 + s)
#   88..94 : 7 swap/NOOP move tokens (88 = NOOP, 89..94 = 6 pairwise swaps)
#   95     : START_CHAIN token
S4_MQAR_KEY_BASE = 64
S4_MQAR_MOVE_BASE = 88
S4_MQAR_START_TOK = 95
S4_MQAR_VOCAB = 104


def generate_s4_mqar_warmup_batch(
    batch_size: int,
    n_keys: int,
    n_queries: int,
    rng: np.random.Generator,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure K-key, Q-query MQAR over the 24 S_4 key tokens (zero state-ID labels, 64-way value targets)."""
    assert 1 <= n_keys <= S4_ORDER
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + n_queries
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        keys = rng.choice(S4_ORDER, size=n_keys, replace=False)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        for ki in range(n_keys):
            xs[b, 2 * ki] = S4_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = S4_MQAR_START_TOK
        q_idx = rng.choice(n_keys, size=n_queries, replace=(n_queries > n_keys))
        for qi, slot in enumerate(q_idx):
            xs[b, prefix_len + 1 + qi] = S4_MQAR_KEY_BASE + int(keys[slot])
            ys[b, prefix_len + 1 + qi] = int(vals[slot])
    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


def generate_s4_mqar_joint_batch(
    batch_size: int,
    n_keys: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate composite S_4 pure 2-register swap + lossless KV associative recall sequences.

    Pure 64-way value supervision at every move hitting one of the K prefix keys (guaranteed hit at final step).
    Zero state-ID auxiliary labels!
    """
    assert 1 <= n_keys <= S4_ORDER
    assert n_moves >= 1 and filler_len >= 0
    total_steps = n_moves + filler_len
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    final_y = np.empty((batch_size,), dtype=np.int64)

    for b in range(batch_size):
        moves = rng.integers(1, S4_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            move_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            move_arr = moves

        states = np.empty(total_steps, dtype=np.int64)
        st = S4_IDENTITY
        for t in range(total_steps):
            st = int(S4_MUL[S4_GENS[int(move_arr[t])], st])
            states[t] = st
        s_final = int(states[-1])

        other_pool = np.delete(np.arange(S4_ORDER, dtype=np.int64), s_final)
        other_keys = rng.choice(other_pool, size=n_keys - 1, replace=False)
        keys = np.concatenate([np.array([s_final], dtype=np.int64), other_keys])
        rng.shuffle(keys)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        kv_map = {int(k): int(v) for k, v in zip(keys, vals)}

        for ki in range(n_keys):
            xs[b, 2 * ki] = S4_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = S4_MQAR_START_TOK
        xs[b, prefix_len + 1 :] = S4_MQAR_MOVE_BASE + move_arr

        for t in range(total_steps):
            s_t = int(states[t])
            if s_t in kv_map:
                ys[b, prefix_len + 1 + t] = kv_map[s_t]
        final_y[b] = kv_map[s_final]

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(final_y).to(device=device, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# 7. Non-SO(3) Full 5-Register Variable Swaps S_5 (120 Elements, NC^1-Complete)
# ---------------------------------------------------------------------------


def _build_s5_table() -> Tuple[List[Tuple[int, ...]], np.ndarray, List[int]]:
    elems = list(itertools.permutations(range(5)))
    assert len(elems) == 120
    idx_map = {p: i for i, p in enumerate(elems)}
    mul = np.empty((120, 120), dtype=np.int64)
    # Left multiplication: (p o q)[k] = p[q[k]]
    for i, p in enumerate(elems):
        for j, q in enumerate(elems):
            comp = tuple(p[q[k]] for k in range(5))
            mul[i, j] = idx_map[comp]

    # 0 = NOOP/identity, 1..5 = 5 order-2 cyclic-adjacent variable swaps generating all 120 elements of S_5
    gen_perms = [
        (0, 1, 2, 3, 4),  # 0: identity / NOOP
        (1, 0, 2, 3, 4),  # 1: swap (0, 1)
        (0, 2, 1, 3, 4),  # 2: swap (1, 2)
        (0, 1, 3, 2, 4),  # 3: swap (2, 3)
        (0, 1, 2, 4, 3),  # 4: swap (3, 4)
        (4, 1, 2, 3, 0),  # 5: swap (0, 4)
    ]
    gen_ids = [idx_map[p] for p in gen_perms]
    return elems, mul, gen_ids


S5_ELEMS, S5_MUL, S5_GENS = _build_s5_table()
S5_ORDER = 120
S5_IDENTITY = S5_GENS[0]
S5_NUM_MOVES = 6  # 0 = NOOP/filler, 1..5 = 5 order-2 swaps


def generate_s5_batch(
    batch_size: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate batch of full S_5 5-register swap sequences `[START, tok_1, ..., tok_T]`.

    Returns:
        x: (B, 1 + n_moves + filler_len) long token IDs (reusing TOTAL_VOCAB=80, START_TOK=73, moves 0..5).
        y: (B, 1 + n_moves + filler_len) exact cumulative S_5 state ID in [0, 119] at every position.
    """
    total_steps = n_moves + filler_len
    seq_len = 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.empty((batch_size, seq_len), dtype=np.int64)
    xs[:, 0] = START_TOK
    ys[:, 0] = S5_IDENTITY

    for b in range(batch_size):
        moves = rng.integers(1, S5_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            tok_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            tok_arr = moves

        state = S5_IDENTITY
        for t in range(total_steps):
            tok = int(tok_arr[t])
            xs[b, t + 1] = tok
            state = int(S5_MUL[S5_GENS[tok], state])
            ys[b, t + 1] = state

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


# Disjoint vocab for s5_swap_mqar (composite S_5 5-register swaps + lossless KV recall up to K=60):
#   0..63   : 64 value tokens
#   64..183 : 120 S_5 state-key tokens (KEY(s) = 64 + s)
#   184..189: 6 S_5 swap/NOOP move tokens (184 = NOOP, 185..189 = 5 adjacent/cyclic swaps)
#   190     : START_CHAIN token
S5_MQAR_KEY_BASE = 64
S5_MQAR_MOVE_BASE = 184
S5_MQAR_START_TOK = 190
S5_MQAR_VOCAB = 192


def generate_s5_mqar_warmup_batch(
    batch_size: int,
    n_keys: int,
    n_queries: int,
    rng: np.random.Generator,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure K-key, Q-query MQAR over the 120 S_5 key tokens (zero state-ID labels, 64-way value targets)."""
    assert 1 <= n_keys <= S5_ORDER
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + n_queries
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        keys = rng.choice(S5_ORDER, size=n_keys, replace=False)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        for ki in range(n_keys):
            xs[b, 2 * ki] = S5_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = S5_MQAR_START_TOK
        q_idx = rng.choice(n_keys, size=n_queries, replace=(n_queries > n_keys))
        for qi, slot in enumerate(q_idx):
            xs[b, prefix_len + 1 + qi] = S5_MQAR_KEY_BASE + int(keys[slot])
            ys[b, prefix_len + 1 + qi] = int(vals[slot])
    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
    )


def generate_s5_mqar_joint_batch(
    batch_size: int,
    n_keys: int,
    n_moves: int,
    rng: np.random.Generator,
    filler_len: int = 0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate composite S_5 5-register swap + lossless KV associative recall sequences (K <= 120).

    Pure 64-way value supervision at every move hitting one of the K prefix keys (guaranteed hit at final step).
    Zero state-ID auxiliary labels!
    """
    assert 1 <= n_keys <= S5_ORDER
    assert n_moves >= 1 and filler_len >= 0
    total_steps = n_moves + filler_len
    prefix_len = 2 * n_keys
    seq_len = prefix_len + 1 + total_steps
    xs = np.empty((batch_size, seq_len), dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    final_y = np.empty((batch_size,), dtype=np.int64)

    for b in range(batch_size):
        moves = rng.integers(1, S5_NUM_MOVES, size=n_moves)
        if filler_len > 0:
            slot_lens = _distribute_lengths(filler_len, n_moves + 1, rng)
            toks: List[int] = [0] * int(slot_lens[0])
            for mi in range(n_moves):
                toks.append(int(moves[mi]))
                if slot_lens[mi + 1] > 0:
                    toks.extend([0] * int(slot_lens[mi + 1]))
            move_arr = np.array(toks[:total_steps], dtype=np.int64)
        else:
            move_arr = moves

        states = np.empty(total_steps, dtype=np.int64)
        st = S5_IDENTITY
        for t in range(total_steps):
            st = int(S5_MUL[S5_GENS[int(move_arr[t])], st])
            states[t] = st
        s_final = int(states[-1])

        other_pool = np.delete(np.arange(S5_ORDER, dtype=np.int64), s_final)
        other_keys = rng.choice(other_pool, size=n_keys - 1, replace=False)
        keys = np.concatenate([np.array([s_final], dtype=np.int64), other_keys])
        rng.shuffle(keys)
        vals = rng.integers(0, CONTENT_VOCAB, size=n_keys)
        kv_map = {int(k): int(v) for k, v in zip(keys, vals)}

        for ki in range(n_keys):
            xs[b, 2 * ki] = S5_MQAR_KEY_BASE + int(keys[ki])
            xs[b, 2 * ki + 1] = int(vals[ki])
        xs[b, prefix_len] = S5_MQAR_START_TOK
        xs[b, prefix_len + 1 :] = S5_MQAR_MOVE_BASE + move_arr

        for t in range(total_steps):
            s_t = int(states[t])
            if s_t in kv_map:
                ys[b, prefix_len + 1 + t] = kv_map[s_t]
        final_y[b] = kv_map[s_final]

    return (
        torch.from_numpy(xs).to(device=device, dtype=torch.long),
        torch.from_numpy(ys).to(device=device, dtype=torch.long),
        torch.from_numpy(final_y).to(device=device, dtype=torch.long),
    )


if __name__ == "__main__":
    pass
