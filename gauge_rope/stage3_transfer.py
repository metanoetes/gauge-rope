"""Stage 3 Real-BPE 124M Stateful Transfer Benchmark Suites (`py_a5_pure`, `py_a5_dict`, `english_a5`).

100% unmodified GPT-2 BPE vocabulary (50,304 tokens), zero new tokens, zero chain-of-thought leakage,
and strict `T <= 1024` token budget up to `L_eval = 192` moves so `standard_rope_124m` has zero RoPE wrap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# 1. Exact A5 Group Algebra (Order 60, Simple Non-Abelian, NC1-Complete)
# ---------------------------------------------------------------------------

# 5-element tuple permutations applied on the left: next_state[i] = cur_state[perm[i]]
# Equivalently, `perm` maps slot i <- old slot perm[i]. All 5 generators are even permutations in A_5!
A5_GENERATORS: Tuple[Tuple[int, int, int, int, int], ...] = (
    (1, 2, 0, 3, 4),  # 0: 3-cycle (0 1 2)
    (0, 2, 3, 1, 4),  # 1: 3-cycle (1 2 3)
    (0, 1, 3, 4, 2),  # 2: 3-cycle (2 3 4)
    (1, 2, 3, 4, 0),  # 3: 5-cycle (0 1 2 3 4)
    (4, 0, 1, 2, 3),  # 4: 5-cycle (4 3 2 1 0)
)
A5_IDENTITY: Tuple[int, int, int, int, int] = (0, 1, 2, 3, 4)


def compose_perm(p_new: Tuple[int, ...], p_cur: Tuple[int, ...]) -> Tuple[int, ...]:
    """Left-apply permutation `p_new` to current state tuple `p_cur`: out[i] = p_cur[p_new[i]]."""
    return tuple(p_cur[idx] for idx in p_new)


def _build_a5_table() -> Tuple[
    List[Tuple[int, int, int, int, int]],
    Dict[Tuple[int, int, int, int, int], int],
    np.ndarray,
]:
    """Enumerate all 60 elements of A_5 via BFS from identity and build exact 60 x 6 transition table (5 gens + NOOP)."""
    states: List[Tuple[int, int, int, int, int]] = [A5_IDENTITY]
    state_to_id: Dict[Tuple[int, int, int, int, int], int] = {A5_IDENTITY: 0}
    head = 0
    while head < len(states):
        cur = states[head]
        head += 1
        for gen in A5_GENERATORS:
            nxt = compose_perm(gen, cur)
            if nxt not in state_to_id:
                state_to_id[nxt] = len(states)
                states.append(nxt)
    assert len(states) == 60, f"Expected |A_5|=60, got {len(states)}"

    # Transition table: trans[cur_id, move_id] -> next_id; move_id 5 = identity NOOP
    trans = np.zeros((60, 6), dtype=np.int64)
    for sid, st in enumerate(states):
        for gid, gen in enumerate(A5_GENERATORS):
            trans[sid, gid] = state_to_id[compose_perm(gen, st)]
        trans[sid, 5] = sid
    return states, state_to_id, trans


A5_STATES, A5_STATE_TO_ID, A5_TRANS = _build_a5_table()
# For each A_5 state id, slot 0 holds element A5_STATES[sid][0] in {0, 1, 2, 3, 4}
A5_SLOT0 = np.array([st[0] for st in A5_STATES], dtype=np.int64)


# ---------------------------------------------------------------------------
# 2. Disjoint Verified Single-Token GPT-2 BPE Word Pools (60 State Keys + 64 Values)
# ---------------------------------------------------------------------------

# 60 distinct single-token space-prefixed GPT-2 BPE words for A_5 states / dict keys
A5_STATE_WORDS: Tuple[str, ...] = (
    "gold", "silver", "ruby", "amber", "pearl", "iron", "steel", "bronze",
    "copper", "stone", "glass", "wood", "clay", "sand", "salt", "mint",
    "sage", "pine", "oak", "ash", "moss", "rose", "plum", "pear",
    "fig", "lime", "date", "wolf", "bear", "deer", "fox", "hawk",
    "owl", "crow", "duck", "frog", "fish", "crab", "seal", "whale",
    "lion", "star", "moon", "sun", "wind", "rain", "snow", "mist",
    "fire", "wave", "peak", "cave", "lake", "hill", "road", "gate",
    "bell", "ring", "coin", "book",
)

# 64 completely disjoint single-token space-prefixed GPT-2 BPE words for dynamic dict values & English items
VALUE_POOL_WORDS: Tuple[str, ...] = (
    "lamp", "drum", "mask", "helm", "flag", "ship", "cart", "tent",
    "mill", "well", "wall", "arch", "blue", "red", "green", "pink",
    "gray", "black", "white", "cyan", "east", "west", "north", "south",
    "dawn", "dusk", "noon", "night", "king", "queen", "lord", "monk",
    "chef", "bolt", "gear", "cord", "rope", "wire", "pipe", "tile",
    "disk", "seed", "root", "leaf", "bark", "stem", "bud", "cone",
    "cake", "soup", "rice", "corn", "oats", "bean", "milk", "tea",
    "silk", "wool", "felt", "lace", "yarn", "coat", "boot", "hat",
)

# Concise valid Python move statements (3 tokens each, 2 for pass -> L=192 fits easily <= 724 tokens!)
PY_PREFIX_STR = "s = (0, 1, 2, 3, 4)\n"
PY_MOVE_STRS: Tuple[str, ...] = (
    "rot()\n",   # 0: (0 1 2)
    "spin()\n",  # 1: (1 2 3)
    "turn()\n",  # 2: (2 3 4)
    "roll()\n",  # 3: (0 1 2 3 4)
    "step()\n",  # 4: (4 3 2 1 0)
    "pass\n",    # 5: identity NOOP
)

# Natural-English 5-entity A_5 moves (3-5 tokens each -> L=192 fits strictly <= 1024 tokens!)
ENG_MOVE_STRS: Tuple[str, ...] = (
    " Shift A B C.",  # 0: (0 1 2)
    " Shift B C D.",  # 1: (1 2 3)
    " Shift C D E.",  # 2: (2 3 4)
    " Cycle left.",    # 3: (0 1 2 3 4)
    " Cycle right.",   # 4: (4 3 2 1 0)
    " Wait.",          # 5: identity NOOP
)

# Concise natural-English single-verb A_5 moves for `english_a5_ledger` (exact 2 tokens [' Verb', '.'] -> K=32 + L=192 + FineWeb distractors <= 1024!)
ENG_LEDGER_MOVE_STRS: Tuple[str, ...] = (
    " Twist.",  # 0: (0 1 2)
    " Flip.",   # 1: (1 2 3)
    " Spin.",   # 2: (2 3 4)
    " Turn.",   # 3: (0 1 2 3 4)
    " Shift.",  # 4: (4 3 2 1 0)
    " Wait.",   # 5: identity NOOP
)

# Short natural-English distractor clauses (neutral prose; zero overlap with entity names or item words!)
ENG_DISTRACTORS: Tuple[str, ...] = (
    " The room stays quiet.",
    " Outside the wind blows.",
    " Nobody speaks yet.",
    " A clock ticks softly.",
    " Everyone watches closely.",
    " The lights stay dim.",
    " Time moves on.",
    " Nothing else happens.",
)


@dataclass(frozen=True)
class Stage3TokenBundle:
    """Pre-tokenized GPT-2 BPE lookup tables for zero-overhead Stage 3 batch construction."""

    eot_id: int
    state_target_ids: np.ndarray     # (60,) single-token IDs for " " + A5_STATE_WORDS[i]
    value_target_ids: np.ndarray     # (64,) single-token IDs for " " + VALUE_POOL_WORDS[i]
    py_prefix_ids: Tuple[int, ...]
    py_move_ids: Tuple[Tuple[int, ...], ...]
    eng_move_ids: Tuple[Tuple[int, ...], ...]
    eng_distractor_ids: Tuple[Tuple[int, ...], ...]
    # Pre-tokenized dict pieces: d_open + key_i + colon_space + val_j + comma_space ... + d_close
    dict_open_ids: Tuple[int, ...]
    dict_close_ids: Tuple[int, ...]
    dict_comma_ids: Tuple[int, ...]
    dict_colon_ids: Tuple[int, ...]
    dict_key_first_ids: Tuple[Tuple[int, ...], ...]
    dict_key_next_ids: Tuple[Tuple[int, ...], ...]
    # Pre-tokenized English binding pieces: "Alice:" + val0 + ", Bob:" + val1 + ... + "."
    eng_slot_prefixes: Tuple[Tuple[int, ...], ...]
    eng_period_ids: Tuple[int, ...]
    # Pre-tokenized English prose ledger pieces: "Code:" + " k0" + " is" + " v0" + "," ... + "."
    eng_ledger_move_ids: Tuple[Tuple[int, ...], ...]
    ledger_open_ids: Tuple[int, ...]
    ledger_is_ids: Tuple[int, ...]
    ledger_comma_ids: Tuple[int, ...]
    ledger_close_ids: Tuple[int, ...]


def build_stage3_token_bundle(enc: Any) -> Stage3TokenBundle:
    """Verify exact single-token BPE roundtrip and zero cross-boundary merges for all Stage 3 suites."""
    assert len(A5_STATE_WORDS) == 60
    assert len(VALUE_POOL_WORDS) == 64
    assert set(A5_STATE_WORDS).isdisjoint(set(VALUE_POOL_WORDS))

    state_tids = []
    for w in A5_STATE_WORDS:
        ids = enc.encode_ordinary(" " + w)
        if len(ids) != 1:
            raise ValueError(f"State word {w!r} is not single-token with leading space: {ids}")
        state_tids.append(ids[0])
    assert len(set(state_tids)) == 60

    val_tids = []
    for w in VALUE_POOL_WORDS:
        ids = enc.encode_ordinary(" " + w)
        if len(ids) != 1:
            raise ValueError(f"Value word {w!r} is not single-token with leading space: {ids}")
        val_tids.append(ids[0])
    assert len(set(val_tids)) == 64
    assert set(state_tids).isdisjoint(set(val_tids))

    py_pref = tuple(enc.encode_ordinary(PY_PREFIX_STR))
    py_moves = tuple(tuple(enc.encode_ordinary(m)) for m in PY_MOVE_STRS)
    eng_moves = tuple(tuple(enc.encode_ordinary(m)) for m in ENG_MOVE_STRS)
    eng_ledger_moves = tuple(tuple(enc.encode_ordinary(m)) for m in ENG_LEDGER_MOVE_STRS)
    eng_dist = tuple(tuple(enc.encode_ordinary(d)) for d in ENG_DISTRACTORS)

    # Verify Python move concatenation matches token-by-token concatenation (zero BPE boundary merging!)
    py_sample_str = PY_PREFIX_STR + "".join(PY_MOVE_STRS) + "".join(reversed(PY_MOVE_STRS))
    py_sample_tok = list(py_pref) + [t for m in py_moves for t in m] + [t for m in reversed(py_moves) for t in m]
    assert enc.encode_ordinary(py_sample_str) == py_sample_tok, "Python move BPE boundary merge detected!"

    # Verify English move + distractor concatenation has zero boundary merging!
    eng_head_str = (
        f"Alice: {VALUE_POOL_WORDS[0]}, Bob: {VALUE_POOL_WORDS[1]}, "
        f"Carol: {VALUE_POOL_WORDS[2]}, Dave: {VALUE_POOL_WORDS[3]}, Eve: {VALUE_POOL_WORDS[4]}."
    )
    eng_sample_str = eng_head_str + "".join(ENG_MOVE_STRS) + "".join(ENG_DISTRACTORS[:2])
    eng_slot_prefs = (
        tuple(enc.encode_ordinary("Alice:")),
        tuple(enc.encode_ordinary(", Bob:")),
        tuple(enc.encode_ordinary(", Carol:")),
        tuple(enc.encode_ordinary(", Dave:")),
        tuple(enc.encode_ordinary(", Eve:")),
    )
    eng_period = tuple(enc.encode_ordinary("."))
    eng_head_tok: List[int] = []
    for si in range(5):
        eng_head_tok.extend(eng_slot_prefs[si])
        eng_head_tok.append(val_tids[si])
    eng_head_tok.extend(eng_period)
    assert enc.encode_ordinary(eng_head_str) == eng_head_tok, "English prefix BPE boundary merge detected!"
    eng_sample_tok = (
        eng_head_tok
        + [t for m in eng_moves for t in m]
        + [t for d in eng_dist[:2] for t in d]
    )
    assert enc.encode_ordinary(eng_sample_str) == eng_sample_tok, "English move BPE boundary merge detected!"

    dict_open = tuple(enc.encode_ordinary("d = {"))
    dict_close = tuple(enc.encode_ordinary("}\n"))
    dict_comma = tuple(enc.encode_ordinary(","))
    dict_colon = tuple(enc.encode_ordinary(":"))
    key_first = tuple(tuple(enc.encode_ordinary(w)) for w in A5_STATE_WORDS)
    key_next = tuple(tuple(enc.encode_ordinary(" " + w)) for w in A5_STATE_WORDS)

    # Verify dict assembly matches exact BPE encoding
    d_str = "d = {" + ", ".join(f"{A5_STATE_WORDS[i]}: {VALUE_POOL_WORDS[i]}" for i in range(4)) + "}\n"
    d_tok = list(dict_open)
    for i in range(4):
        if i > 0:
            d_tok.extend(dict_comma)
            d_tok.extend(key_next[i])
        else:
            d_tok.extend(key_first[i])
        d_tok.extend(dict_colon)
        d_tok.append(val_tids[i])
    d_tok.extend(dict_close)
    assert enc.encode_ordinary(d_str) == d_tok, "Python dict BPE boundary merge detected!"

    ledger_open = tuple(enc.encode_ordinary("Code:"))
    ledger_is = tuple(enc.encode_ordinary(" is"))
    ledger_comma = tuple(enc.encode_ordinary(","))
    ledger_close = tuple(enc.encode_ordinary("."))
    led_str = (
        "Code:"
        + ",".join(f" {A5_STATE_WORDS[i]} is {VALUE_POOL_WORDS[i]}" for i in range(4))
        + "."
        + "".join(ENG_LEDGER_MOVE_STRS)
        + "".join(ENG_DISTRACTORS[:2])
    )
    led_tok = list(ledger_open)
    for i in range(4):
        if i > 0:
            led_tok.extend(ledger_comma)
        led_tok.append(state_tids[i])
        led_tok.extend(ledger_is)
        led_tok.append(val_tids[i])
    led_tok.extend(ledger_close)
    for m in eng_ledger_moves:
        led_tok.extend(m)
    for d in eng_dist[:2]:
        led_tok.extend(d)
    assert enc.encode_ordinary(led_str) == led_tok, "English ledger BPE boundary merge detected!"

    return Stage3TokenBundle(
        eot_id=int(enc.eot_token),
        state_target_ids=np.asarray(state_tids, dtype=np.int64),
        value_target_ids=np.asarray(val_tids, dtype=np.int64),
        py_prefix_ids=py_pref,
        py_move_ids=py_moves,
        eng_move_ids=eng_moves,
        eng_distractor_ids=eng_dist,
        dict_open_ids=dict_open,
        dict_close_ids=dict_close,
        dict_comma_ids=dict_comma,
        dict_colon_ids=dict_colon,
        dict_key_first_ids=key_first,
        dict_key_next_ids=key_next,
        eng_slot_prefixes=eng_slot_prefs,
        eng_period_ids=eng_period,
        eng_ledger_move_ids=eng_ledger_moves,
        ledger_open_ids=ledger_open,
        ledger_is_ids=ledger_is,
        ledger_comma_ids=ledger_comma,
        ledger_close_ids=ledger_close,
    )


# ---------------------------------------------------------------------------
# 3. Deterministic Batch Builders (Zero Leakage, Strict T <= 1024)
# ---------------------------------------------------------------------------

VALID_STAGE3_SUITES = ("py_a5_pure", "py_a5_dict", "english_a5", "english_a5_ledger")


@dataclass
class Stage3Batch:
    x: torch.Tensor                  # (B, T) int64 input token IDs (right-padded with eot_id)
    y: torch.Tensor                  # (B, T) int64 supervised targets (-100 except at supervised move boundaries)
    final_pos: torch.Tensor          # (B,) int64 index of final move boundary pos(L)
    final_target: torch.Tensor       # (B,) int64 exact single-token GPT-2 BPE target at pos(L)
    init_target: torch.Tensor        # (B,) int64 COPY_INIT sanity target (target at identity state s_0)
    last_move_id: torch.Tensor       # (B,) int64 last move id in {0..5} (for LAST_MOVE_UNIGRAM floor)
    valid_pool_ids: np.ndarray       # (B, P) int64 per-example valid in-context candidate IDs (for diagnostic in-pool acc)


def _sample_move_sequence(
    rng: np.random.Generator,
    n_moves: int,
    noop_prob: float,
    noop_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `n_moves` moves (in {0..5}) and compute exact A_5 state trajectory `states[0..n_moves]`."""
    if noop_only:
        moves = np.full((n_moves,), 5, dtype=np.int64)
    else:
        moves = rng.integers(0, 5, size=n_moves, dtype=np.int64)
        if noop_prob > 0.0 and n_moves > 1:
            is_noop = rng.random(n_moves) < noop_prob
            # Ensure at least one real A_5 move so sequence isn't degenerate
            if is_noop.all():
                is_noop[int(rng.integers(0, n_moves))] = False
            moves[is_noop] = 5
    states = np.zeros((n_moves + 1,), dtype=np.int64)
    cur = 0
    for t in range(n_moves):
        cur = int(A5_TRANS[cur, int(moves[t])])
        states[t + 1] = cur
    return moves, states


def generate_stage3_batch(
    suite: str,
    bundle: Stage3TokenBundle,
    batch_size: int,
    l_min: int,
    l_max: int,
    rng: np.random.Generator,
    noop_prob: float = 0.12,
    dict_k: int = 16,
    distractor_prob: float = 0.15,
    noop_only: bool = False,
    noop_episode_prob: float = 0.0,
    max_seq_len: int = 1024,
    pad_to_len: Optional[int] = None,
    device: str = "cpu",
    fineweb_distractors: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Stage3Batch:
    """Build a leak-free, strictly causal, strictly `T <= max_seq_len` BPE batch for Stage 3."""
    if suite not in VALID_STAGE3_SUITES:
        raise ValueError(f"Unknown Stage 3 suite {suite!r}; expected one of {VALID_STAGE3_SUITES}")
    if l_min < 1 or l_max < l_min:
        raise ValueError(f"Invalid move range [{l_min}, {l_max}]")

    seq_tokens: List[List[int]] = []
    seq_targets: List[List[int]] = []
    final_pos_list: List[int] = []
    final_tgt_list: List[int] = []
    init_tgt_list: List[int] = []
    last_move_list: List[int] = []
    pool_rows: List[np.ndarray] = []

    dist_bank = fineweb_distractors if (fineweb_distractors is not None and len(fineweb_distractors) > 0) else bundle.eng_distractor_ids

    for _ in range(batch_size):
        n_moves = int(rng.integers(l_min, l_max + 1)) if l_max > l_min else int(l_min)
        ep_noop_only = bool(noop_only or (noop_episode_prob > 0.0 and rng.random() < noop_episode_prob))
        moves, states = _sample_move_sequence(rng, n_moves=n_moves, noop_prob=noop_prob, noop_only=ep_noop_only)
        final_state = int(states[-1])

        toks: List[int] = []
        tgts: List[int] = []

        if suite == "py_a5_pure":
            toks.extend(bundle.py_prefix_ids)
            tgts.extend([-100] * len(bundle.py_prefix_ids))
            for t in range(n_moves):
                m_toks = bundle.py_move_ids[int(moves[t])]
                toks.extend(m_toks)
                tgts.extend([-100] * (len(m_toks) - 1))
                tgts.append(int(bundle.state_target_ids[int(states[t + 1])]))
            f_pos = len(toks) - 1
            f_tgt = int(bundle.state_target_ids[final_state])
            i_tgt = int(bundle.state_target_ids[0])
            pool = bundle.state_target_ids.copy()

        elif suite == "py_a5_dict":
            if not (2 <= dict_k <= 60):
                raise ValueError(f"dict_k must be in [2, 60], got {dict_k}")
            must_include = {final_state}
            if ep_noop_only:
                must_include.add(0)
            others = [s for s in range(60) if s not in must_include]
            chosen_others = rng.choice(others, size=dict_k - len(must_include), replace=False).tolist()
            keys = list(must_include) + chosen_others
            rng.shuffle(keys)
            val_indices = rng.choice(len(bundle.value_target_ids), size=dict_k, replace=False)
            state_to_val_tid = {int(k): int(bundle.value_target_ids[int(vi)]) for k, vi in zip(keys, val_indices)}

            toks.extend(bundle.dict_open_ids)
            for ki, k_state in enumerate(keys):
                if ki > 0:
                    toks.extend(bundle.dict_comma_ids)
                    toks.extend(bundle.dict_key_next_ids[k_state])
                else:
                    toks.extend(bundle.dict_key_first_ids[k_state])
                toks.extend(bundle.dict_colon_ids)
                toks.append(state_to_val_tid[k_state])
            toks.extend(bundle.dict_close_ids)
            toks.extend(bundle.py_prefix_ids)
            tgts.extend([-100] * len(toks))

            for t in range(n_moves):
                m_toks = bundle.py_move_ids[int(moves[t])]
                toks.extend(m_toks)
                tgts.extend([-100] * (len(m_toks) - 1))
                st = int(states[t + 1])
                tgts.append(state_to_val_tid[st] if st in state_to_val_tid else -100)

            f_pos = len(toks) - 1
            f_tgt = state_to_val_tid[final_state]
            i_tgt = state_to_val_tid.get(0, int(bundle.value_target_ids[int(val_indices[0])]))
            pool = np.asarray([state_to_val_tid[k] for k in keys], dtype=np.int64)

        elif suite == "english_a5_ledger":
            if not (2 <= dict_k <= 60):
                raise ValueError(f"dict_k must be in [2, 60], got {dict_k}")
            must_include = {final_state}
            if ep_noop_only:
                must_include.add(0)
            others = [s for s in range(60) if s not in must_include]
            chosen_others = rng.choice(others, size=dict_k - len(must_include), replace=False).tolist()
            keys = list(must_include) + chosen_others
            rng.shuffle(keys)
            val_indices = rng.choice(len(bundle.value_target_ids), size=dict_k, replace=False)
            state_to_val_tid = {int(k): int(bundle.value_target_ids[int(vi)]) for k, vi in zip(keys, val_indices)}

            # Emit "Code: k0 is v0, k1 is v1, ... ."
            toks.extend(bundle.ledger_open_ids)
            for ki, k_state in enumerate(keys):
                if ki > 0:
                    toks.extend(bundle.ledger_comma_ids)
                toks.append(int(bundle.state_target_ids[k_state]))
                toks.extend(bundle.ledger_is_ids)
                toks.append(state_to_val_tid[k_state])
            toks.extend(bundle.ledger_close_ids)
            tgts.extend([-100] * len(toks))

            move_lens = [len(bundle.eng_ledger_move_ids[int(m)]) for m in moves]
            rem_move_toks = sum(move_lens)

            for t in range(n_moves):
                if distractor_prob > 0.0 and t > 0 and rng.random() < distractor_prob:
                    d_toks = dist_bank[int(rng.integers(0, len(dist_bank)))]
                    if len(toks) + len(d_toks) + rem_move_toks <= max_seq_len:
                        toks.extend(d_toks)
                        tgts.extend([-100] * len(d_toks))
                m_toks = bundle.eng_ledger_move_ids[int(moves[t])]
                toks.extend(m_toks)
                rem_move_toks -= len(m_toks)
                tgts.extend([-100] * (len(m_toks) - 1))
                st = int(states[t + 1])
                tgts.append(state_to_val_tid[st] if st in state_to_val_tid else -100)

            f_pos = len(toks) - 1
            f_tgt = state_to_val_tid[final_state]
            i_tgt = state_to_val_tid.get(0, int(bundle.value_target_ids[int(val_indices[0])]))
            pool = np.asarray([state_to_val_tid[k] for k in keys], dtype=np.int64)

        else:
            # suite == "english_a5": 5 entities bound to 5 fresh random items from 32-item pool
            item_indices = rng.choice(32, size=5, replace=False)
            slot_item_tids = [int(bundle.value_target_ids[int(ii)]) for ii in item_indices]
            for si in range(5):
                toks.extend(bundle.eng_slot_prefixes[si])
                toks.append(slot_item_tids[si])
            toks.extend(bundle.eng_period_ids)
            tgts.extend([-100] * len(toks))

            # Budget headroom so distractors NEVER push total length past max_seq_len!
            # Reserve exact remaining move tokens before inserting any distractor.
            move_lens = [len(bundle.eng_move_ids[int(m)]) for m in moves]
            rem_move_toks = sum(move_lens)

            for t in range(n_moves):
                # Optional prose distractor clause BEFORE move t (never after final move L, so final pos is always a move!)
                if distractor_prob > 0.0 and t > 0 and rng.random() < distractor_prob:
                    d_toks = dist_bank[int(rng.integers(0, len(dist_bank)))]
                    if len(toks) + len(d_toks) + rem_move_toks <= max_seq_len:
                        toks.extend(d_toks)
                        tgts.extend([-100] * len(d_toks))
                m_toks = bundle.eng_move_ids[int(moves[t])]
                toks.extend(m_toks)
                rem_move_toks -= len(m_toks)
                tgts.extend([-100] * (len(m_toks) - 1))
                slot0_orig = int(A5_SLOT0[int(states[t + 1])])
                tgts.append(slot_item_tids[slot0_orig])

            f_pos = len(toks) - 1
            f_tgt = slot_item_tids[int(A5_SLOT0[final_state])]
            i_tgt = slot_item_tids[0]
            pool = np.asarray(slot_item_tids, dtype=np.int64)

        if len(toks) > max_seq_len:
            raise RuntimeError(
                f"Suite {suite} generated length {len(toks)} > max_seq_len={max_seq_len} at L={n_moves}!"
            )

        seq_tokens.append(toks)
        seq_targets.append(tgts)
        final_pos_list.append(f_pos)
        final_tgt_list.append(f_tgt)
        init_tgt_list.append(i_tgt)
        last_move_list.append(int(moves[-1]))
        pool_rows.append(pool)

    max_b_len = max(len(s) for s in seq_tokens)
    out_len = max(max_b_len, pad_to_len) if pad_to_len is not None else max_b_len
    if out_len > max_seq_len:
        raise RuntimeError(f"Padded batch length {out_len} > max_seq_len={max_seq_len}")

    x_np = np.full((batch_size, out_len), bundle.eot_id, dtype=np.int64)
    y_np = np.full((batch_size, out_len), -100, dtype=np.int64)
    for bi in range(batch_size):
        L_tok = len(seq_tokens[bi])
        x_np[bi, :L_tok] = seq_tokens[bi]
        y_np[bi, :L_tok] = seq_targets[bi]

    return Stage3Batch(
        x=torch.from_numpy(x_np).to(device=device, dtype=torch.long),
        y=torch.from_numpy(y_np).to(device=device, dtype=torch.long),
        final_pos=torch.tensor(final_pos_list, device=device, dtype=torch.long),
        final_target=torch.tensor(final_tgt_list, device=device, dtype=torch.long),
        init_target=torch.tensor(init_tgt_list, device=device, dtype=torch.long),
        last_move_id=torch.tensor(last_move_list, device=device, dtype=torch.long),
        valid_pool_ids=np.stack(pool_rows, axis=0),
    )


def extract_fineweb_distractor_clauses(
    val_tokens: np.ndarray,
    enc: Any,
    n_clauses: int = 256,
    min_toks: int = 5,
    max_toks: int = 12,
    seed: int = 31415,
    exclude_clauses: Optional[set] = None,
) -> List[Tuple[int, ...]]:
    """Extract clean short natural-English clauses from FineWeb-Edu strictly disjoint from all A_5 move/state/item tokens."""
    forbidden_words = {
        "alice", "bob", "carol", "dave", "eve",
        "code", "one", "two", "three", "left", "right",
        "rotate", "rotates", "rotated", "rotating",
        "cycle", "cycles", "cycled", "cycling",
        "twist", "twists", "twisted", "twisting",
        "flip", "flips", "flipped", "flipping",
        "spin", "spins", "spun", "spinning",
        "turn", "turns", "turned", "turning",
        "shift", "shifts", "shifted", "shifting",
        "wait", "waits", "waited", "waiting",
        *[w.lower() for w in A5_STATE_WORDS],
        *[w.lower() for w in VALUE_POOL_WORDS],
    }
    # Also enforce exact BPE token-ID disjointness for all non-period move/state/value tokens
    period_id = enc.encode_ordinary(".")[0]
    forbidden_tids = set()
    for m_str in (*ENG_LEDGER_MOVE_STRS, *ENG_MOVE_STRS):
        for tid in enc.encode_ordinary(m_str):
            if tid != period_id:
                forbidden_tids.add(tid)
        for tid in enc.encode_ordinary(m_str.lower()):
            if tid != period_id:
                forbidden_tids.add(tid)
    for w in (*A5_STATE_WORDS, *VALUE_POOL_WORDS):
        for prefix in (" ", ""):
            for form in (w, w.capitalize()):
                ids_w = enc.encode_ordinary(prefix + form)
                if len(ids_w) == 1:
                    forbidden_tids.add(ids_w[0])

    seen_clauses: set = set(exclude_clauses) if exclude_clauses is not None else set()
    rng = np.random.default_rng(seed)
    clauses: List[Tuple[int, ...]] = []
    max_start = max(1, len(val_tokens) - 64)
    attempts = 0
    while len(clauses) < n_clauses and attempts < n_clauses * 80:
        attempts += 1
        st = int(rng.integers(0, max_start))
        chunk = enc.decode(val_tokens[st : st + 48].tolist())
        # Grab a clean sentence between two periods
        parts = chunk.split(".")
        if len(parts) < 3:
            continue
        sent = parts[1].strip()
        if not sent or "\n" in sent or any(ch in sent for ch in ('"', "'", ":", ";", "{", "}", "(", ")")):
            continue
        words_low = {w.strip(",.!?").lower() for w in sent.split()}
        if not words_low.isdisjoint(forbidden_words):
            continue
        clause_str = " " + sent + "."
        ids = enc.encode_ordinary(clause_str)
        if not (min_toks <= len(ids) <= max_toks):
            continue
        if any(tid in forbidden_tids for tid in ids):
            continue
        tup = tuple(ids)
        if tup in seen_clauses:
            continue
        # Verify no BPE merge when preceded by '.'
        if enc.encode_ordinary("." + clause_str) == enc.encode_ordinary(".") + ids:
            seen_clauses.add(tup)
            clauses.append(tup)
    return clauses


def compute_non_learned_sanity_floors(
    suite: str,
    bundle: Stage3TokenBundle,
    l_eval: int,
    n_eval: int = 512,
    dict_k: int = 16,
    seed: int = 9999,
) -> Dict[str, float]:
    """Compute exact non-learned sanity floors (UNIFORM_CHANCE, COPY_INIT, LAST_MOVE_UNIGRAM) per PREFLIGHT_CHECKLIST §1.4."""
    rng = np.random.default_rng(seed)
    batch = generate_stage3_batch(
        suite=suite,
        bundle=bundle,
        batch_size=n_eval,
        l_min=l_eval,
        l_max=l_eval,
        rng=rng,
        dict_k=dict_k,
        device="cpu",
    )
    f_tgt = batch.final_target.numpy()
    i_tgt = batch.init_target.numpy()
    copy_init_acc = float((f_tgt == i_tgt).mean())

    # LAST_MOVE_UNIGRAM: oracle majority class given only last_move_id (evaluated via leave-half-out split)
    lm = batch.last_move_id.numpy()
    half = n_eval // 2
    move_to_mode: Dict[int, int] = {}
    for mv in range(6):
        mask = lm[:half] == mv
        if mask.any():
            vals, cnts = np.unique(f_tgt[:half][mask], return_counts=True)
            move_to_mode[mv] = int(vals[np.argmax(cnts)])
        else:
            move_to_mode[mv] = int(f_tgt[0])
    unigram_preds = np.array([move_to_mode[int(m)] for m in lm[half:]], dtype=np.int64)
    last_move_acc = float((unigram_preds == f_tgt[half:]).mean())

    if suite == "py_a5_pure":
        chance = 1.0 / 60.0
    elif suite in ("py_a5_dict", "english_a5_ledger"):
        chance = 1.0 / float(dict_k)
    else:
        chance = 1.0 / 5.0

    return {
        "uniform_in_context_chance": round(chance, 4),
        "copy_init_acc": round(copy_init_acc, 4),
        "last_move_unigram_acc": round(last_move_acc, 4),
    }
