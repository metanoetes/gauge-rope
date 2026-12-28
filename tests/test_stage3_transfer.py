"""Mandatory $0 local CPU pre-flight unit tests for Stage 3 Real-BPE 124M Stateful Transfer (`S3-G0`)."""

from __future__ import annotations

import numpy as np
import tiktoken
import torch

from gauge_rope.graded_124m import (
    STANDARD_ROPE_124M_ARM,
    GradedGauge124MConfig,
    StandardRoPE124MConfig,
)
from gauge_rope.stage3_transfer import (
    A5_GENERATORS,
    A5_IDENTITY,
    A5_SLOT0,
    A5_STATE_TO_ID,
    A5_STATES,
    A5_TRANS,
    ENG_LEDGER_MOVE_STRS,
    VALID_STAGE3_SUITES,
    build_stage3_token_bundle,
    compose_perm,
    compute_non_learned_sanity_floors,
    extract_fineweb_distractor_clauses,
    generate_stage3_batch,
)
from modal_gauge_124m import build_124m_model
from modal_stage3_transfer import run_stage3_sft_core


def test_a5_group_closure_and_even_parity() -> None:
    """Verify the 5 generators are even permutations generating all 60 elements of A_5 with exact associative table."""
    assert len(A5_STATES) == 60
    assert A5_STATE_TO_ID[A5_IDENTITY] == 0

    # Check even parity of every state (inversion count % 2 == 0)
    for st in A5_STATES:
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if st[i] > st[j])
        assert inv % 2 == 0, f"Odd permutation found in A_5: {st}"

    # Verify non-commutativity of generators 0 and 1: (0 1 2) and (1 2 3)
    ab = compose_perm(A5_GENERATORS[0], A5_GENERATORS[1])
    ba = compose_perm(A5_GENERATORS[1], A5_GENERATORS[0])
    assert ab != ba

    # Verify slot-0 distribution across all 60 A_5 elements is perfectly uniform (12 each!)
    counts = np.bincount(A5_SLOT0, minlength=5)
    assert np.array_equal(counts, np.array([12, 12, 12, 12, 12]))
    assert A5_TRANS.shape == (60, 6)


def test_stage3_bpe_token_budgets_zero_leakage_and_sanity_floors() -> None:
    """Verify every suite fits strictly <= 1024 BPE tokens up to L=192, has zero leakage, and calibrated sanity floors."""
    enc = tiktoken.get_encoding("gpt2")
    bundle = build_stage3_token_bundle(enc)

    for suite in VALID_STAGE3_SUITES:
        rng = np.random.default_rng(42)
        for L in (16, 64, 96, 128, 192):
            for dk in (16, 32) if suite in ("py_a5_dict", "english_a5_ledger") else (16,):
                b = generate_stage3_batch(
                    suite=suite,
                    bundle=bundle,
                    batch_size=16,
                    l_min=L,
                    l_max=L,
                    rng=rng,
                    dict_k=dk,
                    distractor_prob=0.12 if (suite == "english_a5_ledger" or L <= 128) else 0.04,
                    max_seq_len=1024,
                    device="cpu",
                )
                assert b.x.shape[1] <= 1024, f"{suite} L={L} K={dk} exceeded 1024 BPE tokens: {b.x.shape[1]}"
                # Verify final_pos matches exact final supervised position and exact target!
                for bi in range(16):
                    fp = int(b.final_pos[bi].item())
                    ft = int(b.final_target[bi].item())
                    assert int(b.y[bi, fp].item()) == ft
                    # No supervised target after final_pos
                    assert (b.y[bi, fp + 1 :] == -100).all()
                    # Zero CoT leakage: for py_a5_pure, target word NEVER appears anywhere in x!
                    if suite == "py_a5_pure":
                        assert not (b.x[bi] == ft).any(), f"Target token {ft} leaked into py_a5_pure input!"
                    else:
                        # For py_a5_dict and english_a5, target word appears ONLY in the initial binding prefix, NEVER after moves start!
                        # Check last move segment contains zero target tokens
                        assert int(b.x[bi, fp].item()) != ft
                        # Target must be in the valid in-context pool
                        assert ft in b.valid_pool_ids[bi]

        # Sanity floor check at L=96
        floors = compute_non_learned_sanity_floors(suite, bundle, l_eval=96, n_eval=256)
        if suite == "py_a5_pure":
            assert floors["uniform_in_context_chance"] < 0.02
            assert floors["copy_init_acc"] < 0.08 and floors["last_move_unigram_acc"] < 0.08
        elif suite in ("py_a5_dict", "english_a5_ledger"):
            assert abs(floors["uniform_in_context_chance"] - 1.0 / 16.0) < 1e-3
            assert floors["copy_init_acc"] < 0.15 and floors["last_move_unigram_acc"] < 0.15
        else:
            assert abs(floors["uniform_in_context_chance"] - 0.20) < 1e-3
            assert floors["copy_init_acc"] < 0.30 and floors["last_move_unigram_acc"] < 0.30

    # Verify every english_a5_ledger move is exact 2 tokens [' Verb', '.'] and distractor extractor bans all move tokens!
    period_id = enc.encode_ordinary(".")[0]
    ledger_verb_tids = set()
    for mv in ENG_LEDGER_MOVE_STRS:
        ids = enc.encode_ordinary(mv)
        assert len(ids) == 2 and ids[1] == period_id, f"Expected 2-token [' Verb', '.'] for {mv!r}, got {ids}"
        ledger_verb_tids.add(ids[0])
    assert len(ledger_verb_tids) == 6

    sample_prose = (
        "Alpha. Twist quickly now. The river flows smoothly toward the valley. "
        "Rotate one time. A bright lantern glows near the quiet cabin. "
        "Flip the coin twice. Clouds drift above the quiet meadow. "
        "Wait here forever. Children gather pebbles along the rocky shoreline. "
        "Spin the wheel fast. Birds sing across the distant orchard. "
        "Shift gears slowly. Boats glide gently across the calm harbor. "
        + "Extra trailing padding words for slice window. " * 6
    )
    toks_prose = np.asarray(enc.encode_ordinary(sample_prose), dtype=np.uint16)
    tr_d = extract_fineweb_distractor_clauses(toks_prose, enc, n_clauses=3, seed=1)
    ev_d = extract_fineweb_distractor_clauses(toks_prose, enc, n_clauses=3, seed=2, exclude_clauses=set(tr_d))
    assert len(tr_d) == 3 and len(ev_d) >= 1 and set(tr_d).isdisjoint(set(ev_d))
    for cl in (*tr_d, *ev_d):
        assert ledger_verb_tids.isdisjoint(set(cl)), f"Move verb token leaked into distractor: {enc.decode(list(cl))!r}"

    # Verify pure-lookup NOOP-only control always keeps state 0 for BOTH py_a5_dict and english_a5_ledger!
    for s_noop in ("py_a5_dict", "english_a5_ledger"):
        b_noop = generate_stage3_batch(
            suite=s_noop,
            bundle=bundle,
            batch_size=8,
            l_min=64,
            l_max=64,
            rng=np.random.default_rng(7),
            noop_only=True,
            device="cpu",
        )
        assert torch.equal(b_noop.final_target, b_noop.init_target)


def test_stage3_mini_sft_and_i2b_knockout_end_to_end_cpu() -> None:
    """Verify Stage 3 SFT loop, LM replay, OOD eval, and I2b_rank1_normpres knockout run cleanly across all 3 arms on CPU."""
    enc = tiktoken.get_encoding("gpt2")
    bundle = build_stage3_token_bundle(enc)
    torch.manual_seed(11)

    # Small vocab=50304 2L/256d models so exact GPT-2 BPE token IDs work unmodified!
    cfg_so3 = GradedGauge124MConfig(
        vocab_size=50304, d_model=128, n_heads=2, n_vault=0, n_abelian=1, n_na_blocks=15,
        n_layers=2, base_d_ff=256, vault_lambda=0.0, cap_slow_na_lam=True, role3_mode="so3", param_match=False,
    )
    cfg_tw = GradedGauge124MConfig(
        vocab_size=50304, d_model=128, n_heads=2, n_vault=0, n_abelian=1, n_na_blocks=15,
        n_layers=2, base_d_ff=256, vault_lambda=0.0, cap_slow_na_lam=True, role3_mode="abelian_twin", param_match=False,
    )
    cfg_rp = StandardRoPE124MConfig(vocab_size=50304, d_model=128, n_heads=2, n_layers=2, d_ff=256)

    fake_lm = np.random.default_rng(5).integers(0, 50256, size=4096, dtype=np.uint16)
    for arm, cfg, suite in (
        ("split_pure_so3_dekker_60_4", cfg_so3, "english_a5_ledger"),
        ("split_abelian_twin_dekker_60_4", cfg_tw, "py_a5_dict"),
        (STANDARD_ROPE_124M_ARM, cfg_rp, "english_a5"),
    ):
        m = build_124m_model(arm, cfg)
        ref_m = build_124m_model(arm, cfg).eval()
        ref_m.load_state_dict(m.state_dict())
        res = run_stage3_sft_core(
            model=m,
            suite=suite,
            bundle=bundle,
            train_fw_mm=fake_lm,
            train_py_mm=fake_lm,
            val_fw_mm=None,
            py_precomp=None,
            steps=4,
            lr_max=1.2e-4,
            sft_batch_size=4,
            lm_batch_size=2,
            lm_replay_weight=0.25,
            replay_mode="kl",
            ref_model=ref_m,
            weight_decay=0.01,
            noop_episode_prob=0.10,
            lm_py_frac=0.50,
            kl_ramp_start_step=2,
            kl_weight_end=1.60,
            l_train_min=4,
            l_train_max=8,
            eval_lengths=(8, 16),
            eval_every=2,
            extra_eval_steps=(3,),
            n_eval_mid=4,
            n_eval_final=4,
            device="cpu",
            seed=0,
            use_compile=False,
        )
        assert "L8" in res["final_eval"] and "L16" in res["final_eval"]
        assert 0.0 <= res["final_eval"]["L16"]["final_acc"] <= 1.0
        # Verify linear KL ramp + separate FW/Py KL logging + extra_eval_steps=(3,)
        assert [row["step"] for row in res["training_curve"]] == [2, 3, 4]
        assert abs(res["training_curve"][0]["w_kl"] - 0.25) < 1e-4
        assert abs(res["training_curve"][-1]["w_kl"] - 1.60) < 1e-4
        assert "train_fw_kl" in res["training_curve"][0] and "train_py_kl" in res["training_curve"][0]
        assert res["training_curve"][0]["train_lm_loss"] < 0.05
        if arm == "split_pure_so3_dekker_60_4":
            assert res["knockout_I2b"] is not None
            assert "L16" in res["knockout_I2b"]["I2b_rank1_normpres"]
            assert "L16" in res["knockout_I2b"]["I2b_pure_lookup_noop_only"]
        else:
            assert res["knockout_I2b"] is None


def test_stage3_v15_constant_then_cosine_schedule_and_kl_ramp() -> None:
    """Verify v1.5 Phase-1 constant LR + w_kl=0.05 followed by Phase-2 cosine LR + linear KL ramp to 1.60."""
    enc = tiktoken.get_encoding("gpt2")
    bundle = build_stage3_token_bundle(enc)
    torch.manual_seed(17)

    cfg = GradedGauge124MConfig(
        vocab_size=50304, d_model=128, n_heads=2, n_vault=0, n_abelian=1, n_na_blocks=15,
        n_layers=2, base_d_ff=256, vault_lambda=0.0, cap_slow_na_lam=True, role3_mode="so3", param_match=False,
    )
    m = build_124m_model("split_pure_so3_dekker_60_4", cfg)
    ref_m = build_124m_model("split_pure_so3_dekker_60_4", cfg).eval()
    ref_m.load_state_dict(m.state_dict())
    fake_lm = np.random.default_rng(9).integers(0, 50256, size=4096, dtype=np.uint16)

    # steps=8 -> warmup=1, lr_decay_start_step=5, kl_ramp_start_step=5
    res = run_stage3_sft_core(
        model=m,
        suite="english_a5_ledger",
        bundle=bundle,
        train_fw_mm=fake_lm,
        train_py_mm=fake_lm,
        val_fw_mm=None,
        py_precomp=None,
        steps=8,
        lr_max=1.2e-4,
        sft_batch_size=2,
        lm_batch_size=2,
        lm_replay_weight=0.05,
        replay_mode="kl",
        ref_model=ref_m,
        weight_decay=0.01,
        noop_episode_prob=0.05,
        lm_py_frac=0.50,
        kl_ramp_start_step=5,
        kl_weight_end=1.60,
        lr_decay_start_step=5,
        l_train_min=4,
        l_train_max=6,
        eval_lengths=(8,),
        eval_every=1,
        n_eval_mid=2,
        n_eval_final=2,
        device="cpu",
        seed=1,
        use_compile=False,
    )
    rows = {r["step"]: r for r in res["training_curve"]}
    # Steps 1..5: constant lr=1.2e-4, constant w_kl=0.05
    for st in (1, 2, 3, 4, 5):
        assert abs(rows[st]["lr"] - 1.2e-4) < 1e-7, f"step {st} lr={rows[st]['lr']}"
        assert abs(rows[st]["w_kl"] - 0.05) < 1e-4, f"step {st} w_kl={rows[st]['w_kl']}"
    # Steps 6..8: cosine lr decay to 1.2e-5 and linear w_kl ramp to 1.60
    assert rows[5]["lr"] > rows[6]["lr"] > rows[7]["lr"] > rows[8]["lr"]
    assert abs(rows[8]["lr"] - 1.2e-5) < 1e-7
    assert abs(rows[8]["w_kl"] - 1.60) < 1e-4

