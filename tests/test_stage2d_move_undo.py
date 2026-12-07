"""Unit & integration tests for Stage 2D Mechanism A (`no_immediate_move_undo` + per-family filter telemetry)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl.action_filter import (
    A_CANCEL,
    A_FREEZE,
    A_MOVE_START,
    F_FROZEN,
    F_TURN,
    N_BOARD,
    ActionFilter,
    _filter_mask_with_stats,
    filter_mask,
)
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.dashboard import normalize_task_brief
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.eval_bench import _resolve_model_cfg_for_ckpt
from autotavern_rl.eval_r1 import evaluate_r1, merge_r1
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import (
    _FILTER_HIT_FAMILIES,
    TrainConfig,
    _aggregate_rollout_telemetry,
    _load_init_from_weights,
)
from autotavern_rl.provenance import MODEL_CFG_ALLOWLIST
from autotavern_rl.stats import SEEDSET_SMOKE

REPO_ROOT = Path(__file__).resolve().parents[1]


def _move_act(src: int, dst: int) -> int:
    return A_MOVE_START + src * N_BOARD + dst


def _simulate_taverngym_move(board: tuple[int, ...], src: int, dst: int) -> tuple[int, ...]:
    """Exact semantics of `crates/taverngym/src/recruit.rs::move_minion`: remove(from); insert(to, m)."""
    lst = list(board)
    m = lst.pop(src)
    lst.insert(dst, m)
    return tuple(lst)


def test_exhaustive_board_permutation_inverse_exactness() -> None:
    """Every move masked by `no_immediate_move_undo` restores the exact prior board, and NO unmasked move does."""
    feats = np.zeros((1, 32), dtype=np.float32)
    for n_board in range(2, N_BOARD + 1):
        init_board = tuple(range(n_board))
        for src in range(n_board):
            for dst in range(n_board):
                if src == dst:
                    continue
                after_first = _simulate_taverngym_move(init_board, src, dst)
                # Legal moves on an n_board-minion board: all u != v in 0..n_board-1, plus EndTurn (act 0)
                mask = np.zeros((1, 245), dtype=bool)
                mask[0, 0] = True
                for u in range(n_board):
                    for v in range(n_board):
                        if u != v:
                            mask[0, _move_act(u, v)] = True

                filtered = filter_mask(
                    feats,
                    mask,
                    moves_this_turn=1,
                    move_cap=6,
                    no_refreeze=False,
                    cancel_cap=0,
                    no_immediate_move_undo=True,
                    last_move_from=src,
                    last_move_to=dst,
                )
                for u in range(n_board):
                    for v in range(n_board):
                        if u == v:
                            continue
                        act = _move_act(u, v)
                        restores = _simulate_taverngym_move(after_first, u, v) == init_board
                        is_blocked = not bool(filtered[0, act])
                        assert is_blocked == restores, (
                            f"n={n_board}, first=({src}->{dst}), second=({u}->{v}): "
                            f"restores={restores} != is_blocked={is_blocked}"
                        )


def test_live_taverngym_move_semantics_match_filter() -> None:
    """Verify against the live Rust taverngym binary that Move(to, from) (and Move(from, to) when |f-t|==1) restores board."""
    rng = np.random.default_rng(123)
    env = taverngym.BatchEnv(n_games=8, seed=202612, threads=2, controlled=(0,))
    adapter = ObsAdapter(taverngym.layout())
    board_start = adapter._c_global_end
    board_len = adapter.n_board

    # Advance a few steps until at least one slot has >= 3 distinct minions on board
    found_slot: int | None = None
    obs = env.observe()
    for _ in range(120):
        masks = obs["action_mask"]
        cards = obs["cards"]
        for s in range(env.n_slots):
            if not masks[s].any():
                continue
            b_cards = cards[s, board_start : board_start + board_len]
            non_empty = [int(c) for c in b_cards if int(c) > 0]
            # Need >= 3 distinct card ids so permutation changes are unambiguously observable
            if len(non_empty) >= 3 and len(set(non_empty[:3])) >= 3:
                if masks[s, _move_act(0, 2)] and masks[s, _move_act(0, 1)]:
                    found_slot = s
                    break
        if found_slot is not None:
            break
        acts = np.zeros(env.n_slots, dtype=np.int64)
        for s in range(env.n_slots):
            legal = np.flatnonzero(masks[s])
            if legal.size:
                # Prefer Buy/Play/Refresh/EndTurn over Move to grow a board quickly
                non_move = legal[legal < A_MOVE_START]
                pool = non_move if non_move.size else legal
                acts[s] = int(rng.choice(pool))
        env.step(acts)
        obs = env.observe()

    assert found_slot is not None, "Expected to reach a 3-distinct-minion board in live taverngym"
    s = found_slot
    orig_board = tuple(int(c) for c in obs["cards"][s, board_start : board_start + board_len])

    # 1) Non-adjacent Move(0, 2) -> Move(2, 0) restores exact board
    acts = np.zeros(env.n_slots, dtype=np.int64)
    acts[s] = _move_act(0, 2)
    env.step(acts)
    obs1 = env.observe()
    after_02 = tuple(int(c) for c in obs1["cards"][s, board_start : board_start + board_len])
    assert after_02 != orig_board
    assert after_02[:3] == _simulate_taverngym_move(orig_board[:3], 0, 2)

    acts[s] = _move_act(2, 0)
    env.step(acts)
    obs2 = env.observe()
    after_20 = tuple(int(c) for c in obs2["cards"][s, board_start : board_start + board_len])
    assert after_20 == orig_board

    # 2) Adjacent Move(0, 1) -> Move(0, 1) ALSO restores exact board (involution!)
    acts[s] = _move_act(0, 1)
    env.step(acts)
    obs3 = env.observe()
    after_01 = tuple(int(c) for c in obs3["cards"][s, board_start : board_start + board_len])
    assert after_01 != orig_board

    acts[s] = _move_act(0, 1)
    env.step(acts)
    obs4 = env.observe()
    after_01_again = tuple(int(c) for c in obs4["cards"][s, board_start : board_start + board_len])
    assert after_01_again == orig_board


def test_action_filter_move_undo_lifecycle_and_per_family_telemetry() -> None:
    af = ActionFilter(n_slots=2, move_cap=6, no_refreeze=True, cancel_cap=2, no_immediate_move_undo=True)
    idx = np.array([0, 1], dtype=np.int64)
    feats = np.zeros((2, 32), dtype=np.float32)
    feats[:, F_TURN] = 5.0
    feats[1, F_FROZEN] = 1.0

    # Initial mask: EndTurn + Freeze + Cancel + several Moves
    base_mask = np.zeros((2, 245), dtype=bool)
    base_mask[:, 0] = True
    base_mask[:, A_FREEZE] = True
    base_mask[:, A_CANCEL] = True
    for u, v in ((0, 1), (1, 0), (1, 4), (4, 1), (2, 3)):
        base_mask[:, _move_act(u, v)] = True

    # Step 1: no previous move yet -> only Freeze masked on slot 1
    m1 = af.apply(feats, base_mask, idx)
    assert m1[0, _move_act(1, 0)] and m1[0, _move_act(4, 1)]
    assert not m1[1, A_FREEZE]
    assert af.filter_stats() == {
        "total": 1,
        "freeze": 1,
        "cancel": 0,
        "move_cap": 0,
        "move_undo": 0,
        "empty_fallback": 0,
    }

    # Record slot 0 = Move(1, 4) (non-adjacent), slot 1 = Move(0, 1) (adjacent)
    af.record(idx, np.array([_move_act(1, 4), _move_act(0, 1)], dtype=np.int64))
    feats[1, F_FROZEN] = 0.0
    m2 = af.apply(feats, base_mask, idx)
    # Slot 0: Move(4, 1) blocked; Move(1, 4) still legal
    assert not m2[0, _move_act(4, 1)]
    assert m2[0, _move_act(1, 4)]
    # Slot 1: BOTH Move(1, 0) AND Move(0, 1) blocked; Move(2, 3) still legal
    assert not m2[1, _move_act(1, 0)]
    assert not m2[1, _move_act(0, 1)]
    assert m2[1, _move_act(2, 3)]
    assert af.move_undo_hits == 2
    assert af.cap_hits == 3

    # Non-move accepted action on slot 0 clears last_move; slot 1 keeps last_move if not recorded (e.g. rejected)
    af.record(np.array([0], dtype=np.int64), np.array([A_CANCEL], dtype=np.int64))
    m3 = af.apply(feats, base_mask, idx)
    assert m3[0, _move_act(4, 1)]
    assert not m3[1, _move_act(1, 0)]

    # Turn increment resets last_move, moves, and cancels
    feats[:, F_TURN] = 6.0
    m4 = af.apply(feats, base_mask, idx)
    assert m4[1, _move_act(1, 0)] and m4[1, _move_act(0, 1)]
    assert af.moves.tolist() == [0, 0]
    assert af.cancels.tolist() == [0, 0]


def test_action_filter_empty_fallback_and_move_cap_no_double_count() -> None:
    # 1) Empty fallback: only legal action is the blocked inverse Move -> must restore original mask
    feats = np.zeros((1, 32), dtype=np.float32)
    mask = np.zeros((1, 245), dtype=bool)
    mask[0, _move_act(4, 1)] = True
    out, st = _filter_mask_with_stats(
        feats,
        mask,
        moves_this_turn=1,
        move_cap=6,
        no_refreeze=False,
        cancel_cap=0,
        no_immediate_move_undo=True,
        last_move_from=1,
        last_move_to=4,
    )
    assert bool(out[0, _move_act(4, 1)]) is True
    assert st == {"freeze": 0, "cancel": 0, "move_cap": 0, "move_undo": 0, "empty_fallback": 1}

    # 2) move_cap precedence: when moves >= move_cap, count move_cap ONLY (never double-count move_undo)
    mask2 = np.zeros((1, 245), dtype=bool)
    mask2[0, 0] = True
    mask2[0, _move_act(4, 1)] = True
    mask2[0, _move_act(2, 3)] = True
    out2, st2 = _filter_mask_with_stats(
        feats,
        mask2,
        moves_this_turn=6,
        move_cap=6,
        no_refreeze=False,
        cancel_cap=0,
        no_immediate_move_undo=True,
        last_move_from=1,
        last_move_to=4,
    )
    assert not out2[0, A_MOVE_START:].any()
    assert st2 == {"freeze": 0, "cancel": 0, "move_cap": 1, "move_undo": 0, "empty_fallback": 0}


def test_config_provenance_ckpt_restore_and_init_from_compat(tmp_path: Path) -> None:
    assert "no_immediate_move_undo" in MODEL_CFG_ALLOWLIST

    base = ModelConfig.from_yaml(REPO_ROOT / "configs" / "model_paper.yaml")
    noundo = ModelConfig.from_yaml(REPO_ROOT / "configs" / "model_paper_noundo.yaml")
    assert base.no_immediate_move_undo is False
    assert noundo.no_immediate_move_undo is True
    d_base = dataclasses.asdict(base)
    d_noundo = dataclasses.asdict(noundo)
    d_base.pop("no_immediate_move_undo")
    d_noundo.pop("no_immediate_move_undo")
    assert d_base == d_noundo

    # _resolve_model_cfg_for_ckpt restores True and defaults legacy ckpts to False
    state_new = {"model": {"action_type_head.weight": torch.zeros(1)}, "model_cfg": dataclasses.asdict(noundo)}
    restored_new = _resolve_model_cfg_for_ckpt(ModelConfig(), state_new)
    assert restored_new.no_immediate_move_undo is True

    legacy_cfg = dataclasses.asdict(base)
    legacy_cfg.pop("no_immediate_move_undo")
    state_old = {"model": {"action_type_head.weight": torch.zeros(1)}, "model_cfg": legacy_cfg}
    restored_old = _resolve_model_cfg_for_ckpt(ModelConfig(no_immediate_move_undo=True), state_old)
    assert restored_old.no_immediate_move_undo is False

    # --init-from compatibility: loading a no_immediate_move_undo=False checkpoint into True must succeed
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    small_ctrl = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=False)
    small_treat = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=True)
    m_ctrl = EntityTransformerPolicy(small_ctrl, adapter.dims, static_meta, text_emb)
    ckpt_p = tmp_path / "ctrl_ckpt.pt"
    torch.save({"model": m_ctrl.state_dict(), "model_cfg": dataclasses.asdict(small_ctrl)}, ckpt_p)

    m_treat = EntityTransformerPolicy(small_treat, adapter.dims, static_meta, text_emb)
    info = _load_init_from_weights(ckpt_p, m_treat, small_treat, torch.device("cpu"))
    assert info["init_from_name"] == "ctrl_ckpt.pt"

    # ActionFilter.from_model override semantics
    assert ActionFilter.from_model(4, m_ctrl).no_immediate_move_undo is False
    assert ActionFilter.from_model(4, m_ctrl, no_immediate_move_undo_override=True).no_immediate_move_undo is True
    assert ActionFilter.from_model(4, m_treat).no_immediate_move_undo is True
    assert ActionFilter.from_model(4, m_treat, no_immediate_move_undo_override=False).no_immediate_move_undo is False


def test_stage2d_configs_single_variable_parity_and_task_brief() -> None:
    ctrl_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage2d_mA_ctrl.yaml")
    treat_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage2d_mA_noundo.yaml")

    for name, cfg in (("ctrl", ctrl_cfg), ("noundo", treat_cfg)):
        assert isinstance(cfg.task_brief, dict), f"{name} must define dict task_brief"
        for field in ("tag", "what", "why", "watch"):
            val = str(cfg.task_brief.get(field) or "").strip()
            assert val, f"{name}.task_brief.{field} must be non-empty"
        norm = normalize_task_brief(cfg.task_brief)
        assert norm is not None
        for field in ("tag", "what", "why", "watch"):
            assert norm[field] == str(cfg.task_brief[field]).strip(), f"{name}.task_brief.{field} was sanitized or altered"

    d_ctrl = dataclasses.asdict(ctrl_cfg)
    d_treat = dataclasses.asdict(treat_cfg)
    d_ctrl.pop("task_brief")
    d_treat.pop("task_brief")
    assert d_ctrl == d_treat, "Stage 2D-A ctrl and noundo train configs must be strictly identical except task_brief"


def test_rollout_and_telemetry_per_family_filter_hits() -> None:
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=True)
    model = EntityTransformerPolicy(cfg, adapter.dims, static_meta, text_emb)
    runner = EnvRunner(n_games=2, threads=2, seed=99, controlled=(0,))
    batch = collect_complete_episodes(
        runner,
        model,
        adapter,
        target_decisions=64,
        device=torch.device("cpu"),
    )
    fh = batch.stats.get("filter_hits")
    assert isinstance(fh, dict)
    assert set(fh.keys()) == set(_FILTER_HIT_FAMILIES)
    assert all(isinstance(v, int) and v >= 0 for v in fh.values())

    # Full 22-element roll_vec DDP SUM-reduced path
    roll_vec = torch.zeros(17 + len(_FILTER_HIT_FAMILIES), dtype=torch.float64)
    roll_vec[6] = 100.0
    roll_vec[8] = 15.0
    roll_vec[17 : 17 + len(_FILTER_HIT_FAMILIES)] = torch.tensor([3.0, 1.0, 2.0, 9.0, 0.0], dtype=torch.float64)
    out = _aggregate_rollout_telemetry(batch, {}, roll_vec, 1, TrainConfig(diag_sample_frac=0.0), torch.device("cpu"), 1)
    assert out["filter_cap_hits"] == 15.0
    assert out["filter_hits"] == {"freeze": 3, "cancel": 1, "move_cap": 2, "move_undo": 9, "empty_fallback": 0}


def test_eval_r1_override_merge_and_diagnose_script_t0_smoke(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import diagnose_move_undo

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=False)
    model = EntityTransformerPolicy(cfg, adapter.dims, static_meta, text_emb)
    ckpt_p = tmp_path / "tiny_2c.pt"
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(cfg)}, ckpt_p)

    # 1) End-to-end paired diagnostic on T0 (4 games)
    report = diagnose_move_undo.run_paired_diagnostic(
        ckpt_p,
        library_path=None,
        curves_path=None,
        tier="T0",
        decoding="greedy",
        n_games=4,
        seedset=SEEDSET_SMOKE,
        device=torch.device("cpu"),
        threads=2,
    )
    assert report["n_games"] == 4
    assert report["paired_diff_treat_minus_ctrl"]["n"] == 4
    assert isinstance(report["paired_diff_treat_minus_ctrl"]["mean"], float)
    assert isinstance(report["paired_diff_treat_minus_ctrl"]["lo"], float)
    assert isinstance(report["paired_diff_treat_minus_ctrl"]["hi"], float)
    for arm in ("control", "treatment_no_immediate_move_undo"):
        assert report[arm]["decisions_per_game"] is not None and report[arm]["decisions_per_game"] > 0
        assert set(report[arm]["filter_hits"].keys()) == {"total", "freeze", "cancel", "move_cap", "move_undo", "empty_fallback"}
    # Control arm must never trigger move_undo filter
    assert report["control"]["filter_hits"]["move_undo"] == 0

    # 2) Chunked evaluate_r1 + merge_r1 preserves decisions_per_game and sums filter_hits
    g0 = tmp_path / "p0.jsonl"
    g1 = tmp_path / "p1.jsonl"
    p0 = evaluate_r1(model, adapter, tier="T0", library_path=None, curves=None, n_games=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=2, out_games=g0, k_offset=0, no_immediate_move_undo_override=True)
    p1 = evaluate_r1(model, adapter, tier="T0", library_path=None, curves=None, n_games=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=2, out_games=g1, k_offset=2, no_immediate_move_undo_override=True)
    rows = []
    import json

    for gp in (g0, g1):
        for line in gp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    merged = merge_r1([p0, p1], rows)
    expected_dec = (p0["timing"]["learner_decisions"] + p1["timing"]["learner_decisions"]) / 4.0
    assert merged["decisions_per_game"] == pytest.approx(expected_dec)
    for k in ("total", "freeze", "cancel", "move_cap", "move_undo", "empty_fallback"):
        assert merged["filter_hits"][k] == p0["filter_hits"][k] + p1["filter_hits"][k]

    # 3) merge_r1 rejects mismatched effective no_immediate_move_undo across chunks
    g2 = tmp_path / "p_ctrl.jsonl"
    p_ctrl = evaluate_r1(model, adapter, tier="T0", library_path=None, curves=None, n_games=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=2, out_games=g2, k_offset=2, no_immediate_move_undo_override=False)
    rows_mix = [json.loads(ln) for gp in (g0, g2) for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with pytest.raises(ValueError, match="no_immediate_move_undo"):
        merge_r1([p0, p_ctrl], rows_mix)

    # 4) merge_r1 omits partial decisions_per_game / filter_hits when mixing legacy and new chunks
    import copy

    p0_legacy = copy.deepcopy(p0)
    p0_legacy["timing"].pop("learner_decisions", None)
    p0_legacy.pop("filter_hits", None)
    merged_legacy = merge_r1([p0_legacy, p1], rows)
    assert "decisions_per_game" not in merged_legacy
    assert "learner_decisions" not in merged_legacy["timing"]
    assert "filter_hits" not in merged_legacy


def test_diagnose_missing_move_undo_preserved_and_ppo_anchor_parity(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import diagnose_move_undo
    from autotavern_rl.ppo_train import ppo_update_step

    # Missing move_undo stays None (never coerced to 0.0 -> fake -100%)
    snap = diagnose_move_undo._turn_diag_snapshot({"10": {"n": 5, "tier": {"mean": 4.2}}})
    assert snap["10"]["move_undo"] is None
    assert diagnose_move_undo._diag_mean({"n": 5}, "move_undo") is None
    assert diagnose_move_undo._pct_change(1.5, None) is None

    # Real PPO on-policy + KL anchor parity when loading False checkpoint into True learner
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    cfg_ctrl = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=False)
    cfg_treat = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=True)
    m_ctrl = EntityTransformerPolicy(cfg_ctrl, adapter.dims, static_meta, text_emb)
    ckpt_p = tmp_path / "src_ctrl.pt"
    torch.save({"model": m_ctrl.state_dict(), "model_cfg": dataclasses.asdict(cfg_ctrl)}, ckpt_p)

    learner = EntityTransformerPolicy(cfg_treat, adapter.dims, static_meta, text_emb)
    anchor = EntityTransformerPolicy(cfg_treat, adapter.dims, static_meta, text_emb)
    _load_init_from_weights(ckpt_p, learner, cfg_treat, torch.device("cpu"))
    _load_init_from_weights(ckpt_p, anchor, cfg_treat, torch.device("cpu"))
    anchor.eval()

    runner = EnvRunner(n_games=2, threads=2, seed=77, controlled=(0,))
    batch = collect_complete_episodes(runner, learner, adapter, target_decisions=64, device=torch.device("cpu"))
    opt = torch.optim.Adam(learner.parameters(), lr=1e-4)
    upd = ppo_update_step(
        learner,
        opt,
        batch,
        adapter,
        TrainConfig(minibatch_size=32, micro_batch_size=32, epochs=1),
        device=torch.device("cpu"),
        world_size=1,
        ref_model=anchor,
        kl_anchor_beta=0.03,
        max_first_mb_kl_anchor=1e-6,
    )
    assert upd["first_mb_ratio_max_err"] < 1e-4
    assert upd["kl_anchor_total"] < 1e-4


def test_diagnose_move_undo_cli_t4_library_and_curves(tmp_path: Path) -> None:
    """Regression test: CLI executes tier=T4 with real load_curves 2-tuple & without PYTHONPATH."""
    import json
    import os
    import subprocess
    import sys

    from autotavern_rl.firestone_curves import write_curves
    from autotavern_rl.opponent_library import collect_entries, save_library

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, text_emb_dim=16, use_text_emb=False, no_immediate_move_undo=False)
    model = EntityTransformerPolicy(cfg, adapter.dims, static_meta, text_emb)
    ckpt_p = tmp_path / "tiny_2c.pt"
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(cfg)}, ckpt_p)

    lib_p = tmp_path / "exam.jsonl.gz"
    save_library(lib_p, collect_entries(n_games=2, seed_base=7_300_000, threads=1), {"split": "exam"})
    curves_p = tmp_path / "curves.json"
    write_curves(curves_p, {"T4": {t: 25.0 * t for t in range(1, 16)}}, {"curve_source": "sim_bot_relative"})
    out_p = tmp_path / "diag_t4.json"

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "diagnose_move_undo.py"),
            "--ckpt",
            str(ckpt_p),
            "--library",
            str(lib_p),
            "--curves",
            str(curves_p),
            "--tier",
            "T4",
            "--decoding",
            "greedy",
            "--n-games",
            "2",
            "--seedset",
            "smoke",
            "--device",
            "cpu",
            "--threads",
            "2",
            "--out",
            str(out_p),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["tier"] == "T4"
    assert rep["n_games"] == 2
    assert isinstance(rep["paired_diff_treat_minus_ctrl"]["mean"], float)


