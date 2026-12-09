"""Stage 3 Phase 2 unit & integration tests:
1. Empty-shop Freeze guard in ActionFilter (synthetic + live Patch 37.2 BatchEnv).
2. Piecewise steepened Rust opponent curves, max_rung<=5.0, compilation, and resume fingerprints.
3. batch_pack_obs / batch_pack_1d sub-timers in both rollout collectors and metrics.jsonl.
4. Phase 2 gate100 & main_paper18m YAML configs and plain-Chinese task_brief validation.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl.action_filter import (
    A_FREEZE,
    F_FROZEN,
    F_TURN,
    ActionFilter,
    _filter_mask_with_stats,
    _shop_present_layout,
)
from autotavern_rl.env_runner import EnvRunner, build_env_config, taverngym_supports_37_2
from autotavern_rl.episode_buffer import FixedStepRolloutCollector, collect_complete_episodes
from autotavern_rl.opponent_library import (
    DEFAULT_37_2_LADDER_RATIOS,
    format_rung_mix,
    group_by_turn,
    interpolate_tier_curve,
    load_library,
    load_tier_curves,
    normalize_rung_mix,
    relative_ladder_curves,
)
from autotavern_rl.ppo_train import TrainConfig, _validate_rust_library, run_training
from autotavern_rl.rust_library import (
    MAX_STAGE3_TRAIN_RUNG,
    build_piecewise_rung_curve,
    compile_rust_library_spec,
    extrapolate_curve_turns,
    format_rust_rung_mix,
    normalize_rust_rung_mix,
    rust_rung_mix_equal,
    verify_rust_library_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_build_stage3_module():
    spec = importlib.util.spec_from_file_location(
        "build_stage3_library_phase2_test",
        REPO_ROOT / "scripts" / "build_stage3_library.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. Empty-shop Freeze guard
def test_action_filter_blocks_empty_shop_freeze_and_preserves_nonempty_shop():
    layout = _shop_present_layout()
    assert layout is not None
    obs_floats, shop_idx = layout
    assert obs_floats == taverngym.OBS_FLOATS
    assert len(shop_idx) >= 3

    feats = np.zeros((4, obs_floats), dtype=np.float32)
    feats[:, F_TURN] = 0.25
    # Row 0: unfrozen, EMPTY shop -> Freeze MUST be blocked
    # Row 1: unfrozen, 1 card in last shop slot -> Freeze MUST remain legal
    feats[1, shop_idx[-1]] = 1.0
    # Row 2: frozen, non-empty shop -> Freeze blocked by F_FROZEN
    feats[2, F_FROZEN] = 1.0
    feats[2, shop_idx[0]] = 1.0
    # Row 3: empty shop, Freeze is the ONLY legal action -> safety fallback preserves Freeze
    mask = np.zeros((4, 245), dtype=bool)
    mask[:3, [0, A_FREEZE]] = True
    mask[3, A_FREEZE] = True

    out, stats = _filter_mask_with_stats(feats, mask, moves_this_turn=0, no_refreeze=True)
    assert not bool(out[0, A_FREEZE]) and bool(out[0, 0])
    assert bool(out[1, A_FREEZE])
    assert not bool(out[2, A_FREEZE]) and bool(out[2, 0])
    assert bool(out[3, A_FREEZE])  # non-empty safety fallback
    assert stats["freeze"] == 2
    assert stats["empty_fallback"] == 1

    # When no_refreeze=False, empty-shop Freeze is untouched
    out_off, stats_off = _filter_mask_with_stats(feats, mask, moves_this_turn=0, no_refreeze=False)
    assert bool(out_off[0, A_FREEZE])
    assert stats_off["freeze"] == 0

    # Legacy narrow synthetic feature matrix (width != OBS_FLOATS) still skips empty-shop check cleanly
    narrow = np.zeros((1, 32), dtype=np.float32)
    m_narrow = np.zeros((1, 245), dtype=bool)
    m_narrow[0, [0, A_FREEZE]] = True
    out_narrow, _ = _filter_mask_with_stats(narrow, m_narrow, moves_this_turn=0, no_refreeze=True)
    assert bool(out_narrow[0, A_FREEZE])


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_action_filter_empty_shop_freeze_live_37_2_env():
    """Verify against live 37.2 BatchEnv: buying out the shop triggers empty-shop Freeze masking."""
    env = taverngym.BatchEnv(
        n_games=1,
        seed=20261209,
        controlled=(0,),
        config=build_env_config(preset="37.2"),
        threads=1,
    )
    layout = _shop_present_layout()
    assert layout is not None
    _, shop_idx = layout
    af = ActionFilter(n_slots=1, move_cap=6, no_refreeze=True, cancel_cap=2)
    idx = np.array([0], dtype=np.int64)

    saw_nonempty_freeze_kept = False
    saw_empty_freeze_blocked = False
    injected_gold = False
    for _ in range(30):
        obs = env.observe()
        feats = obs["features"]
        mask = obs["action_mask"]
        n_present = int((feats[0, shop_idx] > 0.5).sum())

        # Once we enter Recruit phase (Freeze legal, non-empty shop), top up gold so all shop items can be bought out
        if not injected_gold and mask[0, A_FREEZE] and n_present > 0:
            st = json.loads(env.save(0))
            st["game"]["players"][0]["gold"] = 30
            env.load(0, json.dumps(st))
            injected_gold = True
            obs = env.observe()
            feats = obs["features"]
            mask = obs["action_mask"]
            n_present = int((feats[0, shop_idx] > 0.5).sum())

        filtered = af.apply(feats, mask, idx)
        if mask[0, A_FREEZE]:
            shop_len = len(json.loads(env.save(0))["game"]["players"][0]["shop"])
            if n_present > 0 and feats[0, F_FROZEN] <= 0.5:
                assert shop_len == n_present, f"layout shop count {n_present} != saved shop len {shop_len}"
                assert bool(filtered[0, A_FREEZE]), "Non-empty unfrozen shop must keep Freeze legal"
                saw_nonempty_freeze_kept = True
            elif n_present == 0:
                assert shop_len == 0, f"expected empty shop in save(0), got {shop_len}"
                assert not bool(filtered[0, A_FREEZE]), "Empty shop must mask no-op Freeze"
                saw_empty_freeze_blocked = True
                break

        buy_acts = [a for a in range(8, 16) if mask[0, a]]
        choose_acts = [a for a in range(30, 46) if mask[0, a]]
        if choose_acts:
            act = choose_acts[0]
        elif buy_acts:
            act = buy_acts[0]
        elif mask[0, 0]:
            act = 0
        else:
            act = int(np.flatnonzero(mask[0])[0])
        _, _, info = env.step(np.array([act], dtype=np.int64))
        if not bool(info["rejected"][0]):
            af.record(idx, np.array([act], dtype=np.int64))

    assert saw_nonempty_freeze_kept
    assert saw_empty_freeze_blocked


# ---------------------------------------------------------------- 2. Piecewise steepened Rust curves
def _fake_5tier_curves() -> dict[str, dict[int, float]]:
    fake_entries = [
        {
            "turn": t,
            "board": [],
            "hand": [],
            "tier": 1,
            "source_seed": 1,
            "source_seat": 1,
            "board_stats": int(round(10.0 * (1.25 ** (t - 1)))),
        }
        for t in range(1, 16)
    ]
    lad = relative_ladder_curves(fake_entries, ratios=DEFAULT_37_2_LADDER_RATIOS, max_turn=15, env_preset="37.2")
    return lad["curves"]


def test_normalize_and_format_rust_rung_mix_const_and_piecewise():
    # Pure const matches legacy format_rung_mix bit-for-bit
    raw_const = [{"rung": 2.5, "weight": 0.6}, {"rung": 1.5, "weight": 0.4}]
    norm_c = normalize_rust_rung_mix(raw_const, max_rung=3.5)
    legacy_c = normalize_rung_mix(raw_const, max_rung=3.5)
    assert format_rust_rung_mix(norm_c) == format_rung_mix(legacy_c) == "1.5:0.400000,2.5:0.600000"

    # Legacy 2-tuple / 2-list format accepted identically
    norm_tup = normalize_rust_rung_mix([[2.5, 0.6], [1.5, 0.4]], max_rung=3.5)
    assert rust_rung_mix_equal(norm_c, norm_tup)

    # Mixed const + piecewise normalization and canonical formatting
    mixed = normalize_rust_rung_mix(
        [
            {"early_rung": 2.25, "late_rung": 4.5, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 2.0},
            {"rung": 2.0, "weight": 1.0},
            {"early_rung": 1.75, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 1.0},
        ],
        max_rung=5.0,
    )
    assert [m["kind"] for m in mixed] == ["const", "piecewise", "piecewise"]
    assert sum(m["weight"] for m in mixed) == pytest.approx(1.0)
    assert format_rust_rung_mix(mixed) == "2.0:0.250000,1.75->4.0@T8-13:0.250000,2.25->4.5@T8-13:0.500000"

    # Validation failures
    with pytest.raises(ValueError, match="3.5"):
        normalize_rust_rung_mix(
            [{"early_rung": 2.0, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 1.0}],
            max_rung=3.5,
        )
    with pytest.raises(ValueError, match="early_rung != late_rung"):
        normalize_rust_rung_mix(
            [{"early_rung": 3.0, "late_rung": 3.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 1.0}],
            max_rung=5.0,
        )
    with pytest.raises(ValueError, match="ramp_start_turn < ramp_end_turn"):
        normalize_rust_rung_mix(
            [{"early_rung": 2.0, "late_rung": 4.0, "ramp_start_turn": 13, "ramp_end_turn": 13, "weight": 1.0}],
            max_rung=5.0,
        )
    with pytest.raises(ValueError, match="cannot mix"):
        normalize_rust_rung_mix(
            [{"rung": 2.0, "early_rung": 2.0, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 1.0}],
            max_rung=5.0,
        )
    with pytest.raises(ValueError, match="duplicate piecewise"):
        normalize_rust_rung_mix(
            [
                {"early_rung": 2.0, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 0.5},
                {"early_rung": 2.0, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 0.5},
            ],
            max_rung=5.0,
        )
    # Default max_rung in _validate_rust_library stays 3.5 unless explicitly raised up to 5.0
    with pytest.raises(ValueError, match="3.5"):
        _validate_rust_library({"rung_mix": [{"rung": 4.0, "weight": 1.0}]}, controlled=(0,))
    ok_p2 = _validate_rust_library(
        {"max_rung": 5.0, "rung_mix": [{"early_rung": 2.0, "late_rung": 4.5, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 1.0}]},
        controlled=(0,),
    )
    assert ok_p2 is not None and ok_p2["max_rung"] == 5.0
    with pytest.raises(ValueError, match="5.0"):
        _validate_rust_library({"max_rung": MAX_STAGE3_TRAIN_RUNG + 0.5}, controlled=(0,))

    # P1 regression #1: [1, 9] double-normalization float round-trip stays equal (both new dicts & legacy tuples)
    m_19_a = normalize_rust_rung_mix([{"rung": 1.5, "weight": 1.0}, {"rung": 2.5, "weight": 9.0}], max_rung=3.5)
    m_19_b = normalize_rust_rung_mix(m_19_a, max_rung=3.5)
    m_19_legacy = normalize_rust_rung_mix([[1.5, m_19_a[0]["weight"]], [2.5, m_19_a[1]["weight"]]], max_rung=3.5)
    assert rust_rung_mix_equal(m_19_a, m_19_b)
    assert rust_rung_mix_equal(m_19_a, m_19_legacy)

    # P1 regression #2: piecewise ramp_end_turn > late must fail fast in both _validate_rust_library & curve builder
    with pytest.raises(ValueError, match="exceeds.*late"):
        _validate_rust_library(
            {
                "max_rung": 5.0,
                "late": 20,
                "rung_mix": [{"early_rung": 2.0, "late_rung": 4.5, "ramp_start_turn": 8, "ramp_end_turn": 25, "weight": 1.0}],
            },
            controlled=(0,),
        )
    with pytest.raises(ValueError, match="exceeds target_max_turn/late"):
        build_piecewise_rung_curve(
            _fake_5tier_curves(),
            early_rung=2.0,
            late_rung=4.5,
            ramp_start_turn=8,
            ramp_end_turn=25,
            target_max_turn=20,
        )


def test_build_piecewise_rung_curve_smoothness_and_no_extrapolation_overshoot():
    curves = _fake_5tier_curves()
    pw = build_piecewise_rung_curve(
        curves,
        early_rung=2.0,
        late_rung=4.5,
        ramp_start_turn=8,
        ramp_end_turn=13,
        target_max_turn=20,
    )
    c_early = extrapolate_curve_turns(interpolate_tier_curve(curves, 2.0), target_max_turn=20)
    c_late = extrapolate_curve_turns(interpolate_tier_curve(curves, 4.5), target_max_turn=20)

    # Turns 1..8 match early_rung exactly
    for t in range(1, 9):
        assert pw[t] == pytest.approx(c_early[t], rel=1e-6)
    # Turns 9..12 sit strictly between early and late and increase monotonically
    for t in range(9, 13):
        assert c_early[t] < pw[t] < c_late[t]
    for t in range(2, 21):
        assert pw[t] > pw[t - 1]
    # Turns 13..20 match late_rung's extrapolated curve EXACTLY (no ramp-window overshoot at T16..T20!)
    for t in range(13, 21):
        assert pw[t] == pytest.approx(c_late[t], rel=1e-6)

    # Also verify non-proportional tier curves (different late growth rates on T4 vs T5) match constant late_rung at T13..T20
    uneven = {k: dict(v) for k, v in curves.items()}
    uneven["T5"] = {t: float(v * (1.03 ** max(0, t - 11))) for t, v in uneven["T5"].items()}
    pw_u = build_piecewise_rung_curve(
        uneven, early_rung=2.0, late_rung=4.5, ramp_start_turn=8, ramp_end_turn=13, target_max_turn=20
    )
    c_late_u = extrapolate_curve_turns(interpolate_tier_curve(uneven, 4.5), target_max_turn=20)
    for t in range(13, 21):
        assert pw_u[t] == pytest.approx(c_late_u[t], rel=1e-9)


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_piecewise_rust_library_compile_verify_and_ppo_resume(tmp_path: Path, tiny_model_cfg):
    mod = _load_build_stage3_module()
    lib_dir = tmp_path / "lib"
    mod.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_080_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_580_000,
        verify_pool_size=16,
        threads=2,
    )
    train_lib = lib_dir / "s3_train_37_2.jsonl.gz"
    curves_p = lib_dir / "curves_37_2_bot_relative.json"
    entries, _ = load_library(train_lib)
    curves, _ = load_tier_curves(curves_p)

    phase2_mix = [
        {"rung": 2.0, "weight": 0.10},
        {"rung": 3.25, "weight": 0.15},
        {"early_rung": 1.75, "late_rung": 4.0, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 0.25},
        {"early_rung": 2.25, "late_rung": 4.5, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 0.25},
        {"rung": 3.5, "weight": 0.10},
        {"rung": 4.0, "weight": 0.10},
        {"rung": 4.5, "weight": 0.05},
    ]
    spec, cstats = compile_rust_library_spec(
        group_by_turn(entries),
        curves,
        seats=[1, 2, 3, 4, 5, 6, 7],
        rung_mix=phase2_mix,
        pool_size_per_round=32,
        late=20,
        extras=True,
        max_rung=5.0,
    )
    assert "1.75->4.0@T8-13:0.250000" in cstats["rung_mix_formatted"]
    # Verify Rust cum_bits encode exact cumulative weights ending at IEEE-754 1.0
    import struct

    one_bits = struct.unpack("<Q", struct.pack("<d", 1.0))[0]
    for pool in spec["pools"]:
        cb = pool["cum_bits"]
        assert cb[-1] == one_bits
        probs = [struct.unpack("<d", struct.pack("<Q", b))[0] for b in cb]
        assert all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))
        assert probs[-1] == pytest.approx(1.0)
    report = verify_rust_library_spec(spec, preset="37.2", controlled=(0,), check_steps=6, fail_on_dropped=True)
    assert report["lib_errors"] == 0
    assert report["dropped_trinkets"] == 0
    assert report["dropped_secrets"] == 0

    # End-to-end PPO train + resume + mismatch guard + batch_pack sub-timers
    tcfg = TrainConfig(
        seed=142,
        mode="bots",
        n_games_per_rank=4,
        threads_per_rank=2,
        total_iterations=1,
        minibatch_size=32,
        micro_batch_size=16,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        dashboard_every_iters=0,
        slim_every_iters=0,
        watchdog_enabled=False,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        env_preset="37.2",
        rollout_mode="fixed_step",
        rollout_steps=12,
        rust_library={
            "seats": [1, 2, 3, 4, 5, 6, 7],
            "rung_mix": phase2_mix,
            "max_rung": 5.0,
            "pool_size_per_round": 24,
            "late": 20,
            "extras": True,
        },
        placement_reward={"scheme": "first_place_mild", "start_decisions": 0, "end_decisions": 0, "standardize": True},
    )
    run_dir = tmp_path / "run_p2"
    mp = run_training(tiny_model_cfg, tcfg, run_dir, device_override="cpu", library_path=train_lib, curves_path=curves_p)
    rec = json.loads(mp.read_text(encoding="utf-8").splitlines()[0])
    assert rec["t_batch_pack_obs"] >= 0.0
    assert rec["t_batch_pack_1d"] >= 0.0
    assert rec["per_rank"]["0"]["t_batch_pack_obs"] >= 0.0
    assert rec["per_rank"]["0"]["t_batch_pack_1d"] >= 0.0
    assert rec["t_batch_pack"] >= rec["t_batch_pack_obs"] + rec["t_batch_pack_1d"] - 1e-6

    # Mutating piecewise ramp_end_turn across --resume must fail fast
    bad_mix = [dict(x) for x in phase2_mix]
    bad_mix[2] = {**bad_mix[2], "ramp_end_turn": 14}
    bad_cfg = TrainConfig(**{**asdict(tcfg), "total_iterations": 2})
    bad_cfg.rust_library = {**tcfg.rust_library, "rung_mix": bad_mix}
    with pytest.raises(ValueError, match="rung_mix mismatch"):
        run_training(tiny_model_cfg, bad_cfg, run_dir, resume=True, device_override="cpu", library_path=train_lib, curves_path=curves_p)

    # Matching resume advances to iter 2 cleanly
    good_cfg = TrainConfig(**{**asdict(tcfg), "total_iterations": 2})
    run_training(tiny_model_cfg, good_cfg, run_dir, resume=True, device_override="cpu", library_path=train_lib, curves_path=curves_p)
    rows2 = [json.loads(x) for x in mp.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows2) == 2


# ---------------------------------------------------------------- 3. batch_pack sub-timers on both collectors
def test_batch_pack_obs_and_1d_subtimers_in_both_collectors(tiny_model, tiny_adapter):
    bw = collect_complete_episodes(
        runner=EnvRunner(n_games=2, seed=21, threads=1),
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=32,
        device=torch.device("cpu"),
    )
    assert bw is not None
    tw = bw.stats["timing"]
    assert tw["batch_pack_obs"] >= 0.0 and tw["batch_pack_1d"] >= 0.0
    assert tw["batch_pack"] >= tw["batch_pack_obs"] + tw["batch_pack_1d"] - 1e-6

    col = FixedStepRolloutCollector(EnvRunner(n_games=2, seed=22, threads=1), controlled=(0,))
    bf = col.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=16, device=torch.device("cpu"))
    assert bf is not None
    tf = bf.stats["timing"]
    assert tf["batch_pack_obs"] >= 0.0 and tf["batch_pack_1d"] >= 0.0
    assert tf["batch_pack"] >= tf["batch_pack_obs"] + tf["batch_pack_1d"] - 1e-6


# ---------------------------------------------------------------- 4. Phase 2 YAML configs validation
def test_stage3_phase2_yaml_configs_valid_and_clean():
    for name, expected_iters in (
        ("ppo_stage3_phase2_gate100.yaml", 100),
        ("ppo_stage3_phase2_main_paper18m.yaml", 1250),
    ):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / name)
        cfg.check_reserved()
        assert cfg.env_preset == "37.2"
        assert cfg.rollout_mode == "fixed_step"
        assert cfg.total_iterations == expected_iters
        assert cfg.allow_tf32 is True
        assert cfg.micro_batch_size == 2048
        assert cfg.n_games_per_rank == 256
        assert cfg.entropy_coef == pytest.approx(0.002)
        assert cfg.placement_reward["scheme"] == "first_place_mild"
        assert cfg.placement_reward["start_decisions"] == 0
        assert cfg.placement_reward["end_decisions"] == 0

        rlib = _validate_rust_library(cfg.rust_library, controlled=(0,))
        assert rlib is not None
        assert rlib["max_rung"] == 5.0
        pw_weight = sum(x["weight"] for x in rlib["rung_mix"] if x["kind"] == "piecewise")
        assert pw_weight == pytest.approx(0.50)

        assert isinstance(cfg.task_brief, dict)
        for key in ("tag", "what", "why", "watch"):
            val = cfg.task_brief[key]
            assert len(val) >= 6
            assert "~" not in val, f"Avoid half-width ~ in Chinese task_brief.{key}: {val}"
            assert ":\\" not in val and "/home/" not in val
