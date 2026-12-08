"""Stage 3 / S3-M2 tests: first-place reward shaping, Rust LibrarySpec compiler/builder,
R1-37.2 chunk-invariant Rust backend + T5, env_preset propagation, and fixed-step PPO integration."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl import eval_suite
from autotavern_rl.env_runner import (
    DEFAULT_PATCH_37_2_PRESET,
    EnvRunner,
    assert_env_preset_supported,
    taverngym_capabilities,
    taverngym_supports_37_2,
)
from autotavern_rl.episode_buffer import FixedStepRolloutCollector
from autotavern_rl.eval_bench import evaluate_vs_bots
from autotavern_rl.eval_r1 import evaluate_r1, merge_r1
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.opponent_library import (
    DEFAULT_37_2_LADDER_RATIOS,
    collect_entries,
    early_turn_collision_report,
    group_by_turn,
    interpolate_tier_curve,
    load_library,
    load_tier_curves,
    normalize_rung_mix,
    relative_ladder_curves,
    save_library,
    write_relative_curves,
)
from autotavern_rl.placement_reward import (
    LINEAR_PLACEMENT_REWARDS,
    LINEAR_REWARD_STD,
    PRESET_PLACEMENT_REWARDS,
    PlacementRewardSchedule,
    linear_placement_reward,
    standardize_placement_rewards,
    validate_placement_reward_cfg,
)
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training
from autotavern_rl.rust_library import (
    compile_rust_library_spec,
    derive_rank_run_seed,
    extrapolate_curve_turns,
    verify_rust_library_spec,
)
from autotavern_rl.stats import SEEDSET_SMOKE

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_build_stage3_module():
    spec = importlib.util.spec_from_file_location(
        "build_stage3_library_test",
        REPO_ROOT / "scripts" / "build_stage3_library.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. First-place reward unit tests
def test_placement_reward_presets_zero_mean_std_matched_and_monotone():
    assert np.isclose(np.mean(LINEAR_PLACEMENT_REWARDS), 0.0, atol=1e-12)
    assert np.isclose(LINEAR_REWARD_STD, np.sqrt(3.0 / 7.0), atol=1e-12)

    for name, table in PRESET_PLACEMENT_REWARDS.items():
        arr = np.asarray(table, dtype=np.float64)
        assert len(arr) == 8, name
        assert np.all(np.diff(arr) < 0.0), f"{name} must be strictly decreasing"
        assert np.isclose(arr.mean(), 0.0, atol=1e-12), f"{name} must be zero-mean"
        assert np.isclose(arr.std(), LINEAR_REWARD_STD, atol=1e-12), f"{name} std mismatch"

    # Mild preset increases 1st-vs-4th gap compared to linear
    lin_gap = LINEAR_PLACEMENT_REWARDS[0] - LINEAR_PLACEMENT_REWARDS[3]
    mild = PRESET_PLACEMENT_REWARDS["first_place_mild"]
    mild_gap = mild[0] - mild[3]
    assert mild_gap > 1.4 * lin_gap
    assert mild[0] > 1.25 and mild[7] > -0.90


def test_placement_reward_schedule_annealing_and_validation():
    sched = validate_placement_reward_cfg(
        {
            "scheme": "first_place_mild",
            "start_decisions": 1_000_000,
            "end_decisions": 3_000_000,
            "standardize": True,
        }
    )
    assert sched is not None
    assert sched.alpha_at(0) == 0.0
    assert sched.alpha_at(1_000_000) == 0.0
    assert sched.alpha_at(2_000_000) == pytest.approx(0.5)
    assert sched.alpha_at(3_000_000) == 1.0
    assert sched.alpha_at(9_999_999) == 1.0

    # At alpha=0, delta is identically 0.0 for all placements; placement=0 always has delta=0.0
    for pl in range(0, 9):
        assert sched.delta_for_placement(pl, 500_000) == 0.0
    assert sched.delta_for_placement(0, 5_000_000) == 0.0
    assert sched.reward_for_placement(1, 3_000_000) == pytest.approx(
        linear_placement_reward(1) + sched.delta_for_placement(1, 3_000_000)
    )

    # Mid-ramp table stays zero-mean and strictly decreasing
    mid_t = np.asarray(sched.table_at(2_000_000), dtype=np.float64)
    assert np.isclose(mid_t.mean(), 0.0, atol=1e-12)
    assert np.all(np.diff(mid_t) < 0.0)

    # Validation errors
    with pytest.raises(ValueError, match="strictly decreasing"):
        standardize_placement_rewards([1.0, 1.0, 0.5, 0.2, 0.0, -0.2, -0.5, -1.0])
    with pytest.raises(ValueError, match="end_decisions"):
        validate_placement_reward_cfg({"scheme": "first_place_mild", "start_decisions": 100, "end_decisions": 50})
    with pytest.raises(ValueError, match="custom_rewards"):
        validate_placement_reward_cfg({"scheme": "custom"})
    with pytest.raises(ValueError, match="Unknown placement_reward"):
        validate_placement_reward_cfg({"scheme": "linear", "bogus": 1})
    with pytest.raises(ValueError, match="always standardized"):
        validate_placement_reward_cfg({"scheme": "first_place_mild", "standardize": False})


# ---------------------------------------------------------------- 2. Rust LibrarySpec compiler & extrapolation
def test_extrapolate_curve_and_rank_seed_decorrelation():
    s0 = derive_rank_run_seed(42, 0)
    s1 = derive_rank_run_seed(42, 1)
    assert s0 != s1
    assert s0 == derive_rank_run_seed(42, 0)

    base = {t: float(10.0 * (1.20 ** (t - 1))) for t in range(1, 16)}
    ext = extrapolate_curve_turns(base, target_max_turn=20)
    assert max(ext) == 20
    assert ext[15] == pytest.approx(base[15])
    assert ext[16] == pytest.approx(base[15] * 1.20, rel=1e-4)
    assert ext[20] == pytest.approx(base[15] * (1.20**5), rel=1e-4)


def test_5tier_curves_and_training_rung_cap(tmp_path: Path):
    fake_entries = [
        {"turn": t, "board": [], "hand": [], "tier": 1, "source_seed": 1, "source_seat": 1, "board_stats": 10 * t}
        for t in range(1, 16)
    ]
    lad = relative_ladder_curves(fake_entries, ratios=DEFAULT_37_2_LADDER_RATIOS, max_turn=15, env_preset="37.2")
    assert set(lad["curves"].keys()) == {"T1", "T2", "T3", "T4", "T5"}
    assert lad["curves"]["T5"][15] == pytest.approx(150.0 * 5.0625)

    p = tmp_path / "curves_5.json"
    lib_dummy = tmp_path / "dummy.gz"
    lib_dummy.write_bytes(b"ok")
    write_relative_curves(p, lad, [lib_dummy])
    loaded, meta = load_tier_curves(p)
    assert "T5" in loaded and meta["env_preset"] == "37.2"
    c45 = interpolate_tier_curve(loaded, 4.5)
    assert c45[15] == pytest.approx(np.sqrt(loaded["T4"][15] * loaded["T5"][15]))

    # Training rung cap <= 3.5 rejects 4.0
    with pytest.raises(ValueError, match="3.5"):
        normalize_rung_mix([{"rung": 4.0, "weight": 1.0}], max_rung=3.5)
    ok_mix = normalize_rung_mix([{"rung": 2.0, "weight": 1.0}, {"rung": 3.5, "weight": 1.0}], max_rung=3.5)
    assert ok_mix == [(2.0, 0.5), (3.5, 0.5)]


# ---------------------------------------------------------------- 3. Live 37.2 engine tests
@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_build_stage3_library_and_verify_t1_t5(tmp_path: Path):
    mod = _load_build_stage3_module()
    # Overlapping seed ranges must fail fast
    with pytest.raises(ValueError, match="overlap"):
        mod.build_stage3_library(
            out_dir=tmp_path / "bad",
            train_bot_games=5,
            train_bot_seed_base=9_000_000,
            exam_bot_games=5,
            exam_bot_seed_base=9_000_002,
            threads=1,
        )

    out_dir = tmp_path / "s3_lib"
    summary = mod.build_stage3_library(
        out_dir=out_dir,
        train_bot_games=3,
        train_bot_seed_base=9_010_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_510_000,
        max_turn=15,
        late_extrapolate_turn=20,
        verify_pool_size=16,
        threads=2,
    )
    assert summary["env_preset"] == "37.2"
    assert summary["split_overlap_seeds"] == 0
    assert summary["tiers"] == ["T1", "T2", "T3", "T4", "T5"]
    for tier in ("T1", "T2", "T3", "T4", "T5"):
        assert summary["rust_verify"][tier]["lib_errors"] == 0
        assert summary["rust_verify"][tier]["dropped_trinkets"] == 0
        assert summary["rust_verify"][tier]["dropped_secrets"] == 0
    assert set(summary["early_turn_collisions"].keys()) == {"1", "2", "3"}

    tr_entries, tr_meta = load_library(out_dir / "s3_train_37_2.jsonl.gz")
    ex_entries, ex_meta = load_library(out_dir / "s3_exam_37_2.jsonl.gz")
    assert tr_meta["split"] == "train" and tr_meta["env_preset"] == "37.2"
    assert ex_meta["split"] == "exam" and ex_meta["env_preset"] == "37.2"
    assert len({e["source_seed"] for e in tr_entries} & {e["source_seed"] for e in ex_entries}) == 0
    assert early_turn_collision_report(tr_entries, ex_entries, max_turn=3)["1"]["exam_entries"] > 0


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_eval_r1_rust_backend_bit_identical_across_chunks_and_t5(tiny_model, tiny_adapter, tmp_path: Path):
    mod = _load_build_stage3_module()
    lib_dir = tmp_path / "lib"
    mod.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_020_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_520_000,
        verify_pool_size=16,
        threads=2,
    )
    exam_path = lib_dir / "s3_exam_37_2.jsonl.gz"
    curves, _ = load_tier_curves(lib_dir / "curves_37_2_bot_relative.json")

    # Full 16-game run vs two 8-game chunks must match bit-for-bit on greedy decoding!
    full = evaluate_r1(
        tiny_model,
        tiny_adapter,
        tier="T1",
        library_path=exam_path,
        curves=curves,
        n_games=16,
        seedset=SEEDSET_SMOKE,
        decoding="greedy",
        threads=2,
        out_games=tmp_path / "full.jsonl",
        curve_source="sim_bot_relative",
        env_preset="37.2",
        library_backend="rust",
        rust_pool_size=32,
        rust_late=20,
    )
    c0 = evaluate_r1(
        tiny_model,
        tiny_adapter,
        tier="T1",
        library_path=exam_path,
        curves=curves,
        n_games=8,
        k_offset=0,
        seedset=SEEDSET_SMOKE,
        decoding="greedy",
        threads=2,
        out_games=tmp_path / "c0.jsonl",
        curve_source="sim_bot_relative",
        env_preset="37.2",
        library_backend="rust",
        rust_pool_size=32,
        rust_late=20,
    )
    c1 = evaluate_r1(
        tiny_model,
        tiny_adapter,
        tier="T1",
        library_path=exam_path,
        curves=curves,
        n_games=8,
        k_offset=8,
        seedset=SEEDSET_SMOKE,
        decoding="greedy",
        threads=2,
        out_games=tmp_path / "c1.jsonl",
        curve_source="sim_bot_relative",
        env_preset="37.2",
        library_backend="rust",
        rust_pool_size=32,
        rust_late=20,
    )
    rows_full = [json.loads(x) for x in (tmp_path / "full.jsonl").read_text(encoding="utf-8").splitlines()]
    rows_chunks = [
        json.loads(x)
        for p in (tmp_path / "c0.jsonl", tmp_path / "c1.jsonl")
        for x in p.read_text(encoding="utf-8").splitlines()
    ]
    merged = merge_r1([c0, c1], rows_chunks)
    assert full["library_backend"] == "rust" == merged["library_backend"]
    assert full["env_preset"] == "37.2" == merged["env_preset"]
    assert full["rust_lib_errors"] == 0 == merged["rust_lib_errors"]
    assert [r["placement"] for r in rows_full] == [r["placement"] for r in sorted(rows_chunks, key=lambda x: x["k"])]
    assert full["avg_placement"]["mean"] == merged["avg_placement"]["mean"]
    assert full["diag"] == merged["diag"]
    assert full["scale"]["n"] == merged["scale"]["n"]
    assert full["scale"]["frac_in_0.5_2"] == merged["scale"]["frac_in_0.5_2"]

    # T5 exam-only tier runs cleanly on Rust backend
    t5 = evaluate_r1(
        tiny_model,
        tiny_adapter,
        tier="T5",
        library_path=exam_path,
        curves=curves,
        n_games=8,
        seedset=SEEDSET_SMOKE,
        decoding="greedy",
        threads=2,
        curve_source="sim_bot_relative",
        env_preset="37.2",
        library_backend="rust",
        rust_pool_size=32,
        rust_late=20,
    )
    assert t5["tier"] == "T5" and t5["rust_lib_errors"] == 0

    # Refuses non-37.2 exam library when env_preset="37.2"
    legacy_exam = tmp_path / "legacy_exam.jsonl.gz"
    save_library(legacy_exam, collect_entries(n_games=1, seed_base=7_111_000, threads=1), {"split": "exam"})
    with pytest.raises(ValueError, match="env_preset='37.2'"):
        evaluate_r1(
            tiny_model,
            tiny_adapter,
            tier="T1",
            library_path=legacy_exam,
            curves=curves,
            n_games=4,
            seedset=SEEDSET_SMOKE,
            decoding="greedy",
            threads=1,
            curve_source="sim_bot_relative",
            env_preset="37.2",
        )


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_fixed_step_collector_first_place_reward_and_reset_index(tiny_model, tiny_adapter):
    sched = validate_placement_reward_cfg({"scheme": "first_place_mild", "start_decisions": 0, "end_decisions": 0})
    assert sched is not None
    # Collect with gamma=1.0, gae_lambda=1.0 so returns[start] == terminal shaped reward for complete episodes!
    runner = EnvRunner(n_games=8, seed=404, threads=2, controlled=(0,), preset=DEFAULT_PATCH_37_2_PRESET)
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    batch = collector.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=64,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=1.0,
        reward_schedule=sched,
        total_decisions=0,
    )
    assert batch is not None
    assert batch.stats["reward_alpha"] == 1.0
    assert batch.stats["reward_scheme"] == "first_place_mild"
    assert batch.has_placement.any(), "Expected at least one completed game in 8 games x 64 steps"

    # With gamma=1.0, gae_lambda=1.0, and terminal-only rewards (no rejected steps in buffer),
    # every transition in a completed episode has MC return == shaped(placement)!
    done_idx = np.flatnonzero(batch.has_placement)
    expected_returns = np.array(
        [sched.reward_for_placement(int(batch.placements[i]) + 1, 0) for i in done_idx], dtype=np.float32
    )
    assert np.allclose(batch.returns[done_idx], expected_returns, atol=1e-5)

    # First-minibatch ratio error invariant still holds (< 1e-4) and v_vs_aux diagnostic is finite
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    tcfg = TrainConfig(minibatch_size=64, micro_batch_size=32, epochs=1)
    upd = ppo_update_step(
        tiny_model,
        opt,
        batch,
        tiny_adapter,
        tcfg,
        torch.device("cpu"),
        reward_table=sched.table_at(0),
    )
    assert upd["first_mb_ratio_max_err"] < 1e-4
    assert np.isfinite(upd["v_vs_aux_reward_gap"])
    assert np.isfinite(upd["v_vs_aux_reward_mae"]) and upd["v_vs_aux_reward_mae"] >= 0.0

    # Verify _reset_game advances Episode.index when Rust library is attached (never replays index=0)
    entries = collect_entries(n_games=2, seed_base=9_030_000, threads=1, max_turn=5, include_stats=True, preset="37.2")
    lad = relative_ladder_curves(entries, ratios=DEFAULT_37_2_LADDER_RATIOS, max_turn=5, env_preset="37.2")
    spec, _ = compile_rust_library_spec(
        group_by_turn(entries),
        lad["curves"],
        seats=[1, 2, 3, 4, 5, 6, 7],
        rung_mix=[(2.0, 1.0)],
        pool_size_per_round=16,
        late=10,
    )
    runner_lib = EnvRunner(n_games=2, seed=505, threads=1, controlled=(0,), preset="37.2", library=spec)
    col_lib = FixedStepRolloutCollector(runner_lib, controlled=(0,), library=spec)
    col_lib._ensure_env(tiny_model)
    idx_before = col_lib._env.episode_index(0)
    col_lib._reset_game(0)
    idx_after = col_lib._env.episode_index(0)
    assert idx_after > idx_before and idx_after != 0


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_ppo_train_rust_library_and_first_place_reward_resume(tmp_path: Path, tiny_model_cfg):
    mod = _load_build_stage3_module()
    lib_dir = tmp_path / "lib"
    mod.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_040_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_540_000,
        verify_pool_size=16,
        threads=2,
    )
    train_lib = lib_dir / "s3_train_37_2.jsonl.gz"
    curves_p = lib_dir / "curves_37_2_bot_relative.json"

    tcfg = TrainConfig(
        seed=77,
        mode="bots",
        n_games_per_rank=4,
        threads_per_rank=2,
        total_iterations=2,
        minibatch_size=64,
        micro_batch_size=32,
        checkpoint_every_iters=2,
        eval_every_iters=0,
        dashboard_every_iters=0,
        slim_every_iters=0,
        watchdog_enabled=False,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        env_preset="37.2",
        rollout_mode="fixed_step",
        rollout_steps=16,
        rust_library={
            "seats": [1, 2, 3, 4, 5, 6, 7],
            "rung_mix": [{"rung": 1.5, "weight": 0.4}, {"rung": 2.5, "weight": 0.6}],
            "max_rung": 3.5,
            "pool_size_per_round": 16,
            "late": 20,
            "extras": True,
        },
        placement_reward={
            "scheme": "first_place_mild",
            "start_decisions": 0,
            "end_decisions": 128,
            "standardize": True,
        },
    )
    run_dir = tmp_path / "run_s3_m2"
    metrics_p = run_training(
        tiny_model_cfg,
        tcfg,
        run_dir,
        device_override="cpu",
        library_path=train_lib,
        curves_path=curves_p,
    )
    rows = [json.loads(x) for x in metrics_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) == 2
    assert rows[0]["reward_scheme"] == "first_place_mild"
    assert rows[0]["reward_alpha"] == 0.0
    assert rows[1]["reward_alpha"] > 0.0
    assert rows[0]["rust_lib_errors"] == 0.0 and rows[1]["rust_lib_errors"] == 0.0
    assert np.isfinite(rows[1]["v_vs_aux_reward_mae"])

    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["extra"]["rust_lib_rung_mix"] == "1.5:0.400000,2.5:0.600000"
    assert man["extra"]["reward_scheme"] == "first_place_mild"

    # Resume with mismatched rung_mix must fail fast
    bad_resume = TrainConfig(**{**asdict(tcfg), "total_iterations": 3})
    bad_resume.rust_library = {**tcfg.rust_library, "rung_mix": [{"rung": 2.0, "weight": 1.0}]}
    with pytest.raises(ValueError, match="rung_mix mismatch"):
        run_training(
            tiny_model_cfg,
            bad_resume,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
        )

    # Resume with mutated rust_library compilation param (sigma) must fail fast
    bad_sigma = TrainConfig(**{**asdict(tcfg), "total_iterations": 3})
    bad_sigma.rust_library = {**tcfg.rust_library, "sigma": 0.10}
    with pytest.raises(ValueError, match="rust_library compilation settings"):
        run_training(
            tiny_model_cfg,
            bad_sigma,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
        )

    # Resume with changed placement_reward objective (e.g. switching to linear) must fail fast
    bad_reward = TrainConfig(**{**asdict(tcfg), "total_iterations": 3})
    bad_reward.placement_reward = {"scheme": "linear", "start_decisions": 0, "end_decisions": 0}
    with pytest.raises(ValueError, match="placement_reward schedule across --resume"):
        run_training(
            tiny_model_cfg,
            bad_reward,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
        )

    # Matching resume advances to iter 3 cleanly
    good_resume = TrainConfig(**{**asdict(tcfg), "total_iterations": 3})
    run_training(
        tiny_model_cfg,
        good_resume,
        run_dir,
        resume=True,
        device_override="cpu",
        library_path=train_lib,
        curves_path=curves_p,
    )
    rows3 = [json.loads(x) for x in metrics_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows3) == 3 and rows3[2]["reward_alpha"] == 1.0


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_codex_audit_guards_overwrite_exam_curves_and_pre_update_abort(tmp_path: Path, tiny_model_cfg, monkeypatch):
    mod = _load_build_stage3_module()
    lib_dir = tmp_path / "lib_v1"
    mod.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_060_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_560_000,
        verify_pool_size=16,
        threads=2,
    )

    # 1. Refusing to overwrite existing frozen artifacts in out_dir
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        mod.build_stage3_library(
            out_dir=lib_dir,
            train_bot_games=2,
            train_bot_seed_base=9_060_000,
            exam_bot_games=2,
            exam_bot_seed_base=9_560_000,
            verify_pool_size=16,
            threads=1,
        )

    # 2. Refusing 4-tier reference curves (missing T5) and exam-contaminated curves BEFORE writing anything
    curves_obj = json.loads((lib_dir / "curves_37_2_bot_relative.json").read_text(encoding="utf-8"))
    curves_4 = json.loads(json.dumps(curves_obj))
    del curves_4["curves"]["T5"]
    c4_path = tmp_path / "curves_4tier.json"
    c4_path.write_text(json.dumps(curves_4), encoding="utf-8")
    out_bad4 = tmp_path / "out_bad4"
    with pytest.raises(ValueError, match="T5"):
        mod.build_stage3_library(
            out_dir=out_bad4,
            train_bot_games=2,
            train_bot_seed_base=9_061_000,
            exam_bot_games=2,
            exam_bot_seed_base=9_561_000,
            reference_curves=c4_path,
            threads=1,
        )
    assert not any(out_bad4.iterdir())

    curves_exam = json.loads(json.dumps(curves_obj))
    curves_exam["library_sha256"]["s3_exam_37_2.jsonl.gz"] = "a" * 64
    ce_path = tmp_path / "curves_with_exam.json"
    ce_path.write_text(json.dumps(curves_exam), encoding="utf-8")
    out_bade = tmp_path / "out_bade"
    with pytest.raises(ValueError, match="exam"):
        mod.build_stage3_library(
            out_dir=out_bade,
            train_bot_games=2,
            train_bot_seed_base=9_062_000,
            exam_bot_games=2,
            exam_bot_seed_base=9_562_000,
            reference_curves=ce_path,
            threads=1,
        )
    assert not any(out_bade.iterdir())

    # 3. Runtime rust_lib_errors > 0 must abort BEFORE ppo_update_step is called
    import autotavern_rl.ppo_train as ppo_mod

    update_called = {"n": 0}
    real_update = ppo_mod.ppo_update_step

    def _spy_update(*a, **k):
        update_called["n"] += 1
        return real_update(*a, **k)

    real_collect = FixedStepRolloutCollector.collect

    def _faulty_collect(self, *a, **k):
        b = real_collect(self, *a, **k)
        assert b is not None
        b.stats["rust_lib_errors"] = 1.0
        return b

    monkeypatch.setattr(ppo_mod, "ppo_update_step", _spy_update)
    monkeypatch.setattr(FixedStepRolloutCollector, "collect", _faulty_collect)

    tcfg = TrainConfig(
        seed=88,
        mode="bots",
        n_games_per_rank=2,
        threads_per_rank=1,
        total_iterations=1,
        minibatch_size=16,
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
        rollout_steps=8,
        rust_library={
            "seats": [1, 2, 3, 4, 5, 6, 7],
            "rung_mix": [{"rung": 2.0, "weight": 1.0}],
            "pool_size_per_round": 16,
            "late": 20,
        },
    )
    with pytest.raises(RuntimeError, match="Aborting iter 1 before PPO update"):
        run_training(
            tiny_model_cfg,
            tcfg,
            tmp_path / "run_abort",
            device_override="cpu",
            library_path=lib_dir / "s3_train_37_2.jsonl.gz",
            curves_path=lib_dir / "curves_37_2_bot_relative.json",
        )
    assert update_called["n"] == 0, "ppo_update_step must NOT run when rust_lib_errors > 0"


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_eval_suite_37_2_preset_and_vs_bots(tiny_model_cfg, tiny_adapter, static_meta_table, bench_root, tmp_path: Path):
    mod = _load_build_stage3_module()
    lib_dir = tmp_path / "lib"
    mod.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_050_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_550_000,
        verify_pool_size=16,
        threads=2,
    )
    text = np.zeros((static_meta_table.shape[0], tiny_model_cfg.text_emb_dim), dtype=np.float32)
    m = EntityTransformerPolicy(tiny_model_cfg, tiny_adapter.dims, static_meta_table, text)
    cand = tmp_path / "cand_372.pt"
    torch.save({"model": m.state_dict(), "model_cfg": asdict(tiny_model_cfg), "meta": {}}, cand)
    pool = tmp_path / "pool"
    pool.mkdir()
    ref = pool / "s3_ref.pt"
    torch.save({"model": m.state_dict(), "model_cfg": asdict(tiny_model_cfg), "meta": {}}, ref)

    vb = evaluate_vs_bots(m, tiny_adapter, n_games=2, seed=101, threads=1, device=torch.device("cpu"), env_preset="37.2")
    assert vb["completed_games"] == 2.0

    out_dir = tmp_path / "evals"
    rc = eval_suite.main(
        [
            "--ckpt", str(cand),
            "--name", "cand372",
            "--out", str(out_dir),
            "--seedset", "smoke",
            "--env-preset", "37.2",
            "--r1-tiers", "T0,T1,T5",
            "--r1-games", "8",
            "--r1-chunk", "4",
            "--r1-backend", "rust",
            "--r1-rust-pool-size", "16",
            "--r2", "network",
            "--r2-max-per-scenario", "1",
            "--bench-root", str(bench_root),
            "--r3-pool", str(pool),
            "--r3-tables", "2",
            "--r3-chunk", "2",
            "--decoding", "greedy",
            "--library", str(lib_dir / "s3_exam_37_2.jsonl.gz"),
            "--curves", str(lib_dir / "curves_37_2_bot_relative.json"),
            "--threads", "2",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    d = out_dir / "cand372"
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "complete"
    assert summ["config"]["env_preset"] == "37.2"
    assert summ["config"]["r1_backend"] == "rust"
    assert summ["results"]["r2_network"]["r2_compat_note"] == "cross_patch_37_0_2_tasks"
    r1_t5 = json.loads((d / "r1_T5_greedy.json").read_text(encoding="utf-8"))
    assert r1_t5["env_preset"] == "37.2" and r1_t5["library_backend"] == "rust" and r1_t5["rust_lib_errors"] == 0
    r3 = json.loads((d / "r3.json").read_text(encoding="utf-8"))
    assert r3["env_preset"] == "37.2" and r3["n_tables"] == 2


def test_stage3_yaml_configs_valid_and_have_plain_chinese_task_brief():
    for name in (
        "ppo_stage3_m2_ab_linear.yaml",
        "ppo_stage3_m2_ab_firstplace.yaml",
        "ppo_stage3_main_paper18m.yaml",
    ):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / name)
        cfg.check_reserved()
        assert cfg.env_preset == "37.2"
        assert cfg.rollout_mode == "fixed_step"
        assert cfg.allow_tf32 is True
        assert cfg.micro_batch_size == 2048
        assert cfg.n_games_per_rank == 256
        assert isinstance(cfg.task_brief, dict)
        for key in ("tag", "what", "why", "watch"):
            assert len(cfg.task_brief[key]) >= 6


def test_fixed_step_reward_delta_covers_non_acting_terminal_and_truncation(tiny_model, tiny_adapter):
    """Explicitly test acted-terminal, non-acting-combat-terminal, and placement=0 truncation paths."""
    sched = validate_placement_reward_cfg({"scheme": "first_place_mild", "start_decisions": 0, "end_decisions": 0})
    assert sched is not None

    class _FakeBatchEnv:
        n_slots = 3
        controlled = (0,)

        def __init__(self) -> None:
            self._step = 0

        def observe(self):
            feats = np.zeros((3, taverngym.OBS_FLOATS), dtype=np.float32)
            feats[:, 0] = 0.05
            cards = np.zeros((3, taverngym.OBS_CARDS), dtype=np.int32)
            mask = np.zeros((3, 245), dtype=bool)
            mask[:, 0] = True
            # Step 0: all 3 act; Step 1: slot 0 acts & finishes 1st, slot 1 is NOT ready (combat elim 2nd),
            # slot 2 acts & hits sim-guard truncation (placement=0).
            ready = np.array([True, self._step == 0, True], dtype=bool)
            return {"features": feats, "cards": cards, "action_mask": mask, "ready": ready}

        def step(self, actions):
            self._step += 1
            if self._step == 1:
                return (
                    np.zeros(3, dtype=np.float32),
                    np.zeros(3, dtype=bool),
                    {"placement": np.zeros(3, dtype=np.uint8), "rejected": np.zeros(3, dtype=bool)},
                )
            rewards = np.array(
                [linear_placement_reward(1), linear_placement_reward(2), 0.0],
                dtype=np.float32,
            )
            dones = np.array([True, True, True], dtype=bool)
            placements = np.array([1, 2, 0], dtype=np.uint8)
            return rewards, dones, {"placement": placements, "rejected": np.zeros(3, dtype=bool)}

    runner = EnvRunner(n_games=3, seed=1, threads=1, controlled=(0,))
    col = FixedStepRolloutCollector(runner, controlled=(0,))
    col._env = _FakeBatchEnv()
    col._use_observe_into = False
    from autotavern_rl.action_filter import ActionFilter

    col._action_filter = ActionFilter.from_model(3, tiny_model)
    col._consec_rejected = np.zeros(3, dtype=np.int64)
    col._game_steps = np.zeros(3, dtype=np.int64)

    batch = col.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=2,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=1.0,
        reward_schedule=sched,
        total_decisions=0,
    )
    assert batch is not None
    # Slot 0 (2 steps, acted terminal pl=1): return == shaped(1)
    # Slot 1 (1 step, non-acting combat terminal pl=2): return == shaped(2)
    # Slot 2 (2 steps, truncated pl=0): has_placement == False, delta == 0 (return == last_value bootstrap)
    pl1_idx = np.flatnonzero(batch.has_placement & (batch.placements == 0))
    pl2_idx = np.flatnonzero(batch.has_placement & (batch.placements == 1))
    trunc_idx = np.flatnonzero(~batch.has_placement)
    assert len(pl1_idx) == 2 and np.allclose(batch.returns[pl1_idx], sched.reward_for_placement(1, 0), atol=1e-5)
    assert len(pl2_idx) == 1 and np.allclose(batch.returns[pl2_idx], sched.reward_for_placement(2, 0), atol=1e-5)
    assert len(trunc_idx) == 2 and np.allclose(batch.returns[trunc_idx], batch.values[trunc_idx[-1]], atol=1e-5)
