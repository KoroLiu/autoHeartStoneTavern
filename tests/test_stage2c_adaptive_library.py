"""TDD tests for Stage 2C: hidden-counter library round-trip, adaptive rung controller, 2/2/1/3 mixer, and LR cosine decay."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl.arena import HELD_OUT_SHA256
from autotavern_rl.checkpoint import CheckpointManager
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.opponent_library import (
    AdaptiveLibraryDifficulty,
    LibrarySeatController,
    LibraryTurnIndex,
    collect_entries,
    collect_policy_entries,
    group_by_turn,
    interpolate_tier_curve,
    load_library,
    relative_ladder_curves,
    save_library,
    split_train_exam,
    write_relative_curves,
)
from autotavern_rl.opponent_pool import OpponentPool, OpponentSeatMixer
from autotavern_rl.ppo_train import (
    TrainConfig,
    _scheduled_lr,
    _validate_training_library_meta,
    ppo_update_step,
    run_training,
)
from autotavern_rl.stats import SEEDSET_SMOKE


def _make_mini_stage2c_library(tmp_path: Path, *, include_stats: bool = True) -> dict[str, Path]:
    entries = collect_entries(
        n_games=6,
        seed_base=7_100_000,
        threads=1,
        max_turn=6,
        include_stats=include_stats,
    )
    train, exam = split_train_exam(entries, exam_frac=0.35)
    assert train and exam
    train_p = tmp_path / "r2c_train.jsonl.gz"
    exam_p = tmp_path / "r2c_exam.jsonl.gz"
    curves_p = tmp_path / "curves_sim_bot_relative.json"
    meta = {"library": "R2C-test", "source": "engine_bots", "max_turn": 6, "include_stats": include_stats}
    save_library(train_p, train, {**meta, "split": "train"})
    save_library(exam_p, exam, {**meta, "split": "exam"})
    ladder = relative_ladder_curves(train + exam, max_turn=6)
    write_relative_curves(curves_p, ladder, [train_p, exam_p])
    return {"train": train_p, "exam": exam_p, "curves": curves_p, "ladder": ladder}


def test_interpolate_tier_curve_log_linear_and_bounds():
    curves = {
        "T1": {1: 10.0, 2: 20.0},
        "T2": {1: 15.0, 2: 30.0},
        "T3": {1: 22.5, 2: 45.0},
        "T4": {1: 33.75, 2: 67.5},
    }
    assert interpolate_tier_curve(curves, 1.0) == {1: 10.0, 2: 20.0}
    assert interpolate_tier_curve(curves, 2.0) == {1: 15.0, 2: 30.0}
    assert interpolate_tier_curve(curves, 4.0) == {1: 33.75, 2: 67.5}
    # Geometric midpoint between T2 (15, 30) and T3 (22.5, 45)
    mid = interpolate_tier_curve(curves, 2.5)
    assert mid[1] == pytest.approx(math.sqrt(15.0 * 22.5), rel=1e-6)
    assert mid[2] == pytest.approx(math.sqrt(30.0 * 45.0), rel=1e-6)
    # 0.25 step: T2^0.75 * T3^0.25
    q = interpolate_tier_curve(curves, 2.25)
    assert q[1] == pytest.approx((15.0**0.75) * (22.5**0.25), rel=1e-6)
    with pytest.raises(ValueError):
        interpolate_tier_curve(curves, 0.5)
    with pytest.raises(ValueError):
        interpolate_tier_curve(curves, 4.5)


def test_adaptive_library_difficulty_requires_two_consecutive_ci_windows_and_roundtrips():
    ctrl = AdaptiveLibraryDifficulty(
        initial_rung=2.0,
        min_rung=1.0,
        max_rung=4.0,
        step_size=0.25,
        window_tables=16,
        consecutive_windows=2,
        target_low=3.5,
        target_high=5.0,
        ci_n_boot=500,
        rng_seed=7,
    )
    assert ctrl.rung == pytest.approx(2.0)

    # Window 1: strongly too easy (mean ~2.0, CI hi << 3.5) -> streak=1, rung still 2.0
    ev1 = ctrl.record_tables([2.0] * 16)
    assert len(ev1) == 1 and ev1[0]["verdict"] == "up" and ev1[0]["changed"] is False
    assert ctrl.rung == pytest.approx(2.0)
    assert ctrl.streak_dir == "up" and ctrl.streak_count == 1

    # Window 2: in-band (mean 4.2) -> resets streak!
    ev2 = ctrl.record_tables([4.2] * 16)
    assert len(ev2) == 1 and ev2[0]["verdict"] == "hold"
    assert ctrl.rung == pytest.approx(2.0) and ctrl.streak_count == 0

    # Two consecutive easy windows -> steps up +0.25 to 2.25 and resets streak
    ctrl.record_tables([2.0] * 16)
    ev4 = ctrl.record_tables([2.2] * 16)
    assert ev4[0]["changed"] is True and ctrl.rung == pytest.approx(2.25)
    assert ctrl.streak_count == 0

    # Round-trip state_dict -> load_state_dict preserves pending partial window + rung
    ctrl.record_tables([6.5] * 8)  # partial window
    state = ctrl.state_dict()
    ctrl2 = AdaptiveLibraryDifficulty(window_tables=16, consecutive_windows=2, ci_n_boot=500)
    ctrl2.load_state_dict(state)
    assert ctrl2.rung == pytest.approx(2.25)
    assert len(ctrl2.window_buffer) == 8

    # Finish window 1 of too-hard + window 2 of too-hard -> steps down to 2.0
    ctrl2.record_tables([6.5] * 8)
    assert ctrl2.streak_dir == "down" and ctrl2.streak_count == 1
    ev_down = ctrl2.record_tables([6.8] * 16)
    assert ev_down[0]["changed"] is True and ctrl2.rung == pytest.approx(2.0)

    # P1 #3 regression: 4 consecutive easy windows in a single batch at rung=2.0 must advance AT MOST 1 step
    # (never skip untested rung 2.25) and discard leftover tables from old_rung.
    ctrl3 = AdaptiveLibraryDifficulty(
        initial_rung=2.0,
        window_tables=16,
        consecutive_windows=2,
        target_low=3.5,
        target_high=5.0,
        ci_n_boot=500,
        rng_seed=7,
    )
    evs = ctrl3.record_tables([2.0] * 64, rung_used=2.0)
    assert len(evs) == 2 and evs[-1]["changed"] is True
    assert ctrl3.rung == pytest.approx(2.25)
    assert len(ctrl3.window_buffer) == 0
    # Stale tables tagged with old rung_used=2.0 must be ignored
    assert ctrl3.record_tables([2.0] * 32, rung_used=2.0) == []
    assert ctrl3.rung == pytest.approx(2.25) and len(ctrl3.window_buffer) == 0


def test_library_stats_counter_roundtrip_and_binary_pick_parity(tmp_path: Path):
    entries = collect_entries(n_games=2, seed_base=7_200_000, threads=1, max_turn=5, include_stats=True)
    assert entries and all(isinstance(e.get("stats"), dict) for e in entries)

    # Modify entry stats to distinct sentinel values to verify injection copies them instead of retaining host state
    by_turn = group_by_turn(entries)
    for bucket in by_turn.values():
        for e in bucket:
            e["stats"]["gem_atk"] = 19
            e["stats"]["undead_atk"] = 13

    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(by_turn, curve={t: 25.0 * t for t in range(1, 6)}, sigma=0.0, seed=0)
    for _ in range(500):
        g = json.loads(env.save(0))["game"]
        if g["turn"] >= 3 and g["phase"] == "Recruit":
            break
        obs = env.observe()
        env.step(np.array([ctl.act(m) if m.any() else 0 for m in obs["action_mask"]], dtype=np.int64))

    # Plant conflicting host sentinel values before injection
    st = json.loads(env.save(0))
    st["game"]["players"][1]["stats"]["gem_atk"] = 99
    st["game"]["players"][1]["stats"]["undead_atk"] = 88
    env.load(0, json.dumps(st))

    info = ctl.on_turn_start(env, 0, seats=[1, 2, 3], turn=3)
    assert info["injected"] is True
    after = json.loads(env.save(0))["game"]["players"][1]["stats"]
    assert after["gem_atk"] == 19
    assert after["undead_atk"] == 13

    # Also test partial entry["stats"] with reset_host_stats=True: copied key updates, missing key resets to 0
    partial_entries = [
        {**e, "stats": {"gem_atk": 27}} for e in entries
    ]
    st2 = json.loads(env.save(0))
    st2["game"]["players"][1]["stats"]["gem_atk"] = 99
    st2["game"]["players"][1]["stats"]["undead_atk"] = 88
    env.load(0, json.dumps(st2))
    ctl_partial = LibrarySeatController(
        group_by_turn(partial_entries),
        curve={t: 25.0 * t for t in range(1, 6)},
        sigma=0.0,
        seed=0,
        reset_host_stats=True,
    )
    info_partial = ctl_partial.on_turn_start(env, 0, seats=[1], turn=3)
    assert info_partial["injected"] is True
    after_partial = json.loads(env.save(0))["game"]["players"][1]["stats"]
    assert after_partial["gem_atk"] == 27
    assert after_partial["undead_atk"] == 0

    # Also test reset_host_stats=True for legacy entries without "stats"
    legacy_entries = [{k: v for k, v in e.items() if k != "stats"} for e in entries]
    ctl_legacy = LibrarySeatController(
        group_by_turn(legacy_entries),
        curve={t: 25.0 * t for t in range(1, 6)},
        sigma=0.0,
        seed=0,
        reset_host_stats=True,
    )
    info2 = ctl_legacy.on_turn_start(env, 0, seats=[1], turn=3)
    assert info2["injected"] is True
    after2 = json.loads(env.save(0))["game"]["players"][1]["stats"]
    assert after2["gem_atk"] == 0
    assert after2["undead_atk"] == 0

    # P1 #6 regression: exact tie-breaking parity with np.argsort(dist, kind="stable")[:k] on duplicate stats
    dup_pool = [
        {"turn": 3, "board": [], "hand": [], "tier": 2, "source_seed": 1, "source_seat": i, "board_stats": s}
        for i, s in enumerate([10, 10, 10, 20, 40, 40])
    ]
    idx = LibraryTurnIndex({3: dup_pool})
    for target in (10.0, 15.0, 20.0, 30.0, 50.0):
        lg = math.log(target)
        dist = np.array([abs(math.log(e["board_stats"]) - lg) for e in dup_pool])
        for k in (1, 2, 3, 4, 6):
            expected = np.argsort(dist, kind="stable")[:k].tolist()
            _, got = idx.pick_k_nearest_indices(3, lg, k)
            assert got == expected, f"target={target} k={k}: got {got} != expected {expected}"


def test_collect_policy_entries_rejects_held_out_and_collects_stats(tmp_path: Path, tiny_model, tiny_model_cfg):
    # 1. Held-out name must be rejected
    bad_ckpt = tmp_path / "L-575.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, bad_ckpt)
    with pytest.raises(ValueError, match="held-out"):
        collect_policy_entries([bad_ckpt], n_games=1, seed_base=8_000_000, threads=1, max_turn=3)

    # 2. Valid non-held-out checkpoint collects entries with stats
    good_ckpt = tmp_path / "run1_step550.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, good_ckpt)
    entries = collect_policy_entries([good_ckpt], n_games=2, seed_base=8_000_000, threads=1, max_turn=4)
    assert len(entries) >= 8
    assert all(isinstance(e.get("stats"), dict) for e in entries)
    assert len({e["source_seed"] for e in entries}) == 2


def test_lr_cosine_decay_after_warmup_and_backward_compat():
    # Without decay fields -> identical to Stage 2B constant post-warmup LR
    cfg_flat = TrainConfig(lr=7.5e-5, lr_warmup_iters=10, lr_warmup_start=1.5e-5, total_iterations=800)
    assert _scheduled_lr(400, cfg_flat) == pytest.approx(7.5e-5)
    assert _scheduled_lr(800, cfg_flat) == pytest.approx(7.5e-5)

    # With cosine decay starting at it=400 down to 3.0e-5 at it=800
    cfg_cos = TrainConfig(
        lr=7.5e-5,
        lr_warmup_iters=10,
        lr_warmup_start=1.5e-5,
        lr_decay_start_iter=400,
        lr_min=3.0e-5,
        total_iterations=800,
    )
    assert _scheduled_lr(1, cfg_cos) == pytest.approx(1.5e-5)
    assert _scheduled_lr(10, cfg_cos) == pytest.approx(7.5e-5)
    assert _scheduled_lr(400, cfg_cos) == pytest.approx(7.5e-5)
    assert _scheduled_lr(600, cfg_cos) == pytest.approx(5.25e-5, rel=1e-6)  # cos(pi/2) = 0 -> midpoint
    assert _scheduled_lr(800, cfg_cos) == pytest.approx(3.0e-5)
    assert _scheduled_lr(900, cfg_cos) == pytest.approx(3.0e-5)

    # Decay start >= total_iterations must fail validation
    with pytest.raises(ValueError, match="total_iterations"):
        _scheduled_lr(
            1,
            TrainConfig(lr=7.5e-5, lr_decay_start_iter=800, lr_min=3.0e-5, total_iterations=800),
        )


def test_stage2c_2213_rollout_on_policy_and_train_resume_e2e(tmp_path: Path, tiny_model, tiny_model_cfg, tiny_adapter):
    lib_bundle = _make_mini_stage2c_library(tmp_path / "lib", include_stats=True)
    device = torch.device("cpu")

    # Save perturbed snapshot so any leaked snapshot OR library transition breaks first_mb_ratio_max_err
    snap_m = copy.deepcopy(tiny_model)
    with torch.no_grad():
        for p in snap_m.parameters():
            p.add_(0.5 * torch.randn_like(p))
    snap_ckpt = tmp_path / "snap_init.pt"
    torch.save({"model": snap_m.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, snap_ckpt)

    pool = OpponentPool(max_active=8)
    pool.register("init", snap_ckpt, step=0, protected=True)
    mixer = OpponentSeatMixer(
        pool=pool,
        n_learners=2,
        n_snapshots=2,
        n_bots=1,
        n_library=3,
        device=device,
        seed=SEEDSET_SMOKE,
    )
    train_entries, _ = load_library(lib_bundle["train"])
    entries_by_turn = group_by_turn(train_entries)
    curve_t2 = interpolate_tier_curve(lib_bundle["ladder"]["curves"], 2.0)

    def _lib_factory(wave_idx: int, game_i: int) -> LibrarySeatController:
        return LibrarySeatController(
            entries_by_turn,
            curve=curve_t2,
            sigma=0.25,
            seed=SEEDSET_SMOKE + wave_idx * 10007 + game_i,
            k_nearest=16,
            reset_host_stats=True,
        )

    runner = EnvRunner(n_games=2, seed=SEEDSET_SMOKE, threads=1)
    batch = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=10,
        device=device,
        opponent_mixer=mixer,
        library_factory=_lib_factory,
    )
    assert batch is not None
    assert batch.stats["completed_tables"] == 2.0
    assert batch.stats["completed_games"] == 4.0  # 2 tables * 2 learners ONLY (never snapshots or library!)
    assert batch.stats["library_inject_calls"] > 0
    assert batch.stats["library_inject_fail"] == 0

    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    upd = ppo_update_step(
        tiny_model,
        opt,
        batch,
        tiny_adapter,
        TrainConfig(seed=SEEDSET_SMOKE, minibatch_size=64, micro_batch_size=32, epochs=1),
        device,
        iteration=1,
    )
    assert upd["first_mb_ratio_max_err"] < 1e-4

    # Exam library MUST be rejected for training (leak guard!)
    bad_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=1,
        minibatch_size=32,
        micro_batch_size=16,
        eval_every_iters=0,
        slim_every_iters=0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        opponent_mix={
            "learners": 2,
            "snapshots": 2,
            "bots": 1,
            "library": 3,
            "library_path": str(lib_bundle["exam"]),
            "curves_path": str(lib_bundle["curves"]),
        },
    )
    with pytest.raises(ValueError, match="train"):
        run_training(tiny_model_cfg, bad_cfg, tmp_path / "runs" / "bad_exam", device_override="cpu")

    # Full 2-iter train + 1-iter --resume with adaptive library difficulty state persistence
    run_dir = tmp_path / "runs" / "stage2c_e2e"
    cfg_2c = TrainConfig(
        seed=SEEDSET_SMOKE,
        mode="mixed",
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        max_aligned_decisions_per_iter=64,
        total_iterations=2,
        minibatch_size=32,
        micro_batch_size=16,
        epochs=1,
        lr=7.5e-5,
        lr_warmup_iters=2,
        lr_warmup_start=1.5e-5,
        grad_norm_clip=0.5,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        opponent_mix={
            "learners": 2,
            "snapshots": 2,
            "bots": 1,
            "library": 3,
            "register_every_iters": 1,
            "max_active": 8,
            "library_path": str(lib_bundle["train"]),
            "curves_path": str(lib_bundle["curves"]),
            "library_initial_rung": 2.0,
            "library_window_tables": 2,
            "library_consecutive_windows": 1,
            "library_target_low": 3.5,
            "library_target_high": 5.0,
            "library_k_nearest": 16,
        },
    )
    metrics_p = run_training(tiny_model_cfg, cfg_2c, run_dir, device_override="cpu")
    rows = [json.loads(x) for x in metrics_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    for r in rows:
        assert r["first_mb_ratio_max_err"] < 1e-4
        assert r["nan_detected"] == 0.0
        assert "library_rung" in r
        assert r["t_library_inject"] >= 0.0
        assert r["library_inject_fail"] == 0.0

    # Resume to iter 3 and verify library_difficulty_state + mode-switch guard work cleanly
    cfg_switch_2b = TrainConfig(
        **{
            **asdict(cfg_2c),
            "total_iterations": 3,
            "opponent_mix": {"learners": 2, "snapshots": 4, "bots": 2, "library": 0},
        }
    )
    with pytest.raises(ValueError, match="library mode"):
        run_training(tiny_model_cfg, cfg_switch_2b, run_dir, resume=True, device_override="cpu")

    # Save exact pre-resume controller state from checkpoint to confirm lossless restoration
    latest_ckpt_p = CheckpointManager(run_dir).latest_path()
    assert latest_ckpt_p is not None
    ckpt_before = torch.load(latest_ckpt_p, map_location="cpu", weights_only=False)
    assert isinstance(ckpt_before.get("library_difficulty_state"), dict)
    assert isinstance(ckpt_before.get("runner_waves_by_rank"), list) and len(ckpt_before["runner_waves_by_rank"]) == 1

    # P1 #8 strict resume regression: truncated library_difficulty_state missing window_buffer MUST fail fast
    bad_resume_dir = tmp_path / "runs" / "bad_resume_state"
    (bad_resume_dir / "checkpoints").mkdir(parents=True)
    truncated_ckpt = copy.deepcopy(ckpt_before)
    truncated_ckpt["library_difficulty_state"] = {"rung": 2.25}
    torch.save(truncated_ckpt, bad_resume_dir / "checkpoints" / latest_ckpt_p.name)
    cfg_3 = TrainConfig(**{**asdict(cfg_2c), "total_iterations": 3})
    with pytest.raises(ValueError, match="Incomplete library_difficulty_state"):
        run_training(tiny_model_cfg, cfg_3, bad_resume_dir, resume=True, device_override="cpu")

    run_training(tiny_model_cfg, cfg_3, run_dir, resume=True, device_override="cpu")
    rows3 = [json.loads(x) for x in metrics_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["iteration"] for r in rows3] == [1, 2, 3]
    assert rows3[2]["first_mb_ratio_max_err"] < 1e-4
    assert rows3[2]["library_rung_used"] == pytest.approx(ckpt_before["library_difficulty_state"]["rung"])


def test_stage2c_yaml_and_runbook_validate_cleanly():
    cfg_p = Path("configs/ppo_stage2c_run1_paper18m.yaml")
    assert cfg_p.is_file()
    cfg = TrainConfig.from_yaml(cfg_p)
    assert cfg.precision == "fp32"
    assert cfg.allow_tf32 is False
    assert cfg.compile is False
    assert cfg.grad_norm_clip == pytest.approx(0.5)
    assert cfg.lr == pytest.approx(7.5e-5)
    assert cfg.lr_decay_start_iter == 400
    assert cfg.lr_min == pytest.approx(3.0e-5)
    assert cfg.opponent_mix is not None
    assert (
        cfg.opponent_mix["learners"],
        cfg.opponent_mix["snapshots"],
        cfg.opponent_mix["bots"],
        cfg.opponent_mix["library"],
    ) == (2, 2, 1, 3)
    assert cfg.opponent_mix["library_path"] is None
    assert cfg.opponent_mix["curves_path"] is None

    rb = Path("docs/runbooks/stage2c-node01.md")
    assert rb.is_file()
    txt = rb.read_text(encoding="utf-8")
    for needle in ("$AUTOTAVERN_ROOT", "build_stage2c_library.py", "ppo_stage2c_run1_paper18m.yaml", "--library", "--curves"):
        assert needle in txt


def test_build_stage2c_library_bot_plus_policy_and_manifest_no_paths(tmp_path: Path, tiny_model, tiny_model_cfg):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_stage2c_library", Path("scripts/build_stage2c_library.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pol_ckpt = tmp_path / "run1_step600.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, pol_ckpt)

    out_dir = tmp_path / "r2c_out"
    summary = mod.build_stage2c_library(
        out_dir=out_dir,
        bot_games=4,
        bot_seed_base=7_500_000,
        policy_ckpts=[pol_ckpt],
        policy_games=2,
        policy_seed_base=7_800_000,
        exam_frac=0.35,
        max_turn=4,
        threads=1,
        device="cpu",
    )
    assert summary["split_overlap_seeds"] == 0
    assert summary["bot_entries"] > 0
    assert summary["policy_entries"] > 0
    assert summary["stats_coverage"] == pytest.approx(1.0)
    assert summary["source_ckpts"] == ["run1_step600.pt"]
    assert (out_dir / "r2c_train.jsonl.gz").is_file()
    assert (out_dir / "r2c_exam.jsonl.gz").is_file()
    assert (out_dir / "curves_sim_bot_relative.json").is_file()

    # P0 #2 regression: policy/mixed libraries missing source_ckpts or sha256, OR pure-bot claims with
    # listed ckpts missing sha256 / policy entries, must be rejected
    with pytest.raises(ValueError, match="source_ckpts"):
        _validate_training_library_meta(Path("fake_train.jsonl.gz"), {"split": "train", "source": "mixed_bot_policy"}, ())
    with pytest.raises(ValueError, match="source_ckpt_sha256"):
        _validate_training_library_meta(
            Path("fake_train.jsonl.gz"),
            {"split": "train", "source": "mixed_bot_policy", "source_ckpts": ["a.pt"]},
            (),
        )
    with pytest.raises(ValueError, match="source_ckpt_sha256"):
        _validate_training_library_meta(
            Path("fake_train.jsonl.gz"),
            {"split": "train", "source": "engine_bots", "source_ckpts": ["a.pt"]},
            (),
        )
    with pytest.raises(ValueError, match="non-bot entries"):
        _validate_training_library_meta(
            Path("fake_train.jsonl.gz"),
            {"split": "train", "source": "engine_bots"},
            (),
            entries=[{"turn": 1, "source_kind": "policy"}],
        )
    with pytest.raises(ValueError, match="missing sha256"):
        _validate_training_library_meta(
            Path("fake_train.jsonl.gz"),
            {
                "split": "train",
                "source": "mixed_bot_policy",
                "source_ckpts": ["a.pt", "b.pt"],
                "source_ckpt_sha256": {"a.pt": "0" * 64},
            },
            (),
        )

    # P1 #10 regression: duplicate basename with differing sha256 must fail fast
    alt_dir = tmp_path / "alt_ckpt"
    alt_dir.mkdir()
    alt_ckpt = alt_dir / "run1_step600.pt"
    alt_ckpt.write_bytes(pol_ckpt.read_bytes() + b"diff")
    with pytest.raises(ValueError, match="Duplicate policy checkpoint basename"):
        mod.build_stage2c_library(
            out_dir=tmp_path / "dup_name_out",
            bot_games=2,
            bot_seed_base=7_500_000,
            policy_ckpts=[pol_ckpt, alt_ckpt],
            policy_games=2,
            policy_seed_base=7_800_000,
            max_turn=3,
            threads=1,
            device="cpu",
        )

    # P0 #1 regression: train-bot curves must match train split only (never influenced by exam split)
    train_e, _ = load_library(out_dir / "r2c_train.jsonl.gz")
    train_bot_only = [e for e in train_e if e.get("source_kind") == "engine_bot"]
    expected_curves = relative_ladder_curves(train_bot_only, max_turn=4)["curves"]
    written_curves = json.loads((out_dir / "curves_sim_bot_relative.json").read_text(encoding="utf-8"))["curves"]
    for tier in ("T1", "T2", "T3", "T4"):
        for t_s, val in written_curves[tier].items():
            assert val == pytest.approx(expected_curves[tier][int(t_s)])

    # Overlapping bot & policy seed ranges must fail fast
    with pytest.raises(ValueError, match="overlaps"):
        mod.build_stage2c_library(
            out_dir=tmp_path / "overlap_out",
            bot_games=4,
            bot_seed_base=7_500_000,
            policy_ckpts=[pol_ckpt],
            policy_games=2,
            policy_seed_base=7_500_002,
            max_turn=3,
            threads=1,
            device="cpu",
        )

    # Provenance manifest check: run_manifest.json must record only basenames + sha256, never full paths
    run_dir = tmp_path / "runs" / "manifest_check"
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        mode="mixed",
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        max_aligned_decisions_per_iter=64,
        total_iterations=1,
        minibatch_size=32,
        micro_batch_size=16,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        opponent_mix={
            "learners": 2,
            "snapshots": 2,
            "bots": 1,
            "library": 3,
            "library_k_nearest": 16,
        },
    )
    run_training(
        tiny_model_cfg,
        cfg,
        run_dir,
        device_override="cpu",
        library_path=out_dir / "r2c_train.jsonl.gz",
        curves_path=out_dir / "curves_sim_bot_relative.json",
    )
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    extra = manifest["extra"]
    assert extra["library_name"] == "r2c_train.jsonl.gz"
    assert extra["curves_name"] == "curves_sim_bot_relative.json"
    assert len(extra["library_sha256"]) == 64
    assert len(extra["curves_sha256"]) == 64
    assert str(out_dir) not in json.dumps(manifest)


def _ddp_stage2c_worker(
    rank: int,
    world_size: int,
    port: int,
    run_dir_str: str,
    lib_path_str: str,
    curves_path_str: str,
    tiny_cfg_dict: dict,
    out_q,
) -> None:
    import os
    import torch.distributed as dist
    from autotavern_rl import ppo_train as pt
    from autotavern_rl.model import ModelConfig

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    seen_curves: list[dict[int, float]] = []
    orig_interp = pt.interpolate_tier_curve

    def _spy_interp(curves, rung):
        res = orig_interp(curves, rung)
        seen_curves.append({"rung": float(rung)})
        return res

    pt.interpolate_tier_curve = _spy_interp  # type: ignore[assignment]
    try:
        # target_low=7.9, target_high=8.0 guarantees iter 1 (4 global tables across 2 ranks) has CI hi < 7.9
        # -> rung MUST transition 2.0 -> 2.25 on rank 0 AND broadcast to rank 1 before iter 2!
        cfg = TrainConfig(
            seed=SEEDSET_SMOKE,
            mode="mixed",
            n_games_per_rank=2,
            threads_per_rank=1,
            target_decisions_per_iter=64,
            max_aligned_decisions_per_iter=64,
            total_iterations=2,
            minibatch_size=32,
            micro_batch_size=16,
            epochs=1,
            checkpoint_every_iters=2,
            eval_every_iters=0,
            slim_every_iters=0,
            diag_sample_frac=0.0,
            max_runs_gb=2.0,
            min_partition_free_gb=0.001,
            opponent_mix={
                "learners": 2,
                "snapshots": 2,
                "bots": 1,
                "library": 3,
                "library_initial_rung": 2.0,
                "library_window_tables": 2,
                "library_consecutive_windows": 1,
                "library_target_low": 7.9,
                "library_target_high": 8.0,
                "library_k_nearest": 16,
            },
        )
        run_training(
            ModelConfig(**tiny_cfg_dict),
            cfg,
            Path(run_dir_str),
            device_override="cpu",
            library_path=Path(lib_path_str),
            curves_path=Path(curves_path_str),
        )
        # seen_curves[0] is startup check (2.0), [1] is iter 1 (2.0), [2] is iter 2 (must be 2.25 on BOTH ranks!)
        out_q.put((rank, "ok", [x["rung"] for x in seen_curves]))
    except Exception as exc:
        out_q.put((rank, "err", f"{type(exc).__name__}: {exc}"))
    finally:
        pt.interpolate_tier_curve = orig_interp
        if dist.is_initialized():
            dist.destroy_process_group()


def test_ddp_stage2c_adaptive_library_two_ranks_lockstep(tmp_path: Path, tiny_model_cfg):
    import socket
    import torch.multiprocessing as mp

    lib_bundle = _make_mini_stage2c_library(tmp_path / "ddp_lib", include_stats=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    run_dir = tmp_path / "runs" / "ddp_2c"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_ddp_stage2c_worker,
            args=(r, 2, port, str(run_dir), str(lib_bundle["train"]), str(lib_bundle["curves"]), asdict(tiny_model_cfg), q),
        )
        for r in range(2)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=180)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    results = sorted([q.get(timeout=5) for _ in range(2)], key=lambda x: x[0])
    assert all(status == "ok" for _, status, _ in results), results
    # Both ranks must observe identical rung progression [startup=2.0, iter1=2.0, iter2=2.25]
    r0_rungs = results[0][2]
    r1_rungs = results[1][2]
    assert r0_rungs == [2.0, 2.0, 2.25], r0_rungs
    assert r1_rungs == [2.0, 2.0, 2.25], r1_rungs
    rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    assert rows[0]["library_rung_used"] == pytest.approx(2.0)
    assert rows[0]["library_rung"] == pytest.approx(2.25)
    assert rows[1]["library_rung_used"] == pytest.approx(2.25)
    assert all(r["first_mb_ratio_max_err"] < 1e-4 for r in rows)
    assert all(r["nan_detected"] == 0.0 for r in rows)
    assert all("library_rung" in r and r["library_inject_calls"] > 0 for r in rows)
    # Checkpoint must persist per-rank wave counters for both ranks
    ckpt = torch.load(CheckpointManager(run_dir).latest_path(), map_location="cpu", weights_only=False)
    assert isinstance(ckpt.get("runner_waves_by_rank"), list) and len(ckpt["runner_waves_by_rank"]) == 2
