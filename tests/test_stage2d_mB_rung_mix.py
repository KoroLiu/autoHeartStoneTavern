"""Unit & integration tests for Stage 2D Mechanism B (`opponent_mix.library_rung_mix`)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from autotavern_rl.dashboard import normalize_task_brief
from autotavern_rl.model import ModelConfig
from autotavern_rl.opponent_library import (
    assign_wave_rungs,
    collect_entries,
    format_rung_key,
    format_rung_mix,
    normalize_rung_mix,
    relative_ladder_curves,
    rung_mix_equal,
    sample_rung_from_mix,
    save_library,
    split_train_exam,
    write_relative_curves,
)
from autotavern_rl.ppo_train import TrainConfig, _validate_opponent_mix, run_training
from autotavern_rl.stats import SEEDSET_SMOKE

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_normalize_format_and_sample_rung_mix() -> None:
    mix = normalize_rung_mix([{"rung": 3.75, "weight": 1}, {"rung": 3.25, "weight": 3}])
    assert mix == [(3.25, pytest.approx(0.75)), (3.75, pytest.approx(0.25))]
    assert format_rung_mix(mix) == "3.25:0.750000,3.75:0.250000"
    assert format_rung_mix(None) is None
    assert format_rung_key(3.0) == "3.0"
    assert format_rung_key(3.25) == "3.25"
    assert format_rung_key(3.249) == "3.249"
    assert format_rung_key(3.251) == "3.251"

    # Large finite weights must not overflow to inf -> 0 probabilities
    huge = normalize_rung_mix([{"rung": 3.25, "weight": 1e308}, {"rung": 3.75, "weight": 1e308}])
    assert huge == [(3.25, pytest.approx(0.5)), (3.75, pytest.approx(0.5))]

    # Lossless exact equality distinguishes 3.249/3.751 and tiny weight shifts from 3.25/3.75
    m_a = normalize_rung_mix([{"rung": 3.25, "weight": 0.5}, {"rung": 3.75, "weight": 0.5}])
    m_b = normalize_rung_mix([{"rung": 3.249, "weight": 0.5}, {"rung": 3.751, "weight": 0.5}])
    m_w = normalize_rung_mix([{"rung": 3.25, "weight": 0.5000000005}, {"rung": 3.75, "weight": 0.4999999995}])
    assert not rung_mix_equal(m_a, m_b)
    assert not rung_mix_equal(m_a, m_w)
    assert rung_mix_equal(m_a, normalize_rung_mix([{"rung": 3.75, "weight": 2.0}, {"rung": 3.25, "weight": 2.0}]))

    # Determinism & empirical proportion check
    draws = [sample_rung_from_mix(mix, seed=10_000 + i) for i in range(4000)]
    draws_again = [sample_rung_from_mix(mix, seed=10_000 + i) for i in range(4000)]
    assert draws == draws_again
    frac_375 = sum(1 for r in draws if r == 3.75) / len(draws)
    assert 0.22 <= frac_375 <= 0.28, f"Expected ~0.25 for 3.75 rung, got {frac_375:.4f}"

    # Stratified wave assignment gives exact 24/8 on n_games=32 and exact 3/1 on n_games=4
    w32 = assign_wave_rungs(mix, 32, seed=42)
    assert len(w32) == 32 and w32.count(3.25) == 24 and w32.count(3.75) == 8
    assert w32 == assign_wave_rungs(mix, 32, seed=42)
    w4 = assign_wave_rungs(mix, 4, seed=99)
    assert len(w4) == 4 and w4.count(3.25) == 3 and w4.count(3.75) == 1

    # 3-rung unbiased systematic rounding check (Codex R1 P1: 40/40/20 on n=32 -> fracs 0.8/0.8/0.4, rem=2)
    mix3 = normalize_rung_mix(
        [{"rung": 3.0, "weight": 0.4}, {"rung": 3.5, "weight": 0.4}, {"rung": 4.0, "weight": 0.2}]
    )
    extra_c = [0, 0, 0]
    n_waves = 10_000
    for i in range(n_waves):
        w = assign_wave_rungs(mix3, 32, seed=50_000 + i)
        assert len(w) == 32
        c0, c1, c2 = w.count(3.0), w.count(3.5), w.count(4.0)
        assert c0 in (12, 13) and c1 in (12, 13) and c2 in (6, 7)
        extra_c[0] += c0 - 12
        extra_c[1] += c1 - 12
        extra_c[2] += c2 - 6
    assert 0.78 <= extra_c[0] / n_waves <= 0.82
    assert 0.78 <= extra_c[1] / n_waves <= 0.82
    assert 0.38 <= extra_c[2] / n_waves <= 0.42

    # Single-rung mix always returns that rung
    single = normalize_rung_mix([{"rung": 3.25, "weight": 1.0}])
    assert format_rung_mix(single) == "3.25:1.000000"
    assert all(sample_rung_from_mix(single, seed=i) == 3.25 for i in range(20))

    # Reject malformed mixes (including 4.0000004 before rounding!)
    for bad in (
        [],
        [{"rung": 3.25}],
        [{"rung": 3.25, "weight": 1.0, "extra": 2}],
        [{"rung": 3.25, "weight": 0.0}],
        [{"rung": 3.25, "weight": -0.5}],
        [{"rung": 0.5, "weight": 1.0}],
        [{"rung": 4.0000004, "weight": 1.0}],
        [{"rung": 0.9999996, "weight": 1.0}],
        [{"rung": 4.25, "weight": 1.0}],
        [{"rung": True, "weight": 1.0}],
        [{"rung": 3.25, "weight": True}],
        [{"rung": 3.25, "weight": 0.5}, {"rung": 3.25, "weight": 0.5}],
    ):
        with pytest.raises((ValueError, TypeError)):
            normalize_rung_mix(bad)


def test_validate_opponent_mix_rung_mix_guard() -> None:
    good = _validate_opponent_mix(
        {
            "learners": 2,
            "snapshots": 2,
            "bots": 1,
            "library": 3,
            "library_rung_mix": [{"rung": 3.25, "weight": 0.75}, {"rung": 3.75, "weight": 0.25}],
        }
    )
    assert good is not None
    assert good["library_rung_mix"] == [(3.25, pytest.approx(0.75)), (3.75, pytest.approx(0.25))]

    with pytest.raises(ValueError, match="library > 0"):
        _validate_opponent_mix(
            {
                "learners": 2,
                "snapshots": 4,
                "bots": 2,
                "library": 0,
                "library_rung_mix": [{"rung": 3.25, "weight": 1.0}],
            }
        )


def test_stage2d_mB_configs_single_variable_parity_and_task_brief() -> None:
    ctrl_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage2d_mB_ctrl325.yaml")
    mix_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage2d_mB_mix325_375.yaml")

    for name, cfg in (("ctrl325", ctrl_cfg), ("mix325_375", mix_cfg)):
        assert isinstance(cfg.task_brief, dict), f"{name} must define dict task_brief"
        norm = normalize_task_brief(cfg.task_brief)
        assert norm is not None
        for field in ("tag", "what", "why", "watch"):
            raw_v = str(cfg.task_brief.get(field) or "").strip()
            assert raw_v and norm[field] == raw_v, f"{name}.task_brief.{field} invalid or altered"

    v_ctrl = _validate_opponent_mix(ctrl_cfg.opponent_mix)
    v_mix = _validate_opponent_mix(mix_cfg.opponent_mix)
    assert v_ctrl is not None and v_mix is not None
    assert format_rung_mix(v_ctrl["library_rung_mix"]) == "3.25:1.000000"
    assert format_rung_mix(v_mix["library_rung_mix"]) == "3.25:0.750000,3.75:0.250000"

    d_ctrl = dataclasses.asdict(ctrl_cfg)
    d_mix = dataclasses.asdict(mix_cfg)
    d_ctrl.pop("task_brief")
    d_mix.pop("task_brief")
    d_ctrl["opponent_mix"].pop("library_rung_mix")
    d_mix["opponent_mix"].pop("library_rung_mix")
    assert d_ctrl == d_mix, "Stage 2D-B ctrl325 and mix325_375 must match on every field except library_rung_mix & task_brief"


def test_run_training_fixed_rung_mix_e2e_and_resume_guard(tmp_path: Path) -> None:
    entries = collect_entries(n_games=6, seed_base=7_400_000, threads=1, max_turn=6, include_stats=True)
    train_e, exam_e = split_train_exam(entries, exam_frac=0.35)
    assert train_e and exam_e
    train_p = tmp_path / "r2c_train.jsonl.gz"
    exam_p = tmp_path / "r2c_exam.jsonl.gz"
    curves_p = tmp_path / "curves_sim_bot_relative.json"
    meta = {"library": "R2C-mB-test", "source": "engine_bots", "max_turn": 6, "include_stats": True}
    save_library(train_p, train_e, {**meta, "split": "train"})
    save_library(exam_p, exam_e, {**meta, "split": "exam"})
    ladder = relative_ladder_curves(train_e + exam_e, max_turn=6)
    write_relative_curves(curves_p, ladder, [train_p, exam_p])

    tiny_mcfg = ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        text_emb_dim=16,
        use_text_emb=False,
        factored=True,
    )
    run_dir = tmp_path / "runs" / "mB_mix_e2e"
    base_mix = {
        "learners": 2,
        "snapshots": 2,
        "bots": 1,
        "library": 3,
        "register_every_iters": 10,
        "max_active": 4,
        "window_tables": 4,
        "library_window_tables": 2,
        "library_consecutive_windows": 1,
        "library_target_low": 3.5,
        "library_target_high": 5.0,
        "library_sigma": 0.25,
        "library_k_nearest": 8,
        "library_copy_stats": True,
        "library_reset_host_stats": True,
        "library_max_stall_steps": 100,
        "library_rung_mix": [{"rung": 3.25, "weight": 0.75}, {"rung": 3.75, "weight": 0.25}],
    }
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        mode="mixed",
        n_games_per_rank=4,
        threads_per_rank=2,
        target_decisions_per_iter=128,
        max_aligned_decisions_per_iter=128,
        total_iterations=2,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        lr=3.0e-5,
        grad_norm_clip=0.5,
        checkpoint_every_iters=2,
        slim_every_iters=0,
        eval_every_iters=0,
        diag_sample_frac=0.0,
        watchdog_enabled=False,
        opponent_mix=base_mix,
    )
    metrics_p = run_training(
        tiny_mcfg,
        cfg,
        run_dir,
        device_override="cpu",
        library_path=train_p,
        curves_path=curves_p,
    )
    rows = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    all_keys: set[str] = set()
    for r in rows:
        assert r["first_mb_ratio_max_err"] < 1e-4
        assert r["nan_detected"] == 0.0
        assert r["library_inject_fail"] == 0.0
        # Rung stays strictly locked at weighted mean 3.375
        assert r["library_rung"] == pytest.approx(3.375)
        rc = r.get("library_rung_counts")
        assert isinstance(rc, dict) and sum(rc.values()) >= 4
        assert set(rc.keys()) <= {"3.25", "3.75"}
        all_keys.update(rc.keys())
    assert all_keys == {"3.25", "3.75"}, f"Expected both mixed rungs sampled across 2 iters, got {all_keys}"

    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"]["mix_library_rung_mix"] == "3.25:0.750000,3.75:0.250000"

    # Resume with fine-grained mismatched mix (same 2-decimal display + same weighted mean 3.375!) must fail fast
    bad_fine_cfg = TrainConfig(
        **{
            **dataclasses.asdict(cfg),
            "total_iterations": 3,
            "opponent_mix": {
                **base_mix,
                "library_rung_mix": [{"rung": 3.249, "weight": 0.75}, {"rung": 3.753, "weight": 0.25}],
            },
        }
    )
    with pytest.raises(ValueError, match="library_rung_mix mismatch"):
        run_training(
            tiny_mcfg,
            bad_fine_cfg,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_p,
            curves_path=curves_p,
        )

    # Resume with mismatched mix must fail fast
    bad_resume_cfg = TrainConfig(
        **{
            **dataclasses.asdict(cfg),
            "total_iterations": 3,
            "opponent_mix": {**base_mix, "library_rung_mix": [{"rung": 3.25, "weight": 1.0}]},
        }
    )
    with pytest.raises(ValueError, match="library_rung_mix mismatch"):
        run_training(
            tiny_mcfg,
            bad_resume_cfg,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_p,
            curves_path=curves_p,
        )

    # Resume with tiny weight-only shift must also fail fast
    bad_weight_cfg = TrainConfig(
        **{
            **dataclasses.asdict(cfg),
            "total_iterations": 3,
            "opponent_mix": {
                **base_mix,
                "library_rung_mix": [
                    {"rung": 3.25, "weight": 0.7500000005},
                    {"rung": 3.75, "weight": 0.2499999995},
                ],
            },
        }
    )
    with pytest.raises(ValueError, match="library_rung_mix mismatch"):
        run_training(
            tiny_mcfg,
            bad_weight_cfg,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_p,
            curves_path=curves_p,
        )

    # Resume with identical mix succeeds to iter 3
    good_resume_cfg = TrainConfig(**{**dataclasses.asdict(cfg), "total_iterations": 3})
    run_training(
        tiny_mcfg,
        good_resume_cfg,
        run_dir,
        resume=True,
        device_override="cpu",
        library_path=train_p,
        curves_path=curves_p,
    )
    rows3 = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["iteration"] for r in rows3] == [1, 2, 3]
    assert rows3[-1]["library_rung"] == pytest.approx(3.375)
