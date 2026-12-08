"""S3-M3a tests: multi-seat FixedStepRolloutCollector (mixed 4v4 / selfplay 8-seat),
fuse edge cases without double-counting already-finished peer seats, S3-M3a warmup YAML,
and Stage 3 dashboard_receiver rendering (T5, 37.2 preset awareness, single-point x-axis).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autotavern_rl.env_runner import EnvRunner, build_env_config, taverngym_supports_37_2
from autotavern_rl.episode_buffer import FixedStepRolloutCollector
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dashboard_receiver():
    mod_path = REPO_ROOT / "scripts" / "dashboard_receiver.py"
    spec = importlib.util.spec_from_file_location("dashboard_receiver_s3m3a", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="requires taverngym-37.2")
def test_multiseat_fixed_step_mixed_and_selfplay_live_37_2(tiny_model, tiny_adapter):
    """Verify live 37.2 multi-seat fixed_step gives immediate placement spread and <1e-4 PPO parity."""
    torch.manual_seed(42)
    model, adapter = tiny_model, tiny_adapter
    env_cfg = build_env_config(preset="37.2")

    # 1) mixed (4v4): 4 learner seats vs 4 bots -> real placement spread (< 7.5) from random weights
    runner_mix = EnvRunner(n_games=4, seed=42, threads=2, controlled=(0, 1, 2, 3), config=env_cfg)
    col_mix = FixedStepRolloutCollector(runner_mix, controlled=(0, 1, 2, 3))
    b1 = col_mix.collect(
        model=model,
        adapter=adapter,
        rollout_steps=140,
        device=torch.device("cpu"),
        diag_sample_frac=0.25,
        diag_rng_seed=7,
    )
    b2 = col_mix.collect(
        model=model,
        adapter=adapter,
        rollout_steps=140,
        device=torch.device("cpu"),
        diag_sample_frac=0.25,
        diag_rng_seed=8,
    )
    assert b1 is not None and b2 is not None
    assert len(b1.actions) > 128 and len(b2.actions) > 128
    total_valid = b1.stats["valid_placement_games"] + b2.stats["valid_placement_games"]
    total_pl_sum = b1.stats["placement_sum"] + b2.stats["placement_sum"]
    assert total_valid >= 8.0
    # 4 random learners compete against each other -> average placement strictly < 7.5 (unlike 7.999 in 1v7 T2/T3)
    assert (total_pl_sum / total_valid) < 7.5
    assert b1.stats["completed_tables"] == pytest.approx(b1.stats["completed_games"] / 4.0)
    assert b2.stats["completed_tables"] == pytest.approx(b2.stats["completed_games"] / 4.0)
    assert np.isfinite(b1.returns).all() and np.isfinite(b1.advantages).all()

    # Exact on-policy ratio parity in PPO update
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    tcfg = TrainConfig(
        mode="mixed",
        rollout_mode="fixed_step",
        env_preset="37.2",
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        strict_text_emb=False,
    )
    upd = ppo_update_step(
        model=model,
        optimizer=opt,
        batch=b1,
        adapter=adapter,
        cfg=tcfg,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        iteration=1,
    )
    assert upd["first_mb_ratio_max_err"] < 1e-4

    # 2) selfplay (8-seat): all 8 seats controlled -> full 1..8 spread
    runner_sp = EnvRunner(n_games=2, seed=99, threads=2, controlled=(0, 1, 2, 3, 4, 5, 6, 7), config=env_cfg)
    col_sp = FixedStepRolloutCollector(runner_sp, controlled=(0, 1, 2, 3, 4, 5, 6, 7))
    bs = col_sp.collect(model=model, adapter=adapter, rollout_steps=64, device=torch.device("cpu"))
    assert bs is not None and len(bs.actions) > 256
    assert bs.stats["completed_tables"] == pytest.approx(bs.stats["completed_games"] / 8.0)
    assert np.isfinite(bs.returns).all()


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="requires taverngym-37.2")
def test_multiseat_fuse_does_not_double_count_finished_peer_slot(tiny_model, tiny_adapter):
    """When slot 0 already finished in game 0 and peer slot 1 trips Fuse 2 (rejected),
    slot 0 must NOT be emitted a second time as a truncated game, while all seats of game 0 reset cleanly."""
    model, adapter = tiny_model, tiny_adapter
    env_cfg = build_env_config(preset="37.2")
    torch.manual_seed(123)
    runner = EnvRunner(n_games=2, seed=42, threads=1, controlled=(0, 1))
    col = FixedStepRolloutCollector(runner, controlled=(0, 1))
    env = col._ensure_env(model)

    real_step = env.step
    step_calls = {"n": 0}
    orig_g1_seed = json.loads(env.save(1))["game"]["seed"]

    def _mock_step(actions):
        step_calls["n"] += 1
        rew, done, info = real_step(actions)
        rew = np.array(rew, dtype=np.float32, copy=True)
        done = np.array(done, dtype=bool, copy=True)
        pl = np.array(info["placement"], dtype=np.int64, copy=True)
        rej = np.zeros(env.n_slots, dtype=bool)
        if step_calls["n"] == 2:
            # Slot 0 (game 0, seat 0) finishes cleanly at 8th place; game 0 does NOT reset yet
            done[0] = True
            pl[0] = 8
            rew[0] = -1.0
        elif step_calls["n"] >= 3 and col._reset_counter == 0:
            # Slot 1 (game 0, seat 1) gets rejected until Fuse 2 triggers ONCE on game 0
            rej[1] = True
        return rew, done, {**info, "placement": pl, "rejected": rej}

    env.step = _mock_step
    # Keep slot 0 non-ready and slot 1 ready between step 2 and fuse reset so the fuse triggers deterministically
    real_obs_into = env.observe_into

    def _mock_obs_into(buf=None):
        out = real_obs_into(buf)
        if step_calls["n"] >= 2 and col._reset_counter == 0:
            out["ready"][0] = False
            out["ready"][1] = True
            if not bool(out["action_mask"][1].any()):
                out["action_mask"][1, 0] = True
        return out

    env.observe_into = _mock_obs_into

    batch = col.collect(
        model=model,
        adapter=adapter,
        rollout_steps=7,
        device=torch.device("cpu"),
        max_consecutive_rejected=2,
    )
    assert batch is not None
    assert batch.stats["wave_fuse_triggered"] == 1.0
    assert col._reset_counter == 1
    # Exactly 1 valid placement (slot 0 finished at step 2) and exactly 1 fuse-truncated slot (slot 1),
    # NEVER 2 truncated slots (slot 0 must NOT be double-counted!).
    assert batch.stats["valid_placement_games"] == 1.0
    assert batch.stats["truncated_games"] == 1.0
    assert batch.stats["completed_games"] == 2.0
    # All slots of game 0 are alive again after reset; healthy game 1 was untouched
    assert bool(col._slot_alive[0]) and bool(col._slot_alive[1])
    assert json.loads(env.save(1))["game"]["seed"] == orig_g1_seed


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="requires taverngym-37.2")
def test_s3_m3a_warmup_yaml_and_run_training_smoke(tmp_path: Path):
    """Validate S3-M3a warmup YAML and end-to-end run_training in 37.2 mixed fixed_step mode."""
    cfg_path = REPO_ROOT / "configs" / "ppo_stage3_m3a_warmup_paper18m.yaml"
    assert cfg_path.is_file()
    cfg = TrainConfig.from_yaml(cfg_path)
    cfg.check_reserved()
    assert cfg.env_preset == "37.2"
    assert cfg.mode == "mixed"
    assert cfg.rollout_mode == "fixed_step"
    assert cfg.rust_library is None
    assert cfg.strict_text_emb is True
    assert isinstance(cfg.task_brief, dict) and all(cfg.task_brief.get(k) for k in ("tag", "what", "why", "watch"))

    mcfg = ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, use_text_emb=False, factored=True)
    smoke_cfg = TrainConfig(
        seed=42,
        mode="mixed",
        env_preset="37.2",
        rollout_mode="fixed_step",
        rollout_steps=16,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        max_aligned_decisions_per_iter=128,
        total_iterations=2,
        minibatch_size=32,
        micro_batch_size=16,
        epochs=1,
        strict_text_emb=False,
        checkpoint_every_iters=2,
        slim_every_iters=2,
        eval_every_iters=0,
        watchdog_enabled=False,
    )
    run_dir = tmp_path / "s3_m3a_smoke"
    metrics_path = run_training(
        model_cfg=mcfg,
        train_cfg=smoke_cfg,
        run_dir=run_dir,
        device_override="cpu",
    )
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[-1]["mode"] == "mixed"
    assert rows[-1]["first_mb_ratio_max_err"] < 1e-4


def test_dashboard_receiver_single_point_xaxis_and_stage3_eval_rendering(tmp_path: Path):
    dr = _load_dashboard_receiver()

    # 1) Single-point chart must center the point and emit only ONE "step 8" tick (never "step 8 | step 8 | step 9")
    svg_single = dr._svg_line_chart(
        "R1 Ladder Avg Placement (Lower is Better)",
        [8.0],
        [("T0_sample", [8.0], "#38bdf8")],
        y_min=1.0,
        y_max=8.0,
        x_prefix="step ",
        val_fmt=".2f",
    )
    assert svg_single.count(">step 8<") == 1
    assert ">step 9<" not in svg_single

    # 2) Stage 3 (37.2) evals: includes T5, hides 37.0.2 L-600/L-575 reference lines & empty R3 card
    evals_dir = tmp_path / "files" / "s3_m2_ab_firstplace" / "evals"
    evals_dir.mkdir(parents=True)
    summary = {
        "name": "s3_m2_ab_firstplace_step08",
        "status": "complete",
        "config": {"env_preset": "37.2", "r1_backend": "rust"},
        "completed": ["r1_T0_sample", "r1_T3_sample", "r1_T4_sample", "r1_T5_sample", "r2_network"],
        "pending": [],
        "results": {
            "r1_T0_sample": {"avg_placement": {"mean": 4.20}, "env_preset": "37.2"},
            "r1_T3_sample": {"avg_placement": {"mean": 5.10}, "env_preset": "37.2"},
            "r1_T3_greedy": {"avg_placement": {"mean": 4.90}, "env_preset": "37.2"},
            "r1_T4_sample": {"avg_placement": {"mean": 6.20}, "env_preset": "37.2"},
            "r1_T4_greedy": {"avg_placement": {"mean": 6.00}, "env_preset": "37.2"},
            "r1_T5_sample": {"avg_placement": {"mean": 7.10}, "env_preset": "37.2"},
            "r1_T5_greedy": {"avg_placement": {"mean": 6.95}, "env_preset": "37.2"},
            "r2_network": {
                "decision_accuracy": 0.31,
                "groups": {"policy_map": {"acc": 0.25, "correct": 20, "n": 80}, "value_rank": {"acc": 0.34}},
            },
        },
    }
    (evals_dir / "s3_m2_ab_firstplace_step08__summary.json").write_text(json.dumps(summary), encoding="utf-8")
    recs = dr._load_run_evals(tmp_path, "s3_m2_ab_firstplace")
    assert len(recs) == 1
    assert recs[0]["t5_s"] == pytest.approx(7.10)
    assert recs[0]["t5_g"] == pytest.approx(6.95)
    assert recs[0]["env_preset"] == "37.2"

    html_372 = dr._render_eval_progress_section("s3_m2_ab_firstplace", recs, include_pfsp_chart=False)
    assert "T5_sample" in html_372
    assert "R1 T5 (Ceiling)" in html_372
    assert "T5 (s / g)" in html_372
    assert "L-600 T3" not in html_372
    assert "Waiting for R3 OpenSkill" not in html_372
    assert ">step 9<" not in html_372
    # 1 in KPI card + 1 in R1 chart + 1 in R2 chart + 1 in eval table (never duplicated on same x-axis)
    assert html_372.count(">step 8<") == 4

    # 3) Legacy Stage 2 (37.0.2) evals keep L-600 references & R3 card unchanged
    evals_s2 = tmp_path / "files" / "stage2c_run1_paper18m" / "evals"
    evals_s2.mkdir(parents=True)
    summary_s2 = {
        "name": "stage2c_step00000100",
        "status": "complete",
        "completed": ["r1_T3_sample", "r1_T4_sample"],
        "pending": [],
        "results": {
            "r1_T3_sample": {"avg_placement": {"mean": 2.40}},
            "r1_T4_sample": {"avg_placement": {"mean": 5.30}},
        },
    }
    (evals_s2 / "stage2c_step00000100__summary.json").write_text(json.dumps(summary_s2), encoding="utf-8")
    recs_s2 = dr._load_run_evals(tmp_path, "stage2c_run1_paper18m")
    html_s2 = dr._render_eval_progress_section("stage2c_run1_paper18m", recs_s2, include_pfsp_chart=False)
    assert "L-600 T3" in html_s2
    assert "Waiting for R3 OpenSkill" in html_s2
    assert "R1 T5 (Ceiling)" not in html_s2
