"""End-to-end Rung 1 smoke test: train -> checkpoint -> resume (discarding in-flight env) -> eval -> bench."""

from __future__ import annotations

import json

import torch

from autotavern_rl.bench_throughput import benchmark_config
from autotavern_rl.model import ModelConfig
from autotavern_rl.ppo_train import TrainConfig, run_training


def test_end_to_end_rung1_train_resume_and_benchmark(tmp_path, capsys):
    run_dir = tmp_path / "runs" / "smoke"
    model_cfg = ModelConfig.from_yaml("configs/model_small.yaml")
    train_cfg = TrainConfig(
        seed=7,
        n_games_per_rank=4,
        threads_per_rank=2,
        target_decisions_per_iter=512,
        total_iterations=2,
        minibatch_size=256,
        micro_batch_size=128,
        epochs=1,
        checkpoint_every_iters=1,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        keep_full_checkpoints=2,
    )

    metrics_path = run_training(model_cfg, train_cfg, run_dir, resume=False, device_override="cpu")
    out1 = capsys.readouterr().out
    assert "[iter=   1/2 |" in out1
    assert "[iter=   2/2 |" in out1
    assert "Saved checkpoint: ckpt_step_00000002.pt" in out1
    assert (run_dir / "dashboard.html").exists()
    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    for key in (
        "iteration",
        "wall_time_s",
        "elapsed_s",
        "iter_s",
        "rollout_s",
        "update_s",
        "total_decisions",
        "decisions_per_sec",
        "decisions_per_game",
        "avg_placement",
        "top1_rate",
        "top4_rate",
        "truncated_game_rate",
        "explained_variance",
        "entropy",
        "clip_frac",
        "approx_kl",
        "placement_acc",
        "first_mb_ratio_max_err",
    ):
        assert key in rows[-1]
    assert rows[-1]["first_mb_ratio_max_err"] < 1e-4

    # Resume into iteration 3 (fresh games started cleanly after reload)
    train_cfg.total_iterations = 3
    run_training(model_cfg, train_cfg, run_dir, resume=True, device_override="cpu")
    out2 = capsys.readouterr().out
    assert "Resumed from iteration 2" in out2
    assert "[iter=   3/3 |" in out2
    rows2 = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows2) == 3
    assert rows2[-1]["iteration"] == 3
    assert rows2[-1]["total_decisions"] > rows[-1]["total_decisions"]

    # Throughput benchmarker dry run
    bench = benchmark_config(
        model_cfg=model_cfg,
        n_games=4,
        threads=2,
        target_decisions=400,
        precision="fp32",
        use_compile=False,
        device=torch.device("cpu"),
    )
    assert bench["decisions_per_sec"] > 0.0
    assert bench["est_hours_per_310m_stage"] > 0.0
    assert bench["max_logit_diff_vs_fp32"] == 0.0


def test_rung1_long_config_loads_faithfully():
    cfg = TrainConfig.from_yaml("configs/ppo_rung1_long.yaml")
    assert cfg.precision == "fp32"
    assert cfg.allow_tf32 is False
    assert cfg.compile is False
    assert cfg.total_iterations == 1500
    assert cfg.n_games_per_rank == 128
    assert cfg.threads_per_rank == 16
    assert cfg.gamma == 1.0
    assert cfg.gae_lambda == 0.995
