"""TDD tests for Stage 2B Task 6: Multi-role 2/4/2/0 seat mixer and end-to-end training."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl.checkpoint import CheckpointManager
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.opponent_pool import OpponentPool, OpponentSeatMixer
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training
from autotavern_rl.stats import SEEDSET_SMOKE


def _save_tiny_ckpt(path: Path, model, model_cfg) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_cfg": asdict(model_cfg)}, path)
    return path


def test_mixed_rollout_only_puts_learner_steps_in_batch(tmp_path: Path, tiny_model, tiny_model_cfg, tiny_adapter):
    import copy

    device = torch.device("cpu")
    # Perturb snapshot weights distinctly from learner so any leaked snapshot step would blow up PPO ratio >> 1e-4
    snap_model_a = copy.deepcopy(tiny_model)
    snap_model_b = copy.deepcopy(tiny_model)
    with torch.no_grad():
        for p in snap_model_a.parameters():
            p.add_(0.6 * torch.randn_like(p))
        for p in snap_model_b.parameters():
            p.add_(0.6 * torch.randn_like(p))
    ckpt_a = _save_tiny_ckpt(tmp_path / "snap_a.pt", snap_model_a, tiny_model_cfg)
    ckpt_b = _save_tiny_ckpt(tmp_path / "snap_b.pt", snap_model_b, tiny_model_cfg)

    pool = OpponentPool(max_active=12)
    pool.register("init", ckpt_a, step=0, protected=True)
    pool.register("step_50", ckpt_b, step=50)

    mixer = OpponentSeatMixer(
        pool=pool,
        n_learners=2,
        n_snapshots=4,
        n_bots=2,
        device=device,
        seed=SEEDSET_SMOKE,
    )
    runner = EnvRunner(n_games=4, seed=SEEDSET_SMOKE, threads=1)
    # Small target_decisions so exactly 1 wave of 4 tables runs
    batch = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=10,
        device=device,
        opponent_mixer=mixer,
    )
    assert batch is not None
    # Review Focus 3: 4 tables * 2 learner seats = 8 completed learner games (NOT 4 * 6 = 24!)
    assert batch.stats["completed_tables"] == 4.0
    assert batch.stats["completed_games"] == 8.0
    assert batch.stats["snapshot_infer_s"] >= 0.0
    assert sum(batch.stats["opponent_exposure"].values()) == 16  # 4 tables * 4 snapshot seats
    assert len(batch.stats["table_outcomes"]) > 0

    # Strict on-policy check: first minibatch ratio err must be < 1e-4 (no snapshot steps contaminated batch)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    cfg = TrainConfig(seed=SEEDSET_SMOKE, minibatch_size=64, micro_batch_size=32, epochs=1)
    upd = ppo_update_step(tiny_model, opt, batch, tiny_adapter, cfg, device, iteration=1)
    assert upd["first_mb_ratio_max_err"] < 1e-4


def test_mixed_rollout_trains_end_to_end_with_init_from_and_kl_anchor(tmp_path: Path, tiny_model_cfg):
    # 1. Produce an initial checkpoint to use as --init-from and KL anchor ref
    src_dir = tmp_path / "runs" / "src_stage1"
    src_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=128,
        total_iterations=1,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    run_training(tiny_model_cfg, src_cfg, src_dir, device_override="cpu")
    src_ckpt = CheckpointManager(src_dir).latest_path()
    assert src_ckpt is not None

    # 2. Run 2 iterations of full Stage 2B pipeline: init_from + warmup + kl_anchor + 2/4/2/0 PFSP mixer
    dst_dir = tmp_path / "runs" / "stage2b_smoke"
    cfg_2iter = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=128,
        max_aligned_decisions_per_iter=128,
        total_iterations=2,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        lr=7.5e-5,
        lr_warmup_iters=2,
        lr_warmup_start=1.5e-5,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.5,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        init_from=str(src_ckpt),
        kl_anchor={"coef": 0.03, "hold_iters": 25, "end_iters": 100},
        opponent_mix={
            "learners": 2,
            "snapshots": 4,
            "bots": 2,
            "library": 0,
            "register_every_iters": 1,
            "max_active": 12,
        },
    )
    metrics_path = run_training(tiny_model_cfg, cfg_2iter, dst_dir, device_override="cpu")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]

    required_new_keys = {
        "lr",
        "kl_anchor_beta",
        "kl_anchor_total",
        "kl_anchor_type",
        "kl_anchor_target",
        "aligned_learner_decisions_per_hour",
        "completed_tables",
        "completed_tables_per_hour",
        "t_snapshot_infer",
        "opponent_exposure",
        "pfsp_win_rates",
    }
    for r in rows:
        assert required_new_keys <= set(r)
        assert r["nan_detected"] == 0.0
        assert r["first_mb_ratio_max_err"] < 1e-4
        assert r["completed_tables"] >= 4.0
        assert r["aligned_learner_decisions_per_hour"] > 0.0
        assert r["completed_tables_per_hour"] > 0.0
        assert isinstance(r["pfsp_win_rates"], dict) and "init" in r["pfsp_win_rates"]

    assert rows[0]["kl_anchor_first_mb"] < 1e-6
    assert rows[0]["lr"] == pytest.approx(1.5e-5)
    assert rows[1]["lr"] == pytest.approx(7.5e-5)
    # After iter 1 registered step_000001, iter 2 has both "init" and "step_000001" in pool
    assert "step_000001" in rows[1]["pfsp_win_rates"]

    # 3. Resume for iter 3 and verify lossless opponent_pool restoration
    cfg_3iter = TrainConfig(**{**asdict(cfg_2iter), "total_iterations": 3})
    run_training(tiny_model_cfg, cfg_3iter, dst_dir, resume=True, device_override="cpu")
    rows_after = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["iteration"] for r in rows_after] == [1, 2, 3]
    assert "step_000002" in rows_after[2]["pfsp_win_rates"]


def test_library_seats_in_stage2b_raise_not_implemented(tmp_path: Path, tiny_model_cfg):
    cfg = TrainConfig(
        opponent_mix={"learners": 2, "snapshots": 2, "bots": 1, "library": 3},
    )
    with pytest.raises(NotImplementedError, match="Stage 2C"):
        run_training(tiny_model_cfg, cfg, tmp_path / "runs" / "lib_2c", device_override="cpu")


def test_init_opponent_survives_external_init_from_deletion_and_eviction_preserves_ckpt_refs(
    tmp_path: Path, tiny_model_cfg
):
    # Create an external source checkpoint
    src_dir = tmp_path / "runs" / "ext_src"
    base_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=128,
        total_iterations=1,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    run_training(tiny_model_cfg, base_cfg, src_dir, device_override="cpu")
    src_ckpt = CheckpointManager(src_dir).latest_path()
    assert src_ckpt is not None

    # Run 2 iters with max_active=2, register_every=1, keep_full=2 -> iter 1 registers step_1, iter 2 registers step_2
    # (evicting step_1 from active pool while ckpt_step_1 STILL references step_1!)
    dst_dir = tmp_path / "runs" / "self_contained_pool"
    cfg_2 = TrainConfig(
        **{
            **asdict(base_cfg),
            "total_iterations": 2,
            "checkpoint_every_iters": 1,
            "keep_full_checkpoints": 2,
            "init_from": str(src_ckpt),
            "opponent_mix": {
                "learners": 2,
                "snapshots": 4,
                "bots": 2,
                "library": 0,
                "register_every_iters": 1,
                "max_active": 2,
            },
        }
    )
    run_training(tiny_model_cfg, cfg_2, dst_dir, device_override="cpu")
    pool_dir = dst_dir / "checkpoints" / "pool"
    assert (pool_dir / "snap_init.pt").is_file()
    # snap_step_00000001.pt MUST still exist because retained ckpt_step_00000001.pt still references it!
    assert (pool_dir / "snap_step_00000001.pt").is_file()
    assert (pool_dir / "snap_step_00000002.pt").is_file()

    # Delete external --init-from file completely and resume for iter 3 -> MUST succeed using pool/snap_init.pt
    src_ckpt.unlink()
    cfg_3 = TrainConfig(**{**asdict(cfg_2), "total_iterations": 3})
    run_training(tiny_model_cfg, cfg_3, dst_dir, resume=True, device_override="cpu")
    # Now retained full checkpoints are step 2 and step 3; step 1 is pruned and unreferenced -> GC removes snap_step_1!
    assert not (pool_dir / "snap_step_00000001.pt").exists()
    assert (pool_dir / "snap_init.pt").is_file()
    assert (pool_dir / "snap_step_00000002.pt").is_file()
    assert (pool_dir / "snap_step_00000003.pt").is_file()


def _ddp_pool_init_error_worker(rank: int, world_size: int, port: int, run_dir_str: str, tiny_cfg_dict: dict, out_q) -> None:
    import os
    import torch.distributed as dist
    from autotavern_rl.checkpoint import DiskGuardError
    from autotavern_rl.model import ModelConfig

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Impossibly high min_partition_free_gb triggers DiskGuardError on rank 0 during pool snap_init save
        cfg = TrainConfig(
            seed=SEEDSET_SMOKE,
            n_games_per_rank=2,
            threads_per_rank=1,
            target_decisions_per_iter=64,
            total_iterations=1,
            minibatch_size=32,
            micro_batch_size=16,
            eval_every_iters=0,
            slim_every_iters=0,
            min_partition_free_gb=1e9,
            opponent_mix={"learners": 2, "snapshots": 4, "bots": 2, "library": 0},
        )
        try:
            run_training(ModelConfig(**tiny_cfg_dict), cfg, Path(run_dir_str), device_override="cpu")
            out_q.put((rank, "no_error"))
        except DiskGuardError:
            out_q.put((rank, "DiskGuardError"))
        except Exception as exc:
            out_q.put((rank, f"{type(exc).__name__}: {exc}"))
    finally:
        dist.destroy_process_group()


def test_ddp_startup_pool_init_error_propagates_without_deadlock(tmp_path: Path, tiny_model_cfg):
    import socket
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(
        _ddp_pool_init_error_worker,
        args=(2, port, str(tmp_path / "runs" / "ddp_err"), asdict(tiny_model_cfg), q),
        nprocs=2,
        join=True,
    )
    results = dict([q.get(timeout=15), q.get(timeout=15)])
    assert results == {0: "DiskGuardError", 1: "DiskGuardError"}
