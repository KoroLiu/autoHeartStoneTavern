"""2-process CPU gloo DDP tests: uneven sample alignment, global adv norm, ratio==1, lockstep SIGUSR1."""

from __future__ import annotations

import os
import socket

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from autotavern_rl.checkpoint import CheckpointManager
from autotavern_rl.episode_buffer import RolloutBatch
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step
from tests.test_ppo_toy_env import _IdentityAdapter, _ToyMaskedPolicy


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_dummy_batch(model: _ToyMaskedPolicy, n: int, seed: int) -> RolloutBatch:
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n, 8)).astype(np.float32)
    masks = np.zeros((n, 245), dtype=bool)
    masks[:, :4] = True
    with torch.no_grad():
        acts, lps, vals = model.act({"x": torch.from_numpy(feats)}, torch.from_numpy(masks))
    advs = rng.normal(loc=2.0 * (seed + 1), scale=3.0, size=(n,)).astype(np.float32)
    rets = vals.numpy() + advs
    pls = rng.integers(0, 8, size=(n,), dtype=np.int64)
    return RolloutBatch(
        features=feats,
        cards=np.zeros((n, 1), dtype=np.int32),
        action_mask=masks,
        actions=acts.numpy(),
        old_log_probs=lps.numpy(),
        values=vals.numpy(),
        returns=rets.astype(np.float32),
        advantages=advs,
        placements=pls,
        has_placement=np.ones(n, dtype=bool),
        stats={},
    )


def _ddp_worker(rank: int, world_size: int, port: int, run_dir: str, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        base = _ToyMaskedPolicy()
        ddp_model = DDP(base)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        adapter = _IdentityAdapter()

        # Deliberately UNEQUAL sample lengths across ranks (rank 0: 1300, rank 1: 1100)
        n = 1300 if rank == 0 else 1100
        batch = _make_dummy_batch(base, n=n, seed=rank)
        cfg = TrainConfig(minibatch_size=512, micro_batch_size=128, epochs=1)

        metrics = ppo_update_step(
            model=ddp_model,
            optimizer=opt,
            batch=batch,
            adapter=adapter,
            cfg=cfg,
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
        )

        # Now test lockstep stop: ONLY rank 0 raises stop_flag -> BOTH ranks must exit cleanly
        stop_metrics = ppo_update_step(
            model=ddp_model,
            optimizer=opt,
            batch=_make_dummy_batch(base, n=1024, seed=rank + 10),
            adapter=adapter,
            cfg=cfg,
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            stop_flag_fn=(lambda: rank == 0),
        )
        if rank == 0:
            mgr = CheckpointManager(run_dir, max_runs_gb=1.0, min_free_gb=0.001, keep_full=2)
            mgr.save_full(1, {"model": base.state_dict(), "opt": opt.state_dict(), "iter": 1})
        dist.barrier()
        out_queue.put((rank, metrics, stop_metrics))
    finally:
        dist.destroy_process_group()


def test_ddp_uneven_alignment_global_adv_norm_and_lockstep_stop(tmp_path):
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_worker, args=(2, port, str(tmp_path / "runs"), q), nprocs=2, join=True)
    results = dict((r, (m, sm)) for r, m, sm in [q.get(timeout=10), q.get(timeout=10)])
    for r in (0, 1):
        m, sm = results[r]
        assert m["aligned_samples_per_rank"] == 1024  # floor(min(1300,1100), 256) = 1024
        assert m["first_mb_ratio_max_err"] < 1e-4
        assert abs(m["global_adv_norm_mean"]) < 1e-4
        assert abs(m["global_adv_norm_std"] - 1.0) < 1e-2
        assert sm["stopped_early"] == 1.0
    mgr = CheckpointManager(tmp_path / "runs", max_runs_gb=1.0, min_free_gb=0.001, keep_full=2)
    loaded = mgr.load_latest()
    assert loaded is not None and loaded["iter"] == 1
