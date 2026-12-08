"""Unit tests for Codex-audited straggler diagnostics, zero-copy keep_idx alignment, and OMP decoupling."""

from __future__ import annotations

import copy
import json
import socket
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from autotavern_rl.episode_buffer import FixedStepRolloutCollector, RolloutBatch, collect_complete_episodes
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.lab_guard import resolve_omp_threads
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import (
    OUTER_TIMING_KEYS,
    ROLLOUT_TIMING_KEYS,
    UPDATE_DIAG_KEYS,
    UPDATE_TIMING_KEYS,
    TrainConfig,
    _format_cpu_affinity,
    ppo_update_step,
    run_training,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_synthetic_batch(
    n_rows: int,
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    seed: int = 123,
) -> RolloutBatch:
    """Build a valid synthetic RolloutBatch using real env observations so every feature/card/mask is legal."""
    runner = EnvRunner(n_games=4, seed=seed, threads=1)
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    # Collect enough steps to exceed n_rows, then slice cleanly
    steps = max(40, (n_rows // 4) + 16)
    raw = collector.collect(
        model=model,
        adapter=adapter,
        rollout_steps=steps,
        device=torch.device("cpu"),
    )
    assert raw is not None and len(raw.actions) >= n_rows

    return RolloutBatch(
        features=raw.features[:n_rows].copy(),
        cards=raw.cards[:n_rows].copy(),
        action_mask=raw.action_mask[:n_rows].copy(),
        actions=raw.actions[:n_rows].copy(),
        old_log_probs=raw.old_log_probs[:n_rows].copy(),
        values=raw.values[:n_rows].copy(),
        returns=raw.returns[:n_rows].copy(),
        advantages=raw.advantages[:n_rows].copy(),
        placements=raw.placements[:n_rows].copy(),
        has_placement=raw.has_placement[:n_rows].copy(),
        stats=dict(raw.stats),
    )


def test_zero_copy_keep_idx_exact_microbatch_and_update_equivalence(tiny_model, tiny_adapter):
    """Codex conditional P0 gate: zero-copy keep_idx must feed identical microbatches & produce identical PPO updates."""
    local_len = 150
    aligned_len = 96  # forces aligned_len < local_len (trimming via keep_idx)
    batch = _make_synthetic_batch(local_len, tiny_model, tiny_adapter, seed=321)

    # Snapshot original batch arrays to prove zero-copy path never mutates inputs
    orig_f = batch.features.copy()
    orig_c = batch.cards.copy()
    orig_m = batch.action_mask.copy()

    cfg = TrainConfig(
        seed=77,
        minibatch_size=32,
        micro_batch_size=16,
        epochs=2,
        max_aligned_decisions_per_iter=aligned_len,
        target_kl=10.0,  # disable early KL abort so every microbatch across both epochs executes
        kl_abort_mult=10.0,
        lr=1e-3,
        precision="fp32",
        allow_tf32=False,
    )

    # Build the exact legacy pre-copied batch using the identical trim_gen seed formula
    trim_gen = torch.Generator(device="cpu")
    trim_gen.manual_seed(cfg.seed + 0 * 19937 + 5 * 1_000_003 + local_len)
    expected_keep_idx = torch.randperm(local_len, generator=trim_gen).numpy()[:aligned_len]
    precopied_batch = RolloutBatch(
        features=batch.features[expected_keep_idx].copy(),
        cards=batch.cards[expected_keep_idx].copy(),
        action_mask=batch.action_mask[expected_keep_idx].copy(),
        actions=batch.actions[expected_keep_idx].copy(),
        old_log_probs=batch.old_log_probs[expected_keep_idx].copy(),
        values=batch.values[expected_keep_idx].copy(),
        returns=batch.returns[expected_keep_idx].copy(),
        advantages=batch.advantages[expected_keep_idx].copy(),
        placements=batch.placements[expected_keep_idx].copy(),
        has_placement=batch.has_placement[expected_keep_idx].copy(),
        stats=dict(batch.stats),
    )

    # Spy on adapter.encode_batch to verify every single microbatch (training + _post_update_kl) matches row-for-row
    class _SpyAdapter:
        def __init__(self, inner: ObsAdapter) -> None:
            self._inner = inner
            self.calls: list[tuple[np.ndarray, np.ndarray]] = []

        def encode_batch(self, features: np.ndarray, cards: np.ndarray, device: torch.device):
            self.calls.append((features.copy(), cards.copy()))
            return self._inner.encode_batch(features, cards, device=device)

    m_zero = copy.deepcopy(tiny_model)
    m_copy = copy.deepcopy(tiny_model)
    opt_zero = torch.optim.Adam(m_zero.parameters(), lr=cfg.lr)
    opt_copy = torch.optim.Adam(m_copy.parameters(), lr=cfg.lr)
    spy_zero = _SpyAdapter(tiny_adapter)
    spy_copy = _SpyAdapter(tiny_adapter)

    upd_zero = ppo_update_step(
        model=m_zero,
        optimizer=opt_zero,
        batch=batch,
        adapter=spy_zero,  # type: ignore[arg-type]
        cfg=cfg,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        iteration=5,
    )
    upd_copy = ppo_update_step(
        model=m_copy,
        optimizer=opt_copy,
        batch=precopied_batch,
        adapter=spy_copy,  # type: ignore[arg-type]
        cfg=cfg,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        iteration=5,
    )

    # 1. Input arrays untouched
    assert np.array_equal(batch.features, orig_f)
    assert np.array_equal(batch.cards, orig_c)
    assert np.array_equal(batch.action_mask, orig_m)

    # 2. Exact microbatch parity across all epochs + _post_update_kl
    # 2 epochs * (96 / 16 = 6 microbatches) + _post_update_kl (96 / 16 = 6 microbatches) = 18 calls
    assert len(spy_zero.calls) == 18
    assert len(spy_copy.calls) == 18
    for i, ((fz, cz), (fc, cc)) in enumerate(zip(spy_zero.calls, spy_copy.calls)):
        assert np.array_equal(fz, fc), f"features mismatch at encode_batch call {i}"
        assert np.array_equal(cz, cc), f"cards mismatch at encode_batch call {i}"

    # 3. Exact PPO metric & diagnostic parity
    assert upd_zero["opt_steps"] == upd_copy["opt_steps"] == 6.0
    assert upd_zero["aligned_samples_per_rank"] == upd_copy["aligned_samples_per_rank"] == float(aligned_len)
    assert upd_zero["per_rank"]["0"]["local_len"] == float(local_len)
    assert upd_zero["per_rank"]["0"]["trimmed"] == 1.0
    assert upd_copy["per_rank"]["0"]["local_len"] == float(aligned_len)
    assert upd_copy["per_rank"]["0"]["trimmed"] == 0.0
    assert upd_zero["t_ddp_sync"] == 0.0
    assert upd_zero["first_mb_ratio_max_err"] < 1e-4

    for key in (
        "policy_loss",
        "value_loss",
        "placement_loss",
        "placement_acc",
        "entropy",
        "type_entropy",
        "target_entropy",
        "clip_frac",
        "approx_kl",
        "kl_post_update",
        "explained_variance",
        "grad_norm",
        "global_adv_norm_mean",
        "global_adv_norm_std",
    ):
        assert upd_zero[key] == pytest.approx(upd_copy[key], abs=1e-7, rel=1e-6), f"metric mismatch on {key}"

    # 4. Exact parameter parity after full multi-epoch update
    for (n1, p1), (n2, p2) in zip(m_zero.named_parameters(), m_copy.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-7, rtol=1e-6), f"parameter drift on {n1}"


def test_episode_buffer_emits_diag_summary_and_batch_pack_timings(tiny_model, tiny_adapter):
    """Both wave_complete and fixed_step collectors record diag_summary and batch_pack timings."""
    runner_w = EnvRunner(n_games=2, seed=11, threads=1)
    bw = collect_complete_episodes(
        runner=runner_w,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=32,
        device=torch.device("cpu"),
    )
    assert bw is not None
    assert bw.stats["timing"]["diag_summary"] >= 0.0
    assert bw.stats["timing"]["batch_pack"] >= 0.0

    runner_f = EnvRunner(n_games=2, seed=12, threads=1)
    col = FixedStepRolloutCollector(runner_f, controlled=(0,))
    bf = col.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=16, device=torch.device("cpu"))
    assert bf is not None
    assert bf.stats["timing"]["diag_summary"] >= 0.0
    assert bf.stats["timing"]["batch_pack"] >= 0.0


def test_single_rank_training_emits_granular_timings_and_rank_topology(tmp_path, tiny_model_cfg):
    run_dir = tmp_path / "single_diag"
    tcfg = TrainConfig(
        seed=5,
        mode="bots",
        n_games_per_rank=2,
        threads_per_rank=1,
        rollout_mode="fixed_step",
        rollout_steps=16,
        target_decisions_per_iter=32,
        max_aligned_decisions_per_iter=24,  # forces trimmed=1.0
        total_iterations=1,
        minibatch_size=8,
        micro_batch_size=8,
        epochs=1,
        checkpoint_every_iters=10,
        eval_every_iters=0,
        dashboard_every_iters=0,
        watchdog_enabled=False,
        precision="fp32",
    )
    run_training(model_cfg=tiny_model_cfg, train_cfg=tcfg, run_dir=run_dir, device_override="cpu")

    rec = json.loads((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["t_ddp_sync"] == 0.0
    for k in (*UPDATE_TIMING_KEYS, *OUTER_TIMING_KEYS):
        assert k in rec and rec[k] >= 0.0
        assert k in rec["per_rank"]["0"] and rec["per_rank"]["0"][k] >= 0.0
    for k in ROLLOUT_TIMING_KEYS:
        assert f"t_{k}" in rec and rec[f"t_{k}"] >= 0.0
        assert f"t_{k}" in rec["per_rank"]["0"] and rec["per_rank"]["0"][f"t_{k}"] >= 0.0
    for k in UPDATE_DIAG_KEYS:
        assert k in rec["per_rank"]["0"]
    assert rec["per_rank"]["0"]["local_len"] >= rec["aligned_samples_per_rank"]

    topo = json.loads((run_dir / "rank_topology.json").read_text(encoding="utf-8"))
    assert topo["world_size"] == 1
    assert len(topo["ranks"]) == 1
    assert topo["ranks"][0]["rank"] == 0
    assert topo["ranks"][0]["gpu_id"] is None
    assert isinstance(topo["ranks"][0]["torch_num_threads"], int)


def _ddp_diag_worker(rank: int, world_size: int, port: int, run_dir_str: str, model_cfg_dict: dict) -> None:
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    tcfg = TrainConfig(
        seed=42,
        mode="bots",
        n_games_per_rank=2,
        threads_per_rank=1,
        rollout_mode="fixed_step",
        rollout_steps=16,
        target_decisions_per_iter=64,
        max_aligned_decisions_per_iter=32,  # 16/rank -> forces trimming on both ranks
        total_iterations=1,
        minibatch_size=16,
        micro_batch_size=8,
        epochs=1,
        checkpoint_every_iters=10,
        eval_every_iters=0,
        dashboard_every_iters=0,
        watchdog_enabled=False,
        precision="fp32",
    )
    run_training(
        model_cfg=ModelConfig(**model_cfg_dict),
        train_cfg=tcfg,
        run_dir=Path(run_dir_str),
        device_override="cpu",
    )


def test_ddp_training_gathers_all_new_per_rank_timings_and_topology(tmp_path, tiny_model_cfg):
    run_dir = tmp_path / "ddp_diag"
    port = _find_free_port()
    from dataclasses import asdict

    mp.spawn(
        _ddp_diag_worker,
        args=(2, port, str(run_dir), asdict(tiny_model_cfg)),
        nprocs=2,
        join=True,
    )
    rec = json.loads((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(rec["per_rank"]) == {"0", "1"}
    for r in ("0", "1"):
        pr = rec["per_rank"][r]
        for k in (*UPDATE_TIMING_KEYS, *OUTER_TIMING_KEYS, *UPDATE_DIAG_KEYS):
            assert k in pr, f"missing {k} in per_rank[{r}]"
        for k in ROLLOUT_TIMING_KEYS:
            assert f"t_{k}" in pr, f"missing t_{k} in per_rank[{r}]"
        assert pr["trimmed"] == 1.0

    topo = json.loads((run_dir / "rank_topology.json").read_text(encoding="utf-8"))
    assert topo["world_size"] == 2
    assert [r["rank"] for r in topo["ranks"]] == [0, 1]


def test_lab_guard_resolve_omp_threads_and_affinity_formatter():
    # Default falls back to threads_per_gpu
    assert resolve_omp_threads({}, threads_per_gpu=16) == 16
    assert resolve_omp_threads({"omp_threads_per_gpu": None}, threads_per_gpu=16) == 16
    # YAML override
    assert resolve_omp_threads({"omp_threads_per_gpu": 2}, threads_per_gpu=16) == 2
    # CLI override wins over YAML
    assert resolve_omp_threads({"omp_threads_per_gpu": 4}, threads_per_gpu=16, cli_override=2) == 2
    # Invalid inputs rejected
    with pytest.raises(ValueError):
        resolve_omp_threads({"omp_threads_per_gpu": 0}, threads_per_gpu=16)
    with pytest.raises(ValueError):
        resolve_omp_threads({"omp_threads_per_gpu": 32}, threads_per_gpu=16)
    with pytest.raises(ValueError):
        resolve_omp_threads({"omp_threads_per_gpu": True}, threads_per_gpu=16)

    assert _format_cpu_affinity([0, 1, 2, 3, 8, 10, 11]) == "0-3,8,10-11"
    assert _format_cpu_affinity([]) == ""
