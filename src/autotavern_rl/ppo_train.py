"""Deadlock-free multi-GPU DDP PPO trainer (Rung 1 synchronous on-policy baseline)."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import io
import json
import math
import os
import random
import signal
import sys
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
import taverngym
from torch.nn.parallel import DistributedDataParallel as DDP

from autotavern_rl import artifact_sync
from autotavern_rl.arena import HELD_OUT, HELD_OUT_SHA256
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError, _sha256_file
from autotavern_rl.dashboard import (
    format_duration,
    push_dashboard_if_configured,
    read_run_status,
    write_dashboard,
    write_run_status,
    write_run_task_brief,
)
from autotavern_rl.env_runner import (
    DEFAULT_TURN_ACTION_CAPS,
    EnvRunner,
    assert_env_preset_supported,
    taverngym_capabilities,
)
from autotavern_rl.diagnose import TurnStatsAccumulator
from autotavern_rl.episode_buffer import (
    CALIB_BUCKETS,
    FixedStepRolloutCollector,
    RolloutBatch,
    collect_complete_episodes,
    summarize_value_calib,
    truncated_bootstrap_label,
)
from autotavern_rl.eval_bench import evaluate_tavernbench, evaluate_vs_bots
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.opponent_library import (
    DEFAULT_STAGE3_MAX_TRAIN_RUNG,
    AdaptiveLibraryDifficulty,
    LibrarySeatController,
    LibraryTurnIndex,
    assign_wave_rungs,
    format_rung_key,
    format_rung_mix,
    group_by_turn,
    interpolate_tier_curve,
    load_library,
    load_tier_curves,
    normalize_rung_mix,
    rung_mix_equal,
    sample_rung_from_mix,
    validate_stage3_curves_meta,
)
from autotavern_rl.opponent_pool import OpponentPool, OpponentSeatMixer
from autotavern_rl.placement_reward import (
    LINEAR_PLACEMENT_REWARDS,
    PlacementRewardSchedule,
    validate_placement_reward_cfg,
)
from autotavern_rl.provenance import build_manifest, write_manifest
from autotavern_rl.resource_monitor import ResourceMonitor, aggregate_rank_gpu_ids, resolve_rank_gpu_id
from autotavern_rl.rust_library import (
    MAX_STAGE3_TRAIN_RUNG,
    compile_rust_library_spec,
    derive_rank_run_seed,
    format_rust_rung_mix,
    normalize_rust_rung_mix,
    rust_rung_mix_equal,
    verify_rust_library_spec,
)
from autotavern_rl.watchdog import (
    ACTION_GROUP_NAMES,
    ACTION_GROUPS,
    PPOWatchdog,
    WatchdogConfig,
    WatchdogReport,
    action_counts_to_fracs,
    build_dashboard_url,
    compute_normalized_entropy,
    count_action_groups,
    format_watchdog_notification,
    send_wechat_notification,
)


@dataclass
class TrainConfig:
    seed: int = 42
    mode: str = "bots"  # "bots" (1v7), "mixed" (4 learners + 4 bots), or "selfplay" (8 learners)
    learner_seats: list[int] | None = None
    n_games_per_rank: int = 64
    threads_per_rank: int = 8
    target_decisions_per_iter: int = 16384  # global across all DDP ranks
    # Optional GLOBAL per-iter aligned-sample cap across all DDP ranks (split evenly as cap // world_size per rank).
    max_aligned_decisions_per_iter: int | None = None
    total_iterations: int = 100
    turn_action_caps: list[int] | None = field(default_factory=lambda: list(DEFAULT_TURN_ACTION_CAPS))
    dashboard_every_iters: int = 5

    gamma: float = 1.0
    gae_lambda: float = 0.995
    clip_eps: float = 0.2
    # `target_kl` is NOT a routine early-stopping target: it is only the base of the KL circuit
    # breaker. Each minibatch's rank-averaged pre-step KL is compared with kl_abort_mult * target_kl
    # BEFORE optimizer.step(); if exceeded, that minibatch is discarded and the update ends.
    target_kl: float = 0.05
    kl_abort_mult: float = 3.0
    entropy_coef: float = 0.002
    entropy_mode: str = "joint"  # "joint" (H(a)) or "type_only" (H(type), removes cardinality bias)
    value_coef: float = 0.5
    aux_coef: float = 0.1
    lr: float = 3.0e-4
    lr_warmup_iters: int = 0
    lr_warmup_start: float | None = None
    lr_decay_start_iter: int | None = None
    lr_min: float | None = None
    grad_norm_clip: float = 1.0
    minibatch_size: int = 8192
    micro_batch_size: int = 512
    epochs: int = 1

    precision: str = "fp32"  # "fp32" or "amp_bf16"
    allow_tf32: bool = False
    compile: bool = False

    checkpoint_every_iters: int = 10
    eval_every_iters: int = 100
    eval_bot_games: int = 32
    eval_bench_max_per_scenario: int = 1
    eval_combat_rollouts: int = 128
    eval_bench_root: str | None = None
    watchdog_enabled: bool = True
    watchdog_cooldown_s: float = 1800.0
    rollout_max_wave_steps: int = 4000
    rollout_max_consecutive_rejected: int = 10
    rollout_hang_dump_s: float = 120.0
    max_runs_gb: float = 15.0
    min_partition_free_gb: float = 20.0
    keep_full_checkpoints: int = 2

    # Stage 2A telemetry
    diag_sample_frac: float = 0.05  # fraction of slots per wave sampled for per-turn diagnostics
    slim_every_iters: int = 25  # policy-only slim checkpoint cadence (0 disables)
    keep_slim: int = 4  # newest slim checkpoints always kept; older ones pruned only once uploaded
    timing_breakdown: bool = True  # CUDA-synchronised backward/optimizer timers

    # Stage 2B/2C features: init_from, kl_anchor, and opponent_mix (library=0 in 2B; library>0 adaptive in 2C).
    opponent_mix: dict | None = None
    kl_anchor: dict | None = None
    init_from: str | None = None
    # Stage 3 engine preset, high-throughput fixed-step rollout, Rust LibrarySpec, and terminal reward shaping
    env_preset: str | None = None  # e.g. "37.2" for Patch 37.2 rules
    rollout_mode: str = "wave_complete"  # "wave_complete" (legacy) or "fixed_step" (Paper Table 7 style)
    rollout_steps: int = 256  # horizon steps per iteration when rollout_mode == "fixed_step"
    rust_library: dict | None = None  # Stage 3 Rust-native LibrarySpec config (fixed_step only)
    placement_reward: dict | None = None  # Stage 3 first-place goal terminal reward schedule

    # Stage 3 card text-embedding startup gate (prevents silent fallback to all-zero embeddings)
    strict_text_emb: bool = True
    min_text_emb_coverage: float = 0.90
    text_emb_sha256: str | None = None

    # Optional plain-Chinese dashboard summary (`tag`, `what`, `why`, `watch`, or single string shorthand).
    task_brief: dict[str, str] | str | None = None

    def check_reserved(self) -> None:
        if self.rollout_mode not in ("wave_complete", "fixed_step"):
            raise ValueError(f"Unsupported rollout_mode={self.rollout_mode!r} (expected 'wave_complete' or 'fixed_step')")
        if int(self.rollout_steps) <= 0:
            raise ValueError(f"rollout_steps must be positive, got {self.rollout_steps}")
        if self.rollout_mode == "fixed_step" and self.opponent_mix is not None:
            raise ValueError(
                "rollout_mode='fixed_step' does not support legacy Python-seat opponent_mix; "
                "use wave_complete for Stage 2 opponent_mix or rust_library in Stage 3."
            )
        ctrl = _resolve_controlled_seats(self.mode, self.learner_seats)
        if self.rust_library is not None:
            if self.rollout_mode != "fixed_step":
                raise ValueError("rust_library requires rollout_mode='fixed_step'")
            if self.opponent_mix is not None:
                raise ValueError("rust_library and opponent_mix are mutually exclusive")
            _validate_rust_library(self.rust_library, controlled=ctrl)
        if self.placement_reward is not None:
            validate_placement_reward_cfg(self.placement_reward)
        if self.opponent_mix is not None:
            _validate_opponent_mix(self.opponent_mix)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _resolve_controlled_seats(mode: str, learner_seats: list[int] | None) -> tuple[int, ...]:
    """Resolve controlled seat indices for bots (1v7), mixed (4v4), or selfplay (8-seat) modes."""
    if learner_seats is not None and len(learner_seats) > 0:
        seats = tuple(int(s) for s in learner_seats)
        if any(s < 0 or s >= 8 for s in seats) or len(set(seats)) != len(seats):
            raise ValueError(f"Invalid learner_seats={learner_seats}; must be distinct ints in 0..7")
        return seats
    if mode == "bots":
        return (0,)
    if mode == "mixed":
        return (0, 1, 2, 3)
    if mode == "selfplay":
        return (0, 1, 2, 3, 4, 5, 6, 7)
    raise ValueError(f"Unsupported mode: {mode!r} (expected 'bots', 'mixed', or 'selfplay')")


def _amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if precision == "amp_bf16" and device.type == "cuda":
        return torch.bfloat16
    if precision not in ("fp32", "amp_bf16"):
        raise ValueError(f"Unsupported precision: {precision}")
    return None


def _amp_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def _is_distributed(world_size: int) -> bool:
    return world_size > 1 and dist.is_available() and dist.is_initialized()


def _sync_stop_flag(
    stop_flag_fn: Callable[[], bool] | None,
    device: torch.device,
    world_size: int,
) -> bool:
    local_stop = 1 if (stop_flag_fn is not None and stop_flag_fn()) else 0
    if not _is_distributed(world_size):
        return bool(local_stop)
    t = torch.tensor([local_stop], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    return val


def _global_normalize_advantages(
    adv: torch.Tensor,
    device: torch.device,
    world_size: int,
) -> tuple[torch.Tensor, float, float]:
    """Normalize advantages globally across all DDP ranks using exact 1st & 2nd moments."""
    adv_f64 = adv.to(dtype=torch.float64)
    local_count = torch.tensor([float(adv_f64.numel())], dtype=torch.float64, device=device)
    local_sum = adv_f64.sum().unsqueeze(0)
    local_sq = (adv_f64 * adv_f64).sum().unsqueeze(0)

    if _is_distributed(world_size):
        stats = torch.cat([local_count, local_sum, local_sq])
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_n, total_sum, total_sq = stats[0].item(), stats[1].item(), stats[2].item()
    else:
        total_n, total_sum, total_sq = local_count.item(), local_sum.item(), local_sq.item()

    mean = total_sum / max(1.0, total_n)
    var = max(0.0, total_sq / max(1.0, total_n) - mean * mean)
    std = math.sqrt(var) + 1e-8
    normed = ((adv_f64 - mean) / std).float()

    # Re-check global normalized mean/std for diagnostics
    n_sum = normed.to(torch.float64).sum().unsqueeze(0)
    n_sq = (normed.to(torch.float64) ** 2).sum().unsqueeze(0)
    if _is_distributed(world_size):
        chk = torch.cat([n_sum, n_sq])
        dist.all_reduce(chk, op=dist.ReduceOp.SUM)
        g_mean = chk[0].item() / max(1.0, total_n)
        g_std = math.sqrt(max(0.0, chk[1].item() / max(1.0, total_n) - g_mean * g_mean))
    else:
        g_mean = n_sum.item() / max(1.0, total_n)
        g_std = math.sqrt(max(0.0, n_sq.item() / max(1.0, total_n) - g_mean * g_mean))

    return normed, g_mean, g_std


def _compute_explained_variance(
    returns: torch.Tensor,
    values: torch.Tensor,
    device: torch.device,
    world_size: int,
) -> float:
    y = returns.to(torch.float64)
    diff = (returns - values).to(torch.float64)
    n = torch.tensor([float(y.numel())], dtype=torch.float64, device=device)
    vec = torch.stack([n[0], y.sum(), (y * y).sum(), diff.sum(), (diff * diff).sum()])
    if _is_distributed(world_size):
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    total_n = max(1.0, vec[0].item())
    y_mean = vec[1].item() / total_n
    y_var = max(0.0, vec[2].item() / total_n - y_mean * y_mean)
    d_mean = vec[3].item() / total_n
    d_var = max(0.0, vec[4].item() / total_n - d_mean * d_mean)
    if y_var < 1e-12:
        return 0.0
    return float(1.0 - d_var / y_var)


_SYNC_DRAIN_TIMEOUT_S = 300.0  # wait for the final slim/run-file upload at normal exit
_SYNC_DRAIN_SIGNAL_S = 10.0  # after a stop signal (GPU yield / Ctrl-C) exit promptly

_ACTION_GROUP_LUT = np.empty(245, dtype=np.int64)
for _gi, (_gname, _glo, _ghi) in enumerate(ACTION_GROUPS):
    _ACTION_GROUP_LUT[_glo:_ghi] = _gi
_N_GROUPS = len(ACTION_GROUPS)

# Optimisation metrics averaged across DDP ranks (`all_reduce(AVG)` semantics) with per-rank copies kept.
UPDATE_AVG_KEYS: tuple[str, ...] = (
    "policy_loss",
    "value_loss",
    "placement_loss",
    "placement_acc",
    "entropy",
    "type_entropy",
    "target_entropy",
    "clip_frac",
    "kl_anchor_total",
    "kl_anchor_type",
    "kl_anchor_target",
    "v_vs_aux_reward_gap",
    "v_vs_aux_reward_mae",
)
UPDATE_TIMING_KEYS: tuple[str, ...] = (
    "t_backward",
    "t_optimizer",
    "t_ddp_sync",
    "t_align_copy",
    "t_norm_sync",
    "t_post_kl",
    "t_upd_other",
)
UPDATE_DIAG_KEYS: tuple[str, ...] = ("local_len", "trimmed")
ROLLOUT_TIMING_KEYS: tuple[str, ...] = (
    "env_step",
    "obs_encode",
    "inference",
    "snapshot_infer",
    "library_inject",
    "rollout_other",
    "diag_summary",
    "batch_pack",
    "batch_pack_obs",
    "batch_pack_1d",
)
OUTER_TIMING_KEYS: tuple[str, ...] = ("t_rollout_wall", "t_pre_upd_sync", "t_update_wall", "t_upd_other")


def _maybe_cuda_sync(device: torch.device, enabled: bool) -> None:
    if enabled and device.type == "cuda":
        torch.cuda.synchronize(device)


def _gather_per_rank(values: list[float], device: torch.device, world_size: int) -> list[list[float]]:
    """All-gather a fixed-length float vector from every rank (rank order)."""
    local = torch.tensor(values, dtype=torch.float64, device=device)
    if not _is_distributed(world_size):
        return [local.cpu().tolist()]
    bufs = [torch.zeros_like(local) for _ in range(world_size)]
    dist.all_gather(bufs, local)
    return [b.cpu().tolist() for b in bufs]


def _group_cond_entropy_sums(logits: torch.Tensor, mask: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per action group g: sum over rows with >=1 legal action in g of H(target | type=g), and row counts."""
    lg = logits.detach().float()
    mb = mask.bool()
    sums = np.zeros(_N_GROUPS, dtype=np.float64)
    cnts = np.zeros(_N_GROUPS, dtype=np.float64)
    for gi, (_name, lo, hi) in enumerate(ACTION_GROUPS):
        g_mask = mb[:, lo:hi]
        rows = g_mask.any(dim=-1)
        n_rows = int(rows.sum().item())
        if n_rows == 0:
            continue
        x = lg[rows, lo:hi].masked_fill(~g_mask[rows], -1e30)
        lp = F.log_softmax(x, dim=-1)
        p = lp.exp()
        h = -(p * torch.where(g_mask[rows], lp, torch.zeros_like(lp))).sum(dim=-1)
        sums[gi] = float(h.sum().item())
        cnts[gi] = float(n_rows)
    return sums, cnts


def ppo_update_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    adapter: ObsAdapter,
    cfg: TrainConfig,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    stop_flag_fn: Callable[[], bool] | None = None,
    iteration: int = 0,
    ref_model: EntityTransformerPolicy | None = None,
    kl_anchor_beta: float = 0.0,
    max_first_mb_kl_anchor: float | None = None,
    reward_table: tuple[float, ...] | list[float] | None = None,
) -> dict[str, Any]:
    """Run one deadlock-free DDP PPO update with min-length alignment & lockstep stop/KL/NaN checks.

    The KL circuit breaker is evaluated on each minibatch's (rank-averaged) pre-step KL *before*
    `optimizer.step()`: a tripped breaker discards that minibatch's gradients and ends the update.
    Optimisation metrics are rank-averaged (`UPDATE_AVG_KEYS`) and also kept per rank in `per_rank`.
    Timing: `t_backward` includes DDP's gradient all-reduce (overlapped inside backward); `t_ddp_sync`
    counts only the explicit control/metric collectives (0.0 in a single process).
    """
    t_upd_start = time.perf_counter()
    amp_dt = _amp_dtype(cfg.precision, device)
    timing_on = bool(getattr(cfg, "timing_breakdown", True))
    t_backward = 0.0
    t_optimizer = 0.0
    t_ddp_sync = 0.0
    t_align_copy = 0.0
    t_norm_sync = 0.0
    t_post_kl = 0.0

    micro_bs = int(cfg.micro_batch_size)
    grad_accum = max(1, round(cfg.minibatch_size / max(1, world_size * micro_bs)))
    step_chunk = micro_bs * grad_accum

    # 1. Align sample count across DDP ranks (all_reduce MIN) so collective counts match strictly
    local_len = int(len(batch.actions))
    if _is_distributed(world_size):
        t0 = time.perf_counter()
        len_t = torch.tensor([local_len], dtype=torch.int64, device=device)
        dist.all_reduce(len_t, op=dist.ReduceOp.MIN)
        min_len = int(len_t.item())
        t_ddp_sync += time.perf_counter() - t0
    else:
        min_len = local_len

    if cfg.max_aligned_decisions_per_iter is not None:
        cap_global = int(cfg.max_aligned_decisions_per_iter)
        if cap_global <= 0:
            raise ValueError(f"max_aligned_decisions_per_iter must be > 0, got {cap_global}")
        per_rank_cap = cap_global // max(1, world_size)
        if per_rank_cap < 1:
            raise ValueError(
                f"max_aligned_decisions_per_iter ({cap_global}) must be >= world_size ({world_size})"
            )
        min_len = min(min_len, per_rank_cap)

    aligned_len = (min_len // step_chunk) * step_chunk
    if aligned_len == 0:
        # Fallback for tiny unit-test batches smaller than step_chunk
        micro_bs = min(micro_bs, min_len)
        grad_accum = 1
        step_chunk = micro_bs
        aligned_len = (min_len // step_chunk) * step_chunk

    if cfg.entropy_mode not in ("joint", "type_only"):
        raise ValueError(f"Unsupported entropy_mode: {cfg.entropy_mode!r} (expected 'joint' or 'type_only')")

    # Uniformly subsample before cross-rank/chunk trimming so late-finishing (1st/2nd place)
    # trajectories are NEVER systematically dropped by episode-completion-order prefix slicing.
    # Include `iteration` in seed so identical `local_len` across iterations never reuses the same rows.
    # Zero-copy observation alignment: never materialize full-batch copies of features/cards/action_mask
    # (~0.88 GB/rank at 65,536 rows in 37.2); microbatch & post-update KL map logical_idx -> keep_idx[logical_idx].
    t_ac0 = time.perf_counter()
    features = batch.features
    cards = batch.cards
    masks = batch.action_mask
    keep_idx: np.ndarray | None = None
    if aligned_len < local_len:
        trim_gen = torch.Generator(device="cpu")
        trim_gen.manual_seed(cfg.seed + rank * 19937 + int(iteration) * 1_000_003 + local_len)
        keep_idx = torch.randperm(local_len, generator=trim_gen).numpy()[:aligned_len]
        actions_np = batch.actions[keep_idx]
        raw_adv_np = batch.advantages[keep_idx]
        actions_t = torch.from_numpy(actions_np).to(device)
        old_lp_t = torch.from_numpy(batch.old_log_probs[keep_idx]).to(device)
        values_t = torch.from_numpy(batch.values[keep_idx]).to(device)
        returns_t = torch.from_numpy(batch.returns[keep_idx]).to(device)
        raw_adv_t = torch.from_numpy(raw_adv_np).to(device)
        placements_t = torch.from_numpy(batch.placements[keep_idx]).to(device)
        has_pl_t = torch.from_numpy(batch.has_placement[keep_idx]).to(device)
    else:
        actions_np = batch.actions
        raw_adv_np = batch.advantages
        actions_t = torch.from_numpy(batch.actions).to(device)
        old_lp_t = torch.from_numpy(batch.old_log_probs).to(device)
        values_t = torch.from_numpy(batch.values).to(device)
        returns_t = torch.from_numpy(batch.returns).to(device)
        raw_adv_t = torch.from_numpy(batch.advantages).to(device)
        placements_t = torch.from_numpy(batch.placements).to(device)
        has_pl_t = torch.from_numpy(batch.has_placement).to(device)
    t_align_copy = time.perf_counter() - t_ac0

    # 2. Global cross-rank advantage normalization, explained variance, & per-group advantage stats
    t_ns0 = time.perf_counter()
    adv_t, g_adv_mean, g_adv_std = _global_normalize_advantages(raw_adv_t, device, world_size)
    explained_var = _compute_explained_variance(returns_t, values_t, device, world_size)

    # 2b. Raw (pre-normalisation) GAE advantage statistics per action group on the aligned sample
    g_ids = _ACTION_GROUP_LUT[np.clip(np.asarray(actions_np, dtype=np.int64), 0, 244)]
    adv_f64 = np.asarray(raw_adv_np, dtype=np.float64)
    adv_vec = torch.from_numpy(
        np.concatenate(
            [
                np.bincount(g_ids, minlength=_N_GROUPS).astype(np.float64),
                np.bincount(g_ids, weights=adv_f64, minlength=_N_GROUPS),
                np.bincount(g_ids, weights=adv_f64 * adv_f64, minlength=_N_GROUPS),
            ]
        )
    ).to(device)
    t_adv_ar = 0.0
    if _is_distributed(world_size):
        t0 = time.perf_counter()
        dist.all_reduce(adv_vec, op=dist.ReduceOp.SUM)
        t_adv_ar = time.perf_counter() - t0
        t_ddp_sync += t_adv_ar
    adv_arr = adv_vec.cpu().numpy().reshape(3, _N_GROUPS)
    t_norm_sync = max(0.0, (time.perf_counter() - t_ns0) - t_adv_ar)
    adv_by_type: dict[str, dict[str, float]] = {}
    for gi, name in enumerate(ACTION_GROUP_NAMES):
        n_g = float(adv_arr[0, gi])
        if n_g > 0:
            mean_g = adv_arr[1, gi] / n_g
            std_g = math.sqrt(max(0.0, adv_arr[2, gi] / n_g - mean_g * mean_g))
            adv_by_type[name] = {"mean": float(mean_g), "std": float(std_g), "n": int(n_g)}
        else:
            adv_by_type[name] = {"mean": 0.0, "std": 0.0, "n": 0}

    model.train()
    # Deterministic per-rank, per-iteration permutation seed
    perm_gen = torch.Generator(device="cpu")
    perm_gen.manual_seed(cfg.seed + rank * 9973 + int(iteration) * 1_000_033 + aligned_len)

    tot_pi_loss = 0.0
    tot_v_loss = 0.0
    tot_pl_loss = 0.0
    tot_pl_acc = 0.0
    tot_ent = 0.0
    tot_type_ent = 0.0
    tot_target_ent = 0.0
    tot_norm_ent_sum = 0.0
    tot_norm_ent_cnt = 0
    tot_clip = 0.0
    tot_kl = 0.0
    tot_kl_anchor_total = 0.0
    tot_kl_anchor_type = 0.0
    tot_kl_anchor_target = 0.0
    tot_v_aux_gap = 0.0
    tot_v_aux_mae = 0.0
    reward_table_t = torch.tensor(
        tuple(reward_table) if reward_table is not None else LINEAR_PLACEMENT_REWARDS,
        dtype=torch.float32,
        device=device,
    )
    tot_gnorm = 0.0
    cond_ent_sum = np.zeros(_N_GROUPS, dtype=np.float64)
    cond_ent_cnt = np.zeros(_N_GROUPS, dtype=np.float64)
    n_measured = 0  # minibatches with finite losses whose pre-step KL was measured (incl. a KL-aborted one)
    opt_steps = 0
    kl_pre_step_max = 0.0
    first_mb_ratio_max_err = -1.0
    kl_anchor_first_mb = -1.0
    kl_beta = float(kl_anchor_beta)
    use_kl_anchor = ref_model is not None and kl_beta > 0.0
    if use_kl_anchor and ref_model is not None:
        ref_model.eval()
    stopped_early = False
    kl_aborted = False
    nan_detected = False

    is_ddp = isinstance(model, DDP)

    for _epoch in range(cfg.epochs):
        perm = torch.randperm(aligned_len, generator=perm_gen).numpy()
        for start in range(0, aligned_len, step_chunk):
            # Lockstep stop check before every optimizer step
            t0 = time.perf_counter()
            stop_now = _sync_stop_flag(stop_flag_fn, device, world_size)
            if _is_distributed(world_size):
                t_ddp_sync += time.perf_counter() - t0
            if stop_now:
                stopped_early = True
                break

            optimizer.zero_grad(set_to_none=True)
            step_kl_sum = 0.0
            step_pi_sum = 0.0
            step_v_sum = 0.0
            step_pl_sum = 0.0
            step_pl_acc_sum = 0.0
            step_ent_sum = 0.0
            step_type_ent_sum = 0.0
            step_target_ent_sum = 0.0
            step_clip_sum = 0.0
            step_ka_total_sum = 0.0
            step_ka_type_sum = 0.0
            step_ka_target_sum = 0.0
            step_v_aux_gap_sum = 0.0
            step_v_aux_mae_sum = 0.0
            step_ce_sum = np.zeros(_N_GROUPS, dtype=np.float64)
            step_ce_cnt = np.zeros(_N_GROUPS, dtype=np.float64)
            step_nonfinite = False

            for acc_i in range(grad_accum):
                mb_start = start + acc_i * micro_bs
                logical_idx = perm[mb_start : mb_start + micro_bs]
                obs_idx = keep_idx[logical_idx] if keep_idx is not None else logical_idx
                mb_obs = adapter.encode_batch(features[obs_idx], cards[obs_idx], device=device)
                mb_mask = torch.from_numpy(masks[obs_idx]).to(device, non_blocking=True)
                idx_t = torch.from_numpy(logical_idx).to(device)

                mb_act = actions_t[idx_t]
                mb_old_lp = old_lp_t[idx_t]
                mb_ret = returns_t[idx_t]
                mb_adv = adv_t[idx_t]
                mb_pl = placements_t[idx_t]
                mb_has_pl = has_pl_t[idx_t]

                sync_ctx = (
                    model.no_sync()
                    if (is_ddp and acc_i < grad_accum - 1)
                    else nullcontext()
                )
                with sync_ctx:
                    with _amp_context(device, amp_dt):
                        # Call model via __call__ (DDP hooks fire properly) using forward, then fp32 Categorical
                        logits, value_pred, pl_logits = model(mb_obs, mb_mask)
                    if not (
                        torch.isfinite(logits).all()
                        and torch.isfinite(value_pred).all()
                        and torch.isfinite(pl_logits).all()
                    ):
                        step_nonfinite = True
                        # Keep collective sync safe by skipping backward only if not DDP;
                        # for DDP, avoid hanging by still computing a zero-gradient loss on last accum step
                        if is_ddp and acc_i == grad_accum - 1:
                            dummy = sum(p.sum() for p in model.parameters() if p.requires_grad) * 0.0
                            dummy.backward()
                        continue

                    dist_pi = torch.distributions.Categorical(logits=logits.float())
                    new_lp = dist_pi.log_prob(mb_act).float()
                    ent_per_item = dist_pi.entropy().float()
                    entropy = ent_per_item.mean()
                    type_ent_item, target_ent_item = EntityTransformerPolicy.decompose_entropy(logits.float(), mb_mask)
                    type_entropy = type_ent_item.mean()
                    target_entropy = target_ent_item.mean()
                    ent_bonus_term = type_entropy if cfg.entropy_mode == "type_only" else entropy
                    mb_ne_sum, mb_ne_cnt = compute_normalized_entropy(ent_per_item.detach(), mb_mask)
                    tot_norm_ent_sum += mb_ne_sum
                    tot_norm_ent_cnt += mb_ne_cnt
                    ce_s, ce_c = _group_cond_entropy_sums(logits, mb_mask)
                    step_ce_sum += ce_s
                    step_ce_cnt += ce_c

                    log_ratio = new_lp - mb_old_lp
                    ratio = torch.exp(log_ratio)
                    if _epoch == 0 and start == 0:
                        mb_r_err = float(torch.max(torch.abs(ratio - 1.0)).item())
                        if not math.isfinite(mb_r_err):
                            first_mb_ratio_max_err = mb_r_err
                        elif first_mb_ratio_max_err < 0.0:
                            first_mb_ratio_max_err = mb_r_err
                        elif math.isfinite(first_mb_ratio_max_err):
                            first_mb_ratio_max_err = max(first_mb_ratio_max_err, mb_r_err)

                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()

                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
                    pi_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * F.mse_loss(value_pred.float(), mb_ret.float())

                    # Always keep placement_head in autograd graph (prevents DDP unused-parameter hang
                    # even if an entire micro-batch consists of engine-truncated games).
                    pl_per_item = F.cross_entropy(pl_logits.float(), mb_pl, reduction="none")
                    pl_mask_f = mb_has_pl.float()
                    pl_loss = (pl_per_item * pl_mask_f).sum() / pl_mask_f.sum().clamp_min(1.0)
                    if mb_has_pl.any():
                        pl_acc = (pl_logits.float()[mb_has_pl].argmax(dim=-1) == mb_pl[mb_has_pl]).float().mean()
                    else:
                        pl_acc = torch.zeros((), dtype=torch.float32, device=device)

                    if use_kl_anchor and ref_model is not None:
                        with torch.no_grad(), _amp_context(device, amp_dt):
                            ref_logits, _, _ = ref_model(mb_obs, mb_mask)
                        if not torch.isfinite(ref_logits).all():
                            step_nonfinite = True
                            if is_ddp and acc_i == grad_accum - 1:
                                dummy = sum(p.sum() for p in model.parameters() if p.requires_grad) * 0.0
                                dummy.backward()
                            continue
                        ka_tot_i, ka_type_i, ka_tgt_i = EntityTransformerPolicy.masked_kl_divergence(
                            ref_logits.float(), logits.float(), mb_mask
                        )
                        ka_tot = ka_tot_i.mean()
                        ka_type = ka_type_i.mean()
                        ka_tgt = ka_tgt_i.mean()
                        if kl_anchor_first_mb < 0.0:
                            kl_anchor_first_mb = float(ka_tot.detach().item())
                        ka_loss_term = kl_beta * ka_tot
                    else:
                        ka_tot = torch.zeros((), dtype=torch.float32, device=device)
                        ka_type = torch.zeros((), dtype=torch.float32, device=device)
                        ka_tgt = torch.zeros((), dtype=torch.float32, device=device)
                        ka_loss_term = torch.zeros((), dtype=torch.float32, device=device)

                    loss = (
                        pi_loss
                        + cfg.value_coef * v_loss
                        + cfg.aux_coef * pl_loss
                        - cfg.entropy_coef * ent_bonus_term
                        + ka_loss_term
                    ) / float(grad_accum)
                    _maybe_cuda_sync(device, timing_on)
                    t0 = time.perf_counter()
                    loss.backward()
                    _maybe_cuda_sync(device, timing_on)
                    t_backward += time.perf_counter() - t0

                step_kl_sum += float(approx_kl.detach().item())
                step_pi_sum += float(pi_loss.detach().item())
                step_v_sum += float(v_loss.detach().item())
                step_pl_sum += float(pl_loss.detach().item())
                step_pl_acc_sum += float(pl_acc.detach().item())
                step_ent_sum += float(entropy.detach().item())
                step_type_ent_sum += float(type_entropy.detach().item())
                step_target_ent_sum += float(target_entropy.detach().item())
                step_clip_sum += float(clip_frac.detach().item())
                step_ka_total_sum += float(ka_tot.detach().item())
                step_ka_type_sum += float(ka_type.detach().item())
                step_ka_target_sum += float(ka_tgt.detach().item())
                aux_probs = F.softmax(pl_logits.detach().float(), dim=-1)
                expected_aux_r = (aux_probs * reward_table_t).sum(dim=-1)
                v_aux_diff = value_pred.detach().float() - expected_aux_r
                step_v_aux_gap_sum += float(v_aux_diff.mean().item())
                step_v_aux_mae_sum += float(v_aux_diff.abs().mean().item())

            t0 = time.perf_counter()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip).item())
            t_optimizer += time.perf_counter() - t0
            local_bad = step_nonfinite or not all(
                math.isfinite(x)
                for x in (
                    grad_norm,
                    step_pi_sum,
                    step_v_sum,
                    step_pl_sum,
                    step_ent_sum,
                    step_kl_sum,
                    step_ka_total_sum,
                )
            )
            if _is_distributed(world_size):
                t0 = time.perf_counter()
                bad_t = torch.tensor([1 if local_bad else 0], dtype=torch.int64, device=device)
                dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                any_bad = bool(bad_t.item())
                t_ddp_sync += time.perf_counter() - t0
            else:
                any_bad = local_bad

            if any_bad:
                # Preserve existing weights: never apply non-finite gradients!
                optimizer.zero_grad(set_to_none=True)
                nan_detected = True
                break

            # Rank-averaged KL of this minibatch, measured with the pre-step parameters
            step_kl = step_kl_sum / grad_accum
            if _is_distributed(world_size):
                t0 = time.perf_counter()
                kl_t = torch.tensor([step_kl], dtype=torch.float64, device=device)
                dist.all_reduce(kl_t, op=dist.ReduceOp.AVG)
                global_step_kl = float(kl_t.item())
                t_ddp_sync += time.perf_counter() - t0
            else:
                global_step_kl = step_kl

            n_measured += 1
            kl_pre_step_max = max(kl_pre_step_max, global_step_kl)
            tot_pi_loss += step_pi_sum / grad_accum
            tot_v_loss += step_v_sum / grad_accum
            tot_pl_loss += step_pl_sum / grad_accum
            tot_pl_acc += step_pl_acc_sum / grad_accum
            tot_ent += step_ent_sum / grad_accum
            tot_type_ent += step_type_ent_sum / grad_accum
            tot_target_ent += step_target_ent_sum / grad_accum
            tot_clip += step_clip_sum / grad_accum
            tot_kl += global_step_kl
            tot_kl_anchor_total += step_ka_total_sum / grad_accum
            tot_kl_anchor_type += step_ka_type_sum / grad_accum
            tot_kl_anchor_target += step_ka_target_sum / grad_accum
            tot_v_aux_gap += step_v_aux_gap_sum / grad_accum
            tot_v_aux_mae += step_v_aux_mae_sum / grad_accum
            tot_gnorm += grad_norm
            cond_ent_sum += step_ce_sum
            cond_ent_cnt += step_ce_cnt

            # Lockstep KL safety circuit breaker, judged BEFORE optimizer.step(): a minibatch whose
            # pre-step KL already exceeds kl_abort_mult * target_kl is discarded, not applied.
            if cfg.target_kl > 0 and global_step_kl > cfg.kl_abort_mult * cfg.target_kl:
                optimizer.zero_grad(set_to_none=True)
                kl_aborted = True
                break

            # Synchronized pre-step zero-update KL anchor parity gate (before first optimizer.step())
            if (
                opt_steps == 0
                and max_first_mb_kl_anchor is not None
                and use_kl_anchor
            ):
                ka_val = max(0.0, kl_anchor_first_mb)
                if _is_distributed(world_size):
                    t0 = time.perf_counter()
                    ka_t = torch.tensor([ka_val], dtype=torch.float64, device=device)
                    dist.all_reduce(ka_t, op=dist.ReduceOp.MAX)
                    global_ka_first = float(ka_t.item())
                    t_ddp_sync += time.perf_counter() - t0
                else:
                    global_ka_first = ka_val
                if global_ka_first >= float(max_first_mb_kl_anchor):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        f"Zero-update KL anchor parity check failed before first optimizer.step(): "
                        f"max kl_anchor_first_mb={global_ka_first:.3e} >= {float(max_first_mb_kl_anchor):.3e}"
                    )

            _maybe_cuda_sync(device, timing_on)
            t0 = time.perf_counter()
            optimizer.step()
            _maybe_cuda_sync(device, timing_on)
            t_optimizer += time.perf_counter() - t0
            opt_steps += 1

        if stopped_early or kl_aborted or nan_detected:
            break

    # Cross-rank exact aggregation for normalized entropy and per-group conditional entropy
    ne_vec = torch.from_numpy(
        np.concatenate([[tot_norm_ent_sum, float(tot_norm_ent_cnt)], cond_ent_sum, cond_ent_cnt])
    ).to(device=device, dtype=torch.float64)
    if _is_distributed(world_size):
        t0 = time.perf_counter()
        dist.all_reduce(ne_vec, op=dist.ReduceOp.SUM)
        t_ddp_sync += time.perf_counter() - t0
    ne_arr = ne_vec.cpu().numpy()
    g_ne_sum, g_ne_cnt = float(ne_arr[0]), float(ne_arr[1])
    norm_entropy = (g_ne_sum / g_ne_cnt) if g_ne_cnt > 0.0 else 0.0
    g_ce_sum = ne_arr[2 : 2 + _N_GROUPS]
    g_ce_cnt = ne_arr[2 + _N_GROUPS :]
    cond_entropy_by_type = {
        name: (float(g_ce_sum[gi] / g_ce_cnt[gi]) if g_ce_cnt[gi] > 0 else 0.0)
        for gi, name in enumerate(ACTION_GROUP_NAMES)
    }

    # Post-update KL(old || new) recomputed with the final parameters on the whole aligned sample.
    # Skipped on a (lockstep-synced, hence rank-consistent) stop signal so shutdown reaches the save path fast.
    if stopped_early:
        kl_post_update = float("nan")
    else:
        t_pk0 = time.perf_counter()
        kl_post_update = _post_update_kl(
            model,
            adapter,
            features,
            cards,
            masks,
            actions_t,
            old_lp_t,
            aligned_len,
            micro_bs,
            device,
            amp_dt,
            world_size,
            keep_idx=keep_idx,
        )
        t_post_kl = time.perf_counter() - t_pk0

    t_upd_wall = time.perf_counter() - t_upd_start
    t_upd_other = max(
        0.0,
        t_upd_wall - t_backward - t_optimizer - t_ddp_sync - t_align_copy - t_norm_sync - t_post_kl,
    )

    denom = max(1, n_measured)
    no_measure = nan_detected and n_measured == 0
    local = {
        "policy_loss": float("nan") if no_measure else (tot_pi_loss / denom),
        "value_loss": float("nan") if no_measure else (tot_v_loss / denom),
        "placement_loss": float("nan") if no_measure else (tot_pl_loss / denom),
        "placement_acc": tot_pl_acc / denom,
        "entropy": tot_ent / denom,
        "type_entropy": tot_type_ent / denom,
        "target_entropy": tot_target_ent / denom,
        "clip_frac": tot_clip / denom,
        "kl_anchor_total": tot_kl_anchor_total / denom,
        "kl_anchor_type": tot_kl_anchor_type / denom,
        "kl_anchor_target": tot_kl_anchor_target / denom,
        "v_vs_aux_reward_gap": float("nan") if no_measure else (tot_v_aux_gap / denom),
        "v_vs_aux_reward_mae": float("nan") if no_measure else (tot_v_aux_mae / denom),
        "t_backward": t_backward,
        "t_optimizer": t_optimizer,
        "t_ddp_sync": t_ddp_sync,
        "t_align_copy": t_align_copy,
        "t_norm_sync": t_norm_sync,
        "t_post_kl": t_post_kl,
        "t_upd_other": t_upd_other,
        "local_len": float(local_len),
        "trimmed": 1.0 if keep_idx is not None else 0.0,
    }
    gather_keys = (*UPDATE_AVG_KEYS, *UPDATE_TIMING_KEYS, *UPDATE_DIAG_KEYS)
    rows = _gather_per_rank([local[k] for k in gather_keys], device, world_size)
    per_rank = {str(r): {k: float(v) for k, v in zip(gather_keys, row)} for r, row in enumerate(rows)}
    rank_avg = {k: float(np.mean([row[i] for row in rows])) for i, k in enumerate(UPDATE_AVG_KEYS)}

    return {
        "aligned_samples_per_rank": float(aligned_len),
        "opt_steps": float(opt_steps),
        **rank_avg,
        "explained_variance": explained_var,
        "norm_entropy": norm_entropy,
        "norm_entropy_samples": g_ne_cnt,
        "approx_kl": tot_kl / denom,
        "kl_pre_step_max": kl_pre_step_max,
        "kl_post_update": kl_post_update,
        "kl_anchor_beta": kl_beta,
        "kl_anchor_first_mb": max(0.0, kl_anchor_first_mb),
        "grad_norm": float("nan") if no_measure else (tot_gnorm / denom),
        "first_mb_ratio_max_err": max(0.0, first_mb_ratio_max_err),
        "global_adv_norm_mean": g_adv_mean,
        "global_adv_norm_std": g_adv_std,
        "adv_by_type": adv_by_type,
        "cond_entropy_by_type": cond_entropy_by_type,
        # Timing: this rank's own seconds at top level (rank 0 in metrics.jsonl); every rank in per_rank
        "t_backward": t_backward,
        "t_optimizer": t_optimizer,
        "t_ddp_sync": t_ddp_sync,
        "t_align_copy": t_align_copy,
        "t_norm_sync": t_norm_sync,
        "t_post_kl": t_post_kl,
        "t_upd_other": t_upd_other,
        "per_rank": per_rank,
        "stopped_early": 1.0 if stopped_early else 0.0,
        "kl_aborted": 1.0 if kl_aborted else 0.0,
        "nan_detected": 1.0 if nan_detected else 0.0,
    }


@torch.no_grad()
def _post_update_kl(
    model: torch.nn.Module,
    adapter: ObsAdapter,
    features: np.ndarray,
    cards: np.ndarray,
    masks: np.ndarray,
    actions_t: torch.Tensor,
    old_lp_t: torch.Tensor,
    aligned_len: int,
    micro_bs: int,
    device: torch.device,
    amp_dt: torch.dtype | None,
    world_size: int,
    keep_idx: np.ndarray | None = None,
) -> float:
    """Rank-weighted mean of k3 KL estimator E[(r-1) - log r] under the updated policy (eval mode)."""
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    raw.eval()
    kl_sum = 0.0
    n = 0
    try:
        step = max(1, int(micro_bs))
        for start in range(0, int(aligned_len), step):
            logical_idx = np.arange(start, min(int(aligned_len), start + step))
            obs_idx = keep_idx[logical_idx] if keep_idx is not None else logical_idx
            obs = adapter.encode_batch(features[obs_idx], cards[obs_idx], device=device)
            m = torch.from_numpy(masks[obs_idx]).to(device, non_blocking=True)
            with _amp_context(device, amp_dt):
                logits, _, _ = raw(obs, m)
            idx_t = torch.from_numpy(logical_idx).to(device)
            # log_softmax instead of Categorical: non-finite logits (NaN-guarded update) must yield a NaN
            # metric (sanitized to null in metrics.jsonl), never a distribution-validation crash.
            new_lp = F.log_softmax(logits.float(), dim=-1).gather(1, actions_t[idx_t].long().unsqueeze(1)).squeeze(1)
            log_ratio = new_lp - old_lp_t[idx_t]
            kl_sum += float(((torch.exp(log_ratio) - 1.0) - log_ratio).double().sum().item())
            n += len(logical_idx)
    finally:
        if was_training:
            raw.train()
    vec = torch.tensor([kl_sum, float(n)], dtype=torch.float64, device=device)
    if _is_distributed(world_size):
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot_n = float(vec[1].item())
    return float(vec[0].item() / tot_n) if tot_n > 0 else 0.0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_periodic_eval_rank0(
    base_model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    train_cfg: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run deterministic joint & hierarchical 1v7 bot eval plus optional 30-task TavernBench on rank 0."""
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        bot_res = evaluate_vs_bots(
            model=base_model,
            adapter=adapter,
            n_games=max(1, int(train_cfg.eval_bot_games)),
            seed=10_000,
            threads=max(1, int(train_cfg.threads_per_rank)),
            device=device,
            deterministic=True,
            greedy_mode="joint",
            max_wave_steps=train_cfg.rollout_max_wave_steps,
            max_consecutive_rejected=train_cfg.rollout_max_consecutive_rejected,
            env_preset=train_cfg.env_preset,
        )
        out["eval_avg_placement"] = float(bot_res["avg_placement"])
        out["eval_top1_rate"] = float(bot_res["top1_rate"])
        out["eval_top4_rate"] = float(bot_res["top4_rate"])
        out["eval_truncated_rate"] = float(bot_res["truncated_game_rate"])
        out["eval_forced_end_turns"] = float(bot_res.get("forced_end_turns", 0.0))
        out["eval_fuse_triggered"] = float(bot_res.get("fuse_triggered", 0.0))

        if getattr(base_model.cfg, "factored", False):
            hier_res = evaluate_vs_bots(
                model=base_model,
                adapter=adapter,
                n_games=max(1, int(train_cfg.eval_bot_games)),
                seed=10_000,
                threads=max(1, int(train_cfg.threads_per_rank)),
                device=device,
                deterministic=True,
                greedy_mode="hierarchical",
                max_wave_steps=train_cfg.rollout_max_wave_steps,
                max_consecutive_rejected=train_cfg.rollout_max_consecutive_rejected,
                env_preset=train_cfg.env_preset,
            )
            out["eval_hier_avg_placement"] = float(hier_res["avg_placement"])
            out["eval_hier_top1_rate"] = float(hier_res["top1_rate"])
            out["eval_hier_top4_rate"] = float(hier_res["top4_rate"])
            out["eval_hier_forced_end_turns"] = float(hier_res.get("forced_end_turns", 0.0))
    except Exception as exc:
        print(f"[eval] evaluate_vs_bots failed (non-fatal): {exc}", flush=True)

    bench_root_str = (train_cfg.eval_bench_root or os.environ.get("AUTOTAVERN_BENCH_ROOT", "")).strip()
    if bench_root_str:
        bench_root = Path(bench_root_str)
        if (bench_root / "data" / "eval" / "labels.jsonl").exists():
            try:
                tb_res = evaluate_tavernbench(
                    model=base_model,
                    adapter=adapter,
                    bench_root=bench_root,
                    split="eval",
                    device=device,
                    max_per_scenario=max(1, int(train_cfg.eval_bench_max_per_scenario)),
                    combat_rollouts=max(16, int(train_cfg.eval_combat_rollouts)),
                )
                out["tb_decision_acc"] = float(tb_res["decision_accuracy"])
                out["tb_full_acc"] = float(tb_res["full_play_accuracy"])
                out["tb_combat_acc"] = float(tb_res["combat_accuracy"])
            except Exception as exc:
                print(f"[eval] evaluate_tavernbench failed (non-fatal): {exc}", flush=True)

    out["eval_s"] = round(time.perf_counter() - t0, 2)
    return out


def _scheduled_lr(it: int, cfg: TrainConfig) -> float:
    """Linear LR warmup followed by constant LR or optional cosine decay from `lr_decay_start_iter` to `total_iterations`."""
    warmup_iters = int(cfg.lr_warmup_iters)
    if warmup_iters < 0:
        raise ValueError(f"lr_warmup_iters must be >= 0, got {warmup_iters}")
    target_lr = float(cfg.lr)
    if not math.isfinite(target_lr) or target_lr < 0.0:
        raise ValueError(f"lr must be finite and >= 0, got {cfg.lr}")
    if cfg.lr_warmup_start is not None:
        ws = float(cfg.lr_warmup_start)
        if not math.isfinite(ws) or ws < 0.0:
            raise ValueError(f"lr_warmup_start must be finite and >= 0, got {cfg.lr_warmup_start}")
    if cfg.lr_min is not None:
        lmin = float(cfg.lr_min)
        if not math.isfinite(lmin) or lmin < 0.0 or lmin > target_lr:
            raise ValueError(f"lr_min must be finite and in [0, lr], got {cfg.lr_min} (lr={target_lr})")
    decay_start: int | None = None
    if cfg.lr_decay_start_iter is not None:
        if isinstance(cfg.lr_decay_start_iter, bool) or not isinstance(cfg.lr_decay_start_iter, int):
            raise ValueError(f"lr_decay_start_iter must be an int or None, got {cfg.lr_decay_start_iter!r}")
        decay_start = int(cfg.lr_decay_start_iter)
        if decay_start < 1:
            raise ValueError(f"lr_decay_start_iter must be >= 1, got {decay_start}")
        if warmup_iters > 0 and decay_start < warmup_iters:
            raise ValueError(
                f"lr_decay_start_iter ({decay_start}) must be >= lr_warmup_iters ({warmup_iters})"
            )
        if decay_start >= int(cfg.total_iterations):
            raise ValueError(
                f"lr_decay_start_iter ({decay_start}) must be < total_iterations ({int(cfg.total_iterations)})"
            )

    cur_it = int(it)
    if warmup_iters > 0 and cur_it <= warmup_iters:
        if warmup_iters == 1:
            return target_lr
        start_lr = float(cfg.lr_warmup_start) if cfg.lr_warmup_start is not None else float(0.2 * target_lr)
        frac = max(0.0, min(1.0, (cur_it - 1) / float(warmup_iters - 1)))
        return float(start_lr + frac * (target_lr - start_lr))

    if decay_start is None or cur_it <= decay_start:
        return target_lr

    min_lr = float(cfg.lr_min) if cfg.lr_min is not None else 0.0
    decay_end = int(cfg.total_iterations)
    if decay_end <= decay_start or cur_it >= decay_end:
        return min_lr
    progress = float(cur_it - decay_start) / float(decay_end - decay_start)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr + (target_lr - min_lr) * cosine)


_INIT_FROM_COMPAT_KEYS: tuple[str, ...] = (
    "d_model",
    "n_layers",
    "n_heads",
    "d_ff",
    "factored",
    "text_emb_dim",
)


def _load_init_from_weights(
    init_from_path: Path,
    base_model: EntityTransformerPolicy,
    model_cfg: ModelConfig,
    device: torch.device,
) -> dict[str, str]:
    """Load policy weights + buffers only (never optimizer/iter), preserving zero->nonzero text_emb safety."""
    path = Path(init_from_path)
    if not path.is_file():
        raise FileNotFoundError(f"init_from checkpoint not found: {path}")
    sha = _sha256_file(path)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), dict):
        raise ValueError(f"init_from checkpoint {path.name} missing valid 'model' state_dict")

    ckpt_mcfg = ckpt.get("model_cfg")
    if isinstance(ckpt_mcfg, dict):
        mismatches = []
        for k in _INIT_FROM_COMPAT_KEYS:
            if k in ckpt_mcfg and ckpt_mcfg[k] != getattr(model_cfg, k):
                mismatches.append(f"{k}: ckpt={ckpt_mcfg[k]!r} != target={getattr(model_cfg, k)!r}")
        if mismatches:
            raise ValueError(
                f"Incompatible model_cfg in init_from {path.name}: " + ", ".join(mismatches)
            )

    # Stage 1 -> Stage 2 text_emb transition guard (AGENTS.md §3):
    # If target run loaded a non-zero card text table while the source checkpoint trained with all-zero
    # text_emb, preserve the target text_emb table and zero-init text_proj.weight for exact step-0 parity.
    target_text_emb = base_model.card_enc.text_emb.detach().clone()
    target_has_text = bool(torch.any(target_text_emb != 0.0).item())
    src_text_emb = ckpt["model"].get("card_enc.text_emb")
    src_is_zero = src_text_emb is not None and not bool(torch.any(src_text_emb != 0.0).item())

    base_model.load_state_dict(ckpt["model"])
    if target_has_text and src_is_zero:
        with torch.no_grad():
            base_model.card_enc.text_emb.copy_(target_text_emb)
            torch.nn.init.zeros_(base_model.card_enc.text_proj.weight)

    return {"init_from_name": path.name, "init_from_sha256": sha}


_KL_ANCHOR_KEYS: frozenset[str] = frozenset({"coef", "hold_iters", "end_iters", "ref_ckpt"})


def _validate_kl_anchor(kl_anchor: dict | None) -> dict[str, Any] | None:
    if kl_anchor is None:
        return None
    if not isinstance(kl_anchor, dict):
        raise TypeError(f"kl_anchor must be a dict or None, got {type(kl_anchor).__name__}")
    unknown = sorted(set(kl_anchor) - _KL_ANCHOR_KEYS)
    if unknown:
        raise ValueError(f"Unknown kl_anchor keys: {unknown}")
    coef = float(kl_anchor.get("coef", 0.03))
    hold_iters = int(kl_anchor.get("hold_iters", 25))
    end_iters = int(kl_anchor.get("end_iters", 100))
    ref_ckpt = kl_anchor.get("ref_ckpt")
    if coef < 0.0:
        raise ValueError(f"kl_anchor.coef must be >= 0, got {coef}")
    if hold_iters < 0:
        raise ValueError(f"kl_anchor.hold_iters must be >= 0, got {hold_iters}")
    if end_iters < hold_iters:
        raise ValueError(f"kl_anchor.end_iters ({end_iters}) must be >= hold_iters ({hold_iters})")
    return {
        "coef": coef,
        "hold_iters": hold_iters,
        "end_iters": end_iters,
        "ref_ckpt": str(ref_ckpt) if ref_ckpt is not None else None,
    }


def _kl_anchor_coef(it: int, kl_anchor: dict | None) -> float:
    """Hold `coef` for `it <= hold_iters`, linearly decay to 0.0 at `end_iters`, then stay 0.0."""
    cfg = _validate_kl_anchor(kl_anchor)
    if cfg is None or cfg["coef"] <= 0.0:
        return 0.0
    cur_it = int(it)
    hold = int(cfg["hold_iters"])
    end = int(cfg["end_iters"])
    if cur_it <= hold:
        return float(cfg["coef"])
    if cur_it >= end or end <= hold:
        return 0.0
    frac = float(end - cur_it) / float(end - hold)
    return float(cfg["coef"] * frac)


_OPPONENT_MIX_KEYS: frozenset[str] = frozenset(
    {
        "learners",
        "snapshots",
        "bots",
        "library",
        "register_every_iters",
        "max_active",
        "window_tables",
        "prior_tables",
        "prior_win_rate",
        "pfsp_weight",
        "uniform_weight",
        "latest_weight",
        "max_copies_per_table",
        "blocked_sha256",
        "wave_max_snapshots",
        "snapshot_precision",
        "library_path",
        "curves_path",
        "library_initial_rung",
        "library_min_rung",
        "library_max_rung",
        "library_step_size",
        "library_window_tables",
        "library_consecutive_windows",
        "library_target_low",
        "library_target_high",
        "library_sigma",
        "library_k_nearest",
        "library_copy_stats",
        "library_reset_host_stats",
        "library_max_stall_steps",
        "library_rung_mix",
    }
)


def _require_int_not_bool(name: str, val: Any, *, min_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be an int >= {min_val}, got {val!r}")
    return int(val)


def _require_finite_float(name: str, val: Any, *, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {f}")
    return f


_PURE_BOT_LIBRARY_SOURCES: frozenset[str] = frozenset({"engine_bots", "engine_bot"})


def _is_valid_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _validate_training_library_meta(
    lib_path: Path,
    lib_meta: Any,
    blocked_sha256: list[str] | tuple[str, ...],
    *,
    entries: list[Any] | tuple[Any, ...] | None = None,
) -> None:
    """Enforce Stage 2C leak guard: training library MUST have split='train' and complete non-HELD_OUT provenance."""
    if not isinstance(lib_meta, dict) or str(lib_meta.get("split", "")).strip().lower() != "train":
        got_split = lib_meta.get("split") if isinstance(lib_meta, dict) else None
        raise ValueError(
            f"Stage 2C training library must have meta split='train' (never 'exam'), "
            f"got split={got_split!r} ({lib_path.name})"
        )
    held_names_lower = {n.lower() for n in HELD_OUT}
    blocked_shas = {s.lower() for s in HELD_OUT_SHA256} | {
        str(s).strip().lower() for s in blocked_sha256 if str(s).strip()
    }
    name_l = lib_path.name.lower()
    if any(h in name_l for h in held_names_lower):
        raise ValueError(f"Training library filename matches held-out examiner: {lib_path.name}")

    source = str(lib_meta.get("source", "")).strip().lower()
    src_ckpts = lib_meta.get("source_ckpts")
    src_shas = lib_meta.get("source_ckpt_sha256")
    is_pure_bot = source in _PURE_BOT_LIBRARY_SOURCES

    if is_pure_bot and entries is not None:
        non_bot_kinds = sorted(
            {
                str(e.get("source_kind"))
                for e in entries
                if isinstance(e, dict)
                and e.get("source_kind") is not None
                and str(e.get("source_kind")).strip().lower() not in _PURE_BOT_LIBRARY_SOURCES
            }
        )
        if non_bot_kinds:
            raise ValueError(
                f"Training library claims pure-bot source={lib_meta.get('source')!r} but contains "
                f"non-bot entries with source_kind={non_bot_kinds!r} ({lib_path.name})"
            )

    if src_ckpts is not None and not isinstance(src_ckpts, list):
        raise ValueError(f"Training library 'source_ckpts' must be a list ({lib_path.name})")

    has_listed_ckpts = isinstance(src_ckpts, list) and len(src_ckpts) > 0
    if (not is_pure_bot) or has_listed_ckpts:
        if not has_listed_ckpts:
            raise ValueError(
                f"Training library with source={lib_meta.get('source')!r} must declare non-empty "
                f"'source_ckpts' for HELD_OUT verification ({lib_path.name})"
            )
        if not isinstance(src_shas, dict) or not src_shas:
            raise ValueError(
                f"Training library listing source_ckpts must declare non-empty 'source_ckpt_sha256' "
                f"mapping every checkpoint name to a 64-hex sha256 ({lib_path.name})"
            )
        missing = [str(c) for c in src_ckpts if str(c) not in src_shas]
        if missing:
            raise ValueError(
                f"Training library missing sha256 entries for source_ckpts {missing!r} ({lib_path.name})"
            )

    if src_ckpts is not None:
        for item in src_ckpts:
            s = str(item).lower()
            if Path(s).stem in held_names_lower or any(h in s for h in held_names_lower):
                raise ValueError(f"Training library contains held-out source checkpoint: {item!r}")

    if src_shas is not None:
        if isinstance(src_shas, dict):
            for k, v in src_shas.items():
                kl = str(k).lower()
                if Path(kl).stem in held_names_lower or any(h in kl for h in held_names_lower):
                    raise ValueError(f"Training library contains held-out source checkpoint: {k!r}")
                if not _is_valid_sha256_hex(v):
                    raise ValueError(f"Training library has invalid sha256 for {k!r}: {v!r}")
                if str(v).strip().lower() in blocked_shas:
                    raise ValueError(f"Training library contains blocked/held-out sha256: {str(v)[:12]}")
        elif isinstance(src_shas, list):
            if (not is_pure_bot) or has_listed_ckpts:
                raise ValueError(
                    f"Training library 'source_ckpt_sha256' must be a dict mapping name->sha256 ({lib_path.name})"
                )
            for v in src_shas:
                if not _is_valid_sha256_hex(v):
                    raise ValueError(f"Training library has invalid sha256 entry: {v!r}")
                if str(v).strip().lower() in blocked_shas:
                    raise ValueError(f"Training library contains blocked/held-out sha256: {str(v)[:12]}")
        else:
            raise ValueError(f"Training library 'source_ckpt_sha256' must be a dict ({lib_path.name})")


def _validate_opponent_mix(opponent_mix: dict | None) -> dict[str, Any] | None:
    if opponent_mix is None:
        return None
    if not isinstance(opponent_mix, dict):
        raise TypeError(f"opponent_mix must be a dict or None, got {type(opponent_mix).__name__}")
    unknown = sorted(set(opponent_mix) - _OPPONENT_MIX_KEYS)
    if unknown:
        raise ValueError(f"Unknown opponent_mix keys: {unknown}")
    learners = _require_int_not_bool("opponent_mix.learners", opponent_mix.get("learners", 2), min_val=1)
    snapshots = _require_int_not_bool("opponent_mix.snapshots", opponent_mix.get("snapshots", 4), min_val=0)
    bots = _require_int_not_bool("opponent_mix.bots", opponent_mix.get("bots", 2), min_val=0)
    library = _require_int_not_bool("opponent_mix.library", opponent_mix.get("library", 0), min_val=0)
    if learners + snapshots + bots + library != 8:
        raise ValueError(
            f"opponent_mix seats must sum to 8, got learners={learners}, snapshots={snapshots}, bots={bots}, library={library}"
        )
    register_every = _require_int_not_bool(
        "opponent_mix.register_every_iters", opponent_mix.get("register_every_iters", 50), min_val=0
    )
    max_copies = _require_int_not_bool(
        "opponent_mix.max_copies_per_table", opponent_mix.get("max_copies_per_table", 2), min_val=1
    )
    wave_max_snapshots = _require_int_not_bool(
        "opponent_mix.wave_max_snapshots", opponent_mix.get("wave_max_snapshots", 0), min_val=0
    )
    if wave_max_snapshots > 0 and snapshots > 0:
        min_needed = math.ceil(snapshots / max_copies)
        if wave_max_snapshots < min_needed:
            raise ValueError(
                f"opponent_mix.wave_max_snapshots ({wave_max_snapshots}) must be >= "
                f"ceil(snapshots / max_copies_per_table) = {min_needed}"
            )
    snapshot_precision = str(opponent_mix.get("snapshot_precision", "match")).strip().lower()
    if snapshot_precision not in OpponentSeatMixer.VALID_SNAPSHOT_PRECISIONS:
        raise ValueError(
            f"opponent_mix.snapshot_precision must be one of {OpponentSeatMixer.VALID_SNAPSHOT_PRECISIONS}, "
            f"got {snapshot_precision!r}"
        )

    lib_path_raw = opponent_mix.get("library_path")
    curves_path_raw = opponent_mix.get("curves_path")
    if lib_path_raw is not None and not isinstance(lib_path_raw, str):
        raise ValueError(f"opponent_mix.library_path must be a string or None, got {type(lib_path_raw).__name__}")
    if curves_path_raw is not None and not isinstance(curves_path_raw, str):
        raise ValueError(f"opponent_mix.curves_path must be a string or None, got {type(curves_path_raw).__name__}")

    lib_min_rung = _require_finite_float(
        "opponent_mix.library_min_rung", opponent_mix.get("library_min_rung", 1.0), min_val=1.0, max_val=4.0
    )
    lib_max_rung = _require_finite_float(
        "opponent_mix.library_max_rung", opponent_mix.get("library_max_rung", 4.0), min_val=lib_min_rung, max_val=4.0
    )
    lib_initial_rung = _require_finite_float(
        "opponent_mix.library_initial_rung",
        opponent_mix.get("library_initial_rung", 2.0),
        min_val=lib_min_rung,
        max_val=lib_max_rung,
    )
    lib_step_size = _require_finite_float(
        "opponent_mix.library_step_size", opponent_mix.get("library_step_size", 0.25), min_val=1e-6, max_val=3.0
    )
    lib_window_tables = _require_int_not_bool(
        "opponent_mix.library_window_tables", opponent_mix.get("library_window_tables", 256), min_val=1
    )
    lib_consecutive_windows = _require_int_not_bool(
        "opponent_mix.library_consecutive_windows",
        opponent_mix.get("library_consecutive_windows", 2),
        min_val=1,
    )
    lib_target_low = _require_finite_float(
        "opponent_mix.library_target_low", opponent_mix.get("library_target_low", 3.5), min_val=1.0, max_val=8.0
    )
    lib_target_high = _require_finite_float(
        "opponent_mix.library_target_high", opponent_mix.get("library_target_high", 5.0), min_val=1.0, max_val=8.0
    )
    if lib_target_high <= lib_target_low:
        raise ValueError(
            f"opponent_mix.library_target_high ({lib_target_high}) must be > library_target_low ({lib_target_low})"
        )
    lib_sigma = _require_finite_float(
        "opponent_mix.library_sigma", opponent_mix.get("library_sigma", 0.25), min_val=0.0
    )
    lib_k_nearest = _require_int_not_bool(
        "opponent_mix.library_k_nearest", opponent_mix.get("library_k_nearest", 32), min_val=1
    )
    lib_copy_stats = bool(opponent_mix.get("library_copy_stats", True))
    lib_reset_host_stats = bool(opponent_mix.get("library_reset_host_stats", True))
    lib_max_stall_steps = _require_int_not_bool(
        "opponent_mix.library_max_stall_steps", opponent_mix.get("library_max_stall_steps", 200), min_val=0
    )
    lib_rung_mix_raw = opponent_mix.get("library_rung_mix")
    lib_rung_mix: list[tuple[float, float]] | None = None
    if lib_rung_mix_raw is not None:
        if library <= 0:
            raise ValueError("opponent_mix.library_rung_mix requires opponent_mix.library > 0")
        lib_rung_mix = normalize_rung_mix(lib_rung_mix_raw)

    return {
        "learners": learners,
        "snapshots": snapshots,
        "bots": bots,
        "library": library,
        "register_every_iters": register_every,
        "max_active": int(opponent_mix.get("max_active", 12)),
        "window_tables": int(opponent_mix.get("window_tables", 256)),
        "prior_tables": float(opponent_mix.get("prior_tables", 16.0)),
        "prior_win_rate": float(opponent_mix.get("prior_win_rate", 0.5)),
        "pfsp_weight": float(opponent_mix.get("pfsp_weight", 0.60)),
        "uniform_weight": float(opponent_mix.get("uniform_weight", 0.25)),
        "latest_weight": float(opponent_mix.get("latest_weight", 0.15)),
        "max_copies_per_table": max_copies,
        "blocked_sha256": list(opponent_mix.get("blocked_sha256", ())),
        "wave_max_snapshots": wave_max_snapshots,
        "snapshot_precision": snapshot_precision,
        "library_path": lib_path_raw,
        "curves_path": curves_path_raw,
        "library_initial_rung": lib_initial_rung,
        "library_min_rung": lib_min_rung,
        "library_max_rung": lib_max_rung,
        "library_step_size": lib_step_size,
        "library_window_tables": lib_window_tables,
        "library_consecutive_windows": lib_consecutive_windows,
        "library_target_low": lib_target_low,
        "library_target_high": lib_target_high,
        "library_sigma": lib_sigma,
        "library_k_nearest": lib_k_nearest,
        "library_copy_stats": lib_copy_stats,
        "library_reset_host_stats": lib_reset_host_stats,
        "library_max_stall_steps": lib_max_stall_steps,
        "library_rung_mix": lib_rung_mix,
    }


_RUST_LIBRARY_KEYS: frozenset[str] = frozenset(
    {
        "library_path",
        "curves_path",
        "snapshot_library_path",
        "seats",
        "rung_mix",
        "max_rung",
        "sigma",
        "pool_size_per_round",
        "k_nearest",
        "late",
        "extras",
        "blocked_sha256",
        "fail_on_dropped",
    }
)


def _validate_rust_library(
    rust_library: dict | None,
    *,
    controlled: tuple[int, ...],
) -> dict[str, Any] | None:
    """Validate Stage 3 `TrainConfig.rust_library` config (training rung capped at `<= 3.5` by default)."""
    if rust_library is None:
        return None
    if not isinstance(rust_library, dict):
        raise TypeError(f"rust_library must be a dict or None, got {type(rust_library).__name__}")
    unknown = sorted(set(rust_library) - _RUST_LIBRARY_KEYS)
    if unknown:
        raise ValueError(f"Unknown rust_library keys: {unknown}")

    lib_path_raw = rust_library.get("library_path")
    curves_path_raw = rust_library.get("curves_path")
    snap_path_raw = rust_library.get("snapshot_library_path")
    if lib_path_raw is not None and not isinstance(lib_path_raw, str):
        raise ValueError(f"rust_library.library_path must be a string or None, got {type(lib_path_raw).__name__}")
    if curves_path_raw is not None and not isinstance(curves_path_raw, str):
        raise ValueError(f"rust_library.curves_path must be a string or None, got {type(curves_path_raw).__name__}")
    if snap_path_raw is not None and not isinstance(snap_path_raw, str):
        raise ValueError(
            f"rust_library.snapshot_library_path must be a string or None, got {type(snap_path_raw).__name__}"
        )

    ctrl_set = set(int(c) for c in controlled)
    raw_seats = rust_library.get("seats")
    if raw_seats is None:
        seats = [s for s in range(8) if s not in ctrl_set]
    else:
        if not isinstance(raw_seats, (list, tuple)) or not raw_seats:
            raise ValueError("rust_library.seats must be a non-empty list of seat ints in 0..7")
        seats = [_require_int_not_bool("rust_library.seats[]", s, min_val=0) for s in raw_seats]
        if any(s >= 8 for s in seats) or len(set(seats)) != len(seats):
            raise ValueError(f"rust_library.seats must be unique ints in 0..7, got {seats}")
        if set(seats) & ctrl_set:
            raise ValueError(f"rust_library.seats {seats} overlaps controlled seats {sorted(ctrl_set)}")

    max_rung = _require_finite_float(
        "rust_library.max_rung",
        rust_library.get("max_rung", DEFAULT_STAGE3_MAX_TRAIN_RUNG),
        min_val=1.0,
        max_val=MAX_STAGE3_TRAIN_RUNG,
    )
    rung_mix_raw = rust_library.get("rung_mix")
    if rung_mix_raw is None:
        rung_mix_raw = [{"rung": 2.0, "weight": 1.0}]
    rung_mix = normalize_rust_rung_mix(rung_mix_raw, max_rung=max_rung)

    sigma = _require_finite_float("rust_library.sigma", rust_library.get("sigma", 0.25), min_val=0.0)
    pool_size = _require_int_not_bool(
        "rust_library.pool_size_per_round", rust_library.get("pool_size_per_round", 256), min_val=1
    )
    k_nearest = _require_int_not_bool("rust_library.k_nearest", rust_library.get("k_nearest", 8), min_val=1)
    late = _require_int_not_bool("rust_library.late", rust_library.get("late", 20), min_val=1)
    for item in rung_mix:
        if item.get("kind") == "piecewise" and int(item["ramp_end_turn"]) > late:
            raise ValueError(
                f"rust_library.rung_mix piecewise ramp_end_turn={int(item['ramp_end_turn'])} "
                f"exceeds rust_library.late={late}"
            )
        if item.get("kind") == "multiplier_knots":
            max_kt = max(int(t) for t, _ in item["knots"])
            if max_kt > late:
                raise ValueError(
                    f"rust_library.rung_mix multiplier_knots max turn={max_kt} exceeds rust_library.late={late}"
                )
    extras = bool(rust_library.get("extras", True))
    fail_on_dropped = bool(rust_library.get("fail_on_dropped", True))
    raw_blocked = rust_library.get("blocked_sha256")
    if raw_blocked is None:
        blocked_shas: list[str] = []
    elif isinstance(raw_blocked, (list, tuple)) and all(isinstance(x, str) for x in raw_blocked):
        blocked_shas = [x.strip().lower() for x in raw_blocked if x.strip()]
    else:
        raise ValueError("rust_library.blocked_sha256 must be a list of SHA-256 hex strings")

    return {
        "library_path": lib_path_raw,
        "curves_path": curves_path_raw,
        "snapshot_library_path": snap_path_raw,
        "seats": seats,
        "rung_mix": rung_mix,
        "max_rung": max_rung,
        "sigma": sigma,
        "pool_size_per_round": pool_size,
        "k_nearest": k_nearest,
        "late": late,
        "extras": extras,
        "fail_on_dropped": fail_on_dropped,
        "blocked_sha256": blocked_shas,
    }


def _save_pool_snapshot_atomic(
    pool_dir: Path,
    filename: str,
    model_state: dict[str, Any],
    model_cfg: dict[str, Any],
    meta: dict[str, Any],
    ckpt_mgr: CheckpointManager,
) -> Path:
    """Atomically write a policy-only PFSP pool snapshot inside `checkpoints/pool/`."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    state = {"model": model_state, "model_cfg": dict(model_cfg), "meta": dict(meta)}
    model_bytes = sum(int(t.numel() * t.element_size()) for t in model_state.values())
    ckpt_mgr.check_disk_quota(estimated_bytes=model_bytes)
    target = pool_dir / filename
    tmp = pool_dir / f".{filename}.{os.getpid()}.tmp"
    try:
        torch.save(state, tmp)
        ckpt_mgr.check_disk_quota()
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def _reconstruct_rank0_error(err_type: str, err_msg: str) -> Exception:
    exc_map: dict[str, type[Exception]] = {
        "ValueError": ValueError,
        "FileNotFoundError": FileNotFoundError,
        "DiskGuardError": DiskGuardError,
        "OSError": OSError,
        "PermissionError": PermissionError,
        "TypeError": TypeError,
    }
    cls = exc_map.get(err_type, RuntimeError)
    return cls(err_msg)


def _pool_refs_sidecar_path(ckpt_path: Path) -> Path:
    return ckpt_path.with_suffix(".pool_refs.json")


def _write_pool_refs_sidecar(ckpt_path: Path, opponent_pool: OpponentPool | None) -> None:
    if opponent_pool is None:
        return
    refs = sorted({str(e["ckpt_path"]) for e in opponent_pool.state_dict().get("entries", ())})
    sidecar = _pool_refs_sidecar_path(ckpt_path)
    tmp = sidecar.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps({"pool_refs": refs}, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, sidecar)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _gc_unreferenced_pool_snapshots(
    pool_dir: Path,
    opponent_pool: OpponentPool | None,
    ckpt_mgr: CheckpointManager,
) -> None:
    """Delete evicted `pool_dir/snap_step_*.pt` files only when unreferenced by current pool AND all retained full checkpoints."""
    if opponent_pool is None or not pool_dir.exists():
        return
    retained_ckpts = sorted(ckpt_mgr.ckpt_dir.glob("ckpt_step_*.pt"))
    retained_stems = {p.stem for p in retained_ckpts}
    # Clean up sidecars whose full checkpoint was already pruned
    for sc in ckpt_mgr.ckpt_dir.glob("ckpt_step_*.pool_refs.json"):
        base_stem = sc.name[: -len(".pool_refs.json")]
        if base_stem not in retained_stems:
            sc.unlink(missing_ok=True)

    referenced_names: set[str] = {
        Path(str(e["ckpt_path"])).name for e in opponent_pool.state_dict().get("entries", ())
    }
    referenced_names.add("snap_init.pt")  # anchor snapshot is always preserved

    for ckpt_p in retained_ckpts:
        sidecar = _pool_refs_sidecar_path(ckpt_p)
        if not sidecar.is_file():
            # Conservative: if any retained full checkpoint lacks a sidecar, do not unlink any pool snapshot
            return
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            for ref in data.get("pool_refs", ()):
                referenced_names.add(Path(str(ref)).name)
        except (OSError, json.JSONDecodeError):
            return

    for snap_file in pool_dir.glob("snap_step_*.pt"):
        if snap_file.name not in referenced_names:
            snap_file.unlink(missing_ok=True)


def _write_run_manifest(
    run_dir: Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    base_model: EntityTransformerPolicy,
    world_size: int,
    start_iter: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Write the allowlisted provenance manifest at every launch (a resume gets its own file)."""
    run_dir = Path(run_dir)
    target = run_dir / "run_manifest.json"
    if target.exists():
        target = run_dir / f"run_manifest_resume_iter{int(start_iter):06d}.json"
    try:
        manifest = build_manifest(
            kind="train",
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            model=base_model,
            seedset=None,
            n_gpus=world_size,
            extra=extra,
        )
        write_manifest(target, manifest)
    except Exception as exc:  # provenance must never kill a training run
        print(f"[ppo_train] run manifest write failed (non-fatal): {exc}", flush=True)


_FILTER_HIT_FAMILIES: tuple[str, ...] = ("freeze", "cancel", "move_cap", "move_undo", "empty_fallback")


def _format_cpu_affinity(cpus: Any) -> str | None:
    """Format a set/iterable of integer CPU IDs as a compact Linux range string (e.g. '0-63')."""
    try:
        vals = sorted({int(c) for c in cpus})
    except Exception:
        return None
    if not vals:
        return ""
    ranges: list[str] = []
    start = prev = vals[0]
    for c in vals[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = c
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def _read_proc_status_fields(keys: tuple[str, ...] = ("Cpus_allowed_list", "Mems_allowed_list")) -> dict[str, str | None]:
    out: dict[str, str | None] = {k: None for k in keys}
    try:
        with open("/proc/self/status", encoding="ascii", errors="ignore") as f:
            for line in f:
                for k in keys:
                    prefix = f"{k}:"
                    if line.startswith(prefix):
                        out[k] = line[len(prefix) :].strip() or None
    except OSError:
        pass
    return out


def _collect_rank_topology(rank: int, device: torch.device, gpu_id: int | None) -> dict[str, Any]:
    """Read-only, privacy-safe per-rank thread/affinity/NUMA/GPU-UUID-hash snapshot (no raw paths/hostnames)."""
    affinity: str | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = _format_cpu_affinity(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    proc_fields = _read_proc_status_fields()
    gpu_uuid_hash: str | None = None
    if device.type == "cuda":
        try:
            props = torch.cuda.get_device_properties(device)
            raw_uuid = getattr(props, "uuid", None)
            if raw_uuid is not None:
                gpu_uuid_hash = hashlib.sha256(str(raw_uuid).encode("utf-8")).hexdigest()[:12]
        except Exception:
            gpu_uuid_hash = None
    return {
        "rank": int(rank),
        "gpu_id": int(gpu_id) if gpu_id is not None else None,
        "gpu_uuid_hash": gpu_uuid_hash,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
        "cpu_affinity": affinity,
        "cpus_allowed_list": proc_fields.get("Cpus_allowed_list"),
        "mems_allowed_list": proc_fields.get("Mems_allowed_list"),
    }


def _aggregate_rollout_telemetry(
    batch: RolloutBatch,
    upd: dict[str, Any],
    roll_vec: torch.Tensor,
    iteration: int,
    train_cfg: TrainConfig,
    device: torch.device,
    world_size: int,
    outer_timings: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Cross-rank rollout telemetry; collective, so every rank must call it. Adds timings to `upd["per_rank"]`.

    `roll_vec` must already be SUM-reduced: indices 6..11 = raw decisions, rejected actions,
    filter cap hits, and successor / zero / last_value truncation-bootstrap counts;
    optional indices 17..21 = per-family filter hit counts (`_FILTER_HIT_FAMILIES`).
    """
    timing = batch.stats.get("timing", {}) or {}
    local_vals = [float(timing.get(k, 0.0)) for k in ROLLOUT_TIMING_KEYS]
    include_outer = outer_timings is not None
    if include_outer:
        local_vals.extend(float(outer_timings.get(k, 0.0)) for k in OUTER_TIMING_KEYS)
    rows = _gather_per_rank(local_vals, device, world_size)
    per_rank = upd.setdefault("per_rank", {})
    n_roll_k = len(ROLLOUT_TIMING_KEYS)
    for r, row in enumerate(rows):
        dst = per_rank.setdefault(str(r), {})
        for k, v in zip(ROLLOUT_TIMING_KEYS, row[:n_roll_k]):
            dst[f"t_{k}"] = float(v)
        if include_outer:
            for k, v in zip(OUTER_TIMING_KEYS, row[n_roll_k:]):
                dst[k] = float(v)

    g_raw_dec = float(roll_vec[6].item())
    g_rej = float(roll_vec[7].item())
    n_succ, n_zero, n_last = (float(roll_vec[i].item()) for i in (9, 10, 11))
    filter_hits: dict[str, int] | None = None
    if roll_vec.numel() >= 17 + len(_FILTER_HIT_FAMILIES):
        filter_hits = {
            k: int(round(float(roll_vec[17 + i].item()))) for i, k in enumerate(_FILTER_HIT_FAMILIES)
        }
    elif world_size == 1 and isinstance(batch.stats.get("filter_hits"), dict):
        raw_fh = batch.stats["filter_hits"]
        filter_hits = {k: int(raw_fh.get(k, 0)) for k in _FILTER_HIT_FAMILIES}
    out: dict[str, Any] = {
        # this rank's (rank 0 in metrics.jsonl) rollout timings at top level; all ranks in per_rank
        **{f"t_{k}": float(timing.get(k, 0.0)) for k in ROLLOUT_TIMING_KEYS},
        **({k: float(outer_timings.get(k, 0.0)) for k in OUTER_TIMING_KEYS} if include_outer else {}),
        "rejected_actions": g_rej,
        "rejected_rate": g_rej / max(1.0, g_raw_dec),
        "filter_cap_hits": float(roll_vec[8].item()),
        "truncated_bootstrap_successor": n_succ,
        "truncated_bootstrap_zero": n_zero,
        "truncated_bootstrap_last_value": n_last,
        "truncated_bootstrap_source": truncated_bootstrap_label(n_succ, n_zero, n_last),
    }
    if filter_hits is not None:
        out["filter_hits"] = filter_hits

    if iteration % 10 == 0:
        raw = batch.stats.get("value_calib_raw")
        if raw is None:
            raw = [0.0] * (len(CALIB_BUCKETS) * 4)
        cal = torch.tensor(raw, dtype=torch.float64, device=device)
        if _is_distributed(world_size):
            dist.all_reduce(cal, op=dist.ReduceOp.SUM)
        out["value_calib"] = summarize_value_calib(cal.cpu().numpy())

    if float(train_cfg.diag_sample_frac) > 0.0:
        state = batch.stats.get("diag_state") or {}
        if _is_distributed(world_size):
            states: list[Any] = [None] * world_size
            dist.all_gather_object(states, state)
        else:
            states = [state]
        acc = TurnStatsAccumulator()
        for st in states:
            if st:
                acc.merge_state(st)
        out["diag_turns"] = {str(t): v for t, v in acc.summary().items()}
    return out


def run_training(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    run_dir: Path,
    text_emb_cache: Path | None = None,
    resume: bool = False,
    device_override: str | None = None,
    library_path: Path | None = None,
    curves_path: Path | None = None,
    snapshot_library_path: Path | None = None,
) -> Path:
    """Main single-process or torchrun DDP training loop with PPO watchdog and periodic eval."""
    train_cfg.check_reserved()
    _scheduled_lr(1, train_cfg)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if device_override is not None:
        device = torch.device(device_override)
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = bool(train_cfg.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(train_cfg.allow_tf32)

    did_init_dist = False
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if (device.type == "cuda" and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        did_init_dist = True

    stop_requested = {"flag": False}

    def _on_signal(_signum, _frame):
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _on_signal)

    _seed_everything(train_cfg.seed + rank * 1009)
    assert_env_preset_supported(train_cfg.env_preset)
    reward_schedule: PlacementRewardSchedule | None = validate_placement_reward_cfg(train_cfg.placement_reward)
    adapter = ObsAdapter(taverngym.layout())
    strict_emb = bool(model_cfg.use_text_emb and train_cfg.strict_text_emb)
    if strict_emb and _is_distributed(world_size) and text_emb_cache is None:
        raise ValueError(
            "DDP training with use_text_emb=True and strict_text_emb=True requires --text-emb-cache <path> "
            "pointing to a prebuilt card_text_emb.npy file."
        )
    # In DDP, coordinate failures across ranks so no rank hangs on dist.barrier() or subsequent collectives.
    if _is_distributed(world_size):
        if strict_emb:
            local_err: str | None = None
            static_meta = None
            text_emb = None
            try:
                static_meta, text_emb = load_or_build_card_tables(
                    cache_path=text_emb_cache,
                    use_text_emb=model_cfg.use_text_emb,
                    text_emb_dim=model_cfg.text_emb_dim,
                    strict=True,
                    min_nonzero_coverage=float(train_cfg.min_text_emb_coverage),
                    expected_sha256=train_cfg.text_emb_sha256,
                    allow_build=False,
                )
            except Exception as exc:
                local_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            gathered_errs: list[str | None] = [None] * world_size
            dist.all_gather_object(gathered_errs, local_err)
            failed = [e for e in gathered_errs if e is not None]
            if failed:
                raise RuntimeError(
                    "Card text embedding strict check failed in DDP: " + " | ".join(failed)
                )
        else:
            rank0_err: list[str | None] = [None]
            if rank == 0:
                try:
                    static_meta, text_emb = load_or_build_card_tables(
                        cache_path=text_emb_cache,
                        use_text_emb=model_cfg.use_text_emb,
                        text_emb_dim=model_cfg.text_emb_dim,
                        strict=False,
                        min_nonzero_coverage=float(train_cfg.min_text_emb_coverage),
                        expected_sha256=train_cfg.text_emb_sha256,
                    )
                except Exception as exc:
                    rank0_err[0] = f"rank 0: {type(exc).__name__}: {exc}"
            dist.broadcast_object_list(rank0_err, src=0)
            if rank0_err[0] is not None:
                raise RuntimeError(f"Card text embedding load failed: {rank0_err[0]}")
            non0_err: str | None = None
            if rank != 0:
                try:
                    static_meta, text_emb = load_or_build_card_tables(
                        cache_path=text_emb_cache,
                        use_text_emb=model_cfg.use_text_emb,
                        text_emb_dim=model_cfg.text_emb_dim,
                        strict=False,
                        min_nonzero_coverage=float(train_cfg.min_text_emb_coverage),
                        expected_sha256=train_cfg.text_emb_sha256,
                        allow_build=False,
                    )
                except Exception as exc:
                    non0_err = f"rank {rank}: {type(exc).__name__}: {exc}"
            gathered_non0: list[str | None] = [None] * world_size
            dist.all_gather_object(gathered_non0, non0_err)
            failed_non0 = [e for e in gathered_non0 if e is not None]
            if failed_non0:
                raise RuntimeError(
                    "Card text embedding load failed on non-zero DDP rank(s): " + " | ".join(failed_non0)
                )
    else:
        static_meta, text_emb = load_or_build_card_tables(
            cache_path=text_emb_cache,
            use_text_emb=model_cfg.use_text_emb,
            text_emb_dim=model_cfg.text_emb_dim,
            strict=strict_emb,
            min_nonzero_coverage=float(train_cfg.min_text_emb_coverage),
            expected_sha256=train_cfg.text_emb_sha256,
        )
    base_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=train_cfg.lr)

    run_dir = Path(run_dir)
    ckpt_mgr = CheckpointManager(
        run_dir=run_dir,
        max_runs_gb=train_cfg.max_runs_gb,
        min_free_gb=train_cfg.min_partition_free_gb,
        keep_full=train_cfg.keep_full_checkpoints,
    )

    watchdog = PPOWatchdog(WatchdogConfig(cooldown_s=train_cfg.watchdog_cooldown_s))

    start_iter = 0
    total_decisions = 0
    elapsed_s = 0.0
    controlled_seats = _resolve_controlled_seats(train_cfg.mode, train_cfg.learner_seats)
    runner = EnvRunner(
        n_games=train_cfg.n_games_per_rank,
        seed=train_cfg.seed + rank * 100_003,
        threads=train_cfg.threads_per_rank,
        controlled=controlled_seats,
        turn_action_caps=train_cfg.turn_action_caps,
        preset=train_cfg.env_preset,
    )
    fixed_collector = (
        FixedStepRolloutCollector(runner, controlled=controlled_seats, reuse_obs_buffers=True)
        if train_cfg.rollout_mode == "fixed_step"
        else None
    )

    resumed_from_ckpt = False
    resumed_pool_state: dict[str, Any] | None = None
    resumed_kl_ref_sha256: str | None = None
    resumed_library_difficulty_state: dict[str, Any] | None = None
    resumed_library_sha256: str | None = None
    resumed_curves_sha256: str | None = None
    resumed_library_rung_mix: list[tuple[float, float]] | None = None
    resumed_ckpt_had_library = False
    resumed_rust_library_sha256: str | None = None
    resumed_rust_curves_sha256: str | None = None
    resumed_rust_library_rung_mix: list[dict[str, Any]] | None = None
    resumed_rust_library_fp: dict[str, Any] | None = None
    resumed_reward_fp: dict[str, Any] | None = None
    resumed_ckpt_had_rust_library = False
    cur_reward_fp = (
        reward_schedule.resume_fingerprint()
        if reward_schedule is not None
        else PlacementRewardSchedule().resume_fingerprint()
    )
    manifest_extra: dict[str, Any] = {}
    if reward_schedule is not None:
        manifest_extra.update(reward_schedule.manifest_fields())
    if resume:
        ckpt = ckpt_mgr.load_latest(map_location=device)
        if ckpt is not None:
            base_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_iter = int(ckpt["iteration"])
            total_decisions = int(ckpt["total_decisions"])
            elapsed_s = float(ckpt.get("elapsed_s", 0.0))
            waves_by_rank = ckpt.get("runner_waves_by_rank")
            if isinstance(waves_by_rank, list) and rank < len(waves_by_rank):
                runner.load_state_dict({"wave_counter": int(waves_by_rank[rank])})
            elif "runner_waves" in ckpt:
                runner.load_state_dict({"wave_counter": int(ckpt["runner_waves"])})
            if rank == 0 and "watchdog_state" in ckpt:
                watchdog.load_state_dict(ckpt["watchdog_state"])
            if "opponent_pool_state" in ckpt and isinstance(ckpt["opponent_pool_state"], dict):
                resumed_pool_state = ckpt["opponent_pool_state"]
            if isinstance(ckpt.get("kl_anchor_ref_sha256"), str) and ckpt["kl_anchor_ref_sha256"]:
                resumed_kl_ref_sha256 = str(ckpt["kl_anchor_ref_sha256"]).lower()
            if isinstance(ckpt.get("library_difficulty_state"), dict):
                resumed_library_difficulty_state = ckpt["library_difficulty_state"]
            if isinstance(ckpt.get("library_sha256"), str) and ckpt["library_sha256"]:
                resumed_library_sha256 = str(ckpt["library_sha256"]).lower()
            if isinstance(ckpt.get("curves_sha256"), str) and ckpt["curves_sha256"]:
                resumed_curves_sha256 = str(ckpt["curves_sha256"]).lower()
            ckpt_tcfg = ckpt.get("train_cfg") if isinstance(ckpt.get("train_cfg"), dict) else {}
            ckpt_mix = ckpt_tcfg.get("opponent_mix") if isinstance(ckpt_tcfg.get("opponent_mix"), dict) else {}
            if ckpt_mix.get("library_rung_mix") is not None:
                resumed_library_rung_mix = normalize_rung_mix(ckpt_mix["library_rung_mix"])
            elif isinstance(ckpt.get("library_rung_mix"), (list, tuple)) and ckpt["library_rung_mix"]:
                resumed_library_rung_mix = normalize_rung_mix(
                    [{"rung": item[0], "weight": item[1]} for item in ckpt["library_rung_mix"]]
                )
            elif isinstance(ckpt.get("library_rung_mix"), str) and ckpt["library_rung_mix"]:
                parsed_mix = []
                for part in str(ckpt["library_rung_mix"]).split(","):
                    if ":" in part:
                        rk, wk = part.split(":", 1)
                        parsed_mix.append({"rung": float(rk), "weight": float(wk)})
                if parsed_mix:
                    resumed_library_rung_mix = normalize_rung_mix(parsed_mix)
            resumed_ckpt_had_library = bool(
                resumed_library_sha256 is not None
                or resumed_curves_sha256 is not None
                or resumed_library_difficulty_state is not None
                or int(ckpt_mix.get("library", 0) or 0) > 0
            )
            if isinstance(ckpt.get("rust_library_sha256"), str) and ckpt["rust_library_sha256"]:
                resumed_rust_library_sha256 = str(ckpt["rust_library_sha256"]).lower()
            if isinstance(ckpt.get("rust_curves_sha256"), str) and ckpt["rust_curves_sha256"]:
                resumed_rust_curves_sha256 = str(ckpt["rust_curves_sha256"]).lower()
            ckpt_rlib = ckpt_tcfg.get("rust_library") if isinstance(ckpt_tcfg.get("rust_library"), dict) else None
            if isinstance(ckpt.get("rust_library_rung_mix"), (list, tuple)) and ckpt["rust_library_rung_mix"]:
                resumed_rust_library_rung_mix = normalize_rust_rung_mix(
                    ckpt["rust_library_rung_mix"], max_rung=MAX_STAGE3_TRAIN_RUNG
                )
            elif ckpt_rlib is not None and ckpt_rlib.get("rung_mix") is not None:
                resumed_rust_library_rung_mix = normalize_rust_rung_mix(
                    ckpt_rlib["rung_mix"], max_rung=MAX_STAGE3_TRAIN_RUNG
                )
            if isinstance(ckpt.get("rust_library_fingerprint"), dict):
                resumed_rust_library_fp = dict(ckpt["rust_library_fingerprint"])
            if isinstance(ckpt.get("reward_schedule_fingerprint"), dict):
                resumed_reward_fp = dict(ckpt["reward_schedule_fingerprint"])
            elif ckpt_tcfg.get("placement_reward") is not None:
                prev_rs = validate_placement_reward_cfg(ckpt_tcfg.get("placement_reward"))
                resumed_reward_fp = prev_rs.resume_fingerprint() if prev_rs is not None else None
            else:
                resumed_reward_fp = PlacementRewardSchedule().resume_fingerprint()
            resumed_ckpt_had_rust_library = bool(
                resumed_rust_library_sha256 is not None
                or resumed_rust_curves_sha256 is not None
                or resumed_rust_library_fp is not None
                or ckpt_rlib is not None
            )
            resumed_from_ckpt = True
            if resumed_reward_fp is not None and resumed_reward_fp != cur_reward_fp:
                raise ValueError(
                    f"Cannot change placement_reward schedule across --resume "
                    f"(checkpoint={resumed_reward_fp}, current={cur_reward_fp}); "
                    "use --init-from to switch reward objectives."
                )
            if rank == 0:
                print(
                    f"[ppo_train] Resumed from iteration {start_iter} "
                    f"({total_decisions:,} decisions, elapsed {format_duration(elapsed_s)})",
                    flush=True,
                )

    if not resumed_from_ckpt and train_cfg.init_from:
        init_info = _load_init_from_weights(Path(train_cfg.init_from), base_model, model_cfg, device)
        manifest_extra.update(init_info)
        if rank == 0:
            print(
                f"[ppo_train] Initialized weights from {init_info['init_from_name']} "
                f"(sha256={init_info['init_from_sha256'][:12]}, optimizer & iter reset)",
                flush=True,
            )

    kl_anchor_cfg = _validate_kl_anchor(train_cfg.kl_anchor)
    ref_model: EntityTransformerPolicy | None = None
    kl_anchor_ref_sha256: str | None = resumed_kl_ref_sha256
    same_init_and_ref = False
    if kl_anchor_cfg is not None:
        manifest_extra.update(
            {
                "kl_anchor_coef": kl_anchor_cfg["coef"],
                "kl_anchor_hold_iters": kl_anchor_cfg["hold_iters"],
                "kl_anchor_end_iters": kl_anchor_cfg["end_iters"],
            }
        )
        needs_kl_ref = any(
            _kl_anchor_coef(it, kl_anchor_cfg) > 0.0
            for it in range(start_iter + 1, train_cfg.total_iterations + 1)
        )
        if needs_kl_ref:
            # On resume, if a legacy checkpoint lacks kl_anchor_ref_sha256, fall back to run_manifest.json;
            # if still unverifiable, refuse to silently bind a new KL reference policy.
            expected_resumed_sha = resumed_kl_ref_sha256
            if resumed_from_ckpt and expected_resumed_sha is None:
                orig_manifest = run_dir / "run_manifest.json"
                if orig_manifest.is_file():
                    try:
                        m_doc = json.loads(orig_manifest.read_text(encoding="utf-8"))
                        m_sha = (m_doc.get("extra") or {}).get("kl_anchor_ref_sha256")
                        if isinstance(m_sha, str) and m_sha.strip():
                            expected_resumed_sha = m_sha.strip().lower()
                    except (OSError, json.JSONDecodeError):
                        pass
                if expected_resumed_sha is None:
                    raise ValueError(
                        "Cannot verify KL anchor reference sha256 on --resume: neither checkpoint nor "
                        "run_manifest.json records 'kl_anchor_ref_sha256'"
                    )
            ref_ckpt_str = kl_anchor_cfg["ref_ckpt"] or train_cfg.init_from
            if not ref_ckpt_str:
                raise ValueError("kl_anchor requires either kl_anchor['ref_ckpt'] or init_from")
            ref_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
            ref_info = _load_init_from_weights(Path(ref_ckpt_str), ref_model, model_cfg, device)
            ref_sha = ref_info["init_from_sha256"].lower()
            if resumed_from_ckpt and expected_resumed_sha is not None and ref_sha != expected_resumed_sha:
                raise ValueError(
                    f"Resumed KL anchor ref_ckpt sha256 mismatch: checkpoint recorded "
                    f"{expected_resumed_sha[:12]}, got {ref_sha[:12]} ({ref_info['init_from_name']})"
                )
            kl_anchor_ref_sha256 = ref_sha
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            manifest_extra.update(
                {
                    "kl_anchor_ref_name": ref_info["init_from_name"],
                    "kl_anchor_ref_sha256": ref_sha,
                }
            )
            same_init_and_ref = (
                (not resumed_from_ckpt)
                and bool(manifest_extra.get("init_from_sha256"))
                and str(manifest_extra.get("init_from_sha256")).lower() == ref_sha
            )
            if rank == 0:
                print(
                    f"[ppo_train] Loaded frozen KL anchor ref {ref_info['init_from_name']} "
                    f"(sha256={ref_sha[:12]}, coef={kl_anchor_cfg['coef']}, "
                    f"hold={kl_anchor_cfg['hold_iters']}, end={kl_anchor_cfg['end_iters']})",
                    flush=True,
                )
        elif rank == 0:
            if kl_anchor_ref_sha256 is not None:
                manifest_extra["kl_anchor_ref_sha256"] = kl_anchor_ref_sha256
            print(
                f"[ppo_train] KL anchor schedule inactive for remaining iters "
                f"({start_iter + 1}..{train_cfg.total_iterations} >= end_iters={kl_anchor_cfg['end_iters']}); "
                f"skipping ref_model load",
                flush=True,
            )

    rust_library_cfg = _validate_rust_library(train_cfg.rust_library, controlled=controlled_seats)
    cur_has_rust_library = rust_library_cfg is not None
    if resumed_from_ckpt and resumed_ckpt_had_rust_library != cur_has_rust_library:
        raise ValueError(
            f"Cannot switch Stage 3 rust_library mode across --resume (checkpoint rust_library="
            f"{resumed_ckpt_had_rust_library}, current config rust_library={cur_has_rust_library}); "
            "use --init-from to start a new stage"
        )
    rust_library_sha256: str | None = resumed_rust_library_sha256
    rust_curves_sha256: str | None = resumed_rust_curves_sha256
    rust_snapshot_sha256: str | None = None
    rust_library_rung_mix: list[dict[str, Any]] | None = None
    rust_library_fp: dict[str, Any] | None = None
    if rust_library_cfg is not None:
        if not taverngym_capabilities()["has_library_spec"]:
            raise RuntimeError("rust_library requires a taverngym build with Rust LibrarySpec support")
        eff_rlib_path = (
            Path(library_path)
            if library_path is not None
            else (Path(rust_library_cfg["library_path"]) if rust_library_cfg["library_path"] else None)
        )
        eff_rcurves_path = (
            Path(curves_path)
            if curves_path is not None
            else (Path(rust_library_cfg["curves_path"]) if rust_library_cfg["curves_path"] else None)
        )
        eff_snap_path = (
            Path(snapshot_library_path)
            if snapshot_library_path is not None
            else (
                Path(rust_library_cfg["snapshot_library_path"])
                if rust_library_cfg.get("snapshot_library_path")
                else None
            )
        )
        if eff_rlib_path is None or eff_rcurves_path is None:
            raise ValueError("rust_library requires both library_path (--library) and curves_path (--curves)")
        if not eff_rlib_path.is_file():
            raise FileNotFoundError(f"Stage 3 training opponent library not found: {eff_rlib_path}")
        if not eff_rcurves_path.is_file():
            raise FileNotFoundError(f"Stage 3 tier curves file not found: {eff_rcurves_path}")

        rust_library_sha256 = _sha256_file(eff_rlib_path).lower()
        rust_curves_sha256 = _sha256_file(eff_rcurves_path).lower()
        rust_library_rung_mix = rust_library_cfg["rung_mix"]
        needs_snapshot_lib = any(item.get("kind") == "snapshot" for item in rust_library_rung_mix)
        if needs_snapshot_lib:
            if eff_snap_path is None:
                raise ValueError(
                    "rust_library.rung_mix contains a 'snapshot' entry and requires "
                    "snapshot_library_path (--snapshot-library)"
                )
            if not eff_snap_path.is_file():
                raise FileNotFoundError(f"Stage 3 snapshot opponent library not found: {eff_snap_path}")
            rust_snapshot_sha256 = _sha256_file(eff_snap_path).lower()
        elif eff_snap_path is not None:
            raise ValueError(
                "snapshot_library_path (--snapshot-library) was provided, but rust_library.rung_mix "
                "has no 'snapshot' entry"
            )

        rust_mix_str = format_rust_rung_mix(rust_library_rung_mix)
        rust_library_fp = {
            "library_sha256": rust_library_sha256,
            "curves_sha256": rust_curves_sha256,
            "rung_mix": rust_mix_str,
            "seats": list(rust_library_cfg["seats"]),
            "max_rung": float(rust_library_cfg["max_rung"]),
            "sigma": float(rust_library_cfg["sigma"]),
            "pool_size_per_round": int(rust_library_cfg["pool_size_per_round"]),
            "k_nearest": int(rust_library_cfg["k_nearest"]),
            "late": int(rust_library_cfg["late"]),
            "extras": bool(rust_library_cfg["extras"]),
            "seed": int(train_cfg.seed),
        }
        if rust_snapshot_sha256 is not None:
            rust_library_fp["snapshot_library_sha256"] = rust_snapshot_sha256
        if resumed_from_ckpt:
            if resumed_rust_library_sha256 is None or resumed_rust_curves_sha256 is None:
                raise ValueError(
                    "Cannot --resume Stage 3 rust_library run: checkpoint missing rust_library_sha256/rust_curves_sha256"
                )
            if rust_library_sha256 != resumed_rust_library_sha256:
                raise ValueError(
                    f"Resumed rust_library sha256 mismatch: checkpoint recorded {resumed_rust_library_sha256[:12]}, "
                    f"got {rust_library_sha256[:12]} ({eff_rlib_path.name})"
                )
            if rust_curves_sha256 != resumed_rust_curves_sha256:
                raise ValueError(
                    f"Resumed rust_curves sha256 mismatch: checkpoint recorded {resumed_rust_curves_sha256[:12]}, "
                    f"got {rust_curves_sha256[:12]} ({eff_rcurves_path.name})"
                )
            if not rust_rung_mix_equal(rust_library_rung_mix, resumed_rust_library_rung_mix):
                raise ValueError(
                    f"Resumed rust_library rung_mix mismatch: checkpoint recorded "
                    f"{format_rust_rung_mix(resumed_rust_library_rung_mix)!r}, got {rust_mix_str!r}"
                )
            if resumed_rust_library_fp is not None and resumed_rust_library_fp != rust_library_fp:
                diff_keys = sorted(
                    k for k in set(resumed_rust_library_fp) | set(rust_library_fp)
                    if resumed_rust_library_fp.get(k) != rust_library_fp.get(k)
                )
                raise ValueError(
                    f"Cannot change rust_library compilation settings across --resume (changed keys: {diff_keys}); "
                    "use --init-from to start a new stage."
                )

        rlib_entries, rlib_meta = load_library(eff_rlib_path)
        _validate_training_library_meta(
            eff_rlib_path, rlib_meta, rust_library_cfg["blocked_sha256"], entries=rlib_entries
        )
        if train_cfg.env_preset == "37.2" and rlib_meta.get("env_preset") != "37.2":
            raise ValueError(
                f"rust_library with env_preset='37.2' requires a 37.2 training library, "
                f"got env_preset={rlib_meta.get('env_preset')!r}"
            )
        if not rlib_entries:
            raise ValueError(f"Stage 3 training opponent library is empty: {eff_rlib_path.name}")
        rcurves, rcurves_meta = load_tier_curves(eff_rcurves_path)
        validate_stage3_curves_meta(
            eff_rcurves_path,
            rcurves,
            rcurves_meta,
            expected_preset=train_cfg.env_preset,
            require_t5=(train_cfg.env_preset == "37.2"),
        )

        snap_entries_by_turn: dict[int, list[Any]] | None = None
        if needs_snapshot_lib:
            assert eff_snap_path is not None
            if eff_snap_path.resolve() == eff_rlib_path.resolve():
                raise ValueError(
                    "rust_library snapshot_library_path (--snapshot-library) must be distinct from "
                    "library_path (--library)"
                )
            if rust_snapshot_sha256 == rust_library_sha256:
                raise ValueError(
                    "rust_library snapshot_library_path (--snapshot-library) has identical SHA-256 to "
                    "library_path (--library); pass a policy-snapshot library from scripts/collect_policy_library.py"
                )
            snap_entries, snap_meta = load_library(eff_snap_path)
            _validate_training_library_meta(
                eff_snap_path, snap_meta, rust_library_cfg["blocked_sha256"], entries=snap_entries
            )
            if snap_meta.get("source") != "policy_snapshot":
                raise ValueError(
                    f"rust_library snapshot library must have source='policy_snapshot' "
                    f"(from scripts/collect_policy_library.py), got source={snap_meta.get('source')!r} "
                    f"for {eff_snap_path.name}"
                )
            if train_cfg.env_preset == "37.2" and snap_meta.get("env_preset") != "37.2":
                raise ValueError(
                    f"rust_library snapshot library with env_preset='37.2' requires a 37.2 library, "
                    f"got env_preset={snap_meta.get('env_preset')!r}"
                )
            if not snap_entries:
                raise ValueError(f"Stage 3 snapshot opponent library is empty: {eff_snap_path.name}")
            snap_entries_by_turn = group_by_turn(snap_entries)

        if _is_distributed(world_size):
            local_digests = (rust_library_sha256, rust_curves_sha256, rust_snapshot_sha256)
            gathered_digests: list[Any] = [None] * world_size
            dist.all_gather_object(gathered_digests, local_digests)
            ref_digests = gathered_digests[0]
            if any(d != ref_digests for d in gathered_digests):
                raise ValueError(
                    "DDP rank mismatch in rust_library file digests (library/curves/snapshot_library); "
                    "ensure all ranks read identical local library files"
                )

        # Rank-decorrelated run_seed prevents identical opponent draws across DDP GPUs
        rank_run_seed = derive_rank_run_seed(int(train_cfg.seed), int(rank), tag="train_rust_lib")
        shared_compile_seed = derive_rank_run_seed(int(train_cfg.seed), 0, tag="train_rust_compile")
        rust_spec, rust_cstats = compile_rust_library_spec(
            group_by_turn(rlib_entries),
            rcurves,
            seats=rust_library_cfg["seats"],
            rung_mix=rust_library_rung_mix,
            sigma=rust_library_cfg["sigma"],
            pool_size_per_round=rust_library_cfg["pool_size_per_round"],
            k_nearest=rust_library_cfg["k_nearest"],
            run_seed=rank_run_seed,
            late=rust_library_cfg["late"],
            extras=rust_library_cfg["extras"],
            compile_seed=shared_compile_seed,
            max_rung=rust_library_cfg["max_rung"],
            snapshot_entries_by_turn=snap_entries_by_turn,
        )

        # Verify zero lib_errors / dropped extras on rank 0 and broadcast status to avoid DDP deadlock
        verify_payload: dict[str, Any] = {"ok": True}
        if rank == 0:
            try:
                verify_rust_library_spec(
                    rust_spec,
                    preset=train_cfg.env_preset,
                    controlled=controlled_seats,
                    check_steps=4,
                    fail_on_dropped=rust_library_cfg["fail_on_dropped"],
                )
            except Exception as exc:
                verify_payload = {"ok": False, "err_type": type(exc).__name__, "err_msg": str(exc)}
        if _is_distributed(world_size):
            vbox: list[Any] = [verify_payload if rank == 0 else None]
            dist.broadcast_object_list(vbox, src=0)
            verify_payload = vbox[0]
        if not verify_payload.get("ok", False):
            raise _reconstruct_rank0_error(
                str(verify_payload.get("err_type", "RuntimeError")),
                str(verify_payload.get("err_msg", "Rust LibrarySpec verification failed")),
            )

        runner.library = rust_spec
        fixed_collector = FixedStepRolloutCollector(
            runner,
            controlled=controlled_seats,
            library=rust_spec,
            reuse_obs_buffers=True,
        )
        realized = rust_cstats.get("realized_board_stats") or {}
        realized_txt = " ".join(
            f"T{t}:p50={v['p50']:.0f}/p90={v['p90']:.0f}"
            for t, v in sorted(realized.items(), key=lambda kv: int(kv[0]))
        )
        manifest_extra.update(
            {
                "library_name": eff_rlib_path.name,
                "library_sha256": rust_library_sha256,
                "curves_name": eff_rcurves_path.name,
                "curves_sha256": rust_curves_sha256,
                "rust_lib_seats": list(rust_library_cfg["seats"]),
                "rust_lib_rung_mix": rust_mix_str,
                "rust_lib_max_rung": float(rust_library_cfg["max_rung"]),
                "rust_lib_pool_size": int(rust_library_cfg["pool_size_per_round"]),
                "rust_lib_late": int(rust_library_cfg["late"]),
                "rust_lib_sigma": float(rust_library_cfg["sigma"]),
                "rust_lib_k_nearest": int(rust_library_cfg["k_nearest"]),
                "rust_lib_extras": bool(rust_library_cfg["extras"]),
                "rust_lib_frac_scale_clipped": float(rust_cstats.get("frac_scale_clipped", 0.0)),
                "rust_lib_realized_summary": realized_txt,
            }
        )
        if rust_snapshot_sha256 is not None and eff_snap_path is not None:
            manifest_extra["snapshot_library_name"] = eff_snap_path.name
            manifest_extra["snapshot_library_sha256"] = rust_snapshot_sha256
        if rank == 0:
            snap_txt = f", snap={eff_snap_path.name}({rust_snapshot_sha256[:10]})" if rust_snapshot_sha256 and eff_snap_path else ""
            print(
                f"[ppo_train] Compiled Rust LibrarySpec ({eff_rlib_path.name}, sha={rust_library_sha256[:12]}{snap_txt}, "
                f"seats={rust_library_cfg['seats']}, mix={rust_mix_str}, late={rust_library_cfg['late']}, "
                f"entries={rust_cstats['total_entries']}, scale_in_0.5_2={rust_cstats['frac_scale_in_0p5_to_2p0']*100:.1f}%, "
                f"clipped={rust_cstats.get('frac_scale_clipped', 0.0)*100:.2f}% | {realized_txt})",
                flush=True,
            )

    opponent_mix_cfg = _validate_opponent_mix(train_cfg.opponent_mix)
    cur_has_library = bool(opponent_mix_cfg is not None and opponent_mix_cfg["library"] > 0)
    if resumed_from_ckpt and resumed_ckpt_had_library != cur_has_library:
        raise ValueError(
            f"Cannot switch Stage 2C library mode across --resume (checkpoint library={resumed_ckpt_had_library}, "
            f"current config library={cur_has_library}); use --init-from to start a new stage"
        )
    opponent_pool: OpponentPool | None = None
    opponent_mixer: OpponentSeatMixer | None = None
    library_index: LibraryTurnIndex | None = None
    library_curves: dict[str, dict[int, float]] | None = None
    library_difficulty: AdaptiveLibraryDifficulty | None = None
    library_rung_mix: list[tuple[float, float]] | None = None
    library_rung_mix_str: str | None = None
    mixed_rung_curves: dict[float, dict[int, float]] | None = None
    library_sha256: str | None = resumed_library_sha256
    curves_sha256: str | None = resumed_curves_sha256
    pool_dir = ckpt_mgr.ckpt_dir / "pool"
    if opponent_mix_cfg is not None:
        manifest_extra.update(
            {
                "mix_learners": opponent_mix_cfg["learners"],
                "mix_snapshots": opponent_mix_cfg["snapshots"],
                "mix_bots": opponent_mix_cfg["bots"],
                "mix_library": opponent_mix_cfg["library"],
                "mix_max_active": opponent_mix_cfg["max_active"],
                "mix_register_every_iters": opponent_mix_cfg["register_every_iters"],
                "mix_wave_max_snapshots": opponent_mix_cfg["wave_max_snapshots"],
                "mix_snapshot_precision": opponent_mix_cfg["snapshot_precision"],
            }
        )
        if opponent_mix_cfg["library"] > 0:
            eff_lib_path = (
                Path(library_path)
                if library_path is not None
                else (Path(opponent_mix_cfg["library_path"]) if opponent_mix_cfg["library_path"] else None)
            )
            eff_curves_path = (
                Path(curves_path)
                if curves_path is not None
                else (Path(opponent_mix_cfg["curves_path"]) if opponent_mix_cfg["curves_path"] else None)
            )
            if eff_lib_path is None or eff_curves_path is None:
                raise ValueError(
                    "opponent_mix['library'] > 0 requires both library_path (--library) and curves_path (--curves)"
                )
            if not eff_lib_path.is_file():
                raise FileNotFoundError(f"Training opponent library not found: {eff_lib_path}")
            if not eff_curves_path.is_file():
                raise FileNotFoundError(f"Calibrated tier curves file not found: {eff_curves_path}")
            library_sha256 = _sha256_file(eff_lib_path).lower()
            curves_sha256 = _sha256_file(eff_curves_path).lower()
            if resumed_from_ckpt:
                if (
                    resumed_library_sha256 is None
                    or resumed_curves_sha256 is None
                    or resumed_library_difficulty_state is None
                ):
                    raise ValueError(
                        "Cannot --resume Stage 2C run: checkpoint is missing library_sha256, "
                        "curves_sha256, or library_difficulty_state"
                    )
                if library_sha256 != resumed_library_sha256:
                    raise ValueError(
                        f"Resumed training library sha256 mismatch: checkpoint recorded "
                        f"{resumed_library_sha256[:12]}, got {library_sha256[:12]} ({eff_lib_path.name})"
                    )
                if curves_sha256 != resumed_curves_sha256:
                    raise ValueError(
                        f"Resumed curves sha256 mismatch: checkpoint recorded "
                        f"{resumed_curves_sha256[:12]}, got {curves_sha256[:12]} ({eff_curves_path.name})"
                    )
            lib_entries, lib_meta = load_library(eff_lib_path)
            _validate_training_library_meta(
                eff_lib_path, lib_meta, opponent_mix_cfg["blocked_sha256"], entries=lib_entries
            )
            if not lib_entries:
                raise ValueError(f"Training opponent library is empty: {eff_lib_path.name}")
            library_index = LibraryTurnIndex(group_by_turn(lib_entries))
            library_curves, _ = load_tier_curves(eff_curves_path)
            library_rung_mix = opponent_mix_cfg["library_rung_mix"]
            library_rung_mix_str = format_rung_mix(library_rung_mix)
            if resumed_from_ckpt and not rung_mix_equal(library_rung_mix, resumed_library_rung_mix):
                raise ValueError(
                    f"Resumed library_rung_mix mismatch: checkpoint recorded "
                    f"{format_rung_mix(resumed_library_rung_mix)!r}, got {library_rung_mix_str!r}"
                )
            if library_rung_mix is not None:
                mixed_rung_curves = {
                    r: interpolate_tier_curve(library_curves, r) for r, _ in library_rung_mix
                }
                mix_mean_rung = round(sum(r * w for r, w in library_rung_mix), 6)
                library_difficulty = AdaptiveLibraryDifficulty(
                    initial_rung=mix_mean_rung,
                    min_rung=mix_mean_rung,
                    max_rung=mix_mean_rung,
                    step_size=opponent_mix_cfg["library_step_size"],
                    window_tables=opponent_mix_cfg["library_window_tables"],
                    consecutive_windows=opponent_mix_cfg["library_consecutive_windows"],
                    target_low=opponent_mix_cfg["library_target_low"],
                    target_high=opponent_mix_cfg["library_target_high"],
                    rng_seed=int(train_cfg.seed) + 31_337,
                )
            else:
                # Fail fast if curves cannot interpolate the configured initial rung
                interpolate_tier_curve(library_curves, opponent_mix_cfg["library_initial_rung"])
                library_difficulty = AdaptiveLibraryDifficulty(
                    initial_rung=opponent_mix_cfg["library_initial_rung"],
                    min_rung=opponent_mix_cfg["library_min_rung"],
                    max_rung=opponent_mix_cfg["library_max_rung"],
                    step_size=opponent_mix_cfg["library_step_size"],
                    window_tables=opponent_mix_cfg["library_window_tables"],
                    consecutive_windows=opponent_mix_cfg["library_consecutive_windows"],
                    target_low=opponent_mix_cfg["library_target_low"],
                    target_high=opponent_mix_cfg["library_target_high"],
                    rng_seed=int(train_cfg.seed) + 31_337,
                )
            if resumed_library_difficulty_state is not None:
                library_difficulty.load_state_dict(resumed_library_difficulty_state, strict=True)
            manifest_extra.update(
                {
                    "library_name": eff_lib_path.name,
                    "library_sha256": library_sha256,
                    "curves_name": eff_curves_path.name,
                    "curves_sha256": curves_sha256,
                    "mix_library_initial_rung": (
                        library_difficulty.rung if library_rung_mix is not None else opponent_mix_cfg["library_initial_rung"]
                    ),
                    "mix_library_step_size": opponent_mix_cfg["library_step_size"],
                    "mix_library_window_tables": opponent_mix_cfg["library_window_tables"],
                    "mix_library_consecutive_windows": opponent_mix_cfg["library_consecutive_windows"],
                    "mix_library_target_low": opponent_mix_cfg["library_target_low"],
                    "mix_library_target_high": opponent_mix_cfg["library_target_high"],
                    "mix_library_k_nearest": opponent_mix_cfg["library_k_nearest"],
                    "mix_library_sigma": opponent_mix_cfg["library_sigma"],
                    "mix_library_rung_mix": library_rung_mix_str,
                }
            )
        opponent_pool = OpponentPool(
            max_active=opponent_mix_cfg["max_active"],
            window_tables=opponent_mix_cfg["window_tables"],
            prior_tables=opponent_mix_cfg["prior_tables"],
            prior_win_rate=opponent_mix_cfg["prior_win_rate"],
            pfsp_weight=opponent_mix_cfg["pfsp_weight"],
            uniform_weight=opponent_mix_cfg["uniform_weight"],
            latest_weight=opponent_mix_cfg["latest_weight"],
            max_copies_per_table=opponent_mix_cfg["max_copies_per_table"],
            blocked_sha256=opponent_mix_cfg["blocked_sha256"],
        )
        if resumed_pool_state is not None:
            opponent_pool.load_state_dict(resumed_pool_state)
        elif opponent_mix_cfg["snapshots"] > 0:
            # Rank 0 validates & writes a self-contained initial snapshot into checkpoints/pool/snap_init.pt
            # and broadcasts success or error in a single collective so DDP ranks never deadlock.
            init_payload: dict[str, Any] = {"ok": True}
            if rank == 0:
                try:
                    if train_cfg.init_from:
                        opponent_pool.assert_allowed_file("init", Path(train_cfg.init_from))
                    snap_init_path = _save_pool_snapshot_atomic(
                        pool_dir,
                        "snap_init.pt",
                        base_model.state_dict(),
                        asdict(model_cfg),
                        {"iteration": 0, "total_decisions": 0, "elapsed_s": 0.0},
                        ckpt_mgr,
                    )
                    opponent_pool.register(
                        "init",
                        snap_init_path,
                        step=0,
                        protected=True,
                        stored_path="snap_init.pt",
                    )
                    init_payload = {"ok": True, "state": opponent_pool.state_dict()}
                except Exception as exc:
                    init_payload = {"ok": False, "err_type": type(exc).__name__, "err_msg": str(exc)}
            if _is_distributed(world_size):
                p_box: list[Any] = [init_payload if rank == 0 else None]
                dist.broadcast_object_list(p_box, src=0)
                init_payload = p_box[0]
            if not init_payload.get("ok", False):
                raise _reconstruct_rank0_error(
                    str(init_payload.get("err_type", "RuntimeError")),
                    str(init_payload.get("err_msg", "Unknown rank 0 pool init error")),
                )
            if rank != 0:
                opponent_pool.load_state_dict(init_payload["state"])
        opponent_mixer = OpponentSeatMixer(
            pool=opponent_pool,
            n_learners=opponent_mix_cfg["learners"],
            n_snapshots=opponent_mix_cfg["snapshots"],
            n_bots=opponent_mix_cfg["bots"],
            n_library=opponent_mix_cfg["library"],
            device=device,
            seed=train_cfg.seed + rank * 100_003,
            pool_dir=pool_dir,
            wave_max_snapshots=opponent_mix_cfg["wave_max_snapshots"],
            snapshot_precision=opponent_mix_cfg["snapshot_precision"],
        )
        if rank == 0:
            lib_note = (
                f", lib_rung={library_difficulty.rung:.2f}, lib_k={opponent_mix_cfg['library_k_nearest']}"
                if library_difficulty is not None
                else ""
            )
            print(
                f"[ppo_train] Enabled opponent_mix {opponent_mix_cfg['learners']}/"
                f"{opponent_mix_cfg['snapshots']}/{opponent_mix_cfg['bots']}/{opponent_mix_cfg['library']} "
                f"(pool active={len(opponent_pool.active_names())}, "
                f"register_every={opponent_mix_cfg['register_every_iters']}, "
                f"wave_max_snapshots={opponent_mix_cfg['wave_max_snapshots']}, "
                f"snapshot_precision={opponent_mix_cfg['snapshot_precision']}{lib_note})",
                flush=True,
            )

    if rank == 0:
        if train_cfg.task_brief is not None:
            write_run_task_brief(run_dir, train_cfg.task_brief)
        _write_run_manifest(
            run_dir,
            model_cfg,
            train_cfg,
            base_model,
            world_size,
            start_iter,
            extra=manifest_extra or None,
        )

    model: torch.nn.Module = base_model
    if train_cfg.compile and device.type == "cuda":
        model = torch.compile(model, dynamic=True)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    amp_dt = _amp_dtype(train_cfg.precision, device)
    metrics_path = run_dir / "metrics.jsonl"
    per_rank_target = math.ceil(train_cfg.target_decisions_per_iter / max(1, world_size))

    # Rank 0 mirrors slim checkpoints and run files to the VPS on one background thread (Stage 2A Task 13):
    # an upload is network-bound (72 MB slim over a campus uplink can take minutes), so it must never stall
    # the rollout/update loop. Upload failures only warn; unuploaded slims are simply kept and retried.
    sync_worker: artifact_sync.BackgroundSync | None = None
    sync_cache: dict[str, tuple[int, int]] = {}
    if rank == 0:
        try:
            if artifact_sync.is_configured():
                sync_worker = artifact_sync.BackgroundSync()
        except Exception as exc:  # bad URL / unreadable .env.vps.local must not take rank 0 down
            print(f"[artifact_sync] disabled (non-fatal): {type(exc).__name__}: {exc}", flush=True)
            sync_worker = None

    def _submit_slim_sync() -> None:
        # Upload every not-yet-uploaded slim on the background thread, mark the VPS-verified sha256, then
        # prune; pruning only happens there so two threads never delete/hash the same files.
        if sync_worker is not None:
            sync_worker.submit(
                "slim",
                lambda: artifact_sync.sync_slim_checkpoints(
                    ckpt_mgr,
                    run_dir.name,
                    train_cfg.keep_slim,
                    should_stop=sync_worker.cancelled.is_set,
                    mutation_lock=sync_worker.mutation_lock,
                ),
            )

    # Slims left unuploaded by an earlier launch (VPS outage) are retried right away, not only after the
    # next successful save: a full runs/ quota could otherwise block that save forever.
    _submit_slim_sync()

    def _gather_runner_waves() -> list[int]:
        rows = _gather_per_rank([float(runner.state_dict()["wave_counter"])], device, world_size)
        return [int(round(r[0])) for r in rows]

    last_runner_waves_by_rank: list[int] = [int(runner.state_dict()["wave_counter"])] * max(1, world_size)

    def _safe_save_rank0(step_iter: int) -> None:
        if rank != 0:
            return
        try:
            saved = ckpt_mgr.save_full(
                step_iter,
                {
                    "iteration": step_iter,
                    "total_decisions": total_decisions,
                    "elapsed_s": elapsed_s,
                    "model": base_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "runner_waves": int(last_runner_waves_by_rank[0]),
                    "runner_waves_by_rank": list(last_runner_waves_by_rank),
                    "watchdog_state": watchdog.state_dict(),
                    "opponent_pool_state": opponent_pool.state_dict() if opponent_pool is not None else None,
                    "library_difficulty_state": library_difficulty.state_dict() if library_difficulty is not None else None,
                    "library_rung_mix": (
                        [[float(r), float(w)] for r, w in library_rung_mix] if library_rung_mix is not None else None
                    ),
                    "library_sha256": library_sha256,
                    "curves_sha256": curves_sha256,
                    "rust_library_sha256": rust_library_sha256,
                    "rust_curves_sha256": rust_curves_sha256,
                    "rust_library_rung_mix": (
                        [dict(item) for item in rust_library_rung_mix]
                        if rust_library_rung_mix is not None
                        else None
                    ),
                    "rust_library_fingerprint": rust_library_fp,
                    "reward_schedule_fingerprint": cur_reward_fp,
                    "kl_anchor_ref_sha256": kl_anchor_ref_sha256,
                    "model_cfg": asdict(model_cfg),
                    "train_cfg": asdict(train_cfg),
                },
            )
            _write_pool_refs_sidecar(saved, opponent_pool)
            _gc_unreferenced_pool_snapshots(pool_dir, opponent_pool, ckpt_mgr)
            print(f"[ppo_train] Saved checkpoint: {saved.name}", flush=True)
        except (DiskGuardError, OSError) as exc:
            print(f"[ppo_train] Checkpoint save/GC error on rank 0 at step {step_iter}: {exc}", flush=True)

    def _save_slim_rank0(step_iter: int) -> None:
        if rank != 0:
            return
        try:
            # Reserve room for the next full checkpoint so un-uploaded slims can never starve it of quota:
            # size of the latest full checkpoint, else ~3x model bytes (weights + two Adam moments) plus a
            # 10% + 64 MiB margin for Adam step tensors, cfg/watchdog state and serialization overhead.
            latest_full = ckpt_mgr.latest_path()
            if latest_full is not None and latest_full.exists():
                reserve = int(latest_full.stat().st_size)
            else:
                model_bytes = sum(int(t.numel() * t.element_size()) for t in base_model.state_dict().values())
                reserve = int(3.3 * model_bytes) + (64 << 20)
            saved = ckpt_mgr.save_slim(
                step_iter,
                base_model.state_dict(),
                asdict(model_cfg),
                {"iteration": step_iter, "total_decisions": total_decisions, "elapsed_s": elapsed_s},
                reserve_bytes=reserve,
            )
            print(f"[ppo_train] Saved slim checkpoint: {saved.name}", flush=True)
            if sync_worker is not None:
                _submit_slim_sync()
            else:
                ckpt_mgr.prune_slim(train_cfg.keep_slim)  # nothing is ever marked uploaded -> deletes nothing
        except DiskGuardError as exc:
            print(f"[ppo_train] DiskGuardError on rank 0 while saving slim step {step_iter}: {exc}", flush=True)
            _submit_slim_sync()  # quota full of unuploaded slims: uploading + pruning them frees the space

    def _refresh_dashboard_rank0() -> None:
        if rank != 0:
            return
        try:
            _, doc, summary = write_dashboard(run_dir)
            push_dashboard_if_configured(run_dir, doc, summary)
        except Exception as exc:
            print(f"[dashboard] Render failed (non-fatal): {exc}", flush=True)
        if sync_worker is not None:
            sync_worker.submit("run_files", lambda: artifact_sync.sync_run_files(run_dir, run_dir.name, sync_cache))

    if rank == 0:
        write_run_status(
            run_dir,
            "running",
            reason=f"训练启动 ({world_size} GPU, {train_cfg.precision}, mode={train_cfg.mode})",
            health="HEALTHY",
            alerts=[],
        )

    stopped_by_signal = False
    halted_by_watchdog = False

    # Rank 0 samples GPU/CPU/RSS/disk into resources.jsonl; gather every rank's PID, GPU ID, & host topology.
    local_dev_idx = (
        (device.index if device.index is not None else torch.cuda.current_device())
        if device.type == "cuda"
        else None
    )
    local_gpu_id = resolve_rank_gpu_id(device.type, local_dev_idx)
    local_rank_info = (os.getpid(), local_gpu_id, _collect_rank_topology(rank, device, local_gpu_id))
    if _is_distributed(world_size):
        all_rank_info: list[Any] = [None] * world_size
        dist.all_gather_object(all_rank_info, local_rank_info)
    else:
        all_rank_info = [local_rank_info]
    all_pids = [int(info[0]) for info in all_rank_info]
    monitor_gpu_ids = aggregate_rank_gpu_ids(info[1] for info in all_rank_info)
    if rank == 0:
        topo_rows = [info[2] for info in all_rank_info if len(info) >= 3 and isinstance(info[2], dict)]
        if topo_rows:
            topo_parts = [
                (
                    f"rk{row['rank']}:gpu={row['gpu_id']}(uuid={row['gpu_uuid_hash']})"
                    f"/omp={row['omp_num_threads']}/rayon={row['rayon_num_threads']}"
                    f"/torch={row['torch_num_threads']}/aff={row['cpu_affinity']}"
                    f"/mems={row['mems_allowed_list']}"
                )
                for row in topo_rows
            ]
            print(f"[ppo_train] rank topology: {' | '.join(topo_parts)}", flush=True)
            try:
                topo_path = run_dir / "rank_topology.json"
                tmp_topo = topo_path.with_suffix(".json.tmp")
                tmp_topo.write_text(
                    json.dumps({"world_size": world_size, "ranks": topo_rows}, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                os.replace(tmp_topo, topo_path)
            except OSError as exc:
                print(
                    f"[ppo_train] rank_topology.json write failed (non-fatal): "
                    f"{type(exc).__name__} (errno={exc.errno})",
                    flush=True,
                )
    res_monitor: ResourceMonitor | None = None
    if rank == 0:
        try:
            res_monitor = ResourceMonitor(
                run_dir / "resources.jsonl",
                gpu_ids=monitor_gpu_ids,
                own_pids=all_pids,
            )
            res_monitor.start()
        except Exception as exc:
            print(f"[ppo_train] resource monitor failed to start (non-fatal): {exc}", flush=True)
            res_monitor = None

    try:
        for it in range(start_iter + 1, train_cfg.total_iterations + 1):
            t0 = time.perf_counter()
            dump_s = float(train_cfg.rollout_hang_dump_s)
            dump_armed = False
            if dump_s > 0.0:
                dump_stream = sys.__stderr__ if sys.__stderr__ is not None else sys.stderr
                try:
                    faulthandler.dump_traceback_later(dump_s, repeat=True, file=dump_stream)
                    dump_armed = True
                except (AttributeError, OSError, io.UnsupportedOperation):
                    dump_armed = False
            iter_lib_factory: Callable[[int, int], LibrarySeatController] | None = None
            rung_used: float | None = None
            local_rung_counts: dict[str, int] = {}
            if (
                library_difficulty is not None
                and library_index is not None
                and library_curves is not None
                and opponent_mix_cfg is not None
            ):
                rung_used = float(library_difficulty.rung)
                iter_lib_curve = (
                    interpolate_tier_curve(library_curves, rung_used) if mixed_rung_curves is None else None
                )
                _lib_sigma = float(opponent_mix_cfg["library_sigma"])
                _lib_k = int(opponent_mix_cfg["library_k_nearest"])
                _lib_copy_stats = bool(opponent_mix_cfg["library_copy_stats"])
                _lib_reset_host_stats = bool(opponent_mix_cfg["library_reset_host_stats"])
                _lib_max_stall = int(opponent_mix_cfg["library_max_stall_steps"])
                _lib_index = library_index
                _lib_mix = library_rung_mix
                _lib_mix_curves = mixed_rung_curves
                _wave_rungs_cache: dict[int, list[float]] = {}
                _n_games_wave = int(runner.n_games)

                def iter_lib_factory(wave_idx: int, game_i: int) -> LibrarySeatController:
                    w_i = int(wave_idx)
                    g_i = int(game_i)
                    base_seed = int(train_cfg.seed) + rank * 100_003 + w_i * 10_007 + g_i
                    if _lib_mix is not None and _lib_mix_curves is not None:
                        w_rungs = _wave_rungs_cache.get(w_i)
                        if w_rungs is None or g_i >= len(w_rungs):
                            w_rungs = assign_wave_rungs(
                                _lib_mix,
                                max(_n_games_wave, g_i + 1),
                                int(train_cfg.seed) + rank * 100_003 + w_i * 10_007 + 97_531,
                            )
                            _wave_rungs_cache[w_i] = w_rungs
                        r_g = w_rungs[g_i]
                        k_r = format_rung_key(r_g)
                        local_rung_counts[k_r] = local_rung_counts.get(k_r, 0) + 1
                        curve_g = _lib_mix_curves[r_g]
                    else:
                        assert iter_lib_curve is not None
                        curve_g = iter_lib_curve
                    return LibrarySeatController(
                        None,
                        curve=curve_g,
                        sigma=_lib_sigma,
                        seed=base_seed,
                        k_nearest=_lib_k,
                        copy_stats=_lib_copy_stats,
                        reset_host_stats=_lib_reset_host_stats,
                        max_stall_steps=_lib_max_stall,
                        turn_index=_lib_index,
                    )

            iter_reward_alpha = (
                float(reward_schedule.alpha_at(total_decisions)) if reward_schedule is not None else 0.0
            )
            iter_reward_table = (
                reward_schedule.table_at(total_decisions)
                if reward_schedule is not None
                else LINEAR_PLACEMENT_REWARDS
            )
            try:
                if fixed_collector is not None:
                    batch = fixed_collector.collect(
                        model=model,
                        adapter=adapter,
                        rollout_steps=int(train_cfg.rollout_steps),
                        device=device,
                        gamma=train_cfg.gamma,
                        gae_lambda=train_cfg.gae_lambda,
                        amp_dtype=amp_dt,
                        should_stop=lambda: stop_requested["flag"],
                        max_episode_steps=int(train_cfg.rollout_max_wave_steps),
                        max_consecutive_rejected=train_cfg.rollout_max_consecutive_rejected,
                        diag_sample_frac=float(train_cfg.diag_sample_frac),
                        diag_rng_seed=train_cfg.seed + rank * 1_000_003 + it * 7919,
                        calib=(it % 10 == 0),
                        reward_schedule=reward_schedule,
                        total_decisions=total_decisions,
                    )
                else:
                    batch = collect_complete_episodes(
                        runner=runner,
                        model=model,
                        adapter=adapter,
                        target_decisions=per_rank_target,
                        device=device,
                        gamma=train_cfg.gamma,
                        gae_lambda=train_cfg.gae_lambda,
                        amp_dtype=amp_dt,
                        should_stop=lambda: stop_requested["flag"],
                        max_wave_steps=train_cfg.rollout_max_wave_steps,
                        max_consecutive_rejected=train_cfg.rollout_max_consecutive_rejected,
                        diag_sample_frac=float(train_cfg.diag_sample_frac),
                        diag_rng_seed=train_cfg.seed + rank * 1_000_003 + it * 7919,
                        calib=(it % 10 == 0),
                        opponent_mixer=opponent_mixer,
                        library_factory=iter_lib_factory,
                        reward_schedule=reward_schedule,
                        total_decisions=total_decisions,
                    )
            finally:
                if dump_armed:
                    faulthandler.cancel_dump_traceback_later()
            t_roll = time.perf_counter() - t0

            # Lockstep check before update (also handles mid-rollout stop returning batch=None)
            t_pre_sync0 = time.perf_counter()
            if _sync_stop_flag(lambda: stop_requested["flag"] or (batch is None), device, world_size):
                stopped_by_signal = True
                last_runner_waves_by_rank = _gather_runner_waves()
                _safe_save_rank0(it - 1)
                _refresh_dashboard_rank0()
                break
            assert batch is not None

            # Aggregate Rust LibrarySpec runtime errors/drops across ALL ranks BEFORE ppo_update_step()
            # so any rank hitting an injection fault aborts in lockstep before updating weights.
            rust_err_t = torch.tensor(
                [
                    float(batch.stats.get("rust_lib_errors", 0.0)),
                    float(batch.stats.get("rust_lib_dropped_trinkets", 0.0)),
                    float(batch.stats.get("rust_lib_dropped_secrets", 0.0)),
                ],
                dtype=torch.float64,
                device=device,
            )
            if _is_distributed(world_size):
                dist.all_reduce(rust_err_t, op=dist.ReduceOp.SUM)
            g_rust_lib_errors = float(rust_err_t[0].item())
            g_rust_dropped_trinkets = float(rust_err_t[1].item())
            g_rust_dropped_secrets = float(rust_err_t[2].item())
            t_pre_upd_sync = time.perf_counter() - t_pre_sync0
            if rust_library_cfg is not None:
                if g_rust_lib_errors > 0.0:
                    raise RuntimeError(
                        f"Aborting iter {it} before PPO update: Rust LibrarySpec reported "
                        f"rust_lib_errors={int(g_rust_lib_errors)} across ranks"
                    )
                if rust_library_cfg["fail_on_dropped"] and (
                    g_rust_dropped_trinkets > 0.0 or g_rust_dropped_secrets > 0.0
                ):
                    raise RuntimeError(
                        f"Aborting iter {it} before PPO update: Rust LibrarySpec dropped extras "
                        f"(trinkets={int(g_rust_dropped_trinkets)}, secrets={int(g_rust_dropped_secrets)})"
                    )

            current_lr = _scheduled_lr(it, train_cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr
            kl_beta = _kl_anchor_coef(it, kl_anchor_cfg)

            t_upd0 = time.perf_counter()
            upd = ppo_update_step(
                model=model,
                optimizer=optimizer,
                batch=batch,
                adapter=adapter,
                cfg=train_cfg,
                device=device,
                rank=rank,
                world_size=world_size,
                stop_flag_fn=lambda: stop_requested["flag"],
                iteration=it,
                ref_model=ref_model,
                kl_anchor_beta=kl_beta,
                max_first_mb_kl_anchor=(1e-6 if (it == 1 and same_init_and_ref and kl_beta > 0.0) else None),
                reward_table=iter_reward_table,
            )
            t_upd = time.perf_counter() - t_upd0

            # If stopped cleanly by signal before any optimizer step ran, do not log zeroed metrics or advance
            # iter. (A KL-breaker abort on the first minibatch also has opt_steps == 0 but is a real, logged
            # iteration, as is a NaN-guarded one.)
            if upd["opt_steps"] == 0.0 and upd["stopped_early"] > 0.5:
                stopped_by_signal = True
                last_runner_waves_by_rank = _gather_runner_waves()
                _safe_save_rank0(it - 1)
                _refresh_dashboard_rank0()
                break

            dt = max(1e-6, time.perf_counter() - t0)
            elapsed_s += dt
            aligned_n = int(upd["aligned_samples_per_rank"])
            iter_decisions = aligned_n * world_size
            total_decisions += iter_decisions

            # Aggregate rollout stats & 245-action group counts across ranks using exact denominators:
            # placement/top1/top4 are weighted strictly by valid (non-truncated) episodes;
            # decisions_per_game uses untrimmed collected decisions over all completed episodes.
            n_completed = float(batch.stats["completed_games"])
            n_truncated = float(batch.stats.get("truncated_games", batch.stats["truncated_game_rate"] * n_completed))
            n_valid = float(batch.stats.get("valid_placement_games", max(0.0, n_completed - n_truncated)))
            pl_sum = float(batch.stats.get("placement_sum", batch.stats["avg_placement"] * n_valid))
            t1_sum = float(batch.stats.get("top1_count", batch.stats["top1_rate"] * n_valid))
            t4_sum = float(batch.stats.get("top4_count", batch.stats["top4_rate"] * n_valid))
            raw_dec = float(batch.stats.get("collected_decisions", float(len(batch.actions))))

            fh_local = batch.stats.get("filter_hits") or {}
            roll_vec = torch.tensor(
                [
                    n_completed,
                    n_valid,
                    pl_sum,
                    t1_sum,
                    t4_sum,
                    n_truncated,
                    raw_dec,
                    float(batch.stats.get("rejected_actions", 0.0)),
                    float(batch.stats.get("filter_cap_hits", 0.0)),
                    float(batch.stats.get("truncated_bootstrap_successor", 0.0)),
                    float(batch.stats.get("truncated_bootstrap_zero", 0.0)),
                    float(batch.stats.get("truncated_bootstrap_last_value", 0.0)),
                    float(batch.stats.get("completed_tables", 0.0)),
                    float(batch.stats.get("library_inject_calls", 0.0)),
                    float(batch.stats.get("library_inject_fail", 0.0)),
                    float(batch.stats.get("library_scale_n", 0.0)),
                    float(batch.stats.get("library_scale_in_half_to_two", 0.0)),
                    *(float(fh_local.get(fk, 0.0)) for fk in _FILTER_HIT_FAMILIES),
                ],
                dtype=torch.float64,
                device=device,
            )
            act_counts_t = torch.from_numpy(count_action_groups(batch.actions)).to(
                device=device, dtype=torch.int64
            )
            if _is_distributed(world_size):
                dist.all_reduce(roll_vec, op=dist.ReduceOp.SUM)
                dist.all_reduce(act_counts_t, op=dist.ReduceOp.SUM)
            last_runner_waves_by_rank = _gather_runner_waves()
            g_games = max(1.0, roll_vec[0].item())
            g_valid = roll_vec[1].item()
            g_raw_dec = roll_vec[6].item()
            g_tables = float(roll_vec[12].item())
            g_lib_inject_calls = float(roll_vec[13].item())
            g_lib_inject_fail = float(roll_vec[14].item())
            g_lib_scale_n = float(roll_vec[15].item())
            g_lib_scale_in = float(roll_vec[16].item())
            dec_per_game = g_raw_dec / g_games
            action_fracs = action_counts_to_fracs(act_counts_t.cpu().numpy())
            local_t_upd_other = max(
                0.0,
                t_upd
                - float(upd["t_backward"])
                - float(upd["t_optimizer"])
                - float(upd["t_ddp_sync"])
                - float(upd["t_align_copy"])
                - float(upd["t_norm_sync"])
                - float(upd["t_post_kl"]),
            )
            roll_tel = _aggregate_rollout_telemetry(
                batch,
                upd,
                roll_vec,
                it,
                train_cfg,
                device,
                world_size,
                outer_timings={
                    "t_rollout_wall": t_roll,
                    "t_pre_upd_sync": t_pre_upd_sync,
                    "t_update_wall": t_upd,
                    "t_upd_other": local_t_upd_other,
                },
            )

            # Gather opponent exposure & table outcomes across ranks; update PFSP pool & adaptive library on rank 0
            agg_exposure: dict[str, int] = {}
            agg_rung_counts: dict[str, int] = {}
            pfsp_win_rates: dict[str, float] = {}
            lib_events: list[dict[str, Any]] = []
            lib_summary: dict[str, Any] | None = None
            if opponent_pool is not None:
                local_outcomes = batch.stats.get("table_outcomes") or []
                local_exp = batch.stats.get("opponent_exposure") or {}
                if _is_distributed(world_size):
                    gathered_outcomes: list[Any] = [None] * world_size
                    gathered_exp: list[Any] = [None] * world_size
                    dist.all_gather_object(gathered_outcomes, local_outcomes)
                    dist.all_gather_object(gathered_exp, local_exp)
                    if library_rung_mix is not None:
                        gathered_rungs: list[Any] = [None] * world_size
                        dist.all_gather_object(gathered_rungs, local_rung_counts)
                    else:
                        gathered_rungs = []
                else:
                    gathered_outcomes = [local_outcomes]
                    gathered_exp = [local_exp]
                    gathered_rungs = [local_rung_counts] if library_rung_mix is not None else []
                for exp_d in gathered_exp:
                    for k_name, cnt in (exp_d or {}).items():
                        agg_exposure[str(k_name)] = agg_exposure.get(str(k_name), 0) + int(cnt)
                for r_d in gathered_rungs:
                    for k_r, cnt in (r_d or {}).items():
                        agg_rung_counts[str(k_r)] = agg_rung_counts.get(str(k_r), 0) + int(cnt)
                if rank == 0:
                    tbl_learner_means: list[float] = []
                    for out_list in gathered_outcomes:
                        for tbl in out_list or ():
                            opponent_pool.record_table(tbl["learner_placements"], tbl["opp_placements"])
                            if library_difficulty is not None and tbl.get("learner_placements"):
                                tbl_learner_means.append(float(np.mean(tbl["learner_placements"])))
                    pfsp_win_rates = opponent_pool.win_rates()
                    if library_difficulty is not None:
                        lib_events = library_difficulty.record_tables(tbl_learner_means, rung_used=rung_used)
                        lib_summary = library_difficulty.summary()

            # Watchdog evaluation on rank 0, then broadcast halt flag to all ranks in lockstep
            rec: dict[str, Any] = {}
            wd_report = WatchdogReport(health="HEALTHY", should_halt=False)
            halt_int = 0
            if rank == 0:
                rec = {
                    "iteration": it,
                    "wall_time_s": time.time(),
                    "elapsed_s": round(elapsed_s, 2),
                    "iter_s": round(dt, 2),
                    "rollout_s": round(t_roll, 2),
                    "update_s": round(t_upd, 2),
                    "lr": current_lr,
                    "total_decisions": total_decisions,
                    "raw_iter_decisions": g_raw_dec,
                    "decisions_per_sec": iter_decisions / dt,
                    "aligned_learner_decisions_per_hour": float(iter_decisions) * 3600.0 / dt,
                    "completed_tables": g_tables,
                    "completed_tables_per_hour": g_tables * 3600.0 / dt,
                    "decisions_per_game": dec_per_game,
                    "opponent_exposure": agg_exposure,
                    "pfsp_win_rates": pfsp_win_rates,
                    "mode": train_cfg.mode,
                    "world_size": world_size,
                    "precision": train_cfg.precision,
                    "allow_tf32": train_cfg.allow_tf32,
                    "reward_scheme": reward_schedule.scheme if reward_schedule is not None else "linear",
                    "reward_alpha": iter_reward_alpha,
                    "rust_lib_errors": g_rust_lib_errors,
                    "rust_lib_dropped_trinkets": g_rust_dropped_trinkets,
                    "rust_lib_dropped_secrets": g_rust_dropped_secrets,
                    "completed_games": g_games,
                    "valid_placement_games": g_valid,
                    "avg_placement": (roll_vec[2].item() / g_valid) if g_valid > 0.0 else 4.5,
                    "top1_rate": (roll_vec[3].item() / g_valid) if g_valid > 0.0 else 0.0,
                    "top4_rate": (roll_vec[4].item() / g_valid) if g_valid > 0.0 else 0.0,
                    "truncated_game_rate": roll_vec[5].item() / g_games,
                    "action_fracs": action_fracs,
                    **upd,
                    **roll_tel,
                }
                if library_difficulty is not None and lib_summary is not None:
                    rec.update(lib_summary)
                    rec.update(
                        {
                            "library_rung_used": (
                                float(rung_used) if rung_used is not None else float(library_difficulty.rung)
                            ),
                            "library_window_tables": int(library_difficulty.window_tables),
                            "library_window_events": lib_events,
                            "library_inject_calls": g_lib_inject_calls,
                            "library_inject_fail": g_lib_inject_fail,
                            "library_scale_n": g_lib_scale_n,
                            "library_scale_in_half_to_two_rate": (
                                g_lib_scale_in / g_lib_scale_n if g_lib_scale_n > 0.0 else 0.0
                            ),
                        }
                    )
                    if agg_rung_counts:
                        rec["library_rung_counts"] = dict(sorted(agg_rung_counts.items()))
                if res_monitor is not None:
                    rec["resources"] = res_monitor.window_summary()
                if train_cfg.watchdog_enabled:
                    wd_report = watchdog.evaluate(rec)
                    halt_int = 1 if wd_report.should_halt else 0

            if _is_distributed(world_size):
                halt_t = torch.tensor([halt_int], dtype=torch.int64, device=device)
                dist.broadcast(halt_t, src=0)
                halted_now = bool(halt_t.item())
            else:
                halted_now = bool(halt_int)

            # Periodic anti-cheat eval (rank 0 runs eval while other ranks wait at dist.barrier())
            did_eval = (
                not halted_now
                and upd["stopped_early"] < 0.5
                and train_cfg.eval_every_iters > 0
                and it % train_cfg.eval_every_iters == 0
            )
            if did_eval:
                if rank == 0:
                    eval_metrics = _run_periodic_eval_rank0(base_model, adapter, train_cfg, device)
                    rec.update(eval_metrics)
                    tb_txt = (
                        f" tb_dec={eval_metrics['tb_decision_acc'] * 100:.1f}%"
                        if "tb_decision_acc" in eval_metrics
                        else ""
                    )
                    ev_pl_txt = (
                        f" eval_joint={eval_metrics['eval_avg_placement']:.2f}"
                        if "eval_avg_placement" in eval_metrics
                        else ""
                    )
                    ev_hr_txt = (
                        f" eval_hier={eval_metrics['eval_hier_avg_placement']:.2f}"
                        if "eval_hier_avg_placement" in eval_metrics
                        else ""
                    )
                    print(
                        f"[eval iter={it:4d} | {eval_metrics.get('eval_s', 0.0):.1f}s]"
                        f"{ev_pl_txt}{ev_hr_txt}{tb_txt}",
                        flush=True,
                    )
                if _is_distributed(world_size):
                    dist.barrier()

            if rank == 0:
                safe_rec = _sanitize_json_value(rec)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(safe_rec, allow_nan=False) + "\n")
                mv_fr = (action_fracs.get("move", 0.0) + action_fracs.get("freeze", 0.0)) * 100.0
                print(
                    f"[iter={it:4d}/{train_cfg.total_iterations} | {format_duration(elapsed_s)} | "
                    f"{dt:.1f}s (r={t_roll:.1f} u={t_upd:.1f})] "
                    f"dec={total_decisions:,} ({dec_per_game:.0f}/g) fps={rec['decisions_per_sec']:.0f} "
                    f"place={rec['avg_placement']:.2f} top1={rec['top1_rate']:.2f} "
                    f"top4={rec['top4_rate']:.2f} ev={rec['explained_variance']:.3f} "
                    f"ent={rec['entropy']:.2f} n_ent={rec['norm_entropy']:.2f} "
                    f"kl={rec['approx_kl']:.4f} p_acc={rec['placement_acc']:.2f} mf={mv_fr:.0f}%",
                    flush=True,
                )

                alert_dicts = [a.to_dict() for a in wd_report.alerts]
                if halted_now:
                    halted_by_watchdog = True
                    halt_reason = wd_report.alerts[0].message if wd_report.alerts else "Watchdog red-line halt"
                    print(f"[watchdog] RED-LINE HALT at iter {it}: {halt_reason}", flush=True)
                    # Preserve previous safe checkpoint: DO NOT save anomalous weights!
                    write_run_status(
                        run_dir,
                        "halted_anomaly",
                        reason=halt_reason,
                        health="HALTED",
                        alerts=alert_dicts,
                    )
                    _refresh_dashboard_rank0()
                    dash_url = build_dashboard_url(run_dir.name)
                    n_title, n_md = format_watchdog_notification(run_dir.name, rec, wd_report.alerts, dash_url)
                    send_wechat_notification(n_title, n_md, dashboard_url=dash_url)
                else:
                    if upd["stopped_early"] < 0.5:
                        write_run_status(
                            run_dir,
                            "running",
                            reason=f"iter {it}/{train_cfg.total_iterations} | place={rec['avg_placement']:.2f}",
                            health=wd_report.health,
                            alerts=alert_dicts,
                        )
                    if wd_report.alerts_to_notify:
                        dash_url = build_dashboard_url(run_dir.name)
                        n_title, n_md = format_watchdog_notification(
                            run_dir.name, rec, wd_report.alerts_to_notify, dash_url
                        )
                        send_wechat_notification(n_title, n_md, dashboard_url=dash_url)

                    # Register new PFSP pool snapshot BEFORE saving full checkpoint so --resume restores it losslessly.
                    # Evicted files are NEVER unlinked here; `_gc_unreferenced_pool_snapshots` removes them only after
                    # a full checkpoint save confirms no retained checkpoint still references them.
                    periodic_pool_err: dict[str, str] | None = None
                    if (
                        opponent_pool is not None
                        and opponent_mix_cfg is not None
                        and opponent_mix_cfg["snapshots"] > 0
                        and upd["stopped_early"] < 0.5
                    ):
                        reg_every = int(opponent_mix_cfg["register_every_iters"])
                        if reg_every > 0 and it % reg_every == 0:
                            try:
                                snap_name = f"step_{it:06d}"
                                snap_filename = f"snap_step_{it:08d}.pt"
                                snap_path = _save_pool_snapshot_atomic(
                                    pool_dir,
                                    snap_filename,
                                    base_model.state_dict(),
                                    asdict(model_cfg),
                                    {"iteration": it, "total_decisions": total_decisions, "elapsed_s": elapsed_s},
                                    ckpt_mgr,
                                )
                                opponent_pool.register(
                                    snap_name,
                                    snap_path,
                                    step=it,
                                    protected=False,
                                    stored_path=snap_filename,
                                )
                                opponent_pool.pop_evicted()
                            except (DiskGuardError, OSError) as exc:
                                print(
                                    f"[ppo_train] Non-fatal error saving PFSP pool snapshot at iter {it}: {exc}",
                                    flush=True,
                                )
                            except Exception as exc:
                                periodic_pool_err = {"err_type": type(exc).__name__, "err_msg": str(exc)}

                    should_ckpt = (
                        it % max(1, train_cfg.checkpoint_every_iters) == 0
                        or it == train_cfg.total_iterations
                        or upd["stopped_early"] > 0.5
                    )
                    if should_ckpt:
                        _safe_save_rank0(it)

                    if train_cfg.slim_every_iters > 0 and it % train_cfg.slim_every_iters == 0:
                        _save_slim_rank0(it)

                    should_dash = (
                        should_ckpt
                        or did_eval
                        or bool(wd_report.alerts_to_notify)
                        or it == start_iter + 1
                        or (train_cfg.dashboard_every_iters > 0 and it % train_cfg.dashboard_every_iters == 0)
                    )
                    if should_dash:
                        _refresh_dashboard_rank0()

            if halted_now:
                halted_by_watchdog = True
                break
            if upd["stopped_early"] > 0.5:
                stopped_by_signal = True
                break

            # Broadcast updated PFSP pool & adaptive library difficulty state from rank 0 to all ranks
            if opponent_pool is not None and opponent_mix_cfg is not None:
                if rank == 0:
                    sync_payload: dict[str, Any] = (
                        {"ok": False, **periodic_pool_err}
                        if periodic_pool_err is not None
                        else {
                            "ok": True,
                            "state": opponent_pool.state_dict(),
                            "library_difficulty_state": (
                                library_difficulty.state_dict() if library_difficulty is not None else None
                            ),
                        }
                    )
                else:
                    sync_payload = {"ok": True}
                if _is_distributed(world_size):
                    p_box = [sync_payload if rank == 0 else None]
                    dist.broadcast_object_list(p_box, src=0)
                    sync_payload = p_box[0]
                if not sync_payload.get("ok", False):
                    raise _reconstruct_rank0_error(
                        str(sync_payload.get("err_type", "RuntimeError")),
                        str(sync_payload.get("err_msg", "Periodic pool registration failed")),
                    )
                if rank != 0:
                    opponent_pool.load_state_dict(sync_payload["state"])
                    if (
                        library_difficulty is not None
                        and isinstance(sync_payload.get("library_difficulty_state"), dict)
                    ):
                        library_difficulty.load_state_dict(sync_payload["library_difficulty_state"], strict=True)
                if opponent_mixer is not None:
                    opponent_mixer.sync_cache()

        if rank == 0 and not stopped_by_signal and not halted_by_watchdog:
            write_run_status(
                run_dir,
                "completed",
                reason=f"完成全部 {train_cfg.total_iterations} 轮训练 ({total_decisions:,} decisions)",
                health="HEALTHY",
            )
            _refresh_dashboard_rank0()
            dash_url = build_dashboard_url(run_dir.name)
            send_wechat_notification(
                f"[训练完成] {run_dir.name}: {train_cfg.total_iterations} 轮结束",
                (
                    f"### [训练完成] {run_dir.name}\n"
                    f"- **总轮次**: `{train_cfg.total_iterations}`\n"
                    f"- **总决策步**: `{total_decisions:,}`\n"
                    f"- **累计耗时**: `{format_duration(elapsed_s)}`"
                ),
                dashboard_url=dash_url,
            )
    except Exception as exc:
        if rank == 0:
            write_run_status(
                run_dir,
                "failed",
                reason=f"训练异常崩溃: {type(exc).__name__}: {exc}",
                health="HALTED",
            )
            _refresh_dashboard_rank0()
            dash_url = build_dashboard_url(run_dir.name)
            send_wechat_notification(
                f"[训练崩溃] {run_dir.name}: {type(exc).__name__}",
                f"### [训练崩溃] {run_dir.name}\n- **异常**: `{type(exc).__name__}: {exc}`",
                dashboard_url=dash_url,
            )
        raise
    finally:
        if res_monitor is not None:
            res_monitor.stop()
        if did_init_dist and dist.is_initialized():
            dist.destroy_process_group()
        if sync_worker is not None:
            # Give the last slim/run-file upload time to finish; a signal stop (GPU yield) waits only briefly.
            # Anything cut off stays as a resumable .part on the VPS and is retried by the next save/launch.
            drain_s = _SYNC_DRAIN_SIGNAL_S if stopped_by_signal else _SYNC_DRAIN_TIMEOUT_S
            if not sync_worker.drain(drain_s):
                print(f"[artifact_sync] uploads still pending after {drain_s:.0f}s; will resume next launch", flush=True)
            sync_worker.close()

    return metrics_path


def main() -> None:
    ap = argparse.ArgumentParser(description="DDP PPO trainer for autoHeartStoneTavern")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--train-cfg", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--library", default=None, help="Stage 2C/3 training opponent library (.jsonl.gz, split=train)")
    ap.add_argument("--curves", default=None, help="Stage 2C/3 calibrated tier curves (.json)")
    ap.add_argument(
        "--snapshot-library",
        default=None,
        help="Optional Stage 3 unscaled policy-snapshot library (.jsonl.gz, split=train) for 'snapshot' rung_mix entries",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    train_cfg = TrainConfig.from_yaml(args.train_cfg)
    if args.init_from:
        train_cfg.init_from = args.init_from
    run_training(
        model_cfg=ModelConfig.from_yaml(args.model_cfg),
        train_cfg=train_cfg,
        run_dir=run_dir,
        text_emb_cache=Path(args.text_emb_cache) if args.text_emb_cache else None,
        resume=args.resume,
        device_override=args.device,
        library_path=Path(args.library) if args.library else None,
        curves_path=Path(args.curves) if args.curves else None,
        snapshot_library_path=Path(args.snapshot_library) if args.snapshot_library else None,
    )
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and read_run_status(run_dir).get("status") == "halted_anomaly":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
