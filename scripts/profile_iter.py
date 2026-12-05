#!/usr/bin/env python3
"""Iteration timing breakdown and torch.profiler trace capture (Stage 2A Task 15).

Runs `--iters` clean training iterations (using Task 5's rollout/update timers with no profiler
overhead) to measure exact wall-clock shares across:
  rollout: env_step, obs_encode, inference, rollout_other
  update:  backward, optimizer, ddp_sync, update_other
Then runs one dedicated `torch.profiler` iteration (capped by `--trace-decisions` so trace.json
stays compact on 18M configs) and writes `profile_summary.json` and `trace.json` to `--out`.

Supports both single-process (CPU / 1 GPU) and `torchrun` DDP (`WORLD_SIZE > 1`).

Usage:
  python scripts/profile_iter.py --model-cfg configs/model_small.yaml \
    --train-cfg configs/ppo_mixed_small_verify.yaml --iters 3 --out runs/profile_small
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import re
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import taverngym
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from autotavern_rl import artifact_sync
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import (
    TrainConfig,
    _amp_dtype,
    _is_distributed,
    _maybe_cuda_sync,
    _resolve_controlled_seats,
    _seed_everything,
    ppo_update_step,
)
from autotavern_rl.provenance import build_manifest, write_manifest

ROLLOUT_SEGMENTS: tuple[str, ...] = ("env_step", "obs_encode", "inference", "rollout_other")
UPDATE_SEGMENTS: tuple[str, ...] = ("backward", "optimizer", "ddp_sync", "update_other")
ALL_SEGMENTS: tuple[str, ...] = (*ROLLOUT_SEGMENTS, *UPDATE_SEGMENTS)
_SAFE_PREFIX_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _summarize_segments(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], float, float, float]:
    """Aggregate segment durations and fractions over `rows`.

    Returns `(segments_dict, total_s, rollout_s, update_s)`.
    """
    n = max(1, len(rows))
    totals = {k: sum(float(r["segments_s"][k]) for r in rows) for k in ALL_SEGMENTS}
    rollout_s = sum(totals[k] for k in ROLLOUT_SEGMENTS)
    update_s = sum(totals[k] for k in UPDATE_SEGMENTS)
    total_s = rollout_s + update_s
    denom = total_s if total_s > 0.0 else 1.0
    segments = {
        k: {
            "total_s": float(totals[k]),
            "mean_s": float(totals[k] / n),
            "frac": float(totals[k] / denom),
        }
        for k in ALL_SEGMENTS
    }
    return segments, float(total_s), float(rollout_s), float(update_s)


def _event_device_self_us(ev: Any) -> float:
    return float(getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)))


def _event_device_total_us(ev: Any) -> float:
    return float(getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", 0.0)))


def _extract_top_ops(prof: Any, *, include_cuda: bool, limit: int = 15) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    avgs = list(prof.key_averages())

    def _row(ev: Any) -> dict[str, Any]:
        return {
            "name": str(ev.key),
            "count": int(ev.count),
            "self_cpu_ms": round(float(ev.self_cpu_time_total) / 1000.0, 3),
            "cpu_ms": round(float(ev.cpu_time_total) / 1000.0, 3),
            "self_cuda_ms": round(_event_device_self_us(ev) / 1000.0, 3),
            "cuda_ms": round(_event_device_total_us(ev) / 1000.0, 3),
        }

    top_cpu = [_row(ev) for ev in sorted(avgs, key=lambda e: float(e.self_cpu_time_total), reverse=True)[:limit]]
    if include_cuda:
        cuda_events = [ev for ev in avgs if _event_device_self_us(ev) > 0.0]
        top_cuda = [_row(ev) for ev in sorted(cuda_events, key=_event_device_self_us, reverse=True)[:limit]]
    else:
        top_cuda = []
    return top_cpu, top_cuda


def _export_trace_atomic(prof: Any, trace_path: Path) -> None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{trace_path.name}.", suffix=".tmp", dir=str(trace_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        prof.export_chrome_trace(str(tmp_path))
        os.replace(tmp_path, trace_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _remote_summary_name(out_dir: Path) -> str:
    prefix = out_dir.name
    if _SAFE_PREFIX_RE.fullmatch(prefix) and not prefix.startswith("."):
        return f"{prefix}__profile_summary.json"
    return "profile_summary.json"


def profile_iterations(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    out_dir: Path,
    *,
    iters: int = 3,
    trace_decisions: int = 8192,
    text_emb_cache: Path | None = None,
    device_override: str | None = None,
    push_run: str | None = None,
) -> dict[str, Any] | None:
    """Profile `iters` clean training iterations + 1 `torch.profiler` trace capture.

    Returns the summary dict on rank 0 (and None on non-zero DDP ranks).
    """
    train_cfg.check_reserved()
    if int(iters) < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")

    cfg = dataclasses.replace(train_cfg, timing_breakdown=True)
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
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)

    did_init_dist = False
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if (device.type == "cuda" and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        did_init_dist = True

    try:
        _seed_everything(cfg.seed + rank * 1009)
        adapter = ObsAdapter(taverngym.layout())
        if _is_distributed(world_size):
            if rank == 0:
                static_meta, text_emb = load_or_build_card_tables(
                    cache_path=text_emb_cache,
                    use_text_emb=model_cfg.use_text_emb,
                    text_emb_dim=model_cfg.text_emb_dim,
                )
            dist.barrier()
            if rank != 0:
                static_meta, text_emb = load_or_build_card_tables(
                    cache_path=text_emb_cache,
                    use_text_emb=model_cfg.use_text_emb,
                    text_emb_dim=model_cfg.text_emb_dim,
                )
        else:
            static_meta, text_emb = load_or_build_card_tables(
                cache_path=text_emb_cache,
                use_text_emb=model_cfg.use_text_emb,
                text_emb_dim=model_cfg.text_emb_dim,
            )

        base_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
        optimizer = torch.optim.AdamW(base_model.parameters(), lr=cfg.lr)

        model: torch.nn.Module = base_model
        if cfg.compile and device.type == "cuda":
            model = torch.compile(model, dynamic=True)
        if world_size > 1:
            model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

        controlled_seats = _resolve_controlled_seats(cfg.mode, cfg.learner_seats)
        runner = EnvRunner(
            n_games=cfg.n_games_per_rank,
            seed=cfg.seed + rank * 100_003,
            threads=cfg.threads_per_rank,
            controlled=controlled_seats,
            turn_action_caps=cfg.turn_action_caps,
        )

        amp_dt = _amp_dtype(cfg.precision, device)
        per_rank_target = math.ceil(cfg.target_decisions_per_iter / max(1, world_size))

        # Phase 1: Clean wall-clock iterations (no torch.profiler distortion)
        per_iter: list[dict[str, Any]] = []
        for it in range(1, int(iters) + 1):
            _maybe_cuda_sync(device, True)
            t_r0 = time.perf_counter()
            batch = collect_complete_episodes(
                runner=runner,
                model=model,
                adapter=adapter,
                target_decisions=per_rank_target,
                device=device,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                amp_dtype=amp_dt,
                max_wave_steps=cfg.rollout_max_wave_steps,
                max_consecutive_rejected=cfg.rollout_max_consecutive_rejected,
                diag_sample_frac=float(cfg.diag_sample_frac),
                diag_rng_seed=cfg.seed + rank * 1_000_003 + it * 7919,
                calib=False,
            )
            _maybe_cuda_sync(device, True)
            rollout_wall_s = time.perf_counter() - t_r0
            assert batch is not None

            _maybe_cuda_sync(device, True)
            t_u0 = time.perf_counter()
            upd = ppo_update_step(
                model=model,
                optimizer=optimizer,
                batch=batch,
                adapter=adapter,
                cfg=cfg,
                device=device,
                rank=rank,
                world_size=world_size,
                iteration=it,
            )
            _maybe_cuda_sync(device, True)
            update_wall_s = time.perf_counter() - t_u0

            raw_timing = batch.stats.get("timing", {}) or {}
            env_step_s = float(raw_timing.get("env_step", 0.0))
            obs_encode_s = float(raw_timing.get("obs_encode", 0.0))
            inference_s = float(raw_timing.get("inference", 0.0))
            rollout_other_s = max(0.0, rollout_wall_s - env_step_s - obs_encode_s - inference_s)

            backward_s = float(upd.get("t_backward", 0.0))
            optimizer_s = float(upd.get("t_optimizer", 0.0))
            ddp_sync_s = float(upd.get("t_ddp_sync", 0.0))
            update_other_s = max(0.0, update_wall_s - backward_s - optimizer_s - ddp_sync_s)

            segs_s = {
                "env_step": env_step_s,
                "obs_encode": obs_encode_s,
                "inference": inference_s,
                "rollout_other": rollout_other_s,
                "backward": backward_s,
                "optimizer": optimizer_s,
                "ddp_sync": ddp_sync_s,
                "update_other": update_other_s,
            }
            roll_s = sum(segs_s[k] for k in ROLLOUT_SEGMENTS)
            upd_s = sum(segs_s[k] for k in UPDATE_SEGMENTS)
            iter_s = roll_s + upd_s
            denom = iter_s if iter_s > 0.0 else 1.0
            segs_frac = {k: float(v / denom) for k, v in segs_s.items()}

            aligned_n = int(upd["aligned_samples_per_rank"])
            iter_decisions = aligned_n * world_size
            row = {
                "iteration": it,
                "iter_s": float(iter_s),
                "rollout_s": float(roll_s),
                "update_s": float(upd_s),
                "aligned_samples_per_rank": aligned_n,
                "iter_decisions": iter_decisions,
                "decisions_per_sec": float(iter_decisions / max(1e-6, iter_s)),
                "completed_games": float(batch.stats["completed_games"]),
                "segments_s": segs_s,
                "segments_frac": segs_frac,
            }
            per_iter.append(row)
            if rank == 0:
                print(
                    f"[profile_iter] iter={it}/{iters} total={iter_s:.2f}s "
                    f"(rollout={roll_s:.2f}s update={upd_s:.2f}s) "
                    f"fps={row['decisions_per_sec']:.0f} "
                    f"env={segs_frac['env_step']*100:.1f}% enc={segs_frac['obs_encode']*100:.1f}% "
                    f"inf={segs_frac['inference']*100:.1f}% bwd={segs_frac['backward']*100:.1f}% "
                    f"opt={segs_frac['optimizer']*100:.1f}%",
                    flush=True,
                )

        # Phase 2: One dedicated torch.profiler trace iteration (all ranks participate in lockstep)
        trace_target = min(per_rank_target, int(trace_decisions)) if int(trace_decisions) > 0 else per_rank_target
        trace_target = max(1, trace_target)
        activities = [torch.profiler.ProfilerActivity.CPU]
        activity_names = ["CPU"]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
            activity_names.append("CUDA")

        prof_ctx = (
            torch.profiler.profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            if rank == 0
            else nullcontext()
        )
        with prof_ctx as prof:
            with torch.profiler.record_function("rollout") if rank == 0 else nullcontext():
                trace_batch = collect_complete_episodes(
                    runner=runner,
                    model=model,
                    adapter=adapter,
                    target_decisions=trace_target,
                    device=device,
                    gamma=cfg.gamma,
                    gae_lambda=cfg.gae_lambda,
                    amp_dtype=amp_dt,
                    max_wave_steps=cfg.rollout_max_wave_steps,
                    max_consecutive_rejected=cfg.rollout_max_consecutive_rejected,
                    diag_sample_frac=0.0,
                    calib=False,
                )
            assert trace_batch is not None
            with torch.profiler.record_function("ppo_update") if rank == 0 else nullcontext():
                ppo_update_step(
                    model=model,
                    optimizer=optimizer,
                    batch=trace_batch,
                    adapter=adapter,
                    cfg=cfg,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    iteration=int(iters) + 1,
                )
            _maybe_cuda_sync(device, True)

        if rank != 0:
            return None

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_dir / "trace.json"
        assert prof is not None
        _export_trace_atomic(prof, trace_path)
        top_cpu_ops, top_cuda_ops = _extract_top_ops(prof, include_cuda=(device.type == "cuda"))

        steady_rows = per_iter[1:] if len(per_iter) > 1 else per_iter
        segments, total_s, rollout_s, update_s = _summarize_segments(steady_rows)
        all_segments, all_total_s, _, _ = _summarize_segments(per_iter)

        denom = total_s if total_s > 0.0 else 1.0
        rollout_frac = float(rollout_s / denom)
        update_frac = float(update_s / denom)
        steady_decisions = sum(int(r["iter_decisions"]) for r in steady_rows)
        top_seg = max(ALL_SEGMENTS, key=lambda k: segments[k]["frac"])
        top_frac = float(segments[top_seg]["frac"])
        cpu_env_frac = float(
            segments["env_step"]["frac"] + segments["obs_encode"]["frac"] + segments["rollout_other"]["frac"]
        )
        gpu_compute_frac = float(
            segments["inference"]["frac"]
            + segments["backward"]["frac"]
            + segments["optimizer"]["frac"]
            + segments["update_other"]["frac"]
        )
        phase = "rollout" if rollout_frac >= update_frac else "update"

        summary: dict[str, Any] = {
            "schema_version": 1,
            "device": str(device),
            "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": str(torch.__version__),
            "world_size": world_size,
            "per_rank_target_decisions": per_rank_target,
            "iters": int(iters),
            "steady_state_iters": [int(r["iteration"]) for r in steady_rows],
            "total_s": float(total_s),
            "mean_iter_s": float(total_s / max(1, len(steady_rows))),
            "all_iters_total_s": float(all_total_s),
            "decisions_per_sec": float(steady_decisions / max(1e-6, total_s)),
            "rollout_frac": rollout_frac,
            "update_frac": update_frac,
            "segments": segments,
            "all_iters_segments": all_segments,
            "bottleneck": {
                "top_segment": top_seg,
                "top_frac": top_frac,
                "phase": phase,
                "cpu_env_frac": cpu_env_frac,
                "gpu_compute_frac": gpu_compute_frac,
                "summary": (
                    f"top={top_seg} ({top_frac * 100:.1f}%); "
                    f"rollout={rollout_frac * 100:.1f}%, update={update_frac * 100:.1f}%; "
                    f"cpu_env={cpu_env_frac * 100:.1f}%, compute={gpu_compute_frac * 100:.1f}%"
                ),
            },
            "per_iter": per_iter,
            "torch_profiler": {
                "trace_file": "trace.json",
                "trace_decisions_per_rank": trace_target,
                "activities": activity_names,
                "top_cpu_ops": top_cpu_ops,
                "top_cuda_ops": top_cuda_ops,
            },
            "manifest": build_manifest(
                kind="profile",
                model_cfg=model_cfg,
                train_cfg=cfg,
                model=base_model,
                seedset=None,
                n_gpus=world_size if device.type == "cuda" else 0,
            ),
        }

        summary_path = out_dir / "profile_summary.json"
        write_manifest(summary_path, summary)
        print(f"[profile_iter] {summary['bottleneck']['summary']}", flush=True)
        print(f"[profile_iter] wrote {summary_path.name} and {trace_path.name}", flush=True)

        if push_run and artifact_sync.is_configured():
            rname = _remote_summary_name(out_dir)
            ok = artifact_sync.upload_file(summary_path, push_run, "diagnose", remote_name=rname)
            print(f"[profile_iter] upload {push_run}/diagnose/{rname}: {'OK' if ok else 'FAILED (kept locally)'}", flush=True)

        return summary
    finally:
        if did_init_dist and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Profile PPO rollout + update iterations (Task 5 timers + torch.profiler)")
    ap.add_argument("--model-cfg", required=True, help="Model YAML path")
    ap.add_argument("--train-cfg", required=True, help="Train YAML path")
    ap.add_argument("--iters", type=int, default=3, help="Number of clean timed iterations (>= 1)")
    ap.add_argument("--out", required=True, help="Output directory for profile_summary.json and trace.json")
    ap.add_argument(
        "--trace-decisions",
        type=int,
        default=8192,
        help="Per-rank decision cap for the 1-iter torch.profiler capture (<= 0 = full per-rank target)",
    )
    ap.add_argument("--text-emb-cache", default=None, help="Optional card_text_emb.npy cache path")
    ap.add_argument("--device", default=None, help="Override device (e.g. cpu, cuda:0)")
    ap.add_argument("--push-run", default=None, help="Upload profile_summary.json to VPS under this run (diagnose)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.iters < 1:
        raise SystemExit(f"profile_iter: --iters must be >= 1 (got {args.iters})")
    profile_iterations(
        model_cfg=ModelConfig.from_yaml(args.model_cfg),
        train_cfg=TrainConfig.from_yaml(args.train_cfg),
        out_dir=Path(args.out),
        iters=args.iters,
        trace_decisions=args.trace_decisions,
        text_emb_cache=Path(args.text_emb_cache) if args.text_emb_cache else None,
        device_override=args.device,
        push_run=args.push_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
