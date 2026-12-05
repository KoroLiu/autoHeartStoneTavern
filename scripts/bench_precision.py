#!/usr/bin/env python3
"""18M precision x compile 4-cell benchmark and numerical parity gate (Stage 2B Task 2).

Evaluates `{fp32_eager, fp32_compile, bf16_eager, bf16_compile}` from identical initial weights
under single-process or 2-GPU `torchrun` DDP, reporting:
  - cold-start (first 5 iters) and steady-state `aligned_samples_per_sec` / `collected_decisions_per_sec`
  - 400-iter amortized throughput and speedup vs `fp32_eager`
  - strict numerical parity gate (`max|ratio - 1| < 1e-4`, finite gradients, zero illegal probability,
    mean KL vs FP32 < 1e-3, P99 KL vs FP32 < 1e-2)
  - BF16 rounding-stall telemetry (arXiv:2610.41073): fraction of FP32 master elements that change vs
    fraction that still change after casting to BF16.

Usage:
  torchrun --standalone --nproc_per_node=2 scripts/bench_precision.py \
    --model-cfg configs/model_paper.yaml --train-cfg configs/ppo_stage1_paper18m.yaml \
    --iters 30 --out runs/stage2b_bench/precision_18m --push-run stage2b_bench
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import taverngym
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from autotavern_rl import artifact_sync
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import (
    TrainConfig,
    _amp_context,
    _amp_dtype,
    _is_distributed,
    _maybe_cuda_sync,
    _resolve_controlled_seats,
    _seed_everything,
    ppo_update_step,
)
from autotavern_rl.provenance import build_manifest, write_manifest

CELL_SPECS: dict[str, tuple[str, bool]] = {
    "fp32_eager": ("fp32", False),
    "fp32_compile": ("fp32", True),
    "bf16_eager": ("amp_bf16", False),
    "bf16_compile": ("amp_bf16", True),
}
AMORTIZE_ITERS = 400
COLD_START_CAP = 5


def compute_bf16_rounding_stats(
    params_before: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, float]:
    """Compare FP32 master parameter deltas against post-BF16-cast deltas (arXiv:2610.41073)."""
    raw = model.module if hasattr(model, "module") else model
    total_elems = 0
    master_changed = 0
    bf16_changed = 0
    max_abs_delta = 0.0
    for name, p in raw.named_parameters():
        if not p.requires_grad or not p.is_floating_point() or name not in params_before:
            continue
        prev = params_before[name].detach().float().cpu()
        curr = p.detach().float().cpu()
        if prev.shape != curr.shape:
            raise ValueError(f"parameter {name!r} shape mismatch: {prev.shape} vs {curr.shape}")
        n = int(curr.numel())
        total_elems += n
        diff = (curr - prev).abs()
        if n > 0:
            max_abs_delta = max(max_abs_delta, float(diff.max().item()))
        master_changed += int((curr != prev).sum().item())
        bf16_changed += int((curr.to(torch.bfloat16) != prev.to(torch.bfloat16)).sum().item())
    denom = max(1, total_elems)
    return {
        "total_elems": int(total_elems),
        "frac_master_changed": float(master_changed / denom),
        "frac_bf16_changed": float(bf16_changed / denom),
        "bf16_to_master_ratio": float(bf16_changed / master_changed) if master_changed > 0 else 1.0,
        "max_abs_delta": float(max_abs_delta),
    }


@torch.no_grad()
def _probe_outputs(
    model: torch.nn.Module,
    adapter: ObsAdapter,
    probe_f: np.ndarray,
    probe_c: np.ndarray,
    probe_m: np.ndarray,
    device: torch.device,
    amp_dt: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Evaluate model directly without extra masking so any unmasked illegal logit is caught."""
    was_training = model.training
    model.eval()
    try:
        obs = adapter.encode_batch(probe_f, probe_c, device=device)
        mask_t = torch.from_numpy(probe_m).to(device)
        with _amp_context(device, amp_dt):
            logits, val, _ = model(obs, mask_t)
        logits_f = logits.float()
        log_p = F.log_softmax(logits_f, dim=-1)
        probs = torch.exp(log_p)
        illegal_max = float(probs[~mask_t.bool()].max().item()) if bool((~mask_t.bool()).any()) else 0.0
        return log_p.cpu(), val.float().cpu(), illegal_max
    finally:
        if was_training:
            model.train()


def _kl_vs_reference(
    ref_log_p: torch.Tensor,
    cur_log_p: torch.Tensor,
    mask_np: np.ndarray,
) -> tuple[float, float]:
    m = torch.from_numpy(mask_np).bool()
    ref_p = torch.where(m, torch.exp(ref_log_p), torch.zeros_like(ref_log_p))
    diff = torch.where(m, ref_log_p - cur_log_p, torch.zeros_like(ref_log_p))
    kl = (ref_p * diff).sum(dim=-1).clamp_min(0.0).numpy()
    return float(np.mean(kl)), float(np.percentile(kl, 99))


def bench_precision_cells(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    out_dir: Path,
    *,
    cells: list[str],
    iters: int = 30,
    lr_override: float | None = None,
    device_override: str | None = None,
    push_run: str | None = None,
) -> tuple[dict[str, Any] | None, bool | None]:
    train_cfg.check_reserved()
    if int(iters) < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    bad_cells = [c for c in cells if c not in CELL_SPECS]
    if bad_cells or not cells:
        raise ValueError(f"unknown cells {bad_cells}; valid: {sorted(CELL_SPECS)}")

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
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        cuda_only = [c for c in cells if CELL_SPECS[c][0] == "amp_bf16" or CELL_SPECS[c][1]]
        if cuda_only:
            raise SystemExit(
                f"bench_precision: cells {cuda_only} require CUDA (ppo_train only enables amp_bf16/compile on CUDA)"
            )

    did_init_dist = False
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if (device.type == "cuda" and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        did_init_dist = True

    try:
        adapter = ObsAdapter(taverngym.layout())
        if _is_distributed(world_size):
            if rank == 0:
                static_meta, text_emb = load_or_build_card_tables(
                    None, use_text_emb=model_cfg.use_text_emb, text_emb_dim=model_cfg.text_emb_dim
                )
            dist.barrier()
            if rank != 0:
                static_meta, text_emb = load_or_build_card_tables(
                    None, use_text_emb=model_cfg.use_text_emb, text_emb_dim=model_cfg.text_emb_dim
                )
        else:
            static_meta, text_emb = load_or_build_card_tables(
                None, use_text_emb=model_cfg.use_text_emb, text_emb_dim=model_cfg.text_emb_dim
            )

        # Shared initial weights across all cells
        _seed_everything(train_cfg.seed)
        init_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
        init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}

        # Fixed probe batch on rank 0 for exact FP32 vs AMP output-distribution parity
        probe_f = probe_c = probe_m = None
        ref_log_p = ref_val = None
        if rank == 0:
            probe_env = taverngym.BatchEnv(n_games=4, seed=train_cfg.seed + 777, controlled=(0,), threads=1)
            p_obs = probe_env.observe()
            probe_f = p_obs["features"].copy()
            probe_c = p_obs["cards"].copy()
            probe_m = p_obs["action_mask"].copy()
            ref_log_p, ref_val, _ = _probe_outputs(init_model, adapter, probe_f, probe_c, probe_m, device, None)

        base_lr = float(lr_override) if lr_override is not None else float(train_cfg.lr)
        controlled_seats = _resolve_controlled_seats(train_cfg.mode, train_cfg.learner_seats)
        per_rank_target = math.ceil(train_cfg.target_decisions_per_iter / max(1, world_size))
        cold_n = min(COLD_START_CAP, max(0, int(iters) - 1))

        results: dict[str, Any] = {}
        for cell_name in cells:
            prec, use_compile = CELL_SPECS[cell_name]
            cfg = dataclasses.replace(
                train_cfg,
                precision=prec,
                compile=use_compile,
                allow_tf32=False,
                lr=base_lr,
                diag_sample_frac=0.0,
                timing_breakdown=False,
            )
            _seed_everything(cfg.seed + rank * 1009)
            base_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
            base_model.load_state_dict(init_state)
            optimizer = torch.optim.AdamW(base_model.parameters(), lr=cfg.lr)

            amp_dt = _amp_dtype(cfg.precision, device)
            model: torch.nn.Module = base_model
            if cfg.compile and device.type == "cuda":
                model = torch.compile(model, dynamic=True)
            if world_size > 1:
                model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

            runner = EnvRunner(
                n_games=cfg.n_games_per_rank,
                seed=cfg.seed + rank * 100_003,
                threads=cfg.threads_per_rank,
                controlled=controlled_seats,
                turn_action_caps=cfg.turn_action_caps,
            )

            iter_rows: list[dict[str, Any]] = []
            max_ratio_err = 0.0
            any_nan = False
            kl_aborts = 0
            last_rounding: dict[str, float] = {}

            for it in range(1, int(iters) + 1):
                params_before = (
                    {k: v.detach().cpu().clone() for k, v in base_model.named_parameters() if v.requires_grad}
                    if (rank == 0 and it == int(iters))
                    else None
                )
                _maybe_cuda_sync(device, True)
                t0 = time.perf_counter()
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
                    diag_sample_frac=0.0,
                    calib=False,
                )
                assert batch is not None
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
                dt = time.perf_counter() - t0

                collected_local = float(batch.stats.get("collected_decisions", len(batch.actions)))
                if _is_distributed(world_size):
                    c_t = torch.tensor([collected_local], dtype=torch.float64, device=device)
                    dist.all_reduce(c_t, op=dist.ReduceOp.SUM)
                    collected_global = int(c_t.item())
                    r_t = torch.tensor([float(upd["first_mb_ratio_max_err"])], dtype=torch.float64, device=device)
                    dist.all_reduce(r_t, op=dist.ReduceOp.MAX)
                    ratio_err = float(r_t.item())
                else:
                    collected_global = int(collected_local)
                    ratio_err = float(upd["first_mb_ratio_max_err"])

                aligned_global = int(upd["aligned_samples_per_rank"]) * world_size
                max_ratio_err = max(max_ratio_err, ratio_err)
                any_nan = any_nan or (float(upd["nan_detected"]) > 0.5)
                kl_aborts += int(float(upd["kl_aborted"]) > 0.5)
                iter_rows.append(
                    {
                        "iteration": it,
                        "iter_s": float(dt),
                        "collected_decisions": collected_global,
                        "aligned_samples": aligned_global,
                        "first_mb_ratio_max_err": ratio_err,
                    }
                )
                if params_before is not None:
                    last_rounding = compute_bf16_rounding_stats(params_before, base_model)

            if rank == 0:
                # Probe parity AFTER the timed loop using a fresh copy of initial weights wrapped with the
                # exact same precision/compile configuration (never warms up cold-start; tests compiled graph).
                assert probe_f is not None and probe_c is not None and probe_m is not None
                assert ref_log_p is not None and ref_val is not None
                probe_base = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
                probe_base.load_state_dict(init_state)
                probe_mod: torch.nn.Module = (
                    torch.compile(probe_base, dynamic=True) if (cfg.compile and device.type == "cuda") else probe_base
                )
                c_log_p, c_val, illegal_prob_max = _probe_outputs(
                    probe_mod, adapter, probe_f, probe_c, probe_m, device, amp_dt
                )
                mean_kl_vs_fp32, p99_kl_vs_fp32 = _kl_vs_reference(ref_log_p, c_log_p, probe_m)
                max_abs_v_diff = float((c_val - ref_val).abs().max().item())

                cold_rows = iter_rows[:cold_n]
                steady_rows = iter_rows[cold_n:] if cold_n < len(iter_rows) else iter_rows
                cold_s = sum(r["iter_s"] for r in cold_rows)
                steady_s = sum(r["iter_s"] for r in steady_rows)
                steady_aligned = sum(r["aligned_samples"] for r in steady_rows)
                steady_collected = sum(r["collected_decisions"] for r in steady_rows)
                steady_iter_s = steady_s / max(1, len(steady_rows))
                steady_aligned_per_iter = steady_aligned / max(1, len(steady_rows))
                rem_iters = max(0, AMORTIZE_ITERS - len(cold_rows))
                proj_total_s = cold_s + rem_iters * steady_iter_s
                proj_total_aligned = sum(r["aligned_samples"] for r in cold_rows) + rem_iters * steady_aligned_per_iter
                amort_aps = float(proj_total_aligned / max(1e-6, proj_total_s))
                parity_ok = bool(
                    max_ratio_err < 1e-4
                    and not any_nan
                    and illegal_prob_max == 0.0
                    and mean_kl_vs_fp32 < 1e-3
                    and p99_kl_vs_fp32 < 1e-2
                )
                results[cell_name] = {
                    "precision": prec,
                    "compile": use_compile,
                    "iters": int(iters),
                    "cold_start_iters": len(cold_rows),
                    "cold_start_s": float(cold_s),
                    "steady_mean_iter_s": float(steady_iter_s),
                    "steady_aligned_samples_per_sec": float(steady_aligned / max(1e-6, steady_s)),
                    "steady_collected_decisions_per_sec": float(steady_collected / max(1e-6, steady_s)),
                    "amortized_400_iter_aligned_per_sec": amort_aps,
                    "max_first_mb_ratio_err": float(max_ratio_err),
                    "any_nan": any_nan,
                    "kl_aborted_iters": kl_aborts,
                    "mean_kl_vs_fp32": float(mean_kl_vs_fp32),
                    "p99_kl_vs_fp32": float(p99_kl_vs_fp32),
                    "max_abs_v_diff_vs_fp32": float(max_abs_v_diff),
                    "illegal_prob_max": float(illegal_prob_max),
                    "parity_gate_passed": parity_ok,
                    "bf16_rounding": last_rounding,
                }
                print(
                    f"[bench_precision] {cell_name:13s}: steady={results[cell_name]['steady_aligned_samples_per_sec']:.0f} samp/s "
                    f"amort400={amort_aps:.0f} cold={cold_s:.1f}s ratio_err={max_ratio_err:.2e} "
                    f"kl_fp32={mean_kl_vs_fp32:.2e} gate={'PASS' if parity_ok else 'FAIL'}",
                    flush=True,
                )

            if _is_distributed(world_size):
                dist.barrier()

        if rank != 0:
            return None, None

        base_aps = results.get("fp32_eager", {}).get("amortized_400_iter_aligned_per_sec")
        if base_aps and base_aps > 0:
            for c in results.values():
                c["speedup_vs_fp32_eager"] = float(c["amortized_400_iter_aligned_per_sec"] / base_aps)

        report = {
            "schema_version": 1,
            "device": str(device),
            "cuda_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": str(torch.__version__),
            "world_size": world_size,
            "lr": base_lr,
            "cells": results,
            "manifest": build_manifest(
                kind="bench_precision",
                model_cfg=model_cfg,
                train_cfg=train_cfg,
                model=init_model,
                seedset=None,
                n_gpus=world_size if device.type == "cuda" else 0,
            ),
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "precision_bench.json"
        write_manifest(out_path, report)
        print(f"[bench_precision] wrote {out_path.name}", flush=True)

        upload_ok: bool | None = None
        if push_run:
            if not artifact_sync.is_configured():
                print(
                    f"[bench_precision] ERROR: --push-run {push_run!r} requested but VPS upload is not configured",
                    file=sys.stderr,
                    flush=True,
                )
                upload_ok = False
            else:
                upload_ok = bool(artifact_sync.upload_file(out_path, push_run, "diagnose", remote_name="precision_bench.json"))
                print(
                    f"[bench_precision] upload {push_run}/diagnose/precision_bench.json: {'OK' if upload_ok else 'FAILED'}",
                    flush=True,
                )
        return report, upload_ok
    finally:
        if did_init_dist and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="18M precision x compile 4-cell benchmark and parity gate")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--train-cfg", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--cells", default="fp32_eager,fp32_compile,bf16_eager,bf16_compile")
    ap.add_argument("--lr", type=float, default=None, help="Optional LR override (e.g. warmup LR 1.5e-5)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--push-run", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    report, upload_ok = bench_precision_cells(
        model_cfg=ModelConfig.from_yaml(args.model_cfg),
        train_cfg=TrainConfig.from_yaml(args.train_cfg),
        out_dir=Path(args.out),
        cells=cells,
        iters=args.iters,
        lr_override=args.lr,
        device_override=args.device,
        push_run=args.push_run,
    )
    if report is not None and any(not c.get("parity_gate_passed", False) for c in report.get("cells", {}).values()):
        return 2
    if args.push_run and report is not None and not upload_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
