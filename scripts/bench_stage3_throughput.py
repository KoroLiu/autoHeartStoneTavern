#!/usr/bin/env python3
"""Stage 3 (Patch 37.2) throughput, VRAM utilization, and numerical stability benchmarker.

Compares legacy Stage 2 `wave_complete` (32 games/rank, micro_batch=512, FP32) against
Stage 3 `fixed_step` high-concurrency configurations (`256-512 games/rank x 256 steps`,
`micro_batch=2048-4096`, `FP32+TF32` vs `BF16`, optional `torch.compile`) on 1-GPU or
4-GPU `torchrun` DDP from identical initial weights and real 37.2 `card_text_emb`.

Usage (node01 4x RTX 4090):
  torchrun --standalone --nproc_per_node=4 scripts/bench_stage3_throughput.py \
    --model-cfg configs/model_paper.yaml \
    --text-emb-cache "$AUTOTAVERN_ROOT/data/card_text_emb_37_2.npy" \
    --iters 8 --warmup 2 --threads-per-rank 8 \
    --out "$AUTOTAVERN_ROOT/runs/stage3_bench_m1b"
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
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

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import DEFAULT_PATCH_37_2_PRESET, EnvRunner
from autotavern_rl.episode_buffer import FixedStepRolloutCollector, collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import (
    TrainConfig,
    _amp_context,
    _amp_dtype,
    _is_distributed,
    _maybe_cuda_sync,
    _seed_everything,
    ppo_update_step,
)
from autotavern_rl.provenance import build_manifest, text_emb_report, write_manifest

_STAGE_DECISIONS = 310_000_000.0  # Paper Table 7 single-stage budget


@dataclass(frozen=True)
class BenchCell:
    name: str
    rollout_mode: str  # "wave_complete" or "fixed_step"
    n_games_per_rank: int
    rollout_steps: int
    target_decisions_per_rank: int  # used only when rollout_mode == "wave_complete"
    minibatch_size: int
    micro_batch_size: int
    precision: str  # "fp32" or "amp_bf16"
    allow_tf32: bool
    compile: bool = False


DEFAULT_CELLS: dict[str, BenchCell] = {
    "legacy_fp32_wave32": BenchCell(
        name="legacy_fp32_wave32",
        rollout_mode="wave_complete",
        n_games_per_rank=32,
        rollout_steps=256,
        target_decisions_per_rank=16384,
        minibatch_size=8192,
        micro_batch_size=512,
        precision="fp32",
        allow_tf32=False,
        compile=False,
    ),
    "s3_tf32_fs256_mb2048": BenchCell(
        name="s3_tf32_fs256_mb2048",
        rollout_mode="fixed_step",
        n_games_per_rank=256,
        rollout_steps=256,
        target_decisions_per_rank=65536,
        minibatch_size=16384,
        micro_batch_size=2048,
        precision="fp32",
        allow_tf32=True,
        compile=False,
    ),
    "s3_bf16_fs256_mb2048": BenchCell(
        name="s3_bf16_fs256_mb2048",
        rollout_mode="fixed_step",
        n_games_per_rank=256,
        rollout_steps=256,
        target_decisions_per_rank=65536,
        minibatch_size=16384,
        micro_batch_size=2048,
        precision="amp_bf16",
        allow_tf32=True,
        compile=False,
    ),
    "s3_bf16_fs512_mb4096": BenchCell(
        name="s3_bf16_fs512_mb4096",
        rollout_mode="fixed_step",
        n_games_per_rank=512,
        rollout_steps=256,
        target_decisions_per_rank=131072,
        minibatch_size=32768,
        micro_batch_size=4096,
        precision="amp_bf16",
        allow_tf32=True,
        compile=False,
    ),
    "s3_tf32_fs512_mb2048": BenchCell(
        name="s3_tf32_fs512_mb2048",
        rollout_mode="fixed_step",
        n_games_per_rank=512,
        rollout_steps=256,
        target_decisions_per_rank=131072,
        minibatch_size=32768,
        micro_batch_size=2048,
        precision="fp32",
        allow_tf32=True,
        compile=False,
    ),
    "s3_bf16_compile_fs256_mb2048": BenchCell(
        name="s3_bf16_compile_fs256_mb2048",
        rollout_mode="fixed_step",
        n_games_per_rank=256,
        rollout_steps=256,
        target_decisions_per_rank=65536,
        minibatch_size=16384,
        micro_batch_size=2048,
        precision="amp_bf16",
        allow_tf32=True,
        compile=True,
    ),
}


def _bf16_rounding_stats(
    params_before: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
) -> dict[str, float | int]:
    raw = model.module if hasattr(model, "module") else model
    total_elems = 0
    master_changed = 0
    bf16_changed = 0
    for name, p in raw.named_parameters():
        if not p.requires_grad or not p.is_floating_point() or name not in params_before:
            continue
        prev = params_before[name].detach().float().cpu()
        curr = p.detach().float().cpu()
        total_elems += int(curr.numel())
        master_changed += int((curr != prev).sum().item())
        bf16_changed += int((curr.to(torch.bfloat16) != prev.to(torch.bfloat16)).sum().item())
    return {
        "master_changed": int(master_changed),
        "frac_master_changed": float(master_changed / max(1, total_elems)),
        "frac_bf16_changed": float(bf16_changed / max(1, total_elems)),
        "bf16_to_master_ratio": float(bf16_changed / master_changed) if master_changed > 0 else 0.0,
    }


def _collect_multiphase_probe(preset: str | None, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a diverse probe batch spanning Turn-1, mid-game, and late-game 37.2 states."""
    runner = EnvRunner(n_games=24, seed=seed + 999, threads=2, controlled=(0,), preset=preset)
    env = runner.make_wave_env()
    feats_list: list[np.ndarray] = []
    cards_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    capture_steps = {0, 15, 40}
    for step_i in range(41):
        obs = env.observe()
        if step_i in capture_steps:
            valid = np.asarray(obs["ready"], dtype=bool) & np.asarray(obs["action_mask"], dtype=bool).any(axis=1)
            if bool(valid.any()):
                feats_list.append(obs["features"][valid].copy())
                cards_list.append(obs["cards"][valid].copy())
                masks_list.append(obs["action_mask"][valid].copy())
        if step_i < 40:
            acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in obs["action_mask"]]
            env.step(acts)
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(cards_list, axis=0),
        np.concatenate(masks_list, axis=0),
    )


@torch.no_grad()
def _eval_probe(
    model: torch.nn.Module,
    adapter: ObsAdapter,
    probe_f: np.ndarray,
    probe_c: np.ndarray,
    probe_m: np.ndarray,
    device: torch.device,
    amp_dt: torch.dtype | None,
) -> tuple[torch.Tensor, float, bool]:
    """Evaluate through the actual candidate execution path (including torch.compile if active)."""
    raw = model.module if hasattr(model, "module") else model
    was_training = raw.training
    model.eval()
    try:
        batch = adapter.encode_batch(probe_f, probe_c, device=device)
        mask_t = torch.from_numpy(probe_m).to(device)
        with _amp_context(device, amp_dt):
            logits, values, _ = model(batch, mask_t)
        logits_f = logits.float()
        finite = bool(torch.isfinite(logits_f).all() and torch.isfinite(values.float()).all())
        if not finite:
            return logits_f.cpu(), float("nan"), False
        probs = F.softmax(logits_f, dim=-1)
        illegal = probs.masked_fill(mask_t, 0.0)
        max_illegal = float(illegal.max().item()) if illegal.numel() > 0 else 0.0
        return logits_f.cpu(), max_illegal, True
    finally:
        if was_training:
            model.train()


def _finite_float(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def evaluate_gate(row: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not bool(row.get("all_finite", False)):
        reasons.append("non_finite_outputs_or_grads")

    max_illegal = _finite_float(row.get("max_illegal_prob"))
    if max_illegal is None or max_illegal > 0.0:
        reasons.append(f"illegal_prob={row.get('max_illegal_prob')!r}>0")

    mean_kl = _finite_float(row.get("mean_kl_vs_fp32"))
    p99_kl = _finite_float(row.get("p99_kl_vs_fp32"))
    if mean_kl is None or mean_kl >= 1e-3:
        reasons.append(f"mean_kl_vs_fp32={row.get('mean_kl_vs_fp32')!r}>=1e-3")
    if p99_kl is None or p99_kl >= 1e-2:
        reasons.append(f"p99_kl_vs_fp32={row.get('p99_kl_vs_fp32')!r}>=1e-2")

    ratio_err = _finite_float(row.get("max_first_mb_ratio_err"))
    is_low_prec = row.get("precision") == "amp_bf16" or bool(row.get("allow_tf32", False))
    if ratio_err is None:
        reasons.append("non_finite_first_mb_ratio_err")
    elif not is_low_prec:
        if ratio_err >= 1e-4:
            reasons.append(f"first_mb_ratio_max_err={ratio_err:.2e}>=1e-4")
    else:
        # Stage 3 blueprint §3: low-precision (TF32/BF16) passes either strict <1e-4 ratio OR
        # (<1e-2 ratio AND ultra-tight KL parity mean_kl < 1e-5, p99_kl < 1e-4).
        strict_ok = ratio_err < 1e-4
        kl_backed_ok = (
            ratio_err < 1e-2
            and mean_kl is not None
            and mean_kl < 1e-5
            and p99_kl is not None
            and p99_kl < 1e-4
        )
        if not (strict_ok or kl_backed_ok):
            reasons.append(
                f"low_prec_parity_failed(ratio_err={ratio_err:.2e}, mean_kl={mean_kl}, p99_kl={p99_kl})"
            )

    master_changed = int(row.get("master_changed", 0) or 0)
    opt_steps = int(row.get("total_opt_steps", 0) or 0)
    if opt_steps <= 0 or master_changed <= 0:
        reasons.append(f"zero_parameter_updates(opt_steps={opt_steps}, master_changed={master_changed})")

    bf16_ratio = _finite_float(row.get("bf16_to_master_ratio"))
    if row.get("precision") == "amp_bf16" and (bf16_ratio is None or bf16_ratio < 0.50):
        reasons.append(f"bf16_rounding_stall={row.get('bf16_to_master_ratio')!r}<0.50")

    return len(reasons) == 0, reasons


def run_cell(
    cell: BenchCell,
    *,
    model_cfg: ModelConfig,
    static_meta: np.ndarray,
    text_emb: np.ndarray,
    init_state: dict[str, torch.Tensor],
    adapter: ObsAdapter,
    probe_f: np.ndarray,
    probe_c: np.ndarray,
    probe_m: np.ndarray,
    ref_logits: torch.Tensor,
    device: torch.device,
    rank: int,
    world_size: int,
    iters: int,
    warmup: int,
    threads_per_rank: int,
    env_preset: str | None,
    seed: int,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cell.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cell.allow_tf32)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    _seed_everything(seed + rank * 1009)
    base_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
    base_model.load_state_dict(copy.deepcopy(init_state), strict=True)
    amp_dt = _amp_dtype(cell.precision, device)

    params_before = {
        name: p.detach().float().cpu().clone()
        for name, p in base_model.named_parameters()
        if p.requires_grad and p.is_floating_point()
    }

    cand_exec_model: torch.nn.Module = base_model
    if cell.compile and device.type == "cuda":
        cand_exec_model = torch.compile(base_model, dynamic=True)

    # Probe exact logit drift through the actual candidate execution path (post-compile) before updates
    cand_logits, max_illegal, probe_finite = _eval_probe(
        cand_exec_model, adapter, probe_f, probe_c, probe_m, device, amp_dt
    )
    all_finite = bool(probe_finite)
    if probe_finite:
        probe_mask_t = torch.from_numpy(probe_m)
        kl_vec, _, _ = EntityTransformerPolicy.masked_kl_divergence(ref_logits, cand_logits, probe_mask_t)
        mean_kl = float(kl_vec.mean().item())
        p99_kl = float(torch.quantile(kl_vec, 0.99).item()) if kl_vec.numel() > 0 else 0.0
        if not (math.isfinite(mean_kl) and math.isfinite(p99_kl)):
            all_finite = False
    else:
        mean_kl = float("nan")
        p99_kl = float("nan")

    model: torch.nn.Module = cand_exec_model
    if _is_distributed(world_size):
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    optimizer = torch.optim.AdamW(base_model.parameters(), lr=3e-4)
    runner = EnvRunner(
        n_games=cell.n_games_per_rank,
        seed=seed + rank * 100_003,
        threads=threads_per_rank,
        controlled=(0,),
        preset=env_preset,
    )
    collector = FixedStepRolloutCollector(runner, controlled=(0,)) if cell.rollout_mode == "fixed_step" else None
    tcfg = TrainConfig(
        seed=seed,
        n_games_per_rank=cell.n_games_per_rank,
        threads_per_rank=threads_per_rank,
        target_decisions_per_iter=cell.target_decisions_per_rank * world_size,
        minibatch_size=cell.minibatch_size,
        micro_batch_size=cell.micro_batch_size,
        epochs=1,
        precision=cell.precision,
        allow_tf32=cell.allow_tf32,
        compile=cell.compile,
        env_preset=env_preset,
        rollout_mode=cell.rollout_mode,
        rollout_steps=cell.rollout_steps,
    )

    steady_dec = 0.0
    steady_s = 0.0
    steady_roll_s = 0.0
    steady_upd_s = 0.0
    max_ratio_err = 0.0
    total_opt_steps = 0

    for it in range(1, iters + 1):
        _maybe_cuda_sync(device, True)
        t0 = time.perf_counter()
        if collector is not None:
            batch = collector.collect(
                model=model,
                adapter=adapter,
                rollout_steps=cell.rollout_steps,
                device=device,
                gamma=tcfg.gamma,
                gae_lambda=tcfg.gae_lambda,
                amp_dtype=amp_dt,
            )
        else:
            batch = collect_complete_episodes(
                runner=runner,
                model=model,
                adapter=adapter,
                target_decisions=cell.target_decisions_per_rank,
                device=device,
                gamma=tcfg.gamma,
                gae_lambda=tcfg.gae_lambda,
                amp_dtype=amp_dt,
            )
        has_batch = 1 if (batch is not None and len(batch.actions) > 0) else 0
        if _is_distributed(world_size):
            hb_t = torch.tensor([has_batch], dtype=torch.int64, device=device)
            dist.all_reduce(hb_t, op=dist.ReduceOp.MIN)
            all_have_batch = int(hb_t.item()) > 0
        else:
            all_have_batch = has_batch > 0
        if not all_have_batch:
            raise RuntimeError(f"Empty rollout batch encountered on at least one rank at iter {it}")
        assert batch is not None

        _maybe_cuda_sync(device, True)
        t1 = time.perf_counter()

        upd = ppo_update_step(
            model=model,
            optimizer=optimizer,
            batch=batch,
            adapter=adapter,
            cfg=tcfg,
            device=device,
            rank=rank,
            world_size=world_size,
            iteration=it,
        )
        _maybe_cuda_sync(device, True)
        t2 = time.perf_counter()

        iter_dec = float(upd["aligned_samples_per_rank"]) * world_size
        total_opt_steps += int(round(float(upd.get("opt_steps", 0.0))))
        r_err = float(upd["first_mb_ratio_max_err"])
        grad_norm = float(upd.get("grad_norm", 0.0))
        nan_detected = float(upd.get("nan_detected", 0.0)) > 0.5
        if (
            nan_detected
            or not (
                math.isfinite(r_err)
                and math.isfinite(upd["policy_loss"])
                and math.isfinite(upd["value_loss"])
                and math.isfinite(grad_norm)
            )
        ):
            all_finite = False
        else:
            max_ratio_err = max(max_ratio_err, r_err)
        if it > warmup:
            steady_dec += iter_dec
            steady_roll_s += t1 - t0
            steady_upd_s += t2 - t1
            steady_s += t2 - t0

    # Post-update probe through the actual candidate execution path vs fresh FP32 reference of updated weights
    post_logits, post_illegal, post_finite = _eval_probe(
        cand_exec_model, adapter, probe_f, probe_c, probe_m, device, amp_dt
    )
    if not post_finite or not math.isfinite(post_illegal):
        all_finite = False
    else:
        max_illegal = max(max_illegal, post_illegal) if math.isfinite(max_illegal) else float("nan")
        if device.type == "cuda":
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            post_ref_logits, _, post_ref_finite = _eval_probe(
                base_model, adapter, probe_f, probe_c, probe_m, device, amp_dt=None
            )
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            torch.backends.cudnn.allow_tf32 = prev_tf32
        else:
            post_ref_logits, _, post_ref_finite = _eval_probe(
                base_model, adapter, probe_f, probe_c, probe_m, device, amp_dt=None
            )
        if not post_ref_finite:
            all_finite = False
        else:
            post_kl, _, _ = EntityTransformerPolicy.masked_kl_divergence(
                post_ref_logits, post_logits, torch.from_numpy(probe_m)
            )
            p_mean_kl = float(post_kl.mean().item())
            p_p99_kl = float(torch.quantile(post_kl, 0.99).item()) if post_kl.numel() > 0 else 0.0
            if not (math.isfinite(p_mean_kl) and math.isfinite(p_p99_kl)):
                all_finite = False
            elif math.isfinite(mean_kl) and math.isfinite(p99_kl):
                mean_kl = max(mean_kl, p_mean_kl)
                p99_kl = max(p99_kl, p_p99_kl)

    bf16_stats = _bf16_rounding_stats(params_before, base_model)
    master_changed = int(bf16_stats["master_changed"])
    bf16_ratio = float(bf16_stats["bf16_to_master_ratio"])

    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0
    total_vram_mib = (
        float(torch.cuda.get_device_properties(device).total_memory / (1024.0**2)) if device.type == "cuda" else 0.0
    )

    if _is_distributed(world_size):
        # Reduce worst-case timing & gate metrics across ALL ranks so rank 0 never hides a failing peer
        max_vec = torch.tensor(
            [
                steady_s,
                steady_roll_s,
                steady_upd_s,
                peak_vram_mib,
                max_ratio_err if math.isfinite(max_ratio_err) else 1e9,
                max_illegal if math.isfinite(max_illegal) else 1e9,
                mean_kl if math.isfinite(mean_kl) else 1e9,
                p99_kl if math.isfinite(p99_kl) else 1e9,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(max_vec, op=dist.ReduceOp.MAX)
        steady_s, steady_roll_s, steady_upd_s, peak_vram_mib, max_ratio_err, max_illegal, mean_kl, p99_kl = [
            float(x) for x in max_vec.tolist()
        ]
        min_vec = torch.tensor(
            [
                1.0 if all_finite else 0.0,
                float(master_changed),
                float(total_opt_steps),
                bf16_ratio if math.isfinite(bf16_ratio) else 0.0,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(min_vec, op=dist.ReduceOp.MIN)
        all_finite = bool(min_vec[0].item() > 0.5)
        master_changed = int(min_vec[1].item())
        total_opt_steps = int(min_vec[2].item())
        bf16_ratio = float(min_vec[3].item())

    steady_iters = max(1, iters - warmup)
    dps = steady_dec / max(1e-6, steady_s)
    dec_per_hour = dps * 3600.0
    row: dict[str, Any] = {
        "cell": cell.name,
        "rollout_mode": cell.rollout_mode,
        "n_games_per_rank": cell.n_games_per_rank,
        "rollout_steps": cell.rollout_steps if cell.rollout_mode == "fixed_step" else None,
        "micro_batch_size": cell.micro_batch_size,
        "minibatch_size": cell.minibatch_size,
        "precision": cell.precision,
        "allow_tf32": cell.allow_tf32,
        "compile": cell.compile,
        "world_size": world_size,
        "steady_iters": steady_iters,
        "steady_decisions_per_iter": round(steady_dec / steady_iters, 1),
        "steady_rollout_s_per_iter": round(steady_roll_s / steady_iters, 3),
        "steady_update_s_per_iter": round(steady_upd_s / steady_iters, 3),
        "steady_decisions_per_sec": round(dps, 1),
        "est_decisions_per_hour": round(dec_per_hour, 0),
        "est_hours_per_310m_stage": round(_STAGE_DECISIONS / max(1.0, dec_per_hour), 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "peak_vram_pct": round(100.0 * peak_vram_mib / total_vram_mib, 1) if total_vram_mib > 0 else 0.0,
        "mean_kl_vs_fp32": mean_kl,
        "p99_kl_vs_fp32": p99_kl,
        "max_illegal_prob": max_illegal,
        "max_first_mb_ratio_err": max_ratio_err,
        "strict_1e4_ratio_pass": bool(math.isfinite(max_ratio_err) and max_ratio_err < 1e-4),
        "total_opt_steps": total_opt_steps,
        "master_changed": master_changed,
        "bf16_to_master_ratio": round(bf16_ratio, 4),
        "all_finite": all_finite,
    }
    passed, reasons = evaluate_gate(row)
    row["gate_passed"] = passed
    row["gate_reasons"] = reasons
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3 (37.2) throughput & precision stability benchmark")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument(
        "--allow-zero-text-emb",
        action="store_true",
        help="Allow running without a verified real card_text_emb.npy (testing only)",
    )
    ap.add_argument(
        "--cells",
        default="legacy_fp32_wave32,s3_tf32_fs256_mb2048,s3_bf16_fs256_mb2048,s3_bf16_fs512_mb4096",
        help="Comma-separated cell names from DEFAULT_CELLS",
    )
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads-per-rank", type=int, default=8)
    ap.add_argument("--preset", default=DEFAULT_PATCH_37_2_PRESET)
    ap.add_argument("--seed", type=int, default=2026372)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="Output directory for bench_summary.json")
    args = ap.parse_args(argv)

    if args.warmup >= args.iters:
        raise SystemExit(f"--warmup ({args.warmup}) must be < --iters ({args.iters})")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    did_init = False
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if (device.type == "cuda" and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        did_init = True

    try:
        model_cfg = ModelConfig.from_yaml(args.model_cfg)
        adapter = ObsAdapter(taverngym.layout())
        strict_emb = bool(model_cfg.use_text_emb and not args.allow_zero_text_emb)
        if strict_emb and not args.text_emb_cache:
            raise SystemExit(
                "Benchmark with use_text_emb=True requires --text-emb-cache <card_text_emb_37_2.npy> "
                "(or pass --allow-zero-text-emb for synthetic tests)."
            )
        static_meta, text_emb = load_or_build_card_tables(
            cache_path=args.text_emb_cache,
            use_text_emb=model_cfg.use_text_emb and not args.allow_zero_text_emb,
            text_emb_dim=model_cfg.text_emb_dim,
            strict=strict_emb,
            allow_build=False,
        )

        _seed_everything(args.seed)
        ref_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
        init_state = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}
        emb_audit = text_emb_report(ref_model)

        preset = args.preset if args.preset and args.preset.lower() != "none" else None
        probe_f, probe_c, probe_m = _collect_multiphase_probe(preset, args.seed)

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        ref_logits, _, ref_ok = _eval_probe(ref_model, adapter, probe_f, probe_c, probe_m, device, amp_dt=None)
        if not ref_ok:
            raise RuntimeError("FP32 reference model produced non-finite probe logits")

        cell_names = [c.strip() for c in args.cells.split(",") if c.strip()]
        for cname in cell_names:
            if cname not in DEFAULT_CELLS:
                raise SystemExit(f"Unknown cell {cname!r}; valid: {sorted(DEFAULT_CELLS)}")

        rows: list[dict[str, Any]] = []
        for cname in cell_names:
            cell = DEFAULT_CELLS[cname]
            if rank == 0:
                print(f"[bench_stage3] Running cell: {cname} ...", flush=True)
            row = run_cell(
                cell,
                model_cfg=model_cfg,
                static_meta=static_meta,
                text_emb=text_emb,
                init_state=init_state,
                adapter=adapter,
                probe_f=probe_f,
                probe_c=probe_c,
                probe_m=probe_m,
                ref_logits=ref_logits,
                device=device,
                rank=rank,
                world_size=world_size,
                iters=args.iters,
                warmup=args.warmup,
                threads_per_rank=args.threads_per_rank,
                env_preset=preset,
                seed=args.seed,
            )
            rows.append(row)
            if rank == 0:
                print(json.dumps(row, ensure_ascii=False), flush=True)

        if rank == 0:
            legacy_row = next((r for r in rows if r["cell"] == "legacy_fp32_wave32"), None)
            base_dps = legacy_row["steady_decisions_per_sec"] if legacy_row is not None else None
            for r in rows:
                r["speedup_vs_legacy"] = (
                    round(r["steady_decisions_per_sec"] / max(1e-6, base_dps), 2)
                    if base_dps is not None
                    else None
                )
            passing = [r for r in rows if r["gate_passed"]]
            winner = max(passing, key=lambda r: r["steady_decisions_per_sec"]) if passing else None
            summary = {
                "world_size": world_size,
                "preset": preset,
                "probe_states": int(probe_f.shape[0]),
                "text_emb": emb_audit,
                "results": rows,
                "recommended": winner,
                "manifest": build_manifest(
                    kind="bench_stage3_throughput",
                    model_cfg=model_cfg,
                    train_cfg=None,
                    model=ref_model,
                    seedset=args.seed,
                    n_gpus=world_size if device.type == "cuda" else 0,
                    extra={"preset": preset, "cells": cell_names},
                ),
            }
            print("\n=== Stage 3 Benchmark Summary ===", flush=True)
            print(json.dumps({"results": rows, "recommended": winner}, indent=2, ensure_ascii=False), flush=True)
            if args.out:
                out_dir = Path(args.out)
                out_dir.mkdir(parents=True, exist_ok=True)
                write_manifest(out_dir / "bench_summary.json", summary)
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
