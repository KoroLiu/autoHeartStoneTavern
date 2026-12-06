#!/usr/bin/env python3
"""Build a Stage 2C (R2C) calibrated opponent library with hidden-counter stats & optional policy trajectories.

Combines:
1. Engine-bot trajectories (`collect_entries(..., include_stats=True)`)
2. Optional strong non-held-out policy trajectories (`collect_policy_entries(...)`, e.g. Stage 2B Run 1 milestones)

Guarantees:
- Strict HELD_OUT name and SHA-256 rejection (zero exam contamination).
- Disjoint `source_seed` ranges between bot and policy games, and 0-overlap 80/20 `source_seed` split
  into `r2c_train.jsonl.gz` (split="train") and `r2c_exam.jsonl.gz` (split="exam").
- Bot-anchored T1..T4 curves (`--reference-curves` to reuse R1-v0's exact ruler, or computed from bot
  entries alone so adding stronger policy boards improves high-tier pool diversity without drifting T1..T4).
- Allowlisted metadata only (basenames + SHA-256 digests, never machine-specific paths).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch

from autotavern_rl.checkpoint import _sha256_file
from autotavern_rl.opponent_library import (
    _assert_allowed_library_ckpt,
    collect_entries,
    collect_policy_entries,
    group_by_turn,
    load_tier_curves,
    relative_ladder_curves,
    save_library,
    split_train_exam,
    write_relative_curves,
)

DEFAULT_BOT_SEED_BASE = 7_500_000
DEFAULT_POLICY_SEED_BASE = 7_800_000


def _scale_coverage_summary(
    entries: Sequence[dict[str, Any]],
    curves: dict[str, dict[int, float]],
    tiers: Sequence[str] = ("T1", "T2", "T3", "T4"),
) -> dict[str, dict[str, float]]:
    """Estimate fraction of turn-buckets whose median entry scales within [0.5, 2.0] for each tier."""
    by_turn = group_by_turn(entries)  # type: ignore[arg-type]
    out: dict[str, dict[str, float]] = {}
    for tier in tiers:
        curve = curves.get(tier)
        if not curve:
            continue
        in_band = 0
        total = 0
        for turn, target in sorted(curve.items()):
            bucket = by_turn.get(int(turn))
            if not bucket or target <= 0.0:
                continue
            for e in bucket:
                s = float(e.get("board_stats", 0))
                if s <= 0.0:
                    continue
                ratio = float(target) / s
                total += 1
                if 0.5 <= ratio <= 2.0:
                    in_band += 1
        out[tier] = {
            "entries_checked": float(total),
            "frac_raw_scale_in_0p5_to_2p0": float(in_band / total) if total > 0 else 0.0,
        }
    return out


def build_stage2c_library(
    *,
    out_dir: Path,
    bot_games: int = 1500,
    bot_seed_base: int = DEFAULT_BOT_SEED_BASE,
    policy_ckpts: Sequence[Path] = (),
    policy_games: int = 500,
    policy_seed_base: int = DEFAULT_POLICY_SEED_BASE,
    reference_curves: Path | None = None,
    exam_frac: float = 0.2,
    max_turn: int = 15,
    threads: int = 8,
    device: str = "cpu",
    blocked_sha256: Sequence[str] = (),
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bot_games < 0 or policy_games < 0:
        raise ValueError("bot_games and policy_games must be >= 0")
    if bot_games == 0 and (not policy_ckpts or policy_games == 0):
        raise ValueError("Must collect at least one of bot_games > 0 or (policy_ckpts with policy_games > 0)")
    if bot_games == 0 and reference_curves is None:
        raise ValueError("reference_curves is required when bot_games == 0 so T1..T4 stays anchored to engine bots")

    # Ensure bot and policy seed ranges cannot overlap
    if bot_games > 0 and policy_ckpts and policy_games > 0:
        bot_lo, bot_hi = int(bot_seed_base), int(bot_seed_base) + int(bot_games) - 1
        pol_lo, pol_hi = int(policy_seed_base), int(policy_seed_base) + int(policy_games) - 1
        if not (bot_hi < pol_lo or pol_hi < bot_lo):
            raise ValueError(
                f"bot seed range [{bot_lo}, {bot_hi}] overlaps policy seed range [{pol_lo}, {pol_hi}]"
            )

    ckpt_paths = [Path(p) for p in policy_ckpts]
    ckpt_sha_map: dict[str, str] = {}
    for p in ckpt_paths:
        _assert_allowed_library_ckpt(p, blocked_sha256=blocked_sha256)
        sha = _sha256_file(p).lower()
        if p.name in ckpt_sha_map and ckpt_sha_map[p.name] != sha:
            raise ValueError(
                f"Duplicate policy checkpoint basename {p.name!r} with differing sha256 "
                f"({ckpt_sha_map[p.name][:12]} vs {sha[:12]}); rename checkpoints uniquely before building"
            )
        ckpt_sha_map[p.name] = sha

    bot_entries: list[dict[str, Any]] = []
    if bot_games > 0:
        bot_entries = list(
            collect_entries(
                n_games=int(bot_games),
                seed_base=int(bot_seed_base),
                threads=int(threads),
                max_turn=int(max_turn),
                include_stats=True,
            )
        )
        for e in bot_entries:
            e["source_kind"] = "engine_bot"

    policy_entries: list[dict[str, Any]] = []
    if ckpt_paths and policy_games > 0:
        policy_entries = list(
            collect_policy_entries(
                ckpt_paths,
                n_games=int(policy_games),
                seed_base=int(policy_seed_base),
                threads=int(threads),
                max_turn=int(max_turn),
                device=device,
                blocked_sha256=blocked_sha256,
            )
        )
        for e in policy_entries:
            e["source_kind"] = "policy"

    all_entries = bot_entries + policy_entries
    if not all_entries:
        raise RuntimeError("No library entries collected")

    train_entries, exam_entries = split_train_exam(all_entries, exam_frac=float(exam_frac))  # type: ignore[arg-type]
    train_seeds = {int(e["source_seed"]) for e in train_entries}
    exam_seeds = {int(e["source_seed"]) for e in exam_entries}
    overlap = train_seeds & exam_seeds
    if overlap:
        raise RuntimeError(f"Train/exam source_seed overlap detected: {len(overlap)} seeds")

    meta_base: dict[str, Any] = {
        "library": "R2C",
        "source": "mixed_bot_policy" if (bot_entries and policy_entries) else ("policy" if policy_entries else "engine_bots"),
        "include_stats": True,
        "max_turn": int(max_turn),
        "bot_games": int(bot_games),
        "bot_seed_base": int(bot_seed_base),
        "policy_games": int(policy_games) if ckpt_paths else 0,
        "policy_seed_base": int(policy_seed_base) if ckpt_paths else None,
        "source_ckpts": sorted(ckpt_sha_map.keys()),
        "source_ckpt_sha256": ckpt_sha_map,
        "exam_frac": float(exam_frac),
    }

    train_path = out_dir / "r2c_train.jsonl.gz"
    exam_path = out_dir / "r2c_exam.jsonl.gz"
    curves_path = out_dir / "curves_sim_bot_relative.json"

    save_library(train_path, train_entries, {**meta_base, "split": "train"})
    save_library(exam_path, exam_entries, {**meta_base, "split": "exam"})

    if reference_curves is not None:
        ref_p = Path(reference_curves)
        if not ref_p.is_file():
            raise FileNotFoundError(f"reference_curves not found: {ref_p}")
        curves, _ = load_tier_curves(ref_p)
        if ref_p.resolve() != curves_path.resolve():
            shutil.copyfile(ref_p, curves_path)
        curve_anchor = f"reference:{ref_p.name}"
    else:
        # Calibrate curves strictly from train-split engine-bot entries (never exam entries!)
        train_bot_entries = [e for e in train_entries if e.get("source_kind") == "engine_bot"]
        if not train_bot_entries:
            raise ValueError(
                "Train split has zero engine-bot entries; increase --bot-games or pass --reference-curves"
            )
        ladder = relative_ladder_curves(train_bot_entries, max_turn=int(max_turn))  # type: ignore[arg-type]
        write_relative_curves(curves_path, ladder, [train_path])
        curves = ladder["curves"]
        curve_anchor = "train_bot_entries_median"

    stats_present = sum(1 for e in all_entries if isinstance(e.get("stats"), dict))
    per_turn_train = Counter(int(e["turn"]) for e in train_entries)
    summary: dict[str, Any] = {
        "library": "R2C",
        "curve_anchor": curve_anchor,
        "train_file": train_path.name,
        "train_sha256": _sha256_file(train_path),
        "exam_file": exam_path.name,
        "exam_sha256": _sha256_file(exam_path),
        "curves_file": curves_path.name,
        "curves_sha256": _sha256_file(curves_path),
        "bot_entries": len(bot_entries),
        "policy_entries": len(policy_entries),
        "train_entries": len(train_entries),
        "exam_entries": len(exam_entries),
        "train_seeds": len(train_seeds),
        "exam_seeds": len(exam_seeds),
        "split_overlap_seeds": len(overlap),
        "stats_coverage": float(stats_present / len(all_entries)),
        "source_ckpts": sorted(ckpt_sha_map.keys()),
        "source_ckpt_sha256": ckpt_sha_map,
        "train_entries_per_turn": {str(t): int(per_turn_train[t]) for t in sorted(per_turn_train)},
        "train_scale_coverage": _scale_coverage_summary(train_entries, curves),  # type: ignore[arg-type]
    }
    summary_path = out_dir / "r2c_build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 2C (R2C) calibrated opponent library")
    ap.add_argument("--out-dir", required=True, help="Output directory for r2c_train/r2c_exam/curves")
    ap.add_argument("--bot-games", type=int, default=1500)
    ap.add_argument("--bot-seed-base", type=int, default=DEFAULT_BOT_SEED_BASE)
    ap.add_argument("--policy-ckpts", nargs="*", default=[], help="Non-held-out policy checkpoints for strong boards")
    ap.add_argument("--policy-games", type=int, default=500)
    ap.add_argument("--policy-seed-base", type=int, default=DEFAULT_POLICY_SEED_BASE)
    ap.add_argument(
        "--reference-curves",
        default=None,
        help="Optional existing curves_sim_bot_relative.json to keep T1..T4 ruler identical to R1-v0",
    )
    ap.add_argument("--exam-frac", type=float, default=0.2)
    ap.add_argument("--max-turn", type=int, default=15)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="auto", help="'auto' (cuda if available else cpu), 'cuda:0', or 'cpu'")
    args = ap.parse_args()

    dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    summary = build_stage2c_library(
        out_dir=Path(args.out_dir),
        bot_games=args.bot_games,
        bot_seed_base=args.bot_seed_base,
        policy_ckpts=[Path(p) for p in args.policy_ckpts],
        policy_games=args.policy_games,
        policy_seed_base=args.policy_seed_base,
        reference_curves=Path(args.reference_curves) if args.reference_curves else None,
        exam_frac=args.exam_frac,
        max_turn=args.max_turn,
        threads=args.threads,
        device=dev,
    )
    print(
        f"[build_stage2c_library] Wrote {summary['train_file']} ({summary['train_entries']} entries, "
        f"{summary['train_seeds']} seeds) + {summary['exam_file']} ({summary['exam_entries']} entries, "
        f"{summary['exam_seeds']} seeds) | bot={summary['bot_entries']} policy={summary['policy_entries']} "
        f"| stats_cov={summary['stats_coverage']*100:.1f}% overlap={summary['split_overlap_seeds']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
