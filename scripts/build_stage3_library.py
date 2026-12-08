#!/usr/bin/env python3
"""Build Stage 3 (Patch 37.2) training opponent library + independent frozen exam library (T1..T5).

Design guarantees (S3-M2 cross-model approved):
- Enforces `preset="37.2"` (`taverngym_supports_37_2()` hard check).
- Dedicated, strictly disjoint seed ranges:
  - Frozen exam (`s3_exam_37_2.jsonl.gz`, `split="exam"`): engine bots ONLY from `exam_seed_base`
    so the frozen exam NEVER depends on learner policies or changes across Stage 3 upgrades.
  - Training pool (`s3_train_37_2.jsonl.gz`, `split="train"`): 37.2 engine bots from `train_bot_seed_base`
    + optional non-held-out 37.2 policy checkpoints from `train_policy_seed_base` (HELD_OUT blocked by
    name and SHA-256).
- Strictly monotonic 5-tier 37.2 bot-relative ladder (`T1..T5`: `1.0 / 1.5 / 2.25 / 3.375 / 5.0625`),
  anchored strictly to training bot entries (zero exam leakage), where `T5` is exam-only headroom.
- Compiles & verifies Rust-native `LibrarySpec` (`extras=True`, `late=20` extrapolated rounds 16..20,
  `lib_errors() == 0`, zero dropped trinkets/secrets) across every tier `T1..T5`.
- Audits zero `source_seed` overlap, reports Turn 1..3 exact board-hash collision rates, and optionally
  emits a read-only comparison against an external Firestone 37.2 curves JSON (diagnostic only).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from autotavern_rl.checkpoint import _sha256_file
from autotavern_rl.env_runner import DEFAULT_PATCH_37_2_PRESET, assert_env_preset_supported, taverngym_capabilities
from autotavern_rl.opponent_library import (
    DEFAULT_37_2_LADDER_RATIOS,
    _assert_allowed_library_ckpt,
    collect_entries,
    collect_policy_entries,
    early_turn_collision_report,
    group_by_turn,
    load_tier_curves,
    relative_ladder_curves,
    save_library,
    validate_stage3_curves_meta,
    write_relative_curves,
)
from autotavern_rl.rust_library import (
    compile_rust_library_spec,
    extrapolate_curve_turns,
    verify_rust_library_spec,
)

# Disjoint seed bases (also strictly disjoint from SELECT/ACCEPT/FINAL/SMOKE and Stage 2 7M..8M ranges)
DEFAULT_TRAIN_BOT_SEED_BASE = 9_000_000
DEFAULT_TRAIN_POLICY_SEED_BASE = 9_200_000
DEFAULT_EXAM_BOT_SEED_BASE = 9_500_000


def _ranges_overlap(lo1: int, n1: int, lo2: int, n2: int) -> bool:
    if n1 <= 0 or n2 <= 0:
        return False
    hi1 = lo1 + n1 - 1
    hi2 = lo2 + n2 - 1
    return not (hi1 < lo2 or hi2 < lo1)


def _firestone_diagnostic_comparison(
    curves: dict[str, dict[int, float]],
    firestone_curves_path: Path | None,
) -> dict[str, Any] | None:
    """Compare compiled T1..T5 targets against archived Firestone 37.2 brackets (diagnostic only)."""
    if firestone_curves_path is None:
        return None
    fp = Path(firestone_curves_path)
    if not fp.is_file():
        raise FileNotFoundError(f"firestone_curves_path not found: {fp}")
    fs_raw = json.loads(fp.read_text(encoding="utf-8"))
    fs_curves = fs_raw.get("curves") or {}
    fs_t4 = fs_curves.get("T4") or {}
    check_turns = (5, 8, 10, 12, 15)
    out: dict[str, Any] = {"source_file": fp.name, "turns": {}}
    for t in check_turns:
        fs_v = fs_t4.get(str(t))
        if fs_v is None or float(fs_v) <= 0.0:
            continue
        t_rec: dict[str, float] = {"firestone_top1pct": round(float(fs_v), 2)}
        for tier in ("T1", "T4", "T5"):
            if tier in curves and t in curves[tier]:
                tv = float(curves[tier][t])
                t_rec[f"{tier}_target"] = round(tv, 2)
                t_rec[f"{tier}_frac_of_top1pct"] = round(tv / float(fs_v), 4)
        out["turns"][str(t)] = t_rec
    return out


def build_stage3_library(
    *,
    out_dir: Path,
    train_bot_games: int = 1600,
    train_bot_seed_base: int = DEFAULT_TRAIN_BOT_SEED_BASE,
    exam_bot_games: int = 400,
    exam_bot_seed_base: int = DEFAULT_EXAM_BOT_SEED_BASE,
    policy_ckpts: Sequence[Path] = (),
    policy_games: int = 0,
    policy_seed_base: int = DEFAULT_TRAIN_POLICY_SEED_BASE,
    reference_curves: Path | None = None,
    max_turn: int = 15,
    late_extrapolate_turn: int = 20,
    verify_pool_size: int = 64,
    threads: int = 8,
    device: str = "cpu",
    blocked_sha256: Sequence[str] = (),
    firestone_diagnostic_curves: Path | None = None,
    preset: str = DEFAULT_PATCH_37_2_PRESET,
) -> dict[str, Any]:
    eff_preset = assert_env_preset_supported(preset)
    assert eff_preset is not None
    caps = taverngym_capabilities()
    if not caps["has_library_spec"]:
        raise RuntimeError("Loaded taverngym build does not support Rust-native LibrarySpec")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_names = (
        "s3_train_37_2.jsonl.gz",
        "s3_exam_37_2.jsonl.gz",
        "curves_37_2_bot_relative.json",
        "s3_build_summary.json",
    )
    existing_final = [fn for fn in final_names if (out_dir / fn).exists()]
    if existing_final:
        raise FileExistsError(
            f"Refusing to overwrite existing Stage 3 library artifact(s) in {out_dir.name}: {existing_final}. "
            "Use a new versioned output directory so frozen exam artifacts are never mutated in place."
        )

    if int(train_bot_games) < 1:
        raise ValueError(f"train_bot_games must be >= 1, got {train_bot_games}")
    if int(exam_bot_games) < 1:
        raise ValueError(f"exam_bot_games must be >= 1, got {exam_bot_games}")
    if int(policy_games) < 0:
        raise ValueError(f"policy_games must be >= 0, got {policy_games}")

    # Validate external reference_curves up front (before collecting or writing anything)
    ref_curves_loaded: dict[str, dict[int, float]] | None = None
    ref_curves_bytes: bytes | None = None
    if reference_curves is not None:
        ref_p = Path(reference_curves)
        if not ref_p.is_file():
            raise FileNotFoundError(f"reference_curves not found: {ref_p}")
        ref_curves_loaded, ref_meta = load_tier_curves(ref_p)
        validate_stage3_curves_meta(
            ref_p,
            ref_curves_loaded,
            ref_meta,
            expected_preset=eff_preset,
            require_t5=True,
        )
        ref_curves_bytes = ref_p.read_bytes()

    # Enforce strict pairwise disjointness of all seed ranges before collecting anything
    ranges = [
        ("train_bot", int(train_bot_seed_base), int(train_bot_games)),
        ("exam_bot", int(exam_bot_seed_base), int(exam_bot_games)),
    ]
    if policy_ckpts and int(policy_games) > 0:
        ranges.append(("train_policy", int(policy_seed_base), int(policy_games)))
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            n1, lo1, c1 = ranges[i]
            n2, lo2, c2 = ranges[j]
            if _ranges_overlap(lo1, c1, lo2, c2):
                raise ValueError(
                    f"Seed range overlap between {n1} [{lo1}, {lo1 + c1 - 1}] and {n2} [{lo2}, {lo2 + c2 - 1}]"
                )

    ckpt_paths = [Path(p) for p in policy_ckpts]
    ckpt_sha_map: dict[str, str] = {}
    for p in ckpt_paths:
        _assert_allowed_library_ckpt(p, blocked_sha256=blocked_sha256)
        sha = _sha256_file(p).lower()
        if p.name in ckpt_sha_map and ckpt_sha_map[p.name] != sha:
            raise ValueError(
                f"Duplicate policy checkpoint basename {p.name!r} with differing sha256 "
                f"({ckpt_sha_map[p.name][:12]} vs {sha[:12]})"
            )
        ckpt_sha_map[p.name] = sha

    train_bot_entries = list(
        collect_entries(
            n_games=int(train_bot_games),
            seed_base=int(train_bot_seed_base),
            threads=int(threads),
            max_turn=int(max_turn),
            include_stats=True,
            preset=eff_preset,
        )
    )
    for e in train_bot_entries:
        e["source_kind"] = "engine_bot"

    policy_entries: list[dict[str, Any]] = []
    if ckpt_paths and int(policy_games) > 0:
        policy_entries = list(
            collect_policy_entries(
                ckpt_paths,
                n_games=int(policy_games),
                seed_base=int(policy_seed_base),
                threads=int(threads),
                max_turn=int(max_turn),
                device=device,
                include_stats=True,
                blocked_sha256=blocked_sha256,
                preset=eff_preset,
            )
        )
        for e in policy_entries:
            e["source_kind"] = "policy"

    exam_entries = list(
        collect_entries(
            n_games=int(exam_bot_games),
            seed_base=int(exam_bot_seed_base),
            threads=int(threads),
            max_turn=int(max_turn),
            include_stats=True,
            preset=eff_preset,
        )
    )
    for e in exam_entries:
        e["source_kind"] = "engine_bot"

    train_entries = train_bot_entries + policy_entries
    if not train_entries or not exam_entries:
        raise RuntimeError("Failed to collect non-empty train and exam libraries")

    train_seeds = {int(e["source_seed"]) for e in train_entries}
    exam_seeds = {int(e["source_seed"]) for e in exam_entries}
    overlap = train_seeds & exam_seeds
    if overlap:
        raise RuntimeError(f"Train/exam source_seed overlap detected: {len(overlap)} seeds")

    # Stage all artifacts in a private temp directory and publish only after ALL T1..T5 Rust verifications pass
    stage_dir = out_dir / f".staging.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        train_path = stage_dir / "s3_train_37_2.jsonl.gz"
        exam_path = stage_dir / "s3_exam_37_2.jsonl.gz"
        curves_path = stage_dir / "curves_37_2_bot_relative.json"

        train_meta: dict[str, Any] = {
            "library": "S3-37.2",
            "split": "train",
            "env_preset": eff_preset,
            "source": "mixed_bot_policy" if policy_entries else "engine_bots",
            "include_stats": True,
            "max_turn": int(max_turn),
            "bot_games": int(train_bot_games),
            "bot_seed_base": int(train_bot_seed_base),
            "policy_games": int(policy_games) if ckpt_paths else 0,
            "policy_seed_base": int(policy_seed_base) if (ckpt_paths and policy_games > 0) else None,
            "source_ckpts": sorted(ckpt_sha_map.keys()),
            "source_ckpt_sha256": ckpt_sha_map,
        }
        exam_meta: dict[str, Any] = {
            "library": "S3-37.2",
            "split": "exam",
            "env_preset": eff_preset,
            "source": "engine_bots",
            "include_stats": True,
            "max_turn": int(max_turn),
            "bot_games": int(exam_bot_games),
            "bot_seed_base": int(exam_bot_seed_base),
            "policy_games": 0,
            "policy_seed_base": None,
            "source_ckpts": [],
            "source_ckpt_sha256": {},
        }

        save_library(train_path, train_entries, train_meta)
        save_library(exam_path, exam_entries, exam_meta)

        if reference_curves is not None:
            assert ref_curves_loaded is not None and ref_curves_bytes is not None
            curves = ref_curves_loaded
            curves_path.write_bytes(ref_curves_bytes)
            curve_anchor = f"reference:{Path(reference_curves).name}"
        else:
            # Calibrate 5-tier T1..T5 curves strictly from train-split engine-bot entries (zero exam leakage)
            ladder = relative_ladder_curves(
                train_bot_entries,
                ratios=DEFAULT_37_2_LADDER_RATIOS,
                max_turn=int(max_turn),
                env_preset=eff_preset,
            )
            write_relative_curves(curves_path, ladder, [train_path])
            curves = ladder["curves"]
            curve_anchor = "train_bot_entries_median_t1_t5"

        # Compile & verify Rust-native LibrarySpec across ALL 5 required tiers (T1..T5) with late extrapolation
        exam_by_turn = group_by_turn(exam_entries)
        rust_verify: dict[str, Any] = {}
        tiers_present = ["T1", "T2", "T3", "T4", "T5"]
        for tier_idx, tier_name in enumerate(tiers_present, start=1):
            spec, cstats = compile_rust_library_spec(
                exam_by_turn,
                curves,
                seats=[1, 2, 3, 4, 5, 6, 7],
                rung_mix=[(float(tier_idx), 1.0)],
                sigma=0.25,
                pool_size_per_round=int(verify_pool_size),
                run_seed=100 + tier_idx,
                late=int(late_extrapolate_turn),
                extras=True,
                compile_seed=200 + tier_idx,
            )
            v_rep = verify_rust_library_spec(
                spec, preset=eff_preset, controlled=(0,), check_steps=8, fail_on_dropped=True
            )
            ext_c = extrapolate_curve_turns(curves[tier_name], target_max_turn=int(late_extrapolate_turn))
            rust_verify[tier_name] = {
                **v_rep,
                "frac_scale_in_0p5_to_2p0": round(float(cstats["frac_scale_in_0p5_to_2p0"]), 4),
                "target_t10": round(float(ext_c.get(10, 0.0)), 2),
                "target_t15": round(float(ext_c.get(15, 0.0)), 2),
                f"target_t{int(late_extrapolate_turn)}": round(float(ext_c.get(int(late_extrapolate_turn), 0.0)), 2),
            }

        collisions = early_turn_collision_report(train_entries, exam_entries, max_turn=3)
        per_turn_train = Counter(int(e["turn"]) for e in train_entries)
        per_turn_exam = Counter(int(e["turn"]) for e in exam_entries)
        train_stats_cov = sum(1 for e in train_entries if isinstance(e.get("stats"), dict)) / len(train_entries)
        exam_stats_cov = sum(1 for e in exam_entries if isinstance(e.get("stats"), dict)) / len(exam_entries)

        bot_by_turn = group_by_turn(train_bot_entries)
        bot_medians = {
            str(t): round(float(np.median([int(e["board_stats"]) for e in lst])), 1)
            for t, lst in sorted(bot_by_turn.items())
        }

        summary: dict[str, Any] = {
            "library": "S3-37.2",
            "env_preset": eff_preset,
            "sim_source_hash": caps["source_hash"],
            "curve_anchor": curve_anchor,
            "tiers": tiers_present,
            "late_extrapolate_turn": int(late_extrapolate_turn),
            "train_file": train_path.name,
            "train_sha256": _sha256_file(train_path),
            "exam_file": exam_path.name,
            "exam_sha256": _sha256_file(exam_path),
            "curves_file": curves_path.name,
            "curves_sha256": _sha256_file(curves_path),
            "train_bot_entries": len(train_bot_entries),
            "train_policy_entries": len(policy_entries),
            "train_entries": len(train_entries),
            "exam_entries": len(exam_entries),
            "train_seeds": len(train_seeds),
            "exam_seeds": len(exam_seeds),
            "split_overlap_seeds": len(overlap),
            "train_stats_coverage": float(train_stats_cov),
            "exam_stats_coverage": float(exam_stats_cov),
            "source_ckpts": sorted(ckpt_sha_map.keys()),
            "source_ckpt_sha256": ckpt_sha_map,
            "train_entries_per_turn": {str(t): int(per_turn_train[t]) for t in sorted(per_turn_train)},
            "exam_entries_per_turn": {str(t): int(per_turn_exam[t]) for t in sorted(per_turn_exam)},
            "train_bot_medians": bot_medians,
            "early_turn_collisions": collisions,
            "rust_verify": rust_verify,
        }
        fs_diag = _firestone_diagnostic_comparison(curves, firestone_diagnostic_curves)
        if fs_diag is not None:
            summary["firestone_diagnostic"] = fs_diag

        summary_path = stage_dir / "s3_build_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Publish all verified artifacts atomically into out_dir (summary last)
        for fn in final_names:
            os.replace(stage_dir / fn, out_dir / fn)
        return summary
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 3 (37.2) Rust-native training & frozen exam libraries")
    ap.add_argument("--out-dir", required=True, help="Output directory (keep outside Git)")
    ap.add_argument("--train-bot-games", type=int, default=1600)
    ap.add_argument("--train-bot-seed-base", type=int, default=DEFAULT_TRAIN_BOT_SEED_BASE)
    ap.add_argument("--exam-bot-games", type=int, default=400)
    ap.add_argument("--exam-bot-seed-base", type=int, default=DEFAULT_EXAM_BOT_SEED_BASE)
    ap.add_argument("--policy-ckpts", nargs="*", default=[], help="Optional non-held-out 37.2 policy checkpoints")
    ap.add_argument("--policy-games", type=int, default=0)
    ap.add_argument("--policy-seed-base", type=int, default=DEFAULT_TRAIN_POLICY_SEED_BASE)
    ap.add_argument("--reference-curves", default=None, help="Optional existing curves_37_2_bot_relative.json")
    ap.add_argument("--max-turn", type=int, default=15)
    ap.add_argument("--late-turn", type=int, default=20, help="Extrapolated late turn for Rust LibrarySpec verification")
    ap.add_argument("--verify-pool-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="auto", help="'auto', 'cuda:0', or 'cpu'")
    ap.add_argument(
        "--firestone-diagnostic-curves",
        default=None,
        help="Optional archived Firestone 37.2 curves JSON for read-only diagnostic comparison",
    )
    args = ap.parse_args()

    dev = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    summary = build_stage3_library(
        out_dir=Path(args.out_dir),
        train_bot_games=args.train_bot_games,
        train_bot_seed_base=args.train_bot_seed_base,
        exam_bot_games=args.exam_bot_games,
        exam_bot_seed_base=args.exam_bot_seed_base,
        policy_ckpts=[Path(p) for p in args.policy_ckpts],
        policy_games=args.policy_games,
        policy_seed_base=args.policy_seed_base,
        reference_curves=Path(args.reference_curves) if args.reference_curves else None,
        max_turn=args.max_turn,
        late_extrapolate_turn=args.late_turn,
        verify_pool_size=args.verify_pool_size,
        threads=args.threads,
        device=dev,
        firestone_diagnostic_curves=(
            Path(args.firestone_diagnostic_curves) if args.firestone_diagnostic_curves else None
        ),
    )
    print(
        f"[build_stage3_library] Wrote {summary['train_file']} ({summary['train_entries']} entries, "
        f"{summary['train_seeds']} seeds) + {summary['exam_file']} ({summary['exam_entries']} entries, "
        f"{summary['exam_seeds']} seeds) | preset={summary['env_preset']} overlap={summary['split_overlap_seeds']} "
        f"| tiers={','.join(summary['tiers'])} | rust_verify=OK",
        flush=True,
    )


if __name__ == "__main__":
    main()
