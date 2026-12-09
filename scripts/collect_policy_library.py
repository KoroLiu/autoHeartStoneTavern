#!/usr/bin/env python3
"""Collect an unscaled Patch 37.2 policy-snapshot opponent library for Rust LibrarySpec (`source: snapshot`).

Runs 8-seat policy lobbies using `opponent_library.collect_policy_entries` (strictly blocking HELD_OUT),
saves a sanitized `.jsonl.gz` training snapshot library (plus an optional disjoint held-out dev eval shard),
and prints a per-turn coverage & board-stat audit before training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autotavern_rl.checkpoint import _sha256_file  # noqa: E402
from autotavern_rl.env_runner import assert_env_preset_supported, taverngym_capabilities  # noqa: E402
from autotavern_rl.opponent_library import (  # noqa: E402
    DEFAULT_POLICY_COLLECT_SEED_BASE,
    collect_policy_entries,
    group_by_turn,
    save_library,
)
from autotavern_rl.stats import (  # noqa: E402
    SEEDSET_ACCEPT,
    SEEDSET_FINAL,
    SEEDSET_SELECT,
    SEEDSET_SMOKE,
    _SEEDSET_STRIDE,
)

_RESERVED_EVAL_RANGES: tuple[tuple[str, int, int], ...] = (
    ("SEEDSET_SELECT", SEEDSET_SELECT, SEEDSET_SELECT + _SEEDSET_STRIDE),
    ("SEEDSET_ACCEPT", SEEDSET_ACCEPT, SEEDSET_ACCEPT + _SEEDSET_STRIDE),
    ("SEEDSET_SMOKE", SEEDSET_SMOKE, SEEDSET_SMOKE + _SEEDSET_STRIDE),
    ("SEEDSET_FINAL", SEEDSET_FINAL, SEEDSET_FINAL + _SEEDSET_STRIDE),
)


def _assert_disjoint_from_reserved_eval_seeds(start: int, count: int, label: str) -> None:
    lo, hi = int(start), int(start) + int(count)
    for name, r_lo, r_hi in _RESERVED_EVAL_RANGES:
        if max(lo, r_lo) < min(hi, r_hi):
            raise ValueError(f"{label} seed range [{lo}, {hi}) overlaps reserved {name} [{r_lo}, {r_hi})")


def _canonical_ckpt_keys(ckpt_paths: list[Path]) -> list[str]:
    """Return privacy-safe unique keys for each checkpoint without silently overwriting duplicate basenames."""
    names = [p.name for p in ckpt_paths]
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    out: list[str] = []
    seen_keys: dict[str, int] = {}
    for p in ckpt_paths:
        if counts[p.name] == 1:
            base = p.name
        else:
            parent = p.parent.name if p.parent and p.parent.name else "ckpt"
            base = f"{parent}/{p.name}"
        if base in seen_keys:
            seen_keys[base] += 1
            out.append(f"{base}#{seen_keys[base]}")
        else:
            seen_keys[base] = 1
            out.append(base)
    return out


def _summarize_entries(entries: list[dict], label: str) -> dict[str, dict[str, float]]:
    by_turn = group_by_turn(entries)  # type: ignore[arg-type]
    summary: dict[str, dict[str, float]] = {}
    print(f"[collect_policy_library] {label}: total_entries={len(entries)}, turns={sorted(by_turn.keys())}", flush=True)
    for t in (1, 4, 6, 8, 10, 12, 14, 15):
        pool = by_turn.get(t) or []
        if not pool:
            continue
        st = np.asarray([float(e["board_stats"]) for e in pool], dtype=np.float64)
        tr = np.asarray([float(e["tier"]) for e in pool], dtype=np.float64)
        summary[str(t)] = {
            "n": float(len(pool)),
            "stats_p50": round(float(np.quantile(st, 0.50)), 1),
            "stats_p90": round(float(np.quantile(st, 0.90)), 1),
            "tier_mean": round(float(tr.mean()), 2),
        }
        print(
            f"  T{t:2d}: n={len(pool):5d} | stats p50={summary[str(t)]['stats_p50']:6.1f} "
            f"p90={summary[str(t)]['stats_p90']:6.1f} | tier={summary[str(t)]['tier_mean']:.2f}",
            flush=True,
        )
    return summary


def build_policy_snapshot_library(
    *,
    ckpt_paths: list[Path],
    out_path: Path,
    n_games: int = 200,
    seed_base: int = DEFAULT_POLICY_COLLECT_SEED_BASE,
    dev_out_path: Path | None = None,
    dev_games: int = 0,
    dev_seed_base: int | None = None,
    max_turn: int = 15,
    threads: int = 8,
    device: str = "cuda",
    preset: str = "37.2",
    overwrite: bool = False,
) -> dict:
    eff_preset = assert_env_preset_supported(preset)
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty")
    out_resolved = out_path.resolve()
    dev_resolved = dev_out_path.resolve() if dev_out_path is not None else None
    if dev_resolved is not None and out_resolved == dev_resolved:
        raise ValueError(f"out_path and dev_out_path must refer to distinct files: {out_path}")
    for cp in ckpt_paths:
        cp_res = cp.resolve()
        if cp_res == out_resolved or (dev_resolved is not None and cp_res == dev_resolved):
            raise ValueError(f"Refusing to overwrite input checkpoint with output library: {cp.name}")

    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing snapshot library: {out_path}")
    if dev_out_path is not None and dev_out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing dev snapshot library: {dev_out_path}")

    _assert_disjoint_from_reserved_eval_seeds(int(seed_base), int(n_games), "train")

    if dev_out_path is not None and dev_games > 0:
        eff_dev_seed = int(dev_seed_base) if dev_seed_base is not None else int(seed_base) + int(n_games) + 50_000
        _assert_disjoint_from_reserved_eval_seeds(eff_dev_seed, int(dev_games), "dev")
        train_range = range(int(seed_base), int(seed_base) + int(n_games))
        dev_range = range(eff_dev_seed, eff_dev_seed + int(dev_games))
        if max(train_range.start, dev_range.start) < min(train_range.stop, dev_range.stop):
            raise ValueError(
                f"Train seed range [{train_range.start}, {train_range.stop}) overlaps "
                f"dev seed range [{dev_range.start}, {dev_range.stop})"
            )
    else:
        eff_dev_seed = None

    sim_hash = str(taverngym_capabilities().get("source_hash") or "")
    source_ckpts = _canonical_ckpt_keys(ckpt_paths)
    source_ckpt_sha256 = {k: _sha256_file(p).lower() for k, p in zip(source_ckpts, ckpt_paths)}

    train_entries = collect_policy_entries(
        ckpt_paths=ckpt_paths,
        n_games=int(n_games),
        seed_base=int(seed_base),
        threads=int(threads),
        max_turn=int(max_turn),
        device=device,
        include_stats=True,
        preset=eff_preset,
    )
    train_audit = _summarize_entries(train_entries, "train_snapshot")  # type: ignore[arg-type]
    train_meta = {
        "split": "train",
        "source": "policy_snapshot",
        "env_preset": eff_preset,
        "sim_source_hash": sim_hash,
        "n_games": int(n_games),
        "seed_base": int(seed_base),
        "max_turn": int(max_turn),
        "source_ckpts": source_ckpts,
        "source_ckpt_sha256": source_ckpt_sha256,
        "audit": train_audit,
    }
    save_library(out_path, train_entries, train_meta)
    result = {"train_out": str(out_path), "train_entries": len(train_entries), "train_audit": train_audit}

    if dev_out_path is not None and dev_games > 0 and eff_dev_seed is not None:
        dev_entries = collect_policy_entries(
            ckpt_paths=ckpt_paths,
            n_games=int(dev_games),
            seed_base=eff_dev_seed,
            threads=int(threads),
            max_turn=int(max_turn),
            device=device,
            include_stats=True,
            preset=eff_preset,
        )
        overlap = {e["source_seed"] for e in train_entries} & {e["source_seed"] for e in dev_entries}
        if overlap:
            raise RuntimeError(f"Seed overlap between train and dev snapshot libraries: {len(overlap)}")
        dev_audit = _summarize_entries(dev_entries, "dev_snapshot")  # type: ignore[arg-type]
        dev_meta = {
            "split": "exam",
            "source": "policy_snapshot",
            "env_preset": eff_preset,
            "sim_source_hash": sim_hash,
            "n_games": int(dev_games),
            "seed_base": eff_dev_seed,
            "max_turn": int(max_turn),
            "source_ckpts": source_ckpts,
            "source_ckpt_sha256": source_ckpt_sha256,
            "audit": dev_audit,
        }
        save_library(dev_out_path, dev_entries, dev_meta)
        result["dev_out"] = str(dev_out_path)
        result["dev_entries"] = len(dev_entries)
        result["dev_audit"] = dev_audit

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Collect Patch 37.2 policy-snapshot opponent library for Rust LibrarySpec")
    ap.add_argument("--ckpt", action="append", required=True, help="Policy checkpoint path (repeatable)")
    ap.add_argument("--out", required=True, help="Output train snapshot library (.jsonl.gz)")
    ap.add_argument("--n-games", type=int, default=200, help="Number of 8-seat games for train snapshot library")
    ap.add_argument("--seed-base", type=int, default=DEFAULT_POLICY_COLLECT_SEED_BASE)
    ap.add_argument("--dev-out", default=None, help="Optional disjoint held-out dev snapshot library (.jsonl.gz)")
    ap.add_argument("--dev-games", type=int, default=64, help="Number of 8-seat games for held-out dev shard")
    ap.add_argument("--dev-seed-base", type=int, default=None)
    ap.add_argument("--max-turn", type=int, default=15)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preset", default="37.2")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    build_policy_snapshot_library(
        ckpt_paths=[Path(p) for p in args.ckpt],
        out_path=Path(args.out),
        n_games=args.n_games,
        seed_base=args.seed_base,
        dev_out_path=Path(args.dev_out) if args.dev_out else None,
        dev_games=args.dev_games if args.dev_out else 0,
        dev_seed_base=args.dev_seed_base,
        max_turn=args.max_turn,
        threads=args.threads,
        device=args.device,
        preset=args.preset,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
