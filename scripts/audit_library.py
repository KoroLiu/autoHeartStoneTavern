#!/usr/bin/env python3
"""Read-only Stage 2C pre-audit for R1 opponent libraries.

Checks (without ever modifying any library or curve file):
1. Hidden player-level fields round-trip: lists all top-level keys of `BatchEnv.save()` player
   objects outside `{board, hand, tier}`, plus nested `stats` counters (aura/gem/beetle/spell),
   and probes whether `LibrarySeatController.on_turn_start` zeroes or retains stale host state.
2. Source-table isolation: when `--train-library` and `--exam-library` (or `--library`) are both
   provided, verifies `source_seed` intersection is empty (exits non-zero after writing the report
   if any overlap is detected).
3. Lineup diversity: simulates `LibrarySeatController._pick` across T1..T4 x turns 1..max_turn
   and reports unique source seeds, unique entries, effective unique count `N_eff = 1 / sum(p_i^2)`,
   and top-1 / top-8 concentration shares.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import taverngym

from autotavern_rl.env_runner import build_env_config
from autotavern_rl.eval_r1 import LIBRARY_SIGMA
from autotavern_rl.opponent_library import (
    LibraryEntry,
    LibrarySeatController,
    group_by_turn,
    load_library,
)
from autotavern_rl.provenance import build_manifest, write_manifest
from autotavern_rl.stats import SEEDSET_SMOKE

COPIED_PLAYER_FIELDS: tuple[str, ...] = ("board", "hand", "tier")
SENTINEL_STAT_PROBES: dict[str, int] = {
    "gem_atk": 7,
    "undead_atk": 5,
    "beetle_atk": 3,
    "spell_atk": 4,
}
TIERS: tuple[str, ...] = ("T1", "T2", "T3", "T4")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def effective_unique_count(counts: Iterable[int | float]) -> float:
    """Inverse Simpson diversity index `N_eff = 1 / sum(p_i^2)`."""
    vals = [float(c) for c in counts if float(c) > 0.0]
    total = sum(vals)
    if total <= 0.0:
        return 0.0
    denom = sum((v / total) ** 2 for v in vals)
    return float(1.0 / denom) if denom > 0.0 else 0.0


def _load_curves(path: Path) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_curves = raw.get("curves")
    if not isinstance(raw_curves, dict) or not raw_curves:
        raise ValueError(f"Curves JSON {path.name} missing non-empty 'curves' mapping")
    parsed: dict[str, dict[int, float]] = {}
    for tier, mapping in raw_curves.items():
        if isinstance(mapping, dict) and mapping:
            parsed[str(tier)] = {int(t): float(v) for t, v in mapping.items()}
    meta = {k: v for k, v in raw.items() if k != "curves"}
    return parsed, meta


def _advance_to_recruit_turn(
    env: Any,
    target_turn: int,
    ctl: LibrarySeatController,
    max_steps: int = 4000,
) -> tuple[int, str]:
    """Step a single-game BatchEnv until Recruit phase at `target_turn` (or best reached Recruit turn)."""
    last_recruit_turn = 0
    last_recruit_raw = ""
    ep0 = env.episode_index(0)
    for _ in range(max_steps):
        if env.episode_index(0) != ep0:
            break
        raw = env.save(0)
        g = json.loads(raw)["game"]
        turn = int(g.get("turn", 0))
        if str(g.get("phase")) == "Recruit" and turn >= 1:
            last_recruit_turn = turn
            last_recruit_raw = raw
            if turn >= target_turn:
                return turn, raw
        obs = env.observe()
        acts = np.array([ctl.act(m) if m.any() else 0 for m in obs["action_mask"]], dtype=np.int64)
        env.step(acts)
    if last_recruit_turn < 1 or not last_recruit_raw:
        raise RuntimeError("Failed to reach any Recruit turn during hidden-field audit")
    env.load(0, last_recruit_raw)
    return last_recruit_turn, last_recruit_raw


def audit_hidden_player_fields(
    entries_by_turn: Mapping[int, Sequence[LibraryEntry]],
    curve: Mapping[int, float],
    *,
    audit_turn: int = 6,
    seed: int = SEEDSET_SMOKE,
    k_nearest: int = 8,
) -> dict[str, Any]:
    """Probe `BatchEnv.save()` player keys before/after `LibrarySeatController.on_turn_start`."""
    env = taverngym.BatchEnv(
        n_games=1,
        seed=int(seed),
        controlled=tuple(range(8)),
        config=build_env_config(),
        threads=1,
    )
    ctl = LibrarySeatController(entries_by_turn, curve=curve, sigma=0.0, seed=int(seed), k_nearest=int(k_nearest))
    actual_turn, raw_before = _advance_to_recruit_turn(env, int(audit_turn), ctl)
    state_before = json.loads(raw_before)
    players_before = state_before["game"]["players"]
    alive_seats = [s for s in range(1, len(players_before)) if players_before[s].get("alive", False)]
    if not alive_seats:
        raise RuntimeError(f"No alive non-learner seats at turn {actual_turn} for hidden-field audit")
    probe_seat = alive_seats[0]

    # Inject sentinel values into uncopied host counters before LibrarySeatController runs,
    # to test definitively whether library injection resets them or leaves stale host state behind.
    probed_sentinels: dict[str, int] = {}
    p_stats = players_before[probe_seat].get("stats")
    if isinstance(p_stats, dict):
        for k, val in SENTINEL_STAT_PROBES.items():
            if k in p_stats:
                p_stats[k] = int(val)
                probed_sentinels[k] = int(val)
        env.load(0, json.dumps(state_before))

    pre_player = copy.deepcopy(json.loads(env.save(0))["game"]["players"][probe_seat])
    info = ctl.on_turn_start(env, 0, seats=alive_seats, turn=actual_turn)
    injected = bool(info.get("injected", False))
    post_player = json.loads(env.save(0))["game"]["players"][probe_seat]

    copied_set = set(COPIED_PLAYER_FIELDS)
    all_keys = sorted(pre_player.keys())
    uncopied_keys = sorted(set(all_keys) - copied_set)

    field_behavior: dict[str, str] = {}
    retained_count = 0
    changed_count = 0
    if not injected:
        for k in uncopied_keys:
            field_behavior[k] = "injection_failed"
    else:
        for k in uncopied_keys:
            if post_player.get(k) == pre_player.get(k):
                field_behavior[k] = "retained_host_state"
                retained_count += 1
            else:
                field_behavior[k] = "reset_or_changed"
                changed_count += 1

    post_stats = post_player.get("stats") if isinstance(post_player.get("stats"), dict) else {}
    sentinel_results: dict[str, dict[str, Any]] = {}
    for k, sent_val in probed_sentinels.items():
        after_val = post_stats.get(k)
        if not injected:
            status = "injection_failed"
        elif after_val == sent_val:
            status = "retained_host_state"
        elif after_val == 0:
            status = "zeroed"
        else:
            status = "changed"
        sentinel_results[k] = {
            "host_before": sent_val,
            "after_injection": after_val,
            "status": status,
        }

    sample_entry_keys: set[str] = set()
    for bucket in entries_by_turn.values():
        if bucket:
            sample_entry_keys.update(bucket[0].keys())
            break

    stats_keys = sorted(pre_player["stats"].keys()) if isinstance(pre_player.get("stats"), dict) else []
    return {
        "audit_turn": int(actual_turn),
        "probe_seat": int(probe_seat),
        "injected": injected,
        "copied_fields": list(COPIED_PLAYER_FIELDS),
        "library_entry_keys": sorted(sample_entry_keys),
        "total_player_top_level_keys": len(all_keys),
        "uncopied_top_level_keys": uncopied_keys,
        "uncopied_field_behavior": field_behavior,
        "retained_host_count": retained_count,
        "reset_or_changed_count": changed_count,
        "stats_counter_keys": stats_keys,
        "sentinel_counters_round_trip": sentinel_results,
    }


def audit_source_seed_isolation(
    train_entries: Sequence[LibraryEntry] | None,
    exam_entries: Sequence[LibraryEntry] | None,
) -> dict[str, Any]:
    """Verify `source_seed` sets of train and exam splits are strictly disjoint."""
    if train_entries is None or exam_entries is None:
        return {
            "checked": False,
            "overlap_count": None,
            "overlap_sample": [],
            "train_unique_seeds": len({int(e["source_seed"]) for e in train_entries}) if train_entries is not None else None,
            "exam_unique_seeds": len({int(e["source_seed"]) for e in exam_entries}) if exam_entries is not None else None,
        }
    train_seeds = {int(e["source_seed"]) for e in train_entries}
    exam_seeds = {int(e["source_seed"]) for e in exam_entries}
    overlap = sorted(train_seeds & exam_seeds)
    return {
        "checked": True,
        "overlap_count": len(overlap),
        "overlap_sample": overlap[:20],
        "train_unique_seeds": len(train_seeds),
        "exam_unique_seeds": len(exam_seeds),
        "train_entries": len(train_entries),
        "exam_entries": len(exam_entries),
    }


def audit_diversity(
    entries_by_turn: Mapping[int, Sequence[LibraryEntry]],
    curves: Mapping[str, Mapping[int, float]],
    *,
    tiers: Sequence[str] = TIERS,
    max_turn: int = 15,
    sample_draws: int = 1000,
    sigma: float = LIBRARY_SIGMA,
    k_nearest: int = 8,
    seed: int = SEEDSET_SMOKE,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Simulate `LibrarySeatController._pick` across tiers x turns and measure effective lineup diversity."""
    if sample_draws < 1:
        raise ValueError(f"sample_draws must be >= 1, got {sample_draws}")
    missing_tiers = [t for t in tiers if t not in curves or not curves[t]]
    if missing_tiers:
        raise ValueError(f"Curves JSON missing required tiers: {missing_tiers}")
    req_turns = list(range(1, int(max_turn) + 1))
    missing_turns_by_tier = {
        t: [turn for turn in req_turns if turn not in curves[t]]
        for t in tiers
        if any(turn not in curves[t] for turn in req_turns)
    }
    if missing_turns_by_tier:
        raise ValueError(f"Curves JSON missing required turns: {missing_turns_by_tier}")

    diversity: dict[str, dict[str, dict[str, Any]]] = {}
    eff_table: dict[str, dict[str, float]] = {}
    tier_summary: dict[str, dict[str, Any]] = {}

    for tier_idx, tier in enumerate(tiers):
        ctl = LibrarySeatController(
            entries_by_turn,
            curve=curves[tier],
            sigma=float(sigma),
            seed=int(seed),
            k_nearest=int(k_nearest),
        )
        # Map object identity per turn bucket to a stable integer index within that bucket.
        bucket_id_maps = {
            t: {id(e): idx for idx, e in enumerate(bucket)}
            for t, bucket in ctl.entries_by_turn.items()
        }
        available_turns = list(ctl.entries_by_turn.keys())

        diversity[tier] = {}
        eff_table[tier] = {}
        eff_vals: list[float] = []
        seed_counts_all: list[int] = []
        top1_vals: list[float] = []
        top8_vals: list[float] = []

        for turn in range(1, int(max_turn) + 1):
            matched_turn = ctl._nearest_key(available_turns, turn)
            pool = ctl.entries_by_turn[matched_turn]
            id_map = bucket_id_maps[matched_turn]
            rng = np.random.default_rng([int(seed), tier_idx, int(turn)])
            entry_hits: Counter[int] = Counter()
            seed_hits: Counter[int] = Counter()
            target = ctl._target(turn)
            for _ in range(int(sample_draws)):
                goal = target * (math.exp(rng.normal(0.0, float(sigma))) if sigma > 0 else 1.0)
                picked = ctl._pick(turn, goal, rng)
                entry_idx = id_map[id(picked)]
                entry_hits[entry_idx] += 1
                seed_hits[int(picked["source_seed"])] += 1

            n_eff_entries = effective_unique_count(entry_hits.values())
            n_eff_seeds = effective_unique_count(seed_hits.values())
            sorted_shares = sorted((c / float(sample_draws) for c in entry_hits.values()), reverse=True)
            top1_share = float(sorted_shares[0]) if sorted_shares else 0.0
            top8_share = float(sum(sorted_shares[:8]))
            pool_unique_seeds = len({int(e["source_seed"]) for e in pool})

            t_key = str(turn)
            diversity[tier][t_key] = {
                "matched_turn": int(matched_turn),
                "target_board_stats": float(target),
                "pool_size": len(pool),
                "pool_unique_seeds": pool_unique_seeds,
                "sample_draws": int(sample_draws),
                "sampled_unique_entries": len(entry_hits),
                "sampled_unique_seeds": len(seed_hits),
                "effective_unique_entries": n_eff_entries,
                "effective_unique_seeds": n_eff_seeds,
                "top1_entry_share": top1_share,
                "top8_entry_share": top8_share,
            }
            eff_table[tier][t_key] = n_eff_entries
            eff_vals.append(n_eff_entries)
            seed_counts_all.append(len(seed_hits))
            top1_vals.append(top1_share)
            top8_vals.append(top8_share)

        tier_summary[tier] = {
            "min_effective_unique_entries": float(min(eff_vals)) if eff_vals else 0.0,
            "median_effective_unique_entries": float(np.median(eff_vals)) if eff_vals else 0.0,
            "min_sampled_unique_seeds": int(min(seed_counts_all)) if seed_counts_all else 0,
            "max_top1_entry_share": float(max(top1_vals)) if top1_vals else 0.0,
            "max_top8_entry_share": float(max(top8_vals)) if top8_vals else 0.0,
        }

    return diversity, eff_table, tier_summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Read-only 2C pre-audit for R1 opponent library")
    ap.add_argument("--library", default=None, help="Primary library (.jsonl.gz) for hidden-field & diversity audit")
    ap.add_argument("--train-library", default=None, help="Optional train split (.jsonl.gz) for source_seed isolation check")
    ap.add_argument("--exam-library", default=None, help="Optional exam split (.jsonl.gz) for source_seed isolation check")
    ap.add_argument("--curves", required=True, help="Tier curves JSON (e.g. curves_sim_bot_relative.json)")
    ap.add_argument("--out", required=True, help="Output audit JSON path")
    ap.add_argument("--sample-draws", type=int, default=1000, help="Simulated draws per (tier, turn) (default: 1000)")
    ap.add_argument("--sigma", type=float, default=LIBRARY_SIGMA, help="Log-normal sampling sigma (default: 0.25)")
    ap.add_argument("--k-nearest", type=int, default=8, help="Nearest-neighbor candidate count (default: 8)")
    ap.add_argument("--audit-turn", type=int, default=6, help="Recruit turn for hidden-field round-trip probe (default: 6)")
    ap.add_argument("--max-turn", type=int, default=15, help="Max turn to audit for diversity (default: 15)")
    ap.add_argument("--seed", type=int, default=SEEDSET_SMOKE, help="Deterministic audit seed")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    primary_raw = args.library or args.exam_library or args.train_library
    if not primary_raw:
        raise SystemExit("ERROR: pass --library (or --exam-library / --train-library)")

    primary_path = Path(primary_raw)
    curves_path = Path(args.curves)
    out_path = Path(args.out)

    # Source-seed isolation: compare --train-library vs --exam-library (falling back to --library if only train+library given).
    train_path = Path(args.train_library) if args.train_library else None
    exam_path = Path(args.exam_library) if args.exam_library else (primary_path if train_path and args.library else None)

    # Strictly read-only guard: refuse to write report over any input library or curve file (incl. symlinks & hard links).
    out_resolved = out_path.resolve()
    out_exists = out_path.exists()
    for inp in (primary_path, curves_path, train_path, exam_path):
        if inp is None:
            continue
        same_target = inp.resolve() == out_resolved or (out_exists and inp.exists() and out_path.samefile(inp))
        if same_target:
            raise ValueError(f"Refusing to overwrite read-only input file with --out: {out_path.name}")

    entries, lib_meta = load_library(primary_path)
    entries_by_turn = group_by_turn(entries)
    curves, curves_meta = _load_curves(curves_path)

    train_entries: list[LibraryEntry] | None = None
    exam_entries: list[LibraryEntry] | None = None
    if train_path is not None and exam_path is not None:
        train_entries = entries if train_path.resolve() == primary_path.resolve() else load_library(train_path)[0]
        exam_entries = entries if exam_path.resolve() == primary_path.resolve() else load_library(exam_path)[0]
    isolation = audit_source_seed_isolation(train_entries, exam_entries)

    first_tier = next((t for t in TIERS if t in curves), next(iter(curves)))
    hidden = audit_hidden_player_fields(
        entries_by_turn,
        curves[first_tier],
        audit_turn=args.audit_turn,
        seed=args.seed,
        k_nearest=args.k_nearest,
    )
    diversity, eff_table, tier_summary = audit_diversity(
        entries_by_turn,
        curves,
        max_turn=args.max_turn,
        sample_draws=args.sample_draws,
        sigma=args.sigma,
        k_nearest=args.k_nearest,
        seed=args.seed,
    )

    inputs_meta: dict[str, Any] = {
        "library": {"name": primary_path.name, "sha256": _sha256_file(primary_path), "n_entries": len(entries), "meta": lib_meta},
        "curves": {"name": curves_path.name, "sha256": _sha256_file(curves_path), "curve_source": curves_meta.get("curve_source")},
    }
    if train_path is not None:
        inputs_meta["train_library"] = {"name": train_path.name, "sha256": _sha256_file(train_path)}
    if exam_path is not None:
        inputs_meta["exam_library"] = {"name": exam_path.name, "sha256": _sha256_file(exam_path)}

    report: dict[str, Any] = {
        "kind": "audit_library",
        "config": {
            "sample_draws": int(args.sample_draws),
            "sigma": float(args.sigma),
            "k_nearest": int(args.k_nearest),
            "audit_turn": int(args.audit_turn),
            "max_turn": int(args.max_turn),
            "seed": int(args.seed),
        },
        "inputs": inputs_meta,
        "hidden_player_fields": hidden,
        "split_overlap_seeds": isolation["overlap_count"],
        "source_seed_isolation": isolation,
        "effective_unique_entries": eff_table,
        "tier_diversity_summary": tier_summary,
        "diversity": diversity,
        "manifest": build_manifest(
            kind="audit_library",
            model_cfg=None,
            train_cfg=None,
            model=None,
            n_gpus=0,
            seedset=int(args.seed),
            extra={
                "library_sha256": inputs_meta["library"]["sha256"],
                "curves_sha256": inputs_meta["curves"]["sha256"],
            },
        ),
    }

    write_manifest(out_path, report)
    print(
        f"[audit_library] wrote {out_path.name}: "
        f"injected={hidden['injected']}, "
        f"uncopied_keys={len(hidden['uncopied_top_level_keys'])} "
        f"(retained={hidden['retained_host_count']}), "
        f"split_overlap_seeds={report['split_overlap_seeds']}, "
        f"min_Neff={ {t: round(s['min_effective_unique_entries'], 2) for t, s in tier_summary.items()} }",
        flush=True,
    )
    failed = False
    if not hidden["injected"]:
        print(
            "[audit_library] ERROR: LibrarySeatController.on_turn_start did not inject; "
            "hidden-field round-trip audit is inconclusive",
            file=sys.stderr,
        )
        failed = True
    if isolation["checked"] and (isolation["overlap_count"] or 0) > 0:
        print(
            f"[audit_library] ERROR: source_seed leakage detected between train and exam "
            f"({isolation['overlap_count']} overlapping seeds; sample={isolation['overlap_sample'][:5]})",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
