#!/usr/bin/env python3
"""Gate 1 / Gate 2 Breakout Diagnostic Evaluator (Patch 37.2).

Evaluates one or more checkpoints on identical dev seeds against:
  1. Steep late-game multiplier-knot opponent curve (default: T1-6 1.0x -> T8 1.75x -> T10 5.25x -> T15 11.5x)
     using the frozen exam bot entries (`s3_exam_37_2.jsonl.gz`), and
  2. Optional held-out unscaled policy-snapshot library (e.g. Arm B dev shard, `1.0x`).

Measures all Gate 1/2 acceptance criteria:
  - Per-turn survival (`T6..T14`), survivor board-stat quantiles (p50/p90), mean Tavern Tier
  - Games reaching Tavern Tier >= 4 by Turn 12 (`n_reached_tier4_by_t12`)
  - Games reaching Tier >= 4 by Turn 12 AND subsequently fielding genuine Tier 4-6 shop-pool minions
    (`n_tier4_shop_active`, verified via engine catalog `in_pool` / golden-of-`in_pool` excluding Timewarp/tokens/Tier 7)
    + how many of those finished Top-4 (`n_tier4_shop_top4`)
  - Legal Upgrade probability quantiles (`p25/p50/p75/p90`) and chosen rate
  - `avg_placement`, `top1`, `top4`, `first_place_mild` mean reward, and paired 95% bootstrap CIs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import taverngym
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from autotavern_rl.action_filter import ActionFilter  # noqa: E402
from autotavern_rl.arena import load_policy  # noqa: E402
from autotavern_rl.artifact_sync import upload_file  # noqa: E402
from autotavern_rl.env_runner import build_env_config  # noqa: E402
from autotavern_rl.eval_r1 import _seeded_env  # noqa: E402
from autotavern_rl.opponent_library import (  # noqa: E402
    group_by_turn,
    load_library,
    load_tier_curves,
    validate_stage3_curves_meta,
)
from autotavern_rl.placement_reward import PRESET_PLACEMENT_REWARDS  # noqa: E402
from autotavern_rl.rust_library import compile_rust_library_spec, verify_rust_library_spec  # noqa: E402
from autotavern_rl.stats import (  # noqa: E402
    SEEDSET_ACCEPT,
    SEEDSET_FINAL,
    SEEDSET_SELECT,
    SEEDSET_SMOKE,
    _SEEDSET_STRIDE,
)

A_UPGRADE = 3
DEFAULT_DEV_SEED_BASE = 5_500_000  # disjoint from SELECT/ACCEPT/SMOKE/FINAL and train/exam library seed ranges
DEFAULT_STEEP_KNOTS = {1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5}

_RESERVED_EVAL_RANGES: tuple[tuple[str, int, int], ...] = (
    ("SEEDSET_SELECT", SEEDSET_SELECT, SEEDSET_SELECT + _SEEDSET_STRIDE),
    ("SEEDSET_ACCEPT", SEEDSET_ACCEPT, SEEDSET_ACCEPT + _SEEDSET_STRIDE),
    ("SEEDSET_SMOKE", SEEDSET_SMOKE, SEEDSET_SMOKE + _SEEDSET_STRIDE),
    ("SEEDSET_FINAL", SEEDSET_FINAL, SEEDSET_FINAL + _SEEDSET_STRIDE),
)


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _det_u01(seed_base: int, game_k: int, decision_idx: int) -> float:
    """Deterministic uniform draw in [0, 1) keyed solely by (seed_base, game_k, decision_idx)."""
    h = _splitmix64(int(seed_base))
    h = _splitmix64(h ^ ((int(game_k) * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ ((int(decision_idx) * 0xA5A3564E27F8862D) & 0xFFFFFFFFFFFFFFFF))
    return float(h >> 11) * (1.0 / float(1 << 53))


def _sample_legal_action_det(
    probs_row: np.ndarray,
    legal_mask_row: np.ndarray,
    *,
    seed_base: int,
    game_k: int,
    decision_idx: int,
) -> int:
    """Chunk-invariant categorical sampling strictly over legal actions."""
    legal_idx = np.flatnonzero(legal_mask_row)
    if legal_idx.size == 0:
        raise RuntimeError(f"Zero legal actions for game_k={game_k} decision={decision_idx}")
    if legal_idx.size == 1:
        return int(legal_idx[0])
    p_leg = np.asarray(probs_row[legal_idx], dtype=np.float64)
    p_leg = np.where(np.isfinite(p_leg) & (p_leg > 0.0), p_leg, 0.0)
    total = float(p_leg.sum())
    if total <= 0.0:
        return int(legal_idx[0])
    cdf = np.cumsum(p_leg / total)
    cdf[-1] = 1.0
    u = _det_u01(seed_base, game_k, decision_idx)
    pos = int(np.searchsorted(cdf, u, side="right"))
    return int(legal_idx[min(pos, int(legal_idx.size) - 1)])


def _non_timewarp_high_tier_cids(min_tier: int = 4, max_tier: int = 6) -> set[int]:
    """Return exact 0-based `cid` ints for genuine normal/golden shop-pool minions in `[min_tier, max_tier]`.

    Uses verified `taverngym.catalog_json()` engine fields (`kind == 'minion'`, `in_pool is True` or golden copy
    whose `normal_id` is in the shop pool, `not tier7`, `min_tier <= tier <= max_tier`), automatically excluding
    Timewarp cards (`in_pool=False`), tokens, buddies, Tier 7 cards, spells, and trinkets.
    """
    catalog = json.loads(taverngym.catalog_json())
    base_shop_ids: set[str] = set()
    for entry in catalog:
        kind = str(entry.get("kind") or "").lower()
        tier = entry.get("tier")
        card_id = str(entry.get("id") or "")
        name = str(entry.get("name") or "")
        if (
            kind == "minion"
            and entry.get("in_pool") is True
            and tier is not None
            and int(min_tier) <= int(tier) <= int(max_tier)
            and not bool(entry.get("tier7", False))
            and "timewarp" not in name.lower()
            and "_giant_" not in card_id.lower()
        ):
            base_shop_ids.add(card_id)

    out: set[int] = set()
    for entry in catalog:
        cid = entry.get("cid")
        tier = entry.get("tier")
        kind = str(entry.get("kind") or "").lower()
        card_id = str(entry.get("id") or "")
        normal_id = str(entry.get("normal_id") or "")
        name = str(entry.get("name") or "")
        if cid is None or tier is None or kind != "minion":
            continue
        if not (int(min_tier) <= int(tier) <= int(max_tier)) or bool(entry.get("tier7", False)):
            continue
        if "timewarp" in name.lower() or "_giant_" in card_id.lower():
            continue
        if card_id in base_shop_ids or (normal_id and normal_id in base_shop_ids):
            out.add(int(cid))
    return out


def _validate_eval_seeds(
    seed_base: int,
    n_games: int,
    *,
    forbidden_source_seeds: set[int] | None = None,
) -> None:
    if int(n_games) < 1:
        raise ValueError(f"n_games must be >= 1, got {n_games}")
    lo, hi = int(seed_base), int(seed_base) + int(n_games)
    for name, r_lo, r_hi in _RESERVED_EVAL_RANGES:
        if max(lo, r_lo) < min(hi, r_hi):
            raise ValueError(
                f"Gate eval seed range [{lo}, {hi}) overlaps reserved frozen exam range {name} [{r_lo}, {r_hi})"
            )
    if forbidden_source_seeds:
        overlap = [s for s in range(lo, hi) if s in forbidden_source_seeds]
        if overlap:
            raise ValueError(
                f"Gate eval seed range [{lo}, {hi}) overlaps {len(overlap)} library source_seed(s) "
                f"(first: {overlap[0]})"
            )


def _resolve_push_run(push_run: str | None, out_path: Path) -> str | None:
    """Resolve target VPS run name for automatic diagnose upload.

    - `'none'` / empty: disable upload
    - `'auto'`: infer `<run_name>` when `out_path` sits under `.../runs/<run_name>/...`, else None
    - any other string: use verbatim as run name
    """
    raw = (push_run or "").strip()
    if not raw or raw.lower() == "none":
        return None
    if raw.lower() != "auto":
        return raw
    parts = out_path.resolve().parts
    for idx in range(len(parts) - 2, 0, -1):
        if parts[idx - 1] == "runs" and parts[idx]:
            return str(parts[idx])
    return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


@torch.no_grad()
def evaluate_checkpoint_on_spec(
    ckpt_path: Path,
    spec: dict[str, Any],
    *,
    n_games: int = 256,
    seed_base: int = DEFAULT_DEV_SEED_BASE,
    chunk_size: int = 128,
    decoding: str = "sample",
    threads: int = 8,
    device: str = "cuda",
    preset: str = "37.2",
) -> dict[str, Any]:
    from autotavern_rl.diagnose import extract_game_json, turn_snapshot

    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    dev = torch.device(device)
    model, adapter, _ = load_policy(ckpt_path, dev)
    model.eval()
    high_tier_cids = _non_timewarp_high_tier_cids(min_tier=4, max_tier=6)
    fp_table = PRESET_PLACEMENT_REWARDS["first_place_mild"]

    placements: list[int] = []
    reached_t4_by_12: list[bool] = []
    t4_shop_active: list[bool] = []
    first_t4_turns: list[int] = []
    upgrade_probs: list[float] = []
    upgrade_chosen = 0
    upgrade_legal = 0

    turn_alive: dict[int, int] = {t: 0 for t in (6, 8, 9, 10, 12, 14)}
    turn_stats: dict[int, list[float]] = {t: [] for t in (6, 8, 9, 10, 12, 14)}
    turn_tiers: dict[int, list[float]] = {t: [] for t in (6, 8, 9, 10, 12, 14)}

    deterministic = decoding == "greedy"
    rng_seed_base = int(seed_base)
    cfg = build_env_config(preset=preset)

    done_games = 0
    while done_games < int(n_games):
        cur_n = min(int(chunk_size), int(n_games) - done_games)
        chunk_ks = [done_games + i for i in range(cur_n)]
        chunk_seeds = [rng_seed_base + k for k in chunk_ks]
        env = _seeded_env(
            chunk_seeds,
            controlled=(0,),
            threads=int(threads),
            config=cfg,
            library=spec,
            game_ks=chunk_ks,
        )

        af = ActionFilter.from_model(cur_n, model)
        finished = np.zeros(cur_n, dtype=bool)
        game_pl = np.zeros(cur_n, dtype=np.int64)
        abort_reasons: dict[int, str] = {}
        ep0 = [int(env.episode_index(i)) for i in range(cur_n)]
        seen_turns: list[set[int]] = [set() for _ in range(cur_n)]
        g_t4_turn = np.full(cur_n, 999, dtype=np.int64)
        g_t4_shop = np.zeros(cur_n, dtype=bool)
        consec_rej = np.zeros(cur_n, dtype=np.int64)
        decision_idx = np.zeros(cur_n, dtype=np.int64)

        for _ in range(4000):
            if bool(finished.all()):
                break
            obs = env.observe()
            ready = obs["ready"]
            feats = obs["features"]
            cards = obs["cards"]
            mask = obs["action_mask"]

            acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)
            active = np.flatnonzero(~finished & ready)
            if active.size > 0:
                has_legal = mask[active].any(axis=1)
                for s_z in active[~has_legal]:
                    zi = int(s_z)
                    finished[zi] = True
                    abort_reasons[zi] = f"zero_mask(seed={chunk_seeds[zi]})"
                active = active[has_legal]

            if active.size > 0:
                f_m = feats[active]
                m_m = af.apply(f_m, mask[active], active)
                batch_t = adapter.encode_batch(f_m, cards[active], device=dev)
                mask_t = torch.from_numpy(m_m).to(dev, non_blocking=True)
                logits, _, _ = model(batch_t, mask_t)
                probs_t = torch.softmax(logits.float(), dim=-1)
                probs_np = probs_t.cpu().numpy()

                if deterministic:
                    chosen = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
                else:
                    chosen = np.empty(active.size, dtype=np.int64)
                    for pos_i, slot in enumerate(active):
                        s_int = int(slot)
                        chosen[pos_i] = _sample_legal_action_det(
                            probs_np[pos_i],
                            m_m[pos_i],
                            seed_base=rng_seed_base,
                            game_k=chunk_ks[s_int],
                            decision_idx=int(decision_idx[s_int]),
                        )
                        decision_idx[s_int] += 1

                # Track legal Upgrade probability & choice rate
                up_legal_mask = m_m[:, A_UPGRADE]
                if bool(up_legal_mask.any()):
                    up_p = probs_np[up_legal_mask, A_UPGRADE]
                    upgrade_probs.extend(float(x) for x in up_p)
                    upgrade_legal += int(up_legal_mask.sum())
                    upgrade_chosen += int((chosen[up_legal_mask] == A_UPGRADE).sum())

                # Snapshot final pre-combat board/tier whenever a game submits EndTurn (action 0)
                for slot, act_i in zip(active, chosen):
                    if int(act_i) != 0:
                        continue
                    s_int = int(slot)
                    raw_st = env.save(s_int)
                    g_obj = extract_game_json(raw_st)
                    if str(g_obj.get("phase")) != "Recruit":
                        continue
                    snap = turn_snapshot(g_obj, seat=0)
                    turn_i = int(snap["turn"])
                    tier_i = int(snap["tier"])
                    bs_i = float(snap["board_stats"])
                    if tier_i >= 4 and turn_i < int(g_t4_turn[s_int]):
                        g_t4_turn[s_int] = turn_i
                    if int(g_t4_turn[s_int]) <= 12 and turn_i >= int(g_t4_turn[s_int]):
                        p0_board = (g_obj.get("players") or [{}])[0].get("board") or []
                        if any(
                            m.get("card") is not None and int(m["card"]) in high_tier_cids
                            for m in p0_board
                            if isinstance(m, dict)
                        ):
                            g_t4_shop[s_int] = True
                    if turn_i in turn_alive and turn_i not in seen_turns[s_int]:
                        seen_turns[s_int].add(turn_i)
                        turn_alive[turn_i] += 1
                        turn_stats[turn_i].append(bs_i)
                        turn_tiers[turn_i].append(float(tier_i))

                acts[active] = chosen

            # Unified step & terminal tracking (never drops terminal info when active.size == 0)
            _, dones, info = env.step(acts)
            rej = np.asarray(info["rejected"], dtype=bool)
            if active.size > 0:
                acc = active[~rej[active]]
                if acc.size > 0:
                    af.record(acc, acts[acc])
                    consec_rej[acc] = 0
                bad = active[rej[active]]
                if bad.size > 0:
                    consec_rej[bad] += 1
                    for s_b in bad[consec_rej[bad] >= 10]:
                        bi = int(s_b)
                        if not finished[bi]:
                            finished[bi] = True
                            abort_reasons[bi] = f"consec_rejected>=10(seed={chunk_seeds[bi]})"

            pls = np.asarray(info["placement"], dtype=np.int64)
            for i in range(cur_n):
                if finished[i]:
                    continue
                if bool(dones[i]) or int(env.episode_index(i)) != int(ep0[i]):
                    finished[i] = True
                    pl_val = int(pls[i])
                    if 1 <= pl_val <= 8:
                        game_pl[i] = pl_val
                    else:
                        abort_reasons[i] = f"invalid_placement={pl_val}(seed={chunk_seeds[i]})"

        for i in range(cur_n):
            if not finished[i]:
                abort_reasons[i] = f"max_steps_exhausted(seed={chunk_seeds[i]})"
            elif i not in abort_reasons and not (1 <= int(game_pl[i]) <= 8):
                abort_reasons[i] = f"missing_placement(seed={chunk_seeds[i]})"

        if abort_reasons:
            sample_errs = "; ".join(abort_reasons[k] for k in sorted(abort_reasons)[:8])
            raise RuntimeError(
                f"Gate evaluation aborted: {len(abort_reasons)}/{cur_n} game(s) failed to finish with a valid "
                f"placement in 1..8 ({sample_errs}); refusing to fabricate placement=8"
            )

        for i in range(cur_n):
            placements.append(int(game_pl[i]))
            r_t4 = int(g_t4_turn[i]) <= 12
            reached_t4_by_12.append(r_t4)
            t4_shop_active.append(bool(r_t4 and g_t4_shop[i]))
            if int(g_t4_turn[i]) < 999:
                first_t4_turns.append(int(g_t4_turn[i]))
        done_games += cur_n

    pl_arr = np.asarray(placements, dtype=np.float64)
    fp_arr = np.asarray([fp_table[int(p) - 1] for p in placements], dtype=np.float64)
    up_arr = np.asarray(upgrade_probs, dtype=np.float64) if upgrade_probs else np.zeros(1, dtype=np.float64)

    turn_summary = {}
    for t in (6, 8, 9, 10, 12, 14):
        st_l = turn_stats[t]
        tr_l = turn_tiers[t]
        turn_summary[str(t)] = {
            "alive": int(turn_alive[t]),
            "alive_rate": round(float(turn_alive[t]) / max(1, len(placements)), 4),
            "tier_mean": round(float(np.mean(tr_l)), 3) if tr_l else 0.0,
            "stats_p50": round(float(np.quantile(st_l, 0.50)), 1) if st_l else 0.0,
            "stats_p90": round(float(np.quantile(st_l, 0.90)), 1) if st_l else 0.0,
        }

    t4_shop_top4 = sum(1 for ok, p in zip(t4_shop_active, placements) if ok and p <= 4)
    return {
        "ckpt_name": ckpt_path.name,
        "n_games": len(placements),
        "decoding": decoding,
        "avg_placement": round(float(pl_arr.mean()), 4),
        "top1_rate": round(float((pl_arr == 1).mean()), 4),
        "top4_rate": round(float((pl_arr <= 4).mean()), 4),
        "first_place_mild_reward": round(float(fp_arr.mean()), 4),
        "placement_hist": [int((pl_arr == p).sum()) for p in range(1, 9)],
        "n_reached_tier4_by_t12": int(sum(reached_t4_by_12)),
        "n_tier4_shop_active": int(sum(t4_shop_active)),
        "n_tier4_shop_top4": int(t4_shop_top4),
        "first_t4_turn_median": round(float(np.median(first_t4_turns)), 1) if first_t4_turns else None,
        "upgrade_legal_count": int(upgrade_legal),
        "upgrade_chosen_count": int(upgrade_chosen),
        "upgrade_chosen_rate": round(float(upgrade_chosen) / max(1, upgrade_legal), 5),
        "upgrade_prob_quantiles": {
            "p25": round(float(np.quantile(up_arr, 0.25)), 5),
            "p50": round(float(np.quantile(up_arr, 0.50)), 5),
            "p75": round(float(np.quantile(up_arr, 0.75)), 5),
            "p90": round(float(np.quantile(up_arr, 0.90)), 5),
        },
        "turns": turn_summary,
        "placements": placements,
    }


def _paired_ci(pl_a: list[int], pl_b: list[int], seed: int = 42, n_boot: int = 4000) -> dict[str, Any]:
    a = np.asarray(pl_a, dtype=np.float64)
    b = np.asarray(pl_b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boot = diff[idx].mean(axis=1)
    return {
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired Gate 1/2 Breakout Evaluator (steep curve + snapshot)")
    ap.add_argument("--ckpt", action="append", required=True, help="Named checkpoint as label=/path/to/ckpt.pt")
    ap.add_argument("--exam-library", required=True, help="Frozen exam bot library (.jsonl.gz)")
    ap.add_argument("--curves", required=True, help="Calibrated 37.2 tier curves (.json)")
    ap.add_argument("--snapshot-eval-library", default=None, help="Optional held-out dev snapshot library (.jsonl.gz)")
    ap.add_argument("--n-games", type=int, default=256)
    ap.add_argument("--seed-base", type=int, default=DEFAULT_DEV_SEED_BASE)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--decoding", default="sample", choices=("sample", "greedy"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="Output JSON summary path")
    ap.add_argument(
        "--push-run",
        default="auto",
        help="VPS run name to upload JSON under diagnose/ ('auto' infers from .../runs/<run>/..., 'none' disables)",
    )
    args = ap.parse_args(argv)

    named_ckpts: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    for raw in args.ckpt:
        if "=" not in raw:
            raise ValueError(f"--ckpt must be label=path, got {raw!r}")
        lbl_raw, p_str = raw.split("=", 1)
        lbl = lbl_raw.strip()
        if not lbl:
            raise ValueError(f"--ckpt label must be non-empty, got {raw!r}")
        if lbl in seen_labels:
            raise ValueError(f"Duplicate --ckpt label: {lbl!r}")
        seen_labels.add(lbl)
        named_ckpts.append((lbl, Path(p_str.strip())))

    exam_lib_path = Path(args.exam_library)
    curves_path = Path(args.curves)
    snap_lib_path = Path(args.snapshot_eval_library) if args.snapshot_eval_library else None
    out_p = Path(args.out)

    # P0 guard: refuse to overwrite any input checkpoint, library, or curves file before loading anything
    out_resolved = out_p.resolve()
    input_paths: list[tuple[str, Path]] = [
        ("exam-library", exam_lib_path),
        ("curves", curves_path),
        *[(f"ckpt:{lbl}", cp) for lbl, cp in named_ckpts],
    ]
    if snap_lib_path is not None:
        input_paths.append(("snapshot-eval-library", snap_lib_path))
    for in_lbl, in_path in input_paths:
        if out_resolved == in_path.resolve():
            raise ValueError(f"Refusing to overwrite input {in_lbl} with --out: {out_p.name}")

    ex_entries, ex_meta = load_library(exam_lib_path)
    if ex_meta.get("split") != "exam":
        raise ValueError(
            f"--exam-library must have split='exam', got split={ex_meta.get('split')!r} ({exam_lib_path.name})"
        )
    if ex_meta.get("env_preset") != "37.2":
        raise ValueError(
            f"--exam-library must have env_preset='37.2', got env_preset={ex_meta.get('env_preset')!r}"
        )
    if not ex_entries:
        raise ValueError(f"--exam-library is empty: {exam_lib_path.name}")

    curves, curves_meta = load_tier_curves(curves_path)
    validate_stage3_curves_meta(curves_path, curves, curves_meta, expected_preset="37.2", require_t5=True)

    forbidden_seeds = {int(e["source_seed"]) for e in ex_entries if "source_seed" in e}

    snap_entries: list[Any] | None = None
    if snap_lib_path is not None:
        snap_entries, snap_meta = load_library(snap_lib_path)
        if snap_meta.get("split") != "exam":
            raise ValueError(
                f"--snapshot-eval-library must be a held-out dev/exam shard with split='exam' "
                f"(never pass a training snapshot library), got split={snap_meta.get('split')!r}"
            )
        if snap_meta.get("source") != "policy_snapshot":
            raise ValueError(
                f"--snapshot-eval-library must have source='policy_snapshot', got {snap_meta.get('source')!r}"
            )
        if snap_meta.get("env_preset") != "37.2":
            raise ValueError(
                f"--snapshot-eval-library must have env_preset='37.2', got {snap_meta.get('env_preset')!r}"
            )
        if not snap_entries:
            raise ValueError(f"--snapshot-eval-library is empty: {snap_lib_path.name}")
        forbidden_seeds.update(int(e["source_seed"]) for e in snap_entries if "source_seed" in e)

    _validate_eval_seeds(int(args.seed_base), int(args.n_games), forbidden_source_seeds=forbidden_seeds)

    steep_spec, steep_stats = compile_rust_library_spec(
        group_by_turn(ex_entries),
        curves,
        seats=[1, 2, 3, 4, 5, 6, 7],
        rung_mix=[{"knots": DEFAULT_STEEP_KNOTS, "weight": 1.0}],
        sigma=0.25,
        pool_size_per_round=256,
        k_nearest=8,
        run_seed=777_001,
        late=20,
        extras=True,
        compile_seed=777_001,
    )
    verify_rust_library_spec(steep_spec, preset="37.2", controlled=(0,), check_steps=4, fail_on_dropped=True)

    suites: list[tuple[str, dict[str, Any], dict[str, Any]]] = [("steep_curve_A", steep_spec, steep_stats)]
    if snap_entries is not None:
        snap_spec, snap_stats = compile_rust_library_spec(
            {},
            curves,
            seats=[1, 2, 3, 4, 5, 6, 7],
            rung_mix=[{"source": "snapshot", "weight": 1.0}],
            sigma=0.0,
            pool_size_per_round=256,
            run_seed=777_002,
            late=20,
            extras=True,
            compile_seed=777_002,
            snapshot_entries_by_turn=group_by_turn(snap_entries),
        )
        verify_rust_library_spec(snap_spec, preset="37.2", controlled=(0,), check_steps=4, fail_on_dropped=True)
        suites.append(("snapshot_dev", snap_spec, snap_stats))

    report: dict[str, Any] = {
        "seed_base": int(args.seed_base),
        "n_games": int(args.n_games),
        "decoding": args.decoding,
        "suites": {},
    }
    for suite_name, spec, cstats in suites:
        print(f"\n=== Suite: {suite_name} (realized={cstats.get('realized_board_stats')}) ===", flush=True)
        res_by_lbl: dict[str, Any] = {}
        for lbl, cpath in named_ckpts:
            r = evaluate_checkpoint_on_spec(
                cpath,
                spec,
                n_games=args.n_games,
                seed_base=args.seed_base,
                chunk_size=args.chunk,
                decoding=args.decoding,
                threads=args.threads,
                device=args.device,
            )
            res_by_lbl[lbl] = r
            t12 = r["turns"]["12"]
            print(
                f"  {lbl:14s}: place={r['avg_placement']:.2f} top1={r['top1_rate']*100:4.1f}% "
                f"top4={r['top4_rate']*100:4.1f}% fp_r={r['first_place_mild_reward']:+.3f} | "
                f"T12(alive={t12['alive']:3d},tr={t12['tier_mean']:.2f},p50={t12['stats_p50']:.0f}) | "
                f"T4<=12={r['n_reached_tier4_by_t12']:3d} shop_hi={r['n_tier4_shop_active']:3d} "
                f"shop_top4={r['n_tier4_shop_top4']:2d} | upgr_p50={r['upgrade_prob_quantiles']['p50']:.4f}",
                flush=True,
            )
        paired: dict[str, Any] = {}
        labels = [lbl for lbl, _ in named_ckpts]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                la, lb = labels[i], labels[j]
                paired[f"{lb}_minus_{la}"] = _paired_ci(res_by_lbl[lb]["placements"], res_by_lbl[la]["placements"])
        # Strip raw placements array before writing compact report
        clean_res = {lbl: {k: v for k, v in r.items() if k != "placements"} for lbl, r in res_by_lbl.items()}
        report["suites"][suite_name] = {
            "compile_audit": {
                "realized_board_stats": cstats.get("realized_board_stats"),
                "frac_scale_clipped": cstats.get("frac_scale_clipped"),
            },
            "results": clean_res,
            "paired_placement_diffs": paired,
        }

    _write_json_atomic(out_p, report)
    print(f"\n[eval_gate_breakout] Saved report to {out_p.name}", flush=True)

    target_run = _resolve_push_run(args.push_run, out_p)
    if target_run:
        try:
            ok = upload_file(out_p, target_run, "diagnose")
            if ok:
                print(
                    f"[eval_gate_breakout] Uploaded {out_p.name} -> VPS {target_run}/diagnose/{out_p.name}",
                    flush=True,
                )
            else:
                print(
                    f"[eval_gate_breakout] VPS upload skipped/unavailable for {target_run}/diagnose/{out_p.name}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[eval_gate_breakout] VPS upload warning (non-fatal): {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
