#!/usr/bin/env python3
"""Zero-Training-Cost Offline RL Dynamics & Counterfactual Upgrade Probe (Patch 37.2).

Designed to diagnose late-stage PPO plateaus without spending GPU training hours:
  Part A — Action-Loop & Mid-Game Trajectory Audit:
    Rolls out one or more checkpoints on independent dev seeds (`5_600_000+`, disjoint from all
    frozen exam ranges and library source seeds) against target Rust opponent suites (default:
    `steep_curve_A` and `T4_dev`), recording:
      - Executed action distribution across all 10 groups & `decisions_per_game`
      - Exact degenerate zero-cost action churn:
          * `freeze_then_refresh`: executed Freeze followed by Refresh on the same turn
          * `freeze_per_turn_hist`: per-turn Freeze multiplicity (0 / 1 / 2 / 3+)
          * `immediate_move_undo`: Move(to, from) or adjacent Move(from, to) immediately reversing
            the previous Move on the same turn
          * `zero_value_churn_frac`: (freeze_then_refresh + immediate_move_undo) / accepted_actions
      - Per-turn (`T6..T10, T12, T14`) survival, mean tier, board-stat quantiles, health+armor, unspent gold.

  Part B — Paired Counterfactual "Upgrade Now vs Top Non-Upgrade" Rollout Probe:
    Samples up to `n_states` (default 256, stratified across Turns 6..10, <= 1 state per (game, turn))
    Recruit-phase states where `Upgrade` (action 3) is legal. From the EXACT cloned simulator state
    (`BatchEnv.save` / `BatchEnv.load`), runs `k_rollouts` (default 4) paired continuations per state:
      - Branch A (`upgrade`): forces `Upgrade` on step 0, then hands control to the same policy (`sample`)
      - Branch B (`non_upgrade`): forces the policy's highest-probability legal non-Upgrade action on
        step 0, then hands control to the same policy (`sample`)
    Both branches share identical Rust `LibrarySpec` opponent draws (`Episode.index`) and action-sampling
    RNG streams per `(state_i, rollout_r)`. Aggregates paired differences at the state cluster level
    (`n = n_states` independent states) with 95% bootstrap CIs, stratified by turn, current tier,
    health+armor, and the policy's original `P(Upgrade | legal)`.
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

from autotavern_rl.action_filter import A_FREEZE, A_MOVE_START, F_TURN, N_BOARD, ActionFilter  # noqa: E402
from autotavern_rl.arena import load_policy  # noqa: E402
from autotavern_rl.artifact_sync import upload_file  # noqa: E402
from autotavern_rl.diagnose import extract_game_json, turn_snapshot  # noqa: E402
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
from autotavern_rl.watchdog import ACTION_GROUPS  # noqa: E402

A_END_TURN = 0
A_REFRESH = 1
A_UPGRADE = 3

DEFAULT_PROBE_SEED_BASE = 5_600_000  # disjoint from frozen exam ranges & breakout dev seeds (5_500_000)
DEFAULT_STEEP_KNOTS = {1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5}
DEFAULT_PROBE_TURNS = (6, 7, 8, 9, 10)
DIAG_TURNS = (6, 7, 8, 9, 10, 12, 14)

_RESERVED_EVAL_RANGES: tuple[tuple[str, int, int], ...] = (
    ("SEEDSET_SELECT", SEEDSET_SELECT, SEEDSET_SELECT + _SEEDSET_STRIDE),
    ("SEEDSET_ACCEPT", SEEDSET_ACCEPT, SEEDSET_ACCEPT + _SEEDSET_STRIDE),
    ("SEEDSET_SMOKE", SEEDSET_SMOKE, SEEDSET_SMOKE + _SEEDSET_STRIDE),
    ("SEEDSET_FINAL", SEEDSET_FINAL, SEEDSET_FINAL + _SEEDSET_STRIDE),
)

_ACTION_GROUP_LUT: list[str] = ["unknown"] * 245
for _gname, _glo, _ghi in ACTION_GROUPS:
    for _ai in range(_glo, _ghi):
        _ACTION_GROUP_LUT[_ai] = _gname


def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _det_u01(seed_base: int, key_a: int, key_b: int) -> float:
    h = _splitmix64(int(seed_base))
    h = _splitmix64(h ^ ((int(key_a) * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF))
    h = _splitmix64(h ^ ((int(key_b) * 0xA5A3564E27F8862D) & 0xFFFFFFFFFFFFFFFF))
    return float(h >> 11) * (1.0 / float(1 << 53))


def _sample_legal_action_det(
    probs_row: np.ndarray,
    legal_mask_row: np.ndarray,
    *,
    seed_base: int,
    key_a: int,
    key_b: int,
) -> int:
    legal_idx = np.flatnonzero(legal_mask_row)
    if legal_idx.size == 0:
        raise RuntimeError(f"Zero legal actions for key=({key_a}, {key_b})")
    if legal_idx.size == 1:
        return int(legal_idx[0])
    p_leg = np.asarray(probs_row[legal_idx], dtype=np.float64)
    p_leg = np.where(np.isfinite(p_leg) & (p_leg > 0.0), p_leg, 0.0)
    total = float(p_leg.sum())
    if total <= 0.0:
        return int(legal_idx[0])
    cdf = np.cumsum(p_leg / total)
    cdf[-1] = 1.0
    u = _det_u01(seed_base, key_a, key_b)
    pos = int(np.searchsorted(cdf, u, side="right"))
    return int(legal_idx[min(pos, int(legal_idx.size) - 1)])


def _validate_probe_seeds(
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
                f"Probe seed range [{lo}, {hi}) overlaps reserved frozen exam range {name} [{r_lo}, {r_hi})"
            )
    if forbidden_source_seeds:
        overlap = [s for s in range(lo, hi) if s in forbidden_source_seeds]
        if overlap:
            raise ValueError(
                f"Probe seed range [{lo}, {hi}) overlaps {len(overlap)} library source_seed(s) "
                f"(first: {overlap[0]})"
            )


def _resolve_push_run(push_run: str | None, out_path: Path) -> str | None:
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


def _paired_bootstrap_mean(
    diffs: np.ndarray | list[float],
    *,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "sig": False}
    mean_v = float(arr.mean())
    if n == 1:
        return {"n": 1, "mean": round(mean_v, 4), "ci95": [round(mean_v, 4), round(mean_v, 4)], "sig": False}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, 0.025))
    hi = float(np.quantile(means, 0.975))
    return {
        "n": n,
        "mean": round(mean_v, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "sig": bool(lo > 0.0 or hi < 0.0),
    }


class ActionLoopTracker:
    """Exact per-turn accounting of executed actions, Freeze->Refresh churn, and immediate Move-undos."""

    def __init__(self, n_slots: int) -> None:
        self.n_slots = int(n_slots)
        self.cur_turn = np.full(self.n_slots, -1, dtype=np.int64)
        self.freezes_this_turn = np.zeros(self.n_slots, dtype=np.int64)
        self.shop_frozen_active = np.zeros(self.n_slots, dtype=bool)
        self.prev_action_was_freeze = np.zeros(self.n_slots, dtype=bool)
        self.last_move_from = np.full(self.n_slots, -1, dtype=np.int64)
        self.last_move_to = np.full(self.n_slots, -1, dtype=np.int64)

        self.total_accepted = 0
        self.group_counts: dict[str, int] = {name: 0 for name, _, _ in ACTION_GROUPS}
        self.total_freezes = 0
        self.freeze_wiped_by_refresh = 0
        self.freeze_immediate_refresh = 0
        self.freeze_kept_to_endturn = 0
        self.total_moves = 0
        self.immediate_move_undo = 0
        self.completed_turns = 0
        self.freeze_per_turn_hist: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3+": 0}

    def _flush_turn(self, slot: int) -> None:
        if self.cur_turn[slot] < 0:
            return
        self.completed_turns += 1
        fc = int(self.freezes_this_turn[slot])
        if fc == 0:
            self.freeze_per_turn_hist["0"] += 1
        elif fc == 1:
            self.freeze_per_turn_hist["1"] += 1
        elif fc == 2:
            self.freeze_per_turn_hist["2"] += 1
        else:
            self.freeze_per_turn_hist["3+"] += 1
        self.freezes_this_turn[slot] = 0
        self.shop_frozen_active[slot] = False
        self.prev_action_was_freeze[slot] = False
        self.last_move_from[slot] = -1
        self.last_move_to[slot] = -1

    def record(self, slot: int, turn_val: int, action: int) -> None:
        s = int(slot)
        t = int(turn_val)
        a = int(action)
        if self.cur_turn[s] != t:
            if self.cur_turn[s] >= 0:
                self._flush_turn(s)
            self.cur_turn[s] = t

        self.total_accepted += 1
        if 0 <= a < len(_ACTION_GROUP_LUT):
            gname = _ACTION_GROUP_LUT[a]
            self.group_counts[gname] = self.group_counts.get(gname, 0) + 1

        if a == A_FREEZE:
            self.total_freezes += 1
            self.freezes_this_turn[s] += 1
            self.shop_frozen_active[s] = True
            self.prev_action_was_freeze[s] = True
            self.last_move_from[s] = -1
            self.last_move_to[s] = -1
            return

        if a == A_REFRESH and self.shop_frozen_active[s]:
            self.freeze_wiped_by_refresh += 1
            if self.prev_action_was_freeze[s]:
                self.freeze_immediate_refresh += 1
            self.shop_frozen_active[s] = False
        elif a == A_END_TURN and self.shop_frozen_active[s]:
            self.freeze_kept_to_endturn += 1
            self.shop_frozen_active[s] = False

        self.prev_action_was_freeze[s] = False

        if a >= A_MOVE_START:
            self.total_moves += 1
            rel = a - A_MOVE_START
            f_i = rel // N_BOARD
            t_i = rel % N_BOARD
            lf = int(self.last_move_from[s])
            lt = int(self.last_move_to[s])
            if lf >= 0 and lt >= 0 and lf != lt:
                is_inv = (f_i == lt and t_i == lf) or (abs(lf - lt) == 1 and f_i == lf and t_i == lt)
                if is_inv:
                    self.immediate_move_undo += 1
            self.last_move_from[s] = f_i
            self.last_move_to[s] = t_i
        else:
            self.last_move_from[s] = -1
            self.last_move_to[s] = -1

    def finish_slot(self, slot: int) -> None:
        self._flush_turn(int(slot))
        self.cur_turn[int(slot)] = -1

    def finish_all(self) -> None:
        for s in range(self.n_slots):
            self.finish_slot(s)

    def summary(self, *, n_games: int) -> dict[str, Any]:
        tot = max(1, int(self.total_accepted))
        tot_frz = max(1, int(self.total_freezes))
        tot_mv = max(1, int(self.total_moves))
        zero_churn = int(self.freeze_wiped_by_refresh) + int(self.immediate_move_undo)
        return {
            "total_accepted_actions": int(self.total_accepted),
            "decisions_per_game": round(float(self.total_accepted) / max(1, int(n_games)), 2),
            "completed_turns": int(self.completed_turns),
            "action_fracs": {
                k: round(float(v) / float(tot), 5) for k, v in sorted(self.group_counts.items())
            },
            "freeze_total": int(self.total_freezes),
            "freeze_wiped_by_refresh": int(self.freeze_wiped_by_refresh),
            "freeze_wiped_by_refresh_frac_of_freezes": round(float(self.freeze_wiped_by_refresh) / float(tot_frz), 4),
            "freeze_immediate_refresh": int(self.freeze_immediate_refresh),
            "freeze_kept_to_endturn": int(self.freeze_kept_to_endturn),
            "freeze_per_turn_hist": dict(self.freeze_per_turn_hist),
            "move_total": int(self.total_moves),
            "immediate_move_undo": int(self.immediate_move_undo),
            "immediate_move_undo_frac_of_moves": round(float(self.immediate_move_undo) / float(tot_mv), 4),
            "zero_value_churn_count": zero_churn,
            "zero_value_churn_frac": round(float(zero_churn) / float(tot), 5),
        }


def stratify_candidates_by_turn(
    candidates: list[dict[str, Any]],
    *,
    max_states: int,
    turns: tuple[int, ...] = DEFAULT_PROBE_TURNS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select up to `max_states` candidates balanced as evenly as possible across `turns`."""
    if max_states <= 0 or not candidates:
        return []
    rng = np.random.default_rng(int(seed))
    by_turn: dict[int, list[dict[str, Any]]] = {int(t): [] for t in turns}
    for item in candidates:
        t = int(item["turn"])
        if t in by_turn:
            by_turn[t].append(item)
    for t in by_turn:
        if len(by_turn[t]) > 1:
            order = rng.permutation(len(by_turn[t]))
            by_turn[t] = [by_turn[t][int(i)] for i in order]

    selected: list[dict[str, Any]] = []
    cursors = {t: 0 for t in turns}
    while len(selected) < int(max_states):
        progressed = False
        for t in turns:
            if len(selected) >= int(max_states):
                break
            pool = by_turn[t]
            c = cursors[t]
            if c < len(pool):
                selected.append(pool[c])
                cursors[t] = c + 1
                progressed = True
        if not progressed:
            break
    return selected


def _clone_state_for_rollout(raw_saved: str, rollout_r: int) -> str:
    """Shift `Episode.index` deterministically for rollout `r` so Rust `LibrarySpec` draws stay paired."""
    if int(rollout_r) == 0:
        return raw_saved
    st = json.loads(raw_saved)
    base_idx = int(st.get("index", 0))
    st["index"] = (base_idx + int(rollout_r) * 1_009) & 0xFFFFFFFFFFFFFFFF
    return json.dumps(st)


@torch.no_grad()
def collect_base_audit_and_candidates(
    model: torch.nn.Module,
    adapter: Any,
    spec: dict[str, Any],
    *,
    n_games: int,
    seed_base: int,
    chunk_size: int,
    threads: int,
    device: torch.device,
    preset: str = "37.2",
    probe_turns: tuple[int, ...] = DEFAULT_PROBE_TURNS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Part A base rollouts, collecting exact action-loop stats + Turn 6..10 legal-upgrade snapshots."""
    cfg = build_env_config(preset=preset)
    fp_table = PRESET_PLACEMENT_REWARDS["first_place_mild"]
    probe_turn_set = set(int(t) for t in probe_turns)

    placements: list[int] = []
    candidates: list[dict[str, Any]] = []
    turn_alive: dict[int, int] = {t: 0 for t in DIAG_TURNS}
    turn_stats: dict[int, list[float]] = {t: [] for t in DIAG_TURNS}
    turn_tiers: dict[int, list[float]] = {t: [] for t in DIAG_TURNS}
    turn_hp: dict[int, list[float]] = {t: [] for t in DIAG_TURNS}
    turn_unspent: dict[int, list[float]] = {t: [] for t in DIAG_TURNS}

    loop_tracker = ActionLoopTracker(n_slots=max(1, min(int(chunk_size), int(n_games))))
    done_games = 0
    while done_games < int(n_games):
        cur_n = min(int(chunk_size), int(n_games) - done_games)
        chunk_ks = [done_games + i for i in range(cur_n)]
        chunk_seeds = [int(seed_base) + k for k in chunk_ks]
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
        seen_diag_turns: list[set[int]] = [set() for _ in range(cur_n)]
        captured_turns: list[set[int]] = [set() for _ in range(cur_n)]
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
                batch_t = adapter.encode_batch(f_m, cards[active], device=device)
                mask_t = torch.from_numpy(m_m).to(device, non_blocking=True)
                logits, values, _ = model(batch_t, mask_t)
                probs_np = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                vals_np = values.float().cpu().numpy()

                chosen = np.empty(active.size, dtype=np.int64)
                for pos_i, slot in enumerate(active):
                    s_int = int(slot)
                    chosen[pos_i] = _sample_legal_action_det(
                        probs_np[pos_i],
                        m_m[pos_i],
                        seed_base=int(seed_base),
                        key_a=chunk_ks[s_int],
                        key_b=int(decision_idx[s_int]),
                    )
                    decision_idx[s_int] += 1

                    # Capture <= 1 counterfactual candidate state per (game, turn) in probe_turns when Upgrade is legal
                    if bool(m_m[pos_i, A_UPGRADE]):
                        # Check non-upgrade legal actions exist
                        non_up_mask = m_m[pos_i].copy()
                        non_up_mask[A_UPGRADE] = False
                        if bool(non_up_mask.any()):
                            # Quick filter using raw turn float (F_TURN = turn / 20.0 in TavernGym obs)
                            raw_t_est = int(round(float(f_m[pos_i, F_TURN]) * 20.0))
                            if (raw_t_est - 1) <= max(probe_turn_set) and (raw_t_est + 1) >= min(probe_turn_set):
                                raw_st = env.save(s_int)
                                g_obj = extract_game_json(raw_st)
                                if str(g_obj.get("phase")) == "Recruit":
                                    snap = turn_snapshot(g_obj, seat=0)
                                    t_exact = int(snap["turn"])
                                    if t_exact in probe_turn_set and t_exact not in captured_turns[s_int]:
                                        captured_turns[s_int].add(t_exact)
                                        non_up_probs = np.where(non_up_mask, probs_np[pos_i], -1.0)
                                        top_non_up = int(np.argmax(non_up_probs))
                                        candidates.append(
                                            {
                                                "game_k": int(chunk_ks[s_int]),
                                                "turn": t_exact,
                                                "tier": int(snap["tier"]),
                                                "hp_armor": float(snap["health"]) + float(snap["armor"]),
                                                "gold": float(snap["gold"]),
                                                "board_stats": float(snap["board_stats"]),
                                                "p_upgrade": float(probs_np[pos_i, A_UPGRADE]),
                                                "v_pred": float(vals_np[pos_i]),
                                                "top_non_upgrade_action": top_non_up,
                                                "top_non_upgrade_group": _ACTION_GROUP_LUT[top_non_up],
                                                "top_non_upgrade_prob": float(probs_np[pos_i, top_non_up]),
                                                "raw_saved": raw_st,
                                                "af_turn": float(af.turn[s_int]),
                                                "af_moves": int(af.moves[s_int]),
                                                "af_cancels": int(af.cancels[s_int]),
                                                "af_last_move_from": int(af.last_move_from[s_int]),
                                                "af_last_move_to": int(af.last_move_to[s_int]),
                                            }
                                        )

                    # Snapshot pre-combat turn diagnostics on EndTurn
                    if int(chosen[pos_i]) == A_END_TURN:
                        raw_st = env.save(s_int)
                        g_obj = extract_game_json(raw_st)
                        if str(g_obj.get("phase")) == "Recruit":
                            snap = turn_snapshot(g_obj, seat=0)
                            turn_i = int(snap["turn"])
                            if turn_i in turn_alive and turn_i not in seen_diag_turns[s_int]:
                                seen_diag_turns[s_int].add(turn_i)
                                turn_alive[turn_i] += 1
                                turn_stats[turn_i].append(float(snap["board_stats"]))
                                turn_tiers[turn_i].append(float(snap["tier"]))
                                turn_hp[turn_i].append(float(snap["health"]) + float(snap["armor"]))
                                turn_unspent[turn_i].append(float(snap["gold"]))

                acts[active] = chosen

            _, dones, info = env.step(acts)
            rej = np.asarray(info["rejected"], dtype=bool)
            if active.size > 0:
                acc = active[~rej[active]]
                if acc.size > 0:
                    af.record(acc, acts[acc])
                    consec_rej[acc] = 0
                    for s_a in acc:
                        si = int(s_a)
                        t_key = int(round(float(feats[si, F_TURN]) * 1000.0))
                        loop_tracker.record(si, t_key, int(acts[si]))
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
                    loop_tracker.finish_slot(i)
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
                f"Base probe rollout aborted ({len(abort_reasons)}/{cur_n} failed): {sample_errs}"
            )
        for i in range(cur_n):
            placements.append(int(game_pl[i]))
            loop_tracker.finish_slot(i)
        done_games += cur_n

    pl_arr = np.asarray(placements, dtype=np.float64)
    fp_arr = np.asarray([fp_table[int(p) - 1] for p in placements], dtype=np.float64)
    turns_out: dict[str, Any] = {}
    for t in DIAG_TURNS:
        turns_out[str(t)] = {
            "alive": int(turn_alive[t]),
            "alive_rate": round(float(turn_alive[t]) / max(1, len(placements)), 4),
            "tier_mean": round(float(np.mean(turn_tiers[t])), 3) if turn_tiers[t] else 0.0,
            "stats_p50": round(float(np.quantile(turn_stats[t], 0.50)), 1) if turn_stats[t] else 0.0,
            "stats_p90": round(float(np.quantile(turn_stats[t], 0.90)), 1) if turn_stats[t] else 0.0,
            "hp_armor_mean": round(float(np.mean(turn_hp[t])), 1) if turn_hp[t] else 0.0,
            "unspent_gold_mean": round(float(np.mean(turn_unspent[t])), 2) if turn_unspent[t] else 0.0,
        }

    base_summary = {
        "n_games": len(placements),
        "avg_placement": round(float(pl_arr.mean()), 4),
        "top1_rate": round(float((pl_arr == 1).mean()), 4),
        "top4_rate": round(float((pl_arr <= 4).mean()), 4),
        "first_place_mild_reward": round(float(fp_arr.mean()), 4),
        "placement_hist": [int((pl_arr == p).sum()) for p in range(1, 9)],
        "candidate_states_captured": len(candidates),
        "action_loops": loop_tracker.summary(n_games=len(placements)),
        "turns": turns_out,
    }
    return base_summary, candidates


@torch.no_grad()
def _run_counterfactual_branch_batch(
    model: torch.nn.Module,
    adapter: Any,
    spec: dict[str, Any],
    items: list[dict[str, Any]],
    *,
    branch_mode: str,
    seed_base_cf: int,
    threads: int,
    device: torch.device,
    preset: str = "37.2",
) -> list[dict[str, Any]]:
    """Run one batched chunk of cloned counterfactual rollouts (`upgrade` or `non_upgrade`)."""
    cur_n = len(items)
    if cur_n == 0:
        return []
    cfg = build_env_config(preset=preset)
    env = taverngym.BatchEnv(
        n_games=cur_n,
        seed=int(seed_base_cf) + 77,
        controlled=(0,),
        config=cfg,
        threads=int(threads),
        library=spec,
    )
    af = ActionFilter.from_model(cur_n, model)
    ep0: list[int] = [0] * cur_n
    start_turns = np.zeros(cur_n, dtype=np.int64)
    forced_actions = np.zeros(cur_n, dtype=np.int64)

    for i, it in enumerate(items):
        cand = it["cand"]
        r_idx = int(it["rollout_r"])
        env.load(i, _clone_state_for_rollout(cand["raw_saved"], r_idx))
        ep0[i] = int(env.episode_index(i))
        start_turns[i] = int(cand["turn"])
        forced_actions[i] = A_UPGRADE if branch_mode == "upgrade" else int(cand["top_non_upgrade_action"])
        af.turn[i] = float(cand["af_turn"])
        af.moves[i] = int(cand["af_moves"])
        af.cancels[i] = int(cand["af_cancels"])
        af.last_move_from[i] = int(cand["af_last_move_from"])
        af.last_move_to[i] = int(cand["af_last_move_to"])

    finished = np.zeros(cur_n, dtype=bool)
    game_pl = np.zeros(cur_n, dtype=np.int64)
    abort_reasons: dict[int, str] = {}
    forced_done = np.zeros(cur_n, dtype=bool)
    consec_rej = np.zeros(cur_n, dtype=np.int64)
    decision_idx = np.zeros(cur_n, dtype=np.int64)

    survived_next = np.zeros(cur_n, dtype=bool)
    survived_plus2 = np.zeros(cur_n, dtype=bool)
    stats_plus2 = np.full(cur_n, np.nan, dtype=np.float64)
    seen_plus2 = np.zeros(cur_n, dtype=bool)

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
                abort_reasons[zi] = f"zero_mask(slot={zi})"
            active = active[has_legal]

        forced_this_step = np.zeros(cur_n, dtype=bool)
        if active.size > 0:
            forced_slots = active[~forced_done[active]]
            policy_slots = active[forced_done[active]]

            if forced_slots.size > 0:
                for fs in forced_slots:
                    fi = int(fs)
                    fa = int(forced_actions[fi])
                    if not bool(mask[fi, fa]):
                        raise RuntimeError(
                            f"Forced counterfactual action {fa} ({branch_mode}) is illegal after load() "
                            f"for state_idx={items[fi]['state_idx']} turn={start_turns[fi]}"
                        )
                    acts[fi] = fa
                    forced_done[fi] = True
                    forced_this_step[fi] = True

            if policy_slots.size > 0:
                f_m = feats[policy_slots]
                m_m = af.apply(f_m, mask[policy_slots], policy_slots)
                batch_t = adapter.encode_batch(f_m, cards[policy_slots], device=device)
                mask_t = torch.from_numpy(m_m).to(device, non_blocking=True)
                logits, _, _ = model(batch_t, mask_t)
                probs_np = torch.softmax(logits.float(), dim=-1).cpu().numpy()

                chosen = np.empty(policy_slots.size, dtype=np.int64)
                for pos_i, slot in enumerate(policy_slots):
                    si = int(slot)
                    pair_key = int(items[si]["state_idx"]) * 32 + int(items[si]["rollout_r"])
                    chosen[pos_i] = _sample_legal_action_det(
                        probs_np[pos_i],
                        m_m[pos_i],
                        seed_base=int(seed_base_cf),
                        key_a=pair_key,
                        key_b=int(decision_idx[si]),
                    )
                    decision_idx[si] += 1

                    # Check survival at turn+1 and board stats at turn+2 on EndTurn
                    if int(chosen[pos_i]) == A_END_TURN and (not survived_next[si] or not seen_plus2[si]):
                        raw_t_est = int(round(float(f_m[pos_i, F_TURN]) * 20.0))
                        if raw_t_est >= int(start_turns[si]):
                            g_obj = extract_game_json(env.save(si))
                            if str(g_obj.get("phase")) == "Recruit":
                                snap = turn_snapshot(g_obj, seat=0)
                                t_now = int(snap["turn"])
                                if t_now >= int(start_turns[si]) + 1:
                                    survived_next[si] = True
                                if t_now >= int(start_turns[si]) + 2 and not seen_plus2[si]:
                                    seen_plus2[si] = True
                                    survived_plus2[si] = True
                                    stats_plus2[si] = float(snap["board_stats"])

                acts[policy_slots] = chosen

        _, dones, info = env.step(acts)
        rej = np.asarray(info["rejected"], dtype=bool)
        if bool((forced_this_step & rej).any()):
            bad_f = np.flatnonzero(forced_this_step & rej)
            fi = int(bad_f[0])
            raise RuntimeError(
                f"Forced counterfactual action {int(forced_actions[fi])} ({branch_mode}) was rejected by engine "
                f"for state_idx={items[fi]['state_idx']} turn={start_turns[fi]}"
            )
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
                        abort_reasons[bi] = f"consec_rejected>=10(slot={bi})"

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
                    abort_reasons[i] = f"invalid_placement={pl_val}(slot={i})"

    for i in range(cur_n):
        if not finished[i]:
            abort_reasons[i] = f"max_steps_exhausted(slot={i})"
        elif i not in abort_reasons and not (1 <= int(game_pl[i]) <= 8):
            abort_reasons[i] = f"missing_placement(slot={i})"

    if abort_reasons:
        sample_errs = "; ".join(abort_reasons[k] for k in sorted(abort_reasons)[:8])
        raise RuntimeError(f"Counterfactual {branch_mode} branch failed: {sample_errs}")

    fp_table = PRESET_PLACEMENT_REWARDS["first_place_mild"]
    out: list[dict[str, Any]] = []
    for i in range(cur_n):
        pl = int(game_pl[i])
        out.append(
            {
                "placement": pl,
                "fp_reward": float(fp_table[pl - 1]),
                "top1": 1.0 if pl == 1 else 0.0,
                "top4": 1.0 if pl <= 4 else 0.0,
                "survived_next": 1.0 if bool(survived_next[i]) else 0.0,
                "survived_plus2": 1.0 if bool(survived_plus2[i]) else 0.0,
                "stats_plus2": None if np.isnan(stats_plus2[i]) else float(stats_plus2[i]),
            }
        )
    return out


def _summarize_counterfactual_group(state_rows: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    if not state_rows:
        return {"n_states": 0}
    d_fp = [r["delta_fp_reward"] for r in state_rows]
    d_pl = [r["delta_placement"] for r in state_rows]
    d_t1 = [r["delta_top1"] for r in state_rows]
    d_t4 = [r["delta_top4"] for r in state_rows]
    d_s1 = [r["delta_survived_next"] for r in state_rows]
    d_s2 = [r["delta_survived_plus2"] for r in state_rows]
    d_bs2 = [r["delta_stats_plus2"] for r in state_rows if r["delta_stats_plus2"] is not None]
    return {
        "n_states": len(state_rows),
        "p_upgrade_median": round(float(np.median([r["p_upgrade"] for r in state_rows])), 6),
        "upgrade_fp_mean": round(float(np.mean([r["up_fp_reward"] for r in state_rows])), 4),
        "non_upgrade_fp_mean": round(float(np.mean([r["non_fp_reward"] for r in state_rows])), 4),
        "delta_fp_reward": _paired_bootstrap_mean(d_fp, seed=seed),
        "delta_placement": _paired_bootstrap_mean(d_pl, seed=seed + 1),
        "delta_top1": _paired_bootstrap_mean(d_t1, seed=seed + 2),
        "delta_top4": _paired_bootstrap_mean(d_t4, seed=seed + 3),
        "delta_survived_next": _paired_bootstrap_mean(d_s1, seed=seed + 4),
        "delta_survived_plus2": _paired_bootstrap_mean(d_s2, seed=seed + 5),
        "delta_stats_plus2_both_alive": _paired_bootstrap_mean(d_bs2, seed=seed + 6),
    }


def run_counterfactual_upgrade_probe(
    model: torch.nn.Module,
    adapter: Any,
    spec: dict[str, Any],
    selected_candidates: list[dict[str, Any]],
    *,
    k_rollouts: int = 4,
    chunk_size: int = 128,
    seed_base_cf: int = 9_100_000,
    threads: int = 8,
    device: torch.device,
    preset: str = "37.2",
) -> dict[str, Any]:
    """Run paired `upgrade` vs `non_upgrade` rollouts for all selected states and compute stratified CIs."""
    if not selected_candidates:
        return {"n_states": 0, "k_rollouts": int(k_rollouts), "overall": {"n_states": 0}}

    work_items: list[dict[str, Any]] = []
    for s_idx, cand in enumerate(selected_candidates):
        for r_idx in range(int(k_rollouts)):
            work_items.append({"state_idx": s_idx, "rollout_r": r_idx, "cand": cand})

    up_results: list[dict[str, Any]] = []
    non_results: list[dict[str, Any]] = []
    for start in range(0, len(work_items), int(chunk_size)):
        sub = work_items[start : start + int(chunk_size)]
        up_results.extend(
            _run_counterfactual_branch_batch(
                model,
                adapter,
                spec,
                sub,
                branch_mode="upgrade",
                seed_base_cf=seed_base_cf,
                threads=threads,
                device=device,
                preset=preset,
            )
        )
        non_results.extend(
            _run_counterfactual_branch_batch(
                model,
                adapter,
                spec,
                sub,
                branch_mode="non_upgrade",
                seed_base_cf=seed_base_cf,
                threads=threads,
                device=device,
                preset=preset,
            )
        )

    # Collapse k_rollouts per state into independent state-cluster means
    state_rows: list[dict[str, Any]] = []
    k = int(k_rollouts)
    for s_idx, cand in enumerate(selected_candidates):
        u_slice = up_results[s_idx * k : (s_idx + 1) * k]
        n_slice = non_results[s_idx * k : (s_idx + 1) * k]
        bs2_diffs = [
            float(u["stats_plus2"]) - float(n["stats_plus2"])
            for u, n in zip(u_slice, n_slice)
            if u["stats_plus2"] is not None and n["stats_plus2"] is not None
        ]
        state_rows.append(
            {
                "turn": int(cand["turn"]),
                "tier": int(cand["tier"]),
                "hp_armor": float(cand["hp_armor"]),
                "p_upgrade": float(cand["p_upgrade"]),
                "top_non_upgrade_group": str(cand["top_non_upgrade_group"]),
                "up_fp_reward": float(np.mean([u["fp_reward"] for u in u_slice])),
                "non_fp_reward": float(np.mean([n["fp_reward"] for n in n_slice])),
                "delta_fp_reward": float(np.mean([u["fp_reward"] - n["fp_reward"] for u, n in zip(u_slice, n_slice)])),
                "delta_placement": float(np.mean([u["placement"] - n["placement"] for u, n in zip(u_slice, n_slice)])),
                "delta_top1": float(np.mean([u["top1"] - n["top1"] for u, n in zip(u_slice, n_slice)])),
                "delta_top4": float(np.mean([u["top4"] - n["top4"] for u, n in zip(u_slice, n_slice)])),
                "delta_survived_next": float(
                    np.mean([u["survived_next"] - n["survived_next"] for u, n in zip(u_slice, n_slice)])
                ),
                "delta_survived_plus2": float(
                    np.mean([u["survived_plus2"] - n["survived_plus2"] for u, n in zip(u_slice, n_slice)])
                ),
                "delta_stats_plus2": float(np.mean(bs2_diffs)) if bs2_diffs else None,
            }
        )

    by_turn = {
        str(t): _summarize_counterfactual_group([r for r in state_rows if r["turn"] == t], seed=100 + t)
        for t in DEFAULT_PROBE_TURNS
    }
    by_tier = {
        "tier_1": _summarize_counterfactual_group([r for r in state_rows if r["tier"] <= 1], seed=201),
        "tier_2": _summarize_counterfactual_group([r for r in state_rows if r["tier"] == 2], seed=202),
        "tier_3plus": _summarize_counterfactual_group([r for r in state_rows if r["tier"] >= 3], seed=203),
    }
    by_hp = {
        "hp_ge_25": _summarize_counterfactual_group([r for r in state_rows if r["hp_armor"] >= 25.0], seed=301),
        "hp_lt_25": _summarize_counterfactual_group([r for r in state_rows if r["hp_armor"] < 25.0], seed=302),
    }
    by_p_up = {
        "p_lt_1e4": _summarize_counterfactual_group([r for r in state_rows if r["p_upgrade"] < 1e-4], seed=401),
        "p_1e4_to_1e2": _summarize_counterfactual_group(
            [r for r in state_rows if 1e-4 <= r["p_upgrade"] < 1e-2], seed=402
        ),
        "p_ge_1e2": _summarize_counterfactual_group([r for r in state_rows if r["p_upgrade"] >= 1e-2], seed=403),
    }
    non_up_groups: dict[str, int] = {}
    for r in state_rows:
        g = r["top_non_upgrade_group"]
        non_up_groups[g] = non_up_groups.get(g, 0) + 1

    return {
        "n_states": len(state_rows),
        "k_rollouts": int(k_rollouts),
        "total_paired_trajectories": len(state_rows) * int(k_rollouts),
        "top_non_upgrade_group_counts": dict(sorted(non_up_groups.items(), key=lambda kv: -kv[1])),
        "overall": _summarize_counterfactual_group(state_rows, seed=42),
        "by_turn": by_turn,
        "by_tier": by_tier,
        "by_hp": by_hp,
        "by_p_upgrade": by_p_up,
    }


def _build_probe_suites(
    suite_names: list[str],
    ex_entries: list[dict[str, Any]],
    curves: dict[str, dict[int, float]],
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    by_turn = group_by_turn(ex_entries)
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for name in suite_names:
        if name == "steep_curve_A":
            spec, cstats = compile_rust_library_spec(
                by_turn,
                curves,
                seats=[1, 2, 3, 4, 5, 6, 7],
                rung_mix=[{"knots": DEFAULT_STEEP_KNOTS, "weight": 1.0}],
                sigma=0.25,
                pool_size_per_round=256,
                k_nearest=8,
                run_seed=888_001,
                late=20,
                extras=True,
                compile_seed=888_001,
            )
        elif name == "T4_dev":
            spec, cstats = compile_rust_library_spec(
                by_turn,
                curves,
                seats=[1, 2, 3, 4, 5, 6, 7],
                rung_mix=[{"rung": 4.0, "weight": 1.0}],
                sigma=0.25,
                pool_size_per_round=256,
                k_nearest=8,
                run_seed=888_004,
                late=20,
                extras=True,
                compile_seed=888_004,
            )
        elif name == "T3_dev":
            spec, cstats = compile_rust_library_spec(
                by_turn,
                curves,
                seats=[1, 2, 3, 4, 5, 6, 7],
                rung_mix=[{"rung": 3.0, "weight": 1.0}],
                sigma=0.25,
                pool_size_per_round=256,
                k_nearest=8,
                run_seed=888_003,
                late=20,
                extras=True,
                compile_seed=888_003,
            )
        else:
            raise ValueError(f"Unsupported probe suite {name!r}; expected steep_curve_A, T4_dev, or T3_dev")
        verify_rust_library_spec(spec, preset="37.2", controlled=(0,), check_steps=4, fail_on_dropped=True)
        out.append((name, spec, cstats))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline RL Dynamics & Counterfactual Upgrade Probe (Patch 37.2)")
    ap.add_argument("--ckpt", action="append", required=True, help="Named checkpoint as label=/path/to/ckpt.pt")
    ap.add_argument("--exam-library", required=True, help="Frozen exam bot library (.jsonl.gz)")
    ap.add_argument("--curves", required=True, help="Calibrated 37.2 tier curves (.json)")
    ap.add_argument("--suites", default="steep_curve_A,T4_dev", help="Comma-separated suites (steep_curve_A,T4_dev,T3_dev)")
    ap.add_argument("--n-base-games", type=int, default=128, help="Base rollout games per suite for action audit & state sampling")
    ap.add_argument("--n-states", type=int, default=256, help="Max stratified T6..T10 legal-upgrade states per suite")
    ap.add_argument("--k-rollouts", type=int, default=4, help="Paired continuation rollouts per counterfactual state")
    ap.add_argument("--seed-base", type=int, default=DEFAULT_PROBE_SEED_BASE)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="Output JSON report path")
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
        if not lbl or lbl in seen_labels:
            raise ValueError(f"Invalid or duplicate --ckpt label: {lbl!r}")
        seen_labels.add(lbl)
        named_ckpts.append((lbl, Path(p_str.strip())))

    exam_lib_path = Path(args.exam_library)
    curves_path = Path(args.curves)
    out_p = Path(args.out)

    out_resolved = out_p.resolve()
    for in_lbl, in_path in [
        ("exam-library", exam_lib_path),
        ("curves", curves_path),
        *[(f"ckpt:{lbl}", cp) for lbl, cp in named_ckpts],
    ]:
        if out_resolved == in_path.resolve():
            raise ValueError(f"Refusing to overwrite input {in_lbl} with --out: {out_p.name}")

    ex_entries, ex_meta = load_library(exam_lib_path)
    if ex_meta.get("split") != "exam":
        raise ValueError(f"--exam-library must have split='exam', got {ex_meta.get('split')!r}")
    if ex_meta.get("env_preset") != "37.2":
        raise ValueError(f"--exam-library must have env_preset='37.2', got {ex_meta.get('env_preset')!r}")
    if not ex_entries:
        raise ValueError(f"--exam-library is empty: {exam_lib_path.name}")

    curves, curves_meta = load_tier_curves(curves_path)
    validate_stage3_curves_meta(curves_path, curves, curves_meta, expected_preset="37.2", require_t5=True)
    forbidden_seeds = {int(e["source_seed"]) for e in ex_entries if "source_seed" in e}
    _validate_probe_seeds(int(args.seed_base), int(args.n_base_games), forbidden_source_seeds=forbidden_seeds)

    suite_names = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    suites = _build_probe_suites(suite_names, ex_entries, curves)

    dev = torch.device(args.device)
    report: dict[str, Any] = {
        "seed_base": int(args.seed_base),
        "n_base_games": int(args.n_base_games),
        "n_states_cap": int(args.n_states),
        "k_rollouts": int(args.k_rollouts),
        "suites": {},
    }

    for suite_idx, (suite_name, spec, cstats) in enumerate(suites):
        print(f"\n=== Probe Suite: {suite_name} (realized={cstats.get('realized_board_stats')}) ===", flush=True)
        suite_out: dict[str, Any] = {
            "compile_audit": {
                "realized_board_stats": cstats.get("realized_board_stats"),
                "frac_scale_clipped": cstats.get("frac_scale_clipped"),
            },
            "checkpoints": {},
        }
        for lbl, cpath in named_ckpts:
            model, adapter, _ = load_policy(cpath, dev)
            model.eval()
            base_summary, candidates = collect_base_audit_and_candidates(
                model,
                adapter,
                spec,
                n_games=int(args.n_base_games),
                seed_base=int(args.seed_base),
                chunk_size=int(args.chunk),
                threads=int(args.threads),
                device=dev,
            )
            selected = stratify_candidates_by_turn(
                candidates,
                max_states=int(args.n_states),
                turns=DEFAULT_PROBE_TURNS,
                seed=42 + suite_idx,
            )
            cf_summary = run_counterfactual_upgrade_probe(
                model,
                adapter,
                spec,
                selected,
                k_rollouts=int(args.k_rollouts),
                chunk_size=int(args.chunk),
                seed_base_cf=9_100_000 + suite_idx * 100_000,
                threads=int(args.threads),
                device=dev,
            )
            al = base_summary["action_loops"]
            ov = cf_summary["overall"]
            dfp = ov.get("delta_fp_reward") or {}
            print(
                f"  [{lbl}] base: pl={base_summary['avg_placement']:.2f} dec/g={al['decisions_per_game']:.1f} "
                f"frz_wiped={al['freeze_wiped_by_refresh']}/{al['freeze_total']} "
                f"({al['freeze_wiped_by_refresh_frac_of_freezes']*100:.1f}%) "
                f"mv_undo={al['immediate_move_undo']}/{al['move_total']} "
                f"({al['immediate_move_undo_frac_of_moves']*100:.1f}%) "
                f"churn={al['zero_value_churn_frac']*100:.2f}% | "
                f"CF(n={cf_summary['n_states']}x{args.k_rollouts}): "
                f"d_fp={dfp.get('mean')} CI={dfp.get('ci95')}",
                flush=True,
            )
            suite_out["checkpoints"][lbl] = {
                "ckpt_name": cpath.name,
                "base_audit": base_summary,
                "counterfactual_upgrade": cf_summary,
            }
        report["suites"][suite_name] = suite_out

    _write_json_atomic(out_p, report)
    print(f"\n[probe_phase2c_dynamics] Saved report to {out_p.name}", flush=True)

    target_run = _resolve_push_run(args.push_run, out_p)
    if target_run:
        try:
            ok = upload_file(out_p, target_run, "diagnose")
            if ok:
                print(
                    f"[probe_phase2c_dynamics] Uploaded {out_p.name} -> VPS {target_run}/diagnose/{out_p.name}",
                    flush=True,
                )
            else:
                print(
                    f"[probe_phase2c_dynamics] VPS upload skipped/unavailable for {target_run}/diagnose/{out_p.name}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[probe_phase2c_dynamics] VPS upload warning (non-fatal): {type(exc).__name__}: {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
