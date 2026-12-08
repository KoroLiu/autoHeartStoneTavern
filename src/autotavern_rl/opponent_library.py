"""R1-v0 opponent library: bot-sourced seat snapshots, leak-free split, curve scaling, seat injection.

Entries are captured from engine-bot games inside the simulator (spec §5.1: never converted
from human replays). At evaluation time a `LibrarySeatController` replaces each library
seat's board / hand / tier at the start of every recruit turn with an exam entry scaled to
the target curve, injected through `BatchEnv.save(i)` / `BatchEnv.load(i, state)`. Injected
minions carry `pool_copies = 0` so they never leak into the shared card pool.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import gzip
import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import taverngym
import torch

from autotavern_rl.action_filter import ActionFilter, F_TURN
from autotavern_rl.checkpoint import _sha256_file
from autotavern_rl.env_runner import assert_env_preset_supported, build_env_config
from autotavern_rl.firestone_curves import _fill_log_linear
from autotavern_rl.provenance import write_manifest
from autotavern_rl.stats import mean_ci

LibraryEntry = TypedDict(
    "LibraryEntry",
    {
        "turn": int,
        "board": list,
        "hand": list,
        "tier": int,
        "source_seed": int,
        "source_seat": int,
        "board_stats": int,
    },
)

SCALED_FIELDS = ("atk", "hp", "max_hp", "peak_atk", "peak_hp")
SCALE_MIN, SCALE_MAX = 1.0 / 50.0, 50.0
DEFAULT_COLLECT_SEED_BASE = 7_000_000  # disjoint from the SELECT/ACCEPT/SMOKE seed sets
MAX_STALL_STEPS = 200  # Review Focus 1: library actions without turn progress before truncation
_SINK_HEALTH = 1_000_000
RELATIVE_CURVE_SOURCE = "sim_bot_relative"
DEFAULT_LADDER_RATIOS = (1.0, 1.5, 2.25, 3.375)  # T1..T4 = bot median x ratio (architecture review 2026-12-05)
DEFAULT_37_2_LADDER_RATIOS = (1.0, 1.5, 2.25, 3.375, 5.0625)  # T1..T5 (T5 exam-only headroom for Stage 3)
_TIER_NAMES = ("T1", "T2", "T3", "T4")  # collection-only: keeps the single controlled (non-sampled) seat alive
_TIER_NAMES_5 = ("T1", "T2", "T3", "T4", "T5")
DEFAULT_STAGE3_MAX_TRAIN_RUNG = 3.5


def _board_stats(board: Sequence[Mapping[str, Any]]) -> int:
    return int(sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board))


def _entry_from_player(
    p: Mapping[str, Any],
    turn: int,
    source_seed: int,
    seat: int,
    *,
    include_stats: bool = False,
) -> LibraryEntry:
    board = copy.deepcopy(list(p.get("board") or []))
    entry: dict[str, Any] = {
        "turn": int(turn),
        "board": board,
        "hand": copy.deepcopy(list(p.get("hand") or [])),
        "tier": int(p.get("tier", 1)),
        "source_seed": int(source_seed),
        "source_seat": int(seat),
        "board_stats": _board_stats(board),
    }
    if include_stats:
        if isinstance(p.get("stats"), Mapping):
            entry["stats"] = copy.deepcopy(dict(p["stats"]))
        if p.get("trinkets"):
            entry["trinkets"] = copy.deepcopy(list(p["trinkets"]))
        if p.get("secrets"):
            entry["secrets"] = copy.deepcopy(list(p["secrets"]))
    return entry  # type: ignore[return-value]


def collect_entries(
    n_games: int,
    seed_base: int = DEFAULT_COLLECT_SEED_BASE,
    threads: int = 8,
    max_turn: int = 15,
    max_steps: int = 20_000,
    *,
    include_stats: bool = False,
    preset: str | None = None,
) -> list[LibraryEntry]:
    """Snapshot every alive engine-bot seat (1..7) at the start of each recruit turn 1..max_turn.

    Bots finish their recruit actions as soon as a turn opens, so the state seen by the single
    controlled seat 0 at its first observation of a turn holds the bots' final pre-combat boards.
    Seat 0 only ends its turn and is made unkillable (it is never sampled) so the bot lobby keeps
    playing until `max_turn` instead of restarting when seat 0 would be eliminated.
    """
    eff_preset = assert_env_preset_supported(preset)
    env = taverngym.BatchEnv(
        n_games=int(n_games),
        seed=int(seed_base),
        controlled=(0,),
        config=build_env_config(preset=eff_preset),
        threads=int(threads),
    )
    n = env.n_slots
    last_f = np.full(n, -1.0, dtype=np.float32)
    sunk = np.zeros(n, dtype=bool)
    done = np.zeros(n, dtype=bool)
    episode0 = [env.episode_index(i) for i in range(n)]
    entries: list[LibraryEntry] = []
    for _ in range(int(max_steps)):
        obs = env.observe()
        for i in np.flatnonzero(~done):
            if env.episode_index(int(i)) != episode0[i]:
                done[i] = True  # the lobby ended on its own before max_turn
                continue
            f = float(obs["features"][i, F_TURN])
            if f == last_f[i]:
                continue
            last_f[i] = f
            state = json.loads(env.save(int(i)))
            g = state["game"]
            turn = int(g.get("turn", 0))
            if str(g.get("phase")) != "Recruit" or turn < 1:
                continue
            if turn > max_turn:
                done[i] = True
                continue
            for seat in range(1, len(g["players"])):
                p = g["players"][seat]
                if p.get("alive", False):
                    entries.append(_entry_from_player(p, turn, int(g["seed"]), seat, include_stats=include_stats))
            if not sunk[i]:
                g["players"][0]["health"] = _SINK_HEALTH
                env.load(int(i), json.dumps(state))
                sunk[i] = True
        if done.all():
            return entries
        mask = obs["action_mask"]
        acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)
        env.step(acts)
    unfinished = np.flatnonzero(~done).tolist()
    raise RuntimeError(
        f"collect_entries hit max_steps={max_steps} with {len(unfinished)} game(s) short of turn {max_turn} "
        f"(games {unfinished[:10]}); refusing to publish a partial library"
    )


DEFAULT_POLICY_COLLECT_SEED_BASE = 8_000_000


def _assert_allowed_library_ckpt(
    ckpt_path: Path,
    *,
    blocked_sha256: Sequence[str] = (),
) -> str:
    """Reject HELD_OUT checkpoints (by filename/stem/sha256) from entering Stage 2C training library collection."""
    from autotavern_rl.arena import HELD_OUT, HELD_OUT_SHA256, assert_not_held_out

    p = Path(ckpt_path)
    assert_not_held_out([p.stem, p.name])
    if p.name in HELD_OUT:
        raise ValueError(f"held-out R3 references must not enter a training library: {[p.name]}")
    if not p.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {p}")
    sha = _sha256_file(p).lower()
    blocked = {s.lower() for s in HELD_OUT_SHA256} | {str(s).strip().lower() for s in blocked_sha256 if str(s).strip()}
    if sha in blocked:
        raise ValueError(f"held-out R3 reference sha256 {sha[:12]} ({p.name}) must not enter a training library")
    return sha


@torch.no_grad()
def collect_policy_entries(
    ckpt_paths: Sequence[Path | str],
    n_games: int,
    seed_base: int = DEFAULT_POLICY_COLLECT_SEED_BASE,
    threads: int = 8,
    max_turn: int = 15,
    max_steps: int = 20_000,
    *,
    device: torch.device | str = "cpu",
    include_stats: bool = True,
    max_consecutive_rejected: int = 10,
    blocked_sha256: Sequence[str] = (),
    preset: str | None = None,
) -> list[LibraryEntry]:
    """Collect pre-combat board/hand/tier/stats snapshots from 8-seat policy lobbies (strictly excluding HELD_OUT).

    Each alive seat is snapshotted right as it submits `EndTurn` (action 0) during Recruit turns 1..max_turn,
    capturing its final pre-combat board for that turn (matching `collect_entries` engine-bot timing).
    """
    from autotavern_rl.arena import load_policy

    eff_preset = assert_env_preset_supported(preset)
    if not ckpt_paths:
        raise ValueError("collect_policy_entries requires at least one policy checkpoint")
    if int(n_games) < 1:
        raise ValueError(f"n_games must be >= 1, got {n_games}")
    dev = torch.device(device)
    loaded_models = []
    adapter = None
    for raw_p in ckpt_paths:
        p = Path(raw_p)
        _assert_allowed_library_ckpt(p, blocked_sha256=blocked_sha256)
        m, ad, _ = load_policy(p, dev)
        m.eval()
        loaded_models.append(m)
        if adapter is None:
            adapter = ad
    assert adapter is not None

    n_models = len(loaded_models)
    env = taverngym.BatchEnv(
        n_games=int(n_games),
        seed=int(seed_base),
        controlled=tuple(range(8)),
        config=build_env_config(preset=eff_preset),
        threads=int(threads),
    )
    n_slots = env.n_slots
    slot_model_idx = np.array([(s + (s // 8)) % n_models for s in range(n_slots)], dtype=np.int64)
    by_model = {mi: np.flatnonzero(slot_model_idx == mi) for mi in range(n_models)}
    filters = {mi: ActionFilter.from_model(n_slots, loaded_models[mi]) for mi in range(n_models)}

    game_done = np.zeros(int(n_games), dtype=bool)
    captured_slot_turn = np.zeros(n_slots, dtype=np.int64)
    last_game_f = np.full(int(n_games), -1.0, dtype=np.float32)
    consec_rej = np.zeros(n_slots, dtype=np.int64)
    episode0 = [env.episode_index(i) for i in range(int(n_games))]
    entries: list[LibraryEntry] = []

    for _ in range(int(max_steps)):
        obs = env.observe()
        ready = obs["ready"]
        mask = obs["action_mask"]
        feats = obs["features"]

        for gi in np.flatnonzero(~game_done):
            g_int = int(gi)
            if env.episode_index(g_int) != episode0[g_int]:
                game_done[g_int] = True
                continue
            g_slots = np.arange(g_int * 8, (g_int + 1) * 8, dtype=np.int64)
            r_slots = g_slots[ready[g_slots]]
            if r_slots.size == 0:
                continue
            f_val = float(feats[r_slots[0], F_TURN])
            if f_val != last_game_f[g_int]:
                last_game_f[g_int] = f_val
                g_turn_probe = int(json.loads(env.save(g_int))["game"].get("turn", 0))
                if g_turn_probe > int(max_turn):
                    game_done[g_int] = True

        if bool(game_done.all()):
            return entries

        acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)
        active_by_model: list[tuple[int, np.ndarray]] = []
        ending_by_game: dict[int, list[int]] = {}
        for mi, m_slots in by_model.items():
            g_ids = m_slots // 8
            s_idx = m_slots[ready[m_slots] & ~game_done[g_ids]]
            if s_idx.size == 0:
                continue
            has_legal = mask[s_idx].any(axis=1)
            if not bool(has_legal.all()):
                bad_s = int(s_idx[~has_legal][0])
                bad_g = bad_s // 8
                st_err = json.loads(env.save(bad_g)).get("game", {})
                raise RuntimeError(
                    f"collect_policy_entries aborted on all-zero legal mask: game={bad_g} "
                    f"seed={st_err.get('seed')} turn={st_err.get('turn')} slot={bad_s}; "
                    f"refusing to publish a partial library"
                )
            f_m = feats[s_idx]
            m_m = filters[mi].apply(f_m, mask[s_idx], s_idx)
            batch_t = adapter.encode_batch(f_m, obs["cards"][s_idx], device=dev)
            mask_t = torch.from_numpy(m_m).to(dev, non_blocking=True)
            a_t, _, _ = loaded_models[mi].act(batch_t, mask_t, deterministic=False)
            chosen = a_t.cpu().numpy()
            acts[s_idx] = chosen
            active_by_model.append((mi, s_idx))
            for s_i, act_i in zip(s_idx, chosen):
                if int(act_i) == 0:
                    si = int(s_i)
                    ending_by_game.setdefault(si // 8, []).append(si)

        # Stage each seat's final pre-combat board right before submitting EndTurn (action 0);
        # commit ONLY after env.step confirms the EndTurn action was not rejected.
        pending_snapshots: list[tuple[int, int, LibraryEntry]] = []
        for g_int, slots_ending in ending_by_game.items():
            if game_done[g_int]:
                continue
            state = json.loads(env.save(g_int))
            g = state["game"]
            turn = int(g.get("turn", 0))
            if str(g.get("phase")) != "Recruit" or turn < 1:
                continue
            if turn > int(max_turn):
                game_done[g_int] = True
                continue
            src_seed = int(g["seed"])
            players = g["players"]
            for si in slots_ending:
                if turn <= captured_slot_turn[si]:
                    continue
                seat = si % 8
                p_obj = players[seat]
                if p_obj.get("alive", False):
                    pending_snapshots.append(
                        (si, turn, _entry_from_player(p_obj, turn, src_seed, seat, include_stats=include_stats))
                    )

        _, _, info = env.step(acts)
        rejected = np.asarray(info.get("rejected", np.zeros(n_slots, dtype=bool)), dtype=bool)
        for si, turn, entry in pending_snapshots:
            if not bool(rejected[si]) and turn > captured_slot_turn[si]:
                captured_slot_turn[si] = turn
                entries.append(entry)
        for mi, s_idx in active_by_model:
            acc = ~rejected[s_idx]
            if bool(acc.any()):
                filters[mi].record(s_idx[acc], acts[s_idx[acc]])
            if max_consecutive_rejected > 0:
                for s_i, is_rej in zip(s_idx, rejected[s_idx]):
                    si = int(s_i)
                    if bool(is_rej):
                        consec_rej[si] += 1
                        if consec_rej[si] >= max_consecutive_rejected:
                            bad_g = si // 8
                            st_err = json.loads(env.save(bad_g)).get("game", {})
                            raise RuntimeError(
                                f"collect_policy_entries aborted on {consec_rej[si]} consecutive rejected actions: "
                                f"game={bad_g} seed={st_err.get('seed')} turn={st_err.get('turn')} slot={si}; "
                                f"refusing to publish a partial library"
                            )
                    else:
                        consec_rej[si] = 0

    unfinished = np.flatnonzero(~game_done).tolist()
    raise RuntimeError(
        f"collect_policy_entries hit max_steps={max_steps} with {len(unfinished)} game(s) short of turn {max_turn} "
        f"(games {unfinished[:10]}); refusing to publish a partial library"
    )


def _split_u01(source_seed: int) -> float:
    h = hashlib.sha256(f"{int(source_seed)}".encode()).hexdigest()
    return int(h[:16], 16) / float(1 << 64)


def split_train_exam(entries: Sequence[LibraryEntry], exam_frac: float = 0.2) -> tuple[list, list]:
    """Stable 80/20 split by `sha256(source_seed)`: one source game never feeds both sides."""
    train, exam = [], []
    for e in entries:
        (exam if _split_u01(e["source_seed"]) < exam_frac else train).append(e)
    return train, exam


def scale_entry(
    entry: LibraryEntry, target: float, sigma: float, rng: np.random.Generator
) -> tuple[LibraryEntry, float]:
    """Scale the board to `target * exp(N(0, sigma))`; returns a new entry and the scale used."""
    goal = float(target) * (math.exp(rng.normal(0.0, sigma)) if sigma > 0 else 1.0)
    out = copy.deepcopy(entry)
    bs = int(entry.get("board_stats") or _board_stats(entry["board"]))
    scale = 1.0 if bs <= 0 else float(np.clip(goal / bs, SCALE_MIN, SCALE_MAX))
    for m in out["board"]:
        for k in SCALED_FIELDS:
            if k in m:
                m[k] = max(1, int(round(float(m[k]) * scale)))
        m["pool_copies"] = 0
    for c in out["hand"]:
        if isinstance(c, dict) and "pool_copies" in c:
            c["pool_copies"] = 0
    out["board_stats"] = _board_stats(out["board"])
    return out, scale


def group_by_turn(entries: Sequence[LibraryEntry]) -> dict[int, list[LibraryEntry]]:
    by: dict[int, list[LibraryEntry]] = defaultdict(list)
    for e in entries:
        by[int(e["turn"])].append(e)
    return {t: sorted(v, key=lambda e: e["board_stats"]) for t, v in sorted(by.items())}


class LibraryTurnIndex:
    """Read-only per-turn search index shared across all games/waves on a rank.

    Groups identical `log(board_stats)` values into ascending-index runs so two-pointer `k`-nearest
    search runs in O(log U + k) while remaining bit-identical to `np.argsort(dist, kind="stable")[:k]`
    including duplicate `board_stats` tie-breaking.
    """

    def __init__(self, entries_by_turn: Mapping[int, Sequence[LibraryEntry]]) -> None:
        cleaned = {int(t): list(v) for t, v in entries_by_turn.items() if len(v) > 0}
        if not cleaned:
            raise ValueError("library has no entries")
        self.entries_by_turn: dict[int, list[LibraryEntry]] = cleaned
        self.sorted_keys: list[int] = sorted(cleaned)
        # Per turn: (nonempty, unique_logs, run_orig_indices)
        self.turns: dict[int, tuple[list[LibraryEntry], list[float], list[list[int]]]] = {}
        for t, pool in cleaned.items():
            nonempty = [e for e in pool if e["board_stats"] > 0] or pool
            by_log: dict[float, list[int]] = defaultdict(list)
            for idx, e in enumerate(nonempty):
                lv = math.log(max(int(e["board_stats"]), 1))
                by_log[lv].append(idx)  # preserves ascending original index order within each run
            unique_logs = sorted(by_log.keys())
            runs = [by_log[lv] for lv in unique_logs]
            self.turns[t] = (nonempty, unique_logs, runs)

    def pick_k_nearest_indices(self, t_key: int, log_goal: float, k: int) -> tuple[list[LibraryEntry], list[int]]:
        nonempty, unique_logs, runs = self.turns[t_key]
        k = min(int(k), len(nonempty))
        n_runs = len(unique_logs)
        pos = bisect.bisect_left(unique_logs, log_goal)
        lo = pos - 1
        hi = pos
        chosen: list[int] = []
        while len(chosen) < k:
            rem = k - len(chosen)
            if lo < 0:
                chosen.extend(runs[hi][:rem])
                hi += 1
            elif hi >= n_runs:
                chosen.extend(runs[lo][:rem])
                lo -= 1
            else:
                dl = abs(unique_logs[lo] - log_goal)
                dr = abs(unique_logs[hi] - log_goal)
                if dl < dr:
                    chosen.extend(runs[lo][:rem])
                    lo -= 1
                elif dr < dl:
                    chosen.extend(runs[hi][:rem])
                    hi += 1
                else:
                    # Exact equidistant tie between left & right runs: merge both sorted index runs in ascending order
                    a = runs[lo]
                    b = runs[hi]
                    ia = 0
                    ib = 0
                    while len(chosen) < k and (ia < len(a) or ib < len(b)):
                        if ib >= len(b) or (ia < len(a) and a[ia] < b[ib]):
                            chosen.append(a[ia])
                            ia += 1
                        else:
                            chosen.append(b[ib])
                            ib += 1
                    lo -= 1
                    hi += 1
        return nonempty, chosen


def _reset_stat_default(val: Any) -> Any:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return 0
    if isinstance(val, float):
        return 0.0
    if isinstance(val, list):
        return []
    if isinstance(val, dict):
        return {}
    return val


class LibrarySeatController:
    """Drives the library seats of ONE game: injects scaled boards per turn and picks their actions.

    One controller per game, seeded with that game's seed, so two models evaluated on the same
    seed set meet identical opponents for as long as their games stay in step.
    """

    def __init__(
        self,
        entries_by_turn: Mapping[int, Sequence[LibraryEntry]] | None,
        curve: Mapping[int, float],
        sigma: float,
        seed: int,
        k_nearest: int = 8,
        max_stall_steps: int = MAX_STALL_STEPS,
        *,
        copy_stats: bool = True,
        reset_host_stats: bool = False,
        turn_index: LibraryTurnIndex | None = None,
    ) -> None:
        if turn_index is not None:
            self._index = turn_index
        elif entries_by_turn is not None:
            self._index = LibraryTurnIndex(entries_by_turn)
        else:
            raise ValueError("LibrarySeatController requires entries_by_turn or turn_index")
        self.entries_by_turn = self._index.entries_by_turn
        self.curve = {int(t): float(v) for t, v in curve.items()}
        self.sigma = float(sigma)
        self.k_nearest = int(k_nearest)
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.max_stall_steps = int(max_stall_steps)
        self.copy_stats = bool(copy_stats)
        self.reset_host_stats = bool(reset_host_stats)
        self.inject_fail = 0
        self.inject_calls = 0
        self.scale_n = 0  # injected boards, and how many of them needed a scale within [0.5, 2]
        self.scale_in_half_to_two = 0
        self._stall_turn: float | None = None
        self._stall_steps = 0
        self._pre_injection: dict[int, tuple[str, int, int]] = {}
        self._sorted_keys = self._index.sorted_keys
        self._curve_keys = sorted(self.curve)

    @staticmethod
    def _nearest_key(keys: Sequence[int], turn: int) -> int:
        below = [t for t in keys if t <= turn]
        return max(below) if below else min(keys)

    def _rng(self, turn: int, seat: int) -> np.random.Generator:
        """Independent stream per (game seed, turn, seat): a seat's opponent never depends on which
        other seats are still alive, so paired games stay paired after their lobbies diverge."""
        return np.random.default_rng([self.seed, int(turn), int(seat)])

    def _pick(self, turn: int, goal: float, rng: np.random.Generator) -> LibraryEntry:
        t_key = self._nearest_key(self._sorted_keys, turn)
        lg = math.log(max(goal, 1e-6))
        nonempty, chosen_idx = self._index.pick_k_nearest_indices(t_key, lg, self.k_nearest)
        return nonempty[int(chosen_idx[int(rng.integers(0, len(chosen_idx)))])]

    def _target(self, turn: int) -> float:
        return self.curve[self._nearest_key(self._curve_keys, turn)]

    def on_turn_start(self, env: Any, slot: int, seats: Sequence[int], turn: int) -> dict[str, Any]:
        """Replace board/hand/tier of each alive library seat of game `slot` (its BatchEnv game index).

        `turn` is the caller's view; the saved state's own turn number is authoritative. A state
        the engine refuses to load is rolled back (not injected) and counted in `inject_fail`.
        """
        raw = env.save(int(slot))
        state = json.loads(raw)
        g = state["game"]
        turn_now = int(g.get("turn", turn))
        info: dict[str, Any] = {"injected": False, "turn": turn_now, "seats": [], "scales": [], "board_stats": [], "targets": []}
        if str(g.get("phase")) != "Recruit" or turn_now < 1:
            return info
        next_eid = int(g.get("next_eid", 0))
        for seat in seats:
            p = g["players"][int(seat)]
            if not p.get("alive", False):
                continue
            rng = self._rng(turn_now, int(seat))
            goal = self._target(turn_now) * (math.exp(rng.normal(0.0, self.sigma)) if self.sigma > 0 else 1.0)
            scaled, scale = scale_entry(self._pick(turn_now, goal, rng), goal, 0.0, rng)
            for m in scaled["board"] + scaled["hand"]:
                if isinstance(m, dict) and "eid" in m:
                    m["eid"] = next_eid
                    next_eid += 1
            p["board"], p["hand"], p["tier"] = scaled["board"], scaled["hand"], scaled["tier"]
            p_stats = p.get("stats")
            if isinstance(p_stats, dict):
                entry_stats = scaled.get("stats")
                has_src = self.copy_stats and isinstance(entry_stats, Mapping)
                for sk, sv in list(p_stats.items()):
                    if has_src and sk in entry_stats:
                        p_stats[sk] = copy.deepcopy(entry_stats[sk])
                    elif self.reset_host_stats:
                        p_stats[sk] = _reset_stat_default(sv)
            info["seats"].append(int(seat))
            info["scales"].append(float(scale))
            info["board_stats"].append(int(scaled["board_stats"]))
            info["targets"].append(float(goal))
        if not info["seats"]:
            return info
        if "next_eid" in g:
            g["next_eid"] = next_eid
        self.inject_calls += 1
        try:
            env.load(int(slot), json.dumps(state))
        except (ValueError, RuntimeError) as exc:
            self.inject_fail += 1
            try:
                env.load(int(slot), raw)
            except (ValueError, RuntimeError) as exc2:
                raise RuntimeError(
                    f"injection into game {slot} was refused ({exc}) and restoring its saved state also failed "
                    f"({exc2}); the game state is unknown"
                ) from exc2
            return {**info, "injected": False}
        n_in = sum(1 for x in info["scales"] if 0.5 <= x <= 2.0)
        self._pre_injection = {int(slot): (raw, len(info["scales"]), n_in)}
        self.scale_n += len(info["scales"])
        self.scale_in_half_to_two += n_in
        info["injected"] = True
        return info

    def revert(self, env: Any, slot: int) -> None:
        """Undo the last injection of game `slot` (e.g. it left a ready seat with no legal action)."""
        prev = self._pre_injection.pop(int(slot), None)
        if prev is not None:
            raw, n, n_in = prev
            env.load(int(slot), raw)
            self.inject_fail += 1
            self.scale_n -= n
            self.scale_in_half_to_two -= n_in

    def act(self, mask_row: np.ndarray) -> int:
        """End the turn when legal; otherwise resolve the pending choice with the first legal action."""
        m = np.asarray(mask_row, dtype=bool)
        if m[0]:
            return 0
        legal = np.flatnonzero(m)
        return int(legal[0]) if legal.size else 0

    def tick(self, turn: float) -> bool:
        """Count one library action; True once `max_stall_steps` pass without the turn advancing.
        `turn` is any comparable turn key (the eval loop passes the learner's F_TURN feature)."""
        if turn != self._stall_turn:
            self._stall_turn = turn
            self._stall_steps = 1
            return False
        self._stall_steps += 1
        return self._stall_steps > self.max_stall_steps


def load_tier_curves(path: Path) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    """Load T1..T4 (and optional T5) curves JSON (`curves_sim_bot_relative.json`) and validate required tiers."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_curves = raw.get("curves")
    if not isinstance(raw_curves, Mapping) or not raw_curves:
        raise ValueError(f"Curves JSON {Path(path).name} missing non-empty 'curves' mapping")
    parsed: dict[str, dict[int, float]] = {}
    for tier in _TIER_NAMES:
        mapping = raw_curves.get(tier)
        if not isinstance(mapping, Mapping) or not mapping:
            raise ValueError(f"Curves JSON {Path(path).name} missing required tier {tier!r}")
        parsed[tier] = {int(t): float(v) for t, v in mapping.items()}
    if "T5" in raw_curves:
        mapping_t5 = raw_curves.get("T5")
        if not isinstance(mapping_t5, Mapping) or not mapping_t5:
            raise ValueError(f"Curves JSON {Path(path).name} has invalid optional tier 'T5'")
        parsed["T5"] = {int(t): float(v) for t, v in mapping_t5.items()}
    meta = {k: v for k, v in raw.items() if k != "curves"}
    return parsed, meta


def validate_stage3_curves_meta(
    curves_path: Path,
    curves: Mapping[str, Mapping[int, float]],
    meta: Mapping[str, Any],
    *,
    expected_preset: str | None = "37.2",
    require_t5: bool = True,
) -> None:
    """Enforce Stage 3 curve provenance: approved preset, T1..T5 completeness, and zero exam leakage."""
    name = Path(curves_path).name
    if require_t5:
        missing = [t for t in _TIER_NAMES_5 if t not in curves or not curves[t]]
        if missing:
            raise ValueError(f"Stage 3 curves {name} missing required tier(s) {missing} (expected T1..T5)")
    if expected_preset is not None and meta.get("env_preset") != expected_preset:
        raise ValueError(
            f"Stage 3 curves {name} must have env_preset={expected_preset!r}, got {meta.get('env_preset')!r}"
        )
    if meta.get("curve_source") != RELATIVE_CURVE_SOURCE:
        raise ValueError(
            f"Stage 3 curves {name} must use curve_source={RELATIVE_CURVE_SOURCE!r}, got {meta.get('curve_source')!r}"
        )
    lib_shas = meta.get("library_sha256")
    if not isinstance(lib_shas, Mapping) or not lib_shas:
        raise ValueError(f"Stage 3 curves {name} missing provenance 'library_sha256' mapping")
    exam_sources = [str(k) for k in lib_shas.keys() if "exam" in str(k).lower()]
    if exam_sources:
        raise ValueError(
            f"Stage 3 curves {name} must be anchored strictly to training bot entries (zero exam leakage), "
            f"but library_sha256 references exam file(s): {exam_sources}"
        )


def interpolate_tier_curve(curves: Mapping[str, Mapping[int, float]], rung: float) -> dict[int, float]:
    """Log-linearly interpolate a continuous difficulty rung `d` across T1..T4 (or T1..T5 when T5 is present)."""
    tier_names = _TIER_NAMES_5 if "T5" in curves else _TIER_NAMES
    max_tier = float(len(tier_names))
    d = float(rung)
    if not math.isfinite(d) or d < 1.0 or d > max_tier:
        raise ValueError(f"rung must be finite and within [1.0, {max_tier}], got {rung!r}")
    lo_idx = int(math.floor(d))
    hi_idx = min(len(tier_names), lo_idx + 1)
    alpha = d - float(lo_idx)
    lo_tier = tier_names[lo_idx - 1]
    hi_tier = tier_names[hi_idx - 1]
    if lo_tier not in curves or hi_tier not in curves:
        raise ValueError(f"Curves missing required tiers {lo_tier!r}/{hi_tier!r}")
    lo_c = {int(t): float(v) for t, v in curves[lo_tier].items()}
    if alpha <= 1e-12 or lo_idx == hi_idx:
        return lo_c
    hi_c = {int(t): float(v) for t, v in curves[hi_tier].items()}
    common_turns = sorted(set(lo_c) & set(hi_c))
    if not common_turns:
        raise ValueError(f"Tiers {lo_tier!r} and {hi_tier!r} share no common turn keys")
    out: dict[int, float] = {}
    for t in common_turns:
        v_lo, v_hi = lo_c[t], hi_c[t]
        if v_lo > 0.0 and v_hi > 0.0:
            out[t] = float(math.exp((1.0 - alpha) * math.log(v_lo) + alpha * math.log(v_hi)))
        else:
            out[t] = float((1.0 - alpha) * v_lo + alpha * v_hi)
    return out


class AdaptiveLibraryDifficulty:
    """Stage 2C adaptive difficulty controller (spec §5.5 v2).

    Starts at `initial_rung` (T2 = 2.0) and adjusts by ±`step_size` (0.25) within `[min_rung, max_rung]`
    (T1..T4 = [1.0, 4.0]) only after `consecutive_windows` (2) consecutive non-overlapping windows of
    `window_tables` (256) independent tables have their 95% bootstrap CI strictly outside
    `[target_low, target_high]` ([3.5, 5.0]).
    """

    def __init__(
        self,
        *,
        initial_rung: float = 2.0,
        min_rung: float = 1.0,
        max_rung: float = 4.0,
        step_size: float = 0.25,
        window_tables: int = 256,
        consecutive_windows: int = 2,
        target_low: float = 3.5,
        target_high: float = 5.0,
        ci_alpha: float = 0.05,
        ci_n_boot: int = 2000,
        rng_seed: int = 42,
    ) -> None:
        if float(min_rung) < 1.0 or float(max_rung) > 4.0 or float(min_rung) > float(max_rung):
            raise ValueError(f"Invalid rung bounds [{min_rung}, {max_rung}]; must lie in [1.0, 4.0]")
        if not (float(min_rung) <= float(initial_rung) <= float(max_rung)):
            raise ValueError(f"initial_rung {initial_rung} out of [{min_rung}, {max_rung}]")
        if float(step_size) <= 0.0:
            raise ValueError(f"step_size must be > 0, got {step_size}")
        if int(window_tables) < 2:
            raise ValueError(f"window_tables must be >= 2, got {window_tables}")
        if int(consecutive_windows) < 1:
            raise ValueError(f"consecutive_windows must be >= 1, got {consecutive_windows}")
        if not (1.0 <= float(target_low) < float(target_high) <= 8.0):
            raise ValueError(f"Invalid target band [{target_low}, {target_high}]")

        self.rung = float(initial_rung)
        self.min_rung = float(min_rung)
        self.max_rung = float(max_rung)
        self.step_size = float(step_size)
        self.window_tables = int(window_tables)
        self.consecutive_windows = int(consecutive_windows)
        self.target_low = float(target_low)
        self.target_high = float(target_high)
        self.ci_alpha = float(ci_alpha)
        self.ci_n_boot = int(ci_n_boot)
        self.rng_seed = int(rng_seed)

        self.window_buffer: list[float] = []
        self.streak_dir: str = "hold"
        self.streak_count: int = 0
        self.windows_completed: int = 0
        self.last_window_mean: float | None = None
        self.last_window_ci: list[float] | None = None

    def record_tables(
        self,
        table_mean_placements: Sequence[float],
        *,
        rung_used: float | None = None,
    ) -> list[dict[str, Any]]:
        """Append completed non-truncated table learner mean placements for `rung_used` and evaluate full windows.

        Once a rung transition (`changed == True`) occurs, remaining tables from the same batch were played at
        `old_rung` and are discarded so they never spill into `new_rung`'s first window or skip an untested rung.
        """
        if rung_used is not None and not math.isclose(float(rung_used), self.rung, abs_tol=1e-9):
            return []
        for val in table_mean_placements:
            fv = float(val)
            if math.isfinite(fv) and 1.0 <= fv <= 8.0:
                self.window_buffer.append(fv)

        events: list[dict[str, Any]] = []
        while len(self.window_buffer) >= self.window_tables:
            chunk = self.window_buffer[: self.window_tables]
            del self.window_buffer[: self.window_tables]
            self.windows_completed += 1
            ci = mean_ci(
                np.asarray(chunk, dtype=np.float64),
                n_boot=self.ci_n_boot,
                alpha=self.ci_alpha,
                rng_seed=self.rng_seed + self.windows_completed * 7919,
            )
            mean_v = float(ci["mean"])
            lo_v = float(ci["lo"]) if ci["lo"] is not None else mean_v
            hi_v = float(ci["hi"]) if ci["hi"] is not None else mean_v
            self.last_window_mean = mean_v
            self.last_window_ci = [lo_v, hi_v]

            if hi_v < self.target_low:
                verdict = "up"
            elif lo_v > self.target_high:
                verdict = "down"
            else:
                verdict = "hold"

            old_rung = self.rung
            changed = False
            if verdict == "hold":
                self.streak_dir = "hold"
                self.streak_count = 0
            else:
                if self.streak_dir == verdict:
                    self.streak_count += 1
                else:
                    self.streak_dir = verdict
                    self.streak_count = 1
                if self.streak_count >= self.consecutive_windows:
                    delta = self.step_size if verdict == "up" else -self.step_size
                    new_rung = round(max(self.min_rung, min(self.max_rung, self.rung + delta)), 6)
                    changed = new_rung != self.rung
                    self.rung = new_rung
                    self.streak_dir = "hold"
                    self.streak_count = 0

            events.append(
                {
                    "window_index": self.windows_completed,
                    "mean": mean_v,
                    "ci": [lo_v, hi_v],
                    "verdict": verdict,
                    "old_rung": old_rung,
                    "new_rung": self.rung,
                    "changed": changed,
                    "streak_dir": self.streak_dir,
                    "streak_count": self.streak_count,
                }
            )
            if changed:
                # Discard remaining tables from old_rung so new_rung starts with a clean window
                self.window_buffer.clear()
                break
        return events

    def summary(self) -> dict[str, Any]:
        return {
            "library_rung": float(self.rung),
            "library_window_fill": int(len(self.window_buffer)),
            "library_windows_completed": int(self.windows_completed),
            "library_streak_dir": str(self.streak_dir),
            "library_streak_count": int(self.streak_count),
            "library_last_window_mean": self.last_window_mean,
            "library_last_window_ci": list(self.last_window_ci) if self.last_window_ci is not None else None,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "rung": float(self.rung),
            "min_rung": float(self.min_rung),
            "max_rung": float(self.max_rung),
            "step_size": float(self.step_size),
            "window_tables": int(self.window_tables),
            "consecutive_windows": int(self.consecutive_windows),
            "target_low": float(self.target_low),
            "target_high": float(self.target_high),
            "ci_alpha": float(self.ci_alpha),
            "ci_n_boot": int(self.ci_n_boot),
            "rng_seed": int(self.rng_seed),
            "window_buffer": [float(x) for x in self.window_buffer],
            "streak_dir": str(self.streak_dir),
            "streak_count": int(self.streak_count),
            "windows_completed": int(self.windows_completed),
            "last_window_mean": self.last_window_mean,
            "last_window_ci": list(self.last_window_ci) if self.last_window_ci is not None else None,
        }

    _REQUIRED_STATE_KEYS: tuple[str, ...] = (
        "rung",
        "window_buffer",
        "streak_dir",
        "streak_count",
        "windows_completed",
    )

    def load_state_dict(self, state: Mapping[str, Any], *, strict: bool = False) -> None:
        if not isinstance(state, Mapping):
            raise TypeError(f"library_difficulty_state must be a mapping, got {type(state).__name__}")
        if strict:
            missing = [k for k in self._REQUIRED_STATE_KEYS if k not in state]
            if missing:
                raise ValueError(f"Incomplete library_difficulty_state: missing keys {missing}")
            if not isinstance(state["window_buffer"], (list, tuple)):
                raise ValueError("library_difficulty_state['window_buffer'] must be a list")
            sd = str(state["streak_dir"])
            if sd not in ("up", "down", "hold"):
                raise ValueError(f"Invalid library_difficulty_state['streak_dir']: {sd!r}")
            sc = state["streak_count"]
            wc = state["windows_completed"]
            if isinstance(sc, bool) or not isinstance(sc, int) or sc < 0:
                raise ValueError(f"Invalid library_difficulty_state['streak_count']: {sc!r}")
            if isinstance(wc, bool) or not isinstance(wc, int) or wc < 0:
                raise ValueError(f"Invalid library_difficulty_state['windows_completed']: {wc!r}")
        rung_val = float(state["rung"])
        min_r = float(state.get("min_rung", self.min_rung))
        max_r = float(state.get("max_rung", self.max_rung))
        if not math.isfinite(rung_val) or rung_val < min_r or rung_val > max_r:
            raise ValueError(f"Invalid library_difficulty_state['rung']: {rung_val!r} outside [{min_r}, {max_r}]")
        buf = [float(x) for x in state.get("window_buffer", ())]
        if any(not math.isfinite(x) or x < 1.0 or x > 8.0 for x in buf):
            raise ValueError("library_difficulty_state['window_buffer'] contains invalid placement value")
        self.rung = rung_val
        self.min_rung = min_r
        self.max_rung = max_r
        self.step_size = float(state.get("step_size", self.step_size))
        self.window_tables = int(state.get("window_tables", self.window_tables))
        self.consecutive_windows = int(state.get("consecutive_windows", self.consecutive_windows))
        self.target_low = float(state.get("target_low", self.target_low))
        self.target_high = float(state.get("target_high", self.target_high))
        self.ci_alpha = float(state.get("ci_alpha", self.ci_alpha))
        self.ci_n_boot = int(state.get("ci_n_boot", self.ci_n_boot))
        self.rng_seed = int(state.get("rng_seed", self.rng_seed))
        self.window_buffer = buf
        self.streak_dir = str(state.get("streak_dir", "hold"))
        self.streak_count = int(state.get("streak_count", 0))
        self.windows_completed = int(state.get("windows_completed", 0))
        lwm = state.get("last_window_mean")
        self.last_window_mean = float(lwm) if lwm is not None else None
        lwc = state.get("last_window_ci")
        self.last_window_ci = [float(lwc[0]), float(lwc[1])] if isinstance(lwc, (list, tuple)) and len(lwc) == 2 else None


_RUNG_MIX_ITEM_KEYS: frozenset[str] = frozenset({"rung", "weight"})


def format_rung_key(rung: float) -> str:
    """Lossless compact key for an accepted 6-decimal rung (e.g. 3.25 -> '3.25', 3.249 -> '3.249', 3.0 -> '3.0')."""
    s = f"{round(float(rung), 6):.6f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def normalize_rung_mix(raw: Any, *, max_rung: float = 4.0) -> list[tuple[float, float]]:
    """Validate and normalize a fixed difficulty-rung mixture `[{rung, weight}, ...]`.

    Returns a sorted list of `(rung, prob)` pairs whose probabilities sum to 1.0.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("opponent_mix.library_rung_mix must be a non-empty list of {rung, weight} dicts")
    max_r = float(max_rung)
    if not math.isfinite(max_r) or max_r < 1.0:
        raise ValueError(f"max_rung must be finite and >= 1.0, got {max_rung!r}")
    entries: list[tuple[float, float]] = []
    seen: set[float] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise TypeError(f"library_rung_mix[{idx}] must be a mapping, got {type(item).__name__}")
        extra_keys = sorted(set(item.keys()) - _RUNG_MIX_ITEM_KEYS)
        if extra_keys:
            raise ValueError(f"library_rung_mix[{idx}] has unknown keys: {extra_keys}")
        if "rung" not in item or "weight" not in item:
            raise ValueError(f"library_rung_mix[{idx}] must define both 'rung' and 'weight'")
        r_raw, w_raw = item["rung"], item["weight"]
        if isinstance(r_raw, bool) or not isinstance(r_raw, (int, float)) or not math.isfinite(float(r_raw)):
            raise ValueError(f"library_rung_mix[{idx}].rung must be a finite number, got {r_raw!r}")
        if isinstance(w_raw, bool) or not isinstance(w_raw, (int, float)) or not math.isfinite(float(w_raw)):
            raise ValueError(f"library_rung_mix[{idx}].weight must be a finite number, got {w_raw!r}")
        r_float = float(r_raw)
        w_val = float(w_raw)
        if not (1.0 <= r_float <= max_r):
            raise ValueError(f"library_rung_mix[{idx}].rung must lie in [1.0, {max_r}], got {r_float}")
        if w_val <= 0.0:
            raise ValueError(f"library_rung_mix[{idx}].weight must be > 0, got {w_val}")
        r_val = round(r_float, 6)
        if r_val in seen:
            raise ValueError(f"library_rung_mix contains duplicate rung {r_val}")
        seen.add(r_val)
        entries.append((r_val, w_val))
    entries.sort(key=lambda pair: pair[0])
    max_w = max(w for _, w in entries)
    scaled = [(r, w / max_w) for r, w in entries]
    total_w = sum(w for _, w in scaled)
    return [(r, w / total_w) for r, w in scaled]


def rung_mix_equal(
    a: Sequence[tuple[float, float]] | None,
    b: Sequence[tuple[float, float]] | None,
) -> bool:
    """Exact equality check between two normalized rung mixes (or None)."""
    if a is None or b is None:
        return a is None and b is None
    if len(a) != len(b):
        return False
    return [(float(ra), float(wa)) for ra, wa in a] == [(float(rb), float(wb)) for rb, wb in b]


def format_rung_mix(mix: Sequence[tuple[float, float]] | None) -> str | None:
    """Canonical string representation of a normalized rung mix for manifest display."""
    if not mix:
        return None
    return ",".join(f"{format_rung_key(r)}:{float(w):.6f}" for r, w in mix)


def sample_rung_from_mix(mix: Sequence[tuple[float, float]], seed: int) -> float:
    """Deterministically sample one rung from a normalized `(rung, prob)` mixture."""
    if not mix:
        raise ValueError("mix must be non-empty")
    if len(mix) == 1:
        return float(mix[0][0])
    u = float(np.random.default_rng(int(seed)).random())
    acc = 0.0
    for r, p in mix:
        acc += float(p)
        if u < acc:
            return float(r)
    return float(mix[-1][0])


def assign_wave_rungs(mix: Sequence[tuple[float, float]], n_games: int, seed: int) -> list[float]:
    """Deterministically assign `n_games` rungs for one wave using exact-floor + unbiased systematic rounding.

    Guarantees:
      - Total length is always `n_games`.
      - Every rung gets either `floor(p_i * n)` or `floor(p_i * n) + 1`.
      - Marginal inclusion probability of `+1` equals `p_i * n - floor(p_i * n)` exactly for any number of rungs.
    """
    if not mix:
        raise ValueError("mix must be non-empty")
    n = int(n_games)
    if n <= 0:
        raise ValueError(f"n_games must be > 0, got {n_games}")
    if len(mix) == 1:
        return [float(mix[0][0])] * n
    rng = np.random.default_rng(int(seed))
    exact = [float(p) * n for _, p in mix]
    counts = [int(math.floor(x + 1e-12)) for x in exact]
    rem = n - sum(counts)
    rungs: list[float] = []
    for (r, _), c in zip(mix, counts):
        rungs.extend([float(r)] * c)
    if rem > 0:
        fracs = [max(0.0, x - c) for x, c in zip(exact, counts)]
        fsum = sum(fracs)
        if fsum <= 0.0:
            fracs = [float(p) * rem for _, p in mix]
            fsum = float(rem)
        scale = float(rem) / fsum
        # Systematic sampling with one random start u in [0, 1) at unit intervals u + k (k = 0..rem-1)
        u = float(rng.random())
        cum_ends = np.cumsum([f_i * scale for f_i in fracs], dtype=np.float64)
        cum_ends[-1] = float(rem)
        for k in range(rem):
            idx_b = int(np.searchsorted(cum_ends, u + float(k), side="right"))
            rungs.append(float(mix[min(idx_b, len(mix) - 1)][0]))
    perm = rng.permutation(n)
    return [rungs[int(i)] for i in perm]


def relative_ladder_curves(
    entries: Sequence[LibraryEntry],
    ratios: Sequence[float] = DEFAULT_LADDER_RATIOS,
    max_turn: int = 15,
    sim_version: str | None = None,
    *,
    tiers: Sequence[str] | None = None,
    env_preset: str | None = None,
) -> dict[str, Any]:
    """R1 tier curves relative to engine-bot strength.

    base[t] = median `board_stats` of bot entries at turn t; T_i = base x ratios[i]. Turns without
    entries (or a non-positive median) are filled log-linearly. Empty boards (0) count toward the median.
    Supports both legacy 4-tier (`T1..T4`) and Stage 3 5-tier (`T1..T5`, where `T5` is exam-only headroom).
    """
    r = [float(x) for x in ratios]
    if tiers is None:
        tier_names = _TIER_NAMES_5 if len(r) == len(_TIER_NAMES_5) else _TIER_NAMES
    else:
        tier_names = tuple(str(t) for t in tiers)
    if len(r) != len(tier_names) or r[0] <= 0 or any(b <= a for a, b in zip(r, r[1:])):
        raise ValueError(f"ratios must be {len(tier_names)} positive, strictly increasing numbers, got {ratios}")
    by_turn: dict[int, list[int]] = defaultdict(list)
    for e in entries:
        if 1 <= int(e["turn"]) <= max_turn:
            by_turn[int(e["turn"])].append(int(e["board_stats"]))
    medians = {t: float(np.median(v)) for t, v in by_turn.items()}
    base = _fill_log_linear({t: m for t, m in medians.items() if m > 0}, max_turn)
    out: dict[str, Any] = {
        "curve_source": RELATIVE_CURVE_SOURCE,
        "ratios": r,
        "tiers": list(tier_names),
        "base": base,
        "n_by_turn": {t: len(by_turn.get(t, [])) for t in range(1, max_turn + 1)},
        "sim_version": sim_version or taverngym.game_version(),
        "sim_source_hash": taverngym.source_hash(),
        "curves": {tier: {t: base[t] * k for t in base} for tier, k in zip(tier_names, r)},
    }
    if env_preset is not None:
        out["env_preset"] = str(env_preset)
    return out


def _canonical_board_fingerprint(entry: Mapping[str, Any]) -> str:
    """Canonical hash of `(turn, tier, board[(card, atk, hp, kw, golden)])` for collision auditing."""
    board_sig = [
        (
            m.get("card"),
            int(m.get("atk", 0)),
            int(m.get("hp", 0)),
            m.get("kw"),
            bool(m.get("golden", False)),
        )
        for m in (entry.get("board") or ())
        if isinstance(m, Mapping)
    ]
    payload = json.dumps(
        {"turn": int(entry.get("turn", 0)), "tier": int(entry.get("tier", 1)), "board": board_sig},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def early_turn_collision_report(
    train_entries: Sequence[Mapping[str, Any]],
    exam_entries: Sequence[Mapping[str, Any]],
    *,
    max_turn: int = 3,
) -> dict[str, dict[str, float]]:
    """Measure exact board-hash collision rates between train and exam splits on early turns (`1..max_turn`)."""
    report: dict[str, dict[str, float]] = {}
    for t in range(1, int(max_turn) + 1):
        tr_hashes = {_canonical_board_fingerprint(e) for e in train_entries if int(e.get("turn", 0)) == t}
        ex_list = [e for e in exam_entries if int(e.get("turn", 0)) == t]
        if not ex_list:
            report[str(t)] = {"exam_entries": 0.0, "matched_exam_entries": 0.0, "collision_rate": 0.0}
            continue
        matched = sum(1 for e in ex_list if _canonical_board_fingerprint(e) in tr_hashes)
        report[str(t)] = {
            "exam_entries": float(len(ex_list)),
            "matched_exam_entries": float(matched),
            "collision_rate": float(matched / len(ex_list)),
        }
    return report


def write_relative_curves(out: Path, ladder: Mapping[str, Any], library_paths: Sequence[Path]) -> None:
    """Same top-level shape as the Firestone curves file (`curves` + metadata), plus library digests."""
    payload = {
        **{k: v for k, v in ladder.items() if k not in ("base", "curves", "n_by_turn")},
        "base": {str(t): float(v) for t, v in sorted(ladder["base"].items())},
        "n_by_turn": {str(t): int(v) for t, v in sorted(ladder["n_by_turn"].items())},
        "library_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in library_paths},
        "curves": {tier: {str(t): float(v) for t, v in sorted(c.items())} for tier, c in ladder["curves"].items()},
    }
    write_manifest(out, payload)


def save_library(path: Path, entries: Sequence[LibraryEntry], meta: Mapping[str, Any]) -> None:
    """JSONL.gz: first line `{"meta": ...}`, then one entry per line (atomic replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    full_meta = {
        "sim_version": taverngym.game_version(),
        "sim_source_hash": taverngym.source_hash(),
        "n_entries": len(entries),
        **dict(meta),
    }
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(json.dumps({"meta": full_meta}) + "\n")
            for e in entries:
                f.write(json.dumps(e) + "\n")
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_library(path: Path) -> tuple[list[LibraryEntry], dict[str, Any]]:
    with gzip.open(Path(path), "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())["meta"]
        entries = [json.loads(line) for line in f if line.strip()]
    if len(entries) != int(meta.get("n_entries", len(entries))):
        raise ValueError(f"library truncated: {len(entries)} entries, meta says {meta.get('n_entries')}")
    return entries, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the R1-v0 opponent library from engine-bot games")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--seed-base", type=int, default=DEFAULT_COLLECT_SEED_BASE)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-turn", type=int, default=15)
    ap.add_argument("--exam-frac", type=float, default=0.2)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", default=None, help="Optional TavernGym RulesConfig preset (e.g. '37.2')")
    ap.add_argument("--emit-relative-curves", default=None, help="Also write the R1-v0 bot-relative tier curves here")
    ap.add_argument("--curves-only", action="store_true", help="Skip collection; derive curves from the library in --out-dir")
    args = ap.parse_args(argv)

    out = Path(args.out_dir)
    paths = [out / "r1v0_train.jsonl.gz", out / "r1v0_exam.jsonl.gz"]
    if args.curves_only:
        if not args.emit_relative_curves:
            raise SystemExit("--curves-only needs --emit-relative-curves")
        loaded = [load_library(p) for p in paths]
        metas = [m for _, m in loaded]
        versions = {m.get("sim_version") for m in metas}
        turns = {m.get("max_turn") for m in metas}
        if len(versions) != 1 or len(turns) != 1:
            raise SystemExit(f"train/exam libraries disagree on sim_version/max_turn: {versions} {turns}")
        max_turn = int(turns.pop() or args.max_turn)
        entries = [e for ents, _ in loaded for e in ents]
        _emit_curves(Path(args.emit_relative_curves), entries, paths, max_turn, sim_version=versions.pop())
        return 0

    eff_preset = assert_env_preset_supported(args.preset)
    entries = collect_entries(
        args.games, args.seed_base, threads=args.threads, max_turn=args.max_turn, preset=eff_preset
    )
    train, exam = split_train_exam(entries, args.exam_frac)
    common = {
        "library": "R1-v0",
        "source": "engine_bots",
        "curve_source": None,  # entries are unscaled; scaling to a curve happens at eval time
        "env_preset": eff_preset,
        "games": args.games,
        "seed_base": args.seed_base,
        "max_turn": args.max_turn,
        "exam_frac": args.exam_frac,
    }
    save_library(paths[0], train, {**common, "split": "train"})
    save_library(paths[1], exam, {**common, "split": "exam"})
    if args.emit_relative_curves:
        _emit_curves(Path(args.emit_relative_curves), train + exam, paths, args.max_turn)
    for name, part in (("train", train), ("exam", exam)):
        by = group_by_turn(part)
        print(name, " ".join(f"{t}:{len(v)}/{int(np.median([e['board_stats'] for e in v]))}" for t, v in by.items()))
    return 0


def _emit_curves(
    out: Path, entries: Sequence[LibraryEntry], paths: Sequence[Path], max_turn: int, sim_version: str | None = None
) -> None:
    lad = relative_ladder_curves(entries, max_turn=max_turn, sim_version=sim_version)
    write_relative_curves(out, lad, paths)
    for t in sorted(lad["base"]):
        print(f"turn {t:2d}: base {lad['base'][t]:8.1f}  " + "  ".join(f"{k} {lad['curves'][k][t]:8.1f}" for k in _TIER_NAMES))


if __name__ == "__main__":
    raise SystemExit(main())
