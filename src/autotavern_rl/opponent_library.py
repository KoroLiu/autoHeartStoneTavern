"""R1-v0 opponent library: bot-sourced seat snapshots, leak-free split, curve scaling, seat injection.

Entries are captured from engine-bot games inside the simulator (spec §5.1: never converted
from human replays). At evaluation time a `LibrarySeatController` replaces each library
seat's board / hand / tier at the start of every recruit turn with an exam entry scaled to
the target curve, injected through `BatchEnv.save(i)` / `BatchEnv.load(i, state)`. Injected
minions carry `pool_copies = 0` so they never leak into the shared card pool.
"""

from __future__ import annotations

import argparse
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

from autotavern_rl.action_filter import F_TURN
from autotavern_rl.env_runner import build_env_config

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
_SINK_HEALTH = 1_000_000  # collection-only: keeps the single controlled (non-sampled) seat alive


def _board_stats(board: Sequence[Mapping[str, Any]]) -> int:
    return int(sum(int(m.get("atk", 0)) + int(m.get("hp", 0)) for m in board))


def _entry_from_player(p: Mapping[str, Any], turn: int, source_seed: int, seat: int) -> LibraryEntry:
    board = copy.deepcopy(list(p.get("board") or []))
    return {
        "turn": int(turn),
        "board": board,
        "hand": copy.deepcopy(list(p.get("hand") or [])),
        "tier": int(p.get("tier", 1)),
        "source_seed": int(source_seed),
        "source_seat": int(seat),
        "board_stats": _board_stats(board),
    }


def collect_entries(
    n_games: int,
    seed_base: int = DEFAULT_COLLECT_SEED_BASE,
    threads: int = 8,
    max_turn: int = 15,
    max_steps: int = 20_000,
) -> list[LibraryEntry]:
    """Snapshot every alive engine-bot seat (1..7) at the start of each recruit turn 1..max_turn.

    Bots finish their recruit actions as soon as a turn opens, so the state seen by the single
    controlled seat 0 at its first observation of a turn holds the bots' final pre-combat boards.
    Seat 0 only ends its turn and is made unkillable (it is never sampled) so the bot lobby keeps
    playing until `max_turn` instead of restarting when seat 0 would be eliminated.
    """
    env = taverngym.BatchEnv(
        n_games=int(n_games), seed=int(seed_base), controlled=(0,), config=build_env_config(), threads=int(threads)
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
                    entries.append(_entry_from_player(p, turn, int(g["seed"]), seat))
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


class LibrarySeatController:
    """Drives the library seats of ONE game: injects scaled boards per turn and picks their actions.

    One controller per game, seeded with that game's seed, so two models evaluated on the same
    seed set meet identical opponents for as long as their games stay in step.
    """

    def __init__(
        self,
        entries_by_turn: Mapping[int, Sequence[LibraryEntry]],
        curve: Mapping[int, float],
        sigma: float,
        seed: int,
        k_nearest: int = 8,
        max_stall_steps: int = MAX_STALL_STEPS,
    ) -> None:
        self.entries_by_turn = {int(t): list(v) for t, v in entries_by_turn.items() if len(v) > 0}
        if not self.entries_by_turn:
            raise ValueError("library has no entries")
        self.curve = {int(t): float(v) for t, v in curve.items()}
        self.sigma = float(sigma)
        self.k_nearest = int(k_nearest)
        self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
        self.max_stall_steps = int(max_stall_steps)
        self.inject_fail = 0
        self.inject_calls = 0
        self._stall_turn: float | None = None
        self._stall_steps = 0
        self._pre_injection: dict[int, str] = {}

    @staticmethod
    def _nearest_key(keys: Sequence[int], turn: int) -> int:
        below = [t for t in keys if t <= turn]
        return max(below) if below else min(keys)

    def _rng(self, turn: int, seat: int) -> np.random.Generator:
        """Independent stream per (game seed, turn, seat): a seat's opponent never depends on which
        other seats are still alive, so paired games stay paired after their lobbies diverge."""
        return np.random.default_rng([self.seed, int(turn), int(seat)])

    def _pick(self, turn: int, goal: float, rng: np.random.Generator) -> LibraryEntry:
        pool = self.entries_by_turn[self._nearest_key(list(self.entries_by_turn), turn)]
        nonempty = [e for e in pool if e["board_stats"] > 0] or pool
        lg = math.log(max(goal, 1e-6))
        dist = np.array([abs(math.log(max(e["board_stats"], 1)) - lg) for e in nonempty])
        k = min(self.k_nearest, len(nonempty))
        cand = np.argsort(dist, kind="stable")[:k]
        return nonempty[int(cand[int(rng.integers(0, k))])]

    def _target(self, turn: int) -> float:
        return self.curve[self._nearest_key(list(self.curve), turn)]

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
        self._pre_injection = {int(slot): raw}
        info["injected"] = True
        return info

    def revert(self, env: Any, slot: int) -> None:
        """Undo the last injection of game `slot` (e.g. it left a ready seat with no legal action)."""
        raw = self._pre_injection.pop(int(slot), None)
        if raw is not None:
            env.load(int(slot), raw)
            self.inject_fail += 1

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
    args = ap.parse_args(argv)

    entries = collect_entries(args.games, args.seed_base, threads=args.threads, max_turn=args.max_turn)
    train, exam = split_train_exam(entries, args.exam_frac)
    out = Path(args.out_dir)
    common = {
        "library": "R1-v0",
        "source": "engine_bots",
        "curve_source": None,  # entries are unscaled; scaling to a curve happens at eval time
        "games": args.games,
        "seed_base": args.seed_base,
        "max_turn": args.max_turn,
        "exam_frac": args.exam_frac,
    }
    save_library(out / "r1v0_train.jsonl.gz", train, {**common, "split": "train"})
    save_library(out / "r1v0_exam.jsonl.gz", exam, {**common, "split": "exam"})
    for name, part in (("train", train), ("exam", exam)):
        by = group_by_turn(part)
        print(name, " ".join(f"{t}:{len(v)}/{int(np.median([e['board_stats'] for e in v]))}" for t, v in by.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
