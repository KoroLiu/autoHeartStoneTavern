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
from autotavern_rl.firestone_curves import _fill_log_linear
from autotavern_rl.provenance import write_manifest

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
_TIER_NAMES = ("T1", "T2", "T3", "T4")  # collection-only: keeps the single controlled (non-sampled) seat alive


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
        self.scale_n = 0  # injected boards, and how many of them needed a scale within [0.5, 2]
        self.scale_in_half_to_two = 0
        self._stall_turn: float | None = None
        self._stall_steps = 0
        self._pre_injection: dict[int, tuple[str, int, int]] = {}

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


def relative_ladder_curves(
    entries: Sequence[LibraryEntry],
    ratios: Sequence[float] = DEFAULT_LADDER_RATIOS,
    max_turn: int = 15,
    sim_version: str | None = None,
) -> dict[str, Any]:
    """R1-v0 tier curves relative to engine-bot strength.

    base[t] = median `board_stats` of all bot entries at turn t (pass train AND exam entries: the base
    only describes bot strength, it is not an exam question); T_i = base x ratios[i]. Turns without
    entries (or a non-positive median) are filled log-linearly. Empty boards (0) count toward the median.
    `sim_version` defaults to the installed simulator; pass the library's own when re-deriving. Replaces the Firestone 37.2 curves for tiering, which do not
    separate the MMR brackets (new-season reset + survivorship).
    """
    r = [float(x) for x in ratios]
    if len(r) != len(_TIER_NAMES) or r[0] <= 0 or any(b <= a for a, b in zip(r, r[1:])):
        raise ValueError(f"ratios must be {len(_TIER_NAMES)} positive, strictly increasing numbers, got {ratios}")
    by_turn: dict[int, list[int]] = defaultdict(list)
    for e in entries:
        if 1 <= int(e["turn"]) <= max_turn:
            by_turn[int(e["turn"])].append(int(e["board_stats"]))
    medians = {t: float(np.median(v)) for t, v in by_turn.items()}
    base = _fill_log_linear({t: m for t, m in medians.items() if m > 0}, max_turn)
    return {
        "curve_source": RELATIVE_CURVE_SOURCE,
        "ratios": r,
        "base": base,
        "n_by_turn": {t: len(by_turn.get(t, [])) for t in range(1, max_turn + 1)},
        "sim_version": sim_version or taverngym.game_version(),
        "curves": {tier: {t: base[t] * k for t in base} for tier, k in zip(_TIER_NAMES, r)},
    }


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

    entries = collect_entries(args.games, args.seed_base, threads=args.threads, max_turn=args.max_turn)
    train, exam = split_train_exam(entries, args.exam_frac)
    common = {
        "library": "R1-v0",
        "source": "engine_bots",
        "curve_source": None,  # entries are unscaled; scaling to a curve happens at eval time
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
