"""Per-turn economy, board-strength, and action-efficiency diagnostics."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_SNAP_METRIC_KEYS = (
    "tier",
    "gold",
    "health",
    "armor",
    "alive",
    "n_board",
    "board_atk",
    "board_hp",
    "board_stats",
)
_OPT_METRIC_KEYS = (
    "unspent_gold_at_end",
    "actions_this_turn",
    "move_undo",
)


def extract_game_json(raw: str | Mapping[str, Any]) -> dict[str, Any]:
    """Unwrap either a `BatchEnv.save(i)` payload (`{\"game\": ...}`) or a direct game-state dict/str."""
    obj = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, Mapping):
        raise TypeError(f"Expected JSON object or string, got {type(obj).__name__}")
    if "game" in obj and "players" not in obj:
        inner = obj["game"]
        if isinstance(inner, str):
            inner = json.loads(inner)
        if not isinstance(inner, Mapping):
            raise TypeError(f"Expected inner 'game' object, got {type(inner).__name__}")
        return dict(inner)
    return dict(obj)


def turn_snapshot(game_json: Mapping[str, Any] | str, seat: int) -> dict[str, Any]:
    """Extract per-turn economy and board-strength snapshot for `seat` from a saved game state."""
    g = extract_game_json(game_json)
    players = g["players"]
    seat_i = int(seat)
    if not (0 <= seat_i < len(players)):
        raise IndexError(f"seat {seat_i} out of range for {len(players)} players")
    p = players[seat_i]
    board = p.get("board") or []
    board_atk = sum(int(m.get("atk", 0)) for m in board)
    board_hp = sum(int(m.get("hp", 0)) for m in board)
    return {
        "turn": int(g.get("turn", 0)),
        "tier": int(p.get("tier", 1)),
        "gold": int(p.get("gold", 0)),
        "health": int(p.get("health", 0)),
        "armor": int(p.get("armor", 0)),
        "alive": bool(p.get("alive", True)),
        "n_board": len(board),
        "board_atk": board_atk,
        "board_hp": board_hp,
        "board_stats": board_atk + board_hp,
    }


def move_undo_count(moves: Sequence[tuple[int, int]]) -> int:
    """Count immediate `(i -> j)` followed by `(j -> i)` Move reversals within a turn."""
    undos = 0
    i = 0
    n = len(moves)
    while i + 1 < n:
        a_from, a_to = moves[i]
        b_from, b_to = moves[i + 1]
        if a_from != a_to and a_from == b_to and a_to == b_from:
            undos += 1
            i += 2
        else:
            i += 1
    return undos


def _summarize_values(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "n": int(arr.size),
    }


class TurnStatsAccumulator:
    """Aggregates per-turn snapshots and turn-end behavioral metrics across episodes."""

    def __init__(self) -> None:
        self._counts: dict[int, int] = defaultdict(int)
        self._metrics: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._sell_opp: dict[int, int] = defaultdict(int)
        self._sell_taken: dict[int, int] = defaultdict(int)

    def add(
        self,
        snapshot: Mapping[str, Any],
        *,
        unspent_gold_at_end: int | None = None,
        actions_this_turn: int | None = None,
        move_undo: int | None = None,
        sell_opportunity: bool | None = None,
        sold: bool | None = None,
    ) -> None:
        turn = int(snapshot["turn"])
        self._counts[turn] += 1
        bucket = self._metrics[turn]
        for key in _SNAP_METRIC_KEYS:
            if key in snapshot and snapshot[key] is not None:
                val = 1.0 if (key == "alive" and bool(snapshot[key])) else (
                    0.0 if key == "alive" else float(snapshot[key])
                )
                bucket[key].append(val)

        opt_vals = {
            "unspent_gold_at_end": unspent_gold_at_end,
            "actions_this_turn": actions_this_turn,
            "move_undo": move_undo,
        }
        for key, val in opt_vals.items():
            if val is not None:
                bucket[key].append(float(val))

        if sell_opportunity:
            self._sell_opp[turn] += 1
            if sold:
                self._sell_taken[turn] += 1
        elif sold and sell_opportunity is None:
            self._sell_opp[turn] += 1
            self._sell_taken[turn] += 1

    def state_dict(self) -> dict[str, Any]:
        """Plain-container (picklable / JSON-able) raw state for cross-process merging."""
        return {
            "counts": {int(t): int(c) for t, c in self._counts.items()},
            "metrics": {int(t): {k: list(v) for k, v in b.items()} for t, b in self._metrics.items()},
            "sell_opp": {int(t): int(c) for t, c in self._sell_opp.items()},
            "sell_taken": {int(t): int(c) for t, c in self._sell_taken.items()},
        }

    def merge_state(self, state: Mapping[str, Any]) -> None:
        """Merge raw state produced by another accumulator's `state_dict()` (e.g. another DDP rank)."""
        for t, c in state.get("counts", {}).items():
            self._counts[int(t)] += int(c)
        for t, bucket in state.get("metrics", {}).items():
            dst = self._metrics[int(t)]
            for k, vals in bucket.items():
                dst[k].extend(float(v) for v in vals)
        for t, c in state.get("sell_opp", {}).items():
            self._sell_opp[int(t)] += int(c)
        for t, c in state.get("sell_taken", {}).items():
            self._sell_taken[int(t)] += int(c)

    def summary(self, max_turn: int = 15) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        for turn in sorted(self._counts):
            if turn < 1 or turn > max_turn:
                continue
            entry: dict[str, Any] = {"n": int(self._counts[turn])}
            bucket = self._metrics[turn]
            for key in (*_SNAP_METRIC_KEYS, *_OPT_METRIC_KEYS):
                vals = bucket.get(key)
                if vals:
                    entry[key] = _summarize_values(vals)
            opp = int(self._sell_opp.get(turn, 0))
            taken = int(self._sell_taken.get(turn, 0))
            if opp > 0 or taken > 0:
                entry["sell_opportunities"] = opp
                entry["sell_taken"] = taken
                entry["sell_utilization"] = float(taken / opp) if opp > 0 else 0.0
            out[turn] = entry
        return out

    def to_jsonl(self, path: Path | str, max_turn: int = 15) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        summ = self.summary(max_turn=max_turn)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = Path(f.name)
                for turn, stats in summ.items():
                    f.write(json.dumps({"turn": turn, **stats}, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
