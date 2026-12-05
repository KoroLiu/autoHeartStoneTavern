"""Unit tests for Stage 2A per-turn economy and board-strength diagnostics."""

from __future__ import annotations

import json

import numpy as np
import taverngym

from autotavern_rl.diagnose import (
    TurnStatsAccumulator,
    extract_game_json,
    move_undo_count,
    turn_snapshot,
)
from autotavern_rl.stats import SEEDSET_SMOKE


def _advance_random_legal(env: taverngym.BatchEnv, steps: int = 300, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    obs = env.observe()
    for _ in range(steps):
        ready = obs["ready"]
        if not bool(ready.any()):
            break
        acts = np.zeros(env.n_slots, dtype=np.int64)
        for s in np.flatnonzero(ready):
            legal = np.flatnonzero(obs["action_mask"][s])
            if len(legal) > 0:
                acts[s] = int(rng.choice(legal))
        _, dones, _ = env.step(acts)
        if bool(dones.all()):
            break
        obs = env.observe()


def _game_json(env: taverngym.BatchEnv, slot: int = 0) -> dict:
    return extract_game_json(env.save(slot))


def test_turn_snapshot_reads_board_stats():
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=(0,), threads=1)
    _advance_random_legal(env, steps=20, seed=1)
    g = _game_json(env, 0)
    snap = turn_snapshot(g, seat=0)
    expected_board = g["players"][0]["board"]
    expected_atk = sum(int(m["atk"]) for m in expected_board)
    expected_hp = sum(int(m["hp"]) for m in expected_board)
    assert len(expected_board) >= 1
    assert snap["board_atk"] == expected_atk
    assert snap["board_hp"] == expected_hp
    assert snap["board_stats"] == expected_atk + expected_hp
    assert snap["board_stats"] > 0
    assert snap["n_board"] == len(expected_board)
    assert 1 <= snap["tier"] <= 7
    assert snap["turn"] >= 1
    assert isinstance(snap["alive"], bool)


def test_move_undo_detection():
    assert move_undo_count([(0, 1), (1, 0), (2, 3), (3, 4)]) == 1
    assert move_undo_count([(0, 1), (1, 0), (0, 1), (1, 0)]) == 2
    assert move_undo_count([(0, 1), (2, 3)]) == 0
    assert move_undo_count([]) == 0


def test_summary_median_counts_and_jsonl(tmp_path):
    acc = TurnStatsAccumulator()
    for i, v in enumerate((10, 20, 90)):
        acc.add(
            {
                "turn": 3,
                "board_stats": v,
                "tier": 2,
                "gold": i,
                "health": 30,
                "armor": 0,
                "alive": True,
                "n_board": 3,
                "board_atk": v // 2,
                "board_hp": v - v // 2,
            },
            unspent_gold_at_end=i,
            actions_this_turn=4 + i,
            move_undo=1 if i == 0 else 0,
            sell_opportunity=(i < 2),
            sold=(i == 0),
        )
    s = acc.summary()[3]
    assert s["n"] == 3
    assert s["board_stats"]["median"] == 20.0
    assert s["board_stats"]["mean"] == 40.0
    assert s["unspent_gold_at_end"]["median"] == 1.0
    assert s["actions_this_turn"]["mean"] == 5.0
    assert s["move_undo"]["mean"] == 1.0 / 3.0
    assert s["sell_opportunities"] == 2
    assert s["sell_taken"] == 1
    assert s["sell_utilization"] == 0.5

    out = tmp_path / "diag" / "turns.jsonl"
    acc.to_jsonl(out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["turn"] == 3
    assert rows[0]["board_stats"]["median"] == 20.0
