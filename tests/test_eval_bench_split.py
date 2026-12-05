"""Unit and integration tests for Stage 2A R2 three-group TavernBench split."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autotavern_rl import eval_bench
from autotavern_rl.eval_bench import (
    ENGINE_COMBAT,
    LOOKAHEAD_SCENARIOS,
    POLICY_MAP,
    _answer_state_task_with_record,
    evaluate_tavernbench,
)


def test_scenario_constants_are_consistent():
    assert POLICY_MAP == frozenset({"D2", "D4", "N1", "N2"})
    assert ENGINE_COMBAT == frozenset({"B1", "B2", "B3", "B4", "B5", "B6", "R2"})
    assert len(LOOKAHEAD_SCENARIOS) == 18
    assert LOOKAHEAD_SCENARIOS.isdisjoint(POLICY_MAP)
    assert LOOKAHEAD_SCENARIOS.isdisjoint(ENGINE_COMBAT)
    assert "D1" not in LOOKAHEAD_SCENARIOS


def test_groups_partition_all_scenarios(bench_root, tiny_model, tiny_adapter):
    r = evaluate_tavernbench(tiny_model, tiny_adapter, bench_root, max_per_scenario=1)
    g = r["groups"]
    assert set(g) == {"policy_map", "value_rank", "engine_combat"}
    assert g["policy_map"]["n"] == 4
    assert g["engine_combat"]["n"] == 7
    assert g["value_rank"]["n"] == 19
    for grp in g.values():
        assert {"correct", "n", "acc", "acc_lo", "acc_hi", "graded"} <= set(grp)
        assert 0.0 <= grp["acc_lo"] <= grp["acc"] <= grp["acc_hi"] <= 1.0


def test_split_does_not_change_legacy_totals_and_writes_items(tmp_path, bench_root, tiny_model, tiny_adapter):
    out_items = tmp_path / "items.jsonl"
    r = evaluate_tavernbench(
        tiny_model,
        tiny_adapter,
        bench_root,
        max_per_scenario=1,
        out_items=out_items,
    )
    assert set(r) >= {
        "decision_accuracy",
        "full_play_accuracy",
        "micro_full_play_accuracy",
        "by_scenario",
        "groups",
        "fallback_count",
        "mode",
        "value_readout",
    }
    assert r["mode"] == "network"
    assert r["value_readout"] == "scalar"
    assert isinstance(r["fallback_count"], int)

    rows = [json.loads(line) for line in out_items.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 30
    required = {
        "id",
        "scenario",
        "group",
        "seat",
        "n_candidates",
        "n_legal",
        "n_applied",
        "n_ties",
        "scores",
        "answer",
        "correct",
        "graded",
        "fallback",
        "latency_s",
    }
    for row in rows:
        assert required <= set(row)
        assert row["group"] in {"policy_map", "value_rank", "engine_combat"}
        assert isinstance(row["fallback"], bool)


def test_all_illegal_map_marks_fallback(monkeypatch, tiny_model, tiny_adapter):
    fake_state = json.dumps({"players": [{"board": []}]})
    fake_row = {"id": "N1-999", "seat": 0, "state": fake_state, "map": {"1": "A", "2": "B"}}
    fake_engine = SimpleNamespace(from_state=lambda s: object())

    def _fake_observe(g, seat, adapter, device):
        mask_np = np.zeros(245, dtype=bool)
        return None, torch.from_numpy(mask_np).unsqueeze(0), mask_np

    def _fake_forward(batch, mask_t):
        return torch.zeros((1, 245)), torch.zeros((1,)), torch.zeros((1, 8))

    monkeypatch.setattr(eval_bench, "_observe_game", _fake_observe)
    monkeypatch.setattr(tiny_model, "forward", _fake_forward)

    ans, rec = _answer_state_task_with_record(
        "N1", fake_row, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert ans == {"answer": "A"}
    assert rec["fallback"] is True
    assert rec["n_legal"] == 0
    assert rec["n_candidates"] == 2


def test_all_failed_options_marks_fallback(monkeypatch, tiny_model, tiny_adapter):
    fake_row = {
        "id": "O1-999",
        "seat": 0,
        "state": json.dumps({"players": [{"board": [], "next_opponent": 1}, {"board": []}]}),
        "options": [
            {"ops": [{"kind": "buy", "eid": 1}], "answer": "opt0"},
            {"ops": [{"kind": "buy", "eid": 2}], "answer": "opt1"},
        ],
    }

    class _FakeGame:
        def copy(self):
            return self

    fake_engine = SimpleNamespace(from_state=lambda s: _FakeGame(), apply_ops=lambda g, ops: False)

    ans, rec = _answer_state_task_with_record(
        "O1", fake_row, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert ans == {"answer": "opt0"}
    assert rec["fallback"] is True
    assert rec["n_applied"] == 0


def test_seat_read_from_row_for_value_tasks(monkeypatch, tiny_model, tiny_adapter):
    called_seats: set[int] = set()

    def _fake_state_score(model, g, seat, adapter, device, value_readout="scalar"):
        called_seats.add(seat)
        return 0.5

    class _FakeGame:
        def copy(self):
            return self

    fake_engine = SimpleNamespace(from_state=lambda s: _FakeGame(), apply_ops=lambda g, ops: True)
    monkeypatch.setattr(eval_bench, "_state_score", _fake_state_score)

    fake_options_row = {
        "id": "O1-001",
        "seat": 3,
        "state": json.dumps({"players": [{"board": []} for _ in range(8)]}),
        "options": [{"ops": [], "answer": "a"}, {"ops": [], "answer": "b"}],
    }
    _, rec = _answer_state_task_with_record(
        "O1", fake_options_row, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert called_seats == {3}
    assert rec["seat"] == 3


def test_value_readout_placement_picks_lowest_expected_placement(monkeypatch, tiny_model, tiny_adapter):
    # State 0 has low scalar value (-5.0) but strong placement logits (concentrated on 1st place = idx 0).
    # State 1 has high scalar value (+5.0) but terrible placement logits (concentrated on 8th place = idx 7).
    call_idx = {"i": 0}

    def _fake_observe(g, seat, adapter, device):
        return g, torch.ones((1, 245), dtype=torch.bool), np.ones(245, dtype=bool)

    def _fake_forward(batch, mask_t):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            val = torch.tensor([-5.0])
            pl = torch.tensor([[10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0]])
        else:
            val = torch.tensor([5.0])
            pl = torch.tensor([[-10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 10.0]])
        return torch.zeros((1, 245)), val, pl

    fake_engine = SimpleNamespace(from_state=lambda s: s)
    monkeypatch.setattr(eval_bench, "_observe_game", _fake_observe)
    monkeypatch.setattr(tiny_model, "forward", _fake_forward)

    fake_row = {"id": "D1-001", "states": ["s0", "s1"], "answers": ["hero0", "hero1"]}
    ans_pl, rec_pl = _answer_state_task_with_record(
        "D1",
        fake_row,
        tiny_model,
        tiny_adapter,
        torch.device("cpu"),
        fake_engine,
        value_readout="placement",
    )
    assert ans_pl == {"answer": "hero0"}
    assert rec_pl["scores"][0] > rec_pl["scores"][1]


def test_lookahead_mode_only_on_lookahead_scenarios(tmp_path, bench_root, tiny_model, tiny_adapter):
    out_items = tmp_path / "lookahead_items.jsonl"
    r = evaluate_tavernbench(
        tiny_model,
        tiny_adapter,
        bench_root,
        max_per_scenario=1,
        mode="lookahead",
        lookahead_sims=16,
        out_items=out_items,
    )
    assert r["mode"] == "lookahead"
    rows = [json.loads(line) for line in out_items.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 30
    lookahead_rows = [x for x in rows if x.get("lookahead")]
    assert len(lookahead_rows) == len(LOOKAHEAD_SCENARIOS)
    assert all(x["scenario"] in LOOKAHEAD_SCENARIOS for x in lookahead_rows)
    assert all(x.get("opponent_source") in {"next_opponent", "default_fallback"} for x in lookahead_rows)
    assert all(x["scenario"] not in LOOKAHEAD_SCENARIOS for x in rows if not x.get("lookahead"))
