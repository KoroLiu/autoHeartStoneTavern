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
    VALUE_RANK,
    _answer_state_task_with_record,
    _scenario_group,
    evaluate_tavernbench,
)


def test_scenario_constants_are_consistent():
    assert POLICY_MAP == frozenset({"D2", "D4", "N1", "N2"})
    assert ENGINE_COMBAT == frozenset({"B1", "B2", "B3", "B4", "B5", "B6", "R2"})
    assert len(LOOKAHEAD_SCENARIOS) == 18
    assert len(VALUE_RANK) == 19
    assert POLICY_MAP.isdisjoint(VALUE_RANK)
    assert POLICY_MAP.isdisjoint(ENGINE_COMBAT)
    assert VALUE_RANK.isdisjoint(ENGINE_COMBAT)
    assert len(POLICY_MAP | VALUE_RANK | ENGINE_COMBAT) == 30
    assert LOOKAHEAD_SCENARIOS <= VALUE_RANK
    assert "D1" in VALUE_RANK and "D1" not in LOOKAHEAD_SCENARIOS
    with pytest.raises(ValueError):
        _scenario_group("UNKNOWN_SC")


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

    # Independently recompute legacy macro/micro totals from per-item `correct` flags
    by_sc: dict[str, list[bool]] = {}
    for row in rows:
        by_sc.setdefault(row["scenario"], []).append(bool(row["correct"]))
    sc_acc = {sc: sum(vals) / len(vals) for sc, vals in by_sc.items()}
    dec_scs = [sc for sc in sc_acc if sc not in ENGINE_COMBAT]
    cmb_scs = [sc for sc in sc_acc if sc in ENGINE_COMBAT]
    assert r["decision_accuracy"] == pytest.approx(sum(sc_acc[sc] for sc in dec_scs) / len(dec_scs))
    assert r["combat_accuracy"] == pytest.approx(sum(sc_acc[sc] for sc in cmb_scs) / len(cmb_scs))
    assert r["full_play_accuracy"] == pytest.approx(sum(sc_acc.values()) / len(sc_acc))
    assert r["micro_full_play_accuracy"] == pytest.approx(sum(bool(row["correct"]) for row in rows) / len(rows))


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
    assert rec["scores"] == [None, None]


def test_mixed_applied_and_failed_options_preserve_index_with_null_score(monkeypatch, tiny_model, tiny_adapter):
    fake_row = {
        "id": "O1-998",
        "seat": 0,
        "state": json.dumps({"players": [{"board": [], "next_opponent": 1}, {"board": []}]}),
        "options": [
            {"ops": [{"kind": "fail"}], "answer": "bad"},
            {"ops": [{"kind": "ok"}], "answer": "good"},
        ],
    }

    class _FakeGame:
        def copy(self):
            return self

    fake_engine = SimpleNamespace(
        from_state=lambda s: _FakeGame(),
        apply_ops=lambda g, ops: ops[0]["kind"] == "ok",
    )
    monkeypatch.setattr(eval_bench, "_state_score", lambda *a, **kw: 1.25)

    ans, rec = _answer_state_task_with_record(
        "O1", fake_row, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert ans == {"answer": "good"}
    assert rec["fallback"] is False
    assert rec["n_applied"] == 1
    assert rec["scores"] == [None, 1.25]


def test_engine_combat_preserves_legacy_opponent_while_lookahead_uses_next_opponent(tiny_model, tiny_adapter):
    # Seat 0 has 2 minions, seat 1 has 1 minion, seat 3 (next_opponent) has 5 minions.
    players = [{"board": []} for _ in range(8)]
    players[0] = {"board": [{}, {}], "next_opponent": 3}
    players[1] = {"board": [{}]}
    players[3] = {"board": [{}, {}, {}, {}, {}]}
    state_str = json.dumps({"players": players})

    preview_calls: list[tuple[int, int]] = []

    class _FakeGame:
        def copy(self):
            return self

    def _fake_me(g, seat):
        return players[seat]

    def _fake_preview(g, a=0, b=1, n=256):
        preview_calls.append((a, b))
        return {"win": 0.6, "tie": 0.1, "loss": 0.3, "dmg_taken": 2.0}

    fake_engine = SimpleNamespace(
        from_state=lambda s: _FakeGame(),
        me=_fake_me,
        preview=_fake_preview,
        apply_ops=lambda g, ops: True,
    )

    # B1 must compare seat 0 (2 minions) vs legacy opponent seat 1 (1 minion) -> "you" (not seat 3)
    ans_b1, _ = _answer_state_task_with_record(
        "B1", {"id": "B1-001", "state": state_str}, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert ans_b1 == {"answer": "you"}

    # B2 must preview seat 0 vs legacy seat 1
    _answer_state_task_with_record(
        "B2", {"id": "B2-001", "state": state_str}, tiny_model, tiny_adapter, torch.device("cpu"), fake_engine
    )
    assert preview_calls[-1] == (0, 1)

    # Lookahead on O1 must use next_opponent=3
    _, rec_o1 = _answer_state_task_with_record(
        "O1",
        {"id": "O1-001", "state": state_str, "options": [{"ops": [], "answer": "opt0"}]},
        tiny_model,
        tiny_adapter,
        torch.device("cpu"),
        fake_engine,
        mode="lookahead",
        lookahead_sims=16,
    )
    assert preview_calls[-1] == (0, 3)
    assert rec_o1["opponent_seat"] == 3
    assert rec_o1["opponent_source"] == "next_opponent"


def test_lookahead_tie_breaker_records_dmg_taken(tiny_model, tiny_adapter):
    players = [{"board": []} for _ in range(8)]
    players[0] = {"board": [], "next_opponent": 1}
    state_str = json.dumps({"players": players})

    class _FakeGame:
        def copy(self):
            return self

    previews = iter(
        [
            {"win": 0.5, "tie": 0.0, "loss": 0.5, "dmg_taken": 6.0},
            {"win": 0.5, "tie": 0.0, "loss": 0.5, "dmg_taken": 2.0},
        ]
    )
    fake_engine = SimpleNamespace(
        from_state=lambda s: _FakeGame(),
        apply_ops=lambda g, ops: True,
        preview=lambda g, a=0, b=1, n=256: next(previews),
    )

    ans, rec = _answer_state_task_with_record(
        "O1",
        {
            "id": "O1-tie",
            "state": state_str,
            "options": [{"ops": [], "answer": "high_dmg"}, {"ops": [], "answer": "low_dmg"}],
        },
        tiny_model,
        tiny_adapter,
        torch.device("cpu"),
        fake_engine,
        mode="lookahead",
        lookahead_sims=16,
    )
    assert ans == {"answer": "low_dmg"}
    assert rec["scores"] == [0.0, 0.0]
    assert rec["dmg_taken"] == [6.0, 2.0]
    assert rec["n_ties"] == 0


def test_macro_vs_micro_accuracy_distinguished_on_unbalanced_scenarios(tmp_path, monkeypatch, tiny_model, tiny_adapter):
    # Synthetic mini benchmark: N1 has 1/1 correct, N2 has 0/2 correct -> macro = 0.5, micro = 1/3.
    set_dir = tmp_path / "data" / "eval"
    set_dir.mkdir(parents=True)
    items = [
        ("N1-000", "A"),
        ("N2-000", "B"),
        ("N2-001", "B"),
    ]
    with open(set_dir / "labels.jsonl", "w", encoding="utf-8") as lf:
        for tid, gold in items:
            lf.write(json.dumps({"id": tid, "gold": gold}) + "\n")
    with gzip.open(set_dir / "states.jsonl.gz", "wt", encoding="utf-8") as sf:
        for tid, _ in items:
            sf.write(json.dumps({"id": tid, "state": "{}"}) + "\n")

    fake_score = SimpleNamespace(
        score_answer=lambda label, row: (
            1 if json.loads(row["response"])["answer"] == label["gold"] else 0,
            1.0 if json.loads(row["response"])["answer"] == label["gold"] else 0.0,
        )
    )
    monkeypatch.setattr(eval_bench, "_load_tavernbench_modules", lambda root: (SimpleNamespace(), fake_score))
    monkeypatch.setattr(
        eval_bench,
        "_answer_state_task_with_record",
        lambda sc, st_row, *a, **kw: (
            {"answer": "A"},
            {
                "id": st_row["id"],
                "scenario": sc,
                "group": "policy_map",
                "seat": 0,
                "n_candidates": 2,
                "n_legal": 2,
                "n_applied": 2,
                "n_ties": 0,
                "scores": [1.0, 0.0],
                "answer": "A",
                "fallback": False,
                "lookahead": False,
            },
        ),
    )

    r = evaluate_tavernbench(tiny_model, tiny_adapter, tmp_path, split="eval")
    assert r["decision_accuracy"] == pytest.approx(0.5)
    assert r["full_play_accuracy"] == pytest.approx(0.5)
    assert r["micro_full_play_accuracy"] == pytest.approx(1.0 / 3.0)
    assert r["groups"]["policy_map"]["correct"] == 1
    assert r["groups"]["policy_map"]["n"] == 3
    assert r["groups"]["policy_map"]["acc"] == pytest.approx(1.0 / 3.0)


def test_colliding_output_paths_rejected(tmp_path, tiny_model, tiny_adapter):
    import os

    same = tmp_path / "same.jsonl"
    with pytest.raises(ValueError, match="collision"):
        evaluate_tavernbench(tiny_model, tiny_adapter, tmp_path, out_answers=same, out_items=same)

    f1 = tmp_path / "orig.jsonl"
    f1.write_text("keep", encoding="utf-8")
    f2 = tmp_path / "hardlink.jsonl"
    os.link(f1, f2)
    with pytest.raises(ValueError, match="collision"):
        evaluate_tavernbench(tiny_model, tiny_adapter, tmp_path, out_answers=f1, out_items=f2)
    assert f1.read_text(encoding="utf-8") == "keep"

    # Output path colliding with benchmark input labels.jsonl must fail before modifying input
    set_dir = tmp_path / "data" / "eval"
    set_dir.mkdir(parents=True, exist_ok=True)
    labels_file = set_dir / "labels.jsonl"
    labels_file.write_text('{"id":"N1-000"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="collision"):
        evaluate_tavernbench(tiny_model, tiny_adapter, tmp_path, split="eval", out_items=labels_file)
    assert labels_file.read_text(encoding="utf-8") == '{"id":"N1-000"}\n'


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
