"""Task 9: R1 tiered evaluation (T0 bots / T1+ library seats) with paired seeds and seat rotation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from autotavern_rl import eval_r1
from autotavern_rl.eval_r1 import compare_r1, evaluate_r1
from autotavern_rl.opponent_library import LibrarySeatController, collect_entries, save_library
from autotavern_rl.stats import SEEDSET_SMOKE

CURVES = {"T1": {t: 12.0 * t for t in range(1, 16)}}


@pytest.fixture(scope="module")
def exam_library(tmp_path_factory):
    p = tmp_path_factory.mktemp("lib") / "exam.jsonl.gz"
    save_library(p, collect_entries(n_games=3, seed_base=7_100_000, threads=1), {"split": "exam", "curve_source": None})
    return p


def _games(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(tiny_model, tiny_adapter, tier, out, lib=None, n=16, decoding="greedy", **kw):
    return evaluate_r1(
        tiny_model,
        tiny_adapter,
        tier=tier,
        library_path=lib,
        curves=CURVES if tier != "T0" else None,
        n_games=n,
        seedset=SEEDSET_SMOKE,
        decoding=decoding,
        threads=2,
        out_games=out,
        **({"curve_source": "sim_bot_relative"} if tier != "T0" else {}),
        **kw,
    )


def test_t0_runs_and_rotates_seats(tiny_model, tiny_adapter, tmp_path):
    r = _run(tiny_model, tiny_adapter, "T0", tmp_path / "g.jsonl")
    games = _games(tmp_path / "g.jsonl")
    assert r["tier"] == "T0" and r["decoding"] == "greedy" and r["n"] == 16 and len(games) == 16
    assert {g["seat"] for g in games} == set(range(8))
    assert [g["k"] for g in games] == list(range(16)) and games[3]["seed"] == SEEDSET_SMOKE + 3
    assert r["avg_placement"]["n"] + r["truncated"] == 16
    assert r["manifest"]["seedset"] == SEEDSET_SMOKE and r["manifest"]["extra"]["tier"] == "T0"
    assert set(r) >= {"top1", "top4", "inject_fail", "diag", "timing"}


def test_t1_library_runs_and_is_reproducible_greedy(tiny_model, tiny_adapter, tmp_path, exam_library):
    a = _run(tiny_model, tiny_adapter, "T1", tmp_path / "a.jsonl", lib=exam_library)
    b = _run(tiny_model, tiny_adapter, "T1", tmp_path / "b.jsonl", lib=exam_library)
    ga, gb = _games(tmp_path / "a.jsonl"), _games(tmp_path / "b.jsonl")
    assert [g["placement"] for g in ga] == [g["placement"] for g in gb]
    assert {g["seat"] for g in ga} == set(range(8))
    assert a["inject_fail"] == 0 and a["timing"]["inject_calls"] > 0
    assert a["manifest"]["extra"]["curve_source"] == "sim_bot_relative" == a["curve_source"]
    assert a["library"]["split"] == "exam"
    assert a["scale"]["n"] > 0 and 0.0 <= a["scale"]["frac_in_0.5_2"] <= 1.0
    assert a["diag"], "per-turn diagnostics missing"
    cmp = compare_r1(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert cmp["mean_diff"] == 0 and cmp["n"] == 16 - a["truncated"]


def test_sampled_decoding_reported(tiny_model, tiny_adapter, tmp_path):
    r = _run(tiny_model, tiny_adapter, "T0", tmp_path / "s.jsonl", n=8, decoding="sample")
    assert r["decoding"] == "sample" and r["manifest"]["extra"]["decoding"] == "sample"


def test_train_split_library_is_refused(tiny_model, tiny_adapter, tmp_path):
    p = tmp_path / "train.jsonl.gz"
    save_library(p, collect_entries(n_games=1, seed_base=7_200_000, threads=1), {"split": "train"})
    with pytest.raises(ValueError, match="exam"):
        _run(tiny_model, tiny_adapter, "T1", None, lib=p, n=8)


def test_compare_r1_refuses_different_conditions(tiny_model, tiny_adapter, tmp_path):  # Codex R1 #11
    _run(tiny_model, tiny_adapter, "T0", tmp_path / "g.jsonl", n=8, decoding="greedy")
    _run(tiny_model, tiny_adapter, "T0", tmp_path / "s.jsonl", n=8, decoding="sample")
    rows = _games(tmp_path / "g.jsonl")
    assert rows[0]["tier"] == "T0" and rows[0]["decoding"] == "greedy"
    with pytest.raises(ValueError, match="decoding"):
        compare_r1(tmp_path / "g.jsonl", tmp_path / "s.jsonl")
    assert compare_r1(tmp_path / "g.jsonl", tmp_path / "g.jsonl")["decoding"] == "greedy"


def test_compare_r1_refuses_unpaired_files(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    meta = {"tier": "T0", "decoding": "greedy", "condition": None}
    a.write_text(json.dumps({"k": 0, "seed": 1, "seat": 0, "placement": 3, "truncated": False, **meta}) + "\n")
    b.write_text(json.dumps({"k": 0, "seed": 2, "seat": 0, "placement": 3, "truncated": False, **meta}) + "\n")
    with pytest.raises(ValueError, match="paired"):
        compare_r1(a, b)


class _ZeroMaskEnv:
    """Wraps a BatchEnv so every slot reports an all-zero legal mask."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def observe(self):
        o = self._inner.observe()
        o["action_mask"][:] = False
        return o


class _AlwaysRejectedEnv:
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def step(self, actions):
        r, d, info = self._inner.step(actions)
        info["rejected"] = np.ones_like(info["rejected"])
        return r, np.zeros_like(d), info


@pytest.mark.parametrize("tier", ["T0", "T1"])
def test_r1_loop_has_fuses(tiny_model, tiny_adapter, monkeypatch, exam_library, tier):
    real = eval_r1._seeded_env
    lib = exam_library if tier == "T1" else None
    # Fuse 1: all-zero mask on the learner truncates instead of hanging
    monkeypatch.setattr(eval_r1, "_seeded_env", lambda *a, **k: _ZeroMaskEnv(real(*a, **k)))
    r = _run(tiny_model, tiny_adapter, tier, None, lib=lib, n=8)
    assert r["truncated"] == 8 and r["fuse"]["zero_mask"] == 8
    # Fuse 2: consecutive rejected learner actions
    monkeypatch.setattr(eval_r1, "_seeded_env", lambda *a, **k: _AlwaysRejectedEnv(real(*a, **k)))
    r = _run(tiny_model, tiny_adapter, tier, None, lib=lib, n=8)
    assert r["truncated"] == 8 and r["fuse"]["rejected"] == 8
    # Fuse 3: max_wave_steps
    monkeypatch.setattr(eval_r1, "_seeded_env", real)
    r = _run(tiny_model, tiny_adapter, tier, None, lib=lib, n=8, max_wave_steps=3)
    assert r["truncated"] == 8 and r["fuse"]["max_wave_steps"] == 8


def test_library_stall_fuse_truncates_game(tiny_model, tiny_adapter, monkeypatch, exam_library):  # Review Focus 1
    monkeypatch.setattr(LibrarySeatController, "tick", lambda self, turn: True)
    r = _run(tiny_model, tiny_adapter, "T1", None, lib=exam_library, n=8)
    assert r["truncated"] == 8 and r["fuse"]["library_stall"] == 8


def test_compare_r1_checks_opponent_condition_and_requires_metadata(tmp_path):  # Codex R2 #11
    def _w(p, **kw):
        row = {"k": 0, "seed": 1, "seat": 0, "placement": 3, "truncated": False, **kw}
        p.write_text(json.dumps(row) + "\n")

    base = {"tier": "T1", "decoding": "sample"}
    _w(tmp_path / "a.jsonl", **base, condition="lib1:cur1")
    _w(tmp_path / "b.jsonl", **base, condition="lib2:cur1")
    with pytest.raises(ValueError, match="condition"):
        compare_r1(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    _w(tmp_path / "c.jsonl")
    with pytest.raises(ValueError, match="tier"):
        compare_r1(tmp_path / "c.jsonl", tmp_path / "c.jsonl")


def test_condition_is_written_to_game_rows(tiny_model, tiny_adapter, tmp_path):
    _run(tiny_model, tiny_adapter, "T0", tmp_path / "g.jsonl", n=8, condition="bots")
    assert {r["condition"] for r in _games(tmp_path / "g.jsonl")} == {"bots"}


def test_library_tier_requires_curve_source(tiny_model, tiny_adapter, exam_library):
    with pytest.raises(ValueError, match="curve_source"):
        evaluate_r1(
            tiny_model, tiny_adapter, tier="T1", library_path=exam_library, curves=CURVES,
            n_games=8, seedset=SEEDSET_SMOKE, decoding="greedy", threads=1,
        )  # fmt: skip


def test_merge_refuses_old_or_mixed_chunks(tiny_model, tiny_adapter, tmp_path, exam_library):  # Codex ladder review
    from autotavern_rl.eval_r1 import merge_r1

    a = _run(tiny_model, tiny_adapter, "T1", tmp_path / "a.jsonl", lib=exam_library, n=8)
    old = {**a, "timing": {k: v for k, v in a["timing"].items() if k not in ("scale_n", "scale_in")}}
    with pytest.raises(ValueError, match="older"):
        merge_r1([old], _games(tmp_path / "a.jsonl"))
    with pytest.raises(ValueError, match="curve_source"):
        merge_r1([a, {**a, "curve_source": "37.2"}], _games(tmp_path / "a.jsonl"))
    t0 = _run(tiny_model, tiny_adapter, "T0", None, n=8)
    assert t0["scale"] == {"n": 0, "frac_in_0.5_2": None}


def test_r1_diag_populates_move_undo_and_sell_rate(tiny_model, tiny_adapter):
    res = _run(tiny_model, tiny_adapter, "T0", None, n=8, decoding="sample")
    diag = res["diag"]
    assert diag, "expected non-empty per-turn diagnostics"
    # Every recorded turn with an EndTurn must record numeric move_undo stats (no longer None/missing)
    assert any(isinstance(td.get("move_undo"), dict) and td["move_undo"]["n"] > 0 for td in diag.values())
    # By turn >= 2, a player with board minions has sell opportunities, so sell_utilization is populated
    assert any(
        td.get("sell_opportunities", 0) > 0 and 0.0 <= float(td["sell_utilization"]) <= 1.0
        for td in diag.values()
    )

