"""Task 8: R1-v0 opponent library (bot-sourced entries, stable split, scaling, seat injection)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import taverngym

from autotavern_rl.opponent_library import (
    LibrarySeatController,
    collect_entries,
    group_by_turn,
    load_library,
    save_library,
    scale_entry,
    split_train_exam,
)
from autotavern_rl.stats import SEEDSET_SMOKE


def _minion(atk: int, hp: int, eid: int = 1) -> dict:
    return {
        "eid": eid,
        "card": 441,
        "atk": atk,
        "hp": hp,
        "max_hp": hp,
        "peak_atk": atk,
        "peak_hp": hp,
        "pool_copies": 1,
    }


def _entry(board_stats: int = 40, seed: int = 1, turn: int = 3) -> dict:
    # four minions whose atk+hp sum to board_stats
    per = board_stats // 4
    board = [_minion(per // 2, per - per // 2, eid=i + 1) for i in range(4)]
    return {
        "turn": turn,
        "board": board,
        "hand": [],
        "tier": 2,
        "source_seed": seed,
        "source_seat": 3,
        "board_stats": sum(m["atk"] + m["hp"] for m in board),
    }


def _fake_entries(seeds) -> list[dict]:
    return [_entry(seed=s) for s in seeds for _ in range(2)]


@pytest.fixture(scope="module")
def real_entries() -> list[dict]:
    return collect_entries(n_games=2, seed_base=7_000_000, threads=1, max_turn=15)


def _play_until_turn(env, turn: int, ctl: LibrarySeatController, learner_seat: int = 0) -> None:
    for _ in range(2000):
        g = json.loads(env.save(0))["game"]
        if g["turn"] >= turn and g["phase"] == "Recruit":
            return
        obs = env.observe()
        acts = np.array([ctl.act(m) if m.any() else 0 for m in obs["action_mask"]], dtype=np.int64)
        env.step(acts)
    raise AssertionError("game never reached the requested turn")


def test_split_is_stable_and_disjoint():
    e = _fake_entries(seeds=range(500))
    tr, ex = split_train_exam(e)
    assert not ({x["source_seed"] for x in tr} & {x["source_seed"] for x in ex})
    assert split_train_exam(e)[1] == ex and 0.15 < len(ex) / len(e) < 0.25
    # stability does not depend on list order
    _, ex_rev = split_train_exam(list(reversed(e)))
    assert {x["source_seed"] for x in ex_rev} == {x["source_seed"] for x in ex}


def test_scale_hits_target_without_noise():
    ent, s = scale_entry(_entry(board_stats=40), target=80.0, sigma=0.0, rng=np.random.default_rng(0))
    assert sum(m["atk"] + m["hp"] for m in ent["board"]) == pytest.approx(80, rel=0.1)
    assert all(m["pool_copies"] == 0 for m in ent["board"])
    assert s == pytest.approx(2.0) and ent["board_stats"] == sum(m["atk"] + m["hp"] for m in ent["board"])
    assert all(m["max_hp"] == m["hp"] and m["peak_atk"] == m["atk"] for m in ent["board"])


def test_scale_is_clipped_and_does_not_mutate_input():
    src = _entry(board_stats=40)
    before = json.dumps(src, sort_keys=True)
    _, s = scale_entry(src, target=1e9, sigma=0.0, rng=np.random.default_rng(0))
    assert s == pytest.approx(50.0)
    _, s = scale_entry(src, target=1e-9, sigma=0.0, rng=np.random.default_rng(0))
    assert s == pytest.approx(1 / 50)
    assert json.dumps(src, sort_keys=True) == before


def test_scale_empty_board_keeps_scale_one():
    e = _entry()
    e["board"], e["board_stats"] = [], 0
    ent, s = scale_entry(e, target=50.0, sigma=0.0, rng=np.random.default_rng(0))
    assert s == 1.0 and ent["board"] == []


def test_collect_entries_only_bot_seats_and_turns(real_entries):
    assert real_entries, "collection produced no entries"
    assert all(1 <= e["source_seat"] <= 7 for e in real_entries)
    turns = {e["turn"] for e in real_entries}
    assert turns >= set(range(1, 11)) and max(turns) <= 15
    e = real_entries[-1]
    assert e["board_stats"] == sum(m["atk"] + m["hp"] for m in e["board"])
    assert len({e["source_seed"] for e in real_entries}) == 2


def test_library_save_load_round_trip(tmp_path, real_entries):
    p = tmp_path / "lib.jsonl.gz"
    save_library(p, real_entries[:50], {"split": "exam", "curve_source": None})
    ents, meta = load_library(p)
    assert ents == real_entries[:50]
    assert meta["split"] == "exam" and meta["sim_version"] == taverngym.game_version() and meta["n_entries"] == 50


def test_injection_round_trip_is_legal(real_entries):
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(group_by_turn(real_entries), curve={t: 30.0 * t for t in range(1, 16)}, sigma=0.0, seed=0)
    _play_until_turn(env, 3, ctl, learner_seat=0)
    info = ctl.on_turn_start(env, 0, seats=list(range(1, 8)), turn=3)
    assert info["injected"] is True
    g = json.loads(env.save(0))["game"]
    assert env.observe()["action_mask"][0].any()  # still has a legal action after injection
    assert all(abs(b - 90) / 90 < 0.25 for b in info["board_stats"])
    injected_boards = [g["players"][s]["board"] for s in info["seats"]]
    assert all(m["pool_copies"] == 0 for b in injected_boards for m in b)
    eids = [m["eid"] for p in g["players"] for m in p["board"] + p["hand"] if isinstance(m, dict) and "eid" in m]
    assert len(eids) == len(set(eids))  # injected minions got fresh entity ids
    # the game keeps running after injection
    for _ in range(20):
        obs = env.observe()
        env.step(np.array([ctl.act(m) if m.any() else 0 for m in obs["action_mask"]], dtype=np.int64))


def test_injection_failure_falls_back_and_counts(real_entries, monkeypatch):
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(group_by_turn(real_entries), curve={t: 30.0 * t for t in range(1, 16)}, sigma=0.0, seed=0)
    _play_until_turn(env, 2, ctl)
    before = env.save(0)

    class _Rejecting:
        def __init__(self, inner):
            self._inner = inner

        def save(self, i):
            return self._inner.save(i)

        def load(self, i, s):
            if s != before:
                raise ValueError("engine rejected state")
            self._inner.load(i, s)

    info = ctl.on_turn_start(_Rejecting(env), 0, seats=list(range(1, 8)), turn=2)
    assert info["injected"] is False and ctl.inject_fail == 1
    assert env.save(0) == before


def test_failed_restore_after_rejected_injection_aborts(real_entries):  # Codex R1 #13
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(group_by_turn(real_entries), curve={t: 30.0 * t for t in range(1, 16)}, sigma=0.0, seed=0)
    _play_until_turn(env, 2, ctl)

    class _Broken:
        def save(self, i):
            return env.save(i)

        def load(self, i, s):
            raise ValueError("engine rejected state")

    with pytest.raises(RuntimeError, match="restoring"):
        ctl.on_turn_start(_Broken(), 0, seats=list(range(1, 8)), turn=2)


def test_opponents_do_not_depend_on_which_other_seats_are_alive(real_entries):  # Codex R1 #1 (pairing)
    curve = {t: 30.0 * t for t in range(1, 16)}
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    _play_until_turn(env, 3, LibrarySeatController(group_by_turn(real_entries), curve=curve, sigma=0.25, seed=0))
    base = env.save(0)
    a = LibrarySeatController(group_by_turn(real_entries), curve=curve, sigma=0.25, seed=123).on_turn_start(
        env, 0, seats=list(range(1, 8)), turn=3
    )
    st = json.loads(base)
    st["game"]["players"][2]["alive"] = False
    env.load(0, json.dumps(st))
    b = LibrarySeatController(group_by_turn(real_entries), curve=curve, sigma=0.25, seed=123).on_turn_start(
        env, 0, seats=list(range(1, 8)), turn=3
    )
    pa = dict(zip(a["seats"], zip(a["board_stats"], a["targets"])))
    pb = dict(zip(b["seats"], zip(b["board_stats"], b["targets"])))
    assert 2 in pa and 2 not in pb
    assert all(pa[s] == pb[s] for s in pb)


def test_collect_entries_refuses_partial_collection():  # Codex R1 #12
    with pytest.raises(RuntimeError, match="max_steps"):
        collect_entries(n_games=1, seed_base=7_000_000, threads=1, max_steps=3)


def test_revert_restores_pre_injection_state(real_entries):
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(group_by_turn(real_entries), curve={t: 30.0 * t for t in range(1, 16)}, sigma=0.0, seed=0)
    _play_until_turn(env, 2, ctl)
    before = env.save(0)
    assert ctl.on_turn_start(env, 0, seats=list(range(1, 8)), turn=2)["injected"]
    ctl.revert(env, 0)
    assert env.save(0) == before and ctl.inject_fail == 1


def test_library_seat_never_deadlocks_on_pending_choice():  # Review Focus 1
    ctl = LibrarySeatController({3: [_entry()]}, curve={3: 40.0}, sigma=0.0, seed=0)
    mask = np.zeros(taverngym.N_ACTIONS, bool)
    mask[30] = True  # only Choose is legal
    assert ctl.act(mask) == 30
    mask[0] = True
    assert ctl.act(mask) == 0


def test_stall_fuse_after_200_steps_without_turn_progress():  # Review Focus 1
    ctl = LibrarySeatController({3: [_entry()]}, curve={3: 40.0}, sigma=0.0, seed=0)
    assert not any(ctl.tick(turn=3) for _ in range(200))
    assert ctl.tick(turn=3) is True
    assert ctl.tick(turn=4) is False  # progress resets the counter


def test_stall_fuse_works_with_float_turn_keys():  # Codex R1 #3: the loop passes F_TURN floats
    ctl = LibrarySeatController({3: [_entry()]}, curve={3: 40.0}, sigma=0.0, seed=0)
    assert not any(ctl.tick(turn=0.25) for _ in range(200))
    assert ctl.tick(turn=0.25) is True


# ---------------------------------------------------------------- relative ladder (architecture review 2026-12-05)
from autotavern_rl.opponent_library import RELATIVE_CURVE_SOURCE, main as library_main, relative_ladder_curves  # noqa: E402


def _stats_entry(turn: int, bs: int, seed: int = 1) -> dict:
    e = _entry(board_stats=max(bs, 4), seed=seed, turn=turn)
    e["board_stats"] = bs
    return e


def test_relative_ladder_base_is_per_turn_median_times_ratios():
    ents = [_stats_entry(3, v) for v in (10, 20, 90)] + [_stats_entry(4, v) for v in (5, 7)]
    lad = relative_ladder_curves(ents, max_turn=4)
    assert lad["curve_source"] == RELATIVE_CURVE_SOURCE == "sim_bot_relative"
    assert lad["ratios"] == [1.0, 1.5, 2.25, 3.375]
    assert lad["base"][3] == 20.0 and lad["base"][4] == 6.0
    assert lad["curves"]["T1"][3] == 20.0 and lad["curves"]["T4"][3] == pytest.approx(20.0 * 3.375)
    assert lad["curves"]["T2"][4] == pytest.approx(9.0)
    assert sorted(lad["curves"]["T3"]) == [1, 2, 3, 4]  # turns without entries are filled
    assert lad["sim_version"] == taverngym.game_version()


def test_relative_ladder_is_monotone_and_reproducible(real_entries):
    a = relative_ladder_curves(real_entries)
    b = relative_ladder_curves(list(reversed(real_entries)))
    assert a == b
    for t in range(1, 16):
        vals = [a["curves"][tier][t] for tier in ("T1", "T2", "T3", "T4")]
        assert all(x < y for x, y in zip(vals, vals[1:]))


def test_relative_ladder_rejects_non_increasing_ratios():
    with pytest.raises(ValueError):
        relative_ladder_curves([_stats_entry(3, 10)], ratios=(1.0, 1.0, 2.0, 3.0))


def test_cli_emits_relative_curves_with_library_hashes(tmp_path):
    out = tmp_path / "curves_rel.json"
    library_main(["--games", "2", "--threads", "1", "--out-dir", str(tmp_path / "lib"), "--emit-relative-curves", str(out)])
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["curve_source"] == "sim_bot_relative" and obj["ratios"] == [1.0, 1.5, 2.25, 3.375]
    assert set(obj["library_sha256"]) == {"r1v0_train.jsonl.gz", "r1v0_exam.jsonl.gz"}
    assert set(obj["curves"]) == {"T1", "T2", "T3", "T4"} and "1" in obj["base"]
    # curves-only mode re-derives the same ladder from the saved library
    out2 = tmp_path / "again.json"
    library_main(["--out-dir", str(tmp_path / "lib"), "--curves-only", "--emit-relative-curves", str(out2)])
    assert json.loads(out2.read_text(encoding="utf-8"))["curves"] == obj["curves"]


def test_relative_ladder_median_counts_empty_boards():  # Codex ladder review P1
    lad = relative_ladder_curves([_stats_entry(3, v) for v in (0, 10, 20)], max_turn=3)
    assert lad["base"][3] == 10.0


def test_curves_only_uses_library_sim_version_and_max_turn(tmp_path, real_entries):  # Codex ladder review P1
    lib = tmp_path / "lib"
    short = [e for e in real_entries if e["turn"] <= 6]
    save_library(lib / "r1v0_train.jsonl.gz", short, {"split": "train", "max_turn": 6})
    save_library(lib / "r1v0_exam.jsonl.gz", short[:10], {"split": "exam", "max_turn": 6})
    for p in ("r1v0_train.jsonl.gz", "r1v0_exam.jsonl.gz"):  # pretend the library came from an older simulator
        ents, meta = load_library(lib / p)
        save_library(lib / p, ents, {**meta, "sim_version": "37.0.1.0"})
    out = tmp_path / "c.json"
    library_main(["--out-dir", str(lib), "--curves-only", "--emit-relative-curves", str(out)])
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["sim_version"] == "37.0.1.0" and sorted(obj["base"], key=int)[-1] == "6"
