"""Task 10: R3 mixed-version tables with OpenSkill ratings."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from autotavern_rl import arena
from autotavern_rl.arena import HELD_OUT, load_policy, play_tables, rate
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.stats import SEEDSET_SMOKE


def _save_ckpt(path, cfg, tiny_adapter, static_meta_table, seed):
    torch.manual_seed(seed)
    text = np.zeros((static_meta_table.shape[0], cfg.text_emb_dim), dtype=np.float32)
    m = EntityTransformerPolicy(cfg, tiny_adapter.dims, static_meta_table, text)
    torch.save({"model": m.state_dict(), "model_cfg": asdict(cfg), "meta": {}}, path)
    return path


@pytest.fixture
def two_ckpts(tmp_path, tiny_model_cfg, tiny_adapter, static_meta_table):
    a = _save_ckpt(tmp_path / "a.pt", tiny_model_cfg, tiny_adapter, static_meta_table, 1)
    b_cfg = replace(tiny_model_cfg, d_model=48, d_ff=96)
    b = _save_ckpt(tmp_path / "b.pt", b_cfg, tiny_adapter, static_meta_table, 2)
    return a, b


def test_load_policy_uses_each_checkpoint_model_cfg(two_ckpts):  # Review Focus 5
    (ma, _, ia), (mb, _, ib) = (load_policy(p, torch.device("cpu")) for p in two_ckpts)
    assert ma.cfg.d_model == 32 and mb.cfg.d_model == 48
    assert ib["model_cfg"]["d_model"] == 48 and ia["text_emb"]["effective"] == "zero"


def test_load_policy_refuses_checkpoint_without_model_cfg(tmp_path, two_ckpts):
    state = torch.load(two_ckpts[0], weights_only=False)
    torch.save({"model": state["model"]}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="model_cfg"):
        load_policy(tmp_path / "old.pt", torch.device("cpu"))


def test_mixed_architectures_share_tables_and_are_reproducible(two_ckpts, tmp_path):
    pols = {"A": load_policy(two_ckpts[0], torch.device("cpu"))[0], "B": load_policy(two_ckpts[1], torch.device("cpu"))[0]}
    t1 = play_tables(pols, n_tables=4, seedset=SEEDSET_SMOKE, decoding="greedy", threads=2, out_tables=tmp_path / "t.jsonl")
    t2 = play_tables(pols, n_tables=4, seedset=SEEDSET_SMOKE, decoding="greedy", threads=2)
    assert len(t1) == 4 and [t["placements"] for t in t1] == [t["placements"] for t in t2]
    for t in t1:
        assert sorted(t["seats"]) == [str(s) for s in range(8)]
        assert sorted(t["seats"].values()).count("A") == 4 and t["dup"] is True
        if not t["truncated"]:
            assert sorted(t["placements"].values()) == list(range(1, 9))
    assert t1[0]["seats"] != t1[1]["seats"]  # seating rotates with k
    rows = [json.loads(x) for x in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["k"] for r in rows] == [0, 1, 2, 3] and rows[2]["seed"] == SEEDSET_SMOKE + 2


def test_rate_orders_consistent_winner_first():
    tables = []
    for k in range(20):
        seats = {str(s): ("A" if s == 0 else "B" if s == 1 else f"X{s}") for s in range(8)}
        placements = {"0": 1, "1": 8, **{str(s): s for s in range(2, 8)}}
        tables.append({"k": k, "seats": seats, "placements": placements, "truncated": False})
    r = rate(tables)
    assert r["A"]["mu"] > r["B"]["mu"] and r["A"]["n_games"] == 20
    assert r["A"]["conservative"] == pytest.approx(r["A"]["mu"] - 3 * r["A"]["sigma"])
    assert r["A"]["avg_placement"]["mean"] == 1.0


def test_rate_merges_duplicate_seats_and_skips_truncated():
    seats = {str(s): ("A" if s < 4 else "B") for s in range(8)}
    good = {"k": 0, "seats": seats, "placements": {str(s): s + 1 for s in range(8)}, "truncated": False}
    bad = {"k": 1, "seats": seats, "placements": {}, "truncated": True}
    r = rate([good, bad])
    assert r["A"]["mu"] > 25.0 > r["B"]["mu"] and r["A"]["n_games"] == 4
    assert r["A"]["sigma"] < 25.0 / 3  # four observations shrink sigma below the prior


def test_rate_prior_is_used():
    seats = {str(s): ("A" if s == 0 else f"X{s}") for s in range(8)}
    t = [{"k": 0, "seats": seats, "placements": {str(s): s + 1 for s in range(8)}, "truncated": False}]
    r = rate(t, prior={"A": {"mu": 40.0, "sigma": 1.0}})
    assert r["A"]["mu"] > 39.0 and r["A"]["sigma"] < 1.01  # openskill adds a small tau drift


def test_held_out_constant():
    assert HELD_OUT == ("S-200", "L-575", "rung1_v2-875")
    assert arena.assert_not_held_out(["L-600", "iter50"]) is None
    with pytest.raises(ValueError):
        arena.assert_not_held_out(["L-600", "L-575"])


class _ZeroMaskEnv:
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


def test_arena_loop_has_fuses(two_ckpts, monkeypatch):
    pols = {"A": load_policy(two_ckpts[0], torch.device("cpu"))[0]}
    real = arena._seeded_env
    monkeypatch.setattr(arena, "_seeded_env", lambda *a, **k: _ZeroMaskEnv(real(*a, **k)))
    t = play_tables(pols, n_tables=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=1)
    assert all(x["truncated"] and x["truncate_reason"] == "zero_mask" for x in t)
    monkeypatch.setattr(arena, "_seeded_env", lambda *a, **k: _AlwaysRejectedEnv(real(*a, **k)))
    t = play_tables(pols, n_tables=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=1)
    assert all(x["truncated"] and x["truncate_reason"] == "rejected" for x in t)
    monkeypatch.setattr(arena, "_seeded_env", real)
    t = play_tables(pols, n_tables=2, seedset=SEEDSET_SMOKE, decoding="greedy", threads=1, max_wave_steps=3)
    assert all(x["truncated"] and x["truncate_reason"] == "max_wave_steps" for x in t)
    assert rate(t) == {}
