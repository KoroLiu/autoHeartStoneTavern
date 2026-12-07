"""S3-M0 verification tests for Patch 37.2 (`PrentendYan/taverngym-37.2`) and Rust-native `LibrarySpec`."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl.action_filter import ActionFilter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import (
    DEFAULT_PATCH_37_2_PRESET,
    EnvRunner,
    build_env_config,
    taverngym_capabilities,
    taverngym_supports_37_2,
)
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.rust_library import (
    build_rust_library_spec,
    cumulative_weight_bits,
    extract_lib_entry_from_player,
)

# Offset in OBS_FLOATS for Pending::Timewarp (GLOBAL_F=53 + N_QUESTS*QUEST_F=6 + kind_idx=8)
_F_PENDING_TIMEWARP = 67


def test_build_env_config_preset_and_caps():
    cfg = build_env_config(preset=DEFAULT_PATCH_37_2_PRESET)
    assert cfg is not None
    assert cfg["preset"] == "37.2"
    assert len(cfg["turn_action_caps"]) > 0

    # Explicit extra preset takes precedence over preset kwarg
    cfg2 = build_env_config(extra={"preset": "36.6.3"}, preset="37.2")
    assert cfg2 is not None
    assert cfg2["preset"] == "36.6.3"


def test_taverngym_capabilities_shape():
    caps = taverngym_capabilities()
    assert caps["n_actions"] == 245
    assert caps["obs_floats"] == 3227
    assert caps["obs_cards"] == 124
    assert caps["n_cards"] >= 3984
    assert isinstance(caps["has_observe_into"], bool)
    assert isinstance(caps["has_library_spec"], bool)
    assert isinstance(caps["supports_preset_37_2"], bool)


def test_cumulative_weight_bits_and_spec_validation():
    bits = cumulative_weight_bits([1.0, 3.0])
    assert len(bits) == 2
    assert struct.unpack("<d", struct.pack("<Q", bits[0]))[0] == pytest.approx(0.25)
    assert struct.unpack("<d", struct.pack("<Q", bits[1]))[0] == 1.0

    with pytest.raises(ValueError):
        cumulative_weight_bits([])
    with pytest.raises(ValueError):
        cumulative_weight_bits([1.0, 0.0])

    dummy_entry = {"tier": 1, "board": []}
    spec = build_rust_library_spec(
        seats=[1, 2, 3],
        entries_by_round={1: [dummy_entry], 5: [dummy_entry]},
        run_seed=99,
        extras=True,
    )
    assert spec["seats"] == [1, 2, 3]
    assert spec["late"] == 5
    assert spec["extras"] is True
    assert [p["round"] for p in spec["pools"]] == [1, 5]

    with pytest.raises(ValueError):
        build_rust_library_spec(seats=[1, 1], entries_by_round={1: [dummy_entry]})
    with pytest.raises(ValueError):
        build_rust_library_spec(seats=[8], entries_by_round={1: [dummy_entry]})
    with pytest.raises(ValueError):
        build_rust_library_spec(seats=[1], entries_by_round={})


def _collect_sample_37_2_entries(n_games: int = 4, max_steps: int = 240) -> tuple[dict[int, list[dict]], str]:
    """Play a short 37.2 game with bots and extract real Rust-compatible LibEntry snapshots by turn."""
    cfg = build_env_config(preset=DEFAULT_PATCH_37_2_PRESET)
    env = taverngym.BatchEnv(n_games=n_games, seed=2026372, controlled=(0,), config=cfg, threads=2)
    by_turn: dict[int, list[dict]] = {}
    hero_str: str = ""
    catalog = {int(c["cid"]): str(c["id"]) for c in json.loads(taverngym.catalog_json())}

    for _ in range(max_steps):
        obs = env.observe()
        for gi in range(n_games):
            state = json.loads(env.save(gi))
            g = state["game"]
            turn = int(g["turn"])
            if g.get("phase") == "Recruit" and turn >= 1 and len(by_turn.get(turn, [])) < 3:
                for p in g["players"]:
                    if p.get("alive") and p.get("board"):
                        if not hero_str and p.get("hero") is not None:
                            hero_str = catalog.get(int(p["hero"]), "")
                        entry = extract_lib_entry_from_player(p, include_extras=True)
                        by_turn.setdefault(turn, []).append(entry)
                        if len(by_turn[turn]) >= 3:
                            break
        acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in obs["action_mask"]]
        _, _, info = env.step(acts)
        assert not info["rejected"].any()
        if len(by_turn) >= 5:
            break
    assert by_turn, "Expected to capture at least one non-empty recruit board in 37.2"
    return by_turn, hero_str


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_37_2_preset_mechanics_and_catalog():
    caps = taverngym_capabilities()
    assert caps["has_observe_into"] is True
    assert caps["has_library_spec"] is True

    catalog = json.loads(taverngym.catalog_json())
    texts = " ".join((c.get("text") or "") for c in catalog)
    assert "Resilient" in texts
    assert "Mission:" in texts

    runner = EnvRunner(n_games=8, seed=101, threads=4, controlled=(0,), preset=DEFAULT_PATCH_37_2_PRESET)
    env = runner.make_wave_env()
    timewarp_steps = 0
    done_count = 0
    buf = None
    for _ in range(400):
        buf = env.observe_into(buf)
        timewarp_steps += int((buf["features"][:, _F_PENDING_TIMEWARP] > 0.5).sum())
        masks = buf["action_mask"]
        acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in masks]
        _, dones, info = env.step(acts)
        assert not info["rejected"].any()
        done_count += int(dones.sum())
    assert timewarp_steps > 0, "Expected Timewarp visits to trigger under preset='37.2'"
    assert done_count > 0, "Expected at least one game to finish within 400 steps"


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_37_2_observe_into_matches_observe_and_model_forward(tmp_path):
    cfg = build_env_config(preset=DEFAULT_PATCH_37_2_PRESET)
    env = taverngym.BatchEnv(n_games=4, seed=77, controlled=(0,), config=cfg, threads=2)
    o_copy = env.observe()
    o_into = env.observe_into()
    assert np.array_equal(o_copy["features"], o_into["features"])
    assert np.array_equal(o_copy["cards"], o_into["cards"])
    assert np.array_equal(o_copy["action_mask"], o_into["action_mask"])
    assert np.array_equal(o_copy["ready"], o_into["ready"])

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(tmp_path / "emb.npy", use_text_emb=False)
    policy = EntityTransformerPolicy(
        ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, use_text_emb=False, factored=True),
        adapter.dims,
        static_meta,
        text_emb,
    )
    af = ActionFilter(n_slots=4, move_cap=6, no_refreeze=True, cancel_cap=2)
    all_idx = np.arange(4, dtype=np.int64)

    for _ in range(30):
        obs = env.observe_into(o_into)
        ready_idx = all_idx[obs["ready"]]
        acts_np = np.zeros(4, dtype=np.int64)
        if ready_idx.size > 0:
            filtered_mask = af.apply(obs["features"][ready_idx], obs["action_mask"][ready_idx], ready_idx)
            batch = adapter.encode_batch(obs["features"][ready_idx], obs["cards"][ready_idx])
            mask_t = torch.from_numpy(filtered_mask)
            with torch.no_grad():
                actions, logp, values = policy.act(batch, mask_t, deterministic=False)
            assert torch.isfinite(logp).all()
            assert torch.isfinite(values).all()
            acts_np[ready_idx] = actions.numpy()
        _, _, info = env.step(acts_np)
        assert not info["rejected"].any()
        accepted_idx = ready_idx[~info["rejected"][ready_idx]]
        if accepted_idx.size > 0:
            af.record(accepted_idx, acts_np[accepted_idx])


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_37_2_rust_native_library_spec_and_thread_invariance():
    entries_by_turn, hero_str = _collect_sample_37_2_entries()
    # Attach explicit non-zero buffs on turn 1 entries to confirm extras=True applies cleanly.
    first_round = min(entries_by_turn)
    for e in entries_by_turn[first_round]:
        e["buffs"] = [["undead", 3, 1], ["spell", 2, 1]]

    hero_entries = {hero_str: {first_round: entries_by_turn[first_round]}} if hero_str else None
    spec = build_rust_library_spec(
        seats=[1, 2, 3, 4],
        entries_by_round=entries_by_turn,
        run_seed=12345,
        extras=True,
        hero_entries=hero_entries,
    )

    def _rollout(threads: int) -> list[str]:
        runner = EnvRunner(
            n_games=3,
            seed=555,
            threads=threads,
            controlled=(0,),
            preset=DEFAULT_PATCH_37_2_PRESET,
            library=spec,
        )
        env = runner.make_wave_env()
        buf = None
        for _ in range(180):
            buf = env.observe_into(buf)
            acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in buf["action_mask"]]
            _, _, info = env.step(acts)
            assert not info["rejected"].any()
        assert env.lib_errors() == 0
        lib_info = env.lib_info()
        assert set(lib_info.keys()) == {"fallbacks", "dropped_trinkets", "dropped_secrets"}
        return [env.save(i) for i in range(3)]

    saves_1 = _rollout(threads=1)
    saves_3 = _rollout(threads=3)
    assert saves_1 == saves_3, "Rust-native LibrarySpec rollouts must be thread-count invariant"
