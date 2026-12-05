"""TDD tests for Stage 2B Task 6: PFSP OpponentPool."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from autotavern_rl.arena import HELD_OUT_SHA256
from autotavern_rl.opponent_pool import OpponentPool, OpponentSeatMixer


def _make_fake_ckpt(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_pool_blocks_held_out_by_name_and_sha256(tmp_path: Path):
    held_file = _make_fake_ckpt(tmp_path / "L-575.pt", b"held-out-secret-weights-v1")
    held_sha = hashlib.sha256(held_file.read_bytes()).hexdigest()
    disguised = _make_fake_ckpt(tmp_path / "disguised.pt", b"held-out-secret-weights-v1")
    ok_file = _make_fake_ckpt(tmp_path / "ok_snap.pt", b"legitimate-training-snap")

    pool = OpponentPool(blocked_sha256=[held_sha])

    # Blocked by explicit HELD_OUT name
    with pytest.raises(ValueError, match="held-out"):
        pool.register("L-575", ok_file, step=0)

    # Blocked by HELD_OUT filename stem even if aliased
    with pytest.raises(ValueError, match="held-out"):
        pool.register("alias_name", held_file, step=0)

    # Blocked by sha256 even when renamed to disguised.pt (Review Focus 3)
    with pytest.raises(ValueError, match="sha256|blocked"):
        pool.register("disguised", disguised, step=0)

    # Legitimate snapshot succeeds
    sha = pool.register("init", ok_file, step=0, protected=True)
    assert len(sha) == 64
    assert pool.active_names() == ["init"]


def test_pfsp_weights_tilt_toward_harder_opponents(tmp_path: Path):
    f_a = _make_fake_ckpt(tmp_path / "ver_a.pt", b"weights-version-A")
    f_b = _make_fake_ckpt(tmp_path / "ver_b.pt", b"weights-version-B")
    f_c = _make_fake_ckpt(tmp_path / "ver_c.pt", b"weights-version-C")

    pool = OpponentPool(prior_tables=4.0, prior_win_rate=0.5, max_copies_per_table=1)
    pool.register("ver_a", f_a, step=10)
    pool.register("ver_b", f_b, step=20)
    pool.register("ver_c", f_c, step=30)

    # Learner crushes ver_a (win rate ~ 0.9) and struggles vs ver_b (win rate ~ 0.1)
    for _ in range(40):
        # learner finishes 1st/2nd, ver_a finishes 7th/8th -> learner beats ver_a (1.0)
        pool.record_table([1, 2], {"ver_a": [7, 8], "ver_c": [3, 4]})
    for _ in range(40):
        # learner finishes 7th/8th, ver_b finishes 1st/2nd -> learner loses to ver_b (0.0)
        pool.record_table([7, 8], {"ver_b": [1, 2]})

    wr = pool.win_rates()
    assert wr["ver_a"] > 0.85
    assert wr["ver_b"] < 0.15

    rng = np.random.default_rng(42)
    counts = {"ver_a": 0, "ver_b": 0, "ver_c": 0}
    for _ in range(3000):
        chosen = pool.sample_seats(1, rng)[0]
        counts[chosen] += 1

    # Harder opponent ver_b must be sampled much more frequently than easy opponent ver_a
    assert counts["ver_b"] > counts["ver_a"] * 2.5
    # Easy opponent ver_a must still retain non-zero exposure from the 25% uniform component
    assert counts["ver_a"] > 100


def test_pool_eviction_respects_cap_and_protects_anchor_and_recent(tmp_path: Path):
    pool = OpponentPool(max_active=12)
    init_f = _make_fake_ckpt(tmp_path / "init.pt", b"anchor-init-0")
    pool.register("init", init_f, step=0, protected=True)

    for i in range(1, 15):
        fp = _make_fake_ckpt(tmp_path / f"snap_{i:02d}.pt", f"snap-payload-{i}".encode())
        pool.register(f"snap_{i:02d}", fp, step=i * 50, protected=False)
        # Make snap_03 a strong nemesis (learner loses every table against it)
        if i == 3:
            for _ in range(30):
                pool.record_table([7, 8], {"snap_03": [1, 2]})

    active = set(pool.active_names())
    assert len(active) == 12
    assert "init" in active
    # Latest 3 versions protected
    assert {"snap_12", "snap_13", "snap_14"} <= active
    # Strong nemesis protected
    assert "snap_03" in active


def test_pool_state_dict_round_trip(tmp_path: Path):
    pool = OpponentPool(max_active=12, window_tables=64, blocked_sha256=["deadbeef" * 8])
    f1 = _make_fake_ckpt(tmp_path / "s1.pt", b"s1-bytes")
    f2 = _make_fake_ckpt(tmp_path / "s2.pt", b"s2-bytes")
    pool.register("init", f1, step=0, protected=True)
    pool.register("step_50", f2, step=50)
    pool.record_table([1, 4], {"init": [2, 6], "step_50": [3, 3]})
    pool.record_table([2, 2], {"init": [2, 5]})

    state = pool.state_dict()
    restored = OpponentPool()
    restored.load_state_dict(state)

    assert restored.active_names() == pool.active_names()
    assert restored.win_rates() == pytest.approx(pool.win_rates())
    assert restored.exposure_counts() == pool.exposure_counts()
    assert restored.state_dict() == state


def test_default_pool_includes_authoritative_held_out_sha256_and_load_state_dict_preserves_blocks(tmp_path: Path):
    pool = OpponentPool()
    assert HELD_OUT_SHA256 <= pool.blocked_sha256

    f1 = _make_fake_ckpt(tmp_path / "good.pt", b"good-snap-bytes")
    f2 = _make_fake_ckpt(tmp_path / "later_blocked.pt", b"later-blocked-bytes")
    sha2 = hashlib.sha256(f2.read_bytes()).hexdigest()

    pool.register("init", f1, step=0, protected=True)
    pool.register("snap2", f2, step=10)
    saved_state = pool.state_dict()

    # Restoring into a pool that now blocks sha2 MUST preserve the current blocklist and reject snap2
    strict_pool = OpponentPool(blocked_sha256=[sha2])
    with pytest.raises(ValueError, match="blocked|held-out"):
        strict_pool.load_state_dict(saved_state)


def test_seat_mixer_get_model_verifies_file_sha256_on_load(tmp_path: Path, tiny_model, tiny_model_cfg):
    import torch
    from dataclasses import asdict

    snap_path = tmp_path / "snap_a.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, snap_path)
    pool = OpponentPool()
    sha = pool.register("init", snap_path, step=0, protected=True)

    # Tamper with file content on disk after registration
    snap_path.write_bytes(snap_path.read_bytes() + b"tampered")
    mixer = OpponentSeatMixer(pool=pool, n_learners=2, n_snapshots=4, n_bots=2, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="integrity|mismatch"):
        mixer.get_model(sha, snap_path)
