"""Tests for rollout safety fuses (all-zero mask, consecutive rejected, wave step cap) and lab_guard policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from autotavern_rl import lab_guard
from autotavern_rl.episode_buffer import collect_complete_episodes
from tests.test_ppo_toy_env import _IdentityAdapter, _ToyMaskedPolicy


class _FakeWaveEnv:
    """Controllable 2-slot wave environment for deterministic fuse testing."""

    def __init__(self, mode: str) -> None:
        self.mode = mode  # "zero_mask" | "rejected" | "stall"
        self.n_slots = 2
        self.tick = 0

    def observe(self) -> dict[str, np.ndarray]:
        feats = np.zeros((2, 8), dtype=np.float32)
        cards = np.zeros((2, 1), dtype=np.int32)
        masks = np.zeros((2, 245), dtype=bool)
        masks[:, :4] = True
        ready = np.array([True, True], dtype=bool)
        if self.mode == "zero_mask" and self.tick >= 1:
            masks[1, :] = False  # slot 1 hits impossible all-zero mask on tick 1
        return {"features": feats, "cards": cards, "action_mask": masks, "ready": ready}

    def step(self, actions: np.ndarray):
        self.tick += 1
        rewards = np.zeros(2, dtype=np.float32)
        dones = np.zeros(2, dtype=bool)
        placements = np.zeros(2, dtype=np.int64)
        rejected = np.zeros(2, dtype=bool)

        # Slot 0 always finishes cleanly on tick 2 with placement 2
        if self.tick == 2:
            dones[0] = True
            placements[0] = 2
            rewards[0] = 0.7

        if self.mode == "rejected":
            rejected[1] = True

        return rewards, dones, {"placement": placements, "rejected": rejected}


class _FakeRunner:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._waves = 0

    def state_dict(self) -> dict[str, int]:
        return {"wave_counter": self._waves}

    def make_wave_env(self):
        self._waves += 1
        return _FakeWaveEnv(self.mode)


def test_rollout_fuse_truncates_all_zero_action_mask():
    model = _ToyMaskedPolicy()
    adapter = _IdentityAdapter()
    batch = collect_complete_episodes(
        runner=_FakeRunner("zero_mask"),
        model=model,
        adapter=adapter,
        target_decisions=1,
        device=torch.device("cpu"),
        max_wave_steps=50,
        max_consecutive_rejected=5,
    )
    assert batch is not None
    assert batch.stats["completed_games"] == 2.0
    assert batch.stats["wave_fuse_triggered"] == 1.0
    assert batch.stats["truncated_game_rate"] == 0.5
    assert bool((~batch.has_placement).any())


def test_rollout_fuse_truncates_consecutive_rejected_actions():
    model = _ToyMaskedPolicy()
    adapter = _IdentityAdapter()
    batch = collect_complete_episodes(
        runner=_FakeRunner("rejected"),
        model=model,
        adapter=adapter,
        target_decisions=1,
        device=torch.device("cpu"),
        max_wave_steps=100,
        max_consecutive_rejected=5,
    )
    assert batch is not None
    assert batch.stats["completed_games"] == 2.0
    assert batch.stats["wave_fuse_triggered"] == 1.0
    assert batch.stats["rejected_actions"] == 5.0
    assert batch.stats["truncated_game_rate"] == 0.5


def test_rollout_fuse_truncates_wave_exceeding_max_steps():
    model = _ToyMaskedPolicy()
    adapter = _IdentityAdapter()
    batch = collect_complete_episodes(
        runner=_FakeRunner("stall"),
        model=model,
        adapter=adapter,
        target_decisions=1,
        device=torch.device("cpu"),
        max_wave_steps=6,
        max_consecutive_rejected=10,
    )
    assert batch is not None
    assert batch.stats["completed_games"] == 2.0
    assert batch.stats["wave_fuse_triggered"] == 1.0
    assert batch.stats["truncated_game_rate"] == 0.5


def test_lab_guard_prefers_high_gpu_indices_and_no_auto_yield_by_default(tmp_path, monkeypatch):
    # On an 8-GPU node, default selection picks [6, 7] to avoid default-GPU-0 collisions
    all_idle = [lab_guard.GpuStatus(index=i, used_mib=18, pids=set()) for i in range(8)]
    assert lab_guard.select_idle_gpus(all_idle, count=2, max_vram_mib=1024) == [6, 7]
    assert lab_guard.select_idle_gpus(all_idle, count=2, max_vram_mib=1024, prefer_high_index=False) == [0, 1]

    # With default configs/lab_guard.yaml (yield_on_collision: false), foreign collision warns without killing workers
    run_dir = tmp_path / "runs" / "no_yield"
    signaled: list[int] = []
    monkeypatch.setattr(lab_guard, "_safe_report_status", lambda *a, **kw: None)
    monkeypatch.setattr(lab_guard, "_signal_process_tree", lambda proc, sig: signaled.append(sig) or True)
    monkeypatch.setattr(lab_guard.time, "sleep", lambda _s: None)
    monkeypatch.setattr(lab_guard, "_descendant_pids", lambda root: {root, 2001})

    # First query selects idle GPUs [6, 7]; second query during poll shows a foreign PID 9999 on GPU 6
    queries = iter(
        [
            all_idle,
            [
                lab_guard.GpuStatus(index=i, used_mib=18 if i != 6 else 5000, pids={9999} if i == 6 else set())
                for i in range(8)
            ],
        ]
    )
    monkeypatch.setattr(lab_guard, "query_gpus", lambda: next(queries))

    class _FakeProc:
        pid = 2000
        returncode = 0

        def __init__(self):
            self.calls = 0

        def poll(self):
            self.calls += 1
            return None if self.calls <= 2 else 0

    monkeypatch.setattr(lab_guard.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    rc = lab_guard.launch_guarded_stage(
        n_gpus=2,
        model_cfg="configs/model_small.yaml",
        train_cfg="configs/ppo_rung1_baseline.yaml",
        run_dir=run_dir,
        guard_cfg_path=Path("configs/lab_guard.yaml"),
    )
    assert rc == 0
    assert signaled == [], "Default yield_on_collision=false must NOT signal/abort training on foreign collision"

    # Verify setup_node01.sh redirects TAVERNGYM_GUARD_DIR
    setup_txt = Path("scripts/setup_node01.sh").read_text(encoding="utf-8")
    assert "TAVERNGYM_GUARD_DIR" in setup_txt
