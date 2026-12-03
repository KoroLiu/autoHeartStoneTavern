import pytest
import torch

from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError


def test_atomic_save_rolling_pruning_and_roundtrip(tmp_path):
    run_dir = tmp_path / "runs"
    mgr = CheckpointManager(run_dir, max_runs_gb=1.0, min_free_gb=0.001, keep_full=2)
    for step in (1, 2, 3):
        mgr.save_full(step, {"step": step, "w": torch.tensor([float(step)])})

    ckpts = sorted((run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    assert [p.name for p in ckpts] == ["ckpt_step_00000002.pt", "ckpt_step_00000003.pt"]
    assert not list((run_dir / "checkpoints").glob("*.tmp"))

    loaded = mgr.load_latest()
    assert loaded is not None
    assert loaded["step"] == 3 and loaded["w"].item() == 3.0


def test_disk_guard_blocks_over_quota_and_low_free_space(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs"
    # 1) Pre-existing bloat exceeding max_runs_gb
    mgr = CheckpointManager(run_dir, max_runs_gb=0.000001, min_free_gb=0.001, keep_full=2)
    (run_dir / "dummy.bin").write_bytes(b"0" * 8192)
    with pytest.raises(DiskGuardError):
        mgr.save_full(1, {"big": torch.zeros(1024)})
    assert not list(run_dir.rglob("*.tmp"))

    # 2) Simulated low partition free space
    mgr2 = CheckpointManager(tmp_path / "runs2", max_runs_gb=15.0, min_free_gb=20.0, keep_full=2)
    fake_usage = type("Usage", (), {"total": 100 * 1024**3, "used": 95 * 1024**3, "free": 5 * 1024**3})()
    monkeypatch.setattr("shutil.disk_usage", lambda _p: fake_usage)
    with pytest.raises(DiskGuardError):
        mgr2.save_full(1, {"step": 1})
    assert not list((tmp_path / "runs2").rglob("*.tmp"))
