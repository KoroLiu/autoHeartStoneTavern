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


# --- Stage 2A Task 12: slim policy-only checkpoints with upload-gated pruning ---------------------


def _slim_names(run_dir):
    return sorted(p.name for p in (run_dir / "checkpoints").glob("slim_step_*.pt"))


def test_slim_checkpoint_restores_architecture_without_optimizer(tmp_path, tiny_model, tiny_model_cfg):
    from dataclasses import asdict

    from autotavern_rl.eval_bench import _resolve_model_cfg_for_ckpt
    from autotavern_rl.model import ModelConfig

    mgr = CheckpointManager(tmp_path / "runs", max_runs_gb=1.0, min_free_gb=0.001)
    path = mgr.save_slim(25, tiny_model.state_dict(), asdict(tiny_model_cfg), {"iteration": 25})
    assert path.name == "slim_step_00000025.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert set(state) == {"model", "model_cfg", "meta"}
    assert state["meta"]["iteration"] == 25
    # A mismatching YAML config must be overridden by the slim checkpoint's own model_cfg
    resolved = _resolve_model_cfg_for_ckpt(ModelConfig(), state)
    assert (resolved.d_model, resolved.n_layers, resolved.factored) == (32, 1, True)
    tiny_model.load_state_dict(state["model"])
    assert not list((tmp_path / "runs").rglob("*.tmp"))
    # Slim files never interfere with full-checkpoint resume or pruning
    assert mgr.latest_path() is None


def test_prune_slim_only_deletes_uploaded_old_versions(tmp_path):
    run_dir = tmp_path / "runs"
    mgr = CheckpointManager(run_dir, max_runs_gb=1.0, min_free_gb=0.001)
    paths = [mgr.save_slim(s, {"w": torch.tensor([float(s)])}, {}, {}) for s in range(1, 7)]

    # Default: nothing marked uploaded -> nothing deleted
    assert mgr.prune_slim(keep=2) == []
    assert len(_slim_names(run_dir)) == 6

    mgr.mark_uploaded(paths[0])
    mgr.mark_uploaded(paths[1])
    mgr.mark_uploaded(paths[5])  # newest: uploaded but within keep window
    deleted = mgr.prune_slim(keep=2)
    assert [p.name for p in deleted] == ["slim_step_00000001.pt", "slim_step_00000002.pt"]
    assert _slim_names(run_dir) == [f"slim_step_{s:08d}.pt" for s in (3, 4, 5, 6)]

    # Injected predicate
    deleted2 = mgr.prune_slim(keep=2, uploaded=lambda p: p.name.endswith("00000003.pt"))
    assert [p.name for p in deleted2] == ["slim_step_00000003.pt"]
    assert _slim_names(run_dir) == [f"slim_step_{s:08d}.pt" for s in (4, 5, 6)]


def test_slim_disk_guard_blocks_over_quota(tmp_path):
    run_dir = tmp_path / "runs"
    mgr = CheckpointManager(run_dir, max_runs_gb=0.000001, min_free_gb=0.001)
    with pytest.raises(DiskGuardError):
        mgr.save_slim(1, {"big": torch.zeros(4096)}, {}, {})
    assert not list(run_dir.rglob("*.tmp")) and _slim_names(run_dir) == []


def test_run_training_saves_slim_and_never_prunes_unuploaded(tmp_path, tiny_model_cfg):
    from autotavern_rl.ppo_train import TrainConfig, run_training
    from autotavern_rl.stats import SEEDSET_SMOKE

    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=3,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=10,
        eval_every_iters=0,
        diag_sample_frac=0.0,
        slim_every_iters=1,
        keep_slim=1,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        watchdog_enabled=False,
    )
    run_dir = tmp_path / "runs" / "slim"
    run_training(tiny_model_cfg, cfg, run_dir, device_override="cpu")
    assert _slim_names(run_dir) == [f"slim_step_{s:08d}.pt" for s in (1, 2, 3)]
    meta = torch.load(run_dir / "checkpoints" / "slim_step_00000003.pt", weights_only=False)["meta"]
    assert meta["iteration"] == 3 and meta["total_decisions"] > 0


def test_overwritten_slim_loses_upload_mark_and_is_not_pruned(tmp_path):
    # Codex M2 R1 P0: resume-replay rewrites slim_step_N with new weights; the old upload mark must not apply.
    run_dir = tmp_path / "runs"
    mgr = CheckpointManager(run_dir, max_runs_gb=1.0, min_free_gb=0.001)
    p1 = mgr.save_slim(1, {"w": torch.tensor([1.0])}, {}, {})
    for s in (2, 3):
        mgr.save_slim(s, {"w": torch.tensor([float(s)])}, {}, {})
    mgr.mark_uploaded(p1)
    assert mgr.is_uploaded(p1)
    mgr.save_slim(1, {"w": torch.tensor([99.0])}, {}, {})  # replayed step, different content
    assert not mgr.is_uploaded(p1)
    assert mgr.prune_slim(keep=1) == []
    assert _slim_names(run_dir) == [f"slim_step_{s:08d}.pt" for s in (1, 2, 3)]


def test_slim_save_reserves_room_for_next_full_checkpoint(tmp_path):
    # Codex M2 R1 P1: un-uploaded slims must not consume the quota a later full checkpoint needs.
    run_dir = tmp_path / "runs"
    mgr = CheckpointManager(run_dir, max_runs_gb=0.001, min_free_gb=0.001)  # ~1 MiB cap
    mgr.save_slim(1, {"w": torch.zeros(1024)}, {}, {}, reserve_bytes=100_000)
    with pytest.raises(DiskGuardError):
        mgr.save_slim(2, {"w": torch.zeros(1024)}, {}, {}, reserve_bytes=2_000_000)
    assert not list(run_dir.rglob("*.tmp")) and _slim_names(run_dir) == ["slim_step_00000001.pt"]


def test_dir_size_bytes_tolerates_entry_vanishing_mid_scan(tmp_path, monkeypatch):
    # M3: the background uploader prunes slims while rank 0 measures runs/; one vanished file must not
    # make the quota check skip the rest of the directory.
    import autotavern_rl.checkpoint as ck

    (tmp_path / "a.bin").write_bytes(b"x" * 100)
    (tmp_path / "b.bin").write_bytes(b"x" * 50)
    real_scandir = ck.os.scandir

    class _Gone:
        name, path = "gone.bin", str(tmp_path / "gone.bin")

        def is_dir(self, follow_symlinks=False):
            return False

        def is_file(self, follow_symlinks=False):
            return True

        def stat(self, follow_symlinks=False):
            raise FileNotFoundError(self.path)

    class _Wrap:
        def __init__(self, p):
            self._it = real_scandir(p)

        def __enter__(self):
            return [_Gone(), *self._it.__enter__()]

        def __exit__(self, *a):
            return self._it.__exit__(*a)

    monkeypatch.setattr(ck.os, "scandir", _Wrap)
    assert ck.dir_size_bytes(tmp_path) == 150
