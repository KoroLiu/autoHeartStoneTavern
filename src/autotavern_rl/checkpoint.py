"""Atomic checkpointing, rolling retention, and hard disk-quota enforcement."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch

_GIB = 1024.0**3


class DiskGuardError(RuntimeError):
    """Raised when saving a checkpoint would breach the runs/ cap or partition free-space floor."""


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    stack = [path]
    while stack:
        curr = stack.pop()
        try:
            with os.scandir(curr) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


class CheckpointManager:
    """Manages atomic full checkpoints with rolling pruning and strict lab disk safety."""

    def __init__(
        self,
        run_dir: str | Path,
        max_runs_gb: float = 15.0,
        min_free_gb: float = 20.0,
        keep_full: int = 2,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.max_runs_gb = float(max_runs_gb)
        self.min_free_gb = float(min_free_gb)
        self.keep_full = max(1, int(keep_full))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def check_disk_quota(self, estimated_bytes: int = 0) -> tuple[float, float]:
        """Validate runs/ size and partition free space; return (runs_gb, free_gb)."""
        usage = shutil.disk_usage(self.run_dir)
        free_gb = (usage.free - estimated_bytes) / _GIB
        runs_gb = (dir_size_bytes(self.run_dir) + estimated_bytes) / _GIB
        if free_gb < self.min_free_gb:
            raise DiskGuardError(
                f"Partition free space ({free_gb:.2f} GiB) below safety floor ({self.min_free_gb:.2f} GiB)"
            )
        if runs_gb > self.max_runs_gb:
            raise DiskGuardError(
                f"Run directory size ({runs_gb:.4f} GiB) exceeds cap ({self.max_runs_gb:.4f} GiB)"
            )
        return runs_gb, free_gb

    def _prune_old_full(self) -> None:
        ckpts = sorted(self.ckpt_dir.glob("ckpt_step_*.pt"))
        excess = len(ckpts) - self.keep_full
        for old in ckpts[: max(0, excess)]:
            old.unlink(missing_ok=True)

    def save_full(self, step: int, state: dict) -> Path:
        """Atomically save a full training checkpoint and prune older ones."""
        self.check_disk_quota()
        target = self.ckpt_dir / f"ckpt_step_{int(step):08d}.pt"
        tmp = self.ckpt_dir / f".ckpt_step_{int(step):08d}.{os.getpid()}.tmp"
        try:
            torch.save(state, tmp)
            # Re-verify quota including the newly written tmp file before publishing
            self.check_disk_quota()
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        self._prune_old_full()
        return target

    def latest_path(self) -> Path | None:
        ckpts = sorted(self.ckpt_dir.glob("ckpt_step_*.pt"))
        return ckpts[-1] if ckpts else None

    def load_latest(self, map_location: str | torch.device = "cpu") -> dict | None:
        latest = self.latest_path()
        if latest is None:
            return None
        return torch.load(latest, map_location=map_location, weights_only=False)
