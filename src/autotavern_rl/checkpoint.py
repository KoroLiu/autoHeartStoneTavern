"""Atomic checkpointing, rolling retention, and hard disk-quota enforcement."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import torch

_GIB = 1024.0**3
UPLOADED_MARKER = ".uploaded"


def _state_nbytes(obj: object) -> int:
    """Rough serialized size estimate: total tensor bytes inside nested dicts/lists."""
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_state_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_state_nbytes(v) for v in obj)
    return 0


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

    # --- Slim policy-only checkpoints (Stage 2A Task 12) -----------------------------------------

    def save_slim(self, step: int, model_state: dict, model_cfg: dict, meta: dict) -> Path:
        """Atomically save `{"model", "model_cfg", "meta"}` (no optimizer) as `slim_step_XXXXXXXX.pt`."""
        state = {"model": model_state, "model_cfg": dict(model_cfg), "meta": dict(meta)}
        self.check_disk_quota(estimated_bytes=_state_nbytes(model_state))
        target = self.ckpt_dir / f"slim_step_{int(step):08d}.pt"
        tmp = self.ckpt_dir / f".slim_step_{int(step):08d}.{os.getpid()}.tmp"
        try:
            torch.save(state, tmp)
            self.check_disk_quota()
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return target

    def slim_paths(self) -> list[Path]:
        return sorted(self.ckpt_dir.glob("slim_step_*.pt"))

    def _uploaded_names(self) -> set[str]:
        marker = self.ckpt_dir / UPLOADED_MARKER
        if not marker.exists():
            return set()
        return {ln.strip() for ln in marker.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def is_uploaded(self, path: Path) -> bool:
        """True only if `path`'s file name was recorded in `checkpoints/.uploaded` by `mark_uploaded`."""
        return Path(path).name in self._uploaded_names()

    def mark_uploaded(self, path: Path) -> None:
        """Record a verified upload (to be called by the Task 13 uploader after the VPS commit succeeds)."""
        name = Path(path).name
        if name in self._uploaded_names():
            return
        with open(self.ckpt_dir / UPLOADED_MARKER, "a", encoding="utf-8") as f:
            f.write(name + "\n")

    def prune_slim(self, keep: int, uploaded: Callable[[Path], bool] | None = None) -> list[Path]:
        """Delete slim checkpoints older than the newest `keep`, but ONLY those `uploaded(p)` confirms.

        Default predicate is `is_uploaded` (the `.uploaded` marker), so a slim checkpoint that was never
        marked as uploaded is never deleted.
        """
        pred = self.is_uploaded if uploaded is None else uploaded
        paths = self.slim_paths()
        n_old = max(0, len(paths) - max(0, int(keep)))
        deleted: list[Path] = []
        for old in paths[:n_old]:
            if pred(old):
                old.unlink(missing_ok=True)
                deleted.append(old)
        return deleted

    def latest_path(self) -> Path | None:
        ckpts = sorted(self.ckpt_dir.glob("ckpt_step_*.pt"))
        return ckpts[-1] if ckpts else None

    def load_latest(self, map_location: str | torch.device = "cpu") -> dict | None:
        latest = self.latest_path()
        if latest is None:
            return None
        return torch.load(latest, map_location=map_location, weights_only=False)
