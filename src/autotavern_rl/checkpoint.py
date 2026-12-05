"""Atomic checkpointing, rolling retention, and hard disk-quota enforcement."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import torch

_GIB = 1024.0**3
UPLOADED_MARKER = ".uploaded"


def _sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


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
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue  # entry vanished mid-scan (e.g. background slim prune): count the rest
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

    def save_slim(
        self,
        step: int,
        model_state: dict,
        model_cfg: dict,
        meta: dict,
        reserve_bytes: int = 0,
    ) -> Path:
        """Atomically save `{"model", "model_cfg", "meta"}` (no optimizer) as `slim_step_XXXXXXXX.pt`.

        `reserve_bytes` is extra headroom the quota check must leave free (e.g. the next full checkpoint),
        so accumulating slim files can never starve a later full save. Re-saving the same step replaces the
        file; its upload mark is content-hash bound, so the new content counts as NOT uploaded.
        """
        state = {"model": model_state, "model_cfg": dict(model_cfg), "meta": dict(meta)}
        reserve = max(0, int(reserve_bytes))
        self.check_disk_quota(estimated_bytes=_state_nbytes(model_state) + reserve)
        target = self.ckpt_dir / f"slim_step_{int(step):08d}.pt"
        tmp = self.ckpt_dir / f".slim_step_{int(step):08d}.{os.getpid()}.tmp"
        try:
            torch.save(state, tmp)
            self.check_disk_quota(estimated_bytes=reserve)
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return target

    def slim_paths(self) -> list[Path]:
        return sorted(self.ckpt_dir.glob("slim_step_*.pt"))

    def _uploaded_records(self) -> dict[str, str]:
        """`{file name: sha256}` from `checkpoints/.uploaded` (tab-separated; later lines win)."""
        marker = self.ckpt_dir / UPLOADED_MARKER
        out: dict[str, str] = {}
        if not marker.exists():
            return out
        for ln in marker.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split("\t")
            if len(parts) == 2 and parts[0] and parts[1]:
                out[parts[0]] = parts[1]
        return out

    def is_uploaded(self, path: Path) -> bool:
        """True only if `path` was marked uploaded AND its current content still has the recorded sha256."""
        p = Path(path)
        rec = self._uploaded_records().get(p.name)
        if rec is None or not p.exists():
            return False
        return _sha256_file(p) == rec

    def mark_uploaded(self, path: Path, sha256: str | None = None) -> None:
        """Record a verified upload (Task 13 uploader calls this after the VPS commit succeeds).

        The mark is bound to the content hash (`sha256`, or computed from the file), so a later overwrite
        of the same file name is not treated as uploaded.
        """
        p = Path(path)
        digest = sha256 if sha256 is not None else _sha256_file(p)
        with open(self.ckpt_dir / UPLOADED_MARKER, "a", encoding="utf-8") as f:
            f.write(f"{p.name}\t{digest}\n")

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
