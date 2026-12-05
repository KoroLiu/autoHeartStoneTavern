"""Run and evaluation provenance manifest with effective card text-embedding audit."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import taverngym

from autotavern_rl.model import EntityTransformerPolicy


def text_emb_report(model: EntityTransformerPolicy) -> dict[str, Any]:
    """Inspect the active `card_enc.text_emb` buffer on a model (not an external file)."""
    raw = model.module if hasattr(model, "module") else model
    buf = raw.card_enc.text_emb.detach().cpu().numpy()
    arr = np.ascontiguousarray(buf, dtype="<f4")
    rows = int(arr.shape[0])
    nonzero_rows = int(np.count_nonzero(np.any(arr != 0.0, axis=1))) if rows > 0 else 0
    coverage = float(nonzero_rows / rows) if rows > 0 else 0.0
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    return {
        "rows": rows,
        "nonzero_rows": nonzero_rows,
        "coverage": coverage,
        "sha256": digest,
        "effective": "real" if nonzero_rows > 0 else "zero",
    }


def _default_repo_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    return Path.cwd()


def _git_info(repo_dir: Path | None = None) -> tuple[str, bool | None]:
    cwd = repo_dir or _default_repo_dir()
    commit = "unknown"
    dirty: bool | None = None
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            dirty = bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return commit, dirty


def _sim_version() -> str:
    if hasattr(taverngym, "game_version"):
        return str(taverngym.game_version())
    return "unknown"


def _sim_source_hash() -> str | None:
    if hasattr(taverngym, "source_hash"):
        h = taverngym.source_hash()
        if h:
            return str(h)
    if hasattr(taverngym, "build_info"):
        info = taverngym.build_info()
        if isinstance(info, dict) and info.get("source_hash"):
            return str(info["source_hash"])
    return None


def _sim_catalog_sha256() -> str | None:
    if hasattr(taverngym, "catalog_json"):
        raw = taverngym.catalog_json()
        return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()
    return None


def _to_plain_dict(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Expected mapping, dataclass, or None; got {type(obj).__name__}")


def _hostname_hash() -> str:
    return hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:12]


def build_manifest(
    *,
    kind: str,
    model_cfg: Any,
    train_cfg: Any | None,
    model: EntityTransformerPolicy | None,
    seedset: int | None,
    n_gpus: int | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable provenance manifest without leaking raw hostnames or local paths."""
    git_commit, git_dirty = _git_info()
    manifest: dict[str, Any] = {
        "kind": str(kind),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "sim_version": _sim_version(),
        "sim_source_hash": _sim_source_hash(),
        "sim_catalog_sha256": _sim_catalog_sha256(),
        "model_cfg": _to_plain_dict(model_cfg),
        "train_cfg": _to_plain_dict(train_cfg),
        "text_emb": text_emb_report(model) if model is not None else None,
        "seedset": int(seedset) if seedset is not None else None,
        "n_gpus": int(n_gpus) if n_gpus is not None else None,
        "hostname_hash": _hostname_hash(),
    }
    if extra is not None:
        manifest["extra"] = dict(extra)
    return manifest


def write_manifest(path: Path | str, manifest: Mapping[str, Any]) -> None:
    """Atomically write a provenance manifest JSON file via temp-file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    payload = json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
