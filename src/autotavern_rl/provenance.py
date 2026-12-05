"""Run and evaluation provenance manifest with effective card text-embedding audit."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import socket
import subprocess
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import taverngym

from autotavern_rl.model import EntityTransformerPolicy

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|_)(?:token|secret|password|passwd|api_?key|auth|credential|cookie|private_?key|hostname)(?:$|_)",
    re.IGNORECASE,
)
_LOCAL_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|(?<![A-Za-z0-9_])/(?:home|Users)/[^/\s]+|\\\\[^\\]+\\)",
)


def _sanitize_value(obj: Any, *, key: str | None = None, raw_hostname: str = "") -> Any:
    """Recursively redact secrets, raw hostnames, and absolute local paths before writing a manifest."""
    if key is not None and key != "hostname_hash" and _SENSITIVE_KEY_RE.search(key):
        return "[REDACTED]"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, Path):
        return "<REDACTED_PATH>" if obj.is_absolute() else str(obj)
    if isinstance(obj, str):
        if _LOCAL_PATH_RE.search(obj):
            return "<REDACTED_PATH>"
        if raw_hostname and len(raw_hostname) >= 3 and raw_hostname in obj:
            return obj.replace(raw_hostname, "<REDACTED_HOST>")
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        return {
            str(k): _sanitize_value(v, key=str(k), raw_hostname=raw_hostname)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v, raw_hostname=raw_hostname) for v in obj]
    return str(obj)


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
    """Build a JSON-serializable provenance manifest without leaking raw hostnames, secrets, or local paths."""
    git_commit, git_dirty = _git_info()
    raw_hostname = socket.gethostname()
    manifest: dict[str, Any] = {
        "kind": str(kind),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "sim_version": _sim_version(),
        "sim_source_hash": _sim_source_hash(),
        "sim_catalog_sha256": _sim_catalog_sha256(),
        "model_cfg": _sanitize_value(_to_plain_dict(model_cfg), raw_hostname=raw_hostname),
        "train_cfg": _sanitize_value(_to_plain_dict(train_cfg), raw_hostname=raw_hostname),
        "text_emb": text_emb_report(model) if model is not None else None,
        "seedset": int(seedset) if seedset is not None else None,
        "n_gpus": int(n_gpus) if n_gpus is not None else None,
        "hostname_hash": hashlib.sha256(raw_hostname.encode("utf-8")).hexdigest()[:12],
    }
    if extra is not None:
        manifest["extra"] = _sanitize_value(dict(extra), raw_hostname=raw_hostname)
    return manifest


def write_manifest(path: Path | str, manifest: Mapping[str, Any]) -> None:
    """Atomically write a provenance manifest JSON file via a unique temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
