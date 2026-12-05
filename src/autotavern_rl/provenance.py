"""Run and evaluation provenance manifest with effective card text-embedding audit."""

from __future__ import annotations

import dataclasses
import hashlib
import ipaddress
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
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import numpy as np
import taverngym

from autotavern_rl.model import EntityTransformerPolicy

_SAFE_KEYS = frozenset({"hostname_hash", "sim_source_hash", "sim_catalog_sha256", "sha256"})
_SENSITIVE_KEY_RE = re.compile(
    r"(?:token|secret|password|passwd|api_?key|authorization|auth|credential|cookie|private_?key|bearer|hostname|signature|(?:^|[_-])sig(?:$|[_-]))",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(?:\b(?:Bearer|Basic)\s+\S+|\bgh[pousr]_[A-Za-z0-9_]+|\bgithub_pat_[A-Za-z0-9_]+|\bsk-[A-Za-z0-9_-]{8,}|://[^/\s@]+@)",
    re.IGNORECASE,
)
_LOCAL_PATH_RE = re.compile(
    r"(?:\bfile:/+[^\s\"']*|"
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']*|"
    r"\\\\[^\\\s]+\\[^\s\"']*|"
    r"(?:^|[\s=:\"'(\[])~/[^\s\"']*|"
    r"(?:^|[\s=:\"'(\[])/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]*)*)",
    re.IGNORECASE,
)
_URL_QUERY_PARAM_RE = re.compile(r"([?&#])([^=&#\s]+)=([^&#\s]*)")
_IPV4_CANDIDATE_RE = re.compile(r"(?<![0-9.])\d{1,3}(?:\.\d{1,3}){3}(?![0-9.])")
_IPV6_CANDIDATE_RE = re.compile(r"\[([0-9A-Fa-f:]+)\]|(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![0-9A-Fa-f:])")


def _is_sensitive_key(key: str) -> bool:
    decoded = unquote(key)
    return decoded not in _SAFE_KEYS and bool(_SENSITIVE_KEY_RE.search(decoded))


def _redact_ips(val: str) -> str:
    def _repl_v4(match: re.Match[str]) -> str:
        tok = match.group(0)
        try:
            ipaddress.IPv4Address(tok)
            return "<REDACTED_IP>"
        except ValueError:
            return tok

    def _repl_v6(match: re.Match[str]) -> str:
        raw = match.group(1) if match.group(1) is not None else match.group(0)
        if ":" not in raw:
            return match.group(0)
        try:
            ipaddress.IPv6Address(raw)
            return "[<REDACTED_IP>]" if match.group(1) is not None else "<REDACTED_IP>"
        except ValueError:
            return match.group(0)

    val = _IPV4_CANDIDATE_RE.sub(_repl_v4, val)
    return _IPV6_CANDIDATE_RE.sub(_repl_v6, val)


def _redact_hostname(val: str, raw_hostname: str) -> str:
    if not raw_hostname:
        return val
    escaped = re.escape(raw_hostname)
    if len(raw_hostname) >= 3:
        return re.sub(escaped, "<REDACTED_HOST>", val, flags=re.IGNORECASE)
    return re.sub(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", "<REDACTED_HOST>", val, flags=re.IGNORECASE)


def _sanitize_param_blob(blob: str) -> tuple[str, bool]:
    """Sanitize a URL query or fragment string, decoding percent-encoded keys before matching."""
    if "=" not in blob:
        return blob, False
    pairs = parse_qsl(blob, keep_blank_values=True)
    if not pairs:
        return blob, False
    changed = False
    clean_pairs: list[tuple[str, str]] = []
    for k, v in pairs:
        if _is_sensitive_key(k):
            clean_pairs.append((k, "REDACTED"))
            changed = True
        else:
            clean_pairs.append((k, v))
    return (urlencode(clean_pairs) if changed else blob), changed


def _sanitize_url_query(val: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        sep, k = match.group(1), match.group(2)
        if _is_sensitive_key(k):
            return f"{sep}{unquote(k)}=REDACTED"
        return match.group(0)

    if "://" in val:
        try:
            parts = urlsplit(val)
            if parts.scheme.lower() == "file":
                return "<REDACTED_PATH>"
            if parts.username is not None or parts.password is not None:
                return "[REDACTED]"
            new_q, q_changed = _sanitize_param_blob(parts.query)
            new_f, f_changed = _sanitize_param_blob(parts.fragment)
            if q_changed or f_changed:
                val = urlunsplit((parts.scheme, parts.netloc, parts.path, new_q, new_f))
        except ValueError:
            pass
    return _URL_QUERY_PARAM_RE.sub(_repl, val)


def _sanitize_string(val: str, *, raw_hostname: str = "") -> str:
    if _SECRET_VALUE_RE.search(val):
        return "[REDACTED]"
    if val.startswith("/") or _LOCAL_PATH_RE.search(val):
        return "<REDACTED_PATH>"
    cleaned = _sanitize_url_query(val)
    cleaned = _redact_ips(cleaned)
    return _redact_hostname(cleaned, raw_hostname)


def _sanitize_key(key: Any, *, raw_hostname: str = "") -> str:
    if isinstance(key, Path):
        return "<REDACTED_PATH>" if key.is_absolute() else _sanitize_string(str(key), raw_hostname=raw_hostname)
    return _sanitize_string(str(key), raw_hostname=raw_hostname)


def _sanitize_value(obj: Any, *, key: str | None = None, raw_hostname: str = "") -> Any:
    """Recursively redact secret values, raw hostnames, and absolute local paths before writing a manifest.

    Sensitive keys retain their key name with value replaced by `"[REDACTED]"`; colliding
    sanitized mapping keys are disambiguated (`<key>#2`, ...) so entries are never overwritten.
    """
    if key is not None and _is_sensitive_key(key):
        return "[REDACTED]"
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, Path):
        return "<REDACTED_PATH>" if obj.is_absolute() else _sanitize_string(str(obj), raw_hostname=raw_hostname)
    if isinstance(obj, str):
        return _sanitize_string(obj, raw_hostname=raw_hostname)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for raw_k, v in obj.items():
            raw_k_str = str(raw_k)
            base_k = _sanitize_key(raw_k, raw_hostname=raw_hostname)
            clean_k = base_k
            suffix = 2
            while clean_k in out:
                clean_k = f"{base_k}#{suffix}"
                suffix += 1
            out[clean_k] = _sanitize_value(v, key=raw_k_str, raw_hostname=raw_hostname)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v, raw_hostname=raw_hostname) for v in obj]
    return _sanitize_string(str(obj), raw_hostname=raw_hostname)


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


def _default_repo_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    return None


def _git_info(repo_dir: Path | None = None) -> tuple[str, bool | None]:
    cwd = repo_dir if repo_dir is not None else _default_repo_dir()
    if cwd is None:
        return "unknown", None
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
