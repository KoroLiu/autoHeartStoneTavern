"""Chunked, resumable, sha256-verified artifact upload to the private VPS receiver (Stage 2A Task 13).

Protocol (served by `scripts/dashboard_receiver.py`, all upload calls carry `X-Auth-Token`):
  GET  /upload_status?run&category&name&total&sha256  -> {"committed": bool, "offset": int}
  POST /upload_chunk?run&category&name&offset&total&sha256&chunk_sha256  (body = chunk, <= 8 MiB)
  POST /upload_commit?run&category&name&sha256   -> server re-hashes the assembled file, then renames
Files land at `<data-dir>/files/<run>/<category>/<name>` on the VPS.

Endpoint and token come from the environment (`AUTOTAVERN_DASHBOARD_PUSH_URL` minus its `/upload` path,
`AUTOTAVERN_DASHBOARD_TOKEN`), falling back to the gitignored `.env.vps.local` in the repo root (or the
file named by `AUTOTAVERN_SYNC_ENV_FILE`). Every public function is best-effort: failures return
False/None and print a warning; nothing here raises into the training loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

CATEGORIES = frozenset({"metrics", "evals", "diagnose", "resources", "ckpt", "manifest"})
DEFAULT_CHUNK_BYTES = 8 << 20
_MAX_CHUNK_BYTES = 8 << 20
_RUN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MAX_RESYNCS = 3
_READ_BUF = 8 << 20


def _valid_run(run: str) -> bool:
    return isinstance(run, str) and bool(_RUN_RE.match(run)) and not run.startswith(".")


def _valid_name(name: str) -> bool:
    return isinstance(name, str) and bool(_NAME_RE.match(name)) and not name.startswith(".")


def _load_env_file() -> dict[str, str]:
    override = os.environ.get("AUTOTAVERN_SYNC_ENV_FILE", "").strip()
    path = Path(override) if override else Path(__file__).resolve().parents[2] / ".env.vps.local"
    out: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _base_from_push_url(push_url: str) -> str:
    parsed = urllib.parse.urlparse(push_url.strip())
    path = parsed.path.rstrip("/")
    if path.endswith("/upload"):
        path = path[: -len("/upload")]
    return urllib.parse.urlunparse(parsed._replace(path=path, params="", query="", fragment="")).rstrip("/")


def resolve_endpoint(base_url: str | None = None, token: str | None = None) -> tuple[str, str]:
    """Return `(base_url, token)`; base_url is "" when nothing is configured."""
    env_file: dict[str, str] | None = None

    def _get(key: str) -> str:
        nonlocal env_file
        val = os.environ.get(key, "").strip()
        if val:
            return val
        if env_file is None:
            env_file = _load_env_file()
        return env_file.get(key, "").strip()

    if base_url:
        base = base_url.strip().rstrip("/")
    else:
        push = _get("AUTOTAVERN_DASHBOARD_PUSH_URL")
        base = _base_from_push_url(push) if push else _get("AUTOTAVERN_VPS_BASE_URL").rstrip("/")
    tok = token if token is not None else _get("AUTOTAVERN_DASHBOARD_TOKEN")
    return base, tok


def is_configured() -> bool:
    return bool(resolve_endpoint()[0])


def _opener() -> urllib.request.OpenerDirector:
    no_proxy = os.environ.get("AUTOTAVERN_DASHBOARD_NO_PROXY", "1").strip().lower() not in ("0", "false", "no")
    return urllib.request.build_opener(urllib.request.ProxyHandler({})) if no_proxy else urllib.request.build_opener()


def _request(
    opener: urllib.request.OpenerDirector,
    method: str,
    url: str,
    token: str,
    body: bytes | None = None,
    timeout_s: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    headers = {"X-Auth-Token": token, "Content-Type": "application/octet-stream"}
    req = urllib.request.Request(url, data=body if method == "POST" else None, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            code, raw = int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        code, raw = int(exc.code), exc.read() or b""
    try:
        data = json.loads(raw.decode("utf-8")) if raw else {}
    except (ValueError, UnicodeDecodeError):
        data = {}
    return code, data if isinstance(data, dict) else {}


def _send_chunk(
    opener: urllib.request.OpenerDirector,
    base: str,
    token: str,
    params: dict[str, Any],
    offset: int,
    data: bytes,
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    q = dict(params, offset=offset, chunk_sha256=hashlib.sha256(data).hexdigest())
    return _request(opener, "POST", f"{base}/upload_chunk?{urllib.parse.urlencode(q)}", token, data, timeout_s)


def _prefix_sha256(path: Path, size: int) -> str:
    h = hashlib.sha256()
    left = size
    with open(path, "rb") as f:
        while left > 0:
            buf = f.read(min(_READ_BUF, left))
            if not buf:
                raise OSError(f"{path} shrank while hashing")
            h.update(buf)
            left -= len(buf)
    return h.hexdigest()


def upload_file_digest(
    path: Path,
    run: str,
    category: str,
    *,
    base_url: str | None = None,
    token: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    timeout_s: float = 120.0,
) -> str | None:
    """Upload `path` and return the sha256 the VPS verified on commit, or None on any failure.

    The file's size is snapshotted first and only that prefix is hashed and sent, so an append-only file
    (metrics.jsonl, resources.jsonl) that grows during the upload still commits a consistent copy.
    """
    path = Path(path)
    if not _valid_run(run) or category not in CATEGORIES or not _valid_name(path.name):
        print(f"[artifact_sync] refusing upload: bad run/category/name ({run!r}, {category!r}, {path.name!r})", flush=True)
        return None
    base, tok = resolve_endpoint(base_url, token)
    if not base:
        return None
    chunk = max(1, min(int(chunk_bytes), _MAX_CHUNK_BYTES))
    try:
        size = path.stat().st_size
        sha = _prefix_sha256(path, size)
        params = {"run": run, "category": category, "name": path.name, "total": size, "sha256": sha}
        opener = _opener()
        code, st = _request(opener, "GET", f"{base}/upload_status?{urllib.parse.urlencode(params)}", tok, None, timeout_s)
        if code != 200:
            print(f"[artifact_sync] {path.name}: upload_status HTTP {code}", flush=True)
            return None
        if st.get("committed"):
            return sha
        offset = int(st.get("offset", 0))
        resyncs = 0
        first = True  # an empty file still needs one (empty) chunk to create its .part
        with open(path, "rb") as f:
            while offset < size or (size == 0 and first):
                first = False
                want = min(chunk, size - offset)
                f.seek(offset)
                data = f.read(want)
                if len(data) != want:
                    raise OSError(f"{path} shrank during upload")
                code, resp = _send_chunk(opener, base, tok, params, offset, data, timeout_s)
                if code == 409 and resyncs < _MAX_RESYNCS:
                    resyncs += 1
                    offset = int(resp.get("offset", 0))
                    continue
                if code != 200:
                    print(f"[artifact_sync] {path.name}: upload_chunk @{offset} HTTP {code}", flush=True)
                    return None
                offset = int(resp.get("offset", offset + len(data)))
        commit_q = {"run": run, "category": category, "name": path.name, "sha256": sha}
        code, _ = _request(opener, "POST", f"{base}/upload_commit?{urllib.parse.urlencode(commit_q)}", tok, b"", timeout_s)
        if code != 200:
            print(f"[artifact_sync] {path.name}: upload_commit HTTP {code}", flush=True)
            return None
        return sha
    except Exception as exc:  # network drop, timeout, file vanished: never raise into the caller
        print(f"[artifact_sync] {path.name}: upload failed (will retry later): {type(exc).__name__}: {exc}", flush=True)
        return None


def upload_file(
    path: Path,
    run: str,
    category: str,
    *,
    base_url: str | None = None,
    token: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> bool:
    """Best-effort resumable upload; True only once the VPS has committed a sha256-verified copy."""
    return (
        upload_file_digest(path, run, category, base_url=base_url, token=token, chunk_bytes=chunk_bytes) is not None
    )


def upload_dir(dir: Path, run: str, category: str, **kwargs: Any) -> dict[str, bool]:
    """Upload every regular, allowlisted-name file directly inside `dir` (not recursive)."""
    d = Path(dir)
    if not d.is_dir():
        return {}
    return {
        p.name: upload_file(p, run, category, **kwargs)
        for p in sorted(d.iterdir())
        if p.is_file() and _valid_name(p.name)
    }


# --- Training-side helpers (rank 0 only) ----------------------------------------------------------


class BackgroundSync:
    """Single daemon worker that runs upload jobs off the training loop.

    `submit(key, fn)` drops a job whose key is already queued (not yet started), so a slow uplink cannot
    pile up duplicate work; a job already running does not block a new submit with the same key.
    """

    def __init__(self, name: str = "artifact-sync") -> None:
        self._q: queue.Queue[tuple[str, Callable[[], Any]] | None] = queue.Queue()
        self._queued: set[str] = set()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def submit(self, key: str, fn: Callable[[], Any]) -> bool:
        with self._lock:
            if key in self._queued:
                return False
            self._queued.add(key)
        self._q.put((key, fn))
        return True

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                key, fn = item
                with self._lock:
                    self._queued.discard(key)
                try:
                    fn()
                except Exception as exc:
                    print(f"[artifact_sync] background job {key!r} failed (non-fatal): {exc}", flush=True)
            finally:
                self._q.task_done()

    def drain(self, timeout_s: float) -> bool:
        """Wait until every submitted job has finished, up to `timeout_s`; True if the queue is empty."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self._q.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True

    def close(self) -> None:
        self._q.put(None)


def sync_slim_checkpoints(ckpt_mgr: Any, run: str, keep: int, **kwargs: Any) -> list[Path]:
    """Upload every slim checkpoint not yet marked uploaded, mark verified ones, then prune old uploaded ones.

    Retrying all unmarked slims (not just the newest) means a transient VPS outage heals at the next save.
    Returns the newly uploaded paths.
    """
    done: list[Path] = []
    for p in ckpt_mgr.slim_paths():
        try:
            if ckpt_mgr.is_uploaded(p):
                continue
        except OSError:
            continue
        digest = upload_file_digest(p, run, "ckpt", **kwargs)
        if digest is None:
            continue
        ckpt_mgr.mark_uploaded(p, digest)
        done.append(p)
        print(f"[artifact_sync] uploaded {p.name} ({digest[:12]})", flush=True)
    ckpt_mgr.prune_slim(keep)
    return done


def sync_run_files(run_dir: Path, run: str, cache: dict[str, tuple[int, int]], **kwargs: Any) -> dict[str, bool]:
    """Incrementally upload metrics.jsonl, resources.jsonl, run manifests and diagnose/* for one run.

    `cache` maps path -> (size, mtime_ns) of the last successful upload, so unchanged files cost one stat.
    """
    run_dir = Path(run_dir)
    jobs: list[tuple[Path, str]] = [
        (run_dir / "metrics.jsonl", "metrics"),
        (run_dir / "resources.jsonl", "resources"),
    ]
    jobs += [(p, "manifest") for p in sorted(run_dir.glob("run_manifest*.json"))]
    diag = run_dir / "diagnose"
    if diag.is_dir():
        jobs += [(p, "diagnose") for p in sorted(diag.iterdir()) if p.is_file()]
    out: dict[str, bool] = {}
    for p, cat in jobs:
        try:
            st = p.stat()
        except OSError:
            continue
        sig = (int(st.st_size), int(st.st_mtime_ns))
        if cache.get(str(p)) == sig:
            continue
        ok = upload_file(p, run, cat, **kwargs)
        out[f"{cat}/{p.name}"] = ok
        if ok:
            cache[str(p)] = sig
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upload files to the private VPS receiver (chunked, resumable, sha256)")
    ap.add_argument("--run", required=True, help="Run name on the VPS, e.g. the run directory name")
    ap.add_argument("--category", required=True, choices=sorted(CATEGORIES))
    ap.add_argument("--chunk-mib", type=int, default=DEFAULT_CHUNK_BYTES >> 20)
    ap.add_argument("paths", nargs="+", help="Files (or directories: their top-level files) to upload")
    args = ap.parse_args(argv)

    base, _ = resolve_endpoint()
    if not base:
        print("ERROR: set AUTOTAVERN_DASHBOARD_PUSH_URL and AUTOTAVERN_DASHBOARD_TOKEN", file=sys.stderr)
        return 2
    files: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        files += sorted(q for q in p.iterdir() if q.is_file()) if p.is_dir() else [p]
    failed = 0
    for p in files:
        digest = upload_file_digest(p, args.run, args.category, chunk_bytes=args.chunk_mib << 20) if p.is_file() else None
        if digest is None:
            failed += 1
            print(f"FAIL  {args.run}/{args.category}/{p.name}", flush=True)
        else:
            print(f"OK    {args.run}/{args.category}/{p.name}  sha256={digest}", flush=True)
    print(f"[artifact_sync] {len(files) - failed}/{len(files)} uploaded", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
