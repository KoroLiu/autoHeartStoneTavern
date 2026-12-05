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
import contextlib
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


def versioned_name(name: str, sha256: str) -> str:
    """`slim_step_00000075.pt` + sha -> `slim_step_00000075.<sha[:12]>.pt` (used when a different checkpoint
    already owns the plain name on the VPS; checkpoints there are immutable)."""
    stem, dot, suffix = name.rpartition(".")
    return f"{stem}.{sha256[:12]}.{suffix}" if dot and stem else f"{name}.{sha256[:12]}"


class _ProtocolError(RuntimeError):
    """The server answered 200 but not with the expected protocol fields (proxy page, old receiver, ...)."""


def _upload_once(
    opener: urllib.request.OpenerDirector,
    base: str,
    tok: str,
    path: Path,
    run: str,
    category: str,
    remote_name: str,
    size: int,
    sha: str,
    chunk: int,
    timeout_s: float,
) -> str:
    """One upload attempt under `remote_name`. Returns "ok", "immutable" (ckpt name taken by other bytes)
    or "fail". Every 200 response is checked field by field; anything unexpected counts as failure."""
    params = {"run": run, "category": category, "name": remote_name, "total": size, "sha256": sha}
    code, st = _request(opener, "GET", f"{base}/upload_status?{urllib.parse.urlencode(params)}", tok, None, timeout_s)
    if code == 409 and st.get("error") == "immutable":
        return "immutable"
    if code != 200:
        print(f"[artifact_sync] {remote_name}: upload_status HTTP {code}", flush=True)
        return "fail"
    committed, offset = st.get("committed"), st.get("offset")
    if not isinstance(committed, bool) or not isinstance(offset, int) or not (0 <= offset <= size):
        raise _ProtocolError(f"bad upload_status response {st!r}")
    if committed:
        if st.get("sha256") != sha or st.get("size") != size:
            raise _ProtocolError(f"upload_status claims committed with {st!r}")
        return "ok"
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
            if code == 409 and resp.get("error") == "immutable":
                return "immutable"
            if code == 409 and resyncs < _MAX_RESYNCS and isinstance(resp.get("offset"), int):
                resyncs += 1
                offset = int(resp["offset"])
                continue
            if code != 200:
                print(f"[artifact_sync] {remote_name}: upload_chunk @{offset} HTTP {code}", flush=True)
                return "fail"
            if resp.get("offset") != offset + len(data):
                raise _ProtocolError(f"upload_chunk acknowledged {resp!r}, expected offset {offset + len(data)}")
            offset += len(data)
    commit_q = {"run": run, "category": category, "name": remote_name, "sha256": sha}
    code, resp = _request(opener, "POST", f"{base}/upload_commit?{urllib.parse.urlencode(commit_q)}", tok, b"", timeout_s)
    if code == 409 and resp.get("error") == "immutable":
        return "immutable"
    if code != 200:
        print(f"[artifact_sync] {remote_name}: upload_commit HTTP {code}", flush=True)
        return "fail"
    if resp.get("committed") is not True or resp.get("sha256") != sha or resp.get("size") != size:
        raise _ProtocolError(f"upload_commit acknowledged {resp!r}")
    return "ok"


def upload_file_digest(
    path: Path,
    run: str,
    category: str,
    *,
    base_url: str | None = None,
    token: str | None = None,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    timeout_s: float = 120.0,
    size: int | None = None,
    remote_name: str | None = None,
) -> str | None:
    """Upload `path` and return the sha256 the VPS verified on commit, or None on any failure.

    Only the first `size` bytes are hashed and sent (default: the size seen at start), so an append-only
    file (metrics.jsonl, resources.jsonl) that grows during or between attempts still commits a consistent
    copy, and a retry with the same `size` resumes the same partial upload. A success requires the server
    to echo the expected offsets and the committed sha256/size; any other reply keeps the local file.
    If a *different* checkpoint already owns the name on the VPS (ckpt is immutable there, e.g. a step
    replayed after resume), this copy is stored under `versioned_name()` instead of overwriting it.
    """
    path = Path(path)
    base_name = path.name if remote_name is None else str(remote_name)
    if not _valid_run(run) or category not in CATEGORIES or not _valid_name(base_name):
        print(f"[artifact_sync] refusing upload: bad run/category/name ({run!r}, {category!r}, {base_name!r})", flush=True)
        return None
    base, tok = resolve_endpoint(base_url, token)
    if not base:
        return None
    chunk = max(1, min(int(chunk_bytes), _MAX_CHUNK_BYTES))
    try:
        cur = path.stat().st_size
        n = cur if size is None else int(size)
        if not (0 <= n <= cur):
            raise OSError(f"{path} is smaller ({cur}) than the requested prefix ({n})")
        sha = _prefix_sha256(path, n)
        opener = _opener()
        name = base_name
        outcome = _upload_once(opener, base, tok, path, run, category, name, n, sha, chunk, timeout_s)
        if outcome == "immutable":
            name = versioned_name(base_name, sha)
            print(f"[artifact_sync] {path.name}: VPS holds different bytes under this name; uploading as {name}", flush=True)
            outcome = _upload_once(opener, base, tok, path, run, category, name, n, sha, chunk, timeout_s)
        return sha if outcome == "ok" else None
    except Exception as exc:  # network drop, timeout, protocol mismatch, file vanished: never raise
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
    remote_name: str | None = None,
) -> bool:
    """Best-effort resumable upload; True only once the VPS has committed a sha256-verified copy.
    `remote_name` stores the file under another (allowlisted) name, e.g. `<eval>__r1_T1_sample.json`."""
    return (
        upload_file_digest(
            path, run, category, base_url=base_url, token=token, chunk_bytes=chunk_bytes, remote_name=remote_name
        )
        is not None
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
        self.cancelled = threading.Event()
        # Held around every local mutation a job makes (mark_uploaded / prune_slim) and by close(): once
        # close() returns, no job can still mark or delete local checkpoints.
        self.mutation_lock = threading.Lock()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def submit(self, key: str, fn: Callable[[], Any]) -> bool:
        if self.cancelled.is_set():
            return False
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
                if self.cancelled.is_set():
                    continue  # closed: drop queued work instead of touching local files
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
        """Cancel queued jobs; a running job stops before its next local mark/prune (see `should_stop`)."""
        with self.mutation_lock:
            self.cancelled.set()
        self._q.put(None)


def sync_slim_checkpoints(
    ckpt_mgr: Any,
    run: str,
    keep: int,
    should_stop: Callable[[], bool] = lambda: False,
    mutation_lock: Any = None,
    **kwargs: Any,
) -> list[Path]:
    """Upload every slim checkpoint not yet marked uploaded, mark verified ones, then prune old uploaded ones.

    Retrying all unmarked slims (not just the newest) means a transient VPS outage heals at the next save.
    Returns the newly uploaded paths.
    """
    done: list[Path] = []
    lock = mutation_lock if mutation_lock is not None else contextlib.nullcontext()
    for p in ckpt_mgr.slim_paths():
        if should_stop():
            return done
        try:
            if ckpt_mgr.is_uploaded(p):
                continue
        except OSError:
            continue
        digest = upload_file_digest(p, run, "ckpt", **kwargs)
        if digest is None:
            continue
        with lock:
            if should_stop():
                return done
            ckpt_mgr.mark_uploaded(p, digest)
        done.append(p)
        print(f"[artifact_sync] uploaded {p.name} ({digest[:12]})", flush=True)
    with lock:
        if not should_stop():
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
        key_pending = f"pending:{p}"
        pending = cache.get(key_pending)
        if pending is not None and pending[0] <= sig[0]:
            # A previous attempt was cut off: finish that exact prefix first (resumes its VPS .part), so a
            # growing log on a flaky link still gets a committed copy instead of restarting from zero.
            if upload_file_digest(p, run, cat, size=pending[0], **kwargs) is None:
                out[f"{cat}/{p.name}"] = False
                continue
        cache.pop(key_pending, None)
        ok = upload_file_digest(p, run, cat, size=sig[0], **kwargs) is not None
        out[f"{cat}/{p.name}"] = ok
        if ok:
            cache[str(p)] = sig
        else:
            cache[key_pending] = (sig[0], 0)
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
