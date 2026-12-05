#!/usr/bin/env python3
"""Pull granular metrics.jsonl, eval.json and chunk-uploaded artifacts from your private AutoTavern VPS receiver.

Configuration (via environment variables or gitignored `.env.vps.local` in repo root):
    AUTOTAVERN_VPS_BASE_URL=http://<your-vps-host>:8787
    AUTOTAVERN_VPS_VIEW_KEY=<your-view-token>

Examples:
    python scripts/pull_vps_data.py --list
    python scripts/pull_vps_data.py --run paper18m_stage1
    python scripts/pull_vps_data.py --all --out-dir results
    # Stage 2A artifacts (incremental by sha256) into <LOCAL_DATA_ROOT>/runs/<run>/<category>/<name>:
    python scripts/pull_vps_data.py --run paper18m_stage1 --what metrics,evals,diagnose,resources,ckpt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def _load_local_env(env_file: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_file.exists():
        return out
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _resolve_config(args: argparse.Namespace) -> tuple[str, str]:
    repo_root = Path(__file__).resolve().parents[1]
    local_env = _load_local_env(Path(args.env_file) if args.env_file else (repo_root / ".env.vps.local"))
    base_url = (
        args.base_url
        or os.environ.get("AUTOTAVERN_VPS_BASE_URL", "")
        or local_env.get("AUTOTAVERN_VPS_BASE_URL", "")
    ).strip().rstrip("/")
    view_key = (
        args.view_key
        or os.environ.get("AUTOTAVERN_VPS_VIEW_KEY", "")
        or local_env.get("AUTOTAVERN_VPS_VIEW_KEY", "")
    ).strip()
    if not base_url:
        raise SystemExit(
            "ERROR: Set AUTOTAVERN_VPS_BASE_URL (or create gitignored .env.vps.local in repo root)."
        )
    return base_url, view_key


def _make_opener(no_proxy: bool = True) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({})) if no_proxy else urllib.request.build_opener()


def _fetch_bytes(opener: urllib.request.OpenerDirector, url: str, timeout_s: float = 15.0) -> bytes | None:
    try:
        with opener.open(url, timeout=timeout_s) as resp:
            if 200 <= int(resp.status) < 300:
                return resp.read()
            return None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def list_vps_runs(base_url: str, view_key: str, no_proxy: bool = True) -> list[dict[str, Any]]:
    qs = f"?key={urllib.parse.quote(view_key, safe='')}" if view_key else ""
    opener = _make_opener(no_proxy=no_proxy)
    raw = _fetch_bytes(opener, f"{base_url}/api/runs{qs}")
    if raw is None:
        return []
    return list(json.loads(raw.decode("utf-8")).get("runs") or [])


def pull_run(
    base_url: str,
    view_key: str,
    run_name: str,
    out_dir: Path,
    no_proxy: bool = True,
) -> dict[str, Path]:
    qs = f"?key={urllib.parse.quote(view_key, safe='')}" if view_key else ""
    opener = _make_opener(no_proxy=no_proxy)
    target_dir = out_dir / run_name
    saved: dict[str, Path] = {}

    m_bytes = _fetch_bytes(opener, f"{base_url}/runs/{urllib.parse.quote(run_name, safe='')}.metrics.jsonl{qs}")
    if m_bytes is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        m_path = target_dir / "metrics.jsonl"
        m_path.write_bytes(m_bytes)
        saved["metrics_jsonl"] = m_path

    e_bytes = _fetch_bytes(opener, f"{base_url}/runs/{urllib.parse.quote(run_name, safe='')}.eval.json{qs}")
    if e_bytes is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        e_path = target_dir / "eval.json"
        e_path.write_bytes(e_bytes)
        saved["eval_json"] = e_path

    return saved


WHAT_CATEGORIES = ("metrics", "evals", "diagnose", "resources", "ckpt", "manifest")
_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _safe_component(s: str) -> bool:
    return isinstance(s, str) and bool(_SAFE_RE.match(s)) and not s.startswith(".")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def list_vps_files(
    base_url: str, view_key: str, run: str | None = None, no_proxy: bool = True
) -> list[dict[str, Any]] | None:
    """Committed artifacts on the VPS, or None if the listing could not be read (old receiver, auth, network)."""
    params = {}
    if run:
        params["run"] = run
    if view_key:
        params["key"] = view_key
    qs = f"?{urllib.parse.urlencode(params)}" if params else ""
    try:
        raw = _fetch_bytes(_make_opener(no_proxy=no_proxy), f"{base_url}/api/files{qs}")
        if raw is None:
            return None
        files = json.loads(raw.decode("utf-8")).get("files")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, AttributeError) as exc:
        print(f"[pull_vps_data] cannot read /api/files: {exc}", file=sys.stderr)
        return None
    return list(files) if isinstance(files, list) else None


def _download_verified(
    opener: urllib.request.OpenerDirector, url: str, dest: Path, sha256: str | None, timeout_s: float = 120.0
) -> bool:
    """Stream `url` to `dest` via a temp file; keep it only if its sha256 matches (when given)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.download"
    h = hashlib.sha256()
    try:
        with opener.open(url, timeout=timeout_s) as resp, open(tmp, "wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                h.update(buf)
                out.write(buf)
        if sha256 is not None and h.hexdigest() != sha256:
            print(f"[pull_vps_data] sha256 mismatch for {dest.name}; discarded", file=sys.stderr)
            return False
        os.replace(tmp, dest)
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[pull_vps_data] download failed for {dest.name}: {exc}", file=sys.stderr)
        return False
    finally:
        tmp.unlink(missing_ok=True)


def pull_artifacts(
    base_url: str,
    view_key: str,
    run_name: str,
    what: list[str],
    out_dir: Path,
    no_proxy: bool = True,
) -> dict[str, int]:
    """Incrementally mirror `<run>/<category>/<name>` for the chosen categories; skip files whose local
    sha256 already matches the VPS. Legacy dashboard-push metrics.jsonl / eval.json are used as a fallback
    when the run has no chunk-uploaded file in that category."""
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}
    if not _safe_component(run_name):
        print(f"[pull_vps_data] invalid run name: {run_name!r}", file=sys.stderr)
        stats["failed"] += 1
        return stats
    opener = _make_opener(no_proxy=no_proxy)
    key_qs = f"?key={urllib.parse.quote(view_key, safe='')}" if view_key else ""
    listing = list_vps_files(base_url, view_key, run_name, no_proxy)
    if listing is None:
        # Unknown VPS state: count as failure and leave local copies alone (no legacy fallback overwrite).
        print(f"[pull_vps_data] {run_name}: file listing unavailable (is the M3 receiver deployed?)", file=sys.stderr)
        stats["failed"] += 1
        return stats
    files = [f for f in listing if isinstance(f, dict) and f.get("run") == run_name]
    q_run = urllib.parse.quote(run_name, safe="")
    for cat in what:
        entries = [f for f in files if f.get("category") == cat]
        for f in entries:
            name = str(f.get("name", ""))
            if not _safe_component(name):
                stats["failed"] += 1
                continue
            dest = out_dir / run_name / cat / name
            sha = str(f.get("sha256", ""))
            if dest.exists() and _sha256_file(dest) == sha:
                stats["skipped"] += 1
                continue
            url = f"{base_url}/files/{q_run}/{cat}/{urllib.parse.quote(name, safe='')}{key_qs}"
            ok = _download_verified(opener, url, dest, sha)
            stats["downloaded" if ok else "failed"] += 1
        legacy = {"metrics": (".metrics.jsonl", "metrics.jsonl"), "evals": (".eval.json", "eval.json")}.get(cat)
        if legacy and not entries:
            raw = _fetch_bytes(opener, f"{base_url}/runs/{q_run}{legacy[0]}{key_qs}")
            if raw is None:
                continue
            dest = out_dir / run_name / cat / legacy[1]
            if dest.exists() and dest.read_bytes() == raw:
                stats["skipped"] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.parent / f".{dest.name}.{os.getpid()}.download"
            tmp.write_bytes(raw)
            os.replace(tmp, dest)
            stats["downloaded"] += 1
    return stats


def _parse_what(raw: str) -> list[str]:
    what = [w.strip() for w in raw.split(",") if w.strip()]
    bad = [w for w in what if w not in WHAT_CATEGORIES]
    if bad or not what:
        raise SystemExit(f"ERROR: --what must be a comma list of {','.join(WHAT_CATEGORIES)} (got {raw!r})")
    return what


def main(argv: list[str] | None = None) -> dict[str, int] | None:
    ap = argparse.ArgumentParser(description="Pull metrics.jsonl and eval.json from private AutoTavern VPS")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--view-key", default=None)
    ap.add_argument("--env-file", default=None, help="Optional path to .env.vps.local")
    ap.add_argument("--list", action="store_true", help="List available runs on VPS")
    ap.add_argument("--run", action="append", default=[], help="Specific run name(s) to pull")
    ap.add_argument("--all", action="store_true", help="Pull all runs that have metrics.jsonl or eval.json")
    ap.add_argument(
        "--what",
        default=None,
        help="Comma list of artifact categories to mirror incrementally (metrics,evals,diagnose,resources,ckpt,manifest) "
        "into <out-dir>/<run>/<category>/; default out-dir is $AUTOTAVERN_LOCAL_DATA_ROOT/runs",
    )
    ap.add_argument("--out-dir", default=None, help="Local output directory (default: results; with --what see above)")
    ap.add_argument("--use-proxy", action="store_true", help="Use OS proxy instead of direct connection")
    args = ap.parse_args(argv)

    what = _parse_what(args.what) if args.what is not None else None
    base_url, view_key = _resolve_config(args)
    no_proxy = not args.use_proxy

    if what is not None:
        if args.out_dir:
            out_root = Path(args.out_dir)
        else:
            data_root = os.environ.get("AUTOTAVERN_LOCAL_DATA_ROOT", "").strip()
            if not data_root:
                raise SystemExit("ERROR: with --what, pass --out-dir or set AUTOTAVERN_LOCAL_DATA_ROOT")
            out_root = Path(data_root) / "runs"
        targets = list(args.run)
        total = {"downloaded": 0, "skipped": 0, "failed": 0}
        if args.all:
            all_files = list_vps_files(base_url, view_key, None, no_proxy)
            if all_files is None:
                # Cannot see the artifact store: count it, and still pull what the run list shows.
                print("[pull_vps_data] --all: file listing unavailable; runs known only from it are missed", file=sys.stderr)
                total["failed"] += 1
            names = {str(f.get("run")) for f in (all_files or []) if isinstance(f, dict)}
            names |= {str(r.get("run_name")) for r in list_vps_runs(base_url, view_key, no_proxy=no_proxy)}
            targets = sorted(n for n in names if _safe_component(n))
        if not targets and not total["failed"]:
            raise SystemExit("ERROR: with --what, pass --run NAME (repeatable) or --all")
        for name in targets:
            st = pull_artifacts(base_url, view_key, name, what, out_root, no_proxy=no_proxy)
            for k in total:
                total[k] += st[k]
            print(f"[pull_vps_data] {name}: {st}")
        if total["failed"]:
            print(f"[pull_vps_data] {total['failed']} file(s) failed sha256/download checks", file=sys.stderr)
        return total

    runs = list_vps_runs(base_url, view_key, no_proxy=no_proxy)

    if args.list or (not args.run and not args.all):
        if not runs:
            print("No runs found on VPS.")
            return
        for r in runs:
            flags = []
            if r.get("has_metrics_jsonl"):
                flags.append("metrics.jsonl")
            if r.get("has_eval_json"):
                flags.append("eval.json")
            flag_str = ",".join(flags) if flags else "html-only"
            print(
                f"{r['run_name']:24s} | {str(r.get('status') or '-'):14s} | "
                f"iter={int(r.get('iteration') or 0):4d} | [{flag_str}] | {r.get('updated_at_cn', '-')}"
            )
        return

    targets = list(args.run)
    if args.all:
        targets = [r["run_name"] for r in runs if r.get("has_metrics_jsonl") or r.get("has_eval_json")]

    out_dir = Path(args.out_dir or "results")
    for name in targets:
        saved = pull_run(base_url, view_key, name, out_dir, no_proxy=no_proxy)
        if saved:
            paths = ", ".join(f"{k}={v}" for k, v in saved.items())
            print(f"[pull_vps_data] {name}: {paths}")
        else:
            print(f"[pull_vps_data] {name}: no metrics.jsonl or eval.json found on VPS", file=sys.stderr)
    return None


if __name__ == "__main__":
    main()
