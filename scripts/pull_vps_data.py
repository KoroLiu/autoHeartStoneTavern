#!/usr/bin/env python3
"""Pull granular metrics.jsonl and eval.json from your private AutoTavern VPS receiver.

Configuration (via environment variables or gitignored `.env.vps.local` in repo root):
    AUTOTAVERN_VPS_BASE_URL=http://<your-vps-host>:8787
    AUTOTAVERN_VPS_VIEW_KEY=<your-view-token>

Examples:
    python scripts/pull_vps_data.py --list
    python scripts/pull_vps_data.py --run paper18m_stage1
    python scripts/pull_vps_data.py --all --out-dir results
"""

from __future__ import annotations

import argparse
import json
import os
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pull metrics.jsonl and eval.json from private AutoTavern VPS")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--view-key", default=None)
    ap.add_argument("--env-file", default=None, help="Optional path to .env.vps.local")
    ap.add_argument("--list", action="store_true", help="List available runs on VPS")
    ap.add_argument("--run", action="append", default=[], help="Specific run name(s) to pull")
    ap.add_argument("--all", action="store_true", help="Pull all runs that have metrics.jsonl or eval.json")
    ap.add_argument("--out-dir", default="results", help="Local output directory (default: results)")
    ap.add_argument("--use-proxy", action="store_true", help="Use OS proxy instead of direct connection")
    args = ap.parse_args(argv)

    base_url, view_key = _resolve_config(args)
    no_proxy = not args.use_proxy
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

    out_dir = Path(args.out_dir)
    for name in targets:
        saved = pull_run(base_url, view_key, name, out_dir, no_proxy=no_proxy)
        if saved:
            paths = ", ".join(f"{k}={v}" for k, v in saved.items())
            print(f"[pull_vps_data] {name}: {paths}")
        else:
            print(f"[pull_vps_data] {name}: no metrics.jsonl or eval.json found on VPS", file=sys.stderr)


if __name__ == "__main__":
    main()
