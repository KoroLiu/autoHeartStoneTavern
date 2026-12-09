#!/usr/bin/env python3
"""Zero-dependency HTTP receiver + Dead-Man's Switch heartbeat monitor for AutoTavern RL on a private VPS.

Usage (on your VPS, e.g. 2C2G cloud server):
    export AUTOTAVERN_DASHBOARD_TOKEN="pick-a-long-random-secret"
    export AUTOTAVERN_VIEW_TOKEN="optional-view-secret"
    export AUTOTAVERN_DASHBOARD_PUBLIC_URL="http://<your-vps-host>:8787"
    # WeChat push (WxPusher primary and/or ServerChan compatible):
    export WXPUSHER_APP_TOKEN="AT_..."
    export WXPUSHER_UID="UID_..."
    # export SERVERCHAN_SENDKEY="SCT..."
    python3 scripts/dashboard_receiver.py --host 0.0.0.0 --port 8787 --data-dir ./dashboards
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import hmac
import html
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
_MAX_METRICS_UNCOMPRESSED_BYTES = 32 * 1024 * 1024  # 32 MiB safety cap against zip bombs

# --- Chunked artifact upload (Stage 2A Task 13) ---------------------------------------------------
# Files live at <data-dir>/files/<run>/<category>/<name>. Hidden siblings hold upload state:
#   .<name>.part       bytes received so far (append-only, contiguous)
#   .<name>.part.json  {"sha256", "total"} the .part belongs to (a different version restarts at 0)
#   .<name>.meta.json  {"sha256", "size", "mtime"} of the committed file
FILE_CATEGORIES = frozenset({"metrics", "evals", "diagnose", "resources", "ckpt", "manifest"})
_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_FILE_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB per artifact
DEFAULT_MIN_FREE_BYTES = 5 * 1024 * 1024 * 1024  # stop accepting uploads below 5 GiB free
_COPY_BUF = 1 << 20


def safe_file_target(data_dir: Path, run: str, category: str, name: str) -> Path | None:
    """Return the storage path for an artifact, or None if any component is not allowlisted.

    Run and file names must match `[A-Za-z0-9._-]` and may not start with "." (rejects "..", hidden
    state files and traversal); the category must be one of FILE_CATEGORIES.
    """
    if not isinstance(run, str) or not _RUN_NAME_RE.match(run) or run.startswith("."):
        return None
    if category not in FILE_CATEGORIES:
        return None
    if not isinstance(name, str) or not _FILE_NAME_RE.match(name) or name.startswith("."):
        return None
    return data_dir / "files" / run / category / name


IMMUTABLE_CATEGORIES = frozenset({"ckpt"})  # a committed checkpoint is never replaced by different bytes


def _committed_sha(target: Path, meta_path: Path) -> str | None:
    """sha256 of the committed file, only if its metadata exists AND the on-disk size still matches."""
    meta = _read_json(meta_path) or {}
    sha = meta.get("sha256")
    try:
        if isinstance(sha, str) and target.is_file() and target.stat().st_size == int(meta.get("size", -1)):
            return sha
    except (OSError, TypeError, ValueError):
        return None
    return None


def _verified_committed_sha(target: Path, meta_path: Path) -> str | None:
    """Like `_committed_sha` but also re-hashes the bytes: used wherever a reply would vouch for the VPS
    copy (status "committed", idempotent commit), so even same-size corruption is never confirmed."""
    sha = _committed_sha(target, meta_path)
    if sha is None:
        return None
    try:
        if _sha256_path(target) == sha:
            return sha
    except OSError:
        pass
    # Bytes no longer match: un-commit it (metadata gone -> listed nowhere, re-uploadable, not immutable).
    print(f"[dashboard_receiver] committed file failed sha256 re-check, un-committing: {target}", flush=True)
    meta_path.unlink(missing_ok=True)
    return None


def _state_paths(target: Path) -> tuple[Path, Path, Path]:
    d, n = target.parent, target.name
    return d / f".{n}.part", d / f".{n}.part.json", d / f".{n}.meta.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(_COPY_BUF)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def list_artifact_files(data_dir: Path, run: str | None = None) -> list[dict[str, Any]]:
    """Committed artifacts as `{run, category, name, size, sha256, mtime}` (hidden state files skipped)."""
    root = data_dir / "files"
    if not root.is_dir():
        return []
    if run is not None:
        run_dirs = [root / run] if (_RUN_NAME_RE.match(run) and not run.startswith(".")) else []
    else:
        run_dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    out: list[dict[str, Any]] = []
    for rd in run_dirs:
        for cat in sorted(FILE_CATEGORIES):
            cd = rd / cat
            if not cd.is_dir():
                continue
            for f in sorted(cd.iterdir()):
                if f.name.startswith(".") or not f.is_file():
                    continue
                meta = _read_json(_state_paths(f)[2]) or {}
                sha = meta.get("sha256")
                if not isinstance(sha, str) or int(meta.get("size", -1)) != f.stat().st_size:
                    continue  # not a committed artifact (or tampered on disk): never advertise it
                out.append(
                    {
                        "run": rd.name,
                        "category": cat,
                        "name": f.name,
                        "size": int(meta["size"]),
                        "sha256": sha,
                        "mtime": float(meta.get("mtime", f.stat().st_mtime)),
                    }
                )
    return out


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


_BEIJING_TZ = timezone(timedelta(hours=8))
_GPU_COLORS: tuple[str, ...] = (
    "#38bdf8",
    "#4ade80",
    "#facc15",
    "#f472b6",
    "#a78bfa",
    "#fb923c",
    "#22d3ee",
    "#f87171",
)
_STATUS_GPU_RE = re.compile(r"GPU\s*\[([0-9,\s]+)\]", re.IGNORECASE)
_EVAL_STEP_RE = re.compile(r"step[_-]?(\d+)", re.IGNORECASE)
_MAX_EVAL_JSON_BYTES = 2 * 1024 * 1024
_L600_REF_T3 = 3.682
_L600_REF_T4 = 6.395
_L600_REF_R3 = 2.68

_WORKER_STATES = frozenset({"waiting_gpu", "running", "yielded", "completed", "failed", "stopped"})
_WORKER_ACTIVE_STATES = frozenset({"running", "waiting_gpu", "yielded"})
_WORKER_TERMINAL_STATES = frozenset({"completed", "failed", "stopped"})
_WORKER_KINDS = frozenset({"eval", "train", "task"})
_WORKER_STALE_S = 600.0
_MAX_WORKER_FILES = 128
_WORKER_TERMINAL_RETENTION_S = 7 * 86400.0
_EVAL_RUNNING_STALE_S = 3600.0

_EVAL_PROGRESS_CSS = """
  .eval-section { margin-bottom:16px; background:#121824; border:1px solid #243044; border-radius:12px; padding:14px; }
  .eval-sec-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .eval-sec-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .eval-sec-title h2 { font-size:15px; margin:0; color:#f8fafc; }
  .eval-badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:#143828; color:#4ade80; }
  .eval-open-link { font-size:12px; font-weight:600; padding:4px 10px; border-radius:7px; background:#1b283d; border:1px solid #2e4363; color:#7dd3fc; text-decoration:none; }
  .eval-open-link:hover { border-color:#38bdf8; color:#e0f2fe; }
  .eval-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-bottom:12px; }
  .eval-kpi { background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:10px 12px; }
  .eval-kpi .lbl { font-size:11px; color:#94a3b8; font-weight:600; letter-spacing:0.2px; }
  .eval-kpi .val { font-size:19px; font-weight:700; margin-top:3px; color:#f8fafc; }
  .eval-kpi .sub { font-size:11px; color:#94a3b8; margin-top:2px; }
  .eval-kpi .val.pos { color:#4ade80; }
  .eval-kpi .val.neg { color:#f87171; }
  .eval-charts-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:12px; margin-bottom:12px; }
  .eval-section .card { background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }
  .eval-section .card-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }
  .eval-section .card h3 { font-size:13px; margin:0; color:#cbd5e1; }
  .eval-section .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; }
  .eval-section .leg i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }
  .eval-section svg.chart { width:100%; height:auto; display:block; }
  .eval-section .empty { padding:24px 12px; text-align:center; color:#64748b; font-size:13px; }
  .eval-table-wrap { overflow-x:auto; background:#161d2b; border:1px solid #242c3c; border-radius:10px; }
  .eval-table { width:100%; border-collapse:collapse; font-size:12px; color:#cbd5e1; white-space:nowrap; }
  .eval-table th, .eval-table td { padding:7px 10px; text-align:right; border-bottom:1px solid #222a3a; }
  .eval-table th:first-child, .eval-table td:first-child { text-align:left; font-weight:600; color:#f8fafc; }
  .eval-table th:last-child, .eval-table td:last-child { text-align:center; }
  .eval-table thead th { background:#121824; color:#94a3b8; font-size:11px; text-transform:uppercase; font-weight:700; }
  .eval-table tbody tr:last-child td { border-bottom:none; }
  .eval-table tbody tr.is-latest { background:#1a2538; }
  .eval-table tbody tr:hover { background:#1c2638; }
  .eval-pos { color:#4ade80; font-weight:600; }
  .eval-neg { color:#f87171; font-weight:600; }
  .eval-st { display:inline-block; padding:1px 7px; border-radius:999px; font-size:10px; font-weight:700; }
  .eval-st-complete { background:#14532d; color:#bbf7d0; }
  .eval-st-running { background:#1e3a5f; color:#7dd3fc; }
  .eval-st-partial { background:#422006; color:#fcd34d; }
  .eval-table th.col-scope, .eval-table td.col-scope { text-align:center; }
  .eval-scope { display:inline-block; padding:2px 8px; border-radius:999px; font-size:10.5px; font-weight:700; letter-spacing:0.1px; }
  .eval-scope-quick { background:#102a43; color:#7dd3fc; border:1px solid #1e4d72; }
  .eval-scope-full { background:#1c2d1f; color:#86efac; border:1px solid #2d6a4f; }
  .eval-scope-custom { background:#1f2937; color:#cbd5e1; border:1px solid #374151; }
  .eval-omit { display:inline-block; padding:1px 6px; border-radius:4px; font-size:10.5px; color:#64748b; background:#111827; border:1px dashed #263244; cursor:help; }
  .eval-omit-sub { font-size:10.5px; color:#64748b; margin-left:3px; cursor:help; }
  .eval-pend { display:inline-block; padding:1px 6px; border-radius:4px; font-size:10.5px; color:#7dd3fc; background:#102236; border:1px dashed #1e4d72; }
  .eval-pend-sub { font-size:10.5px; color:#7dd3fc; margin-left:3px; }
  .eval-final-card { background:linear-gradient(135deg,#132236 0%,#151d2d 100%); border:1px solid #2b4466; border-radius:11px; padding:12px 14px; margin-bottom:12px; }
  .eval-final-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; }
  .eval-final-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .eval-final-title h3 { font-size:13.5px; margin:0; color:#f8fafc; }
  .eval-final-sub { font-size:11.5px; color:#93c5fd; }
  .eval-final-tiers { display:grid; grid-template-columns:repeat(auto-fit,minmax(148px,1fr)); gap:8px; }
  .eval-tier-box { background:#101725; border:1px solid #223047; border-radius:9px; padding:9px 10px; }
  .eval-tier-box.is-key { border-color:#355680; background:#121e31; }
  .eval-tier-top { display:flex; justify-content:space-between; align-items:baseline; gap:4px; margin-bottom:4px; }
  .eval-tier-code { font-size:12px; font-weight:700; color:#f8fafc; }
  .eval-tier-cn { font-size:10.5px; color:#7dd3fc; }
  .eval-tier-main { font-size:18px; font-weight:700; color:#f8fafc; line-height:1.15; }
  .eval-tier-main small { font-size:10.5px; font-weight:500; color:#94a3b8; margin-left:4px; }
  .eval-tier-alt { font-size:11px; color:#94a3b8; margin-top:3px; }
  .eval-tier-delta { font-size:10.5px; font-weight:600; margin-left:4px; }
  .eval-tier-delta.pos { color:#4ade80; }
  .eval-tier-delta.neg { color:#f87171; }
  .eval-tier-rates { font-size:10.5px; color:#cbd5e1; margin-top:3px; }
  .eval-tier-bar { height:4px; border-radius:999px; background:#1e293b; overflow:hidden; margin-top:6px; }
  .eval-tier-bar i { display:block; height:100%; border-radius:999px; }
  .eval-final-r2 { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-top:10px; padding:8px 10px; border-radius:8px; background:#0f1726; border:1px solid #21324b; font-size:12px; color:#cbd5e1; }
  .eval-final-r2-metrics { display:flex; flex-wrap:wrap; align-items:center; gap:12px; }
  .eval-final-r2-metrics b { color:#f8fafc; }
  .eval-final-r2-note { font-size:11px; color:#7dd3fc; }
  .cn-sec-sub { font-size:12px; color:#7dd3fc; font-weight:500; }
  .cn-lbl { display:inline-block; margin-left:4px; color:#7dd3fc; font-weight:500; text-transform:none; font-size:11px; }
  .th-cn { display:block; font-size:10px; font-weight:500; color:#7dd3fc; text-transform:none; margin-top:2px; letter-spacing:0; }
  .chart-hint { font-size:11.5px; line-height:1.45; color:#93c5fd; background:#101828; border-left:2px solid #38bdf8; border-radius:4px; padding:5px 8px; margin:2px 0 8px 0; }
  body.hints-hidden .chart-hint { display:none; }
"""

_GLOSSARY_CSS = """
  .wrap { transition: margin-right 0.2s ease; }
  .card-title-row { display:inline-flex; align-items:center; gap:2px; }
  .cn-sec-sub { font-size:12px; color:#7dd3fc; font-weight:500; }
  .cn-lbl { display:inline-block; margin-left:4px; color:#7dd3fc; font-weight:500; text-transform:none; font-size:11px; }
  .th-cn { display:block; font-size:10px; font-weight:500; color:#7dd3fc; text-transform:none; margin-top:2px; letter-spacing:0; }
  .chart-hint { font-size:11.5px; line-height:1.45; color:#93c5fd; background:#101828; border-left:2px solid #38bdf8; border-radius:4px; padding:5px 8px; margin:2px 0 8px 0; }
  body.hints-hidden .chart-hint { display:none; }
  .help-dot { display:inline-flex; align-items:center; justify-content:center; width:16px; height:16px; margin-left:5px; border-radius:50%; border:1px solid #355078; background:#162338; color:#7dd3fc; font-size:10px; font-weight:700; line-height:1; cursor:pointer; vertical-align:middle; padding:0; text-transform:none; }
  .help-dot:hover, .help-dot:focus { background:#1e3a5f; border-color:#38bdf8; color:#f0f9ff; outline:none; }
  .glossary-fab { position:fixed; right:18px; bottom:18px; z-index:960; display:inline-flex; align-items:center; gap:6px; padding:9px 14px; border-radius:999px; border:1px solid #38bdf8; background:#132a42; color:#e0f2fe; font-size:13px; font-weight:700; cursor:pointer; box-shadow:0 8px 24px rgba(0,0,0,0.45); transition:transform 0.15s ease, background 0.15s ease; }
  .glossary-fab:hover { background:#1b3b5c; transform:translateY(-1px); }
  .glossary-backdrop { display:none; position:fixed; inset:0; background:rgba(7,11,18,0.52); z-index:970; }
  body.glossary-open .glossary-backdrop { display:block; }
  .glossary-drawer { position:fixed; top:0; right:0; bottom:0; width:380px; max-width:92vw; background:#111826; border-left:1px solid #2b3a54; z-index:980; display:flex; flex-direction:column; transform:translateX(100%); transition:transform 0.2s ease; box-shadow:-10px 0 32px rgba(0,0,0,0.5); }
  body.glossary-open .glossary-drawer { transform:translateX(0); }
  @media (min-width: 1420px) {
    body.glossary-open .glossary-backdrop { display:none; }
    body.glossary-open .wrap { margin-right:396px; }
  }
  .gl-hd { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:12px 14px; border-bottom:1px solid #243044; background:#151f30; }
  .gl-hd h2 { font-size:15px; margin:0; color:#f8fafc; }
  .gl-close { border:1px solid #334155; background:#1e293b; color:#cbd5e1; border-radius:7px; padding:3px 9px; font-size:12px; cursor:pointer; }
  .gl-close:hover { border-color:#38bdf8; color:#f8fafc; }
  .gl-tools { padding:10px 14px; border-bottom:1px solid #202a3c; display:flex; flex-direction:column; gap:8px; background:#121a28; }
  .gl-search { width:100%; box-sizing:border-box; padding:7px 10px; border-radius:7px; border:1px solid #2c3b55; background:#0d131f; color:#e5e7eb; font-size:12px; }
  .gl-search:focus { outline:none; border-color:#38bdf8; }
  .gl-toggle { display:flex; align-items:center; gap:6px; font-size:11.5px; color:#cbd5e1; cursor:pointer; user-select:none; }
  .gl-body { flex:1; overflow-y:auto; padding:12px 14px 28px 14px; }
  .gl-cheat { background:#112438; border:1px solid #234b72; border-radius:9px; padding:10px 11px; margin-bottom:12px; }
  .gl-cheat h3 { font-size:12.5px; margin:0 0 6px 0; color:#7dd3fc; }
  .gl-cheat ol { margin:0; padding-left:17px; font-size:11.5px; line-height:1.55; color:#dbeafe; }
  .gl-cheat li { margin-bottom:3px; }
  .gl-group-hd { font-size:11.5px; font-weight:700; color:#94a3b8; margin:12px 0 6px 0; padding-bottom:4px; border-bottom:1px solid #202a3c; letter-spacing:0.3px; }
  .gl-item { background:#161e2e; border:1px solid #243044; border-radius:8px; padding:8px 10px; margin-bottom:7px; transition:border-color 0.2s ease, background 0.2s ease; }
  .gl-item.gl-hi { border-color:#38bdf8; background:#16283f; }
  .gl-item-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:6px; margin-bottom:4px; }
  .gl-term { font-size:12.5px; font-weight:700; color:#f8fafc; }
  .gl-term .gl-cn { color:#7dd3fc; font-weight:600; margin-left:4px; }
  .gl-dir { display:inline-block; padding:1px 6px; border-radius:999px; font-size:10px; font-weight:700; }
  .gl-dir-low { background:#143828; color:#4ade80; }
  .gl-dir-high { background:#132a3e; color:#7dd3fc; }
  .gl-dir-mid { background:#3b2a10; color:#fbbf24; }
  .gl-dir-info { background:#242c3c; color:#cbd5e1; }
  .gl-desc { font-size:11.5px; line-height:1.52; color:#cbd5e1; margin:0; }
  .gl-pop { display:none; position:fixed; z-index:995; width:310px; max-width:90vw; background:#111a2a; border:1px solid #38bdf8; border-radius:10px; padding:10px 12px; box-shadow:0 12px 30px rgba(0,0,0,0.55); }
  .gl-pop.open { display:block; }
  .gl-pop-hd { display:flex; align-items:flex-start; justify-content:space-between; gap:8px; margin-bottom:6px; }
  .gl-pop-title { font-size:12.5px; font-weight:700; color:#f8fafc; }
  .gl-pop-x { background:none; border:none; color:#94a3b8; font-size:14px; cursor:pointer; padding:0 2px; line-height:1; }
  .gl-pop-x:hover { color:#f8fafc; }
  .gl-pop-body { font-size:12px; line-height:1.55; color:#cbd5e1; margin-bottom:8px; }
  .gl-pop-more { font-size:11.5px; font-weight:600; color:#7dd3fc; background:#162a42; border:1px solid #2b4e74; border-radius:6px; padding:4px 8px; cursor:pointer; }
  .gl-pop-more:hover { border-color:#38bdf8; color:#f0f9ff; }
"""

_GLOSSARY_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str, str, str], ...]], ...] = (
    (
        "一、外部三把考官尺子（R1 / R2 / R3）",
        (
            (
                "r1_overview",
                "R1 Ladder",
                "第一把尺子：1打7 实战平均名次",
                "low",
                "把当前模型放进 8 人酒馆局，其余 7 席来自离线构建的 5 档难度对手库（每项打 512 局）。1.0 = 局局吃鸡，4.5 = 中游，8.0 = 局局速八，数值越低越强。",
            ),
            (
                "r1_tiers",
                "T0 ～ T4",
                "R1 五档对手难度",
                "low",
                "T0 最弱（纯规则电脑）、T1 偏弱、T2 中等、T3 强档（核心主战尺子，起跑线 L-600 为 3.68）、T4 地狱档（超高战力抗压极限，L-600 为 6.39）。各档平均名次都是越低越好。",
            ),
            (
                "sample_greedy",
                "s / g（sample / greedy）",
                "两种出牌模式",
                "info",
                "s = sample（按模型输出的概率分布抽签出牌，偏探索）；g = greedy（每步永远选概率最高的最稳走法，偏实战极限发挥）。同档下通常 g 比 s 更低（更强）。",
            ),
            (
                "r2_tavernbench",
                "R2 TavernBench",
                "第二把尺子：288 道残局笔试",
                "high",
                "原论文配套的 288 道固定残局考题，分决策总准确率（decision_acc）、80 道直接选牌题（Policy-Map）与局面估值排序题（value_rank）。百分比越高越强。",
            ),
            (
                "policy_map",
                "Policy-Map (PM)",
                "直接选牌 80 题（核心防退化红线）",
                "high",
                "TavernBench 里最直接考察「看到局面能不能立刻选出正确买卖/站位操作」的 80 道题。绿虚线 25%（20/80）是安全底线，越高越好。",
            ),
            (
                "r3_openskill",
                "R3 OpenSkill (μ−3σ)",
                "第三把尺子：8 人多模型天梯",
                "high",
                "让候选模型与固定参考模型同桌混打 256 桌，用 OpenSkill 计算实力均值 μ 与不确定度 σ；保底战力 = μ−3σ（conservative）。vs L-575 > 0 说明打赢留出考官，高于 +2.68 说明超过起跑线 L-600。",
            ),
            (
                "parity",
                "Parity (0.0 / 50%)",
                "五五开基准线",
                "info",
                "胜率图里的 50% 虚线或天梯差里的 0.0 虚线，代表「打成平手」。曲线稳稳站在这条虚线之上就是真正赢过对手。",
            ),
        ),
    ),
    (
        "二、自博弈与参考模型代号",
        (
            (
                "pfsp",
                "PFSP 自博弈池",
                "优先虚拟自博弈",
                "high",
                "训练时从历史存档池动态挑对手陪练（优先多打难缠的历史版本，同时抽一定比例复习旧版本防遗忘）。对手会同步变强，因此要看对固定起跑线的胜率是否上涨。",
            ),
            (
                "pfsp_winrate",
                "PFSP vs init / pool_mean / pool_min",
                "内战对历史池胜率",
                "high",
                "vs init = 打第一阶段起跑线 L-600 的直接胜率（持续高于 50% 说明一直在甩开旧自己）；pool_mean = 打池内所有历史存档的平均胜率；pool_min = 打最难打的那个历史版本的胜率。",
            ),
            (
                "l600_l575",
                "L-600 / L-575 (HELD_OUT)",
                "起跑线与留出考官",
                "info",
                "L-600 是第一阶段 18M 大模型第 600 轮权重（本阶段热启起跑线）；L-575 是第 575 轮权重，永不进入训练对手池（HELD_OUT = 留出考官），专门防止模型针对池内对手背题作弊。",
            ),
        ),
    ),
    (
        "三、训练过程体检指标",
        (
            (
                "iteration_elapsed",
                "Iteration / Elapsed",
                "训练轮次与总耗时",
                "info",
                "Iteration = 已完成的 PPO 梯度更新轮数（本配置每轮吃 65,536 个对齐决策步）；dec = 累计训练决策步总数；Elapsed = 总墙钟耗时及卡数/数值精度（fp32）。",
            ),
            (
                "avg_placement",
                "Avg Placement",
                "训练桌平均名次",
                "low",
                "当前训练桌里模型拿到的平均名次（1～8 名，越低越好）。注意：在 PFSP 自博弈里因为对手也在同步变强，这条线横在 3.2～3.5 附近是完全正常的，看实力请看上方外部考官与 PFSP 胜率。",
            ),
            (
                "top4_top1",
                "Top-4 / Top-1 Rate",
                "前四上分率 / 吃鸡率",
                "high",
                "Top-4 = 训练局进前四名（酒馆战棋算上分）的比例；Top-1 = 拿第一名（吃鸡）的比例。越高越好；自博弈模式下前四率稳在 65%～75% 属健康区间。",
            ),
            (
                "explained_var",
                "Explained Var (EV) & p_acc",
                "裁判准度与名次预测准确率",
                "high",
                "EV = 价值网络（Critic 裁判）预测终局得分的解释方差（健康 0.55～0.85；跌破 0.40 说明裁判估不准了）；p_acc = 辅助头直接猜中 1～8 名确切名次的准确率。",
            ),
            (
                "norm_entropy",
                "Norm Entropy / Entropy",
                "归一化策略熵（探索多样性）",
                "mid",
                "衡量出牌随机度：0 = 彻底死板只认一个动作，1 = 闭眼瞎点。健康区间 0.15～0.35；跌破 0.12 红线说明策略早熟僵化、不肯探索新打法。",
            ),
            (
                "approx_kl",
                "Approx KL (x100)",
                "单轮策略更新步幅",
                "mid",
                "衡量每一轮参数更新让策略分布偏离旧策略多远（图里乘了 100 方便看）。健康约 0.2～2.0（原始值 0.002～0.02）；飙太高说明步子迈太大，容易触发 KL 熔断保护。",
            ),
            (
                "dec_per_game",
                "Dec / Game",
                "平均每局决策步数",
                "mid",
                "一局酒馆战棋平均点多少下操作，正常为 250～380。若飙破 600 虚线说明 AI 卡在免费挪位置/刷新死循环里，连续 3 轮超 1500 会自动熔断急停。",
            ),
            (
                "action_breakdown",
                "Tavern Action Breakdown",
                "酒馆全 10 类操作占比拆解",
                "info",
                "全部 10 类动作占总决策比例（合计 100%）：Play/Mag（打手牌/磁力）、Choose/Act（选英雄/大小饰品/发现/选目标/随从激活）、Buy（买牌）、Hero/Gift（英雄技能/黑暗之赐/取消）、Move（调站位）、EndTurn（结束回合）、Refresh（刷新商店）、Freeze（冻结）、Sell（卖牌）、Upgrade（升本）。",
            ),
            (
                "throughput_timing",
                "Throughput (dec/s) & Timing",
                "吞吐速度与单轮耗时拆解",
                "high",
                "dec/s（fps）= 每秒处理的决策步数（越高越快）；total_s = 每轮总秒数 = rollout_s（多局采样 + 对手推理）+ update_s（GPU 反向传播更新）。",
            ),
        ),
    ),
    (
        "四、显卡与系统监控（GPU Monitor）",
        (
            (
                "gpu_monitor",
                "Util / VRAM / Power / Temp",
                "显卡利用率、显存、功耗与温度",
                "info",
                "只统计本任务占用的物理显卡：Util = 算力利用率（同步 PPO 在采样和更新间交替，10 秒波形呈 20%～100% 锯齿波完全正常）；VRAM = 已用/总显存；Power = 实时功耗（W）；Temp = 核心温度（<72°C 凉爽，>82°C 偏热）。",
            ),
        ),
    ),
)

_GLOSSARY_DIR_META: dict[str, tuple[str, str]] = {
    "low": ("越低越好 ↓", "gl-dir-low"),
    "high": ("越高越好 ↑", "gl-dir-high"),
    "mid": ("适中健康", "gl-dir-mid"),
    "info": ("概念说明", "gl-dir-info"),
}


def _help_dot(gkey: str, label: str = "查看白话解释") -> str:
    return (
        f'<button type="button" class="help-dot" data-gkey="{html.escape(gkey)}" '
        f'title="{html.escape(label)}" aria-label="{html.escape(label)}">?</button>'
    )


def _render_glossary_widget() -> str:
    """Render floating toggle button, right-hand side glossary drawer, popover, and legacy DOM annotator."""
    groups_html: list[str] = []
    entries_js_map: dict[str, dict[str, str]] = {}
    for group_title, items in _GLOSSARY_GROUPS:
        cards: list[str] = []
        for gkey, term, cn, dir_code, desc in items:
            dir_lbl, dir_cls = _GLOSSARY_DIR_META.get(dir_code, ("概念说明", "gl-dir-info"))
            search_blob = f"{term} {cn} {desc}".lower()
            entries_js_map[gkey] = {
                "term": term,
                "cn": cn,
                "dir": dir_lbl,
                "dirCls": dir_cls,
                "desc": desc,
            }
            cards.append(
                f'<div class="gl-item" data-gkey="{html.escape(gkey)}" data-search="{html.escape(search_blob)}">'
                f'<div class="gl-item-top">'
                f'<span class="gl-term">{html.escape(term)}<span class="gl-cn">{html.escape(cn)}</span></span>'
                f'<span class="gl-dir {dir_cls}">{html.escape(dir_lbl)}</span>'
                f'</div>'
                f'<p class="gl-desc">{html.escape(desc)}</p>'
                f'</div>'
            )
        groups_html.append(
            f'<div class="gl-group" data-group="{html.escape(group_title)}">'
            f'<div class="gl-group-hd">{html.escape(group_title)}</div>'
            f'{"".join(cards)}</div>'
        )

    entries_json = json.dumps(entries_js_map, ensure_ascii=False).replace("</", "<\\/")
    script = f"""<script id="metric-glossary-script">
(function(){{
  var DATA = {entries_json};
  var OPEN_KEY = "autotavern_glossary_open";
  var HINT_KEY = "autotavern_glossary_hints";
  var SCROLL_KEY = "autotavern_glossary_scroll";
  var body = document.body;
  var drawer = document.getElementById("metric-glossary-drawer");
  var fab = document.getElementById("glossary-fab-btn");
  var backdrop = document.getElementById("glossary-backdrop");
  var closeBtn = document.getElementById("glossary-close-btn");
  var searchInput = document.getElementById("glossary-search");
  var hintsChk = document.getElementById("glossary-hints-chk");
  var glBody = document.getElementById("glossary-body");
  var pop = document.getElementById("metric-glossary-pop");
  var popTitle = document.getElementById("gl-pop-title");
  var popBody = document.getElementById("gl-pop-body");
  var popMore = document.getElementById("gl-pop-more");
  var popClose = document.getElementById("gl-pop-x");
  var activePopKey = "";

  function setDrawer(open) {{
    body.classList.toggle("glossary-open", !!open);
    if (fab) fab.textContent = open ? "✕ 收起解说" : "📖 指标白话解说";
    try {{ localStorage.setItem(OPEN_KEY, open ? "1" : "0"); }} catch (e) {{}}
  }}

  function setHints(show) {{
    body.classList.toggle("hints-hidden", !show);
    if (hintsChk) hintsChk.checked = !!show;
    try {{ localStorage.setItem(HINT_KEY, show ? "1" : "0"); }} catch (e) {{}}
  }}

  function closePop() {{
    if (pop) pop.classList.remove("open");
    activePopKey = "";
  }}

  function jumpToDrawerItem(key) {{
    closePop();
    setDrawer(true);
    if (searchInput && searchInput.value) {{
      searchInput.value = "";
      filterGlossary("");
    }}
    if (!drawer) return;
    var items = drawer.querySelectorAll(".gl-item");
    for (var i = 0; i < items.length; i++) items[i].classList.remove("gl-hi");
    var target = drawer.querySelector('.gl-item[data-gkey="' + key + '"]');
    if (target) {{
      target.classList.add("gl-hi");
      target.scrollIntoView({{ behavior: "smooth", block: "center" }});
    }}
  }}

  function showPop(key, anchorEl) {{
    var info = DATA[key];
    if (!info || !pop) {{ jumpToDrawerItem(key); return; }}
    activePopKey = key;
    popTitle.innerHTML = "";
    var s1 = document.createElement("span");
    s1.textContent = info.term + " · " + info.cn + " ";
    var badge = document.createElement("span");
    badge.className = "gl-dir " + info.dirCls;
    badge.textContent = info.dir;
    popTitle.appendChild(s1);
    popTitle.appendChild(badge);
    popBody.textContent = info.desc;
    pop.classList.add("open");
    var rect = anchorEl.getBoundingClientRect();
    var pw = pop.offsetWidth || 310;
    var ph = pop.offsetHeight || 140;
    var left = Math.min(Math.max(12, rect.left - 12), window.innerWidth - pw - 12);
    var top = rect.bottom + 8;
    if (top + ph > window.innerHeight - 12) top = Math.max(12, rect.top - ph - 8);
    pop.style.left = left + "px";
    pop.style.top = top + "px";
  }}

  function filterGlossary(q) {{
    var needle = (q || "").trim().toLowerCase();
    if (!drawer) return;
    var groups = drawer.querySelectorAll(".gl-group");
    for (var g = 0; g < groups.length; g++) {{
      var items = groups[g].querySelectorAll(".gl-item");
      var shown = 0;
      for (var i = 0; i < items.length; i++) {{
        var hay = items[i].getAttribute("data-search") || "";
        var ok = !needle || hay.indexOf(needle) !== -1;
        items[i].style.display = ok ? "" : "none";
        if (ok) shown++;
      }}
      groups[g].style.display = shown > 0 ? "" : "none";
    }}
  }}

  function annotateLegacyElements() {{
    var KPI_MAP = [
      ["iteration", "训练轮次", "iteration_elapsed"],
      ["elapsed", "已跑时长", "iteration_elapsed"],
      ["avg placement", "训练名次↓", "avg_placement"],
      ["top-4 rate", "前四率↑", "top4_top1"],
      ["tavernbench", "残局考分↑", "r2_tavernbench"],
      ["norm entropy", "多样性", "norm_entropy"],
      ["explained var", "裁判准度↑", "explained_var"],
      ["dec / game", "每局步数", "dec_per_game"]
    ];
    var kpis = document.querySelectorAll(".kpi .lbl");
    for (var i = 0; i < kpis.length; i++) {{
      var el = kpis[i];
      if (el.getAttribute("data-cn-done") || el.querySelector(".help-dot")) continue;
      var txt = (el.textContent || "").trim().toLowerCase();
      for (var j = 0; j < KPI_MAP.length; j++) {{
        if (txt.indexOf(KPI_MAP[j][0]) !== -1) {{
          var sp = document.createElement("span");
          sp.className = "cn-lbl";
          sp.textContent = KPI_MAP[j][1];
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "help-dot";
          btn.setAttribute("data-gkey", KPI_MAP[j][2]);
          btn.title = "查看白话解释";
          btn.textContent = "?";
          el.appendChild(sp);
          el.appendChild(btn);
          el.setAttribute("data-cn-done", "1");
          break;
        }}
      }}
    }}

    var CHART_MAP = [
      ["avg placement", "avg_placement", "怎么看：训练桌平均名次（1.0=吃鸡，8.0=速八，越低越好）。自博弈时对手同步变强，保持 3.2～3.5 平线属正常，请看外部考官与 PFSP 胜率。"],
      ["top-4 & top-1", "top4_top1", "怎么看：前四率（绿线，进前四算上分）与吃鸡率（黄线，拿第一），越高越好；自博弈模式前四率 65%～75% 属健康。"],
      ["value explained variance", "explained_var", "怎么看：EV（紫线，裁判预测最终名次准度，健康 >0.55）；p_acc（橙线，直接猜中 1～8 名的准确率）。"],
      ["normalized entropy", "norm_entropy", "怎么看：归一化策略熵（0=彻底死板，1=闭眼瞎点），健康 0.15～0.35；跌破 0.12 红线说明策略过早僵化。"],
      ["tavern action breakdown", "action_breakdown", "怎么看：全 10 类操作占比（合计 100%）——Play/Mag(打牌/磁力)、Choose/Act(选英雄/饰品/发现/目标/激活)、Buy(买)、Hero/Gift(英雄技能/黑暗之赐/取消)、Move(挪位)、EndTurn(结束)、Refresh(刷)、Freeze(冻)、Sell(卖)、Upgrade(升本)。"],
      ["tavernbench 30-task", "r2_tavernbench", "怎么看：训练中抽查的 30 道残局速测题准确率（越高越好）；未开速测时请直接看上方完整的 288 题 R2 考分。"],
      ["policy entropy & approx kl", "approx_kl", "怎么看：粉线=原始策略熵；青线=单轮更新步幅（KL × 100），稳在 0.2～2.0 说明更新稳健，飙太高会触发熔断。"],
      ["decisions / game", "dec_per_game", "怎么看：平均每局操作步数（正常 250～380）。飙破 600 虚线说明陷入免费动作死循环，超 1500 会急停。"],
      ["throughput (dec/s)", "throughput_timing", "怎么看：训练吞吐速度（每秒决策步数 dec/s，越高越快）；随着历史快照池变大，推理开销会让速度略有下降。"],
      ["iteration duration", "throughput_timing", "怎么看：每轮耗时拆解（秒）——白线=总耗时，蓝线=对局采样 rollout_s，红线=GPU 更新 update_s。"],
      ["10s gpu utilization", "gpu_monitor", "怎么看：10 秒粒度显卡利用率曲线。同步 PPO 在「采样(约20%)」与「更新(95%～100%)」间交替，出现规律锯齿波完全正常。"],
      ["occupied gpu utilization per iteration", "gpu_monitor", "怎么看：每轮占用显卡的平均/峰值算力利用率（%）。"],
      ["occupied gpu vram", "gpu_monitor", "怎么看：每轮占用显卡的显存占用（GB），平稳不持续上涨说明无显存泄漏。"],
      ["occupied gpu power", "gpu_monitor", "怎么看：每轮占用显卡的功耗（W），反映 GPU 实际做功强度。"],
      ["occupied gpu temperature", "gpu_monitor", "怎么看：每轮占用显卡的核心温度（°C），低于 72°C 凉爽，超过 82°C 偏热。"]
    ];
    var cards = document.querySelectorAll(".card");
    for (var c = 0; c < cards.length; c++) {{
      var card = cards[c];
      var h3 = card.querySelector("h3");
      if (!h3) continue;
      var htxt = (h3.textContent || "").trim().toLowerCase();
      for (var m = 0; m < CHART_MAP.length; m++) {{
        if (htxt.indexOf(CHART_MAP[m][0]) !== -1) {{
          if (!h3.querySelector(".help-dot") && !(h3.parentNode && h3.parentNode.querySelector(".help-dot"))) {{
            var b2 = document.createElement("button");
            b2.type = "button";
            b2.className = "help-dot";
            b2.setAttribute("data-gkey", CHART_MAP[m][1]);
            b2.title = "查看白话解释";
            b2.textContent = "?";
            h3.insertAdjacentElement("afterend", b2);
          }}
          if (!card.querySelector(".chart-hint")) {{
            var hd = card.querySelector(".card-hd");
            var hintDiv = document.createElement("div");
            hintDiv.className = "chart-hint";
            hintDiv.textContent = CHART_MAP[m][2];
            if (hd && hd.parentNode === card) hd.insertAdjacentElement("afterend", hintDiv);
            else h3.insertAdjacentElement("afterend", hintDiv);
          }}
          break;
        }}
      }}
    }}
  }}

  if (fab) fab.addEventListener("click", function() {{ setDrawer(!body.classList.contains("glossary-open")); }});
  if (closeBtn) closeBtn.addEventListener("click", function() {{ setDrawer(false); }});
  if (backdrop) backdrop.addEventListener("click", function() {{ setDrawer(false); }});
  if (searchInput) searchInput.addEventListener("input", function() {{ filterGlossary(this.value); }});
  if (hintsChk) hintsChk.addEventListener("change", function() {{ setHints(this.checked); }});
  if (popClose) popClose.addEventListener("click", closePop);
  if (popMore) popMore.addEventListener("click", function() {{ if (activePopKey) jumpToDrawerItem(activePopKey); }});
  if (glBody) {{
    glBody.addEventListener("scroll", function() {{
      try {{ sessionStorage.setItem(SCROLL_KEY, String(glBody.scrollTop)); }} catch (e) {{}}
    }});
  }}

  document.addEventListener("click", function(ev) {{
    var t = ev.target;
    if (t && t.classList && t.classList.contains("help-dot")) {{
      ev.stopPropagation();
      var k = t.getAttribute("data-gkey") || "";
      if (activePopKey === k && pop && pop.classList.contains("open")) {{ closePop(); return; }}
      showPop(k, t);
      return;
    }}
    if (pop && pop.classList.contains("open") && !pop.contains(t)) closePop();
  }});

  document.addEventListener("keydown", function(ev) {{
    if (ev.key === "Escape") {{ closePop(); setDrawer(false); }}
    else if (ev.key === "?" && (!document.activeElement || !/INPUT|TEXTAREA/.test(document.activeElement.tagName))) {{
      setDrawer(!body.classList.contains("glossary-open"));
    }}
  }});

  try {{
    if (localStorage.getItem(OPEN_KEY) === "1") setDrawer(true);
    if (localStorage.getItem(HINT_KEY) === "0") setHints(false);
    var savedScroll = parseInt(sessionStorage.getItem(SCROLL_KEY) || "0", 10);
    if (glBody && savedScroll > 0) glBody.scrollTop = savedScroll;
  }} catch (e) {{}}

  annotateLegacyElements();
}})();
</script>"""

    return (
        f'<button type="button" id="glossary-fab-btn" class="glossary-fab" title="打开或收起右侧指标白话解说（快捷键 ?）">📖 指标白话解说</button>'
        f'<div id="glossary-backdrop" class="glossary-backdrop"></div>'
        f'<aside id="metric-glossary-drawer" class="glossary-drawer" aria-label="看板指标白话解说">'
        f'<div class="gl-hd"><h2>📖 看板指标白话解说</h2><button type="button" id="glossary-close-btn" class="gl-close">收起 ✕</button></div>'
        f'<div class="gl-tools">'
        f'<input id="glossary-search" class="gl-search" type="search" placeholder="搜缩写或英文：R1 / T3 / s / g / L-600 / EV / KL...">'
        f'<label class="gl-toggle"><input id="glossary-hints-chk" type="checkbox" checked> 显示每张图下方的 1 行白话说明</label>'
        f'</div>'
        f'<div id="glossary-body" class="gl-body">'
        f'<div class="gl-cheat"><h3>⚡ 一眼判断「模型变强没」4 条口诀</h3><ol>'
        f'<li><b>R1 T3 / T4 名次越低越好</b>：1.0=吃鸡、8.0=速八；低于虚线即打赢起跑线 <code>L-600</code>。</li>'
        f'<li><b>R2 笔试 &amp; Policy-Map 越高越好</b>：<code>Policy-Map</code> 须守住 25%（20/80）底线。</li>'
        f'<li><b>R3 天梯差越高越好</b>：<code>&gt;0</code> 赢留出考官 <code>L-575</code>，<code>&gt;+2.68</code> 超过 <code>L-600</code>。</li>'
        f'<li><b>自博弈名次平线正常</b>：对手同步变强，看 <b>PFSP 蓝线高于 50% 上涨</b> 才是真进步！</li>'
        f'</ol></div>'
        f'{"".join(groups_html)}'
        f'</div>'
        f'</aside>'
        f'<div id="metric-glossary-pop" class="gl-pop" role="dialog" aria-label="指标说明">'
        f'<div class="gl-pop-hd"><div id="gl-pop-title" class="gl-pop-title"></div><button type="button" id="gl-pop-x" class="gl-pop-x" aria-label="关闭">✕</button></div>'
        f'<div id="gl-pop-body" class="gl-pop-body"></div>'
        f'<button type="button" id="gl-pop-more" class="gl-pop-more">在右侧边栏查看全部 &rarr;</button>'
        f'</div>'
        f'{script}'
    )


def _inject_glossary_into_html(html_text: str) -> str:
    """Idempotently inject Chinese metric glossary drawer + legacy DOM annotator into any served HTML."""
    if 'id="metric-glossary-drawer"' in html_text:
        return html_text
    out = html_text
    if 'id="metric-glossary-style"' not in out and ".glossary-drawer {" not in out:
        style_tag = f'<style id="metric-glossary-style">{_GLOSSARY_CSS}</style>'
        if "</head>" in out:
            out = out.replace("</head>", f"{style_tag}\n</head>", 1)
        else:
            out = style_tag + out
    widget = _render_glossary_widget()
    if "</body>" in out:
        out = out.replace("</body>", f"{widget}\n</body>", 1)
    else:
        out = out + widget
    return out


_TASK_BRIEF_CSS = """
  .tb-panel { background:linear-gradient(135deg,#132236 0%,#111927 100%); border:1px solid #274163; border-left:3px solid #38bdf8; border-radius:12px; padding:12px 14px; margin-bottom:14px; }
  .tb-panel-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:9px; }
  .tb-panel-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .tb-panel-title h2 { font-size:14.5px; margin:0; color:#f8fafc; }
  .tb-tag { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#163452; color:#7dd3fc; border:1px solid #295885; }
  .tb-src { font-size:11px; color:#94a3b8; }
  .tb-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:10px; }
  .tb-item { background:#101725; border:1px solid #213149; border-radius:8px; padding:9px 11px; }
  .tb-item-watch { background:#0f2024; border-color:#1f5856; }
  .tb-k { font-size:11px; font-weight:700; color:#7dd3fc; margin-bottom:4px; }
  .tb-item-watch .tb-k { color:#4ade80; }
  .tb-v { font-size:12.5px; line-height:1.55; color:#e2e8f0; margin:0; }
  .tb-compact { background:#111a2b; border:1px solid #22344f; border-left:3px solid #38bdf8; border-radius:8px; padding:8px 10px; margin:6px 0 8px 0; font-size:12px; line-height:1.5; }
  .tb-c-top { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:4px; }
  .tb-c-row { margin:2px 0; color:#dbeafe; }
  .tb-c-lbl { display:inline-block; font-size:11px; font-weight:700; color:#7dd3fc; margin-right:5px; }
  .tb-c-watch { color:#bbf7d0; }
  .tb-c-watch .tb-c-lbl { color:#4ade80; }
  .sw-plain { display:block; font-size:11.5px; color:#93c5fd; margin-top:2px; line-height:1.45; }
"""

_TASK_BRIEF_LIMITS: dict[str, int] = {
    "tag": 48,
    "what": 240,
    "why": 240,
    "watch": 240,
}


_LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"'<>|、，,；;：:）\]」]+|(?:(?<=^)|(?<=[\s(\[「（、，,；;：:]))(?:~/[^\s\"'<>|、，,；;：:）\]」]+|/[A-Za-z0-9._-]+(?:/[^\s\"'<>|）\]」]+)+))"
)


def _redact_local_paths(text: str) -> str:
    return _LOCAL_PATH_RE.sub("[path]", text)


def _clean_brief_text(raw: Any, max_len: int) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = _redact_local_paths(re.sub(r"\s+", " ", raw).strip())
    if not cleaned:
        return None
    cleaned = cleaned[:max_len]
    try:
        cleaned.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return None
    return cleaned


def _normalize_task_brief(raw: Any) -> dict[str, str] | None:
    """Validate and sanitize a Chinese task brief using a strict field allowlist."""
    if isinstance(raw, str):
        what = _clean_brief_text(raw, _TASK_BRIEF_LIMITS["what"])
        return {"what": what} if what else None
    if not isinstance(raw, dict):
        return None
    out: dict[str, str] = {}
    for key, limit in _TASK_BRIEF_LIMITS.items():
        val = _clean_brief_text(raw.get(key), limit)
        if val:
            out[key] = val
    if not out:
        return None
    src = raw.get("source")
    if isinstance(src, str) and src.strip().lower() in ("explicit", "auto"):
        out["source"] = src.strip().lower()
    return out


def _auto_task_brief_from_name(
    run_name: str,
    *,
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, str]:
    rn = (run_name or "").strip().lower()
    m = meta or {}
    rows = metrics_rows or ()
    has_lib = _is_finite(m.get("library_rung")) or any(
        isinstance(r, dict) and (_is_finite(r.get("library_rung")) or _is_finite(r.get("library_rung_used")))
        for r in rows[-5:]
    )
    has_pfsp = _is_finite(m.get("pfsp_init_win_rate")) or any(
        isinstance(r, dict) and isinstance(r.get("pfsp"), dict) for r in rows[-5:]
    )

    if "smoke" in rn:
        stage_lbl = "Stage 2B" if "stage2b" in rn else ("Stage 2A" if "stage2a" in rn else "工程")
        return {
            "tag": f"{stage_lbl} 冒烟验证",
            "what": "短轮次冒烟测试（约 20 轮），专门跑通新代码的热启、断点续训、数值精度、监控与 VPS 回传链路。",
            "why": "在砸 4 张显卡跑几百轮正式训练前，先用几分钟确认代码不崩、不出现 NaN、存档与断点续训严丝合缝。",
            "watch": "重点看「是否 0 告警/0 异常跑完」和「训练名次、EV 裁判准度、吞吐速度是否正常启动」。",
        }
    is_s3_run = "s3_" in rn or "stage3" in rn or "37_2" in rn
    if "stage2c" in rn or (has_lib and not is_s3_run):
        return {
            "tag": "主线训练 · Stage 2C",
            "what": "18M 大模型 4 卡主线训练，采用 2/2/1/3 席位（2 己方 + 2 历史强档 + 1 电脑 + 3 席自适应标定对手库），接续 2B 第 800 轮权重继续冲刺。",
            "why": "Stage 2B 在 T3/T4 外考撞到了上限，因为训练桌缺高强度外部压力；本轮引入会自动升难度的标定库，逼模型学会中后期提战力。",
            "watch": "重点看「R1 T3 / T4 外考名次（越低越好，能否跌破 2B 的 2.70 / 5.54）」和「自适应库难度档位（能否稳步突破 T3.25）」。",
        }
    if "ctrl_4v4" in rn:
        return {
            "tag": "18M 因果对照 · 无 PFSP",
            "what": "18M 大模型 4 卡对照组（100 轮），保持 4v4 弱电脑环境、不开 PFSP 历史池（保留热启与 KL 锚点）。",
            "why": "和 Stage 2B 主线做单变量对照，专门确认实力上涨究竟是不是 PFSP 自博弈池带来的，还是单纯多训 100 轮的红利。",
            "watch": "重点看「第 100 轮 R1 T3 名次与 R2 选牌率」对比 Stage 2B 主线同轮次的差距。",
        }
    if "ctrl_no_anchor" in rn:
        return {
            "tag": "18M 因果对照 · 无 KL 锚点",
            "what": "18M 大模型 4 卡对照组（100 轮），开 PFSP 历史对手池但关闭前 100 轮 KL Anchor 锚点约束。",
            "why": "验证关掉 KL 锚点后，模型刚切入新环境时会不会把第一阶段学到的基础选牌能力洗掉或引发策略大抖动。",
            "watch": "重点看「R2 Policy-Map 选牌准确率（是否守住 25% 底线）」和「前 50 轮 Approx KL 更新步幅是否飙升」。",
        }
    if "abl_small_base" in rn:
        return {
            "tag": "小模型消融 · 基准组",
            "what": "3M 小模型 2 卡单变量消融基准组（200 轮，沿用 gae_lambda=0.995 与联合熵 joint）。",
            "why": "用便宜快速的小模型给消融实验定基准尺子，用来和改 GAE（lam1）或改熵公式（type_ent）的变体直接比输赢。",
            "watch": "重点看「尾段训练名次（越低越好）」和「EV 裁判准度（越高越稳）」，作为其余消融组的对照基线。",
        }
    if "abl_small_lam1" in rn:
        return {
            "tag": "小模型消融 · GAE λ=1.0",
            "what": "3M 小模型 2 卡消融实验（200 轮），仅把信用分配参数 gae_lambda 从 0.995 改成 1.0（纯整局蒙特卡洛回报）。",
            "why": "测试长对局里去掉时间折扣会不会帮模型更好学会后期发力，还是会让裁判估值方差变大、拖垮学习。",
            "watch": "重点看「尾段平均名次」和「EV 裁判准度」——若明显劣于 base 组就果断否决 λ=1.0。",
        }
    if "abl_small_type_ent" in rn:
        return {
            "tag": "小模型消融 · 仅动作类型熵",
            "what": "3M 小模型 2 卡消融实验（200 轮），仅把熵正则从联合熵（joint）改成仅算动作大类熵（type_only）。",
            "why": "验证去掉子目标数量偏置后，能不能减少冗余挪位置操作同时保住探索多样性、提升平均名次。",
            "watch": "重点看「尾段平均名次」和「Norm Entropy 探索多样性（避免跌破 0.12 僵化红线）」。",
        }
    if "stage2b" in rn:
        return {
            "tag": "主线训练 · Stage 2B",
            "what": "18M 大模型 4 卡 PFSP 自博弈主线训练（2 己方 + 4 历史快照 + 2 电脑），从第一阶段 L-600 热启并带前 100 轮 KL 锚点。",
            "why": "解决第一阶段只打弱电脑导致的过拟合和残局选牌退化，让模型和不断变强的历史自己互打来拉升实战上限。",
            "watch": "重点看「R1 T3 名次（越低越强，基准 3.68）」和「PFSP 对起跑线 L-600 胜率（稳居 50% 以上持续上涨）」。",
        }
    if "paper18m_stage1" in rn or "stage1" in rn:
        return {
            "tag": "Stage 1 主线 · 18M 基线",
            "what": "18M 论文规格大模型第一阶段训练（600 轮，4v4 混合电脑桌，启用 14 类分解动作头与 ActionFilter 防刷步）。",
            "why": "从零把大模型先在规则电脑桌里训到稳定吃鸡，产出 Stage 2 的热启起跑线 L-600 与留出考官 L-575。",
            "watch": "重点看「1打7 实战名次（压到 1.77、前四率 96.5%）」和「TavernBench 残局考分（暴露后期过拟合弱电脑）」。",
        }
    if "small_factored" in rn:
        return {
            "tag": "架构验证 · 分解动作头",
            "what": "3M 小模型架构验证跑（200 轮，4v4 混合电脑），首次启用 14 类分解动作头 + ActionFilter。",
            "why": "验证新动作空间能不能彻底治好旧版的「疯狂挪位置死循环」顽疾，为 18M 大模型铺路。",
            "watch": "重点看「Dec / Game 每局步数（降回 300 左右的正常区间）」和「1打7 名次（是否冲进 2.50 以内）」。",
        }
    if "rung1_small_v2" in rn:
        return {
            "tag": "早期基线 · 扁平动作头 v2",
            "what": "早期 3M 小模型（旧版扁平 245 动作头，1打7 规则电脑），加上了每回合操作次数上限。",
            "why": "摸底旧版扁平动作头加上步数上限后，能不能摆脱刷免费动作、学会正常买卖打牌。",
            "watch": "重点看「动作拆解里的 Move 占比（仍高达 80%+，直接证明必须升级分解动作头）」。",
        }
    if "rung1_small_v1" in rn:
        return {
            "tag": "早期试探 · 无上限扁平头",
            "what": "最早的 3M 小模型首跑（旧版扁平 245 动作头，无回合步数上限，第 101 轮触发异常熔断）。",
            "why": "首次跑通模拟器与 PPO 闭环，暴露了免费挪位置/冻结会被模型刷成 15,000 步/局的致命问题。",
            "watch": "重点看「Dec / Game 每局步数（飙到 15,000+ 触发熔断）」，这是后来设计 ActionFilter 的直接原因。",
        }

    model_lbl = "18M 大模型" if ("18m" in rn or "paper" in rn) else ("3M 小模型" if "small" in rn else "RL 策略模型")
    ws_val = _safe_int(m.get("world_size"), 0)
    gpu_lbl = f" {ws_val} 卡" if ws_val > 0 else ""
    if "stage3" in rn:
        tag = "主线训练 · Stage 3"
    elif "stage2d" in rn:
        tag = "主线训练 · Stage 2D"
    elif "ctrl" in rn:
        tag = "对照实验"
    elif "abl" in rn:
        tag = "消融实验"
    else:
        tag = "强化学习训练任务"

    mode_str = str(m.get("mode") or (rows[-1].get("mode") if rows and isinstance(rows[-1], dict) else "") or "")
    if has_pfsp:
        mode_desc = "PFSP 历史自博弈池"
        watch = "重点看「R1 T3 / T4 外考名次（越低越强）」和「PFSP 对基准胜率（稳居 50% 以上上涨）」。"
    elif mode_str == "mixed":
        mode_desc = "4v4 混合电脑桌"
        watch = "重点看「训练平均名次（越低越好，目标 ≤ 3.5）」和「前四率 / EV 裁判准度」。"
    elif mode_str == "selfplay":
        mode_desc = "8 席纯自博弈桌"
        watch = "重点看「外部 R1/R2/R3 考分」和「EV 裁判准度 / 探索多样性（避免跌破 0.12）」。"
    else:
        mode_desc = "酒馆战棋离线仿真训练"
        watch = "重点看「R1 外考平均名次（越低越好）」和「EV 裁判准度 / 每局步数（正常 250～380）」。"

    return {
        "tag": tag,
        "what": f"{model_lbl}{gpu_lbl}训练任务，当前模式为{mode_desc}。",
        "why": "验证该阶段策略/超参方案在酒馆战棋离线环境里的真实上分能力与稳定性。",
        "watch": watch,
    }


def _infer_task_brief(
    run_name: str,
    *,
    meta: dict[str, Any] | None = None,
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    page_kind: str = "train",
) -> dict[str, str]:
    base = _auto_task_brief_from_name(run_name, metrics_rows=metrics_rows, meta=meta)
    explicit = _normalize_task_brief((meta or {}).get("task_brief"))
    out = dict(base)
    if explicit:
        explicit_src = explicit.get("source")
        for key in ("tag", "what", "why", "watch"):
            if key in explicit:
                out[key] = explicit[key]
        out["source"] = "auto" if explicit_src == "auto" else "explicit"
    else:
        out["source"] = "auto"

    if page_kind == "eval":
        rn_low = (run_name or "").strip().lower()
        is_s3_eval = "s3_" in rn_low or "stage3" in rn_low or "37_2" in rn_low
        if is_s3_eval:
            out["what"] = (
                f"这是 {run_name} 的 Stage 3（37.2）冻结外考成绩单：过程点按 Plan B 跑 R1（T0/T2/T3/T4 抽签）+ R2 288 题画曲线，"
                f"终局跑全 6 档（T0～T5 × sample/greedy）+ R2 留正式成绩单。原任务：{out['what']}"
            )
            out["why"] = (
                "训练桌名次会随对手池和退火阶段变化，只有用 37.2 冻结考场才能客观对比不同轮次的真实成长幅度与终局上限。"
            )
            out["watch"] = (
                "重点看「R1 T3 / T4 连续曲线（越低越强）」与「终局全量成绩卡里 T3/T4/T5 的 greedy 最稳名次与吃鸡率」，辅看 R2 288 题跨版本体检分。"
            )
        else:
            out["what"] = (
                f"这是 {run_name} 的离线三把考官尺子成绩单（R1 实战五档名次 / R2 288 题残局笔试 / R3 天梯互打）。"
                f"原任务：{out['what']}"
            )
            out["why"] = (
                "训练桌名次会随对手同步变强而看起来走平，只有用永不进训练池的固定考官尺子，才能客观判断模型到底变强了多少。"
            )
            out["watch"] = (
                "重点看「R1 T3 / T4 平均名次（越低越强，低于虚线即超过起跑线 L-600）」和「R2 Policy-Map 选牌率（守住 25% 底线）与 R3 vs L-575 天梯差（>0 算赢）」。"
            )
    elif page_kind == "gpu":
        out["what"] = f"这是 {run_name} 独占物理显卡的实时体检页（已自动剔除别人占用的卡）。原任务：{out['what']}"
        out["why"] = "用来一眼确认训练有没有真正吃满显卡算力、有没有显存泄漏或过热降频，避免白烧机时。"
        out["watch"] = (
            "重点看「显存 VRAM 曲线（平稳不持续爬升 = 无泄漏）」和「核心温度（<72°C 凉爽，>82°C 偏热）」；算力利用率在 20%～100% 呈锯齿波属于正常同步 PPO 节奏。"
        )
    return out


def _worker_role_badge(worker: dict[str, Any]) -> tuple[str, str]:
    """Return `(badge_text, css_cls)` describing a side worker's plain-Chinese role."""
    wname = str(worker.get("worker_name") or "").lower()
    detail = str(worker.get("detail") or "")
    detail_low = detail.lower()
    kind = str(worker.get("kind") or "task").lower()
    if "r2_backfill" in wname or "backfill_r2" in wname or re.search(r"(^|_)r2(_|\d|$)", wname) or "r2 补考" in detail_low:
        shard_m = re.search(r"shard\s*(\d+/\d+)", detail, re.IGNORECASE)
        lbl = f"R2 补考 · 分片 {shard_m.group(1)}" if shard_m else "R2 补考"
        return lbl, "sw-role-r2"
    if "final" in wname or "终局全量" in detail:
        step_m = re.search(r"step\s*(\d+)", detail, re.IGNORECASE) or re.search(r"step[_-]?(\d+)", wname, re.IGNORECASE)
        lbl = f"终局全量 · step {step_m.group(1)}" if step_m else "终局全量"
        return lbl, "sw-role-full"
    if "curve" in wname or "过程快考" in detail:
        shard_m = re.search(r"shard\s*(\d+/\d+)", detail, re.IGNORECASE)
        if not shard_m:
            idx_m = re.search(r"curve[_-]?(\d+)$", wname)
            if idx_m:
                return f"过程快考 · 分片 #{int(idx_m.group(1)) + 1}", "sw-role-quick"
        lbl = f"过程快考 · 分片 {shard_m.group(1)}" if shard_m else "过程快考"
        return lbl, "sw-role-quick"
    if kind == "eval" or wname.startswith("eval_"):
        shard_m = re.search(r"shard\s*(\d+/\d+)", detail, re.IGNORECASE)
        lbl = f"离线外考 · 分片 {shard_m.group(1)}" if shard_m else "离线外考"
        return lbl, "sw-role-quick"
    if kind == "train":
        return "后台训练", "sw-role-train"
    return "", ""


def _infer_worker_plain_summary(worker: dict[str, Any]) -> str:
    explicit = _clean_brief_text(worker.get("summary"), 240)
    wname = str(worker.get("worker_name") or "").lower()
    kind = str(worker.get("kind") or "task").lower()
    target = str(worker.get("target_run") or "")
    detail = str(worker.get("detail") or "")
    is_legacy_generic_eval = bool(explicit and "做离线三把尺子外考" in explicit)
    if explicit and not (is_legacy_generic_eval and ("curve" in wname or "final" in wname or "r2" in wname)):
        return explicit
    shard_m = re.search(r"shard\s*(\d+/\d+)", detail, re.IGNORECASE)
    stride_m = re.search(r"stride\s*(\d+)", detail, re.IGNORECASE)
    if "r2_backfill" in wname or "backfill_r2" in wname or re.search(r"(^|_)r2(_|\d|$)", wname):
        shard_txt = f"（第 {shard_m.group(1)} 路分片）" if shard_m else ""
        stride_txt = f"每 {stride_m.group(1)} 轮过程点" if stride_m else "中间过程点"
        return f"Plan B R2 补考{shard_txt}：给 {target or '主线模型'} 的{stride_txt}补跑 288 题 TavernBench（network），补齐 R2 成长曲线。"
    if "final" in wname:
        step_m = re.search(r"step\s*(\d+)", detail, re.IGNORECASE) or re.search(r"step[_-]?(\d+)", wname, re.IGNORECASE)
        step_txt = f"（step {step_m.group(1)}）" if step_m else ""
        return f"Plan B 终局全量外考{step_txt}：给 {target or '主线模型'} 跑 37.2 全 6 档（T0～T5 × sample/greedy 双口径）+ R2 288 题，产出正式成绩单。"
    if "curve" in wname:
        idx_m = re.search(r"curve[_-]?(\d+)$", wname)
        shard_txt = (
            f"（第 {shard_m.group(1)} 路并行分片）"
            if shard_m
            else (f"（第 {int(idx_m.group(1)) + 1} 路并行分片）" if idx_m else "")
        )
        stride_txt = f"每隔 {stride_m.group(1)} 轮" if stride_m else "按固定轮次间隔"
        return f"Plan B 过程快考{shard_txt}：{stride_txt}抽考 {target or '主线模型'} 的 37.2 成长曲线（T0/T2/T3/T4 抽签 + R2 288 题），用于绘制连续进步曲线。"
    if kind == "eval" or wname.startswith("eval_"):
        shard_txt = f"（第 {shard_m.group(1)} 路并行分片）" if shard_m else ""
        stride_txt = f"每隔 {stride_m.group(1)} 轮抽考一次，" if stride_m else ""
        return (
            f"正在给 {target or '主线模型'} 跑离线三把尺子外考{shard_txt}："
            f"{stride_txt}考完自动把 R1/R2/R3 成绩汇总到右侧评估页。"
        )
    if "build_r2c" in wname or "library" in wname:
        return "离线构建 Stage 2C 混合标定对手库（规则电脑 + 2B 强策略轨迹），用来给模型提供高强度中后期对手。"
    if "ctrl_4v4" in wname:
        return "跑 18M 无 PFSP 对照实验，验证实力提升是不是来自历史自博弈池。"
    if "ctrl_no_anchor" in wname:
        return "跑 18M 无 KL 锚点对照实验，验证关掉锚点会不会洗掉前期基础选牌能力。"
    if kind == "train":
        return f"礼让式后台训练任务（关联 {target or '实验'}），空闲显卡就绪后自动跑并同步看板。"
    return "实验室空闲显卡上的礼让式后台任务（遇他人用卡自动暂停，空闲后自动续跑）。"


def _render_task_brief_compact(brief: dict[str, str]) -> str:
    tag = html.escape(str(brief.get("tag") or "训练任务"))
    what = html.escape(str(brief.get("what") or "-"))
    why = html.escape(str(brief.get("why") or "-"))
    watch = html.escape(str(brief.get("watch") or "-"))
    src = str(brief.get("source") or "auto")
    src_lbl = "自带摘要" if src == "explicit" else "自动识别"
    return (
        f'<div class="tb-compact" data-source="{html.escape(src)}">'
        f'<div class="tb-c-top"><span class="tb-tag">{tag}</span><span class="tb-src">{html.escape(src_lbl)}</span></div>'
        f'<div class="tb-c-row"><span class="tb-c-lbl">在跑什么</span>{what}</div>'
        f'<div class="tb-c-row"><span class="tb-c-lbl">为什么跑</span>{why}</div>'
        f'<div class="tb-c-row tb-c-watch"><span class="tb-c-lbl">重点看</span>{watch}</div>'
        f'</div>'
    )


def _render_task_brief_panel(
    run_name: str,
    brief: dict[str, str],
    *,
    page_kind: str = "train",
) -> str:
    tag = html.escape(str(brief.get("tag") or "训练任务"))
    what = html.escape(str(brief.get("what") or "-"))
    why = html.escape(str(brief.get("why") or "-"))
    watch = html.escape(str(brief.get("watch") or "-"))
    src = str(brief.get("source") or "auto")
    src_lbl = "新任务自带中文摘要" if src == "explicit" else "自动识别任务说明"
    heading = {
        "eval": "🧭 评估页任务说明卡（一眼看懂）",
        "gpu": "🧭 显卡监控说明卡（一眼看懂）",
    }.get(page_kind, "🧭 任务说明卡（一眼看懂）")
    return (
        f'<section id="task-brief-section" class="tb-panel" data-source="{html.escape(src)}">'
        f'<div class="tb-panel-hd">'
        f'<div class="tb-panel-title"><h2>{html.escape(heading)}</h2>'
        f'<span class="tb-tag">{tag}</span></div>'
        f'<span class="tb-src">{html.escape(src_lbl)}</span>'
        f'</div>'
        f'<div class="tb-grid">'
        f'<div class="tb-item"><div class="tb-k">📌 在跑什么</div><p class="tb-v">{what}</p></div>'
        f'<div class="tb-item"><div class="tb-k">🎯 为什么要跑</div><p class="tb-v">{why}</p></div>'
        f'<div class="tb-item tb-item-watch"><div class="tb-k">👀 重点看这 1～2 个指标</div><p class="tb-v">{watch}</p></div>'
        f'</div>'
        f'</section>'
    )


_TASK_BRIEF_SECTION_RE = re.compile(
    r"""<section\b[^>]*\bid\s*=\s*(?:"task-brief-section"|'task-brief-section')[^>]*>.*?</section>""",
    re.IGNORECASE | re.DOTALL,
)
_BODY_OPEN_RE = re.compile(r"<body\b[^>]*>", re.IGNORECASE)


def _inject_task_brief_into_run_html(html_text: str, data_dir: Path, run_name: str) -> str:
    """Idempotently inject or refresh top-of-page plain-Chinese task guide card in `<run>.html`."""
    try:
        meta = _read_json(data_dir / f"{run_name}.json") or {}
        tail_rows = _load_run_metrics(data_dir, run_name, max_lines=5, max_read_bytes=128 * 1024)
        brief = _infer_task_brief(run_name, meta=meta, metrics_rows=tail_rows, page_kind="train")
        panel_html = _render_task_brief_panel(run_name, brief, page_kind="train")
    except Exception as exc:
        print(f"[dashboard_receiver] Task brief injection skipped for {run_name} (non-fatal): {exc}", flush=True)
        return html_text

    out = html_text
    if 'id="task-brief-style"' not in out and ".tb-panel {" not in out:
        style_tag = f'<style id="task-brief-style">{_TASK_BRIEF_CSS}</style>'
        if "</head>" in out:
            out = out.replace("</head>", f"{style_tag}\n</head>", 1)
        else:
            panel_html = style_tag + panel_html

    # If the uploaded HTML already has a task-brief section (e.g. an auto fallback on a later status push),
    # replace it in-place so the detail page always stays in sync with the canonical saved brief in `<run>.json`.
    if _TASK_BRIEF_SECTION_RE.search(out):
        return _TASK_BRIEF_SECTION_RE.sub(lambda _m: panel_html, out, count=1)

    hdr_end = out.find("</header>")
    if hdr_end != -1:
        pos = hdr_end + len("</header>")
        return out[:pos] + f"\n  {panel_html}" + out[pos:]
    if '<div class="wrap">' in out:
        return out.replace('<div class="wrap">', f'<div class="wrap">\n  {panel_html}', 1)
    body_m = _BODY_OPEN_RE.search(out)
    if body_m:
        pos = body_m.end()
        return out[:pos] + f"\n{panel_html}" + out[pos:]
    return panel_html + out

_GPU_MONITOR_CSS = """
  .gpu-section { margin-bottom:16px; background:#121824; border:1px solid #243044; border-radius:12px; padding:14px; }
  .gpu-sec-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .gpu-sec-title { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  .gpu-sec-title h2 { font-size:15px; margin:0; color:#f8fafc; }
  .gpu-badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:#1e3a5f; color:#7dd3fc; }
  .gpu-sec-right { display:flex; flex-wrap:wrap; align-items:center; gap:12px; }
  .gpu-host { font-size:12px; color:#94a3b8; }
  .gpu-host b { color:#e2e8f0; }
  .gpu-open-link { font-size:12px; font-weight:600; padding:4px 10px; border-radius:7px; background:#1b283d; border:1px solid #2e4363; color:#7dd3fc; text-decoration:none; }
  .gpu-open-link:hover { border-color:#38bdf8; color:#e0f2fe; }
  .gpu-cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-bottom:12px; }
  .gpu-card { background:#161d2b; border:1px solid #242c3c; border-top:3px solid #38bdf8; border-radius:10px; padding:11px 12px; }
  .gpu-card-hd { display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:8px; }
  .gpu-name { font-size:13px; font-weight:700; color:#f8fafc; display:inline-flex; align-items:center; gap:6px; }
  .gpu-dot { display:inline-block; width:8px; height:8px; border-radius:50%; }
  .gpu-hd-right { display:inline-flex; align-items:center; gap:6px; }
  .gpu-util-val { font-size:18px; font-weight:800; color:#f8fafc; }
  .gpu-pill-warn { display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; background:#dc2626; color:#fff; }
  .gpu-metric-row { display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#cbd5e1; margin-top:6px; margin-bottom:4px; }
  .gpu-muted { color:#94a3b8; }
  .gpu-bar { width:100%; height:6px; border-radius:999px; background:#232b3b; overflow:hidden; }
  .gpu-bar-fill { height:100%; border-radius:999px; }
  .gpu-foot { display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#94a3b8; margin-top:9px; padding-top:7px; border-top:1px solid #222a3a; }
  .gpu-foot b { color:#e2e8f0; }
  .gpu-temp-warm { color:#fbbf24; }
  .gpu-temp-hot { color:#f87171; }
  .gpu-wave-card { margin-bottom:12px; background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }
  .gpu-iter-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:10px; }
  .gpu-section .card { background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }
  .gpu-section .card-hd { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }
  .gpu-section .card h3 { font-size:13px; margin:0; color:#cbd5e1; }
  .gpu-section .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; }
  .gpu-section .leg i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }
  .gpu-section svg.chart { width:100%; height:auto; display:block; }
  .gpu-section .empty { padding:28px 12px; text-align:center; color:#64748b; font-size:13px; }
"""


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _safe_int(val: Any, default: int = 0) -> int:
    if not _is_finite(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError, OverflowError):
        return default


def _as_gpu_id(val: Any) -> int | None:
    if not _is_finite(val):
        return None
    try:
        fv = float(val)
        if not fv.is_integer():
            return None
        gid = int(fv)
        return gid if gid >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _gpu_list(obj: Any) -> list[dict[str, Any]]:
    if not isinstance(obj, dict):
        return []
    raw = obj.get("gpus")
    if not isinstance(raw, list):
        return []
    return [g for g in raw if isinstance(g, dict)]


def _gpu_page_href(run_name: str, view_qs: str = "", *, data_dir: Path | None = None) -> str:
    quoted = urllib.parse.quote(run_name, safe="")
    if run_name.endswith(".gpu") or (data_dir is not None and (data_dir / f"{run_name}.gpu.html").is_file()):
        return f"/runs/{quoted}/gpu.html{view_qs}"
    return f"/runs/{quoted}.gpu.html{view_qs}"


def _evals_page_href(run_name: str, view_qs: str = "", *, data_dir: Path | None = None) -> str:
    quoted = urllib.parse.quote(run_name, safe="")
    if run_name.endswith(".evals") or (data_dir is not None and (data_dir / f"{run_name}.evals.html").is_file()):
        return f"/runs/{quoted}/evals.html{view_qs}"
    return f"/runs/{quoted}.evals.html{view_qs}"


def _format_ts_cn(epoch_s: float | None) -> str:
    if not epoch_s:
        return "-"
    try:
        return datetime.fromtimestamp(float(epoch_s), tz=_BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
    except (OSError, OverflowError, ValueError):
        return "-"


def _format_hms_cn(epoch_s: float | None) -> str:
    if not epoch_s:
        return "-"
    try:
        return datetime.fromtimestamp(float(epoch_s), tz=_BEIJING_TZ).strftime("%H:%M:%S")
    except (OSError, OverflowError, ValueError):
        return "-"


def _load_jsonl_tail(
    path: Path,
    *,
    max_lines: int = 360,
    max_read_bytes: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Safely tail-read a JSONL file using bounded FD reads and reverse parsing."""
    if not path.is_file():
        return []
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            seeked = size > max_read_bytes
            if seeked:
                f.seek(size - max_read_bytes)
            raw_bytes = f.read(max_read_bytes)
    except OSError:
        return []
    if seeked:
        nl = raw_bytes.find(b"\n")
        raw_bytes = raw_bytes[nl + 1 :] if nl != -1 else b""
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    out: list[dict[str, Any]] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
                if max_lines > 0 and len(out) >= max_lines:
                    break
        except ValueError:
            continue
    out.reverse()
    return out


def _load_run_metrics(
    data_dir: Path,
    run_name: str,
    *,
    max_lines: int = 1000,
    max_read_bytes: int = 8 * 1024 * 1024,
) -> list[dict[str, Any]]:
    candidates = [
        data_dir / f"{run_name}.metrics.jsonl",
        data_dir / "files" / run_name / "metrics" / "metrics.jsonl",
    ]
    existing: list[tuple[float, Path]] = []
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size > 0:
                existing.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not existing:
        return []
    existing.sort(key=lambda item: item[0], reverse=True)
    return _load_jsonl_tail(existing[0][1], max_lines=max_lines, max_read_bytes=max_read_bytes)


def _load_run_resources(
    data_dir: Path,
    run_name: str,
    *,
    max_samples: int = 360,
    max_read_bytes: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    candidates = [
        data_dir / "files" / run_name / "resources" / "resources.jsonl",
        data_dir / f"{run_name}.resources.jsonl",
    ]
    existing: list[tuple[float, Path]] = []
    for p in candidates:
        try:
            if p.is_file() and p.stat().st_size > 0:
                existing.append((p.stat().st_mtime, p))
        except OSError:
            continue
    existing.sort(key=lambda item: item[0], reverse=True)
    for _, p in existing:
        rows = _load_jsonl_tail(p, max_lines=max_samples, max_read_bytes=max_read_bytes)
        if rows:
            return rows
    return []


def _run_exists(data_dir: Path, run_name: str) -> bool:
    if any(
        p.is_file()
        for p in (
            data_dir / f"{run_name}.json",
            data_dir / f"{run_name}.html",
            data_dir / f"{run_name}.metrics.jsonl",
            data_dir / f"{run_name}.resources.jsonl",
            data_dir / "files" / run_name / "metrics" / "metrics.jsonl",
            data_dir / "files" / run_name / "resources" / "resources.jsonl",
        )
    ):
        return True
    evals_dir = data_dir / "files" / run_name / "evals"
    if evals_dir.is_dir():
        try:
            return any(not p.name.startswith(".") for p in evals_dir.iterdir())
        except OSError:
            return False
    return False


_EMBEDDED_GPU_ID_RE = re.compile(r'data-gpu-id="(\d+)"')


def _parse_status_reason_gpu_ids(status_reason: str) -> list[int]:
    if not status_reason:
        return []
    m = _STATUS_GPU_RE.search(status_reason)
    if not m:
        return []
    return sorted({int(tok.strip()) for tok in m.group(1).split(",") if tok.strip().isdigit()})


def _confirmed_gpu_ids_from_meta(meta: dict[str, Any]) -> list[int] | None:
    """Resolve confirmed GPU allocation with waiting_gpu clearing first and newer status_reason first."""
    if str(meta.get("status") or "").lower() == "waiting_gpu":
        return None
    reason_ids = _parse_status_reason_gpu_ids(str(meta.get("status_reason") or ""))
    if reason_ids:
        return reason_ids
    raw_alloc = meta.get("allocated_gpu_ids")
    if isinstance(raw_alloc, list):
        cleaned = sorted({gid for x in raw_alloc if (gid := _as_gpu_id(x)) is not None})
        if cleaned:
            return cleaned
    return None


def select_task_gpu_ids(
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    resource_samples: Sequence[dict[str, Any]] | None = None,
    *,
    world_size: int | None = None,
    status_reason: str = "",
    explicit_gpu_ids: Sequence[int] | None = None,
) -> list[int]:
    """Standalone occupied-GPU selector matching `autotavern_rl.dashboard.select_task_gpu_ids`."""
    m_rows = metrics_rows or ()
    r_samples = resource_samples or ()
    stats: dict[int, dict[str, Any]] = {}

    def _slot(gid: int) -> dict[str, Any]:
        return stats.setdefault(
            gid,
            {
                "max_foreign_pids": 0.0,
                "max_mem_used_mb": 0.0,
                "max_util": 0.0,
                "has_own_active": False,
                "has_invalid_foreign": False,
                "res_mem": [],
                "res_util": [],
                "met_mem": [],
                "met_util": [],
            },
        )

    for s in r_samples:
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            raw_fp = g.get("foreign_pids")
            fp = float(raw_fp) if _is_finite(raw_fp) else None
            if fp is not None and fp >= 0.0:
                st["max_foreign_pids"] = max(st["max_foreign_pids"], fp)
            elif "foreign_pids" in g and raw_fp is not None:
                st["has_invalid_foreign"] = True
            mv_s: float | None = None
            uv_s: float | None = None
            if _is_finite(g.get("mem_used_mb")):
                mv_s = float(g["mem_used_mb"])
                st["max_mem_used_mb"] = max(st["max_mem_used_mb"], mv_s)
                st["res_mem"].append(mv_s)
            if _is_finite(g.get("util")):
                uv_s = float(g["util"])
                st["max_util"] = max(st["max_util"], uv_s)
                st["res_util"].append(uv_s)
            if fp == 0.0 and ((mv_s is not None and mv_s >= 1024.0) or (uv_s is not None and uv_s > 1.0)):
                st["has_own_active"] = True

    for r in m_rows:
        if not isinstance(r, dict):
            continue
        for g in _gpu_list(r.get("resources")):
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            raw_fp_m = g.get("foreign_pids_max")
            fp_m = float(raw_fp_m) if _is_finite(raw_fp_m) else None
            if fp_m is not None and fp_m >= 0.0:
                st["max_foreign_pids"] = max(st["max_foreign_pids"], fp_m)
            elif "foreign_pids_max" in g and raw_fp_m is not None:
                st["has_invalid_foreign"] = True
            row_mem_max = 0.0
            for mk in ("mem_used_mb_max", "mem_used_mb_mean"):
                if _is_finite(g.get(mk)):
                    mv = float(g[mk])
                    row_mem_max = max(row_mem_max, mv)
                    st["max_mem_used_mb"] = max(st["max_mem_used_mb"], mv)
            if _is_finite(g.get("mem_used_mb_mean")):
                st["met_mem"].append(float(g["mem_used_mb_mean"]))
            row_util_max = 0.0
            for uk in ("util_max", "util_mean"):
                if _is_finite(g.get(uk)):
                    uv = float(g[uk])
                    row_util_max = max(row_util_max, uv)
                    st["max_util"] = max(st["max_util"], uv)
            if _is_finite(g.get("util_mean")):
                st["met_util"].append(float(g["util_mean"]))
            if fp_m == 0.0 and (row_mem_max >= 1024.0 or row_util_max > 1.0):
                st["has_own_active"] = True

    observed = set(stats.keys())
    if not observed:
        return []

    if explicit_gpu_ids is not None:
        matched = sorted({gid for x in explicit_gpu_ids if (gid := _as_gpu_id(x)) is not None and gid in observed})
        if matched:
            return matched

    parsed_reason = [gid for gid in _parse_status_reason_gpu_ids(status_reason) if gid in observed]
    if parsed_reason:
        return parsed_reason

    eff_ws: int | None = None
    if _is_finite(world_size):
        ws_val = _safe_int(world_size, 0)
        if ws_val > 0:
            eff_ws = ws_val
    if eff_ws is None:
        for r in reversed(m_rows):
            if isinstance(r, dict) and _is_finite(r.get("world_size")):
                ws_val = _safe_int(r["world_size"], 0)
                if ws_val > 0:
                    eff_ws = ws_val
                    break

    def _is_active(gid: int) -> bool:
        st = stats[gid]
        return st["max_mem_used_mb"] >= 1024.0 or st["max_util"] > 1.0

    def _gpu_score(gid: int) -> tuple[bool, float, int]:
        st = stats[gid]
        mem_vals = st["res_mem"] or st["met_mem"]
        util_vals = st["res_util"] or st["met_util"]
        mean_mem = (sum(mem_vals) / len(mem_vals)) if mem_vals else 0.0
        mean_util = (sum(util_vals) / len(util_vals)) if util_vals else 0.0
        return (
            st["max_mem_used_mb"] >= 1024.0,
            mean_mem + 20.0 * mean_util,
            -gid,
        )

    # Heuristic fallback: prefer active GPUs with zero foreign PIDs; fill remaining slots from
    # cards that were active with explicit foreign_pids == 0 on other samples (transient overlap).
    strict_own = [
        g
        for g in observed
        if stats[g]["max_foreign_pids"] == 0.0 and not stats[g]["has_invalid_foreign"] and _is_active(g)
    ]
    shared_own = [
        g
        for g in observed
        if (stats[g]["max_foreign_pids"] > 0.0 or stats[g]["has_invalid_foreign"]) and stats[g]["has_own_active"]
    ]
    if not strict_own and not shared_own:
        return []

    ranked_strict = sorted(strict_own, key=_gpu_score, reverse=True)
    ranked_shared = sorted(shared_own, key=_gpu_score, reverse=True)
    if eff_ws is not None:
        chosen = ranked_strict[:eff_ws]
        if len(chosen) < eff_ws:
            chosen.extend(ranked_shared[: eff_ws - len(chosen)])
        return sorted(chosen)
    return sorted(ranked_strict + ranked_shared)


def _compute_gpu_summary(
    task_gpu_ids: Sequence[int],
    metrics_rows: Sequence[dict[str, Any]],
    resource_samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    empty = {
        "gpu_ids": [],
        "gpu_util_mean": None,
        "gpu_util_max": None,
        "gpu_mem_used_gb": None,
        "gpu_mem_total_gb": None,
        "gpu_power_w_mean": None,
        "gpu_temp_c_max": None,
    }
    if not task_gpu_ids:
        return empty
    wanted = set(task_gpu_ids)
    matched_samples: list[list[dict[str, Any]]] = []
    for s in resource_samples:
        gs = [g for g in _gpu_list(s) if _as_gpu_id(g.get("id")) in wanted]
        if gs:
            matched_samples.append(gs)
    if matched_samples:
        recent = matched_samples[-6:]
        latest = matched_samples[-1]
        utils = [float(g["util"]) for gs in recent for g in gs if _is_finite(g.get("util"))]
        powers = [float(g["power_w"]) for gs in recent for g in gs if _is_finite(g.get("power_w"))]
        temps = [float(g["temp_c"]) for gs in recent for g in gs if _is_finite(g.get("temp_c"))]
        mem_used = [float(g["mem_used_mb"]) / 1024.0 for g in latest if _is_finite(g.get("mem_used_mb"))]
        mem_tot = [float(g["mem_total_mb"]) / 1024.0 for g in latest if _is_finite(g.get("mem_total_mb"))]
        return {
            "gpu_ids": list(task_gpu_ids),
            "gpu_util_mean": round(sum(utils) / len(utils), 1) if utils else None,
            "gpu_util_max": round(max(utils), 1) if utils else None,
            "gpu_mem_used_gb": round(sum(mem_used) / len(mem_used), 2) if mem_used else None,
            "gpu_mem_total_gb": round(sum(mem_tot) / len(mem_tot), 2) if mem_tot else None,
            "gpu_power_w_mean": round(sum(powers) / len(powers), 1) if powers else None,
            "gpu_temp_c_max": round(max(temps), 1) if temps else None,
        }
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        gs = [g for g in _gpu_list(res) if _as_gpu_id(g.get("id")) in wanted]
        if not gs:
            continue
        u_mean = [float(g["util_mean"]) for g in gs if _is_finite(g.get("util_mean"))]
        u_max = [float(g["util_max"]) for g in gs if _is_finite(g.get("util_max"))]
        m_used = [
            float(g["mem_used_mb_max"] if _is_finite(g.get("mem_used_mb_max")) else g["mem_used_mb_mean"]) / 1024.0
            for g in gs
            if _is_finite(g.get("mem_used_mb_max")) or _is_finite(g.get("mem_used_mb_mean"))
        ]
        m_tot = [
            float(g["mem_total_mb_mean"] if _is_finite(g.get("mem_total_mb_mean")) else g["mem_total_mb_max"]) / 1024.0
            for g in gs
            if _is_finite(g.get("mem_total_mb_mean")) or _is_finite(g.get("mem_total_mb_max"))
        ]
        p_mean = [float(g["power_w_mean"]) for g in gs if _is_finite(g.get("power_w_mean"))]
        t_max = [float(g["temp_c_max"]) for g in gs if _is_finite(g.get("temp_c_max"))]
        return {
            "gpu_ids": list(task_gpu_ids),
            "gpu_util_mean": round(sum(u_mean) / len(u_mean), 1) if u_mean else None,
            "gpu_util_max": round(max(u_max), 1) if u_max else None,
            "gpu_mem_used_gb": round(sum(m_used) / len(m_used), 2) if m_used else None,
            "gpu_mem_total_gb": round(sum(m_tot) / len(m_tot), 2) if m_tot else None,
            "gpu_power_w_mean": round(sum(p_mean) / len(p_mean), 1) if p_mean else None,
            "gpu_temp_c_max": round(max(t_max), 1) if t_max else None,
        }
    return empty


def _svg_line_chart(
    title: str,
    xs: Sequence[float],
    series: Sequence[tuple[str, Sequence[float | None], str]],
    *,
    y_min: float | None = None,
    y_max: float | None = None,
    target_y: float | None = None,
    target_label: str = "",
    ref_lines: Sequence[tuple[float, str, str]] = (),
    x_prefix: str = "iter ",
    val_fmt: str = ".1f",
    unit: str = "",
    card_attr: str = "",
    empty_text: str = "Waiting for metrics...",
    hint: str = "",
    help_key: str = "",
    width: int = 560,
    height: int = 220,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 16, 20, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    help_html = _help_dot(help_key) if help_key else ""
    hint_html = f'<div class="chart-hint">{html.escape(hint)}</div>' if hint else ""

    all_refs: list[tuple[float, str, str]] = []
    if target_y is not None and _is_finite(target_y):
        all_refs.append((float(target_y), target_label or f"target {target_y}", "#22c55e"))
    for ry, rlbl, rcol in ref_lines:
        if _is_finite(ry):
            all_refs.append((float(ry), rlbl, rcol))

    finite_xs = [float(x) for x in xs if _is_finite(x)]
    all_ys = [float(v) for _, ys, _ in series for x, v in zip(xs, ys) if _is_finite(x) and _is_finite(v)]
    if all_ys:
        for ry, _, _ in all_refs:
            all_ys.append(ry)
    if not finite_xs or not all_ys:
        return (
            f'<div class="card"{card_attr}><div class="card-hd"><span class="card-title-row"><h3>{html.escape(title)}</h3>{help_html}</span></div>'
            f'{hint_html}<div class="empty">{html.escape(empty_text)}</div></div>'
        )
    lo = min(all_ys) if y_min is None else y_min
    hi = max(all_ys) if y_max is None else y_max
    if hi <= lo:
        hi = lo + 1.0
    y_span = hi - lo
    if not math.isfinite(y_span) or y_span <= 0.0:
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )
    margin = y_span * 0.08
    if y_min is None:
        lo -= margin
    if y_max is None:
        hi += margin
    y_span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(y_span) and y_span > 0.0):
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )
    x_lo, x_hi = min(finite_xs), max(finite_xs)
    is_single_x = x_hi <= x_lo
    if is_single_x:
        x_hi = x_lo + 1.0
    x_span = x_hi - x_lo
    if not math.isfinite(x_span) or x_span <= 0.0:
        return (
            f'<div class="card"{card_attr}><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )

    def px(x: float) -> float:
        if is_single_x:
            return pad_l + 0.5 * plot_w
        return pad_l + (x - x_lo) / x_span * plot_w

    def py(y: float) -> float:
        clamped = min(max(y, lo), hi)
        return pad_t + (1.0 - (clamped - lo) / y_span) * plot_h

    grid_svg: list[str] = []
    for k in range(5):
        frac = k / 4.0
        yv = lo + y_span * (1.0 - frac)
        gy = pad_t + frac * plot_h
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="10">{yv:.1f}{html.escape(unit)}</text>'
        )
    if is_single_x:
        x_ticks: tuple[float, ...] = (x_lo,)
    else:
        raw_ticks = (x_lo, x_lo + x_span * 0.5, x_hi)
        dedup_ticks: list[float] = []
        seen_lbl: set[int] = set()
        for xv in raw_ticks:
            iv = int(round(xv))
            if iv not in seen_lbl:
                seen_lbl.add(iv)
                dedup_ticks.append(xv)
        x_ticks = tuple(dedup_ticks) if dedup_ticks else (x_lo,)
    for ti, xv in enumerate(x_ticks):
        gx = px(xv)
        anchor = "middle" if len(x_ticks) == 1 else ("start" if ti == 0 else ("end" if ti == len(x_ticks) - 1 else "middle"))
        grid_svg.append(
            f'<text x="{gx:.1f}" y="{height - 8}" text-anchor="{anchor}" '
            f'fill="#9aa4b2" font-size="10">{html.escape(x_prefix)}{int(round(xv))}</text>'
        )

    target_parts: list[str] = []
    placed_right_ys: list[float] = []
    for ry, rlbl, rcol in all_refs:
        if lo <= ry <= hi:
            ty = py(ry)
            lbl = html.escape(rlbl)
            below = False
            if rlbl.startswith("below:"):
                below = True
                lbl = html.escape(rlbl[len("below:") :])
            text_y = ty + 11.0 if (below or ty < pad_t + 14.0) else ty - 4.0
            tx = width - pad_r - 4
            t_anchor = "end"
            if any(abs(text_y - prev_y) < 12.0 for prev_y in placed_right_ys):
                alt_y = ty + 11.0 if text_y < ty else ty - 4.0
                if all(abs(alt_y - prev_y) >= 12.0 for prev_y in placed_right_ys) and (pad_t + 10.0 <= alt_y <= height - pad_b + 2.0):
                    text_y = alt_y
                    placed_right_ys.append(text_y)
                else:
                    tx = pad_l + 4
                    t_anchor = "start"
            else:
                placed_right_ys.append(text_y)
            target_parts.append(
                f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
                f'stroke="{rcol}" stroke-width="1.2" stroke-dasharray="5,4"/>'
                f'<text x="{tx}" y="{text_y:.1f}" text-anchor="{t_anchor}" '
                f'fill="{rcol}" font-size="10">{lbl}</text>'
            )
    target_svg = "".join(target_parts)

    paths_svg: list[str] = []
    legend_parts: list[str] = []
    for name, ys, color in series:
        valid_pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if _is_finite(x) and _is_finite(y)]
        pts = [f"{px(x):.1f},{py(y):.1f}" for x, y in valid_pairs]
        if len(pts) == 1:
            cx, cy = pts[0].split(",")
            paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{color}"/>')
        elif len(pts) > 1:
            paths_svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" points="{" ".join(pts)}"/>'
            )
            if len(pts) <= 24:
                for pt in pts:
                    cx, cy = pt.split(",")
                    paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="2.8" fill="{color}"/>')
            else:
                lx, ly = pts[-1].split(",")
                paths_svg.append(f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/>')
        last_val = f"{valid_pairs[-1][1]:{val_fmt}}{unit}" if valid_pairs else "-"
        legend_parts.append(
            f'<span class="leg"><i style="background:{color}"></i>'
            f'{html.escape(name)}: <b>{html.escape(last_val)}</b></span>'
        )
    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">'
        f'{"".join(grid_svg)}{target_svg}{"".join(paths_svg)}</svg>'
    )
    return (
        f'<div class="card"{card_attr}><div class="card-hd"><span class="card-title-row"><h3>{html.escape(title)}</h3>{help_html}</span>'
        f'<div class="legend">{"".join(legend_parts)}</div></div>{hint_html}{svg}</div>'
    )


def _svg_gpu_waveform(
    samples: Sequence[dict[str, Any]],
    task_gpu_ids: Sequence[int],
    *,
    max_points: int = 180,
) -> str:
    wanted = set(task_gpu_ids)
    filtered: list[tuple[float, dict[int, float]]] = []
    for s in samples:
        if not isinstance(s, dict) or not _is_finite(s.get("t")):
            continue
        gpu_map: dict[int, float] = {}
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid in wanted and _is_finite(g.get("util")):
                gpu_map[gid] = float(g["util"])
        if gpu_map:
            filtered.append((float(s["t"]), gpu_map))
    if not filtered:
        return ""
    filtered = filtered[-max_points:]

    width, height = 920, 220
    pad_l, pad_r, pad_t, pad_b = 48, 18, 18, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    ts = [t for t, _ in filtered]
    t_lo, t_hi = ts[0], ts[-1]
    if t_hi <= t_lo:
        t_hi = t_lo + 1.0

    def px(t: float) -> float:
        return pad_l + (t - t_lo) / (t_hi - t_lo) * plot_w

    def py(y: float) -> float:
        clamped = min(max(y, 0.0), 100.0)
        return pad_t + (1.0 - clamped / 100.0) * plot_h

    grid_svg: list[str] = []
    for pct in (100, 75, 50, 25, 0):
        gy = py(float(pct))
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="10">{pct}%</text>'
        )

    n_pts = len(ts)
    if n_pts == 1:
        tick_idxs = [0]
    else:
        n_ticks = min(5, n_pts)
        tick_idxs = sorted({int(round(i * (n_pts - 1) / (n_ticks - 1))) for i in range(n_ticks)})
    for idx in tick_idxs:
        tv = ts[idx]
        gx = px(tv)
        anchor = "start" if idx == 0 else ("end" if idx == n_pts - 1 else "middle")
        grid_svg.append(
            f'<text x="{gx:.1f}" y="{height - 8}" text-anchor="{anchor}" '
            f'fill="#9aa4b2" font-size="10">{html.escape(_format_hms_cn(tv))}</text>'
        )

    paths_svg: list[str] = []
    legend_parts: list[str] = []
    for idx, gid in enumerate(task_gpu_ids):
        color = _GPU_COLORS[idx % len(_GPU_COLORS)]
        pairs = [(t, gm[gid]) for t, gm in filtered if gid in gm]
        pts = [f"{px(t):.1f},{py(u):.1f}" for t, u in pairs]
        if len(pts) == 1:
            cx, cy = pts[0].split(",")
            paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{color}"/>')
        elif len(pts) > 1:
            paths_svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.8" '
                f'stroke-linejoin="round" points="{" ".join(pts)}"/>'
            )
            lx, ly = pts[-1].split(",")
            paths_svg.append(f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/>')
        last_u = f"{pairs[-1][1]:.0f}%" if pairs else "-"
        legend_parts.append(
            f'<span class="leg"><i style="background:{color}"></i>'
            f'GPU {gid}: <b>{last_u}</b></span>'
        )

    span_min = max(0.0, (ts[-1] - ts[0]) / 60.0)
    subtitle = f"10s GPU Utilization Waveform (last {len(filtered)} samples · {span_min:.1f} min, CST)"
    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(subtitle)}">'
        f'{"".join(grid_svg)}{"".join(paths_svg)}</svg>'
    )
    return (
        f'<div class="card gpu-wave-card"><div class="card-hd">'
        f'<h3>{html.escape(subtitle)}</h3>'
        f'<div class="legend">{"".join(legend_parts)}</div></div>{svg}</div>'
    )


def _render_gpu_monitor_section(
    run_name: str,
    task_gpu_ids: Sequence[int],
    metrics_rows: Sequence[dict[str, Any]],
    resource_samples: Sequence[dict[str, Any]],
    *,
    view_qs: str = "",
    show_standalone_link: bool = True,
    data_dir: Path | None = None,
) -> str:
    if not task_gpu_ids:
        return ""
    wanted = set(task_gpu_ids)

    per_gpu_res: dict[int, list[dict[str, Any]]] = {gid: [] for gid in task_gpu_ids}
    for s in resource_samples[-180:]:
        for g in _gpu_list(s):
            gid = _as_gpu_id(g.get("id"))
            if gid in per_gpu_res:
                per_gpu_res[gid].append(g)

    latest_met_gpu: dict[int, dict[str, Any]] = {}
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        for g in _gpu_list(res):
            gid = _as_gpu_id(g.get("id"))
            if gid in wanted and gid not in latest_met_gpu:
                latest_met_gpu[gid] = g
        if len(latest_met_gpu) == len(wanted):
            break

    host_cpu: float | None = None
    host_rss: float | None = None
    host_disk: float | None = None
    for s in reversed(resource_samples):
        if not isinstance(s, dict):
            continue
        if host_cpu is None and _is_finite(s.get("cpu_pct")):
            host_cpu = float(s["cpu_pct"])
        if host_rss is None and _is_finite(s.get("rss_gb")):
            host_rss = float(s["rss_gb"])
        if host_disk is None and _is_finite(s.get("disk_free_gb")):
            host_disk = float(s["disk_free_gb"])
        if host_cpu is not None and host_rss is not None and host_disk is not None:
            break
    if host_cpu is None or host_rss is None or host_disk is None:
        for r in reversed(metrics_rows):
            res = r.get("resources") if isinstance(r, dict) else None
            if not isinstance(res, dict):
                continue
            if host_cpu is None and _is_finite(res.get("cpu_pct_mean")):
                host_cpu = float(res["cpu_pct_mean"])
            if host_rss is None and _is_finite(res.get("rss_gb_max")):
                host_rss = float(res["rss_gb_max"])
            if host_disk is None and _is_finite(res.get("disk_free_gb_min")):
                host_disk = float(res["disk_free_gb_min"])
            break

    host_bits: list[str] = []
    if host_cpu is not None:
        host_bits.append(f"CPU <b>{host_cpu:.0f}%</b>")
    if host_rss is not None:
        host_bits.append(f"RSS <b>{host_rss:.2f} GB</b>")
    if host_disk is not None:
        host_bits.append(f"Disk Free <b>{host_disk:.1f} GB</b>")
    host_html = f'<div class="gpu-host">{" · ".join(host_bits)}</div>' if host_bits else ""

    gpu_cards: list[str] = []
    for idx, gid in enumerate(task_gpu_ids):
        color = _GPU_COLORS[idx % len(_GPU_COLORS)]
        gs = per_gpu_res[gid]
        mg = latest_met_gpu.get(gid)

        util_latest: float | None = None
        util_mean: float | None = None
        util_peak: float | None = None
        mem_used_gb: float | None = None
        mem_tot_gb: float | None = None
        power_latest: float | None = None
        power_peak: float | None = None
        temp_latest: float | None = None
        foreign_pids: int = 0

        if gs:
            recent = gs[-18:]
            u_vals = [float(x["util"]) for x in recent if _is_finite(x.get("util"))]
            p_vals = [float(x["power_w"]) for x in recent if _is_finite(x.get("power_w"))]
            t_vals = [float(x["temp_c"]) for x in recent if _is_finite(x.get("temp_c"))]
            m_used_vals = [float(x["mem_used_mb"]) / 1024.0 for x in gs[-6:] if _is_finite(x.get("mem_used_mb"))]
            m_tot_vals = [float(x["mem_total_mb"]) / 1024.0 for x in gs[-6:] if _is_finite(x.get("mem_total_mb"))]
            fp_vals = [int(float(x["foreign_pids"])) for x in gs[-3:] if _is_finite(x.get("foreign_pids"))]
            if u_vals:
                util_latest = u_vals[-1]
                util_mean = sum(u_vals) / len(u_vals)
                util_peak = max(u_vals)
            if m_used_vals:
                mem_used_gb = m_used_vals[-1]
            if m_tot_vals:
                mem_tot_gb = m_tot_vals[-1]
            if p_vals:
                power_latest = p_vals[-1]
                power_peak = max(p_vals)
            if t_vals:
                temp_latest = t_vals[-1]
            if fp_vals:
                foreign_pids = max(fp_vals)
        elif mg:
            if _is_finite(mg.get("util_mean")):
                util_latest = float(mg["util_mean"])
                util_mean = util_latest
            if _is_finite(mg.get("util_max")):
                util_peak = float(mg["util_max"])
            if _is_finite(mg.get("mem_used_mb_max")):
                mem_used_gb = float(mg["mem_used_mb_max"]) / 1024.0
            elif _is_finite(mg.get("mem_used_mb_mean")):
                mem_used_gb = float(mg["mem_used_mb_mean"]) / 1024.0
            if _is_finite(mg.get("mem_total_mb_mean")):
                mem_tot_gb = float(mg["mem_total_mb_mean"]) / 1024.0
            if _is_finite(mg.get("power_w_mean")):
                power_latest = float(mg["power_w_mean"])
            if _is_finite(mg.get("power_w_max")):
                power_peak = float(mg["power_w_max"])
            if _is_finite(mg.get("temp_c_max")):
                temp_latest = float(mg["temp_c_max"])
            elif _is_finite(mg.get("temp_c_mean")):
                temp_latest = float(mg["temp_c_mean"])
            if _is_finite(mg.get("foreign_pids_max")):
                foreign_pids = int(float(mg["foreign_pids_max"]))

        u_pct = min(max(util_latest or 0.0, 0.0), 100.0)
        u_str = f"{util_latest:.0f}%" if util_latest is not None else "-"
        u_sub_parts = []
        if util_mean is not None:
            u_sub_parts.append(f"avg {util_mean:.0f}%")
        if util_peak is not None:
            u_sub_parts.append(f"peak {util_peak:.0f}%")
        u_sub = " · ".join(u_sub_parts) if u_sub_parts else "-"

        if mem_used_gb is not None and mem_tot_gb and mem_tot_gb > 0:
            vram_pct = min(max(mem_used_gb / mem_tot_gb * 100.0, 0.0), 100.0)
            vram_str = f"{mem_used_gb:.1f} / {mem_tot_gb:.1f} GB ({vram_pct:.1f}%)"
        elif mem_used_gb is not None:
            vram_pct = 0.0
            vram_str = f"{mem_used_gb:.1f} GB"
        else:
            vram_pct = 0.0
            vram_str = "-"
        vram_bar_color = "#ef4444" if vram_pct >= 90.0 else ("#f59e0b" if vram_pct >= 75.0 else "#a78bfa")

        if power_latest is not None and power_peak is not None:
            pwr_str = f"{power_latest:.0f}W (peak {power_peak:.0f}W)"
        elif power_latest is not None:
            pwr_str = f"{power_latest:.0f}W"
        else:
            pwr_str = "-"

        if temp_latest is not None:
            temp_cls = "gpu-temp-hot" if temp_latest >= 82.0 else ("gpu-temp-warm" if temp_latest >= 72.0 else "")
            temp_str = f'<span class="{temp_cls}">{temp_latest:.0f}°C</span>'
        else:
            temp_str = "-"

        warn_pill = (
            f'<span class="gpu-pill-warn">外来进程 {foreign_pids}</span>'
            if foreign_pids > 0
            else ""
        )
        gpu_cards.append(
            f'<div class="gpu-card" data-gpu-id="{gid}" style="border-top-color:{color}">'
            f'<div class="gpu-card-hd">'
            f'<span class="gpu-name"><i class="gpu-dot" style="background:{color}"></i>GPU {gid}</span>'
            f'<span class="gpu-hd-right">{warn_pill}<span class="gpu-util-val">{u_str}</span></span>'
            f'</div>'
            f'<div class="gpu-metric-row"><span>Util</span><span class="gpu-muted">{html.escape(u_sub)}</span></div>'
            f'<div class="gpu-bar"><div class="gpu-bar-fill" style="width:{u_pct:.1f}%;background:{color}"></div></div>'
            f'<div class="gpu-metric-row"><span>VRAM</span><span class="gpu-muted">{html.escape(vram_str)}</span></div>'
            f'<div class="gpu-bar"><div class="gpu-bar-fill" style="width:{vram_pct:.1f}%;background:{vram_bar_color}"></div></div>'
            f'<div class="gpu-foot"><span>Power <b>{html.escape(pwr_str)}</b></span><span>Temp <b>{temp_str}</b></span></div>'
            f'</div>'
        )

    wave_html = _svg_gpu_waveform(resource_samples, task_gpu_ids)

    iter_xs: list[float] = []
    it_u_mean: list[float | None] = []
    it_u_max: list[float | None] = []
    it_m_mean: list[float | None] = []
    it_m_max: list[float | None] = []
    it_p_mean: list[float | None] = []
    it_p_max: list[float | None] = []
    it_t_mean: list[float | None] = []
    it_t_max: list[float | None] = []
    for idx, r in enumerate(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        gs = [g for g in _gpu_list(res) if _as_gpu_id(g.get("id")) in wanted]
        if not gs:
            continue
        iter_xs.append(float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1))
        um = [float(g["util_mean"]) for g in gs if _is_finite(g.get("util_mean"))]
        ux = [float(g["util_max"]) for g in gs if _is_finite(g.get("util_max"))]
        mm = [float(g["mem_used_mb_mean"]) / 1024.0 for g in gs if _is_finite(g.get("mem_used_mb_mean"))]
        mx = [float(g["mem_used_mb_max"]) / 1024.0 for g in gs if _is_finite(g.get("mem_used_mb_max"))]
        pm = [float(g["power_w_mean"]) for g in gs if _is_finite(g.get("power_w_mean"))]
        px_v = [float(g["power_w_max"]) for g in gs if _is_finite(g.get("power_w_max"))]
        tm = [float(g["temp_c_mean"]) for g in gs if _is_finite(g.get("temp_c_mean"))]
        tx = [float(g["temp_c_max"]) for g in gs if _is_finite(g.get("temp_c_max"))]
        it_u_mean.append(sum(um) / len(um) if um else None)
        it_u_max.append(max(ux) if ux else None)
        it_m_mean.append(sum(mm) / len(mm) if mm else None)
        it_m_max.append(max(mx) if mx else None)
        it_p_mean.append(sum(pm) / len(pm) if pm else None)
        it_p_max.append(max(px_v) if px_v else None)
        it_t_mean.append(sum(tm) / len(tm) if tm else None)
        it_t_max.append(max(tx) if tx else None)

    iter_charts: list[str] = []
    if iter_xs:
        iter_charts = [
            _svg_line_chart(
                "Occupied GPU Utilization per Iteration (%)",
                iter_xs,
                [("mean %", it_u_mean, "#38bdf8"), ("peak %", it_u_max, "#4ade80")],
                y_min=0.0,
                y_max=100.0,
                unit="%",
            ),
            _svg_line_chart(
                "Occupied GPU VRAM per Iteration (GB)",
                iter_xs,
                [("mean GB", it_m_mean, "#a78bfa"), ("peak GB", it_m_max, "#f472b6")],
                y_min=0.0,
                unit=" GB",
            ),
            _svg_line_chart(
                "Occupied GPU Power per Iteration (W)",
                iter_xs,
                [("mean W", it_p_mean, "#fbbf24"), ("peak W", it_p_max, "#fb923c")],
                y_min=0.0,
                unit="W",
            ),
            _svg_line_chart(
                "Occupied GPU Temperature per Iteration (°C)",
                iter_xs,
                [("mean °C", it_t_mean, "#22d3ee"), ("peak °C", it_t_max, "#f87171")],
                y_min=0.0,
                unit="°C",
            ),
        ]
    iter_grid_html = f'<div class="gpu-iter-grid">{"".join(iter_charts)}</div>' if iter_charts else ""

    gpu_list_label = ", ".join(f"#{gid}" for gid in task_gpu_ids)
    gpu_href = _gpu_page_href(run_name, view_qs, data_dir=data_dir)
    standalone_btn = (
        f'<a class="gpu-open-link" href="{html.escape(gpu_href)}">独立 GPU 实时页 &rarr;</a>'
        if show_standalone_link
        else ""
    )
    return (
        f'<section id="gpu-monitor-section" class="gpu-section">'
        f'<div class="gpu-sec-hd">'
        f'<div class="gpu-sec-title"><h2>Occupied GPU Monitor{_help_dot("gpu_monitor")}</h2>'
        f'<span class="cn-sec-sub">本任务占用显卡实时监控</span>'
        f'<span class="gpu-badge">{len(task_gpu_ids)} GPUs: {html.escape(gpu_list_label)}</span></div>'
        f'<div class="gpu-sec-right">{host_html}{standalone_btn}</div>'
        f'</div>'
        f'<div class="gpu-cards">{"".join(gpu_cards)}</div>'
        f'{wave_html}'
        f'{iter_grid_html}'
        f'</section>'
    )


def _inject_gpu_into_legacy_html(
    html_text: str,
    data_dir: Path,
    run_name: str,
    view_qs: str = "",
) -> str:
    """Dynamically inject or upgrade occupied-GPU visualization in `<run>.html` without duplicating."""
    has_existing = 'id="gpu-monitor-section"' in html_text
    embedded_gpu_ids: set[int] = set()
    if has_existing:
        marker = 'id="gpu-monitor-section"'
        id_pos = html_text.find(marker)
        sec_start = html_text.rfind("<section", 0, id_pos)
        open_end = html_text.find(">", sec_start) if sec_start != -1 else -1
        sec_end = html_text.find("</section>", id_pos)
        if sec_start == -1 or open_end == -1 or id_pos > open_end or sec_end == -1:
            return html_text
        existing_block = html_text[sec_start : sec_end + len("</section>")]
        embedded_gpu_ids = {int(m.group(1)) for m in _EMBEDDED_GPU_ID_RE.finditer(existing_block)}
        if not embedded_gpu_ids:
            # Custom/stubbed section without data-gpu-id cards; leave untouched
            return html_text
    try:
        meta = _read_json(data_dir / f"{run_name}.json") or {}
        metrics_rows = _load_run_metrics(data_dir, run_name)
        resource_samples = _load_run_resources(data_dir, run_name)
        is_waiting = str(meta.get("status") or "").lower() == "waiting_gpu"
        confirmed_ids = _confirmed_gpu_ids_from_meta(meta)
        selector_reason = "" if is_waiting else str(meta.get("status_reason") or "")
        task_gpu_ids = select_task_gpu_ids(
            metrics_rows,
            resource_samples,
            world_size=meta.get("world_size"),
            status_reason=selector_reason,
            explicit_gpu_ids=confirmed_ids,
        )
        if not task_gpu_ids:
            return html_text
        if has_existing:
            confirmed_changed = confirmed_ids is not None and set(task_gpu_ids) != embedded_gpu_ids
            recovered_missing = len(task_gpu_ids) > len(embedded_gpu_ids)
            if not confirmed_changed and not recovered_missing:
                return html_text

        section_html = _render_gpu_monitor_section(
            run_name,
            task_gpu_ids,
            metrics_rows,
            resource_samples,
            view_qs=view_qs,
            show_standalone_link=True,
            data_dir=data_dir,
        )
    except Exception as exc:
        print(f"[dashboard_receiver] GPU injection skipped for {run_name} (non-fatal): {exc}", flush=True)
        return html_text

    if has_existing:
        replaced = _replace_section_by_id(html_text, "gpu-monitor-section", section_html)
        if replaced is None:
            return html_text
        if ".gpu-section" not in replaced and 'id="gpu-monitor-style"' not in replaced:
            style_tag = f'<style id="gpu-monitor-style">{_GPU_MONITOR_CSS}</style>'
            if "</head>" in replaced:
                replaced = replaced.replace("</head>", f"{style_tag}\n</head>", 1)
            else:
                replaced = style_tag + replaced
        return replaced

    out = html_text
    if 'id="gpu-monitor-style"' not in out:
        style_tag = f'<style id="gpu-monitor-style">{_GPU_MONITOR_CSS}</style>'
        if "</head>" in out:
            out = out.replace("</head>", f"{style_tag}\n</head>", 1)
        else:
            section_html = style_tag + section_html

    gpu_href = _gpu_page_href(run_name, view_qs, data_dir=data_dir)
    quoted_run = urllib.parse.quote(run_name, safe="")
    if (
        f"{quoted_run}.gpu.html" not in out
        and f"{run_name}.gpu.html" not in out
        and f"{quoted_run}/gpu.html" not in out
    ):
        meta_idx = out.find('<div class="meta">')
        if meta_idx != -1:
            end_div = out.find("</div>", meta_idx)
            if end_div != -1:
                link_html = f' | <a href="{html.escape(gpu_href)}">GPU 实时监控</a>'
                out = out[:end_div] + link_html + out[end_div:]

    if '<section class="grid">' in out:
        out = out.replace('<section class="grid">', f'{section_html}\n  <section class="grid">', 1)
    elif "</body>" in out:
        out = out.replace("</body>", f"{section_html}\n</body>", 1)
    else:
        out = out + section_html
    return out


def render_gpu_page_html(data_dir: Path, run_name: str, view_qs: str = "") -> bytes:
    """Render dedicated 15s auto-refresh GPU monitoring page for `/runs/<run>.gpu.html`."""
    meta = _read_json(data_dir / f"{run_name}.json") or {}
    metrics_rows = _load_run_metrics(data_dir, run_name)
    resource_samples = _load_run_resources(data_dir, run_name)
    is_waiting = str(meta.get("status") or "").lower() == "waiting_gpu"
    confirmed_ids = _confirmed_gpu_ids_from_meta(meta)
    selector_reason = "" if is_waiting else str(meta.get("status_reason") or "")
    task_gpu_ids = select_task_gpu_ids(
        metrics_rows,
        resource_samples,
        world_size=meta.get("world_size"),
        status_reason=selector_reason,
        explicit_gpu_ids=confirmed_ids,
    )

    latest_ts: float | None = None
    for s in reversed(resource_samples):
        if _is_finite(s.get("t")):
            latest_ts = float(s["t"])
            break
    updated_cn = _format_ts_cn(latest_ts) if latest_ts else str(meta.get("updated_at_cn") or "-")
    status = str(meta.get("status") or ("running" if (metrics_rows or resource_samples) else "unknown")).upper()
    reason = str(meta.get("status_reason") or "")
    iteration = _safe_int(meta.get("iteration"), len(metrics_rows))

    quoted_run = urllib.parse.quote(run_name, safe="")
    dash_href = f"/runs/{quoted_run}.html{view_qs}"
    index_href = f"/{view_qs}"

    if task_gpu_ids:
        body_section = _render_gpu_monitor_section(
            run_name,
            task_gpu_ids,
            metrics_rows,
            resource_samples,
            view_qs=view_qs,
            show_standalone_link=False,
        )
    else:
        body_section = (
            '<section id="gpu-monitor-section" class="gpu-section">'
            '<div class="empty">Waiting for occupied GPU telemetry samples (resources.jsonl / metrics.jsonl)...</div>'
            '</section>'
        )

    reason_html = f'<div class="sub-reason">{html.escape(reason)}</div>' if reason else ""
    gpu_brief_html = _render_task_brief_panel(
        run_name,
        _infer_task_brief(run_name, meta=meta, metrics_rows=metrics_rows, page_kind="gpu"),
        page_kind="gpu",
    )
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="15">
<title>GPU Monitor - {html.escape(run_name)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:16px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:12px; border-bottom:1px solid #242c3c; padding-bottom:10px; }}
  h1 {{ font-size:20px; margin:0; color:#f8fafc; }}
  .meta {{ font-size:12px; color:#94a3b8; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  .nav-btn {{ padding:4px 10px; border-radius:7px; background:#161d2b; border:1px solid #243044; color:#7dd3fc; text-decoration:none; font-weight:600; }}
  .nav-btn:hover {{ border-color:#38bdf8; color:#e0f2fe; }}
  .sub-bar {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:12px; font-size:12px; color:#cbd5e1; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#1e3a5f; color:#7dd3fc; }}
  .sub-reason {{ color:#93c5fd; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  {_TASK_BRIEF_CSS}
  {_GPU_MONITOR_CSS}
  {_GLOSSARY_CSS}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>GPU Monitor &mdash; {html.escape(run_name)}</h1>
    <div class="meta">
      <span>Updated: {html.escape(updated_cn)} | Auto-refresh 15s</span>
      <a class="nav-btn" href="{html.escape(dash_href)}">&larr; Training Dashboard</a>
      <a class="nav-btn" href="{html.escape(index_href)}">All Runs</a>
    </div>
  </header>
  <div class="sub-bar">
    <span class="pill">{html.escape(status)}</span>
    <span>iter <b>{iteration}</b></span>
    {reason_html}
  </div>
  {gpu_brief_html}
  {body_section}
</div>
{_render_glossary_widget()}
</body>
</html>
"""
    return page.encode("utf-8")


# --- PFSP & R1/R2/R3 External Eval Progress (standalone stdlib-only) ------------------------------


def _read_small_json(path: Path) -> dict[str, Any] | None:
    """Bounded single-open JSON object loader resilient to oversize files and RecursionError."""
    try:
        with open(path, "rb") as f:
            raw = f.read(_MAX_EVAL_JSON_BYTES + 1)
        if len(raw) > _MAX_EVAL_JSON_BYTES:
            return None
        obj = json.loads(raw.decode("utf-8", errors="replace"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def _extract_mean(val: Any) -> float | None:
    if _is_finite(val):
        return float(val)
    if isinstance(val, dict) and _is_finite(val.get("mean")):
        return float(val["mean"])
    return None


def _parse_eval_step(name: str) -> int | None:
    m = _EVAL_STEP_RE.search(name or "")
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _extract_pfsp_series(
    rows: Sequence[dict[str, Any]],
) -> tuple[bool, list[float], list[float | None], list[float | None], list[float | None], float | None]:
    xs: list[float] = []
    init_pct: list[float | None] = []
    pool_min_pct: list[float | None] = []
    pool_mean_pct: list[float | None] = []
    latest_init_wr: float | None = None
    has_any = False

    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        wr = r.get("pfsp_win_rates")
        if not isinstance(wr, dict):
            continue
        vals = [float(v) for v in wr.values() if _is_finite(v)]
        if not vals:
            continue
        has_any = True
        xs.append(float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1))
        iv = float(wr["init"]) if _is_finite(wr.get("init")) else None
        if iv is not None:
            latest_init_wr = iv
        init_pct.append(iv * 100.0 if iv is not None else None)
        pool_min_pct.append(min(vals) * 100.0)
        pool_mean_pct.append((sum(vals) / len(vals)) * 100.0)

    return has_any, xs, init_pct, pool_min_pct, pool_mean_pct, latest_init_wr


def _merge_r1_result(rec: dict[str, Any], key: str, obj: dict[str, Any]) -> None:
    mean_v = _extract_mean(obj.get("avg_placement"))
    if mean_v is None:
        return
    mapping = {
        "r1_T0_sample": "t0_s",
        "r1_T0_greedy": "t0_g",
        "r1_T1_sample": "t1_s",
        "r1_T1_greedy": "t1_g",
        "r1_T2_sample": "t2_s",
        "r1_T2_greedy": "t2_g",
        "r1_T3_sample": "t3_s",
        "r1_T3_greedy": "t3_g",
        "r1_T4_sample": "t4_s",
        "r1_T4_greedy": "t4_g",
        "r1_T5_sample": "t5_s",
        "r1_T5_greedy": "t5_g",
    }
    field = mapping.get(key)
    if field and rec.get(field) is None:
        rec[field] = mean_v
    if field:
        extra = rec.setdefault("r1_extra", {})
        slot = extra.setdefault(field, {})
        if slot.get("top1") is None and _is_finite(obj.get("top1")):
            slot["top1"] = float(obj["top1"])
        if slot.get("top4") is None and _is_finite(obj.get("top4")):
            slot["top4"] = float(obj["top4"])
        if slot.get("n") is None and _is_finite(obj.get("n")):
            slot["n"] = _safe_int(obj["n"])
    if rec.get("env_preset") is None and isinstance(obj.get("env_preset"), str) and obj.get("env_preset").strip():
        rec["env_preset"] = obj["env_preset"].strip()


def _merge_r2_into_bucket(bucket: dict[str, Any], obj: dict[str, Any]) -> None:
    if bucket.get("r2_dec") is None and _is_finite(obj.get("decision_accuracy")):
        bucket["r2_dec"] = float(obj["decision_accuracy"])
    groups = obj.get("groups")
    if isinstance(groups, dict):
        pm = groups.get("policy_map")
        if isinstance(pm, dict):
            if bucket.get("r2_pm") is None and _is_finite(pm.get("acc")):
                bucket["r2_pm"] = float(pm["acc"])
            if bucket.get("r2_pm_hits") is None and _is_finite(pm.get("correct")):
                bucket["r2_pm_hits"] = _safe_int(pm["correct"])
            if bucket.get("r2_pm_n") is None and _is_finite(pm.get("n")):
                bucket["r2_pm_n"] = _safe_int(pm["n"])
        elif bucket.get("r2_pm") is None and _is_finite(pm):
            bucket["r2_pm"] = float(pm)
        vr = groups.get("value_rank")
        if isinstance(vr, dict):
            if bucket.get("r2_vr") is None and _is_finite(vr.get("acc")):
                bucket["r2_vr"] = float(vr["acc"])
        elif bucket.get("r2_vr") is None and _is_finite(vr):
            bucket["r2_vr"] = float(vr)


def _merge_r2_mode(rec: dict[str, Any], mode: str, obj: dict[str, Any]) -> None:
    by_mode = rec.setdefault("_r2_by_mode", {})
    bucket = by_mode.setdefault(mode, {})
    _merge_r2_into_bucket(bucket, obj)


def _finalize_r2_mode(rec: dict[str, Any]) -> None:
    by_mode = rec.pop("_r2_by_mode", None)
    if not isinstance(by_mode, dict):
        return
    chosen: dict[str, Any] | None = None
    for mode in ("network", "lookahead"):
        cand = by_mode.get(mode)
        if isinstance(cand, dict) and any(cand.get(k) is not None for k in ("r2_dec", "r2_pm", "r2_vr")):
            chosen = cand
            break
    if chosen is not None:
        for k in ("r2_dec", "r2_pm", "r2_pm_hits", "r2_pm_n", "r2_vr"):
            if chosen.get(k) is not None:
                rec[k] = chosen[k]


def _merge_r3_result(rec: dict[str, Any], obj: dict[str, Any]) -> None:
    held = obj.get("held_out")
    if isinstance(held, dict):
        l575 = held.get("L-575")
        if isinstance(l575, dict):
            if rec.get("r3_vs_l575") is None and _is_finite(l575.get("candidate_minus_ref")):
                rec["r3_vs_l575"] = float(l575["candidate_minus_ref"])
            if rec.get("r3_cand_cons") is None and _is_finite(l575.get("candidate_conservative")):
                rec["r3_cand_cons"] = float(l575["candidate_conservative"])
    cand = obj.get("candidate")
    if isinstance(cand, dict) and rec.get("r3_cand_cons") is None and _is_finite(cand.get("conservative")):
        rec["r3_cand_cons"] = float(cand["conservative"])
    elif isinstance(cand, str) and isinstance(obj.get("ratings"), dict):
        c_rat = obj["ratings"].get(cand)
        if isinstance(c_rat, dict) and rec.get("r3_cand_cons") is None and _is_finite(c_rat.get("conservative")):
            rec["r3_cand_cons"] = float(c_rat["conservative"])


def _load_run_evals(data_dir: Path, run_name: str) -> list[dict[str, Any]]:
    """Load R1/R2/R3 eval milestones for a run from `files/<run>/evals/` (flat or subdir)."""
    evals_dir = data_dir / "files" / run_name / "evals"
    if not evals_dir.is_dir():
        return []

    records: dict[str, dict[str, Any]] = {}

    def _slot(name: str) -> dict[str, Any]:
        return records.setdefault(
            name,
            {
                "name": name,
                "step": _parse_eval_step(name),
                "status": "partial",
                "completed_count": 0,
                "pending_count": None,
                "total_subtasks": 0,
                "completed_keys": [],
                "pending_keys": [],
                "mtime": 0.0,
                "cfg_r1_tiers": None,
                "cfg_decoding": None,
                "cfg_r2": None,
                "cfg_has_r3": None,
                "r1_extra": {},
                "t0_s": None,
                "t0_g": None,
                "t1_s": None,
                "t1_g": None,
                "t2_s": None,
                "t2_g": None,
                "t3_s": None,
                "t3_g": None,
                "t4_s": None,
                "t4_g": None,
                "t5_s": None,
                "t5_g": None,
                "env_preset": None,
                "r2_dec": None,
                "r2_pm": None,
                "r2_pm_hits": None,
                "r2_pm_n": None,
                "r2_vr": None,
                "r3_vs_l575": None,
                "r3_cand_cons": None,
            },
        )

    def _apply_summary(name: str, data: dict[str, Any], *, mtime: float = 0.0) -> None:
        rec = _slot(name)
        if mtime > float(rec.get("mtime") or 0.0):
            rec["mtime"] = float(mtime)
        st = str(data.get("status") or "").strip().lower()
        if st:
            rec["status"] = st
        cfg = data.get("config")
        if isinstance(cfg, dict):
            ep = cfg.get("env_preset")
            if rec.get("env_preset") is None and isinstance(ep, str) and ep.strip():
                rec["env_preset"] = ep.strip()
            if isinstance(cfg.get("r1_tiers"), list):
                rec["cfg_r1_tiers"] = [str(x).strip() for x in cfg["r1_tiers"] if str(x).strip()]
            if isinstance(cfg.get("decoding"), list):
                rec["cfg_decoding"] = [str(x).strip().lower() for x in cfg["decoding"] if str(x).strip()]
            if isinstance(cfg.get("r2"), list):
                rec["cfg_r2"] = [str(x).strip().lower() for x in cfg["r2"] if str(x).strip()]
            if "r3_pool" in cfg:
                r3p = cfg.get("r3_pool")
                rec["cfg_has_r3"] = bool(r3p) if isinstance(r3p, (dict, list)) else bool(r3p)
        comp = [str(x) for x in data.get("completed", [])] if isinstance(data.get("completed"), list) else []
        raw_pend = data.get("pending")
        pend = [str(x) for x in raw_pend] if isinstance(raw_pend, list) else []
        if comp:
            rec["completed_keys"] = sorted(set(rec["completed_keys"]) | set(comp))
        if isinstance(raw_pend, list):
            rec["pending_keys"] = sorted(set(pend))
            rec["pending_count"] = len(pend)
        rec["completed_count"] = max(rec["completed_count"], len(comp))
        rec["total_subtasks"] = max(rec["total_subtasks"], len(comp) + len(pend))
        res = data.get("results")
        if isinstance(res, dict):
            for k, v in res.items():
                if not isinstance(v, dict):
                    continue
                if k.startswith("r1_"):
                    _merge_r1_result(rec, k, v)
                elif k == "r2_network":
                    _merge_r2_mode(rec, "network", v)
                elif k == "r2_lookahead":
                    _merge_r2_mode(rec, "lookahead", v)
                elif k == "r3":
                    _merge_r3_result(rec, v)

    def _apply_individual(name: str, stem: str, data: dict[str, Any]) -> None:
        rec = _slot(name)
        if stem.startswith("r1_"):
            _merge_r1_result(rec, stem, data)
        elif stem == "r2_network":
            _merge_r2_mode(rec, "network", data)
        elif stem == "r2_lookahead":
            _merge_r2_mode(rec, "lookahead", data)
        elif stem == "r3":
            _merge_r3_result(rec, data)

    try:
        entries = sorted(evals_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    fallback_files: list[tuple[str, str, Path]] = []
    for entry in entries:
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            name = entry.name
            summ_path = entry / "summary.json"
            summ = _read_small_json(summ_path)
            if summ is not None:
                try:
                    smtime = float(summ_path.stat().st_mtime)
                except OSError:
                    smtime = 0.0
                _apply_summary(str(summ.get("name") or name), summ, mtime=smtime)
            try:
                for sub in sorted(entry.iterdir(), key=lambda p: p.name):
                    if sub.name.startswith(".") or not sub.is_file() or sub.suffix != ".json":
                        continue
                    if sub.name in ("summary.json", "manifest.json"):
                        continue
                    fallback_files.append((name, sub.stem, sub))
            except OSError:
                continue
        elif entry.is_file() and entry.suffix == ".json" and "__" in entry.name:
            prefix, rest = entry.name.split("__", 1)
            if not prefix or rest == "manifest.json":
                continue
            if rest == "summary.json":
                summ = _read_small_json(entry)
                if summ is not None:
                    try:
                        smtime = float(entry.stat().st_mtime)
                    except OSError:
                        smtime = 0.0
                    _apply_summary(str(summ.get("name") or prefix), summ, mtime=smtime)
            else:
                fallback_files.append((prefix, Path(rest).stem, entry))

    for name, stem, path in fallback_files:
        if not (stem.startswith("r1_") or stem.startswith("r2_") or stem == "r3"):
            continue
        data = _read_small_json(path)
        if data is not None:
            _apply_individual(name, stem, data)

    for rec in records.values():
        _finalize_r2_mode(rec)

    metric_keys = (
        "t0_s",
        "t0_g",
        "t1_s",
        "t1_g",
        "t2_s",
        "t2_g",
        "t3_s",
        "t3_g",
        "t4_s",
        "t4_g",
        "t5_s",
        "t5_g",
        "r2_dec",
        "r2_pm",
        "r2_vr",
        "r3_vs_l575",
        "r3_cand_cons",
    )
    valid = [
        rec
        for rec in records.values()
        if any(rec.get(k) is not None for k in metric_keys)
        or (rec.get("status") == "running" and rec.get("total_subtasks", 0) > 0)
    ]
    valid.sort(key=lambda r: (r["step"] is None, r["step"] if r["step"] is not None else 0, r["name"]))
    return valid


_TIER_META: tuple[tuple[str, str, str, str, str], ...] = (
    ("T0", "t0_s", "t0_g", "纯规则电脑", "#38bdf8"),
    ("T1", "t1_s", "t1_g", "偏弱", "#22d3ee"),
    ("T2", "t2_s", "t2_g", "中等", "#4ade80"),
    ("T3", "t3_s", "t3_g", "强档主力", "#fbbf24"),
    ("T4", "t4_s", "t4_g", "地狱抗压", "#f472b6"),
    ("T5", "t5_s", "t5_g", "考场天花板", "#a78bfa"),
)


def _count_finite_points(xs: Sequence[float], ys: Sequence[float | None]) -> int:
    return sum(1 for x, y in zip(xs, ys) if _is_finite(x) and _is_finite(y))


def _classify_eval_scope(rec: dict[str, Any], *, is_patch_37_2: bool) -> str:
    """Classify an eval milestone as 'quick' (过程快考), 'full' (终局全量/全量评测), or 'custom' (专项抽测)."""
    tiers = rec.get("cfg_r1_tiers")
    dec = rec.get("cfg_decoding")
    if isinstance(tiers, list) and isinstance(dec, list) and (tiers or dec):
        dec_set = {str(x).lower() for x in dec}
        tier_set = {str(x).upper() for x in tiers}
        if is_patch_37_2:
            if "greedy" in dec_set and (len(tier_set) >= 5 or ("T5" in tier_set and "T1" in tier_set)):
                return "full"
            if dec_set == {"sample"} and len(tier_set) >= 2 and "T5" not in tier_set:
                return "quick"
            return "custom"
        if "greedy" in dec_set and len(tier_set) >= 4:
            return "full"
        if dec_set == {"sample"} and len(tier_set) >= 2:
            return "quick"
        return "custom"

    has_greedy = any(rec.get(k) is not None for k in ("t0_g", "t1_g", "t2_g", "t3_g", "t4_g", "t5_g"))
    sample_cnt = sum(1 for k in ("t0_s", "t1_s", "t2_s", "t3_s", "t4_s", "t5_s") if rec.get(k) is not None)
    has_t5 = rec.get("t5_s") is not None or rec.get("t5_g") is not None
    if is_patch_37_2:
        if has_t5 and has_greedy:
            return "full"
        if sample_cnt >= 2 and not has_greedy and not has_t5:
            return "quick"
        return "custom"
    if has_greedy and (rec.get("r2_dec") is not None or rec.get("r3_vs_l575") is not None or sample_cnt >= 3):
        return "full"
    if sample_cnt >= 2 and not has_greedy:
        return "quick"
    return "custom"


def _render_final_full_eval_card(
    rec: dict[str, Any],
    *,
    is_patch_37_2: bool,
    r2_has_curve: bool,
    multi_milestone: bool,
) -> str:
    """Render a dedicated comparison card for final/full milestone metrics (T0..T5, sample vs greedy, R2)."""
    step_lbl = f"step {rec['step']}" if rec.get("step") is not None else str(rec["name"])
    extra = rec.get("r1_extra") if isinstance(rec.get("r1_extra"), dict) else {}

    tier_boxes: list[str] = []
    tiers_present = 0
    has_any_g = False
    for code, s_key, g_key, cn_lbl, color in _TIER_META:
        sv = rec.get(s_key)
        gv = rec.get(g_key)
        if not (_is_finite(sv) or _is_finite(gv)):
            continue
        tiers_present += 1
        if _is_finite(gv):
            has_any_g = True
        primary_is_g = _is_finite(gv)
        main_v = float(gv) if primary_is_g else float(sv)
        main_lbl = "最稳 greedy" if primary_is_g else "抽签 sample"
        alt_html = ""
        if primary_is_g and _is_finite(sv):
            diff = float(gv) - float(sv)
            if abs(diff) >= 0.005:
                d_cls = "pos" if diff < 0 else "neg"
                d_txt = f'<span class="eval-tier-delta {d_cls}">({diff:+.2f})</span>'
            else:
                d_txt = ""
            alt_html = f'<div class="eval-tier-alt">抽签 sample {float(sv):.2f}{d_txt}</div>'
        elif not primary_is_g:
            alt_html = '<div class="eval-tier-alt">仅测 sample 抽签</div>'

        ex_slot = extra.get(g_key if primary_is_g else s_key) or extra.get(s_key) or {}
        rates_bits: list[str] = []
        if _is_finite(ex_slot.get("top1")):
            rates_bits.append(f"吃鸡 {float(ex_slot['top1']) * 100.0:.1f}%")
        if _is_finite(ex_slot.get("top4")):
            rates_bits.append(f"前四 {float(ex_slot['top4']) * 100.0:.1f}%")
        rates_html = f'<div class="eval-tier-rates">{" · ".join(rates_bits)}</div>' if rates_bits else ""

        pct = max(4.0, min(100.0, (8.0 - main_v) / 7.0 * 100.0))
        key_cls = " is-key" if code in ("T3", "T4", "T5") else ""
        tier_boxes.append(
            f'<div class="eval-tier-box{key_cls}">'
            f'<div class="eval-tier-top"><span class="eval-tier-code">{code}</span>'
            f'<span class="eval-tier-cn">{html.escape(cn_lbl)}</span></div>'
            f'<div class="eval-tier-main">{main_v:.2f}<small>{main_lbl}</small></div>'
            f'{alt_html}{rates_html}'
            f'<div class="eval-tier-bar"><i style="width:{pct:.1f}%;background:{color};"></i></div>'
            f'</div>'
        )

    r2_html = ""
    if _is_finite(rec.get("r2_dec")) or _is_finite(rec.get("r2_pm")) or _is_finite(rec.get("r2_vr")):
        r2_bits: list[str] = []
        if _is_finite(rec.get("r2_dec")):
            r2_bits.append(f'<span>总决策 <b>{float(rec["r2_dec"]) * 100.0:.1f}%</b></span>')
        if _is_finite(rec.get("r2_pm")):
            pm_n = rec.get("r2_pm_n") or 80
            pm_hits = rec.get("r2_pm_hits") if rec.get("r2_pm_hits") is not None else int(round(float(rec["r2_pm"]) * pm_n))
            r2_bits.append(f'<span>Policy-Map <b>{pm_hits}/{pm_n} ({float(rec["r2_pm"]) * 100.0:.1f}%)</b></span>')
        if _is_finite(rec.get("r2_vr")):
            r2_bits.append(f'<span>Value-Rank <b>{float(rec["r2_vr"]) * 100.0:.1f}%</b></span>')
        r2_note = (
            "过程点暂未含 R2，补齐中间点 R2 后下方将自动展开 R2 趋势折线图"
            if (multi_milestone and not r2_has_curve)
            else ("37.0.2 跨版本辅助诊断题库" if is_patch_37_2 else "288 题冻结残局笔试")
        )
        r2_html = (
            '<div class="eval-final-r2">'
            f'<div class="eval-final-r2-metrics"><span>📝 R2 TavernBench (288题)：</span>{"".join(r2_bits)}</div>'
            f'<span class="eval-final-r2-note">{html.escape(r2_note)}</span>'
            '</div>'
        )

    if not tier_boxes and not r2_html:
        return ""

    scope_pills: list[str] = [f'<span class="eval-scope eval-scope-full">终局全量 · {html.escape(step_lbl)}</span>']
    if is_patch_37_2:
        scope_pills.append(f'<span class="eval-scope eval-scope-quick">37.2 冻结考场 · {tiers_present} 档</span>')
    if has_any_g:
        scope_pills.append('<span class="eval-scope eval-scope-custom">sample / greedy 双口径</span>')

    return (
        '<div id="eval-final-summary-card" class="eval-final-card">'
        '<div class="eval-final-hd">'
        '<div class="eval-final-title">'
        '<h3>🏆 终局全量成绩卡</h3>'
        f'{"".join(scope_pills)}'
        '</div>'
        '<span class="eval-final-sub">终局独有的全档位（含 T1/T5）与 greedy 稳健出牌独立汇总于此，不再以孤点混入过程折线图</span>'
        '</div>'
        f'<div class="eval-final-tiers">{"".join(tier_boxes)}</div>'
        f'{r2_html}'
        '</div>'
    )


def _render_eval_progress_section(
    run_name: str,
    eval_records: Sequence[dict[str, Any]],
    metrics_rows: Sequence[dict[str, Any]] = (),
    *,
    view_qs: str = "",
    include_pfsp_chart: bool = True,
    show_standalone_link: bool = True,
    data_dir: Path | None = None,
) -> str:
    has_pfsp, pfsp_xs, pfsp_init, pfsp_min, pfsp_mean, latest_init_wr = _extract_pfsp_series(metrics_rows)
    if not eval_records and not (include_pfsp_chart and has_pfsp):
        return ""

    charts_html: list[str] = []
    if include_pfsp_chart and has_pfsp:
        charts_html.append(
            _svg_line_chart(
                "PFSP Win Rate vs Opponent Pool (%)",
                pfsp_xs,
                [
                    ("vs init (L-600)", pfsp_init, "#38bdf8"),
                    ("pool_mean", pfsp_mean, "#4ade80"),
                    ("pool_min", pfsp_min, "#f87171"),
                ],
                y_min=0.0,
                y_max=100.0,
                target_y=50.0,
                target_label="Parity (50%)",
                x_prefix="iter ",
                val_fmt=".1f",
                unit="%",
                card_attr=' data-chart="pfsp-winrate"',
                help_key="pfsp_winrate",
                hint="怎么看：蓝线=打起跑线 L-600 胜率，绿线=打历史池均胜率，红线=打最难历史对手胜率。蓝线稳步高于 50% 虚线即稳定变强。",
            )
        )

    kpi_html = ""
    final_card_html = ""
    table_html = ""
    badge_text = "PFSP Self-Play"

    if eval_records:
        latest = eval_records[-1]
        headline = next((r for r in reversed(eval_records) if r.get("status") == "complete"), latest)
        n_done = sum(1 for r in eval_records if r.get("status") == "complete")
        headline_step_lbl = f"step {headline['step']}" if headline.get("step") is not None else str(headline["name"])
        latest_step_lbl = f"step {latest['step']}" if latest.get("step") is not None else str(latest["name"])
        badge_text = f"{len(eval_records)} evals ({n_done} complete · latest {headline_step_lbl})"

        def _fmt_f(v: float | None, fmt: str = ".2f") -> str:
            return f"{v:{fmt}}" if _is_finite(v) else "-"

        t3_s_str = _fmt_f(headline.get("t3_s"))
        t3_g_str = _fmt_f(headline.get("t3_g"))
        t4_s_str = _fmt_f(headline.get("t4_s"))
        t4_g_str = _fmt_f(headline.get("t4_g"))
        t5_s_str = _fmt_f(headline.get("t5_s"))
        t5_g_str = _fmt_f(headline.get("t5_g"))
        is_patch_37_2 = (
            any(str(r.get("env_preset") or "").strip() == "37.2" for r in eval_records)
            or any(r.get("t5_s") is not None or r.get("t5_g") is not None for r in eval_records)
            or ("s3_" in run_name.lower() or "stage3" in run_name.lower() or "37_2" in run_name.lower())
        )
        has_any_r3_l575 = any(_is_finite(r.get("r3_vs_l575")) for r in eval_records)
        has_any_r3_cons = any(_is_finite(r.get("r3_cand_cons")) for r in eval_records)
        has_any_r3 = has_any_r3_l575 or has_any_r3_cons
        show_r3_col = (not is_patch_37_2) or has_any_r3

        scopes = [_classify_eval_scope(r, is_patch_37_2=is_patch_37_2) for r in eval_records]
        has_any_quick = any(sc == "quick" for sc in scopes)
        full_recs = [r for r, sc in zip(eval_records, scopes) if sc == "full"]

        r2_dec_str = f"{headline['r2_dec'] * 100:.1f}%" if _is_finite(headline.get("r2_dec")) else "-"
        if _is_finite(headline.get("r2_pm")):
            pm_n = headline.get("r2_pm_n") or 80
            pm_hits = headline.get("r2_pm_hits") if headline.get("r2_pm_hits") is not None else int(round(headline["r2_pm"] * pm_n))
            r2_pm_sub = f"Policy-Map {pm_hits}/{pm_n} ({headline['r2_pm'] * 100:.1f}%)"
        else:
            r2_pm_sub = "Policy-Map 未含" if is_patch_37_2 else "Policy-Map -"
        r3_v = headline.get("r3_vs_l575")
        r3_cls = "pos" if (_is_finite(r3_v) and float(r3_v) > 0) else ("neg" if (_is_finite(r3_v) and float(r3_v) < 0) else "")
        r3_str = f"{float(r3_v):+.2f}" if _is_finite(r3_v) else "-"
        r3_cand_str = _fmt_f(headline.get("r3_cand_cons"), ".1f")
        latest_sub = (
            f"{n_done}/{len(eval_records)} complete · {latest_step_lbl} {latest.get('status', 'running')}"
            if latest is not headline
            else (
                f"{n_done}/{len(eval_records)} milestones complete"
                if headline.get("status") == "complete"
                else f"{n_done}/{len(eval_records)} complete · {headline.get('status', '-')}"
            )
        )

        t3_sub = (
            (f"greedy {t3_g_str} · 37.2 frozen" if _is_finite(headline.get("t3_g")) else "过程快考仅s · 37.2 frozen")
            if is_patch_37_2
            else f"greedy {t3_g_str} · L-600 {_L600_REF_T3:.2f}"
        )
        t4_sub = (
            (f"greedy {t4_g_str} · 37.2 frozen" if _is_finite(headline.get("t4_g")) else "过程快考仅s · 37.2 frozen")
            if is_patch_37_2
            else f"greedy {t4_g_str} · L-600 {_L600_REF_T4:.2f}"
        )
        kpi_cards = [
            f'<div class="eval-kpi"><div class="lbl">Latest Eval<span class="cn-lbl">最新考完存档</span>{_help_dot("r1_overview")}</div>'
            f'<div class="val">{html.escape(headline_step_lbl)}</div>'
            f'<div class="sub">{html.escape(latest_sub)}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R1 T3 (Mid-High)<span class="cn-lbl">强档名次↓</span>{_help_dot("r1_tiers")}</div>'
            f'<div class="val">{t3_s_str}</div>'
            f'<div class="sub">{t3_sub}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R1 T4 (Hardest)<span class="cn-lbl">地狱档名次↓</span>{_help_dot("r1_tiers")}</div>'
            f'<div class="val">{t4_s_str}</div>'
            f'<div class="sub">{t4_sub}</div></div>',
            f'<div class="eval-kpi"><div class="lbl">R2 TavernBench<span class="cn-lbl">288题笔试↑</span>{_help_dot("r2_tavernbench")}</div>'
            f'<div class="val">{r2_dec_str}</div>'
            f'<div class="sub">{html.escape(r2_pm_sub)}</div></div>',
        ]
        if is_patch_37_2 and not has_any_r3 and (headline.get("t5_s") is not None or headline.get("t5_g") is not None):
            kpi_cards.append(
                f'<div class="eval-kpi"><div class="lbl">R1 T5 (Ceiling)<span class="cn-lbl">37.2天花板↓</span>{_help_dot("r1_tiers")}</div>'
                f'<div class="val">{t5_s_str}</div>'
                f'<div class="sub">greedy {t5_g_str} · exam-only</div></div>'
            )
        elif show_r3_col:
            if is_patch_37_2 and not has_any_r3_l575:
                kpi_cards.append(
                    f'<div class="eval-kpi"><div class="lbl">R3 OpenSkill (μ−3σ)<span class="cn-lbl">37.2天梯保底↑</span>{_help_dot("r3_openskill")}</div>'
                    f'<div class="val">{r3_cand_str}</div>'
                    f'<div class="sub">37.2 独立天梯池</div></div>'
                )
            else:
                kpi_cards.append(
                    f'<div class="eval-kpi"><div class="lbl">R3 vs L-575 (μ−3σ)<span class="cn-lbl">天梯领先↑</span>{_help_dot("r3_openskill")}</div>'
                    f'<div class="val {r3_cls}">{r3_str}</div>'
                    f'<div class="sub">cand {r3_cand_str} · L-600 +{_L600_REF_R3:.2f}</div></div>'
                )
        if latest_init_wr is not None:
            wr_cls = "pos" if latest_init_wr >= 0.5 else "neg"
            kpi_cards.append(
                f'<div class="eval-kpi"><div class="lbl">PFSP vs init (L-600)<span class="cn-lbl">打起跑线胜率↑</span>{_help_dot("pfsp_winrate")}</div>'
                f'<div class="val {wr_cls}">{latest_init_wr * 100:.1f}%</div>'
                f'<div class="sub">pool min {pfsp_min[-1]:.1f}% · mean {pfsp_mean[-1]:.1f}%</div></div>'
            )
        kpi_html = f'<div class="eval-kpis">{"".join(kpi_cards)}</div>'

        step_recs = [r for r in eval_records if r.get("step") is not None]
        r2_has_curve = False
        held_out_singletons = False
        if step_recs:
            sxs = [float(r["step"]) for r in step_recs]
            r1_candidates: list[tuple[str, Sequence[float | None], str]] = [
                ("T0_sample", [r.get("t0_s") for r in step_recs], "#38bdf8"),
                ("T2_sample", [r.get("t2_s") for r in step_recs], "#4ade80"),
                ("T3_sample", [r.get("t3_s") for r in step_recs], "#fbbf24"),
                ("T3_greedy", [r.get("t3_g") for r in step_recs], "#fb923c"),
                ("T4_sample", [r.get("t4_s") for r in step_recs], "#f472b6"),
            ]
            if any(r.get("t5_s") is not None for r in step_recs):
                r1_candidates.append(("T5_sample", [r.get("t5_s") for r in step_recs], "#a78bfa"))

            if len(step_recs) >= 2:
                continuous_r1 = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) >= 2]
                singleton_r1 = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) == 1]
                if continuous_r1:
                    r1_series = continuous_r1
                    if singleton_r1:
                        held_out_singletons = True
                else:
                    r1_series = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) > 0]
            else:
                r1_series = [item for item in r1_candidates if _count_finite_points(sxs, item[1]) > 0] or r1_candidates

            if not any(v is not None for _, ys, _ in r1_series for v in ys):
                extra_r1 = [
                    ("T0_greedy", [r.get("t0_g") for r in step_recs], "#38bdf8"),
                    ("T1_sample", [r.get("t1_s") for r in step_recs], "#22d3ee"),
                    ("T1_greedy", [r.get("t1_g") for r in step_recs], "#60a5fa"),
                    ("T2_greedy", [r.get("t2_g") for r in step_recs], "#4ade80"),
                    ("T4_greedy", [r.get("t4_g") for r in step_recs], "#f472b6"),
                    ("T5_greedy", [r.get("t5_g") for r in step_recs], "#a78bfa"),
                ]
                r1_series = [(n, ys, c) for n, ys, c in extra_r1 if any(v is not None for v in ys)] or r1_candidates

            r1_refs = (
                []
                if is_patch_37_2
                else [
                    (_L600_REF_T3, f"L-600 T3 ({_L600_REF_T3:.2f})", "#fbbf24"),
                    (_L600_REF_T4, f"L-600 T4 ({_L600_REF_T4:.2f})", "#f472b6"),
                ]
            )
            if is_patch_37_2 and held_out_singletons:
                r1_hint = (
                    "怎么看：仅绘含 ≥2 个点的连续过程曲线（1.0=吃鸡，8.0=速八，越低越强）；"
                    "终局独有的 T1/T5 与 greedy 成绩已单独汇总在上方「终局全量成绩卡」，避免图里混入孤点。"
                )
            elif is_patch_37_2:
                r1_hint = (
                    "怎么看：37.2 独立冻结考场 1打7 平均名次（1.0=吃鸡，8.0=速八），越低越好！"
                    "T0 最弱→T5 考场天花板；sample=抽签出牌，greedy=最稳出牌。"
                )
            else:
                r1_hint = (
                    "怎么看：1打7 实战平均名次（1.0=吃鸡，8.0=速八），越低越好！"
                    "T0 最弱→T4 最强；sample=抽签出牌，greedy=最稳出牌；低于虚线即打赢起跑线 L-600。"
                )
            r2_dec_s = [r["r2_dec"] * 100.0 if _is_finite(r.get("r2_dec")) else None for r in step_recs]
            r2_pm_s = [r["r2_pm"] * 100.0 if _is_finite(r.get("r2_pm")) else None for r in step_recs]
            r2_vr_s = [r["r2_vr"] * 100.0 if _is_finite(r.get("r2_vr")) else None for r in step_recs]
            r2_max_pts = max(
                _count_finite_points(sxs, r2_dec_s),
                _count_finite_points(sxs, r2_pm_s),
                _count_finite_points(sxs, r2_vr_s),
            )
            r2_has_curve = r2_max_pts >= 2
            omit_r2_chart = len(step_recs) >= 2 and r2_max_pts == 1
            if omit_r2_chart:
                held_out_singletons = True

            r1_is_sole_chart = (not charts_html) and omit_r2_chart and (not show_r3_col)
            charts_html.append(
                _svg_line_chart(
                    "R1 Ladder Avg Placement (Lower is Better)",
                    sxs,
                    r1_series,
                    y_min=1.0,
                    y_max=8.0,
                    ref_lines=r1_refs,
                    x_prefix="step ",
                    val_fmt=".2f",
                    card_attr=' data-chart="r1-ladder"',
                    help_key="r1_overview",
                    hint=r1_hint,
                    width=960 if r1_is_sole_chart else 560,
                    height=240 if r1_is_sole_chart else 220,
                )
            )

            if not omit_r2_chart:
                r2_all = [v for seq in (r2_dec_s, r2_pm_s, r2_vr_s) for v in seq if v is not None]
                r2_ymax = max(50.0, (max(r2_all) + 8.0) if r2_all else 50.0)
                r2_hint = (
                    "怎么看：288 道残局笔试准确率（跨版本 37.0.2 兼容题库，仅作辅助诊断），越高越好！蓝线=总准确率，绿线=Policy-Map，紫线=局面估值排序题。"
                    if is_patch_37_2
                    else "怎么看：288 道残局笔试准确率，越高越好！蓝线=总准确率，绿线=Policy-Map（80道直接选牌题，须稳在 25% 绿虚线上），紫线=局面估值排序题。"
                )
                r2_empty = (
                    "尚无过程 R2 数据（按新 Plan B 过程快考默认带上 --r2 network 后自动绘制曲线）"
                    if is_patch_37_2
                    else "Waiting for R2 TavernBench evaluations..."
                )
                charts_html.append(
                    _svg_line_chart(
                        "R2 TavernBench 288-Task Accuracy (%)",
                        sxs,
                        [
                            ("decision_acc %", r2_dec_s, "#38bdf8"),
                            ("policy_map %", r2_pm_s, "#4ade80"),
                            ("value_rank %", r2_vr_s, "#a78bfa"),
                        ],
                        y_min=0.0,
                        y_max=min(100.0, r2_ymax),
                        ref_lines=[(25.0, "below:Policy-Map Gate (25% / 20/80)", "#22c55e")],
                        x_prefix="step ",
                        val_fmt=".1f",
                        unit="%",
                        card_attr=' data-chart="r2-tavernbench"',
                        empty_text=r2_empty,
                        help_key="r2_tavernbench",
                        hint=r2_hint,
                    )
                )

            if show_r3_col:
                r3_series = (
                    [("candidate μ−3σ", [r.get("r3_cand_cons") for r in step_recs], "#38bdf8")]
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else [
                        ("vs L-575 (Δ μ−3σ)", [r.get("r3_vs_l575") for r in step_recs], "#4ade80"),
                        ("candidate μ−3σ", [r.get("r3_cand_cons") for r in step_recs], "#38bdf8"),
                    ]
                )
                r3_refs = (
                    []
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else [
                        (_L600_REF_R3, f"L-600 vs L-575 (+{_L600_REF_R3:.2f})", "#fbbf24"),
                        (0.0, "below:Parity (0.0)", "#94a3b8"),
                    ]
                )
                r3_title = (
                    "R3 OpenSkill 37.2 Arena (μ−3σ)"
                    if (is_patch_37_2 and not has_any_r3_l575)
                    else "R3 OpenSkill vs HELD_OUT L-575 (μ−3σ Margin)"
                )
                charts_html.append(
                    _svg_line_chart(
                        r3_title,
                        sxs,
                        r3_series,
                        ref_lines=r3_refs,
                        x_prefix="step ",
                        val_fmt=".2f",
                        card_attr=' data-chart="r3-openskill"',
                        empty_text="Waiting for R3 OpenSkill arena evaluations...",
                        help_key="r3_openskill",
                        hint="怎么看：8人多模型同桌天梯分，越高越好！绿线=保底战力领先留出考官 L-575 的差值（>0 即赢，高于黄虚线 +2.68 即超越起跑线 L-600）。",
                    )
                )

        if len(eval_records) >= 2 and (full_recs or held_out_singletons):
            final_rec = full_recs[-1] if full_recs else headline
            final_card_html = _render_final_full_eval_card(
                final_rec,
                is_patch_37_2=is_patch_37_2,
                r2_has_curve=r2_has_curve,
                multi_milestone=len(step_recs) >= 2,
            )

        show_t1_col = any(r.get("t1_s") is not None or r.get("t1_g") is not None for r in eval_records)
        show_t1_g = any(r.get("t1_g") is not None for r in eval_records)
        show_t2_g = any(r.get("t2_g") is not None for r in eval_records)
        show_t3_g = any(r.get("t3_g") is not None for r in eval_records)
        show_t4_g = any(r.get("t4_g") is not None for r in eval_records)
        show_t5_col = any(r.get("t5_s") is not None or r.get("t5_g") is not None for r in eval_records)
        show_t5_g = any(r.get("t5_g") is not None for r in eval_records)

        def _fmt_absent(rec: dict[str, Any], subtask_keys: Sequence[str], *, scope: str) -> str:
            pend = set(rec.get("pending_keys") or ())
            st_cur = str(rec.get("status") or "partial").lower()
            if any(k in pend for k in subtask_keys):
                return '<span class="eval-pend" title="排队或正在评测中">待考</span>'
            if st_cur == "complete" or scope == "quick":
                tip = "过程快考默认未含此项（正常，非漏测）" if scope == "quick" else "该存档配置未包含此项（非漏测）"
                return f'<span class="eval-omit" title="{tip}">未含</span>'
            return '<span class="eval-pend" title="尚未完成评测">待补</span>'

        def _fmt_pair(
            rec: dict[str, Any],
            s_key: str,
            g_key: str,
            tier_code: str,
            *,
            show_g: bool,
            scope: str,
        ) -> str:
            sv = rec.get(s_key)
            gv = rec.get(g_key)
            if not show_g:
                if _is_finite(sv):
                    return f"{float(sv):.2f}"
                if _is_finite(gv):
                    return f"{float(gv):.2f}"
                return _fmt_absent(rec, (f"r1_{tier_code}_sample",), scope=scope)
            if _is_finite(sv) and _is_finite(gv):
                return f"{float(sv):.2f} / {float(gv):.2f}"
            if _is_finite(sv):
                pend = set(rec.get("pending_keys") or ())
                if f"r1_{tier_code}_greedy" in pend:
                    return f'{float(sv):.2f}<span class="eval-pend-sub" title="greedy 正在评测中"> / 待考</span>'
                tip = "过程快考仅测 sample，未含 greedy（正常）" if scope == "quick" else "未含 greedy"
                return f'{float(sv):.2f}<span class="eval-omit-sub" title="{tip}">仅s</span>'
            if _is_finite(gv):
                return f'<span class="eval-omit-sub">仅g</span> {float(gv):.2f}'
            return _fmt_absent(rec, (f"r1_{tier_code}_sample", f"r1_{tier_code}_greedy"), scope=scope)

        rows_html: list[str] = []
        for idx, (rec, scope) in enumerate(zip(eval_records, scopes)):
            is_last = idx == len(eval_records) - 1
            step_txt = f"step {rec['step']}" if rec.get("step") is not None else str(rec["name"])
            if scope == "quick":
                scope_badge = '<span class="eval-scope eval-scope-quick" title="Plan B 过程快考：精简档位 + sample 抽签出牌">过程快考</span>'
            elif scope == "full":
                full_lbl = "终局全量" if (has_any_quick or is_patch_37_2) else "全量评测"
                scope_badge = f'<span class="eval-scope eval-scope-full" title="全档位 + sample/greedy 双口径正式成绩单">{full_lbl}</span>'
            else:
                scope_badge = '<span class="eval-scope eval-scope-custom" title="自定义或局部抽测">专项抽测</span>'

            t0_txt = (
                f"{float(rec['t0_s']):.2f}"
                if _is_finite(rec.get("t0_s"))
                else (
                    f"{float(rec['t0_g']):.2f}"
                    if _is_finite(rec.get("t0_g"))
                    else _fmt_absent(rec, ("r1_T0_sample", "r1_T0_greedy"), scope=scope)
                )
            )
            t1_cell = (
                f"<td>{_fmt_pair(rec, 't1_s', 't1_g', 'T1', show_g=show_t1_g, scope=scope)}</td>"
                if show_t1_col
                else ""
            )
            t2_txt = _fmt_pair(rec, "t2_s", "t2_g", "T2", show_g=show_t2_g, scope=scope)
            t3_txt = _fmt_pair(rec, "t3_s", "t3_g", "T3", show_g=show_t3_g, scope=scope)
            t4_txt = _fmt_pair(rec, "t4_s", "t4_g", "T4", show_g=show_t4_g, scope=scope)
            t5_cell = (
                f"<td>{_fmt_pair(rec, 't5_s', 't5_g', 'T5', show_g=show_t5_g, scope=scope)}</td>"
                if show_t5_col
                else ""
            )
            if _is_finite(rec.get("r2_dec")):
                dec_txt = f"{float(rec['r2_dec']) * 100.0:.1f}%"
            else:
                dec_txt = _fmt_absent(rec, ("r2_network", "r2_lookahead"), scope=scope)
            if _is_finite(rec.get("r2_pm")):
                pm_n = rec.get("r2_pm_n") or 80
                pm_hits = rec.get("r2_pm_hits") if rec.get("r2_pm_hits") is not None else int(round(rec["r2_pm"] * pm_n))
                pm_cls = "eval-pos" if rec["r2_pm"] >= 0.25 else ""
                pm_txt = f'<span class="{pm_cls}">{pm_hits}/{pm_n} ({rec["r2_pm"] * 100:.1f}%)</span>'
            else:
                pm_txt = _fmt_absent(rec, ("r2_network", "r2_lookahead"), scope=scope)

            if show_r3_col:
                if is_patch_37_2 and not has_any_r3_l575:
                    cv = rec.get("r3_cand_cons")
                    r3_txt = f"{float(cv):.1f}" if _is_finite(cv) else _fmt_absent(rec, ("r3",), scope=scope)
                else:
                    rv = rec.get("r3_vs_l575")
                    if _is_finite(rv):
                        rc = "eval-pos" if float(rv) > 0 else "eval-neg"
                        r3_txt = f'<span class="{rc}">{float(rv):+.2f}</span>'
                    else:
                        r3_txt = _fmt_absent(rec, ("r3",), scope=scope)
                r3_cell = f"<td>{r3_txt}</td>"
            else:
                r3_cell = ""

            st = str(rec.get("status") or "partial").lower()
            st_cls = "eval-st-complete" if st == "complete" else ("eval-st-running" if st == "running" else "eval-st-partial")
            tr_cls = ' class="is-latest"' if is_last else ""
            rows_html.append(
                f"<tr{tr_cls}>"
                f"<td>{html.escape(step_txt)}</td>"
                f'<td class="col-scope">{scope_badge}</td>'
                f"<td>{t0_txt}</td>"
                f"{t1_cell}"
                f"<td>{t2_txt}</td>"
                f"<td>{t3_txt}</td>"
                f"<td>{t4_txt}</td>"
                f"{t5_cell}"
                f"<td>{dec_txt}</td>"
                f"<td>{pm_txt}</td>"
                f"{r3_cell}"
                f'<td><span class="eval-st {st_cls}">{html.escape(st)}</span></td>'
                f"</tr>"
            )
        t1_th = (
            '<th>T1 (s / g)<span class="th-cn">偏弱·抽/稳↓</span></th>'
            if show_t1_g
            else '<th>T1 (s)<span class="th-cn">偏弱·抽签↓</span></th>'
        ) if show_t1_col else ""
        t2_th = (
            '<th>T2 (s / g)<span class="th-cn">中等·抽/稳↓</span></th>'
            if show_t2_g
            else '<th>T2 (s)<span class="th-cn">中等·抽签↓</span></th>'
        )
        t3_th = (
            f'<th>T3 (s / g){_help_dot("sample_greedy")}<span class="th-cn">强档·抽/稳↓</span></th>'
            if show_t3_g
            else f'<th>T3 (s){_help_dot("sample_greedy")}<span class="th-cn">强档·抽签↓</span></th>'
        )
        t4_th = (
            '<th>T4 (s / g)<span class="th-cn">地狱·抽/稳↓</span></th>'
            if show_t4_g
            else '<th>T4 (s)<span class="th-cn">地狱·抽签↓</span></th>'
        )
        t5_th = (
            '<th>T5 (s / g)<span class="th-cn">天花板·抽/稳↓</span></th>'
            if show_t5_g
            else '<th>T5 (s)<span class="th-cn">天花板·抽签↓</span></th>'
        ) if show_t5_col else ""
        r3_th = (
            (
                f'<th>R3 (μ−3σ){_help_dot("r3_openskill")}<span class="th-cn">37.2天梯分↑</span></th>'
                if (is_patch_37_2 and not has_any_r3_l575)
                else f'<th>R3 vs L-575{_help_dot("r3_openskill")}<span class="th-cn">8人天梯差↑</span></th>'
            )
            if show_r3_col
            else ""
        )
        table_html = (
            '<div class="eval-table-wrap"><table class="eval-table">'
            "<thead><tr>"
            f'<th>Checkpoint<span class="th-cn">存档轮次</span></th>'
            f'<th class="col-scope">Scope<span class="th-cn">评测口径</span></th>'
            f'<th>T0 (s)<span class="th-cn">最弱·抽签↓</span></th>'
            f"{t1_th}{t2_th}{t3_th}{t4_th}{t5_th}"
            f'<th>R2 Dec%<span class="th-cn">288题总分↑</span></th>'
            f'<th>Policy-Map{_help_dot("policy_map")}<span class="th-cn">直接选牌80题↑</span></th>'
            f"{r3_th}"
            f'<th>Status<span class="th-cn">状态</span></th>'
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody></table></div>'
        )

    evals_href = _evals_page_href(run_name, view_qs, data_dir=data_dir)
    standalone_btn = (
        f'<a class="eval-open-link" href="{html.escape(evals_href)}">独立 R1/R2/R3 评估页 &rarr;</a>'
        if show_standalone_link
        else ""
    )
    charts_grid_html = f'<div class="eval-charts-grid">{"".join(charts_html)}</div>' if charts_html else ""
    return (
        f'<section id="eval-progress-section" class="eval-section">'
        f'<div class="eval-sec-hd">'
        f'<div class="eval-sec-title"><h2>External Evaluation &amp; Strength Progress{_help_dot("r1_overview")}</h2>'
        f'<span class="cn-sec-sub">外部考官成绩 · 一眼看模型变强没</span>'
        f'<span class="eval-badge">{html.escape(badge_text)}</span></div>'
        f'{standalone_btn}'
        f'</div>'
        f'{kpi_html}'
        f'{final_card_html}'
        f'{charts_grid_html}'
        f'{table_html}'
        f'</section>'
    )


def _replace_section_by_id(html_text: str, section_id: str, replacement: str) -> str | None:
    """Replace an existing `<section id="...">...</section>` block in-place (no nested sections)."""
    marker = f'id="{section_id}"'
    id_pos = html_text.find(marker)
    if id_pos == -1:
        return None
    sec_start = html_text.rfind("<section", 0, id_pos)
    sec_end = html_text.find("</section>", id_pos)
    if sec_start == -1 or sec_end == -1:
        return None
    return html_text[:sec_start] + replacement + html_text[sec_end + len("</section>") :]


def _extract_stage2c_library_telemetry(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Extract Stage 2C adaptive calibrated library time-series & latest KPIs from metrics rows."""
    xs: list[float] = []
    rung_ys: list[float | None] = []
    rung_used_ys: list[float | None] = []
    scale_pct_ys: list[float | None] = []
    inject_s_ys: list[float | None] = []
    total_inject_calls = 0
    total_inject_fail = 0
    recent_events: list[dict[str, Any]] = []
    last_2c: dict[str, Any] | None = None

    for idx, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            continue
        has_rung = _is_finite(r.get("library_rung"))
        has_used = _is_finite(r.get("library_rung_used"))
        if not (has_rung or has_used):
            continue
        it = float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx)
        xs.append(it)
        rung_val = float(r["library_rung"]) if has_rung else float(r["library_rung_used"])
        used_val = float(r["library_rung_used"]) if has_used else rung_val
        rung_ys.append(rung_val)
        rung_used_ys.append(used_val)
        sr = r.get("library_scale_in_half_to_two_rate")
        sr_valid = float(sr) if (_is_finite(sr) and 0.0 <= float(sr) <= 1.0) else None
        scale_pct_ys.append(sr_valid * 100.0 if sr_valid is not None else None)
        inj_s = r.get("t_library_inject")
        inject_s_ys.append(float(inj_s) if (_is_finite(inj_s) and float(inj_s) >= 0.0) else None)
        if _is_finite(r.get("library_inject_calls")):
            total_inject_calls += max(0, int(round(float(r["library_inject_calls"]))))
        if _is_finite(r.get("library_inject_fail")):
            total_inject_fail += max(0, int(round(float(r["library_inject_fail"]))))
        evs = r.get("library_window_events")
        if isinstance(evs, list):
            for ev in evs:
                if (
                    isinstance(ev, dict)
                    and ev.get("changed") is True
                    and _is_finite(ev.get("old_rung"))
                    and _is_finite(ev.get("new_rung"))
                ):
                    recent_events.append(
                        {
                            "iter": int(round(it)),
                            "old_rung": float(ev["old_rung"]),
                            "new_rung": float(ev["new_rung"]),
                            "mean": float(ev["mean"]) if _is_finite(ev.get("mean")) else None,
                            "verdict": str(ev.get("verdict") or ""),
                        }
                    )
                    if len(recent_events) > 6:
                        del recent_events[:-6]
        last_2c = r

    if last_2c is None or not xs:
        return None

    latest_iter = int(round(xs[-1]))
    latest_rung = float(rung_ys[-1]) if rung_ys[-1] is not None else 2.0
    latest_rung_used = float(rung_used_ys[-1]) if rung_used_ys[-1] is not None else latest_rung
    raw_sr = last_2c.get("library_scale_in_half_to_two_rate")
    latest_scale_rate = float(raw_sr) if (_is_finite(raw_sr) and 0.0 <= float(raw_sr) <= 1.0) else None
    raw_inj_s = last_2c.get("t_library_inject")
    latest_inject_s = float(raw_inj_s) if (_is_finite(raw_inj_s) and float(raw_inj_s) >= 0.0) else None
    win_fill = max(0, _safe_int(last_2c.get("library_window_fill"), 0))
    win_tables = max(1, _safe_int(last_2c.get("library_window_tables"), 256))
    win_completed = max(0, _safe_int(last_2c.get("library_windows_completed"), 0))
    raw_dir = str(last_2c.get("library_streak_dir") or "hold").strip().lower()
    streak_dir = raw_dir if raw_dir in ("up", "down", "hold") else "hold"
    streak_cnt = max(0, _safe_int(last_2c.get("library_streak_count"), 0))
    last_mean = (
        float(last_2c["library_last_window_mean"])
        if _is_finite(last_2c.get("library_last_window_mean"))
        else None
    )
    raw_ci = last_2c.get("library_last_window_ci")
    last_ci = (
        (float(raw_ci[0]), float(raw_ci[1]))
        if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2 and _is_finite(raw_ci[0]) and _is_finite(raw_ci[1])
        else None
    )
    return {
        "xs": xs,
        "latest_iter": latest_iter,
        "rung_ys": rung_ys,
        "rung_used_ys": rung_used_ys,
        "scale_pct_ys": scale_pct_ys,
        "inject_s_ys": inject_s_ys,
        "latest_rung": latest_rung,
        "latest_rung_used": latest_rung_used,
        "win_fill": win_fill,
        "win_tables": win_tables,
        "win_completed": win_completed,
        "streak_dir": streak_dir,
        "streak_cnt": streak_cnt,
        "last_mean": last_mean,
        "last_ci": last_ci,
        "latest_scale_rate": latest_scale_rate,
        "latest_inject_s": latest_inject_s,
        "total_inject_calls": total_inject_calls,
        "total_inject_fail": total_inject_fail,
        "recent_events": recent_events[-6:],
    }


def _render_stage2c_library_section(rows: Sequence[dict[str, Any]]) -> str:
    """Render Stage 2C adaptive calibrated library difficulty & injection health section."""
    tel = _extract_stage2c_library_telemetry(rows)
    if tel is None:
        return ""

    rung = float(tel["latest_rung"])
    rung_used = float(tel["latest_rung_used"])
    scale_rate = tel["latest_scale_rate"]
    scale_str = f"{scale_rate * 100.0:.1f}%" if scale_rate is not None else "-"
    scale_cls = " warn" if (scale_rate is not None and scale_rate < 0.80) else ""
    fail_n = int(tel["total_inject_fail"])
    fail_cls = " warn" if fail_n > 0 else ""
    inj_s = tel["latest_inject_s"]
    inj_s_str = f"{inj_s:.2f}s" if inj_s is not None else "-"

    win_sub_parts: list[str] = []
    if tel["last_mean"] is not None:
        if tel["last_ci"] is not None:
            win_sub_parts.append(f"上窗 {tel['last_mean']:.2f} [{tel['last_ci'][0]:.2f}, {tel['last_ci'][1]:.2f}]")
        else:
            win_sub_parts.append(f"上窗 {tel['last_mean']:.2f}")
    win_sub_parts.append(f"连续 {html.escape(str(tel['streak_dir']))} ×{int(tel['streak_cnt'])}")
    win_sub = " · ".join(win_sub_parts)

    kpis_html = (
        '<div class="eval-kpis">'
        f'<div class="eval-kpi"><div class="lbl">Current Rung<span class="cn-lbl">当前难度档</span></div>'
        f'<div class="val">T{rung:.2f}</div>'
        f'<div class="sub">本轮使用 T{rung_used:.2f} · 区间 T1.00～T4.00</div></div>'
        f'<div class="eval-kpi"><div class="lbl">256-Table Window<span class="cn-lbl">调档统计窗</span></div>'
        f'<div class="val">{int(tel["win_fill"])} / {int(tel["win_tables"])} 桌</div>'
        f'<div class="sub">{win_sub}</div></div>'
        f'<div class="eval-kpi{scale_cls}"><div class="lbl">Scale In [0.5, 2.0]<span class="cn-lbl">缩放健康占比</span></div>'
        f'<div class="val">{scale_str}</div>'
        f'<div class="sub">健康线 &ge; 80% · 累计注入 {int(tel["total_inject_calls"]):,} 次</div></div>'
        f'<div class="eval-kpi{fail_cls}"><div class="lbl">Injection Health<span class="cn-lbl">注入失败与耗时</span></div>'
        f'<div class="val">{fail_n} 失败</div>'
        f'<div class="sub">本轮耗时 {inj_s_str} · 理想为 0 失败</div></div>'
        "</div>"
    )

    events_html = ""
    if tel["recent_events"]:
        ev_chips = []
        for ev in tel["recent_events"]:
            mean_note = f" (窗均 {ev['mean']:.2f})" if ev["mean"] is not None else ""
            ev_chips.append(
                f'<span class="eval-pill">iter {ev["iter"]}: T{ev["old_rung"]:.2f} → T{ev["new_rung"]:.2f}{mean_note}</span>'
            )
        events_html = (
            '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-bottom:10px;font-size:12px;">'
            '<span style="color:#94a3b8;font-weight:600;">最近调档记录：</span>'
            + "".join(ev_chips)
            + "</div>"
        )

    charts_html = [
        _svg_line_chart(
            "Adaptive Library Difficulty Rung (T1..T4)",
            tel["xs"],
            [
                ("library_rung", tel["rung_ys"], "#38bdf8"),
                ("rung_used", tel["rung_used_ys"], "#fbbf24"),
            ],
            y_min=1.0,
            y_max=4.0,
            x_prefix="iter ",
            val_fmt=".2f",
            card_attr=' data-chart="stage2c-rung"',
            hint="怎么看：T2.00 起步，连续 2 个 256 桌 95% 置信区间严出 [3.5, 5.0] 才自动 ±0.25 升降档；蓝线稳步上升代表模型稳定征服更高难度。",
        ),
        _svg_line_chart(
            "Library Scale Health [0.5, 2.0] (%)",
            tel["xs"],
            [
                ("scale_in_[0.5,2.0]", tel["scale_pct_ys"], "#4ade80"),
            ],
            y_min=0.0,
            y_max=100.0,
            target_y=80.0,
            target_label="Gate (80%)",
            x_prefix="iter ",
            val_fmt=".1f",
            unit="%",
            card_attr=' data-chart="stage2c-scale"',
            hint="怎么看：对手库棋盘缩放到目标强度时，缩放倍数落在 [0.5, 2.0] 的比例；高于 80% 虚线说明棋盘贴合目标难度、失真小。",
        ),
    ]

    pill_txt = f"T{rung:.2f} · 窗 {int(tel['win_fill'])}/{int(tel['win_tables'])} 桌 · 已完 {int(tel['win_completed'])} 窗"
    return (
        f'<section id="stage2c-library-section" data-stage2c-iter="{int(tel["latest_iter"])}" class="eval-section">'
        '<div class="eval-hd">'
        '<div class="eval-title">'
        '<h2>Stage 2C Adaptive Calibrated Library <span class="cn-sub">2/2/1/3 自适应标定对手库</span></h2>'
        f'<span class="eval-pill">{html.escape(pill_txt)}</span>'
        "</div>"
        "</div>"
        f"{kpis_html}"
        f"{events_html}"
        f'<div class="eval-grid">{"".join(charts_html)}</div>'
        "</section>"
    )


_STAGE2C_ITER_RE = re.compile(
    r'id=["\']stage2c-library-section["\'][^>]*data-stage2c-iter=["\'](\d+)["\']'
)


def _inject_stage2c_into_run_html(html_text: str, data_dir: Path, run_name: str) -> str:
    """Inject or live-refresh Stage 2C adaptive calibrated library section in `<run>.html` without regressing."""
    try:
        metrics_rows = _load_run_metrics(data_dir, run_name)
        tel = _extract_stage2c_library_telemetry(metrics_rows)
        if tel is None:
            return html_text
        has_existing = (
            'id="stage2c-library-section"' in html_text or "id='stage2c-library-section'" in html_text
        )
        if has_existing:
            m_it = _STAGE2C_ITER_RE.search(html_text)
            embedded_iter = int(m_it.group(1)) if m_it else None
            # Never overwrite an already-embedded panel unless its iteration is known AND VPS metrics are strictly newer
            if embedded_iter is None or int(tel["latest_iter"]) <= embedded_iter:
                return html_text
        section_html = _render_stage2c_library_section(metrics_rows)
        if not section_html:
            return html_text
    except Exception as exc:
        print(f"[dashboard_receiver] Stage 2C injection skipped for {run_name} (non-fatal): {exc}", flush=True)
        return html_text

    out = html_text
    if 'id="eval-progress-style"' not in out and (".eval-section {" not in out or ".eval-final-card {" not in out):
        style_tag = f'<style id="eval-progress-style">{_EVAL_PROGRESS_CSS}</style>'
        if "</head>" in out:
            out = out.replace("</head>", f"{style_tag}\n</head>", 1)
        else:
            section_html = style_tag + section_html

    if 'id="stage2c-library-section"' in out:
        updated = _replace_section_by_id(out, "stage2c-library-section", section_html)
        return updated if updated is not None else out
    if "id='stage2c-library-section'" in out:
        return out

    for anchor_id in ("eval-progress-section", "gpu-monitor-section"):
        a_idx = out.find(f'id="{anchor_id}"')
        if a_idx != -1:
            a_end = out.find("</section>", a_idx)
            if a_end != -1:
                pos = a_end + len("</section>")
                return out[:pos] + f"\n  {section_html}" + out[pos:]

    if '<section class="grid">' in out:
        return out.replace('<section class="grid">', f'{section_html}\n  <section class="grid">', 1)
    if "</body>" in out:
        return out.replace("</body>", f"{section_html}\n</body>", 1)
    return out + "\n" + section_html


_ACTION_CHART_SPECS: tuple[tuple[str, str, str], ...] = (
    ("play_mag", "Play/Mag", "#38bdf8"),
    ("activate_choose", "Choose/Act", "#a3e635"),
    ("buy", "Buy", "#4ade80"),
    ("hero_other", "Hero/Gift", "#e2e8f0"),
    ("move", "Move", "#f87171"),
    ("end_turn", "EndTurn", "#fbbf24"),
    ("refresh", "Refresh", "#a78bfa"),
    ("freeze", "Freeze", "#22d3ee"),
    ("sell", "Sell", "#fb923c"),
    ("upgrade", "Upgrade", "#f472b6"),
)
_ACTION_BREAKDOWN_HINT = (
    "怎么看：全 10 类操作占比（合计 100%）——Play/Mag(打牌/磁力)、"
    "Choose/Act(选英雄/饰品/发现/目标/激活)、Buy(买牌)、Hero/Gift(英雄技能/黑暗之赐/取消)、"
    "Move(调站位)、EndTurn(结束)、Refresh(刷新)、Freeze(冻结)、Sell(卖牌)、Upgrade(升本)。"
)
_ACTION_ITER_TICK_RE = re.compile(r">\s*iter\s+(\d+)\s*</text>", re.IGNORECASE)


def _find_action_breakdown_card_span(html_text: str) -> tuple[int, int] | None:
    """Use stdlib HTMLParser to locate the innermost `<div class="card">` owning the Action Breakdown chart."""
    from html.parser import HTMLParser

    # Build 1-based line -> char-offset table so HTMLParser.getpos() maps cleanly into html_text.
    line_offsets = [0]
    for line in html_text.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))

    def _to_offset(pos: tuple[int, int]) -> int:
        lineno, col = pos
        if 1 <= lineno <= len(line_offsets):
            return line_offsets[lineno - 1] + col
        return len(html_text)

    class _CardLocator(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.div_stack: list[tuple[int, bool, bool, bool]] = []  # (start_off, is_card, has_svg, has_empty)
            self.in_h3 = False
            self.h3_buf: list[str] = []
            self.h3_owner_idx: int | None = None
            self.matched_card_idx: int | None = None
            self.result: tuple[int, int] | None = None

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if self.result is not None:
                return
            t = tag.lower()
            if t == "div":
                cls_tokens = set()
                for k, v in attrs:
                    if k.lower() == "class" and v:
                        cls_tokens.update(v.split())
                is_card = "card" in cls_tokens
                if "empty" in cls_tokens:
                    for idx in range(len(self.div_stack) - 1, -1, -1):
                        if self.div_stack[idx][1]:
                            st_off, is_c, has_s, _ = self.div_stack[idx]
                            self.div_stack[idx] = (st_off, is_c, has_s, True)
                            break
                self.div_stack.append((_to_offset(self.getpos()), is_card, False, False))
            elif t == "h3":
                self.in_h3 = True
                self.h3_buf = []
                # Find innermost enclosing `<div class="card">`
                owner = None
                for idx in range(len(self.div_stack) - 1, -1, -1):
                    if self.div_stack[idx][1]:
                        owner = idx
                        break
                self.h3_owner_idx = owner
            elif t == "svg":
                for idx in range(len(self.div_stack) - 1, -1, -1):
                    if self.div_stack[idx][1]:
                        st_off, is_c, _, has_e = self.div_stack[idx]
                        self.div_stack[idx] = (st_off, is_c, True, has_e)
                        break

        def handle_data(self, data: str) -> None:
            if self.in_h3 and self.result is None:
                self.h3_buf.append(data)

        def handle_endtag(self, tag: str) -> None:
            if self.result is not None:
                return
            t = tag.lower()
            if t == "h3":
                if self.in_h3:
                    heading = "".join(self.h3_buf).strip()
                    if heading == "Tavern Action Breakdown (%)" and self.h3_owner_idx is not None:
                        self.matched_card_idx = self.h3_owner_idx
                    self.in_h3 = False
                    self.h3_buf = []
                    self.h3_owner_idx = None
            elif t == "div" and self.div_stack:
                idx = len(self.div_stack) - 1
                start_off, is_card, has_svg, has_empty = self.div_stack.pop()
                if self.matched_card_idx == idx and is_card:
                    end_tag_start = _to_offset(self.getpos())
                    end_tag_close = html_text.find(">", end_tag_start)
                    if end_tag_close != -1 and (has_svg or has_empty):
                        self.result = (start_off, end_tag_close + 1)
                    self.matched_card_idx = None
                elif self.matched_card_idx is not None and self.matched_card_idx > idx:
                    self.matched_card_idx = None

    parser = _CardLocator()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        return None
    return parser.result


def _upgrade_action_breakdown_in_html(html_text: str, data_dir: Path, run_name: str) -> str:
    """Upgrade legacy 8-series Tavern Action Breakdown card in `<run>.html` to all 10 groups."""
    if "Tavern Action Breakdown (%)" not in html_text:
        return html_text

    span = _find_action_breakdown_card_span(html_text)
    if span is None:
        return html_text
    card_start, card_end = span
    existing_card = html_text[card_start:card_end]
    if "Choose/Act" in existing_card and "Hero/Gift" in existing_card:
        return html_text

    try:
        rows = _load_run_metrics(data_dir, run_name)
        if not rows:
            return html_text
        xs = [float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1) for idx, r in enumerate(rows)]

        action_series: list[tuple[str, list[float | None], str]] = []
        valid_by_label: dict[str, int] = {}
        valid_action_xs: list[float] = []
        has_extra = False
        row_has_any = [False] * len(rows)

        for key, label, color in _ACTION_CHART_SPECS:
            ys: list[float | None] = []
            cnt = 0
            for idx, r in enumerate(rows):
                af = r.get("action_fracs") if isinstance(r, dict) else None
                raw_v = af.get(key) if isinstance(af, dict) else None
                if _is_finite(raw_v) and 0.0 <= float(raw_v) <= 1.0:
                    ys.append(float(raw_v) * 100.0)
                    cnt += 1
                    row_has_any[idx] = True
                    if key in ("activate_choose", "hero_other"):
                        has_extra = True
                else:
                    ys.append(None)
            valid_by_label[label] = cnt
            action_series.append((label, ys, color))

        if not has_extra:
            return html_text

        valid_action_xs = [x for x, ok in zip(xs, row_has_any) if ok]
        if not valid_action_xs:
            return html_text

        # Non-regression guard for already-plotted charts: require parsed iter range AND full coverage
        # (start <= embedded_min, end >= embedded_max) plus no loss of previously-plotted series.
        if "<svg" in existing_card:
            embedded_iters = [int(m.group(1)) for m in _ACTION_ITER_TICK_RE.finditer(existing_card)]
            if not embedded_iters:
                return html_text
            if "<polyline" in existing_card and len(embedded_iters) < 2:
                return html_text
            if min(valid_action_xs) > min(embedded_iters) or max(valid_action_xs) < max(embedded_iters):
                return html_text
            for _, label, _ in _ACTION_CHART_SPECS:
                if f"{label}: <b>" in existing_card and f"{label}: <b>-</b>" not in existing_card:
                    if valid_by_label.get(label, 0) == 0:
                        return html_text

        new_card = _svg_line_chart(
            "Tavern Action Breakdown (%)",
            xs,
            action_series,
            y_min=0.0,
            y_max=100.0,
            val_fmt=".1f",
            unit="%",
            card_attr=' data-chart="action-breakdown"',
            empty_text="Waiting for action breakdown metrics...",
            help_key="action_breakdown",
            hint=_ACTION_BREAKDOWN_HINT,
        )
    except Exception as exc:
        print(f"[dashboard_receiver] Action breakdown upgrade skipped for {run_name} (non-fatal): {exc}", flush=True)
        return html_text

    return html_text[:card_start] + new_card + html_text[card_end:]


def _has_pfsp_winrate_chart(html_text: str) -> bool:
    return 'data-chart="pfsp-winrate"' in html_text or "PFSP Win Rate vs Opponent Pool" in html_text


def _inject_eval_into_legacy_html(
    html_text: str,
    data_dir: Path,
    run_name: str,
    view_qs: str = "",
) -> str:
    """Inject or live-refresh PFSP + R1/R2/R3 eval progress in `<run>.html` without duplicating."""
    has_existing_section = 'id="eval-progress-section"' in html_text
    has_embedded_pfsp = _has_pfsp_winrate_chart(html_text)
    try:
        metrics_rows = _load_run_metrics(data_dir, run_name)
        eval_records = _load_run_evals(data_dir, run_name)
        has_pfsp = _extract_pfsp_series(metrics_rows)[0]

        if has_existing_section:
            # Refresh embedded eval section in-place ONLY when VPS has live eval artifacts on disk;
            # keep PFSP chart non-duplicated if it already exists outside the replaced section.
            if not eval_records:
                return html_text
            outside_pfsp = False
            replaced_probe = _replace_section_by_id(html_text, "eval-progress-section", "")
            if replaced_probe is not None:
                outside_pfsp = _has_pfsp_winrate_chart(replaced_probe)
            need_pfsp = has_pfsp and not outside_pfsp
        else:
            need_pfsp = has_pfsp and not has_embedded_pfsp
            if not eval_records and not need_pfsp:
                return html_text

        section_html = _render_eval_progress_section(
            run_name,
            eval_records,
            metrics_rows,
            view_qs=view_qs,
            include_pfsp_chart=need_pfsp,
            show_standalone_link=True,
            data_dir=data_dir,
        )
        if not section_html:
            return html_text
    except Exception as exc:
        print(f"[dashboard_receiver] Eval injection skipped for {run_name} (non-fatal): {exc}", flush=True)
        return html_text

    out = html_text
    if 'id="eval-progress-style"' not in out and (".eval-section {" not in out or ".eval-final-card {" not in out):
        style_tag = f'<style id="eval-progress-style">{_EVAL_PROGRESS_CSS}</style>'
        if "</head>" in out:
            out = out.replace("</head>", f"{style_tag}\n</head>", 1)
        else:
            section_html = style_tag + section_html

    evals_href = _evals_page_href(run_name, view_qs, data_dir=data_dir)
    quoted_run = urllib.parse.quote(run_name, safe="")
    if (
        f"{quoted_run}.evals.html" not in out
        and f"{run_name}.evals.html" not in out
        and f"{quoted_run}/evals.html" not in out
    ):
        meta_idx = out.find('<div class="meta">')
        if meta_idx != -1:
            end_div = out.find("</div>", meta_idx)
            if end_div != -1:
                link_html = f' | <a href="{html.escape(evals_href)}">R1/R2/R3 评估</a>'
                out = out[:end_div] + link_html + out[end_div:]

    if has_existing_section:
        updated = _replace_section_by_id(out, "eval-progress-section", section_html)
        if updated is not None:
            return updated
        return html_text

    gpu_idx = out.find('id="gpu-monitor-section"')
    if gpu_idx != -1:
        gpu_end = out.find("</section>", gpu_idx)
        if gpu_end != -1:
            pos = gpu_end + len("</section>")
            out = out[:pos] + f"\n  {section_html}" + out[pos:]
            return out

    if '<section class="grid">' in out:
        out = out.replace('<section class="grid">', f'{section_html}\n  <section class="grid">', 1)
    elif "</body>" in out:
        out = out.replace("</body>", f"{section_html}\n</body>", 1)
    else:
        out = out + section_html
    return out


def render_evals_page_html(data_dir: Path, run_name: str, view_qs: str = "") -> bytes:
    """Render dedicated 30s auto-refresh PFSP + R1/R2/R3 evaluation progress page."""
    meta = _read_json(data_dir / f"{run_name}.json") or {}
    metrics_rows = _load_run_metrics(data_dir, run_name)
    eval_records = _load_run_evals(data_dir, run_name)

    updated_cn = str(meta.get("updated_at_cn") or _format_ts_cn(meta.get("received_at")) or "-")
    status = str(meta.get("status") or ("completed" if eval_records else "unknown")).upper()
    reason = str(meta.get("status_reason") or "")
    iteration = _safe_int(meta.get("iteration"), len(metrics_rows))

    quoted_run = urllib.parse.quote(run_name, safe="")
    dash_href = f"/runs/{quoted_run}.html{view_qs}"
    gpu_href = _gpu_page_href(run_name, view_qs, data_dir=data_dir)
    index_href = f"/{view_qs}"

    body_section = _render_eval_progress_section(
        run_name,
        eval_records,
        metrics_rows,
        view_qs=view_qs,
        include_pfsp_chart=True,
        show_standalone_link=False,
        data_dir=data_dir,
    )
    if not body_section:
        body_section = (
            '<section id="eval-progress-section" class="eval-section">'
            '<div class="empty">Waiting for PFSP win-rate metrics or R1/R2/R3 evaluation summaries...</div>'
            "</section>"
        )

    reason_html = f'<div class="sub-reason">{html.escape(reason)}</div>' if reason else ""
    eval_brief_html = _render_task_brief_panel(
        run_name,
        _infer_task_brief(run_name, meta=meta, metrics_rows=metrics_rows, page_kind="eval"),
        page_kind="eval",
    )
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>R1/R2/R3 Evals - {html.escape(run_name)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:16px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:12px; border-bottom:1px solid #242c3c; padding-bottom:10px; }}
  h1 {{ font-size:20px; margin:0; color:#f8fafc; }}
  .meta {{ font-size:12px; color:#94a3b8; display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  .nav-btn {{ padding:4px 10px; border-radius:7px; background:#161d2b; border:1px solid #243044; color:#7dd3fc; text-decoration:none; font-weight:600; }}
  .nav-btn:hover {{ border-color:#38bdf8; color:#e0f2fe; }}
  .sub-bar {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:12px; font-size:12px; color:#cbd5e1; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#143828; color:#4ade80; }}
  .sub-reason {{ color:#93c5fd; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  {_TASK_BRIEF_CSS}
  {_EVAL_PROGRESS_CSS}
  {_GLOSSARY_CSS}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>R1/R2/R3 Evaluation Progress &mdash; {html.escape(run_name)}</h1>
    <div class="meta">
      <span>Updated: {html.escape(updated_cn)} | Auto-refresh 30s</span>
      <a class="nav-btn" href="{html.escape(dash_href)}">&larr; Training Dashboard</a>
      <a class="nav-btn" href="{html.escape(gpu_href)}">GPU Monitor</a>
      <a class="nav-btn" href="{html.escape(index_href)}">All Runs</a>
    </div>
  </header>
  <div class="sub-bar">
    <span class="pill">{html.escape(status)}</span>
    <span>iter <b>{iteration}</b></span>
    {reason_html}
  </div>
  {eval_brief_html}
  {body_section}
</div>
{_render_glossary_widget()}
</body>
</html>
"""
    return page.encode("utf-8")


def _build_run_url(run_name: str, public_base_url: str = "", view_token: str = "") -> str:
    base = (public_base_url or os.environ.get("AUTOTAVERN_DASHBOARD_PUBLIC_URL", "")).strip()
    if not base:
        return ""
    qs = f"?key={urllib.parse.quote(view_token, safe='')}" if view_token else ""
    return f"{base.rstrip('/')}/runs/{urllib.parse.quote(run_name, safe='')}.html{qs}"


def send_wechat_alert(
    title: str,
    content_md: str,
    *,
    dashboard_url: str = "",
    timeout_s: float = 8.0,
) -> dict[str, bool | None]:
    """Standalone zero-dependency WeChat push via WxPusher (primary) and/or ServerChan."""
    results: dict[str, bool | None] = {"wxpusher": None, "serverchan": None}
    no_proxy = os.environ.get("AUTOTAVERN_NOTIFY_NO_PROXY", "1").strip().lower() not in ("0", "false", "no")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )

    full_md = content_md
    if dashboard_url and dashboard_url not in full_md:
        full_md = f"{full_md}\n\n[点击直达实时看板]({dashboard_url})"

    wx_token = os.environ.get("WXPUSHER_APP_TOKEN", "").strip()
    wx_uid_raw = os.environ.get("WXPUSHER_UID", "").strip()
    if wx_token and wx_uid_raw:
        uids = [u.strip() for u in wx_uid_raw.split(",") if u.strip()]
        if uids:
            wx_url = os.environ.get(
                "WXPUSHER_API_URL", "https://wxpusher.zjiecode.com/api/send/message"
            ).strip()
            payload: dict[str, Any] = {
                "appToken": wx_token,
                "content": full_md,
                "summary": title[:100],
                "contentType": 3,
                "uids": uids,
            }
            if dashboard_url:
                payload["url"] = dashboard_url[:1000]
            req = urllib.request.Request(
                wx_url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    ok = 200 <= int(resp.status) < 300
                    body_txt = resp.read().decode("utf-8", errors="replace")
                    if ok and body_txt:
                        try:
                            data = json.loads(body_txt)
                            if "code" in data:
                                ok = int(data["code"]) == 1000
                        except (ValueError, TypeError):
                            pass
                    results["wxpusher"] = ok
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                print(f"[dashboard_receiver] WxPusher failed (non-fatal): {type(exc).__name__}", flush=True)
                results["wxpusher"] = False

    sc_key = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
    if sc_key:
        sc_base = os.environ.get("SERVERCHAN_API_BASE", "https://sctapi.ftqq.com").strip().rstrip("/")
        sc_url = f"{sc_base}/{urllib.parse.quote(sc_key, safe='')}.send"
        sc_payload = {"title": title[:32], "desp": full_md}
        req = urllib.request.Request(
            sc_url,
            data=json.dumps(sc_payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                ok = 200 <= int(resp.status) < 300
                body_txt = resp.read().decode("utf-8", errors="replace")
                if ok and body_txt:
                    try:
                        data = json.loads(body_txt)
                        if "code" in data:
                            ok = int(data["code"]) == 0
                    except (ValueError, TypeError):
                        pass
                results["serverchan"] = ok
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[dashboard_receiver] ServerChan failed (non-fatal): {type(exc).__name__}", flush=True)
            results["serverchan"] = False

    return results


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def check_deadman_once(
    data_dir: Path,
    *,
    now: float | None = None,
    timeout_s: float = 900.0,
    notify_fn: Callable[..., Any] = send_wechat_alert,
    public_base_url: str = "",
    view_token: str = "",
    lock: threading.Lock | None = None,
) -> list[str]:
    """Scan uploaded run metadata; trigger urgent alert ONLY for `running` jobs silent >= timeout_s."""
    ts = time.time() if now is None else float(now)
    alerted_runs: list[str] = []
    if not data_dir.exists():
        return alerted_runs

    guard = lock if lock is not None else threading.Lock()
    to_notify: list[tuple[str, str, str, str]] = []

    with guard:
        for meta_path in sorted(data_dir.glob("*.json")):
            if meta_path.name.startswith("."):
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(meta, dict):
                continue

            run_name = str(meta.get("run_name") or meta_path.stem)
            if not _RUN_NAME_RE.match(run_name):
                continue

            status = str(meta.get("status", "running")).strip().lower()
            # Dead-man switch ONLY watches actively running jobs (paused during waiting_gpu & terminal states)
            if status != "running":
                continue
            if bool(meta.get("deadman_alerted")):
                continue

            last_seen = float(meta.get("received_at") or meta.get("updated_at") or 0.0)
            if last_seen <= 0.0:
                continue
            silence_s = ts - last_seen
            if silence_s < timeout_s:
                continue

            mins = silence_s / 60.0
            it = meta.get("iteration", 0)
            place = meta.get("avg_placement")
            place_s = f"{float(place):.2f}" if isinstance(place, (int, float)) else "-"
            url = _build_run_url(run_name, public_base_url=public_base_url, view_token=view_token)
            title = f"[失联急报] {run_name} 已 {mins:.0f} 分钟无心跳"
            md = "\n".join(
                [
                    f"### {title}",
                    f"- **任务**: `{run_name}`（当前标记为 `running`）",
                    f"- **最后轮次**: `iter {it}` | **名次**: `{place_s}`",
                    f"- **失联时长**: `{mins:.1f}` 分钟（阈值 `{timeout_s / 60.0:.0f}` 分钟）",
                    "- **排查建议**: 疑似发生 OOM、进程被强杀、NCCL/GPU 卡死或校园网断连；请登录服务器检查 `tmux` 会话、`train.log` 尾部与 `nvidia-smi`。",
                ]
            )
            meta["deadman_alerted"] = True
            meta["deadman_alerted_at"] = ts
            _atomic_write_json(meta_path, meta)
            alerted_runs.append(run_name)
            to_notify.append((run_name, title, md, url))

    for run_name, title, md, url in to_notify:
        print(f"[dashboard_receiver] Dead-man switch triggered for {run_name}", flush=True)
        try:
            notify_fn(title, md, dashboard_url=url)
        except Exception as exc:
            print(f"[dashboard_receiver] Dead-man notify error (non-fatal): {exc}", flush=True)

    return alerted_runs


def start_deadman_monitor(
    data_dir: Path,
    *,
    timeout_s: float = 900.0,
    check_interval_s: float = 60.0,
    public_base_url: str = "",
    view_token: str = "",
    lock: threading.Lock | None = None,
    notify_fn: Callable[..., Any] = send_wechat_alert,
) -> tuple[threading.Event, threading.Thread]:
    """Start a background 60s daemon thread that checks for silent `running` jobs."""
    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.wait(max(1.0, float(check_interval_s))):
            try:
                check_deadman_once(
                    data_dir,
                    timeout_s=timeout_s,
                    notify_fn=notify_fn,
                    public_base_url=public_base_url,
                    view_token=view_token,
                    lock=lock,
                )
            except Exception as exc:
                print(f"[dashboard_receiver] Dead-man monitor loop error (non-fatal): {exc}", flush=True)

    thread = threading.Thread(target=_loop, name="deadman-monitor", daemon=True)
    thread.start()
    return stop_event, thread


def _clean_utf8_text(raw: Any, max_len: int) -> tuple[str | None, str]:
    if raw is None:
        return "", ""
    if not isinstance(raw, str):
        return None, "Text field must be a string"
    cleaned = raw.strip()[:max_len]
    try:
        cleaned.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return None, "Invalid UTF-8 text"
    return cleaned, ""


def _validate_worker_payload(body: Any) -> tuple[dict[str, Any] | None, str]:
    """Strict allowlist validation for POST /upload_worker payloads."""
    if not isinstance(body, dict):
        return None, "Payload must be a JSON object"
    wname = body.get("worker_name")
    if not isinstance(wname, str) or not _RUN_NAME_RE.match(wname) or wname.startswith("."):
        return None, "Invalid worker_name"
    state_raw = body.get("state")
    if not isinstance(state_raw, str) or state_raw.strip().lower() not in _WORKER_STATES:
        return None, "Invalid state"
    state = state_raw.strip().lower()
    n_gpus_raw = body.get("n_gpus")
    if isinstance(n_gpus_raw, bool) or not isinstance(n_gpus_raw, int) or not (1 <= n_gpus_raw <= 16):
        return None, "Invalid n_gpus"
    gpus_raw = body.get("gpus", [])
    if gpus_raw is None:
        gpus_raw = []
    if not isinstance(gpus_raw, list) or len(gpus_raw) > 16:
        return None, "Invalid gpus"
    gpus: list[int] = []
    for g in gpus_raw:
        if isinstance(g, bool) or not isinstance(g, int) or not (0 <= g <= 63):
            return None, "Invalid gpu index"
        if g not in gpus:
            gpus.append(g)
    gpus.sort()
    kind_raw = body.get("kind", "task")
    kind = str(kind_raw).strip().lower() if isinstance(kind_raw, str) else "task"
    if kind not in _WORKER_KINDS:
        kind = "task"
    target_raw = body.get("target_run")
    target_run: str | None = None
    if target_raw is not None and target_raw != "":
        if not isinstance(target_raw, str) or not _RUN_NAME_RE.match(target_raw) or target_raw.startswith("."):
            return None, "Invalid target_run"
        target_run = target_raw
    detail, err_d = _clean_utf8_text(body.get("detail"), 200)
    if detail is None:
        return None, f"Invalid detail: {err_d}"
    summary_txt, err_s = _clean_utf8_text(body.get("summary"), 240)
    if summary_txt is None:
        return None, f"Invalid summary: {err_s}"
    summary_txt = _redact_local_paths(summary_txt)
    reason, err_r = _clean_utf8_text(body.get("reason"), 200)
    if reason is None:
        return None, f"Invalid reason: {err_r}"
    launch_raw = body.get("launch", 0)
    launch = int(launch_raw) if isinstance(launch_raw, int) and not isinstance(launch_raw, bool) and launch_raw >= 0 else 0
    rc_raw = body.get("rc")
    rc = int(rc_raw) if isinstance(rc_raw, int) and not isinstance(rc_raw, bool) else None
    now_ts = time.time()
    rec: dict[str, Any] = {
        "worker_name": wname,
        "state": state,
        "n_gpus": n_gpus_raw,
        "gpus": gpus,
        "kind": kind,
        "target_run": target_run,
        "detail": detail,
        "summary": summary_txt,
        "reason": reason,
        "launch": launch,
        "rc": rc,
        "received_at": now_ts,
        "updated_at_cn": _format_ts_cn(now_ts),
    }
    return rec, ""


def _prune_side_workers(
    wdir: Path,
    *,
    max_files: int = _MAX_WORKER_FILES,
    retention_s: float = _WORKER_TERMINAL_RETENTION_S,
    now: float | None = None,
    keep_name: str | None = None,
) -> None:
    """Bound worker JSON files under `wdir`: drop expired terminal records first, then lowest-priority oldest."""
    if not wdir.is_dir():
        return
    now_ts = float(now if now is not None else time.time())
    entries: list[tuple[int, float, Path]] = []
    for p in wdir.glob("*.json"):
        if p.name.startswith("."):
            continue
        raw = _read_json(p)
        if not raw:
            p.unlink(missing_ok=True)
            continue
        wname = str(raw.get("worker_name") or p.stem)
        st = str(raw.get("state") or "").strip().lower()
        recv = float(raw.get("received_at") or 0.0) if _is_finite(raw.get("received_at")) else 0.0
        age_s = max(0.0, now_ts - recv) if recv > 0 else float("inf")
        if wname != keep_name and st in _WORKER_TERMINAL_STATES and age_s > retention_s:
            p.unlink(missing_ok=True)
            continue
        stale = (st in _WORKER_ACTIVE_STATES) and (age_s > _WORKER_STALE_S)
        # Eviction order (smaller rank evicted first): terminal -> stale -> active; never evict keep_name first
        if wname == keep_name:
            evict_rank = 99
        elif st in _WORKER_TERMINAL_STATES:
            evict_rank = 0
        elif stale:
            evict_rank = 1
        else:
            evict_rank = 2
        entries.append((evict_rank, recv, p))
    cap = max(1, int(max_files))
    if len(entries) <= cap:
        return
    entries.sort(key=lambda item: (item[0], item[1]))
    for _, _, victim in entries[: len(entries) - cap]:
        victim.unlink(missing_ok=True)


def _load_side_workers(
    data_dir: Path,
    *,
    now: float | None = None,
    limit: int = _MAX_WORKER_FILES,
) -> list[dict[str, Any]]:
    wdir = data_dir / "workers"
    if not wdir.is_dir():
        return []
    now_ts = float(now if now is not None else time.time())
    out: list[dict[str, Any]] = []
    for p in sorted(wdir.glob("*.json")):
        if p.name.startswith("."):
            continue
        raw = _read_json(p)
        if not raw:
            continue
        wname = raw.get("worker_name")
        state = str(raw.get("state") or "").strip().lower()
        if not isinstance(wname, str) or not _RUN_NAME_RE.match(wname) or wname.startswith(".") or state not in _WORKER_STATES:
            continue
        rec = dict(raw)
        rec["state"] = state
        recv = float(rec.get("received_at") or 0.0) if _is_finite(rec.get("received_at")) else 0.0
        age_s = max(0.0, now_ts - recv) if recv > 0 else 0.0
        stale = (state in _WORKER_ACTIVE_STATES) and (age_s > _WORKER_STALE_S)
        rec["stale"] = stale
        rec["age_s"] = round(age_s, 1)
        out.append(rec)

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        st = str(item.get("state") or "")
        stale = bool(item.get("stale"))
        if stale:
            prio = 3
        else:
            prio = {"running": 0, "waiting_gpu": 1, "yielded": 2, "failed": 4, "stopped": 5, "completed": 6}.get(st, 7)
        recv = float(item.get("received_at") or 0.0) if _is_finite(item.get("received_at")) else 0.0
        return (prio, -recv)

    out.sort(key=_sort_key)
    return out[: max(1, int(limit))]


def _render_side_workers_section(
    data_dir: Path,
    workers: list[dict[str, Any]],
    running_evals: list[dict[str, Any]],
    view_qs: str,
) -> str:
    if not workers and not running_evals:
        return ""
    n_run = sum(1 for w in workers if w.get("state") == "running" and not w.get("stale"))
    n_wait = sum(1 for w in workers if w.get("state") == "waiting_gpu" and not w.get("stale"))
    n_done = sum(1 for w in workers if w.get("state") == "completed")
    n_stale = sum(1 for w in workers if w.get("stale"))
    fresh_evals = [ev for ev in running_evals if not ev.get("stale")]
    stale_evals = [ev for ev in running_evals if ev.get("stale")]

    summary_pills: list[str] = []
    if n_run:
        summary_pills.append(f'<span class="pill p-run">运行中 {n_run}</span>')
    if n_wait:
        summary_pills.append(f'<span class="pill p-wait">排队中 {n_wait}</span>')
    if fresh_evals:
        summary_pills.append(f'<span class="pill p-eval">正在评估 {len(fresh_evals)}</span>')
    if stale_evals:
        summary_pills.append(f'<span class="pill p-warn">评估待确认 {len(stale_evals)}</span>')
    if n_stale:
        summary_pills.append(f'<span class="pill p-warn">心跳超时 {n_stale}</span>')
    if n_done:
        summary_pills.append(f'<span class="pill p-done">已完成 {n_done}</span>')

    active_eval_html = ""
    if running_evals:
        ev_chips: list[str] = []
        for ev in running_evals:
            rname = str(ev["run_name"])
            step_lbl = f"step {ev['step']}" if ev.get("step") is not None else str(ev["name"])
            pend_n = ev.get("pending_n")
            pend_txt = f"剩 {int(pend_n)} 项" if pend_n is not None else "待定"
            is_stale_ev = bool(ev.get("stale"))
            chip_cls = "sw-ev-chip sw-ev-stale" if is_stale_ev else "sw-ev-chip"
            stale_suffix = " · 已超时待确认" if is_stale_ev else ""
            ev_href = _evals_page_href(rname, view_qs, data_dir=data_dir)
            ev_chips.append(
                f'<a class="{chip_cls}" href="{html.escape(ev_href)}">'
                f'{html.escape(rname)} · <b>{html.escape(step_lbl)}</b> ({html.escape(pend_txt)}{stale_suffix})</a>'
            )
        ev_lbl = "正在评估中：" if fresh_evals else "上次上报运行中（待确认）："
        active_eval_html = (
            f'<div class="sw-evals-bar"><span class="sw-ev-lbl">{ev_lbl}</span>'
            f'{"".join(ev_chips)}</div>'
        )

    table_html = ""
    if workers:
        tr_list: list[str] = []
        for w in workers:
            wname = str(w["worker_name"])
            st = str(w.get("state") or "waiting_gpu")
            stale = bool(w.get("stale"))
            n_gpus = _safe_int(w.get("n_gpus"), 1)
            gpus_raw = w.get("gpus") if isinstance(w.get("gpus"), list) else []
            gpu_ids = [int(g) for g in gpus_raw if isinstance(g, int) and not isinstance(g, bool)]
            gpu_str = f"{n_gpus} 卡 · GPU {gpu_ids}" if gpu_ids else f"{n_gpus} 卡 · 等待分配"
            if stale:
                pill_cls, pill_txt = "p-warn", "STALE"
            else:
                pill_cls, pill_txt = {
                    "running": ("p-run", "RUNNING"),
                    "waiting_gpu": ("p-wait", "WAITING GPU"),
                    "yielded": ("p-warn", "YIELDED"),
                    "completed": ("p-done", "COMPLETED"),
                    "failed": ("p-halt", "FAILED"),
                    "stopped": ("p-data", "STOPPED"),
                }.get(st, ("p-data", st.upper()))
            detail = str(w.get("detail") or "")
            reason = str(w.get("reason") or "")
            note = f"{detail} · {reason}" if (detail and reason) else (detail or reason or "-")
            plain_sum = _infer_worker_plain_summary(w)
            plain_html = f'<span class="sw-plain">{html.escape(plain_sum)}</span>' if plain_sum else ""
            role_lbl, role_cls = _worker_role_badge(w)
            role_html = f'<span class="sw-role {role_cls}">{html.escape(role_lbl)}</span>' if role_lbl else ""
            target = w.get("target_run")
            if isinstance(target, str) and _RUN_NAME_RE.match(target) and not target.startswith(".") and _run_exists(data_dir, target):
                t_href = (
                    _evals_page_href(target, view_qs, data_dir=data_dir)
                    if w.get("kind") == "eval"
                    else f"/runs/{urllib.parse.quote(target, safe='')}.html{view_qs}"
                )
                target_html = f'<a class="sw-link" href="{html.escape(t_href)}">{html.escape(target)}</a>'
            elif isinstance(target, str) and target:
                target_html = f'<span class="sw-muted">{html.escape(target)}</span>'
            else:
                target_html = '<span class="sw-muted">-</span>'
            updated = html.escape(str(w.get("updated_at_cn") or "-"))
            tr_list.append(
                f"<tr>"
                f'<td><div class="sw-name-cell"><b>{html.escape(wname)}</b>{role_html}</div></td>'
                f'<td><span class="pill {pill_cls}">{html.escape(pill_txt)}</span></td>'
                f"<td>{html.escape(gpu_str)}</td>"
                f'<td class="sw-detail">{html.escape(note)}{plain_html}</td>'
                f"<td>{target_html}</td>"
                f'<td class="sw-ts">{updated}</td>'
                f"</tr>"
            )
        table_html = (
            '<div class="sw-tbl-wrap"><table class="sw-tbl">'
            "<thead><tr><th>任务名</th><th>状态</th><th>显卡</th><th>说明</th><th>关联任务</th><th>更新时间</th></tr></thead>"
            f'<tbody>{"".join(tr_list)}</tbody></table></div>'
        )

    return (
        f'<section class="sw-panel">'
        f'<div class="sw-hd">'
        f'<div class="sw-title"><h2>Node01 副任务队列</h2><span class="sw-sub">评估分片 / 对照 / 消融实时状态</span></div>'
        f'<span class="pills">{"".join(summary_pills)}</span>'
        f"</div>"
        f"{active_eval_html}{table_html}"
        f"</section>"
    )


def _render_index(data_dir: Path, view_qs: str) -> bytes:
    rows = []
    for meta_path in sorted(data_dir.glob("*.json")):
        if meta_path.name.startswith("."):
            continue
        try:
            rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    rows.sort(key=lambda r: float(r.get("received_at") or r.get("updated_at") or 0.0), reverse=True)

    cards = []
    running_evals_global: list[dict[str, Any]] = []
    for r in rows:
        name = str(r.get("run_name", "unknown"))
        if not _RUN_NAME_RE.match(name) or name.startswith("."):
            continue
        href = f"/runs/{name}.html{view_qs}"
        status = str(r.get("status", "running")).upper()
        health = str(r.get("health", "HEALTHY")).upper()
        deadman = bool(r.get("deadman_alerted"))

        st_cls = {
            "RUNNING": "p-run",
            "WAITING_GPU": "p-wait",
            "COMPLETED": "p-done",
            "HALTED_ANOMALY": "p-halt",
            "FAILED": "p-halt",
        }.get(status, "p-run")
        h_cls = {"HEALTHY": "p-ok", "WARNING": "p-warn", "HALTED": "p-halt"}.get(health, "p-ok")
        badges = (
            f'<span class="pill {st_cls}">{html.escape(status)}</span>'
            f'<span class="pill {h_cls}">{html.escape(health)}</span>'
        )
        if deadman:
            badges += '<span class="pill p-halt">HEARTBEAT TIMEOUT</span>'
        if (data_dir / f"{name}.metrics.jsonl").exists():
            badges += '<span class="pill p-data">metrics.jsonl</span>'
        if (data_dir / "evals" / f"{name}.eval.json").exists():
            badges += '<span class="pill p-data">eval.json</span>'

        place = f"{float(r['avg_placement']):.2f}" if _is_finite(r.get("avg_placement")) else "-"
        best = f"{float(r['best_placement']):.2f}" if _is_finite(r.get("best_placement")) else "-"
        top4 = f"{float(r['top4_rate']) * 100:.1f}%" if _is_finite(r.get("top4_rate")) else "-"
        dpg = f"{float(r['decisions_per_game']):.0f}" if _is_finite(r.get("decisions_per_game")) else "-"
        fps = f"{float(r['decisions_per_sec']):.0f}" if _is_finite(r.get("decisions_per_sec")) else "-"
        nent = f" | n_ent <b>{float(r['norm_entropy']):.2f}</b>" if _is_finite(r.get("norm_entropy")) else ""
        tb = f" | TB <b>{float(r['tb_decision_acc']) * 100:.1f}%</b>" if _is_finite(r.get("tb_decision_acc")) else ""
        elapsed = _format_duration(float(r["elapsed_s"]) if _is_finite(r.get("elapsed_s")) else 0.0)
        updated = html.escape(str(r.get("updated_at_cn", "-")))
        reason = str(r.get("status_reason") or "")
        reason_html = f'<div class="reason">{html.escape(reason)}</div>' if reason else ""

        raw_gpu_ids = r.get("gpu_ids") if isinstance(r.get("gpu_ids"), list) else None
        gpu_ids_val = (
            sorted({gid for x in raw_gpu_ids if (gid := _as_gpu_id(x)) is not None})
            if raw_gpu_ids is not None
            else None
        )
        if gpu_ids_val == []:
            gpu_ids_val = None
        gpu_util_val = float(r["gpu_util_mean"]) if _is_finite(r.get("gpu_util_mean")) else None
        is_waiting = status == "WAITING_GPU"
        confirmed_ids = _confirmed_gpu_ids_from_meta(r)
        ws_expected = _safe_int(r.get("world_size"), 0) if _is_finite(r.get("world_size")) else 0
        need_gpu_probe = (
            (not gpu_ids_val)
            or (ws_expected > 0 and len(gpu_ids_val) < ws_expected)
            or (confirmed_ids is not None and set(confirmed_ids) != set(gpu_ids_val))
        )
        if need_gpu_probe:
            # Lightweight tail probe for legacy runs, under-reported gpu_ids, or changed confirmed allocation
            probe_res = _load_run_resources(data_dir, name, max_samples=12, max_read_bytes=128 * 1024)
            probe_met = (
                []
                if probe_res
                else _load_run_metrics(data_dir, name, max_lines=4, max_read_bytes=256 * 1024)
            )
            if probe_res or probe_met:
                probe_ids = select_task_gpu_ids(
                    probe_met,
                    probe_res,
                    world_size=r.get("world_size"),
                    status_reason="" if is_waiting else reason,
                    explicit_gpu_ids=confirmed_ids,
                )
                should_adopt = bool(probe_ids) and (
                    (not gpu_ids_val)
                    or (confirmed_ids is not None and set(probe_ids) != set(gpu_ids_val))
                    or (len(probe_ids) > len(gpu_ids_val))
                )
                if should_adopt:
                    gpu_ids_val = probe_ids
                    gpu_util_val = _compute_gpu_summary(probe_ids, probe_met, probe_res).get("gpu_util_mean")

        gpu_stat_html = ""
        gpu_link_html = ""
        if gpu_ids_val:
            n_gpus = len(gpu_ids_val)
            util_part = f" ({gpu_util_val:.1f}%)" if gpu_util_val is not None else ""
            gpu_stat_html = f" | GPU <b>{n_gpus}x{util_part}</b>"
            gpu_href = _gpu_page_href(name, view_qs, data_dir=data_dir)
            gpu_link_html = f'<a class="act-btn act-gpu" href="{html.escape(gpu_href)}">GPU 监控</a>'

        eval_stat_html = ""
        eval_link_html = ""
        try:
            eval_recs = _load_run_evals(data_dir, name)
        except Exception:
            eval_recs = []
        if eval_recs:
            badges += f'<span class="pill p-eval">evals ({len(eval_recs)})</span>'
            now_idx = time.time()
            active_run_evals = [rec for rec in eval_recs if rec.get("status") == "running"]
            fresh_run_evals: list[dict[str, Any]] = []
            stale_run_evals: list[dict[str, Any]] = []
            for rec in active_run_evals:
                mtime = float(rec.get("mtime") or 0.0)
                is_stale_ev = mtime > 0.0 and (now_idx - mtime) > _EVAL_RUNNING_STALE_S
                pend_val = rec.get("pending_count")
                if pend_val is None and int(rec.get("total_subtasks") or 0) > 0:
                    pend_val = max(0, int(rec.get("total_subtasks") or 0) - int(rec.get("completed_count") or 0))
                ev_item = {
                    "run_name": name,
                    "name": rec.get("name"),
                    "step": rec.get("step"),
                    "pending_n": pend_val,
                    "stale": is_stale_ev,
                }
                running_evals_global.append(ev_item)
                (stale_run_evals if is_stale_ev else fresh_run_evals).append(ev_item)
            if fresh_run_evals:
                badges += f'<span class="pill p-run">正在评估 ({len(fresh_run_evals)})</span>'
            if stale_run_evals:
                badges += f'<span class="pill p-warn">评估待确认 ({len(stale_run_evals)})</span>'
            latest_ev = next((rec for rec in reversed(eval_recs) if rec.get("status") == "complete"), eval_recs[-1])
            ev_step = f"step {latest_ev['step']}" if latest_ev.get("step") is not None else str(latest_ev["name"])
            ev_bits: list[str] = []
            if _is_finite(latest_ev.get("t3_s")):
                ev_bits.append(f"T3 {float(latest_ev['t3_s']):.2f}")
            if _is_finite(latest_ev.get("r3_vs_l575")):
                ev_bits.append(f"R3 {float(latest_ev['r3_vs_l575']):+.2f}")
            elif _is_finite(latest_ev.get("t4_s")):
                ev_bits.append(f"T4 {float(latest_ev['t4_s']):.2f}")
            ev_detail = f" ({', '.join(ev_bits)})" if ev_bits else ""
            running_note = ""
            if fresh_run_evals:
                r_parts = []
                for ev in fresh_run_evals[:3]:
                    lbl = f"step {ev['step']}" if ev.get("step") is not None else str(ev["name"])
                    pn = f"剩{int(ev['pending_n'])}" if ev.get("pending_n") is not None else "待定"
                    r_parts.append(f"{lbl}({pn})")
                running_note = f" · 在考 {', '.join(r_parts)}"
            elif stale_run_evals:
                r_parts = [
                    f"step {ev['step']}" if ev.get("step") is not None else str(ev["name"])
                    for ev in stale_run_evals[:3]
                ]
                running_note = f" · 待确认 {', '.join(r_parts)}"
            eval_stat_html = (
                f" | Eval <b>{html.escape(ev_step)}{html.escape(ev_detail)}</b>"
                f"{html.escape(running_note)}"
            )
            evals_href = _evals_page_href(name, view_qs, data_dir=data_dir)
            eval_link_html = f'<a class="act-btn act-eval" href="{html.escape(evals_href)}">R1/R2/R3 评估</a>'

        lib_stat_html = ""
        lib_rung_val = r.get("library_rung")
        if lib_rung_val is None and "library_rung" not in r:
            try:
                tail_m = _load_run_metrics(data_dir, name, max_lines=1, max_read_bytes=64 * 1024)
                if tail_m:
                    cand_r = tail_m[-1].get("library_rung")
                    if not _is_finite(cand_r):
                        cand_r = tail_m[-1].get("library_rung_used")
                    if _is_finite(cand_r):
                        lib_rung_val = float(cand_r)
            except Exception:
                lib_rung_val = None
        if _is_finite(lib_rung_val):
            lr_f = float(lib_rung_val)
            badges += f'<span class="pill p-eval">2C T{lr_f:.2f}</span>'
            lib_stat_html = f" | lib <b>T{lr_f:.2f}</b>"

        meta_for_brief = dict(r)
        if _is_finite(lib_rung_val) and meta_for_brief.get("library_rung") is None:
            meta_for_brief["library_rung"] = float(lib_rung_val)
        brief_obj = _infer_task_brief(name, meta=meta_for_brief, page_kind="train")
        brief_card_html = _render_task_brief_compact(brief_obj)

        cards.append(
            f'<div class="row">'
            f'<div class="hd">'
            f'<a class="name" href="{html.escape(href)}">{html.escape(name)}</a>'
            f'<span class="pills">{badges}</span>'
            f'</div>'
            f'{brief_card_html}'
            f'<div class="stats">iter <b>{_safe_int(r.get("iteration"), 0)}</b> | '
            f'place <b>{place}</b> (best {best}) | top4 <b>{top4}</b> | '
            f'dec/g <b>{dpg}</b>{nent}{tb}{lib_stat_html}{gpu_stat_html}{eval_stat_html} | fps {fps} | elapsed {elapsed}</div>'
            f'{reason_html}'
            f'<div class="row-foot">'
            f'<span class="ts">Updated: {updated}</span>'
            f'<span class="row-actions"><a class="act-btn" href="{html.escape(href)}">训练看板</a>{gpu_link_html}{eval_link_html}</span>'
            f'</div></div>'
        )

    workers = _load_side_workers(data_dir)
    workers_html = _render_side_workers_section(data_dir, workers, running_evals_global, view_qs)
    body_html = "".join(cards) if cards else '<div class="empty">No runs uploaded yet.</div>'
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>AutoTavern RL Dashboards</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:20px 16px; }}
  h1 {{ font-size:20px; margin:0 0 14px 0; }}
  .sw-panel {{ background:#131b2b; border:1px solid #26354d; border-radius:10px; padding:12px 14px; margin-bottom:14px; }}
  .sw-hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }}
  .sw-title {{ display:flex; flex-wrap:wrap; align-items:baseline; gap:8px; }}
  .sw-title h2 {{ font-size:14px; margin:0; color:#f8fafc; }}
  .sw-sub {{ font-size:11.5px; color:#7dd3fc; }}
  .sw-evals-bar {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:8px; font-size:12px; }}
  .sw-ev-lbl {{ color:#94a3b8; font-weight:600; }}
  .sw-ev-chip {{ display:inline-block; padding:2px 8px; border-radius:6px; background:#123326; border:1px solid #1e5c42; color:#86efac; text-decoration:none; font-size:11.5px; }}
  .sw-ev-chip:hover {{ border-color:#4ade80; color:#dcfce7; }}
  .sw-ev-chip.sw-ev-stale {{ background:#3b2a10; border-color:#92400e; color:#fcd34d; }}
  .sw-tbl-wrap {{ overflow-x:auto; }}
  .sw-tbl {{ width:100%; border-collapse:collapse; font-size:12px; color:#cbd5e1; }}
  .sw-tbl th, .sw-tbl td {{ padding:6px 8px; text-align:left; border-top:1px solid #202a3d; white-space:nowrap; }}
  .sw-tbl thead th {{ border-top:none; color:#94a3b8; font-size:11px; font-weight:700; }}
  .sw-tbl td.sw-detail {{ white-space:normal; min-width:160px; color:#dbeafe; }}
  .sw-name-cell {{ display:flex; flex-direction:column; align-items:flex-start; gap:3px; }}
  .sw-role {{ display:inline-block; padding:1px 7px; border-radius:999px; font-size:10px; font-weight:700; }}
  .sw-role-quick {{ background:#102a43; color:#7dd3fc; border:1px solid #1e4d72; }}
  .sw-role-full {{ background:#1c2d1f; color:#86efac; border:1px solid #2d6a4f; }}
  .sw-role-r2 {{ background:#2a1f45; color:#c4b5fd; border:1px solid #4c3575; }}
  .sw-role-train {{ background:#1e293b; color:#cbd5e1; border:1px solid #334155; }}
  .sw-link {{ color:#38bdf8; text-decoration:none; font-weight:600; }}
  .sw-link:hover {{ text-decoration:underline; }}
  .sw-muted {{ color:#64748b; }}
  .sw-ts {{ font-size:11px; color:#94a3b8; }}
  .row {{ display:block; background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:14px; margin-bottom:10px; color:inherit; }}
  .row:hover {{ border-color:#38bdf8; }}
  .hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px; }}
  .name {{ font-size:16px; font-weight:700; color:#38bdf8; text-decoration:none; }}
  .name:hover {{ text-decoration:underline; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; }}
  .p-run {{ background:#1e3a5f; color:#7dd3fc; }}
  .p-wait {{ background:#1d4ed8; color:#fff; }}
  .p-done {{ background:#166534; color:#bbf7d0; }}
  .p-ok {{ background:#16a34a; color:#fff; }}
  .p-warn {{ background:#d97706; color:#111827; }}
  .p-halt {{ background:#dc2626; color:#fff; }}
  .p-data {{ background:#334155; color:#e2e8f0; }}
  .p-eval {{ background:#143828; color:#4ade80; }}
  .stats {{ font-size:13px; color:#cbd5e1; line-height:1.5; }}
  .reason {{ font-size:12px; color:#93c5fd; margin-top:4px; }}
  .row-foot {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-top:8px; }}
  .ts {{ font-size:11px; color:#94a3b8; }}
  .row-actions {{ display:inline-flex; flex-wrap:wrap; gap:6px; }}
  .act-btn {{ display:inline-block; padding:3px 9px; border-radius:6px; font-size:11px; font-weight:600; background:#1f293d; border:1px solid #2e3b55; color:#cbd5e1; text-decoration:none; }}
  .act-btn:hover {{ border-color:#38bdf8; color:#f8fafc; }}
  .act-gpu {{ background:#132a3e; border-color:#1e4d72; color:#7dd3fc; }}
  .act-gpu:hover {{ border-color:#38bdf8; color:#e0f2fe; }}
  .act-eval {{ background:#123326; border-color:#1e5c42; color:#86efac; }}
  .act-eval:hover {{ border-color:#4ade80; color:#dcfce7; }}
  .empty {{ padding:40px; text-align:center; color:#64748b; background:#161d2b; border-radius:10px; }}
  .idx-sub {{ font-size:12px; color:#93c5fd; margin:-8px 0 14px 0; }}
  {_TASK_BRIEF_CSS}
  {_GLOSSARY_CSS}
</style></head><body><div class="wrap"><h1>AutoTavern RL Training Runs</h1><div class="idx-sub">训练与评估总览 · 每张任务卡都附带大白话中文说明，陌生缩写也可随时点右下角「📖 指标白话解说」</div>{workers_html}{body_html}</div>{_render_glossary_widget()}</body></html>"""
    return page.encode("utf-8")


def make_handler(
    data_dir: Path,
    upload_token: str,
    view_token: str = "",
    *,
    meta_lock: threading.Lock | None = None,
    public_base_url: str = "",
    notify_fn: Callable[..., Any] = send_wechat_alert,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    disk_alert_interval_s: float = 3600.0,
):
    data_dir.mkdir(parents=True, exist_ok=True)
    lock = meta_lock if meta_lock is not None else threading.Lock()
    file_locks: dict[str, threading.Lock] = {}
    file_locks_guard = threading.Lock()
    disk_alert = {"last": float("-inf")}

    def _file_lock(target: Path) -> threading.Lock:
        with file_locks_guard:
            return file_locks.setdefault(str(target), threading.Lock())

    inflight = {"bytes": 0}

    def _reserve_disk(incoming: int) -> tuple[bool, float]:
        """Atomically check the free-space floor counting other in-flight chunk writes; reserve on success."""
        with file_locks_guard:
            free = float(disk_usage_fn(data_dir)[2])
            if (free - inflight["bytes"] - incoming) < float(min_free_bytes):
                return False, free
            inflight["bytes"] += incoming
            return True, free

    def _release_disk(incoming: int) -> None:
        with file_locks_guard:
            inflight["bytes"] = max(0, inflight["bytes"] - incoming)

    def _maybe_disk_alert(free: float) -> None:
        now = time.monotonic()
        with file_locks_guard:
            if now - disk_alert["last"] < disk_alert_interval_s:
                return
            disk_alert["last"] = now
        free_gb = free / 1024**3
        title = f"[VPS 磁盘告警] 余量 {free_gb:.1f} GiB，已暂停接收上传"
        md = (
            f"### {title}\n- **剩余空间**: `{free_gb:.2f}` GiB（下限 `{min_free_bytes / 1024**3:.1f}` GiB）\n"
            "- **影响**: checkpoint 与明细上传被拒（HTTP 507），node01 上未上传的精简 checkpoint 不会被删除\n"
            "- **处理**: 清理 VPS 上旧的 `files/<run>/ckpt/` 后自动恢复接收"
        )
        print(f"[dashboard_receiver] {title}", flush=True)
        try:
            notify_fn(title, md)
        except Exception as exc:
            print(f"[dashboard_receiver] Disk alert notify error (non-fatal): {exc}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send(status, (json.dumps(obj) + "\n").encode("utf-8"), "application/json")

        def _check_view_auth(self, qs: dict[str, list[str]]) -> bool:
            if not view_token:
                return True
            given = (qs.get("key") or [""])[0]
            return hmac.compare_digest(given, view_token)

        def _check_upload_auth(self) -> bool:
            given_tok = self.headers.get("X-Auth-Token", "")
            return bool(upload_token) and hmac.compare_digest(given_tok, upload_token)

        # --- chunked artifact upload -----------------------------------------------------------

        @staticmethod
        def _q(qs: dict[str, list[str]], key: str) -> str:
            return (qs.get(key) or [""])[0]

        def _upload_status(self, qs: dict[str, list[str]]) -> None:
            target = safe_file_target(data_dir, self._q(qs, "run"), self._q(qs, "category"), self._q(qs, "name"))
            sha = self._q(qs, "sha256")
            try:
                total = int(self._q(qs, "total"))
            except ValueError:
                total = -1
            if target is None or not _SHA256_RE.match(sha) or not (0 <= total <= _MAX_FILE_BYTES):
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid run/category/name/sha256/total\n")
                return
            part, part_meta, meta = _state_paths(target)
            with _file_lock(target):
                done_sha = _committed_sha(target, meta)
                if done_sha == sha:
                    done_sha = _verified_committed_sha(target, meta)  # None (and un-committed) if corrupted
                if done_sha == sha:
                    self._send_json(HTTPStatus.OK, {"committed": True, "offset": total, "sha256": sha, "size": total})
                    return
                if done_sha is not None and self._q(qs, "category") in IMMUTABLE_CATEGORIES:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "immutable", "committed_sha256": done_sha})
                    return
                pm = _read_json(part_meta) or {}
                offset = part.stat().st_size if part.exists() else 0
                if pm.get("sha256") != sha or int(pm.get("total", -1)) != total or offset > total:
                    offset = 0  # .part belongs to another version (or is unusable): restart from 0
            self._send_json(HTTPStatus.OK, {"committed": False, "offset": offset})

        def _upload_chunk(self, qs: dict[str, list[str]], body: bytes) -> None:
            target = safe_file_target(data_dir, self._q(qs, "run"), self._q(qs, "category"), self._q(qs, "name"))
            sha, chunk_sha = self._q(qs, "sha256"), self._q(qs, "chunk_sha256")
            try:
                offset, total = int(self._q(qs, "offset")), int(self._q(qs, "total"))
            except ValueError:
                offset, total = -1, -1
            if (
                target is None
                or not _SHA256_RE.match(sha)
                or not _SHA256_RE.match(chunk_sha)
                or not (0 <= total <= _MAX_FILE_BYTES)
                or offset < 0
                or offset + len(body) > total
                or (len(body) == 0 and total != 0)
            ):
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid upload_chunk parameters\n")
                return
            if not hmac.compare_digest(hashlib.sha256(body).hexdigest(), chunk_sha):
                self._send(HTTPStatus.BAD_REQUEST, b"Chunk sha256 mismatch\n")
                return
            ok_disk, free = _reserve_disk(len(body))
            if not ok_disk:
                _maybe_disk_alert(free)
                self._send(HTTPStatus.INSUFFICIENT_STORAGE, b"VPS disk free space below floor\n")
                return
            try:
                self._write_chunk(target, qs, sha, offset, total, body)
            finally:
                _release_disk(len(body))

        def _write_chunk(self, target: Path, qs: dict[str, list[str]], sha: str, offset: int, total: int, body: bytes) -> None:
            part, part_meta, meta = _state_paths(target)
            with _file_lock(target):
                done_sha = _committed_sha(target, meta)
                if done_sha is not None and done_sha != sha and self._q(qs, "category") in IMMUTABLE_CATEGORIES:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "immutable", "committed_sha256": done_sha})
                    return
                if done_sha == sha:
                    # Same bytes already committed (e.g. a concurrent duplicate upload): never stage a second
                    # copy that a later commit would swap in. The commit step re-verifies the stored file.
                    part.unlink(missing_ok=True)
                    part_meta.unlink(missing_ok=True)
                    self._send_json(HTTPStatus.OK, {"offset": offset + len(body)})
                    return
                target.parent.mkdir(parents=True, exist_ok=True)
                pm = _read_json(part_meta) or {}
                if pm.get("sha256") != sha or int(pm.get("total", -1)) != total:
                    if offset != 0:
                        self._send_json(HTTPStatus.CONFLICT, {"offset": 0})
                        return
                    part.unlink(missing_ok=True)
                    _atomic_write_json(part_meta, {"sha256": sha, "total": total})
                have = part.stat().st_size if part.exists() else 0
                if have != offset:
                    self._send_json(HTTPStatus.CONFLICT, {"offset": have})
                    return
                with open(part, "ab") as f:
                    f.write(body)
                    f.flush()
                    os.fsync(f.fileno())
            self._send_json(HTTPStatus.OK, {"offset": offset + len(body)})

        def _upload_commit(self, qs: dict[str, list[str]]) -> None:
            target = safe_file_target(data_dir, self._q(qs, "run"), self._q(qs, "category"), self._q(qs, "name"))
            sha = self._q(qs, "sha256")
            if target is None or not _SHA256_RE.match(sha):
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid run/category/name/sha256\n")
                return
            part, part_meta, meta = _state_paths(target)
            with _file_lock(target):
                done_sha = _committed_sha(target, meta)
                if done_sha == sha:
                    # Idempotent re-commit: never touch the committed file or its metadata; vouch only for
                    # bytes that still hash to `sha`.
                    part.unlink(missing_ok=True)
                    part_meta.unlink(missing_ok=True)
                    if _verified_committed_sha(target, meta) == sha:
                        self._send_json(HTTPStatus.OK, {"committed": True, "sha256": sha, "size": target.stat().st_size})
                    else:
                        self._send(HTTPStatus.CONFLICT, b"Committed copy failed verification\n")
                    return
                pm = _read_json(part_meta)
                if pm is None or not part.exists():
                    self._send(HTTPStatus.CONFLICT, b"No matching partial upload\n")
                    return
                if done_sha is not None and done_sha != sha and self._q(qs, "category") in IMMUTABLE_CATEGORIES:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "immutable", "committed_sha256": done_sha})
                    return
                if pm.get("sha256") != sha or part.stat().st_size != int(pm.get("total", -1)):
                    self._send(HTTPStatus.CONFLICT, b"Partial upload incomplete or for another version\n")
                    return
                if _sha256_path(part) != sha:
                    # Corrupt assembly: discard it and keep the previously committed file untouched.
                    part.unlink(missing_ok=True)
                    part_meta.unlink(missing_ok=True)
                    self._send(HTTPStatus.UNPROCESSABLE_ENTITY, b"Whole-file sha256 mismatch; upload discarded\n")
                    return
                # Drop the old metadata BEFORE swapping content: a crash between the two steps then leaves a
                # file without metadata (= not committed, re-uploaded) instead of new bytes under an old sha256.
                meta.unlink(missing_ok=True)
                os.replace(part, target)
                size = target.stat().st_size
                _atomic_write_json(meta, {"sha256": sha, "size": size, "mtime": time.time()})
                part_meta.unlink(missing_ok=True)
            self._send_json(HTTPStatus.OK, {"committed": True, "sha256": sha, "size": size})

        def _serve_file(self, rel: str) -> None:
            parts = rel.split("/")
            target = safe_file_target(data_dir, *parts) if len(parts) == 3 else None
            if target is None:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid file path\n")
                return
            if not target.is_file():
                self._send(HTTPStatus.NOT_FOUND, b"File not found\n")
                return
            with open(target, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(f, self.wfile, _COPY_BUF)

        def do_GET(self) -> None:
            parsed = urlparse_compat(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/health":
                self._send(HTTPStatus.OK, b"ok\n")
                return
            if parsed.path == "/upload_status":
                if not self._check_upload_auth():
                    self._send(HTTPStatus.UNAUTHORIZED, b"Unauthorized\n")
                    return
                self._upload_status(qs)
                return
            if not self._check_view_auth(qs):
                self._send(HTTPStatus.UNAUTHORIZED, b"Unauthorized\n")
                return
            if parsed.path == "/api/files" or parsed.path.startswith("/files/"):
                if not view_token:  # never expose checkpoints without a view key configured
                    self._send(HTTPStatus.FORBIDDEN, b"File API disabled: set AUTOTAVERN_VIEW_TOKEN\n")
                    return
            if parsed.path == "/api/files":
                run_q = self._q(qs, "run") or None
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"files": list_artifact_files(data_dir, run_q)}, indent=2).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return
            if parsed.path.startswith("/files/"):
                self._serve_file(parsed.path[len("/files/") :])
                return
            view_qs = f"?key={urllib.parse.quote(view_token, safe='')}" if view_token else ""
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, _render_index(data_dir, view_qs), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/workers":
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"workers": _load_side_workers(data_dir)}, ensure_ascii=False, indent=2).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return
            if parsed.path == "/api/runs":
                runs_out = []
                for meta_path in sorted(data_dir.glob("*.json")):
                    if meta_path.name.startswith("."):
                        continue
                    try:
                        m = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    name = str(m.get("run_name", ""))
                    if not _RUN_NAME_RE.match(name):
                        continue
                    runs_out.append(
                        {
                            "run_name": name,
                            "status": m.get("status"),
                            "health": m.get("health"),
                            "iteration": m.get("iteration"),
                            "avg_placement": m.get("avg_placement"),
                            "updated_at_cn": m.get("updated_at_cn"),
                            "received_at": m.get("received_at"),
                            "has_metrics_jsonl": (data_dir / f"{name}.metrics.jsonl").exists(),
                            "has_eval_json": (data_dir / "evals" / f"{name}.eval.json").exists(),
                        }
                    )
                runs_out.sort(key=lambda r: float(r.get("received_at") or 0.0), reverse=True)
                self._send(
                    HTTPStatus.OK,
                    json.dumps({"runs": runs_out}, ensure_ascii=False, indent=2).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith("/evals.html"):
                name = parsed.path[len("/runs/") : -len("/evals.html")]
                if not _RUN_NAME_RE.match(name) or name.startswith("."):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                if not _run_exists(data_dir, name):
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                self._send(HTTPStatus.OK, render_evals_page_html(data_dir, name, view_qs), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".evals.html"):
                full_name = parsed.path[len("/runs/") : -len(".html")]
                base_name = parsed.path[len("/runs/") : -len(".evals.html")]
                # Never shadow a legitimate run literally named `<base>.evals` if its dashboard HTML exists.
                if (
                    _RUN_NAME_RE.match(full_name)
                    and not full_name.startswith(".")
                    and (data_dir / f"{full_name}.html").is_file()
                ):
                    raw_html = (data_dir / f"{full_name}.html").read_text(encoding="utf-8", errors="replace")
                    injected_html = _inject_task_brief_into_run_html(raw_html, data_dir, full_name)
                    injected_html = _inject_gpu_into_legacy_html(injected_html, data_dir, full_name, view_qs)
                    injected_html = _inject_eval_into_legacy_html(injected_html, data_dir, full_name, view_qs)
                    injected_html = _inject_stage2c_into_run_html(injected_html, data_dir, full_name)
                    injected_html = _upgrade_action_breakdown_in_html(injected_html, data_dir, full_name)
                    injected_html = _inject_glossary_into_html(injected_html)
                    self._send(HTTPStatus.OK, injected_html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if not _RUN_NAME_RE.match(base_name) or base_name.startswith("."):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                if not _run_exists(data_dir, base_name):
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                self._send(HTTPStatus.OK, render_evals_page_html(data_dir, base_name, view_qs), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith("/gpu.html"):
                name = parsed.path[len("/runs/") : -len("/gpu.html")]
                if not _RUN_NAME_RE.match(name) or name.startswith("."):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                if not _run_exists(data_dir, name):
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                self._send(HTTPStatus.OK, render_gpu_page_html(data_dir, name, view_qs), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".gpu.html"):
                full_name = parsed.path[len("/runs/") : -len(".html")]
                base_name = parsed.path[len("/runs/") : -len(".gpu.html")]
                # Never shadow a legitimate run literally named `<base>.gpu` if its dashboard HTML exists.
                if (
                    _RUN_NAME_RE.match(full_name)
                    and not full_name.startswith(".")
                    and (data_dir / f"{full_name}.html").is_file()
                ):
                    raw_html = (data_dir / f"{full_name}.html").read_text(encoding="utf-8", errors="replace")
                    injected_html = _inject_task_brief_into_run_html(raw_html, data_dir, full_name)
                    injected_html = _inject_gpu_into_legacy_html(injected_html, data_dir, full_name, view_qs)
                    injected_html = _inject_eval_into_legacy_html(injected_html, data_dir, full_name, view_qs)
                    injected_html = _inject_stage2c_into_run_html(injected_html, data_dir, full_name)
                    injected_html = _upgrade_action_breakdown_in_html(injected_html, data_dir, full_name)
                    injected_html = _inject_glossary_into_html(injected_html)
                    self._send(HTTPStatus.OK, injected_html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if not _RUN_NAME_RE.match(base_name) or base_name.startswith("."):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                if not _run_exists(data_dir, base_name):
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                self._send(HTTPStatus.OK, render_gpu_page_html(data_dir, base_name, view_qs), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".html"):
                name = parsed.path[len("/runs/") : -len(".html")]
                if not _RUN_NAME_RE.match(name) or name.startswith("."):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                target = data_dir / f"{name}.html"
                if not target.exists():
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                raw_html = target.read_text(encoding="utf-8", errors="replace")
                injected_html = _inject_task_brief_into_run_html(raw_html, data_dir, name)
                injected_html = _inject_gpu_into_legacy_html(injected_html, data_dir, name, view_qs)
                injected_html = _inject_eval_into_legacy_html(injected_html, data_dir, name, view_qs)
                injected_html = _inject_stage2c_into_run_html(injected_html, data_dir, name)
                injected_html = _upgrade_action_breakdown_in_html(injected_html, data_dir, name)
                injected_html = _inject_glossary_into_html(injected_html)
                self._send(HTTPStatus.OK, injected_html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".metrics.jsonl"):
                name = parsed.path[len("/runs/") : -len(".metrics.jsonl")]
                if not _RUN_NAME_RE.match(name):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                target = data_dir / f"{name}.metrics.jsonl"
                if not target.exists():
                    self._send(HTTPStatus.NOT_FOUND, b"metrics.jsonl not found\n")
                    return
                self._send(HTTPStatus.OK, target.read_bytes(), "application/x-ndjson; charset=utf-8")
                return
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".eval.json"):
                name = parsed.path[len("/runs/") : -len(".eval.json")]
                if not _RUN_NAME_RE.match(name):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                target = data_dir / "evals" / f"{name}.eval.json"
                if not target.exists():
                    self._send(HTTPStatus.NOT_FOUND, b"eval.json not found\n")
                    return
                self._send(HTTPStatus.OK, target.read_bytes(), "application/json; charset=utf-8")
                return
            self._send(HTTPStatus.NOT_FOUND, b"Not found\n")

        def do_POST(self) -> None:
            parsed = urlparse_compat(self.path)
            if parsed.path not in ("/upload", "/upload_eval", "/upload_worker", "/upload_chunk", "/upload_commit"):
                self._send(HTTPStatus.NOT_FOUND, b"Not found\n")
                return
            if not self._check_upload_auth():
                self._send(HTTPStatus.UNAUTHORIZED, b"Unauthorized\n")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid Content-Length\n")
                return
            if parsed.path in ("/upload_chunk", "/upload_commit"):
                if length < 0 or length > _MAX_BODY_BYTES:
                    self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"Chunk too large\n")
                    return
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                body = self.rfile.read(length) if length else b""
                if parsed.path == "/upload_chunk":
                    self._upload_chunk(qs, body)
                else:
                    self._upload_commit(qs)
                return
            if length <= 0 or length > _MAX_BODY_BYTES:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"Payload too large or empty\n")
                return
            raw = self.rfile.read(length)
            if parsed.path == "/upload_worker":
                try:
                    wbody = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid JSON payload\n")
                    return
                rec, err = _validate_worker_payload(wbody)
                if rec is None:
                    self._send(HTTPStatus.BAD_REQUEST, f"{err}\n".encode("utf-8"))
                    return
                wdir = data_dir / "workers"
                wdir.mkdir(parents=True, exist_ok=True)
                with lock:
                    now_write = time.time()
                    rec["received_at"] = now_write
                    rec["updated_at_cn"] = _format_ts_cn(now_write)
                    _atomic_write_json(wdir / f"{rec['worker_name']}.json", rec)
                    _prune_side_workers(wdir, max_files=_MAX_WORKER_FILES, now=now_write, keep_name=rec["worker_name"])
                self._send(HTTPStatus.OK, b'{"ok":true}\n', "application/json")
                return
            try:
                body = json.loads(raw.decode("utf-8"))
                run_name = str(body["run_name"])
            except Exception:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid JSON payload\n")
                return
            if not _RUN_NAME_RE.match(run_name):
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid run_name\n")
                return

            if parsed.path == "/upload_eval":
                eval_obj = body.get("eval")
                if not isinstance(eval_obj, dict):
                    self._send(HTTPStatus.BAD_REQUEST, b"eval must be a JSON object\n")
                    return
                eval_dir = data_dir / "evals"
                eval_dir.mkdir(parents=True, exist_ok=True)
                with lock:
                    _atomic_write_json(eval_dir / f"{run_name}.eval.json", eval_obj)
                    meta_path = data_dir / f"{run_name}.json"
                    if meta_path.exists():
                        try:
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                            meta["has_eval_json"] = True
                            _atomic_write_json(meta_path, meta)
                        except Exception:
                            pass
                self._send(HTTPStatus.OK, b'{"ok":true}\n', "application/json")
                return

            try:
                html_str = str(body["html"])
                summary = body.get("summary") or {}
                if not isinstance(summary, dict):
                    raise ValueError("summary must be a JSON object")
            except Exception:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid JSON payload\n")
                return

            metrics_bytes: bytes | None = None
            gz_b64 = body.get("metrics_jsonl_gz_b64")
            if isinstance(gz_b64, str) and gz_b64:
                try:
                    raw_gz = base64.b64decode(gz_b64.encode("ascii"))
                    dec = gzip.decompress(raw_gz)
                    if len(dec) > _MAX_METRICS_UNCOMPRESSED_BYTES:
                        raise ValueError("metrics.jsonl exceeds uncompressed size limit")
                    metrics_bytes = dec
                except Exception:
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid metrics_jsonl_gz_b64\n")
                    return

            meta_path = data_dir / f"{run_name}.json"
            prev: dict[str, Any] = {}
            was_alerted = False
            with lock:
                if meta_path.exists():
                    try:
                        loaded_prev = json.loads(meta_path.read_text(encoding="utf-8"))
                        if isinstance(loaded_prev, dict):
                            prev = loaded_prev
                            was_alerted = bool(prev.get("deadman_alerted"))
                    except Exception:
                        prev = {}
                        was_alerted = False

                meta = dict(summary)
                incoming_brief = _normalize_task_brief(meta.get("task_brief"))
                prev_brief = _normalize_task_brief(prev.get("task_brief"))
                if incoming_brief is not None:
                    # Keep prior explicit brief when a later status upload only sends an auto fallback
                    if incoming_brief.get("source") == "auto" and prev_brief and prev_brief.get("source") != "auto":
                        meta["task_brief"] = prev_brief
                    else:
                        meta["task_brief"] = incoming_brief
                elif prev_brief is not None:
                    meta["task_brief"] = prev_brief
                else:
                    meta.pop("task_brief", None)
                status_lower = str(meta.get("status", "running")).lower()
                if status_lower == "waiting_gpu":
                    meta["allocated_gpu_ids"] = None
                else:
                    incoming_reason_ids = _parse_status_reason_gpu_ids(str(meta.get("status_reason") or ""))
                    incoming_alloc_raw = meta.get("allocated_gpu_ids")
                    incoming_alloc = (
                        sorted({gid for x in incoming_alloc_raw if (gid := _as_gpu_id(x)) is not None})
                        if isinstance(incoming_alloc_raw, list)
                        else []
                    )
                    if incoming_reason_ids:
                        meta["allocated_gpu_ids"] = incoming_reason_ids
                    elif incoming_alloc:
                        meta["allocated_gpu_ids"] = incoming_alloc
                    else:
                        prev_confirmed = _confirmed_gpu_ids_from_meta(prev)
                        if prev_confirmed:
                            meta["allocated_gpu_ids"] = prev_confirmed

                meta["run_name"] = run_name
                meta["received_at"] = time.time()
                meta["deadman_alerted"] = False
                if metrics_bytes is not None:
                    tmp_m = data_dir / f".{run_name}.{os.getpid()}.{threading.get_ident()}.tmp.jsonl"
                    tmp_m.write_bytes(metrics_bytes)
                    os.replace(tmp_m, data_dir / f"{run_name}.metrics.jsonl")
                    meta["has_metrics_jsonl"] = True
                else:
                    meta["has_metrics_jsonl"] = (data_dir / f"{run_name}.metrics.jsonl").exists()
                meta["has_eval_json"] = (data_dir / "evals" / f"{run_name}.eval.json").exists()

                tmp_html = data_dir / f".{run_name}.{os.getpid()}.{threading.get_ident()}.tmp.html"
                tmp_html.write_text(html_str, encoding="utf-8")
                os.replace(tmp_html, data_dir / f"{run_name}.html")
                _atomic_write_json(meta_path, meta)

            if was_alerted and str(meta.get("status", "running")).lower() == "running":
                url = _build_run_url(run_name, public_base_url=public_base_url, view_token=view_token)
                title = f"[心跳恢复] {run_name} 已恢复上报"
                md = f"### {title}\n- **任务**: `{run_name}`\n- **当前轮次**: `iter {meta.get('iteration', 0)}`"
                threading.Thread(
                    target=notify_fn,
                    args=(title, md),
                    kwargs={"dashboard_url": url},
                    daemon=True,
                ).start()

            self._send(HTTPStatus.OK, b'{"ok":true}\n', "application/json")

        def log_message(self, fmt: str, *args) -> None:
            print(f"[dashboard_receiver] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def urlparse_compat(path: str):
    return urllib.parse.urlparse(path)


def create_server(
    host: str,
    port: int,
    data_dir: Path,
    upload_token: str,
    view_token: str = "",
    *,
    public_base_url: str = "",
    meta_lock: threading.Lock | None = None,
    notify_fn: Callable[..., Any] = send_wechat_alert,
    min_free_bytes: int = DEFAULT_MIN_FREE_BYTES,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        (host, port),
        make_handler(
            data_dir,
            upload_token,
            view_token,
            meta_lock=meta_lock,
            public_base_url=public_base_url,
            notify_fn=notify_fn,
            min_free_bytes=min_free_bytes,
            disk_usage_fn=disk_usage_fn,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Private HTTP receiver + dead-man monitor for AutoTavern RL dashboards")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--data-dir", default="./dashboards")
    ap.add_argument("--token", default=os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", ""))
    ap.add_argument("--view-token", default=os.environ.get("AUTOTAVERN_VIEW_TOKEN", ""))
    ap.add_argument("--public-url", default=os.environ.get("AUTOTAVERN_DASHBOARD_PUBLIC_URL", ""))
    ap.add_argument("--deadman-timeout-s", type=float, default=900.0, help="Alert if running job silent >= seconds")
    ap.add_argument("--check-interval-s", type=float, default=60.0, help="Background heartbeat check interval seconds")
    ap.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_BYTES / 1024**3,
        help="Reject artifact uploads (HTTP 507 + alert) when the data-dir disk has less free space than this",
    )
    args = ap.parse_args()

    if not args.token:
        raise SystemExit("ERROR: Provide --token or set AUTOTAVERN_DASHBOARD_TOKEN")

    data_dir = Path(args.data_dir)
    meta_lock = threading.Lock()
    stop_event, _ = start_deadman_monitor(
        data_dir,
        timeout_s=args.deadman_timeout_s,
        check_interval_s=args.check_interval_s,
        public_base_url=args.public_url,
        view_token=args.view_token,
        lock=meta_lock,
    )
    srv = create_server(
        args.host,
        args.port,
        data_dir,
        args.token,
        args.view_token,
        public_base_url=args.public_url,
        meta_lock=meta_lock,
        min_free_bytes=int(args.min_free_gb * 1024**3),
    )
    print(
        f"[dashboard_receiver] Listening on http://{args.host}:{args.port} "
        f"(dir={data_dir}, deadman={args.deadman_timeout_s:.0f}s / {args.check_interval_s:.0f}s)",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        stop_event.set()
        srv.server_close()


if __name__ == "__main__":
    main()
