"""Zero-dependency single-file HTML training dashboard, run lifecycle status, and HTTP push hook."""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from autotavern_rl.watchdog import (
    RUN_STATUSES,
    build_dashboard_url,
    send_wechat_notification,
)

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

_ACTION_CHART_SPECS: tuple[tuple[str, str, str], ...] = (
    ("play_mag", "Play/Mag", "#38bdf8"),
    ("buy", "Buy", "#4ade80"),
    ("move", "Move", "#f87171"),
    ("end_turn", "EndTurn", "#fbbf24"),
    ("refresh", "Refresh", "#a78bfa"),
    ("freeze", "Freeze", "#22d3ee"),
    ("sell", "Sell", "#fb923c"),
    ("upgrade", "Upgrade", "#f472b6"),
)


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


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


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def read_run_status(run_dir: Path) -> dict[str, Any]:
    status_path = run_dir / "status.json"
    if not status_path.exists():
        return {}
    try:
        data = json.loads(status_path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_run_status(
    run_dir: Path,
    status: str,
    reason: str = "",
    *,
    health: str | None = None,
    alerts: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Atomically write run lifecycle status (`status.json`) for dashboard & dead-man switch."""
    if status not in RUN_STATUSES:
        raise ValueError(f"Unsupported run status {status!r}; expected one of {RUN_STATUSES}")
    run_dir.mkdir(parents=True, exist_ok=True)
    prev = read_run_status(run_dir)
    now = time.time()
    if health is None:
        if status in ("halted_anomaly", "failed"):
            health = "HALTED"
        else:
            health = str(prev.get("health", "HEALTHY"))
    if alerts is None:
        alert_list = list(prev.get("alerts") or [])
    else:
        alert_list = [dict(a) for a in alerts]

    payload = {
        "status": status,
        "reason": reason,
        "health": health,
        "alerts": alert_list,
        "updated_at": now,
        "updated_at_cn": _format_ts_cn(now),
    }
    target = run_dir / "status.json"
    tmp = run_dir / f".status.{os.getpid()}.tmp.json"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return payload


def report_run_status(
    run_dir: Path,
    status: str,
    reason: str = "",
    *,
    health: str | None = None,
    alerts: Sequence[dict[str, Any]] | None = None,
    push: bool = True,
    notify: bool = False,
    notify_title: str | None = None,
    notify_md: str | None = None,
) -> dict[str, Any]:
    """Update status.json, regenerate dashboard HTML, optionally push to VPS and notify WeChat."""
    write_run_status(run_dir, status, reason=reason, health=health, alerts=alerts)
    _, doc, summary = write_dashboard(run_dir)
    if push:
        push_dashboard_if_configured(run_dir, doc, summary)
    if notify:
        url = build_dashboard_url(run_dir.name)
        title = notify_title or f"[{status.upper()}] {run_dir.name}"
        md = notify_md or f"### {title}\n- **状态**: `{status}`\n- **说明**: {reason or '-'}"
        send_wechat_notification(title, md, dashboard_url=url)
    return summary


def load_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    if not metrics_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def load_resource_samples(
    resources_path: Path,
    *,
    max_samples: int = 360,
    max_read_bytes: int = 4 * 1024 * 1024,
) -> list[dict[str, Any]]:
    """Safely tail-read `resources.jsonl` using bounded FD reads and reverse parsing."""
    if not resources_path.is_file():
        return []
    try:
        with open(resources_path, "rb") as f:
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
                if max_samples > 0 and len(out) >= max_samples:
                    break
        except json.JSONDecodeError:
            continue
    out.reverse()
    return out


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


def _parse_status_reason_gpu_ids(status_reason: str) -> list[int]:
    if not status_reason:
        return []
    m = _STATUS_GPU_RE.search(status_reason)
    if not m:
        return []
    return sorted({int(tok.strip()) for tok in m.group(1).split(",") if tok.strip().isdigit()})


def select_task_gpu_ids(
    metrics_rows: Sequence[dict[str, Any]] | None = None,
    resource_samples: Sequence[dict[str, Any]] | None = None,
    *,
    world_size: int | None = None,
    status_reason: str = "",
    explicit_gpu_ids: Sequence[int] | None = None,
) -> list[int]:
    """Identify ONLY the physical GPU IDs occupied by this training task.

    Priority:
      1. `explicit_gpu_ids` (confirmed allocation, filtered to observed GPUs)
      2. GPU list parsed from `status_reason` (e.g. `已分配 GPU [4, 5, 6, 7]`)
      3. All observed GPUs when count <= `world_size` AND at least one GPU shows task activity
      4. Heuristic excluding foreign-user (`foreign_pids > 0`) and idle GPUs (never pads with idle/foreign).
    """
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
                "res_mem": [],
                "res_util": [],
                "met_mem": [],
                "met_util": [],
            },
        )

    for s in r_samples:
        if not isinstance(s, dict):
            continue
        for g in s.get("gpus") or ():
            if not isinstance(g, dict):
                continue
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            if _is_finite(g.get("foreign_pids")):
                st["max_foreign_pids"] = max(st["max_foreign_pids"], float(g["foreign_pids"]))
            if _is_finite(g.get("mem_used_mb")):
                mv = float(g["mem_used_mb"])
                st["max_mem_used_mb"] = max(st["max_mem_used_mb"], mv)
                st["res_mem"].append(mv)
            if _is_finite(g.get("util")):
                uv = float(g["util"])
                st["max_util"] = max(st["max_util"], uv)
                st["res_util"].append(uv)

    for r in m_rows:
        if not isinstance(r, dict):
            continue
        res = r.get("resources")
        if not isinstance(res, dict):
            continue
        for g in res.get("gpus") or ():
            if not isinstance(g, dict):
                continue
            gid = _as_gpu_id(g.get("id"))
            if gid is None:
                continue
            st = _slot(gid)
            if _is_finite(g.get("foreign_pids_max")):
                st["max_foreign_pids"] = max(st["max_foreign_pids"], float(g["foreign_pids_max"]))
            for mk in ("mem_used_mb_max", "mem_used_mb_mean"):
                if _is_finite(g.get(mk)):
                    st["max_mem_used_mb"] = max(st["max_mem_used_mb"], float(g[mk]))
            if _is_finite(g.get("mem_used_mb_mean")):
                st["met_mem"].append(float(g["mem_used_mb_mean"]))
            for uk in ("util_max", "util_mean"):
                if _is_finite(g.get(uk)):
                    st["max_util"] = max(st["max_util"], float(g[uk]))
            if _is_finite(g.get("util_mean")):
                st["met_util"].append(float(g["util_mean"]))

    observed = set(stats.keys())
    if not observed:
        return []

    # Priority 1: explicit confirmed allocation
    if explicit_gpu_ids is not None:
        matched = sorted({gid for x in explicit_gpu_ids if (gid := _as_gpu_id(x)) is not None and gid in observed})
        if matched:
            return matched

    # Priority 2: GPU list embedded in status_reason (e.g. lab_guard)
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

    # Priority 3: telemetry already filtered to <= world_size GPUs (require activity so all-idle CPU hosts return [])
    if eff_ws is not None and len(observed) <= eff_ws:
        if any(_is_active(g) for g in observed):
            return sorted(observed)
        return []

    # Priority 4: score fallback strictly excluding foreign-user and idle GPUs (never pads)
    eligible = [g for g in observed if stats[g]["max_foreign_pids"] == 0.0 and _is_active(g)]
    if not eligible:
        return []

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

    ranked = sorted(eligible, key=_gpu_score, reverse=True)
    if eff_ws is not None:
        return sorted(ranked[:eff_ws])
    return sorted(ranked)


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

    # Prefer recent 10s resource samples (last 6 samples ~ 60s to smooth rollout/update sawtooth)
    matched_samples: list[list[dict[str, Any]]] = []
    for s in resource_samples:
        if not isinstance(s, dict):
            continue
        gs = [g for g in (s.get("gpus") or ()) if isinstance(g, dict) and _as_gpu_id(g.get("id")) in wanted]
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

    # Fallback to latest metrics row containing resources.gpus
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        if not isinstance(res, dict):
            continue
        gs = [g for g in (res.get("gpus") or ()) if isinstance(g, dict) and _as_gpu_id(g.get("id")) in wanted]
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


def read_log_tail(log_path: Path, max_lines: int = 60) -> str:
    if not log_path.exists():
        return "(train.log not created yet)"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]) if lines else "(train.log is empty)"


def _svg_line_chart(
    title: str,
    xs: Sequence[float],
    series: Sequence[tuple[str, Sequence[float | None], str]],
    *,
    y_min: float | None = None,
    y_max: float | None = None,
    target_y: float | None = None,
    target_label: str = "",
    unit: str = "",
    empty_text: str = "Waiting for training iterations...",
) -> str:
    width, height = 560, 220
    pad_l, pad_r, pad_t, pad_b = 52, 16, 20, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    finite_xs = [float(x) for x in xs if _is_finite(x)]
    all_ys = [float(v) for _, ys, _ in series for x, v in zip(xs, ys) if _is_finite(x) and _is_finite(v)]
    if target_y is not None and all_ys:
        all_ys.append(target_y)
    if not finite_xs or not all_ys:
        return (
            f'<div class="card"><h3>{html.escape(title)}</h3>'
            f'<div class="empty">{html.escape(empty_text)}</div></div>'
        )

    lo = min(all_ys) if y_min is None else y_min
    hi = max(all_ys) if y_max is None else y_max
    if hi <= lo:
        hi = lo + 1.0
    margin = (hi - lo) * 0.08
    if y_min is None:
        lo -= margin
    if y_max is None:
        hi += margin

    x_lo, x_hi = min(finite_xs), max(finite_xs)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0

    def px(x: float) -> float:
        return pad_l + (x - x_lo) / (x_hi - x_lo) * plot_w

    def py(y: float) -> float:
        clamped = min(max(y, lo), hi)
        return pad_t + (1.0 - (clamped - lo) / (hi - lo)) * plot_h

    grid_svg: list[str] = []
    for k in range(5):
        frac = k / 4.0
        yv = lo + (hi - lo) * (1.0 - frac)
        gy = pad_t + frac * plot_h
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="10">{yv:.2f}{html.escape(unit)}</text>'
        )

    x_ticks = [x_lo, (x_lo + x_hi) * 0.5, x_hi]
    for xv in x_ticks:
        gx = px(xv)
        grid_svg.append(
            f'<text x="{gx:.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="#9aa4b2" font-size="10">iter {int(round(xv))}</text>'
        )

    target_svg = ""
    if target_y is not None and lo <= target_y <= hi:
        ty = py(target_y)
        lbl = html.escape(target_label or f"target {target_y}")
        target_svg = (
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
            f'stroke="#22c55e" stroke-width="1.2" stroke-dasharray="5,4"/>'
            f'<text x="{width - pad_r - 4}" y="{ty - 4:.1f}" text-anchor="end" '
            f'fill="#4ade80" font-size="10">{lbl}</text>'
        )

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
            if len(pts) <= 20:
                for pt in pts:
                    cx, cy = pt.split(",")
                    paths_svg.append(f'<circle cx="{cx}" cy="{cy}" r="2.8" fill="{color}"/>')
            else:
                lx, ly = pts[-1].split(",")
                paths_svg.append(f'<circle cx="{lx}" cy="{ly}" r="3" fill="{color}"/>')
        last_val = f"{valid_pairs[-1][1]:.3f}{unit}" if valid_pairs else "-"
        legend_parts.append(
            f'<span class="leg"><i style="background:{color}"></i>'
            f'{html.escape(name)}: <b>{html.escape(last_val)}</b></span>'
        )

    svg = (
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">'
        f'{"".join(grid_svg)}{target_svg}{"".join(paths_svg)}</svg>'
    )
    return (
        f'<div class="card"><div class="card-hd"><h3>{html.escape(title)}</h3>'
        f'<div class="legend">{"".join(legend_parts)}</div></div>{svg}</div>'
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
        for g in s.get("gpus") or ():
            if not isinstance(g, dict):
                continue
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
    show_standalone_link: bool = True,
) -> str:
    if not task_gpu_ids:
        return ""
    wanted = set(task_gpu_ids)

    # Collect per-GPU recent 10s samples and latest metrics fallback
    per_gpu_res: dict[int, list[dict[str, Any]]] = {gid: [] for gid in task_gpu_ids}
    for s in resource_samples[-180:]:
        if not isinstance(s, dict):
            continue
        for g in s.get("gpus") or ():
            if not isinstance(g, dict):
                continue
            gid = _as_gpu_id(g.get("id"))
            if gid in per_gpu_res:
                per_gpu_res[gid].append(g)

    latest_met_gpu: dict[int, dict[str, Any]] = {}
    for r in reversed(metrics_rows):
        res = r.get("resources") if isinstance(r, dict) else None
        if not isinstance(res, dict):
            continue
        for g in res.get("gpus") or ():
            if not isinstance(g, dict):
                continue
            gid = _as_gpu_id(g.get("id"))
            if gid in wanted and gid not in latest_met_gpu:
                latest_met_gpu[gid] = g
        if len(latest_met_gpu) == len(wanted):
            break

    # Host stats (latest finite from resource_samples, else latest metrics_rows.resources)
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

    # Per-iteration GPU trends from metrics_rows["resources"] (occupied GPUs ONLY)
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
        if not isinstance(res, dict):
            continue
        gs = [g for g in (res.get("gpus") or ()) if isinstance(g, dict) and _as_gpu_id(g.get("id")) in wanted]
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
    quoted_run = urllib.parse.quote(run_name, safe="")
    gpu_path = f"/runs/{quoted_run}/gpu.html" if run_name.endswith(".gpu") else f"/runs/{quoted_run}.gpu.html"
    standalone_btn = (
        f'<a class="gpu-open-link" href="{html.escape(gpu_path)}" '
        f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">独立 GPU 实时页 &rarr;</a>'
        if show_standalone_link
        else ""
    )

    return (
        f'<section id="gpu-monitor-section" class="gpu-section">'
        f'<div class="gpu-sec-hd">'
        f'<div class="gpu-sec-title"><h2>Occupied GPU Monitor</h2>'
        f'<span class="gpu-badge">{len(task_gpu_ids)} GPUs: {html.escape(gpu_list_label)}</span></div>'
        f'<div class="gpu-sec-right">{host_html}{standalone_btn}</div>'
        f'</div>'
        f'<div class="gpu-cards">{"".join(gpu_cards)}</div>'
        f'{wave_html}'
        f'{iter_grid_html}'
        f'</section>'
    )


def _latest_finite(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    for r in reversed(rows):
        if _is_finite(r.get(key)):
            return float(r[key])
    return None


def build_summary(
    run_dir: Path,
    rows: list[dict[str, Any]],
    resource_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = time.time()
    status_obj = read_run_status(run_dir)
    status = str(status_obj.get("status") or ("running" if rows else "waiting_gpu"))
    status_reason = str(status_obj.get("reason") or "")
    health = str(status_obj.get("health") or ("HALTED" if status in ("halted_anomaly", "failed") else "HEALTHY"))
    alerts = list(status_obj.get("alerts") or [])
    status_ts = float(status_obj["updated_at"]) if _is_finite(status_obj.get("updated_at")) else 0.0
    samples = load_resource_samples(run_dir / "resources.jsonl") if resource_samples is None else resource_samples

    if not rows:
        ts = status_ts if status_ts > 0.0 else now
        confirmed_ids = _parse_status_reason_gpu_ids(status_reason)
        task_gpu_ids = select_task_gpu_ids([], samples, world_size=None, status_reason=status_reason)
        gpu_summary = _compute_gpu_summary(task_gpu_ids, [], samples)
        return {
            "run_name": run_dir.name,
            "status": status,
            "status_reason": status_reason,
            "health": health,
            "alerts": alerts,
            "iteration": 0,
            "total_decisions": 0,
            "elapsed_s": 0.0,
            "avg_placement": None,
            "best_placement": None,
            "top1_rate": None,
            "top4_rate": None,
            "decisions_per_sec": None,
            "decisions_per_game": None,
            "explained_variance": None,
            "entropy": None,
            "norm_entropy": None,
            "tb_decision_acc": None,
            "eval_avg_placement": None,
            "action_fracs": None,
            "allocated_gpu_ids": confirmed_ids or None,
            **gpu_summary,
            "updated_at": ts,
            "updated_at_cn": _format_ts_cn(ts),
        }

    last = rows[-1]
    placements = [float(r["avg_placement"]) for r in rows if _is_finite(r.get("avg_placement"))]
    if _is_finite(last.get("elapsed_s")):
        elapsed_s = float(last["elapsed_s"])
    else:
        elapsed_s = sum(
            float(r.get("iter_s", 0.0))
            if _is_finite(r.get("iter_s"))
            else (
                float(r.get("aligned_samples_per_rank", 0.0))
                * float(r.get("world_size", 1.0))
                / max(1.0, float(r.get("decisions_per_sec", 1.0)))
            )
            for r in rows
        )
    games = max(1.0, float(last.get("completed_games", 1.0)))
    iter_dec = float(last.get("aligned_samples_per_rank", 0.0)) * float(last.get("world_size", 1.0))
    dec_per_game = float(last["decisions_per_game"]) if _is_finite(last.get("decisions_per_game")) else (iter_dec / games)
    metric_ts = float(last["wall_time_s"]) if _is_finite(last.get("wall_time_s")) else now
    ts = max(metric_ts, status_ts)

    norm_ent = _latest_finite(rows, "norm_entropy")
    tb_acc = _latest_finite(rows, "tb_decision_acc")
    eval_pl = _latest_finite(rows, "eval_avg_placement")
    latest_fracs = next((r["action_fracs"] for r in reversed(rows) if isinstance(r.get("action_fracs"), dict)), None)
    ws_selector = _safe_int(last.get("world_size"), 0) if _is_finite(last.get("world_size")) else None
    ws_selector = ws_selector if (ws_selector is not None and ws_selector > 0) else None
    ws_display = ws_selector if ws_selector is not None else 1
    confirmed_ids = _parse_status_reason_gpu_ids(status_reason)
    task_gpu_ids = select_task_gpu_ids(rows, samples, world_size=ws_selector, status_reason=status_reason)
    gpu_summary = _compute_gpu_summary(task_gpu_ids, rows, samples)

    return {
        "run_name": run_dir.name,
        "status": status,
        "status_reason": status_reason,
        "health": health,
        "alerts": alerts,
        "iteration": _safe_int(last.get("iteration"), len(rows)),
        "total_decisions": _safe_int(last.get("total_decisions"), 0),
        "elapsed_s": round(elapsed_s, 1),
        "avg_placement": round(float(last["avg_placement"]), 3) if _is_finite(last.get("avg_placement")) else None,
        "best_placement": round(min(placements), 3) if placements else None,
        "top1_rate": round(float(last["top1_rate"]), 4) if _is_finite(last.get("top1_rate")) else None,
        "top4_rate": round(float(last["top4_rate"]), 4) if _is_finite(last.get("top4_rate")) else None,
        "decisions_per_sec": round(float(last["decisions_per_sec"]), 1) if _is_finite(last.get("decisions_per_sec")) else None,
        "decisions_per_game": round(dec_per_game, 1),
        "explained_variance": round(float(last["explained_variance"]), 4) if _is_finite(last.get("explained_variance")) else None,
        "entropy": round(float(last["entropy"]), 3) if _is_finite(last.get("entropy")) else None,
        "norm_entropy": round(norm_ent, 4) if norm_ent is not None else None,
        "tb_decision_acc": round(tb_acc, 4) if tb_acc is not None else None,
        "eval_avg_placement": round(eval_pl, 3) if eval_pl is not None else None,
        "action_fracs": latest_fracs,
        "precision": str(last.get("precision", "fp32")),
        "world_size": ws_display,
        "allocated_gpu_ids": confirmed_ids or None,
        **gpu_summary,
        "updated_at": ts,
        "updated_at_cn": _format_ts_cn(ts),
    }


def _render_health_banner(summary: dict[str, Any]) -> str:
    status = str(summary.get("status", "running")).lower()
    health = str(summary.get("health", "HEALTHY")).upper()
    reason = str(summary.get("status_reason") or "")
    alerts = summary.get("alerts") or []

    if health == "HALTED" or status in ("halted_anomaly", "failed"):
        cls = "banner halt"
        badge = "HALTED"
    elif status == "waiting_gpu":
        cls = "banner wait"
        badge = "WAITING_GPU"
    elif health == "WARNING":
        cls = "banner warn"
        badge = "WARNING"
    else:
        cls = "banner ok"
        badge = "HEALTHY"

    status_label = status.upper()
    reason_html = f'<span class="b-reason">{html.escape(reason)}</span>' if reason else ""
    wait_note = (
        '<div class="b-note">实验室共享卡礼让排队中：VPS 15 分钟失联死人开关已自动暂停，避免误报。</div>'
        if status == "waiting_gpu"
        else ""
    )

    alert_items: list[str] = []
    for al in alerts:
        lvl = str(al.get("level", "warn")).lower()
        lvl_tag = "熔断" if lvl == "halt" else ("喜报" if lvl == "milestone" else "告警")
        al_title = html.escape(str(al.get("title", "")))
        al_msg = html.escape(str(al.get("message", "")))
        al_sug = html.escape(str(al.get("suggestion", "")))
        sug_html = f'<div class="al-sug">建议：{al_sug}</div>' if al_sug else ""
        alert_items.append(
            f'<li class="al-{html.escape(lvl)}"><b>[{lvl_tag}] {al_title}</b> — {al_msg}{sug_html}</li>'
        )
    alerts_html = f'<ul class="b-alerts">{"".join(alert_items)}</ul>' if alert_items else ""

    return (
        f'<section class="{cls}">'
        f'<div class="b-top">'
        f'<span class="pill pill-{html.escape(badge.lower())}">{html.escape(badge)}</span>'
        f'<span class="pill pill-st">{html.escape(status_label)}</span>'
        f'{reason_html}'
        f'</div>'
        f'{wait_note}{alerts_html}'
        f'</section>'
    )


def render_dashboard_html(
    run_dir: Path,
    title: str | None = None,
    log_tail_lines: int = 60,
) -> tuple[str, dict[str, Any]]:
    rows = load_metrics(run_dir / "metrics.jsonl")
    resource_samples = load_resource_samples(run_dir / "resources.jsonl")
    summary = build_summary(run_dir, rows, resource_samples=resource_samples)
    page_title = title or f"AutoTavern RL - {run_dir.name}"

    xs = [float(r["iteration"]) if _is_finite(r.get("iteration")) else float(idx + 1) for idx, r in enumerate(rows)]
    places: list[float | None] = [float(r["avg_placement"]) if _is_finite(r.get("avg_placement")) else None for r in rows]
    eval_places: list[float | None] = [
        float(r["eval_avg_placement"]) if _is_finite(r.get("eval_avg_placement")) else None for r in rows
    ]
    top1s: list[float | None] = [float(r["top1_rate"]) * 100.0 if _is_finite(r.get("top1_rate")) else None for r in rows]
    top4s: list[float | None] = [float(r["top4_rate"]) * 100.0 if _is_finite(r.get("top4_rate")) else None for r in rows]
    evs: list[float | None] = [
        float(r["explained_variance"]) if _is_finite(r.get("explained_variance")) else None for r in rows
    ]
    paccs: list[float | None] = [float(r["placement_acc"]) if _is_finite(r.get("placement_acc")) else None for r in rows]
    ents: list[float | None] = [float(r["entropy"]) if _is_finite(r.get("entropy")) else None for r in rows]
    norm_ents: list[float | None] = [
        float(r["norm_entropy"]) if _is_finite(r.get("norm_entropy")) else None for r in rows
    ]
    kls: list[float | None] = [float(r["approx_kl"]) * 100.0 if _is_finite(r.get("approx_kl")) else None for r in rows]
    fps_list: list[float | None] = [
        float(r["decisions_per_sec"]) if _is_finite(r.get("decisions_per_sec")) else None for r in rows
    ]
    dec_per_game_list: list[float | None] = [
        float(r["decisions_per_game"])
        if _is_finite(r.get("decisions_per_game"))
        else (
            (float(r.get("aligned_samples_per_rank", 0.0)) * float(r.get("world_size", 1.0)))
            / max(1.0, float(r.get("completed_games", 1.0)))
        )
        for r in rows
    ]
    iter_s_list: list[float | None] = [float(r["iter_s"]) if _is_finite(r.get("iter_s")) else None for r in rows]
    roll_s_list: list[float | None] = [float(r["rollout_s"]) if _is_finite(r.get("rollout_s")) else None for r in rows]
    upd_s_list: list[float | None] = [float(r["update_s"]) if _is_finite(r.get("update_s")) else None for r in rows]

    tb_dec_accs: list[float | None] = [
        float(r["tb_decision_acc"]) * 100.0 if _is_finite(r.get("tb_decision_acc")) else None for r in rows
    ]
    tb_full_accs: list[float | None] = [
        float(r["tb_full_acc"]) * 100.0 if _is_finite(r.get("tb_full_acc")) else None for r in rows
    ]

    action_series: list[tuple[str, list[float | None], str]] = []
    for key, label, color in _ACTION_CHART_SPECS:
        ys = [
            float(r["action_fracs"][key]) * 100.0
            if isinstance(r.get("action_fracs"), dict) and _is_finite(r["action_fracs"].get(key))
            else None
            for r in rows
        ]
        action_series.append((label, ys, color))

    run_mode = str(rows[-1].get("mode", "bots")) if rows else "bots"
    if run_mode == "mixed":
        place_title = "Avg Placement (4v4 Train vs 1v7 Greedy Eval, Lower is Better)"
        train_place_label = "train_4v4_place"
    elif run_mode == "selfplay":
        place_title = "Avg Placement (8-Seat Self-Play vs 1v7 Eval, Lower is Better)"
        train_place_label = "train_selfplay_place"
    else:
        place_title = "Avg Placement (1v7 Bots, Lower is Better)"
        train_place_label = "train_place"

    eval_hier_places = [
        float(r["eval_hier_avg_placement"]) if _is_finite(r.get("eval_hier_avg_placement")) else None for r in rows
    ]
    place_series: list[tuple[str, Sequence[float | None], str]] = [(train_place_label, places, "#38bdf8")]
    if any(v is not None for v in eval_places):
        place_series.append(("eval_1v7_place", eval_places, "#4ade80"))
    if any(v is not None for v in eval_hier_places):
        place_series.append(("eval_hier_place", eval_hier_places, "#22d3ee"))

    charts = [
        _svg_line_chart(
            place_title,
            xs,
            place_series,
            y_min=1.0,
            y_max=8.0,
            target_y=3.5,
            target_label="Rung 1 Gate (3.5)",
        ),
        _svg_line_chart(
            "Top-4 & Top-1 Rates (%)",
            xs,
            [("top4 %", top4s, "#4ade80"), ("top1 %", top1s, "#facc15")],
            y_min=0.0,
            y_max=100.0,
            unit="%",
        ),
        _svg_line_chart(
            "Value Explained Variance & Placement Acc",
            xs,
            [("EV", evs, "#a78bfa"), ("p_acc", paccs, "#fb923c")],
            y_min=-0.2,
            y_max=1.05,
        ),
        _svg_line_chart(
            "Normalized Entropy (H / ln(K_valid), K>=2)",
            xs,
            [("norm_entropy", norm_ents, "#34d399")],
            y_min=0.0,
            y_max=1.0,
            target_y=0.12,
            target_label="Collapse Warning (0.12)",
            empty_text="Waiting for normalized entropy metrics...",
        ),
        _svg_line_chart(
            "Tavern Action Breakdown (%)",
            xs,
            action_series,
            y_min=0.0,
            y_max=100.0,
            unit="%",
            empty_text="Waiting for action breakdown metrics...",
        ),
        _svg_line_chart(
            "TavernBench 30-Task Accuracy (%)",
            xs,
            [("decision_acc %", tb_dec_accs, "#38bdf8"), ("full_play_acc %", tb_full_accs, "#c084fc")],
            y_min=0.0,
            y_max=100.0,
            unit="%",
            empty_text="Waiting for periodic TavernBench evaluation...",
        ),
        _svg_line_chart(
            "Policy Entropy & Approx KL",
            xs,
            [("entropy", ents, "#f472b6"), ("approx_kl x100", kls, "#2dd4bf")],
        ),
        _svg_line_chart(
            "Decisions / Game (Action-Loop Health Monitor)",
            xs,
            [("dec/game", dec_per_game_list, "#fbbf24")],
            y_min=0.0,
            target_y=600.0,
            target_label="Loop Warning (600)",
        ),
        _svg_line_chart(
            "Throughput (dec/s) & Iteration Timing",
            xs,
            [("dec/s", fps_list, "#60a5fa")],
            y_min=0.0,
        ),
    ]
    if any(v is not None and v > 0 for v in iter_s_list):
        charts.append(
            _svg_line_chart(
                "Iteration Duration Breakdown (seconds)",
                xs,
                [
                    ("total_s", iter_s_list, "#e2e8f0"),
                    ("rollout_s", roll_s_list, "#38bdf8"),
                    ("update_s", upd_s_list, "#f87171"),
                ],
                y_min=0.0,
                unit="s",
            )
        )

    dpg = summary["decisions_per_game"]
    dpg_cls = "warn" if (dpg is not None and dpg > 600.0) else ""
    nent = summary.get("norm_entropy")
    nent_cls = "warn" if (nent is not None and nent < 0.12) else ""
    place_str = f"{summary['avg_placement']:.2f}" if summary["avg_placement"] is not None else "-"
    best_str = f"best {summary['best_placement']:.2f}" if summary["best_placement"] is not None else "-"
    top4_str = f"{summary['top4_rate'] * 100:.1f}%" if summary["top4_rate"] is not None else "-"
    top1_str = f"top1 {summary['top1_rate'] * 100:.1f}%" if summary["top1_rate"] is not None else "-"
    ev_str = f"{summary['explained_variance']:.3f}" if summary["explained_variance"] is not None else "-"
    nent_str = f"{nent:.3f}" if nent is not None else "-"
    ent_str = f"{summary['entropy']:.2f}" if summary["entropy"] is not None else "-"
    tb_str = f"{summary['tb_decision_acc'] * 100:.1f}%" if summary.get("tb_decision_acc") is not None else "-"
    eval_pl_str = (
        f"eval {summary['eval_avg_placement']:.2f}" if summary.get("eval_avg_placement") is not None else "no eval yet"
    )
    fps_str = f"{summary['decisions_per_sec']:.0f}/s" if summary["decisions_per_sec"] is not None else "-"
    dpg_str = f"{dpg:.0f}/g" if dpg is not None else "-"

    health_banner = _render_health_banner(summary)
    gpu_section_html = _render_gpu_monitor_section(
        run_dir.name,
        summary.get("gpu_ids") or [],
        rows,
        resource_samples,
    )
    quoted_run = urllib.parse.quote(run_dir.name, safe="")
    gpu_hdr_path = f"/runs/{quoted_run}/gpu.html" if run_dir.name.endswith(".gpu") else f"/runs/{quoted_run}.gpu.html"
    gpu_header_link = (
        f' | <a href="{html.escape(gpu_hdr_path)}" '
        f'onclick="location.href=this.getAttribute(\'href\')+location.search;return false;">GPU Monitor</a>'
    )
    log_tail = html.escape(read_log_tail(run_dir / "train.log", max_lines=log_tail_lines))

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>{html.escape(page_title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family: -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:1240px; margin:0 auto; padding:16px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:8px; margin-bottom:12px; border-bottom:1px solid #242c3c; padding-bottom:10px; }}
  h1 {{ font-size:20px; margin:0; color:#f8fafc; }}
  .meta {{ font-size:12px; color:#94a3b8; }}
  .banner {{ border-radius:10px; padding:12px 14px; margin-bottom:14px; border:1px solid #242c3c; background:#161d2b; }}
  .banner.ok {{ border-color:#15803d; background:#0d1f17; }}
  .banner.wait {{ border-color:#2563eb; background:#0f1a2e; }}
  .banner.warn {{ border-color:#d97706; background:#231b0e; }}
  .banner.halt {{ border-color:#dc2626; background:#281115; }}
  .b-top {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:0.4px; }}
  .pill-healthy {{ background:#16a34a; color:#fff; }}
  .pill-waiting_gpu {{ background:#2563eb; color:#fff; }}
  .pill-warning {{ background:#d97706; color:#111827; }}
  .pill-halted {{ background:#dc2626; color:#fff; }}
  .pill-st {{ background:#242c3c; color:#cbd5e1; }}
  .b-reason {{ font-size:13px; color:#e2e8f0; }}
  .b-note {{ font-size:12px; color:#93c5fd; margin-top:6px; }}
  .b-alerts {{ margin:8px 0 0 0; padding-left:18px; font-size:12px; line-height:1.5; }}
  .b-alerts li {{ margin-bottom:4px; }}
  .al-sug {{ color:#cbd5e1; opacity:0.9; margin-top:2px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .kpi .lbl {{ font-size:11px; color:#94a3b8; text-transform:uppercase; }}
  .kpi .val {{ font-size:21px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .kpi .sub {{ font-size:11px; color:#94a3b8; margin-top:2px; }}
  .kpi.warn {{ border-color:#f59e0b; }}
  .kpi.warn .val {{ color:#fbbf24; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:12px; }}
  .card {{ background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .card-hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px; }}
  .card h3 {{ font-size:13px; margin:0; color:#cbd5e1; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:10px; font-size:11px; color:#cbd5e1; }}
  .leg i {{ display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }}
  svg.chart {{ width:100%; height:auto; display:block; }}
  .empty {{ padding:36px 12px; text-align:center; color:#64748b; font-size:13px; }}
  .logbox {{ margin-top:14px; background:#0b0f17; border:1px solid #242c3c; border-radius:10px; padding:12px; }}
  .logbox h3 {{ font-size:13px; margin:0 0 8px 0; color:#cbd5e1; }}
  pre {{ margin:0; font-size:11px; line-height:1.45; color:#cbd5e1; overflow-x:auto; max-height:360px; white-space:pre-wrap; word-break:break-word; }}
  a {{ color:#38bdf8; text-decoration:none; }}
  .gpu-section {{ margin-bottom:16px; background:#121824; border:1px solid #243044; border-radius:12px; padding:14px; }}
  .gpu-sec-hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }}
  .gpu-sec-title {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .gpu-sec-title h2 {{ font-size:15px; margin:0; color:#f8fafc; }}
  .gpu-badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; background:#1e3a5f; color:#7dd3fc; }}
  .gpu-sec-right {{ display:flex; flex-wrap:wrap; align-items:center; gap:12px; }}
  .gpu-host {{ font-size:12px; color:#94a3b8; }}
  .gpu-host b {{ color:#e2e8f0; }}
  .gpu-open-link {{ font-size:12px; font-weight:600; padding:4px 10px; border-radius:7px; background:#1b283d; border:1px solid #2e4363; color:#7dd3fc; }}
  .gpu-open-link:hover {{ border-color:#38bdf8; color:#e0f2fe; }}
  .gpu-cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-bottom:12px; }}
  .gpu-card {{ background:#161d2b; border:1px solid #242c3c; border-top:3px solid #38bdf8; border-radius:10px; padding:11px 12px; }}
  .gpu-card-hd {{ display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:8px; }}
  .gpu-name {{ font-size:13px; font-weight:700; color:#f8fafc; display:inline-flex; align-items:center; gap:6px; }}
  .gpu-dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; }}
  .gpu-hd-right {{ display:inline-flex; align-items:center; gap:6px; }}
  .gpu-util-val {{ font-size:18px; font-weight:800; color:#f8fafc; }}
  .gpu-pill-warn {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; background:#dc2626; color:#fff; }}
  .gpu-metric-row {{ display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#cbd5e1; margin-top:6px; margin-bottom:4px; }}
  .gpu-muted {{ color:#94a3b8; }}
  .gpu-bar {{ width:100%; height:6px; border-radius:999px; background:#232b3b; overflow:hidden; }}
  .gpu-bar-fill {{ height:100%; border-radius:999px; }}
  .gpu-foot {{ display:flex; justify-content:space-between; align-items:center; font-size:11px; color:#94a3b8; margin-top:9px; padding-top:7px; border-top:1px solid #222a3a; }}
  .gpu-foot b {{ color:#e2e8f0; }}
  .gpu-temp-warm {{ color:#fbbf24; }}
  .gpu-temp-hot {{ color:#f87171; }}
  .gpu-wave-card {{ margin-bottom:12px; }}
  .gpu-iter-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{html.escape(page_title)}</h1>
    <div class="meta">Updated: {html.escape(summary['updated_at_cn'])} | Auto-refresh 30s{gpu_header_link} | <a href="/" onclick="location.href='/'+location.search;return false;">All Runs</a></div>
  </header>
  {health_banner}
  <section class="kpis">
    <div class="kpi"><div class="lbl">Iteration</div><div class="val">{summary['iteration']}</div><div class="sub">{summary['total_decisions']:,} dec</div></div>
    <div class="kpi"><div class="lbl">Elapsed</div><div class="val">{format_duration(summary['elapsed_s'])}</div><div class="sub">{summary.get('world_size', 1)} GPU ({html.escape(str(summary.get('precision', 'fp32')))})</div></div>
    <div class="kpi"><div class="lbl">Avg Placement</div><div class="val">{place_str}</div><div class="sub">{best_str} (goal &le; 3.5)</div></div>
    <div class="kpi"><div class="lbl">Top-4 Rate</div><div class="val">{top4_str}</div><div class="sub">{top1_str}</div></div>
    <div class="kpi"><div class="lbl">TavernBench</div><div class="val">{tb_str}</div><div class="sub">{eval_pl_str}</div></div>
    <div class="kpi {nent_cls}"><div class="lbl">Norm Entropy</div><div class="val">{nent_str}</div><div class="sub">raw ent {ent_str}</div></div>
    <div class="kpi"><div class="lbl">Explained Var</div><div class="val">{ev_str}</div><div class="sub">fps {fps_str}</div></div>
    <div class="kpi {dpg_cls}"><div class="lbl">Dec / Game</div><div class="val">{dpg_str}</div><div class="sub">halt &gt; 1500 x3</div></div>
  </section>
  {gpu_section_html}
  <section class="grid">
    {"".join(charts)}
  </section>
  <section class="logbox">
    <h3>Recent train.log (last {log_tail_lines} lines)</h3>
    <pre>{log_tail}</pre>
  </section>
</div>
</body>
</html>
"""
    return doc, summary


def write_dashboard(run_dir: Path, title: str | None = None) -> tuple[Path, str, dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    doc, summary = render_dashboard_html(run_dir, title=title)
    target = run_dir / "dashboard.html"
    tmp = run_dir / f".dashboard.{os.getpid()}.tmp.html"
    tmp.write_text(doc, encoding="utf-8")
    os.replace(tmp, target)
    return target, doc, summary


def _build_dashboard_opener() -> urllib.request.OpenerDirector:
    no_proxy = os.environ.get("AUTOTAVERN_DASHBOARD_NO_PROXY", "1").strip().lower() not in ("0", "false", "no")
    return (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if no_proxy
        else urllib.request.build_opener()
    )


def _derive_eval_upload_url(push_url: str) -> str:
    parsed = urllib.parse.urlparse(push_url)
    path = parsed.path or "/upload"
    if path.endswith("/upload"):
        new_path = path[: -len("/upload")] + "/upload_eval"
    else:
        new_path = path.rstrip("/") + "/upload_eval"
    return urllib.parse.urlunparse(parsed._replace(path=new_path))


def push_dashboard_if_configured(
    run_dir: Path,
    html_content: str,
    summary: dict[str, Any],
    timeout_s: float = 8.0,
) -> bool:
    """Best-effort HTTP POST push to a private dashboard receiver (with gzipped metrics.jsonl); never raises."""
    url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
    if not url:
        return False
    token = os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", "").strip()
    body_obj: dict[str, Any] = {"run_name": run_dir.name, "html": html_content, "summary": summary}

    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():
        try:
            raw_metrics = metrics_path.read_bytes()
            if raw_metrics:
                gz = gzip.compress(raw_metrics, compresslevel=6)
                if len(gz) <= 3 * 1024 * 1024:
                    body_obj["metrics_jsonl_gz_b64"] = base64.b64encode(gz).decode("ascii")
        except OSError:
            pass

    payload = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["X-Auth-Token"] = token
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = _build_dashboard_opener()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[dashboard] Push failed (non-fatal): {exc}", flush=True)
        return False


def push_eval_json_if_configured(
    run_name: str,
    eval_data: dict[str, Any],
    timeout_s: float = 8.0,
) -> bool:
    """Best-effort HTTP POST push of standalone eval_bench JSON to the private VPS receiver; never raises."""
    push_url = os.environ.get("AUTOTAVERN_DASHBOARD_PUSH_URL", "").strip()
    if not push_url:
        return False
    url = _derive_eval_upload_url(push_url)
    token = os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", "").strip()
    payload = json.dumps({"run_name": run_name, "eval": eval_data}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["X-Auth-Token"] = token
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    opener = _build_dashboard_opener()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"[dashboard] Eval JSON push failed (non-fatal): {exc}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate (and optionally push) training dashboard HTML")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    path, doc, summary = write_dashboard(run_dir, title=args.title)
    print(f"Wrote dashboard: {path}")
    if args.push:
        ok = push_dashboard_if_configured(run_dir, doc, summary)
        print(f"Push status: {'OK' if ok else 'SKIPPED_OR_FAILED'}")


if __name__ == "__main__":
    main()
