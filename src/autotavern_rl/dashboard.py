"""Zero-dependency single-file HTML training dashboard, run lifecycle status, and HTTP push hook."""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import math
import os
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
    return datetime.fromtimestamp(float(epoch_s), tz=_BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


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
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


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

    all_ys = [float(v) for _, ys, _ in series for v in ys if _is_finite(v)]
    if target_y is not None and all_ys:
        all_ys.append(target_y)
    if not xs or not all_ys:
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

    x_lo, x_hi = min(xs), max(xs)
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
        valid_pairs = [(x, float(y)) for x, y in zip(xs, ys) if _is_finite(y)]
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


def _latest_finite(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    for r in reversed(rows):
        if _is_finite(r.get(key)):
            return float(r[key])
    return None


def build_summary(run_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    now = time.time()
    status_obj = read_run_status(run_dir)
    status = str(status_obj.get("status") or ("running" if rows else "waiting_gpu"))
    status_reason = str(status_obj.get("reason") or "")
    health = str(status_obj.get("health") or ("HALTED" if status in ("halted_anomaly", "failed") else "HEALTHY"))
    alerts = list(status_obj.get("alerts") or [])
    status_ts = float(status_obj["updated_at"]) if _is_finite(status_obj.get("updated_at")) else 0.0

    if not rows:
        ts = status_ts if status_ts > 0.0 else now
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

    return {
        "run_name": run_dir.name,
        "status": status,
        "status_reason": status_reason,
        "health": health,
        "alerts": alerts,
        "iteration": int(last.get("iteration", len(rows))),
        "total_decisions": int(last.get("total_decisions", 0)),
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
        "world_size": int(last.get("world_size", 1)),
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
    summary = build_summary(run_dir, rows)
    page_title = title or f"AutoTavern RL - {run_dir.name}"

    xs = [float(r.get("iteration", idx + 1)) for idx, r in enumerate(rows)]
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
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{html.escape(page_title)}</h1>
    <div class="meta">Updated: {html.escape(summary['updated_at_cn'])} | Auto-refresh 30s | <a href="/" onclick="location.href='/'+location.search;return false;">All Runs</a></div>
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
