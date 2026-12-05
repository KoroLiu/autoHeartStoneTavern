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
import hmac
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
_MAX_METRICS_UNCOMPRESSED_BYTES = 32 * 1024 * 1024  # 32 MiB safety cap against zip bombs


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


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
    for r in rows:
        name = str(r.get("run_name", "unknown"))
        if not _RUN_NAME_RE.match(name):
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

        place = f"{r['avg_placement']:.2f}" if r.get("avg_placement") is not None else "-"
        best = f"{r['best_placement']:.2f}" if r.get("best_placement") is not None else "-"
        top4 = f"{r['top4_rate'] * 100:.1f}%" if r.get("top4_rate") is not None else "-"
        dpg = f"{r['decisions_per_game']:.0f}" if r.get("decisions_per_game") is not None else "-"
        fps = f"{r['decisions_per_sec']:.0f}" if r.get("decisions_per_sec") is not None else "-"
        nent = f" | n_ent <b>{r['norm_entropy']:.2f}</b>" if r.get("norm_entropy") is not None else ""
        tb = f" | TB <b>{r['tb_decision_acc'] * 100:.1f}%</b>" if r.get("tb_decision_acc") is not None else ""
        elapsed = _format_duration(float(r.get("elapsed_s", 0.0)))
        updated = html.escape(str(r.get("updated_at_cn", "-")))
        reason = str(r.get("status_reason") or "")
        reason_html = f'<div class="reason">{html.escape(reason)}</div>' if reason else ""
        cards.append(
            f'<a class="row" href="{html.escape(href)}">'
            f'<div class="hd"><span class="name">{html.escape(name)}</span><span class="pills">{badges}</span></div>'
            f'<div class="stats">iter <b>{int(r.get("iteration", 0))}</b> | '
            f'place <b>{place}</b> (best {best}) | top4 <b>{top4}</b> | '
            f'dec/g <b>{dpg}</b>{nent}{tb} | fps {fps} | elapsed {elapsed}</div>'
            f'{reason_html}'
            f'<div class="ts">Updated: {updated}</div></a>'
        )

    body_html = "".join(cards) if cards else '<div class="empty">No runs uploaded yet.</div>'
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>AutoTavern RL Dashboards</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#0f141e; color:#e5e7eb; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:20px 16px; }}
  h1 {{ font-size:20px; margin:0 0 14px 0; }}
  .row {{ display:block; background:#161d2b; border:1px solid #242c3c; border-radius:10px; padding:14px; margin-bottom:10px; color:inherit; text-decoration:none; }}
  .row:hover {{ border-color:#38bdf8; }}
  .hd {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px; }}
  .name {{ font-size:16px; font-weight:700; color:#38bdf8; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:10px; font-weight:700; }}
  .p-run {{ background:#1e3a5f; color:#7dd3fc; }}
  .p-wait {{ background:#1d4ed8; color:#fff; }}
  .p-done {{ background:#166534; color:#bbf7d0; }}
  .p-ok {{ background:#16a34a; color:#fff; }}
  .p-warn {{ background:#d97706; color:#111827; }}
  .p-halt {{ background:#dc2626; color:#fff; }}
  .p-data {{ background:#334155; color:#e2e8f0; }}
  .stats {{ font-size:13px; color:#cbd5e1; line-height:1.5; }}
  .reason {{ font-size:12px; color:#93c5fd; margin-top:4px; }}
  .ts {{ font-size:11px; color:#94a3b8; margin-top:6px; }}
  .empty {{ padding:40px; text-align:center; color:#64748b; background:#161d2b; border-radius:10px; }}
</style></head><body><div class="wrap"><h1>AutoTavern RL Training Runs</h1>{body_html}</div></body></html>"""
    return page.encode("utf-8")


def make_handler(
    data_dir: Path,
    upload_token: str,
    view_token: str = "",
    *,
    meta_lock: threading.Lock | None = None,
    public_base_url: str = "",
    notify_fn: Callable[..., Any] = send_wechat_alert,
):
    data_dir.mkdir(parents=True, exist_ok=True)
    lock = meta_lock if meta_lock is not None else threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str = "text/plain; charset=utf-8") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _check_view_auth(self, qs: dict[str, list[str]]) -> bool:
            if not view_token:
                return True
            given = (qs.get("key") or [""])[0]
            return hmac.compare_digest(given, view_token)

        def do_GET(self) -> None:
            parsed = urlparse_compat(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/health":
                self._send(HTTPStatus.OK, b"ok\n")
                return
            if not self._check_view_auth(qs):
                self._send(HTTPStatus.UNAUTHORIZED, b"Unauthorized\n")
                return
            view_qs = f"?key={view_token}" if view_token else ""
            if parsed.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, _render_index(data_dir, view_qs), "text/html; charset=utf-8")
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
            if parsed.path.startswith("/runs/") and parsed.path.endswith(".html"):
                name = parsed.path[len("/runs/") : -len(".html")]
                if not _RUN_NAME_RE.match(name):
                    self._send(HTTPStatus.BAD_REQUEST, b"Invalid run name\n")
                    return
                target = data_dir / f"{name}.html"
                if not target.exists():
                    self._send(HTTPStatus.NOT_FOUND, b"Run not found\n")
                    return
                self._send(HTTPStatus.OK, target.read_bytes(), "text/html; charset=utf-8")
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
            if parsed.path not in ("/upload", "/upload_eval"):
                self._send(HTTPStatus.NOT_FOUND, b"Not found\n")
                return
            given_tok = self.headers.get("X-Auth-Token", "")
            if not upload_token or not hmac.compare_digest(given_tok, upload_token):
                self._send(HTTPStatus.UNAUTHORIZED, b"Unauthorized\n")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid Content-Length\n")
                return
            if length <= 0 or length > _MAX_BODY_BYTES:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"Payload too large or empty\n")
                return
            raw = self.rfile.read(length)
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
            was_alerted = False
            with lock:
                if meta_path.exists():
                    try:
                        prev = json.loads(meta_path.read_text(encoding="utf-8"))
                        was_alerted = bool(prev.get("deadman_alerted"))
                    except Exception:
                        was_alerted = False

                meta = dict(summary)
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
