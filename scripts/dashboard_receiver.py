#!/usr/bin/env python3
"""Zero-dependency HTTP receiver to host AutoTavern RL live dashboards on a private VPS.

Usage (on your VPS, e.g. 2C2G cloud server):
    export AUTOTAVERN_DASHBOARD_TOKEN="pick-a-long-random-secret"
    python3 scripts/dashboard_receiver.py --host 0.0.0.0 --port 8787 --data-dir ./dashboards

Optional read password:
    export AUTOTAVERN_VIEW_TOKEN="optional-view-secret"   # then open http://<vps>:8787/?key=<secret>
"""

from __future__ import annotations

import argparse
import hmac
import html
import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MiB


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _render_index(data_dir: Path, view_qs: str) -> bytes:
    rows = []
    for meta_path in sorted(data_dir.glob("*.json")):
        try:
            rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception:
            continue
    rows.sort(key=lambda r: float(r.get("updated_at", 0.0)), reverse=True)

    cards = []
    for r in rows:
        name = str(r.get("run_name", "unknown"))
        if not _RUN_NAME_RE.match(name):
            continue
        href = f"/runs/{name}.html{view_qs}"
        place = f"{r['avg_placement']:.2f}" if r.get("avg_placement") is not None else "-"
        best = f"{r['best_placement']:.2f}" if r.get("best_placement") is not None else "-"
        top4 = f"{r['top4_rate'] * 100:.1f}%" if r.get("top4_rate") is not None else "-"
        dpg = f"{r['decisions_per_game']:.0f}" if r.get("decisions_per_game") is not None else "-"
        fps = f"{r['decisions_per_sec']:.0f}" if r.get("decisions_per_sec") is not None else "-"
        elapsed = _format_duration(float(r.get("elapsed_s", 0.0)))
        updated = html.escape(str(r.get("updated_at_cn", "-")))
        cards.append(
            f'<a class="row" href="{html.escape(href)}">'
            f'<div class="name">{html.escape(name)}</div>'
            f'<div class="stats">iter <b>{int(r.get("iteration", 0))}</b> | '
            f'place <b>{place}</b> (best {best}) | top4 <b>{top4}</b> | '
            f'dec/g <b>{dpg}</b> | fps {fps} | elapsed {elapsed}</div>'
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
  .name {{ font-size:16px; font-weight:700; color:#38bdf8; margin-bottom:6px; }}
  .stats {{ font-size:13px; color:#cbd5e1; line-height:1.5; }}
  .ts {{ font-size:11px; color:#94a3b8; margin-top:6px; }}
  .empty {{ padding:40px; text-align:center; color:#64748b; background:#161d2b; border-radius:10px; }}
</style></head><body><div class="wrap"><h1>AutoTavern RL Training Runs</h1>{body_html}</div></body></html>"""
    return page.encode("utf-8")


def make_handler(data_dir: Path, upload_token: str, view_token: str = ""):
    data_dir.mkdir(parents=True, exist_ok=True)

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
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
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
            self._send(HTTPStatus.NOT_FOUND, b"Not found\n")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/upload":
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
                html_str = str(body["html"])
                summary = body.get("summary") or {}
            except Exception:
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid JSON payload\n")
                return
            if not _RUN_NAME_RE.match(run_name):
                self._send(HTTPStatus.BAD_REQUEST, b"Invalid run_name\n")
                return

            tmp_html = data_dir / f".{run_name}.tmp.html"
            tmp_json = data_dir / f".{run_name}.tmp.json"
            tmp_html.write_text(html_str, encoding="utf-8")
            os.replace(tmp_html, data_dir / f"{run_name}.html")
            tmp_json.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_json, data_dir / f"{run_name}.json")
            self._send(HTTPStatus.OK, b'{"ok":true}\n', "application/json")

        def log_message(self, fmt: str, *args) -> None:
            print(f"[dashboard_receiver] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def create_server(host: str, port: int, data_dir: Path, upload_token: str, view_token: str = "") -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(data_dir, upload_token, view_token))


def main() -> None:
    ap = argparse.ArgumentParser(description="Private HTTP receiver for AutoTavern RL dashboards")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--data-dir", default="./dashboards")
    ap.add_argument("--token", default=os.environ.get("AUTOTAVERN_DASHBOARD_TOKEN", ""))
    ap.add_argument("--view-token", default=os.environ.get("AUTOTAVERN_VIEW_TOKEN", ""))
    args = ap.parse_args()

    if not args.token:
        raise SystemExit("ERROR: Provide --token or set AUTOTAVERN_DASHBOARD_TOKEN")

    srv = create_server(args.host, args.port, Path(args.data_dir), args.token, args.view_token)
    print(f"[dashboard_receiver] Listening on http://{args.host}:{args.port} (dir={args.data_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
