"""TDD tests for PFSP win-rate & R1/R2/R3 external evaluation charts on dashboard.py and dashboard_receiver.py."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from autotavern_rl import dashboard


def _load_receiver_module():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver_eval_test",
        Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AnchorNestingChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.nested_found = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() == "a":
            if self.depth > 0:
                self.nested_found = True
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a":
            self.depth = max(0, self.depth - 1)


def _make_pfsp_metrics_rows(n_iters: int = 6) -> list[dict]:
    rows = []
    for it in range(1, n_iters + 1):
        wr_map = {"init": 0.50 + 0.025 * it}
        if it >= 3:
            wr_map["step_000050"] = 0.48 + 0.015 * it
        if it >= 5:
            wr_map["step_000100"] = 0.45 + 0.01 * it
        rows.append(
            {
                "iteration": it * 25,
                "wall_time_s": 1796500000.0 + it * 500.0,
                "elapsed_s": it * 500.0,
                "iter_s": 20.0,
                "rollout_s": 13.0,
                "update_s": 7.0,
                "total_decisions": it * 25 * 65536,
                "decisions_per_sec": 3276.8,
                "decisions_per_game": 285.0,
                "world_size": 4,
                "precision": "fp32",
                "mode": "mixed",
                "completed_games": 256.0,
                "completed_tables": 128,
                "avg_placement": 3.40,
                "top1_rate": 0.16,
                "top4_rate": 0.66,
                "explained_variance": 0.62,
                "placement_acc": 0.39,
                "entropy": 0.55,
                "norm_entropy": 0.17,
                "approx_kl": 0.002,
                "pfsp_win_rates": wr_map,
                "opponent_exposure": {"init": 40, "step_000050": 50},
            }
        )
    return rows


def _make_eval_summary(
    name: str,
    *,
    t0_s: float = 1.55,
    t2_s: float = 1.90,
    t3_s: float = 3.20,
    t3_g: float = 3.25,
    t4_s: float = 6.05,
    t4_g: float = 6.10,
    r2_dec: float = 0.3125,
    r2_pm: float = 0.30,
    r2_vr: float = 0.315,
    r3_cand: float = 31.5,
    r3_vs_l575: float = 6.40,
    status: str = "complete",
    pending: list[str] | None = None,
) -> dict:
    completed = [
        "r1_T0_sample",
        "r1_T0_greedy",
        "r1_T2_sample",
        "r1_T3_sample",
        "r1_T3_greedy",
        "r1_T4_sample",
        "r1_T4_greedy",
        "r2_network",
        "r3",
    ]
    if pending:
        completed = [k for k in completed if k not in pending]
    results = {
        "r1_T0_sample": {"avg_placement": {"mean": t0_s}, "n": 512},
        "r1_T2_sample": {"avg_placement": {"mean": t2_s}, "n": 512},
        "r1_T3_sample": {"avg_placement": {"mean": t3_s}, "n": 512},
        "r1_T3_greedy": {"avg_placement": {"mean": t3_g}, "n": 512},
        "r1_T4_sample": {"avg_placement": {"mean": t4_s}, "n": 512},
        "r1_T4_greedy": {"avg_placement": {"mean": t4_g}, "n": 512},
        "r2_network": {
            "decision_accuracy": r2_dec,
            "groups": {"engine_combat": 1.0, "policy_map": r2_pm, "value_rank": r2_vr},
            "fallback_count": 0,
        },
        "r3": {
            "candidate": {"conservative": r3_cand, "mu": r3_cand + 6.0, "sigma": 2.0},
            "held_out": {
                "L-575": {
                    "candidate_conservative": r3_cand,
                    "ref_conservative": r3_cand - r3_vs_l575,
                    "candidate_minus_ref": r3_vs_l575,
                    "candidate_above_ref": r3_vs_l575 > 0,
                }
            },
            "n_tables": 256,
        },
    }
    if pending:
        for k in pending:
            results.pop(k, None)
    return {
        "name": name,
        "status": status,
        "completed": completed,
        "pending": list(pending or []),
        "results": results,
    }


# ---------------------------------------------------------------------------
# 1. dashboard.py: PFSP title fix, PFSP win-rate chart, #eval-progress-section
# ---------------------------------------------------------------------------


def test_dashboard_pfsp_title_winrate_chart_and_summary(tmp_path):
    run_dir = tmp_path / "runs" / "stage2b_pfsp"
    run_dir.mkdir(parents=True)
    rows = _make_pfsp_metrics_rows(n_iters=6)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    _, doc, summary = dashboard.write_dashboard(run_dir)

    assert "Avg Placement (PFSP Self-Play vs Pool, Lower is Better)" in doc
    assert "train_pfsp_place" in doc
    assert "4v4 Train" not in doc

    # PFSP Win-Rate chart & summary field
    assert summary["pfsp_init_win_rate"] == pytest.approx(0.65, abs=1e-4)
    assert "vs init (L-600)" in doc
    assert "pool_min" in doc
    assert "pool_mean" in doc
    assert "Parity (50%)" in doc

    # Without evals/, external eval section is not rendered
    assert 'id="eval-progress-section"' not in doc


def test_dashboard_renders_eval_progress_from_local_subdir_layout(tmp_path):
    run_dir = tmp_path / "runs" / "stage2b_local_evals"
    run_dir.mkdir(parents=True)
    rows = _make_pfsp_metrics_rows(n_iters=4)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    evals_dir = run_dir / "evals"
    for step, t3, t4, dec, pm, r3 in (
        (25, 3.75, 6.50, 0.299, 0.30, 2.55),
        (100, 3.30, 6.19, 0.302, 0.3125, 4.85),
        (300, 3.04, 5.97, 0.327, 0.30, 11.30),
    ):
        d = evals_dir / f"run1_step{step:08d}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps(_make_eval_summary(f"run1_step{step:08d}", t3_s=t3, t4_s=t4, r2_dec=dec, r2_pm=pm, r3_vs_l575=r3)),
            encoding="utf-8",
        )

    # Also add a partial/in-progress step 325 (only R1 T0/T3 done, R3 pending)
    d325 = evals_dir / "run1_step00000325"
    d325.mkdir(parents=True)
    (d325 / "summary.json").write_text(
        json.dumps(
            _make_eval_summary(
                "run1_step00000325",
                t3_s=3.01,
                status="running",
                pending=["r1_T4_sample", "r1_T4_greedy", "r2_network", "r3"],
            )
        ),
        encoding="utf-8",
    )

    _, doc, _ = dashboard.write_dashboard(run_dir)
    assert 'id="eval-progress-section"' in doc
    assert "R1 Ladder Avg Placement" in doc
    assert "R2 TavernBench 288-Task Accuracy" in doc
    assert "R3 OpenSkill vs HELD_OUT L-575" in doc
    assert "step 300" in doc or "300" in doc
    assert "11.30" in doc
    assert "24/80" in doc or "25/80" in doc
    assert "running" in doc and "complete" in doc


def test_dashboard_renders_eval_progress_from_flat_vps_layout(tmp_path):
    run_dir = tmp_path / "runs" / "stage2b_flat_evals"
    evals_dir = run_dir / "evals"
    evals_dir.mkdir(parents=True)
    rows = _make_pfsp_metrics_rows(n_iters=2)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    (evals_dir / "run1_step00000050__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000050", t3_s=3.55, r3_vs_l575=4.12)),
        encoding="utf-8",
    )
    (evals_dir / "run1_step00000100__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000100", t3_s=3.18, r3_vs_l575=8.76)),
        encoding="utf-8",
    )
    # Hidden VPS meta file must be ignored cleanly
    (evals_dir / ".run1_step00000100__summary.json.meta.json").write_text('{"sha256": "abc"}', encoding="utf-8")

    _, doc, _ = dashboard.write_dashboard(run_dir)
    assert 'id="eval-progress-section"' in doc
    assert "3.18" in doc
    assert "8.76" in doc


def test_dashboard_backward_compat_without_pfsp_or_evals(tmp_path):
    run_dir = tmp_path / "runs" / "legacy_bots"
    run_dir.mkdir(parents=True)
    rec = {
        "iteration": 1,
        "wall_time_s": 1700000000.0,
        "elapsed_s": 10.0,
        "total_decisions": 1024,
        "decisions_per_sec": 102.4,
        "decisions_per_game": 128.0,
        "world_size": 1,
        "mode": "bots",
        "completed_games": 8.0,
        "avg_placement": 4.5,
        "top1_rate": 0.1,
        "top4_rate": 0.5,
        "explained_variance": 0.2,
        "placement_acc": 0.3,
        "entropy": 1.2,
        "approx_kl": 0.001,
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _, doc, summary = dashboard.write_dashboard(run_dir)
    assert summary["pfsp_init_win_rate"] is None
    assert "Avg Placement (1v7 Bots, Lower is Better)" in doc
    assert 'id="eval-progress-section"' not in doc
    assert "vs init (L-600)" not in doc


# ---------------------------------------------------------------------------
# 2. scripts/dashboard_receiver.py: stdlib-only, /evals.html, live injection, index
# ---------------------------------------------------------------------------


def test_receiver_remains_strictly_stdlib_only():
    src_path = Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] in allowed, f"Non-stdlib from-import: {node.module}"


def test_receiver_evals_routes_live_injection_index_and_resilience(tmp_path):
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_eval_data"
    data_dir.mkdir()

    run_name = "stage2b_run1_demo"
    rows = _make_pfsp_metrics_rows(n_iters=6)
    # Also include occupied GPU telemetry so BOTH #gpu-monitor-section and #eval-progress-section inject cleanly
    for r in rows:
        r["resources"] = {
            "n_samples": 2,
            "gpus": [
                {
                    "id": 4,
                    "util_mean": 72.0,
                    "util_max": 95.0,
                    "mem_used_mb_mean": 8800.0,
                    "mem_used_mb_max": 8900.0,
                    "mem_total_mb_mean": 49140.0,
                    "power_w_mean": 310.0,
                    "power_w_max": 400.0,
                    "temp_c_mean": 58.0,
                    "temp_c_max": 63.0,
                    "foreign_pids_max": 0.0,
                }
            ],
            "cpu_pct_mean": 110.0,
            "rss_gb_max": 2.9,
            "disk_free_gb_min": 180.0,
        }

    (data_dir / f"{run_name}.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "status": "completed",
                "status_reason": "已分配 GPU [4]，训练完成",
                "health": "HEALTHY",
                "iteration": 150,
                "world_size": 1,
                "avg_placement": 3.40,
                "best_placement": 3.25,
                "top4_rate": 0.66,
                "decisions_per_game": 285.0,
                "decisions_per_sec": 3276.8,
                "elapsed_s": 3000.0,
                "updated_at_cn": "2026-12-05 22:00:00 CST",
                "received_at": 1796505000.0,
            }
        ),
        encoding="utf-8",
    )
    (data_dir / f"{run_name}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    legacy_html = (
        "<!doctype html><html><head><title>Legacy Run1</title><style>body{background:#0f141e;}</style></head>"
        '<body><div class="wrap"><header><h1>Legacy Run1</h1>'
        '<div class="meta">Updated: now | <a href="/">All Runs</a></div></header>'
        '<section class="grid"><div class="card">Old Chart</div></section>'
        "</div></body></html>"
    )
    (data_dir / f"{run_name}.html").write_text(legacy_html, encoding="utf-8")

    # Seed flat VPS evals + one fallback-only partial step (without summary.json) + one corrupted JSON
    evals_dir = data_dir / "files" / run_name / "evals"
    evals_dir.mkdir(parents=True)
    (evals_dir / "run1_step00000025__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000025", t3_s=3.75, t4_s=6.50, r2_dec=0.299, r2_pm=0.30, r3_vs_l575=2.55)),
        encoding="utf-8",
    )
    (evals_dir / "run1_step00000100__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000100", t3_s=3.30, t4_s=6.19, r2_dec=0.3125, r2_pm=0.3125, r3_vs_l575=9.10)),
        encoding="utf-8",
    )
    # Fallback individual JSON without summary.json (in-progress step 125)
    (evals_dir / "run1_step00000125__r1_T3_sample.json").write_text(
        json.dumps({"avg_placement": {"mean": 3.11}, "n": 512}),
        encoding="utf-8",
    )
    # Corrupted summary JSON must be ignored without crashing
    (evals_dir / "run1_step00000150__summary.json").write_text("{broken json", encoding="utf-8")
    (evals_dir / ".run1_step00000100__summary.json.meta.json").write_text('{"sha256":"deadbeef"}', encoding="utf-8")

    # Seed a modern run that ALREADY has id="eval-progress-section" -> MUST NOT double-inject
    run_modern = "stage2b_already_rendered"
    (data_dir / f"{run_modern}.json").write_text(
        json.dumps({"run_name": run_modern, "status": "running", "received_at": 1796505100.0}),
        encoding="utf-8",
    )
    (data_dir / f"{run_modern}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (data_dir / f"{run_modern}.html").write_text(
        '<!doctype html><html><head></head><body><section id="eval-progress-section">existing</section><section class="grid"></section></body></html>',
        encoding="utf-8",
    )

    # Seed a run literally named `demo.evals` to verify anti-shadowing
    (data_dir / "demo.evals.html").write_text("<html><body>DEMO_EVALS_DASHBOARD</body></html>", encoding="utf-8")
    (data_dir / "demo.evals.json").write_text(
        json.dumps({"run_name": "demo.evals", "status": "completed", "received_at": 1796505200.0}),
        encoding="utf-8",
    )

    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up-tok", view_token="vk-999")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. Auth required on both eval routes
        for route in (f"/runs/{run_name}.evals.html", f"/runs/{run_name}/evals.html"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                direct.open(f"http://127.0.0.1:{port}{route}")
            assert exc.value.code == 401

        # 2. Invalid run name rejected with 400
        for bad_route in ("/runs/.hidden.evals.html", "/runs/.hidden/evals.html"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                direct.open(f"http://127.0.0.1:{port}{bad_route}?key=vk-999")
            assert exc.value.code == 400

        # 3. Missing run returns 404
        with pytest.raises(urllib.error.HTTPError) as exc:
            direct.open(f"http://127.0.0.1:{port}/runs/missing_run/evals.html?key=vk-999")
        assert exc.value.code == 404

        # 4. Both /runs/<run>.evals.html and /runs/<run>/evals.html render full PFSP + R1/R2/R3 page
        for route in (f"/runs/{run_name}.evals.html?key=vk-999", f"/runs/{run_name}/evals.html?key=vk-999"):
            page = direct.open(f"http://127.0.0.1:{port}{route}").read().decode("utf-8")
            assert 'content="30"' in page
            assert f"/runs/{run_name}.html?key=vk-999" in page
            assert f"/runs/{run_name}.gpu.html?key=vk-999" in page or f"/runs/{run_name}/gpu.html?key=vk-999" in page
            assert "/?key=vk-999" in page
            assert "vs init (L-600)" in page
            assert "Parity (50%)" in page
            assert "R1 Ladder Avg Placement" in page
            assert "R2 TavernBench 288-Task Accuracy" in page
            assert "R3 OpenSkill vs HELD_OUT L-575" in page
            assert "3.30" in page and "9.10" in page and "3.11" in page

        # 5. Live injection into legacy /runs/<run>.html injects BOTH #gpu-monitor-section AND #eval-progress-section
        injected = direct.open(f"http://127.0.0.1:{port}/runs/{run_name}.html?key=vk-999").read().decode("utf-8")
        assert injected.count('id="gpu-monitor-section"') == 1
        assert injected.count('id="eval-progress-section"') == 1
        # Order: gpu-monitor-section -> eval-progress-section -> grid
        assert injected.index('id="gpu-monitor-section"') < injected.index('id="eval-progress-section"')
        assert injected.index('id="eval-progress-section"') < injected.index('<section class="grid">')
        assert "vs init (L-600)" in injected
        assert "9.10" in injected
        assert f"{run_name}.evals.html" in injected or f"{run_name}/evals.html" in injected

        # 6. No double-injection on modern HTML
        modern_doc = direct.open(f"http://127.0.0.1:{port}/runs/{run_modern}.html?key=vk-999").read().decode("utf-8")
        assert modern_doc.count('id="eval-progress-section"') == 1

        # 7. Anti-shadowing for run literally named `demo.evals`
        demo_dash = direct.open(f"http://127.0.0.1:{port}/runs/demo.evals.html?key=vk-999").read().decode("utf-8")
        assert "DEMO_EVALS_DASHBOARD" in demo_dash
        demo_evals = direct.open(f"http://127.0.0.1:{port}/runs/demo.evals/evals.html?key=vk-999").read().decode("utf-8")
        assert 'id="eval-progress-section"' in demo_evals and "demo.evals" in demo_evals

        # 8. Index page has R1/R2/R3 eval quick link with ?key=, stats snippet, and ZERO nested <a>
        idx = direct.open(f"http://127.0.0.1:{port}/?key=vk-999").read().decode("utf-8")
        checker = _AnchorNestingChecker()
        checker.feed(idx)
        assert checker.nested_found is False, "Index HTML must not nest <a> inside <a>"
        assert "R1/R2/R3 评估" in idx
        assert f"/runs/{run_name}.evals.html?key=vk-999" in idx or f"/runs/{run_name}/evals.html?key=vk-999" in idx
        assert "9.10" in idx or "3.30" in idx
    finally:
        srv.shutdown()
        srv.server_close()


def test_codex_r1_p1_regressions(tmp_path):
    """Regression tests for Codex Round 1 P1 findings #2, #3, #4, #5, #6, #7."""
    receiver = _load_receiver_module()

    # P1 #3: R2 fallback files must NOT mix r2_lookahead and r2_network into one record
    r2_dir = tmp_path / "r2_mix" / "evals"
    r2_dir.mkdir(parents=True)
    (r2_dir / "run1_step00000025__r2_lookahead.json").write_text(
        json.dumps(
            {
                "decision_accuracy": 0.99,
                "groups": {"policy_map": {"acc": 0.95, "correct": 76, "n": 80}, "value_rank": {"acc": 0.90}},
            }
        ),
        encoding="utf-8",
    )
    (r2_dir / "run1_step00000025__r2_network.json").write_text(
        json.dumps(
            {
                "decision_accuracy": 0.31,
                "groups": {"policy_map": {"acc": 0.30, "correct": 24, "n": 80}, "value_rank": {"acc": 0.32}},
            }
        ),
        encoding="utf-8",
    )
    recs_dash = dashboard.load_eval_summaries(r2_dir)
    assert len(recs_dash) == 1
    assert recs_dash[0]["r2_dec"] == pytest.approx(0.31)
    assert recs_dash[0]["r2_pm"] == pytest.approx(0.30)
    assert recs_dash[0]["r2_pm_hits"] == 24

    # Same check in receiver
    vps_r2 = tmp_path / "vps_r2"
    (vps_r2 / "files" / "r2run" / "evals").mkdir(parents=True)
    for fn in ("run1_step00000025__r2_lookahead.json", "run1_step00000025__r2_network.json"):
        (vps_r2 / "files" / "r2run" / "evals" / fn).write_text((r2_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
    recs_recv = receiver._load_run_evals(vps_r2, "r2run")
    assert len(recs_recv) == 1
    assert recs_recv[0]["r2_dec"] == pytest.approx(0.31)
    assert recs_recv[0]["r2_pm_hits"] == 24

    # P1 #4: Valid T1-only (both sample & greedy) or T2-greedy-only evals must NOT be dropped or hidden
    t1_dir = tmp_path / "t1_only" / "evals"
    t1_dir.mkdir(parents=True)
    (t1_dir / "run1_step00000025__summary.json").write_text(
        json.dumps(
            {
                "name": "run1_step00000025",
                "status": "complete",
                "completed": ["r1_T1_sample", "r1_T1_greedy"],
                "pending": [],
                "results": {
                    "r1_T1_sample": {"avg_placement": {"mean": 2.15}, "n": 512},
                    "r1_T1_greedy": {"avg_placement": {"mean": 2.04}, "n": 512},
                },
            }
        ),
        encoding="utf-8",
    )
    (t1_dir / "run1_step00000050__summary.json").write_text(
        json.dumps(
            {
                "name": "run1_step00000050",
                "status": "complete",
                "completed": ["r1_T2_greedy"],
                "pending": [],
                "results": {"r1_T2_greedy": {"avg_placement": {"mean": 2.45}, "n": 512}},
            }
        ),
        encoding="utf-8",
    )
    t1_recs = dashboard.load_eval_summaries(t1_dir)
    assert [r["step"] for r in t1_recs] == [25, 50]
    t1_sec = dashboard._render_eval_progress_section("t1_only", t1_recs)
    assert "2.15" in t1_sec and "2.04" in t1_sec and "2.45" in t1_sec

    # P1 #5: Local dashboard.py MUST emit collision-free `/runs/<run>/evals.html`
    run_local = tmp_path / "runs" / "demo"
    (run_local / "evals" / "run1_step00000025").mkdir(parents=True)
    rows = _make_pfsp_metrics_rows(n_iters=3)
    (run_local / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run_local / "evals" / "run1_step00000025" / "summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000025", t3_s=3.70, r3_vs_l575=2.55)),
        encoding="utf-8",
    )
    _, local_doc, _ = dashboard.write_dashboard(run_local)
    assert "/runs/demo/evals.html" in local_doc
    assert "/runs/demo.evals.html" not in local_doc

    # P1 #2 + #6 + #7 on receiver:
    vps_dir = tmp_path / "vps_codex"
    vps_dir.mkdir()

    # P1 #2: Stored HTML has stale step 25 #eval-progress-section, VPS now has step 25 + step 50 -> MUST refresh in-place!
    (vps_dir / "demo.json").write_text(json.dumps({"run_name": "demo", "status": "completed", "received_at": 100.0}), encoding="utf-8")
    (vps_dir / "demo.html").write_text(local_doc, encoding="utf-8")
    (vps_dir / "demo.metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ev_demo = vps_dir / "files" / "demo" / "evals"
    ev_demo.mkdir(parents=True)
    (ev_demo / "run1_step00000025__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000025", t3_s=3.70, r3_vs_l575=2.55)), encoding="utf-8"
    )
    (ev_demo / "run1_step00000050__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000050", t3_s=3.05, r3_vs_l575=10.42)), encoding="utf-8"
    )
    refreshed = receiver._inject_eval_into_legacy_html(local_doc, vps_dir, "demo")
    assert refreshed.count('id="eval-progress-section"') == 1
    assert "step 50" in refreshed and "10.42" in refreshed
    # And must NOT duplicate the PFSP win-rate chart already embedded in local_doc!
    assert refreshed.count('data-chart="pfsp-winrate"') == 1

    # P1 #6: Modern PFSP-only dashboard (no evals/) must NOT get a duplicate PFSP win-rate chart injected
    run_pfsp_only = tmp_path / "runs" / "pfsp_only"
    run_pfsp_only.mkdir(parents=True)
    (run_pfsp_only / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    _, pfsp_doc, _ = dashboard.write_dashboard(run_pfsp_only)
    assert pfsp_doc.count('data-chart="pfsp-winrate"') == 1
    (vps_dir / "pfsp_only.metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    served_pfsp = receiver._inject_eval_into_legacy_html(pfsp_doc, vps_dir, "pfsp_only")
    assert served_pfsp.count('data-chart="pfsp-winrate"') == 1
    assert 'id="eval-progress-section"' not in served_pfsp

    # Also verify pre-fix HTML containing PFSP chart without `data-chart` attribute does NOT get a duplicate chart
    legacy_pfsp_doc = pfsp_doc.replace(' data-chart="pfsp-winrate"', "")
    served_legacy_pfsp = receiver._inject_eval_into_legacy_html(legacy_pfsp_doc, vps_dir, "pfsp_only")
    assert served_legacy_pfsp == legacy_pfsp_doc
    assert served_legacy_pfsp.count("<h3>PFSP Win Rate vs Opponent Pool (%)</h3>") == 1
    assert 'id="eval-progress-section"' not in served_legacy_pfsp

    # P1 #7: Deeply nested JSON (triggers RecursionError in json.loads) must NOT crash loader or index
    deep_json = "[" * 5000 + "]" * 5000
    (ev_demo / "run1_step00000075__summary.json").write_text(deep_json, encoding="utf-8")
    (vps_dir / "other_run.json").write_text(json.dumps({"run_name": "other_run", "status": "running", "received_at": 90.0}), encoding="utf-8")
    assert [r["step"] for r in receiver._load_run_evals(vps_dir, "demo")] == [25, 50]
    assert [r["step"] for r in dashboard.load_eval_summaries(ev_demo)] == [25, 50]
    idx_html = receiver._render_index(vps_dir, "").decode("utf-8")
    assert "demo" in idx_html and "other_run" in idx_html and "10.42" in idx_html


def test_bilingual_glossary_drawer_hints_and_idempotent_injection(tmp_path):
    """Verify Chinese metric hints, ? help triggers, side glossary drawer, parity, and idempotent legacy injection."""
    receiver = _load_receiver_module()

    # Parity: dashboard.py and standalone dashboard_receiver.py must expose identical glossary keys
    dash_keys = [item[0] for _, grp in dashboard._GLOSSARY_GROUPS for item in grp]
    recv_keys = [item[0] for _, grp in receiver._GLOSSARY_GROUPS for item in grp]
    assert dash_keys == recv_keys
    assert len(dash_keys) == len(set(dash_keys)) and len(dash_keys) >= 15

    # Local dashboard generation includes bilingual subtitles, chart hints, ? buttons, and side drawer
    run_dir = tmp_path / "runs" / "bilingual_demo"
    (run_dir / "evals" / "run1_step00000100").mkdir(parents=True)
    rows = _make_pfsp_metrics_rows(n_iters=4)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run_dir / "evals" / "run1_step00000100" / "summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000100", t3_s=3.15, t4_s=5.90, r3_vs_l575=7.20)),
        encoding="utf-8",
    )
    _, doc, _ = dashboard.write_dashboard(run_dir)
    assert 'id="metric-glossary-drawer"' in doc
    assert 'id="glossary-fab-btn"' in doc
    assert 'id="glossary-search"' in doc
    assert 'id="metric-glossary-pop"' in doc
    assert 'class="chart-hint"' in doc
    assert 'class="help-dot"' in doc
    assert "外部考官成绩" in doc
    assert "强档名次↓" in doc
    assert "直接选牌80题↑" in doc
    assert "指标白话解说" in doc

    checker = _AnchorNestingChecker()
    checker.feed(doc)
    assert not checker.nested_found

    # Idempotency: injecting glossary into modern HTML must NOT duplicate drawer/script/style
    once = receiver._inject_glossary_into_html(doc)
    assert once == doc
    assert once.count('id="metric-glossary-drawer"') == 1

    # Legacy HTML (pre-glossary) gets CSS + drawer + progressive annotator injected exactly once
    legacy_html = (
        "<!doctype html><html><head><title>Old</title></head><body>"
        '<div class="wrap"><div class="kpi"><div class="lbl">Avg Placement</div></div>'
        '<div class="card"><h3>Normalized Entropy (H / ln(K_valid), K>=2)</h3></div></div>'
        "</body></html>"
    )
    enhanced = receiver._inject_glossary_into_html(legacy_html)
    assert enhanced.count('id="metric-glossary-drawer"') == 1
    assert enhanced.count('id="metric-glossary-style"') == 1
    assert enhanced.count('id="metric-glossary-script"') == 1
    assert receiver._inject_glossary_into_html(enhanced) == enhanced

    # Receiver endpoints (/, /runs/<name>.html, /runs/<name>/evals.html, /runs/<name>/gpu.html) all include drawer
    data_dir = tmp_path / "vps_gl"
    data_dir.mkdir()
    (data_dir / "old_run.json").write_text(
        json.dumps({"run_name": "old_run", "status": "completed", "iteration": 50, "received_at": 1000.0}),
        encoding="utf-8",
    )
    (data_dir / "old_run.html").write_text(legacy_html, encoding="utf-8")
    (data_dir / "old_run.metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ev_dir = data_dir / "files" / "old_run" / "evals"
    ev_dir.mkdir(parents=True)
    (ev_dir / "run1_step00000050__summary.json").write_text(
        json.dumps(_make_eval_summary("run1_step00000050", t3_s=3.40, r3_vs_l575=5.10)),
        encoding="utf-8",
    )

    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up", view_token="vk")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for path in (
            "/?key=vk",
            "/runs/old_run.html?key=vk",
            "/runs/old_run/evals.html?key=vk",
            "/runs/old_run/gpu.html?key=vk",
        ):
            with opener.open(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                assert resp.status == 200
                body = resp.read().decode("utf-8")
            assert body.count('id="metric-glossary-drawer"') == 1, f"Missing/dup drawer on {path}"
            assert 'id="glossary-fab-btn"' in body
            chk = _AnchorNestingChecker()
            chk.feed(body)
            assert not chk.nested_found, f"Nested <a> on {path}"
    finally:
        srv.shutdown()
        srv.server_close()


def _make_s3_quick_summary(step: int, *, t0: float, t2: float, t3: float, t4: float, with_r2: bool = False) -> dict:
    completed = ["r1_T0_sample", "r1_T2_sample", "r1_T3_sample", "r1_T4_sample"]
    results: dict = {
        "r1_T0_sample": {"avg_placement": {"mean": t0}, "top1": 0.80, "top4": 0.99, "n": 256, "env_preset": "37.2"},
        "r1_T2_sample": {"avg_placement": {"mean": t2}, "top1": 0.65, "top4": 0.92, "n": 256, "env_preset": "37.2"},
        "r1_T3_sample": {"avg_placement": {"mean": t3}, "top1": 0.42, "top4": 0.58, "n": 256, "env_preset": "37.2"},
        "r1_T4_sample": {"avg_placement": {"mean": t4}, "top1": 0.10, "top4": 0.15, "n": 256, "env_preset": "37.2"},
    }
    if with_r2:
        completed.append("r2_network")
        results["r2_network"] = {
            "decision_accuracy": 0.24 + step * 1e-5,
            "groups": {"policy_map": {"acc": 0.2125, "correct": 17, "n": 80}, "value_rank": {"acc": 0.25}},
        }
    return {
        "name": f"s3_m3b_main_paper18m_step{step:08d}",
        "status": "complete",
        "config": {
            "env_preset": "37.2",
            "r1_backend": "rust",
            "r1_tiers": ["T0", "T2", "T3", "T4"],
            "decoding": ["sample"],
            "r2": ["network"] if with_r2 else [],
            "r3_pool": {},
        },
        "completed": completed,
        "pending": [],
        "results": results,
    }


def _make_s3_full_summary(step: int = 1300) -> dict:
    return {
        "name": f"s3_m3b_main_paper18m_step{step:08d}",
        "status": "complete",
        "config": {
            "env_preset": "37.2",
            "r1_backend": "rust",
            "r1_tiers": ["T0", "T1", "T2", "T3", "T4", "T5"],
            "decoding": ["sample", "greedy"],
            "r2": ["network"],
            "r3_pool": {},
        },
        "completed": [
            "r1_T0_sample",
            "r1_T0_greedy",
            "r1_T1_sample",
            "r1_T1_greedy",
            "r1_T2_sample",
            "r1_T2_greedy",
            "r1_T3_sample",
            "r1_T3_greedy",
            "r1_T4_sample",
            "r1_T4_greedy",
            "r1_T5_sample",
            "r1_T5_greedy",
            "r2_network",
        ],
        "pending": [],
        "results": {
            "r1_T0_sample": {"avg_placement": {"mean": 1.18}, "top1": 0.85, "top4": 1.0, "n": 256, "env_preset": "37.2"},
            "r1_T0_greedy": {"avg_placement": {"mean": 1.16}, "top1": 0.86, "top4": 1.0, "n": 256, "env_preset": "37.2"},
            "r1_T1_sample": {"avg_placement": {"mean": 1.08}, "top1": 0.94, "top4": 1.0, "n": 256, "env_preset": "37.2"},
            "r1_T1_greedy": {"avg_placement": {"mean": 1.08}, "top1": 0.93, "top4": 1.0, "n": 256, "env_preset": "37.2"},
            "r1_T2_sample": {"avg_placement": {"mean": 1.37}, "top1": 0.80, "top4": 0.98, "n": 256, "env_preset": "37.2"},
            "r1_T2_greedy": {"avg_placement": {"mean": 1.43}, "top1": 0.81, "top4": 0.97, "n": 256, "env_preset": "37.2"},
            "r1_T3_sample": {"avg_placement": {"mean": 3.21}, "top1": 0.54, "top4": 0.68, "n": 256, "env_preset": "37.2"},
            "r1_T3_greedy": {"avg_placement": {"mean": 2.91}, "top1": 0.58, "top4": 0.73, "n": 256, "env_preset": "37.2"},
            "r1_T4_sample": {"avg_placement": {"mean": 6.63}, "top1": 0.13, "top4": 0.18, "n": 256, "env_preset": "37.2"},
            "r1_T4_greedy": {"avg_placement": {"mean": 6.53}, "top1": 0.14, "top4": 0.20, "n": 256, "env_preset": "37.2"},
            "r1_T5_sample": {"avg_placement": {"mean": 7.84}, "top1": 0.01, "top4": 0.02, "n": 256, "env_preset": "37.2"},
            "r1_T5_greedy": {"avg_placement": {"mean": 7.86}, "top1": 0.01, "top4": 0.02, "n": 256, "env_preset": "37.2"},
            "r2_network": {
                "decision_accuracy": 0.251,
                "groups": {"policy_map": {"acc": 0.225, "correct": 18, "n": 80}, "value_rank": {"acc": 0.25}},
            },
        },
    }


def test_stage3_planb_mixed_quick_and_final_eval_dashboard_parity(tmp_path: Path):
    """Verify Stage 3 (37.2) Plan B UX across both dashboard.py and dashboard_receiver.py:
    - Hides inapplicable `R3 vs L-575` KPI, chart, AND table column on 37.2 until real 37.2 R3 arrives
    - Line charts only plot continuous (>=2 pts) series (no stray T3_greedy/T5_sample dots or 1-dot R2 chart)
    - Dedicated `#eval-final-summary-card` displays full T0..T5 sample vs greedy + win rates + R2
    - Table shows explicit `过程快考` / `终局全量` scope badges and soft `未含` / `仅s` hints instead of `-`
    - After R2 backfill (>=2 pts), R2 curve automatically unlocks; legacy HTML receives updated CSS on hot-reload
    """
    receiver = _load_receiver_module()
    run_name = "s3_m3b_main_paper18m"

    vps_dir = tmp_path / "vps"
    evals_dir = vps_dir / "files" / run_name / "evals"
    evals_dir.mkdir(parents=True)
    for step, t0, t2, t3, t4 in (
        (200, 1.31, 1.93, 4.23, 7.26),
        (400, 1.34, 1.79, 4.00, 7.10),
        (800, 1.21, 1.70, 3.39, 6.90),
        (1200, 1.16, 1.37, 3.24, 6.73),
    ):
        (evals_dir / f"{run_name}_step{step:08d}__summary.json").write_text(
            json.dumps(_make_s3_quick_summary(step, t0=t0, t2=t2, t3=t3, t4=t4, with_r2=False)),
            encoding="utf-8",
        )
    (evals_dir / f"{run_name}_step00001300__summary.json").write_text(
        json.dumps(_make_s3_full_summary(1300)),
        encoding="utf-8",
    )

    recs_dash = dashboard.load_eval_summaries(evals_dir)
    recs_recv = receiver._load_run_evals(vps_dir, run_name)
    assert [r["step"] for r in recs_dash] == [200, 400, 800, 1200, 1300]
    assert [r["step"] for r in recs_recv] == [200, 400, 800, 1200, 1300]

    html_dash = dashboard._render_eval_progress_section(run_name, recs_dash, include_pfsp_chart=False)
    html_recv = receiver._render_eval_progress_section(run_name, recs_recv, include_pfsp_chart=False)

    for label, sec in (("dashboard.py", html_dash), ("dashboard_receiver.py", html_recv)):
        # 1. Zero legacy 37.0.2 R3 vs L-575 anywhere in KPI, charts, or table
        assert "R3 vs L-575" not in sec, label
        assert "L-600" not in sec, label
        assert 'data-chart="r3-openskill"' not in sec, label

        # 2. R1 line chart only contains continuous 5-point series (no stray T3_greedy or T5_sample single dots)
        r1_start = sec.index('data-chart="r1-ladder"')
        r1_end = sec.index("</svg>", r1_start)
        r1_block = sec[r1_start:r1_end]
        for sname in ("T0_sample", "T2_sample", "T3_sample", "T4_sample"):
            assert sname in r1_block, (label, sname)
        assert "T3_greedy" not in r1_block, label
        assert "T5_sample" not in r1_block, label

        # 3. Single-point R2 (only step 1300) does NOT draw a sparse 1-dot R2 SVG chart
        assert 'data-chart="r2-tavernbench"' not in sec, label

        # 4. Dedicated Final Full-Eval Card renders all 6 tiers + greedy/sample + win rates + R2 breakdown
        assert 'id="eval-final-summary-card"' in sec, label
        assert "终局全量成绩卡" in sec, label
        assert "2.91" in sec and "吃鸡 58.0%" in sec and "前四 73.0%" in sec, label
        assert "18/80 (22.5%)" in sec, label

        # 5. Table has explicit scope badges and soft muted omitted hints (no harsh `- / -`)
        assert "评测口径" in sec, label
        assert sec.count(">过程快考<") == 4, label
        assert ">终局全量<" in sec, label
        assert 'class="eval-omit"' in sec and "未含" in sec, label
        assert "仅s" in sec, label
        assert "- / -" not in sec, label
        assert "<td>-</td>" not in sec, label

        chk = _AnchorNestingChecker()
        chk.feed(sec)
        assert not chk.nested_found, label

    # 6. Pre-rendered legacy <run>.html with old `.eval-section {` CSS gets new CSS injected on hot-reload
    legacy_s3_html = (
        "<!doctype html><html><head><style>.eval-section { padding:14px; }</style></head>"
        '<body><section id="eval-progress-section">old</section></body></html>'
    )
    upgraded = receiver._inject_eval_into_legacy_html(legacy_s3_html, vps_dir, run_name)
    assert 'id="eval-progress-style"' in upgraded
    assert ".eval-final-card {" in upgraded
    assert 'id="eval-final-summary-card"' in upgraded

    # 7. After backfilling R2 on intermediate steps (>=2 R2 points), R2 line chart unlocks automatically
    (evals_dir / f"{run_name}_step00000200__summary.json").write_text(
        json.dumps(_make_s3_quick_summary(200, t0=1.31, t2=1.93, t3=4.23, t4=7.26, with_r2=True)),
        encoding="utf-8",
    )
    recs_after = receiver._load_run_evals(vps_dir, run_name)
    sec_after = receiver._render_eval_progress_section(run_name, recs_after, include_pfsp_chart=False)
    assert 'data-chart="r2-tavernbench"' in sec_after

    # 8. When real 37.2 R3 (candidate conservative without L-575) exists, 37.2 R3 column/chart appear automatically
    full_with_r3 = _make_s3_full_summary(1300)
    full_with_r3["completed"].append("r3")
    full_with_r3["results"]["r3"] = {"candidate": {"conservative": 28.4}, "held_out": {}, "n_tables": 256}
    (evals_dir / f"{run_name}_step00001300__summary.json").write_text(json.dumps(full_with_r3), encoding="utf-8")
    recs_r3 = receiver._load_run_evals(vps_dir, run_name)
    sec_r3 = receiver._render_eval_progress_section(run_name, recs_r3, include_pfsp_chart=False)
    assert "R3 (μ−3σ)" in sec_r3
    assert "R3 vs L-575" not in sec_r3
    assert "28.4" in sec_r3
