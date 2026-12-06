"""TDD tests for Stage 2C Adaptive Calibrated Library dashboard panel & VPS live injection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from autotavern_rl.dashboard import render_dashboard_html, write_dashboard

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_receiver():
    spec = importlib.util.spec_from_file_location("dashboard_receiver", REPO_ROOT / "scripts" / "dashboard_receiver.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_stage2c_metrics() -> list[dict[str, Any]]:
    return [
        {
            "iteration": 1,
            "wall_time_s": 1_700_000_000.0,
            "elapsed_s": 25.0,
            "iter_s": 25.0,
            "total_decisions": 65536,
            "aligned_samples_per_rank": 16384,
            "world_size": 4,
            "decisions_per_sec": 2621.4,
            "decisions_per_game": 290.0,
            "completed_games": 220,
            "avg_placement": 3.42,
            "top1_rate": 0.22,
            "top4_rate": 0.71,
            "explained_variance": 0.62,
            "entropy": 0.52,
            "norm_entropy": 0.16,
            "approx_kl": 0.001,
            "placement_acc": 0.41,
            "precision": "fp32",
            "lr": 1.5e-5,
            "library_rung_used": 2.0,
            "library_rung": 2.0,
            "library_window_fill": 128,
            "library_window_tables": 256,
            "library_windows_completed": 0,
            "library_streak_dir": "hold",
            "library_streak_count": 0,
            "library_window_events": [],
            "library_inject_calls": 960.0,
            "library_inject_fail": 0.0,
            "library_scale_n": 2880.0,
            "library_scale_in_half_to_two_rate": 0.962,
            "t_library_inject": 0.45,
        },
        {
            "iteration": 2,
            "wall_time_s": 1_700_000_026.0,
            "elapsed_s": 51.0,
            "iter_s": 26.0,
            "total_decisions": 131072,
            "aligned_samples_per_rank": 16384,
            "world_size": 4,
            "decisions_per_sec": 2520.6,
            "decisions_per_game": 295.0,
            "completed_games": 224,
            "avg_placement": 3.18,
            "top1_rate": 0.25,
            "top4_rate": 0.74,
            "explained_variance": 0.64,
            "entropy": 0.51,
            "norm_entropy": 0.16,
            "approx_kl": 0.0012,
            "placement_acc": 0.42,
            "precision": "fp32",
            "lr": 2.16e-5,
            "library_rung_used": 2.0,
            "library_rung": 2.25,
            "library_window_fill": 0,
            "library_window_tables": 256,
            "library_windows_completed": 2,
            "library_streak_dir": "hold",
            "library_streak_count": 0,
            "library_last_window_mean": 3.18,
            "library_last_window_ci": [2.95, 3.41],
            "library_window_events": [
                {
                    "window_index": 2,
                    "mean": 3.18,
                    "ci": [2.95, 3.41],
                    "verdict": "up",
                    "old_rung": 2.0,
                    "new_rung": 2.25,
                    "changed": True,
                    "streak_dir": "hold",
                    "streak_count": 0,
                }
            ],
            "library_inject_calls": 980.0,
            "library_inject_fail": 1.0,
            "library_scale_n": 2940.0,
            "library_scale_in_half_to_two_rate": 0.948,
            "t_library_inject": 0.51,
        },
    ]


def test_dashboard_renders_stage2c_section_and_summary_fields(tmp_path: Path):
    run_dir = tmp_path / "stage2c_run1_paper18m"
    run_dir.mkdir(parents=True)
    rows = _sample_stage2c_metrics()
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    doc, summary = render_dashboard_html(run_dir)
    assert summary["library_rung"] == pytest.approx(2.25)
    assert summary["library_scale_in_half_to_two_rate"] == pytest.approx(0.948)
    assert summary["library_inject_fail_total"] == 1

    assert 'id="stage2c-library-section"' in doc
    assert "T2.25" in doc
    assert "94.8%" in doc
    assert "T2.00" in doc
    assert "2.00 → 2.25" in doc or "T2.00 → T2.25" in doc
    assert "1 失败" in doc


def test_dashboard_omits_stage2c_section_for_non_2c_runs(tmp_path: Path):
    run_dir = tmp_path / "stage2b_run1_paper18m"
    run_dir.mkdir(parents=True)
    rows = [{k: v for k, v in r.items() if not k.startswith("library_") and k != "t_library_inject"} for r in _sample_stage2c_metrics()]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    doc, summary = render_dashboard_html(run_dir)
    assert summary.get("library_rung") is None
    assert 'id="stage2c-library-section"' not in doc


def test_receiver_injects_stage2c_into_legacy_html_and_shows_index_badge(tmp_path: Path):
    rcv = _load_receiver()
    data_dir = tmp_path / "vps_data"
    data_dir.mkdir(parents=True)
    run_name = "stage2c_run1_paper18m"
    rows = _sample_stage2c_metrics()
    (data_dir / f"{run_name}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    # Simulate an older node01 upload whose HTML lacks id="stage2c-library-section" and whose meta lacks library_rung
    legacy_html = (
        '<!doctype html><html><head><title>Run</title></head><body>'
        '<div class="wrap"><section class="grid"><div>chart</div></section></div></body></html>'
    )
    (data_dir / f"{run_name}.html").write_text(legacy_html, encoding="utf-8")
    (data_dir / f"{run_name}.meta.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "status": "running",
                "health": "HEALTHY",
                "iteration": 2,
                "avg_placement": 3.18,
                "best_placement": 3.18,
                "top4_rate": 0.74,
                "decisions_per_game": 295.0,
                "decisions_per_sec": 2520.6,
                "elapsed_s": 51.0,
                "updated_at_cn": "2026-12-06 21:00:00 CST",
            }
        ),
        encoding="utf-8",
    )

    injected = rcv._inject_stage2c_into_run_html(legacy_html, data_dir, run_name)
    assert 'id="stage2c-library-section"' in injected
    assert "T2.25" in injected
    assert "94.8%" in injected
    assert injected.count('id="stage2c-library-section"') == 1

    # Re-injecting into already-injected HTML with SAME iter must keep embedded HTML untouched & non-duplicated
    re_injected = rcv._inject_stage2c_into_run_html(injected, data_dir, run_name)
    assert re_injected.count('id="stage2c-library-section"') == 1
    assert 'data-stage2c-iter="2"' in re_injected

    # P1 #1 regression: stale VPS metrics (iter=1) must NOT overwrite a fresher embedded panel (iter=2),
    # and an existing panel lacking data-stage2c-iter must also be preserved unchanged
    (data_dir / f"{run_name}.metrics.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    kept_fresh = rcv._inject_stage2c_into_run_html(injected, data_dir, run_name)
    assert 'data-stage2c-iter="2"' in kept_fresh and "T2.25" in kept_fresh
    unversioned_html = '<section id="stage2c-library-section"><div>keep-me</div></section>'
    assert rcv._inject_stage2c_into_run_html(unversioned_html, data_dir, run_name) == unversioned_html

    # Strictly newer VPS metrics (iter=3, T2.50) MUST refresh the embedded panel in-place
    row3 = {**rows[1], "iteration": 3, "library_rung": 2.5}
    (data_dir / f"{run_name}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [*rows, row3]) + "\n", encoding="utf-8"
    )
    refreshed = rcv._inject_stage2c_into_run_html(injected, data_dir, run_name)
    assert refreshed.count('id="stage2c-library-section"') == 1
    assert 'data-stage2c-iter="3"' in refreshed and "T2.50" in refreshed

    # Restore 2-iter metrics for index badge test
    (data_dir / f"{run_name}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    # Homepage index must show the Stage 2C rung badge & stat even when meta.json is legacy
    idx_html = rcv._render_index(data_dir, "").decode("utf-8")
    assert "2C T2.25" in idx_html or "T2.25" in idx_html

    # Malformed/non-finite/out-of-range Stage 2C metrics must not crash, produce inf%, or leak arbitrary streak_dir
    bad_run = "stage2c_bad_metrics"
    (data_dir / f"{bad_run}.metrics.jsonl").write_text(
        json.dumps(
            {
                "iteration": 1,
                "library_rung": float("nan"),
                "library_rung_used": 2.0,
                "library_scale_in_half_to_two_rate": 1e308,
                "library_streak_dir": "/secret/path/leak",
                "library_window_events": [
                    "not-a-dict",
                    {"changed": "false", "old_rung": 2.0, "new_rung": 2.25},
                    {"changed": True, "old_rung": "bad"},
                ],
                "library_last_window_ci": ["bad", None],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_bad = rcv._inject_stage2c_into_run_html(legacy_html, data_dir, bad_run)
    assert 'id="stage2c-library-section"' in out_bad
    assert "T2.00" in out_bad
    assert "inf%" not in out_bad.lower()
    assert "/secret/path/leak" not in out_bad
    assert "T2.00 → T2.25" not in out_bad
