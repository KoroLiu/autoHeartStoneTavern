"""Tests for TavernGym turn_action_caps enforcement, HTML dashboard rendering, and VPS push receiver."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from autotavern_rl.dashboard import push_dashboard_if_configured, push_eval_json_if_configured, write_dashboard
from autotavern_rl.env_runner import DEFAULT_TURN_ACTION_CAPS, EnvRunner
from autotavern_rl.ppo_train import TrainConfig


def _load_receiver_module():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver", Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_env_runner_enforces_turn_action_caps():
    runner = EnvRunner(n_games=1, seed=7, threads=1, controlled=(0,), turn_action_caps=(2, 2))
    env = runner.make_wave_env()
    capped = False
    for _ in range(15):
        obs = env.observe()
        legal = np.flatnonzero(obs["action_mask"][0])
        if len(legal) == 1 and int(legal[0]) == 0:
            capped = True
            break
        # Pick non-EndTurn action whenever available
        a = int(legal[-1])
        env.step(np.array([a], dtype=np.int32))
    assert capped, "turn_action_caps should force EndTurn once per-turn budget is exhausted"


def test_default_configs_include_turn_action_caps():
    for cfg_path in ("configs/ppo_rung1_baseline.yaml", "configs/ppo_rung1_long.yaml", "configs/ppo_stage1_paper18m.yaml"):
        cfg = TrainConfig.from_yaml(cfg_path)
        assert cfg.turn_action_caps == list(DEFAULT_TURN_ACTION_CAPS)
        assert cfg.turn_action_caps[-1] == 60
    p18 = TrainConfig.from_yaml("configs/ppo_stage1_paper18m.yaml")
    assert p18.mode == "mixed"
    assert p18.n_games_per_rank == 64
    assert p18.eval_every_iters == 25


def test_dashboard_mixed_mode_chart_title_and_hier_series(tmp_path):
    run_dir = tmp_path / "runs" / "paper18m_mixed"
    run_dir.mkdir(parents=True)
    rec = {
        "iteration": 25,
        "mode": "mixed",
        "wall_time_s": 1700000100.0,
        "elapsed_s": 300.0,
        "iter_s": 12.0,
        "rollout_s": 8.0,
        "update_s": 4.0,
        "total_decisions": 1_600_000,
        "decisions_per_sec": 5300.0,
        "decisions_per_game": 240.0,
        "world_size": 2,
        "precision": "fp32",
        "completed_games": 512.0,
        "avg_placement": 3.4,
        "eval_avg_placement": 2.6,
        "eval_hier_avg_placement": 2.7,
        "top1_rate": 0.16,
        "top4_rate": 0.72,
        "explained_variance": 0.55,
        "placement_acc": 0.36,
        "entropy": 1.5,
        "approx_kl": 0.002,
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    _, doc, _ = write_dashboard(run_dir)
    assert "4v4 Train vs 1v7 Greedy Eval" in doc
    assert "train_4v4_place" in doc
    assert "eval_hier_place" in doc


def test_dashboard_render_and_receiver_roundtrip(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "rung1_small_v2"
    run_dir.mkdir(parents=True)
    metrics = [
        {
            "iteration": 1,
            "wall_time_s": 1700000000.0,
            "elapsed_s": 12.5,
            "iter_s": 12.5,
            "rollout_s": 9.0,
            "update_s": 3.5,
            "total_decisions": 32768,
            "decisions_per_sec": 2621.4,
            "decisions_per_game": 256.0,
            "world_size": 2,
            "precision": "fp32",
            "completed_games": 128.0,
            "avg_placement": 7.1,
            "top1_rate": 0.01,
            "top4_rate": 0.08,
            "explained_variance": 0.12,
            "placement_acc": 0.25,
            "entropy": 2.8,
            "approx_kl": 0.003,
        },
        {
            "iteration": 2,
            "wall_time_s": 1700000020.0,
            "elapsed_s": 25.0,
            "iter_s": 12.5,
            "rollout_s": 8.8,
            "update_s": 3.7,
            "total_decisions": 65536,
            "decisions_per_sec": 2621.4,
            "decisions_per_game": 240.0,
            "world_size": 2,
            "precision": "fp32",
            "completed_games": 128.0,
            "avg_placement": 5.4,
            "top1_rate": 0.08,
            "top4_rate": 0.34,
            "explained_variance": 0.45,
            "placement_acc": 0.41,
            "entropy": 2.9,
            "approx_kl": 0.004,
        },
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8"
    )
    (run_dir / "train.log").write_text(
        "[run_stage_tmux] Started\n[iter=2] ok <script>escaped</script>\n", encoding="utf-8"
    )

    out_path, doc, summary = write_dashboard(run_dir)
    assert out_path.exists()
    assert summary["iteration"] == 2
    assert summary["best_placement"] == 5.4
    assert "&lt;script&gt;escaped&lt;/script&gt;" in doc  # XSS escaped

    receiver = _load_receiver_module()
    srv = receiver.create_server("127.0.0.1", 0, tmp_path / "vps_data", upload_token="secret-up", view_token="secret-view")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Wrong token rejected cleanly (returns False, does not raise)
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"http://127.0.0.1:{port}/upload")
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", "wrong-token")
        assert push_dashboard_if_configured(run_dir, doc, summary) is False

        # Valid token succeeds
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", "secret-up")
        assert push_dashboard_if_configured(run_dir, doc, summary) is True

        # View without key fails with 401 (bypass local OS proxy for 127.0.0.1)
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            direct.open(f"http://127.0.0.1:{port}/")
        assert exc_info.value.code == 401

        # View with key returns index & dashboard HTML
        idx_html = direct.open(f"http://127.0.0.1:{port}/?key=secret-view").read().decode("utf-8")
        assert "rung1_small_v2" in idx_html
        run_html = direct.open(
            f"http://127.0.0.1:{port}/runs/rung1_small_v2.html?key=secret-view"
        ).read().decode("utf-8")
        assert "Avg Placement" in run_html
        assert "5.40" in run_html

        # Granular metrics.jsonl auto-synced with dashboard push (byte-for-byte identical)
        got_metrics_bytes = direct.open(
            f"http://127.0.0.1:{port}/runs/rung1_small_v2.metrics.jsonl?key=secret-view"
        ).read()
        assert got_metrics_bytes == (run_dir / "metrics.jsonl").read_bytes()

        # Standalone eval JSON upload + API listing + local pull_vps_data roundtrip
        eval_payload = {"vs_bots": {"avg_placement": 1.66}, "tavernbench": {"decision_accuracy": 0.48}}
        assert push_eval_json_if_configured("rung1_small_v2", eval_payload) is True
        runs_api = json.loads(
            direct.open(f"http://127.0.0.1:{port}/api/runs?key=secret-view").read().decode("utf-8")
        )
        assert len(runs_api["runs"]) == 1
        assert runs_api["runs"][0]["has_metrics_jsonl"] is True
        assert runs_api["runs"][0]["has_eval_json"] is True

        spec_pull = importlib.util.spec_from_file_location(
            "pull_vps_data", Path(__file__).resolve().parents[1] / "scripts" / "pull_vps_data.py"
        )
        assert spec_pull is not None and spec_pull.loader is not None
        pull_mod = importlib.util.module_from_spec(spec_pull)
        spec_pull.loader.exec_module(pull_mod)
        pulled_dir = tmp_path / "pulled_results"
        pull_mod.main(
            [
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--view-key",
                "secret-view",
                "--all",
                "--out-dir",
                str(pulled_dir),
            ]
        )
        assert (pulled_dir / "rung1_small_v2" / "metrics.jsonl").read_bytes() == got_metrics_bytes
        assert (pulled_dir / "rung1_small_v2" / "eval.json").read_text(encoding="utf-8") == json.dumps(eval_payload) or json.loads((pulled_dir / "rung1_small_v2" / "eval.json").read_text(encoding="utf-8")) == eval_payload
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashboard_action_breakdown_renders_all_10_action_groups(tmp_path):
    from autotavern_rl import dashboard, watchdog

    receiver = _load_receiver_module()
    assert receiver._ACTION_CHART_SPECS == dashboard._ACTION_CHART_SPECS
    spec_keys = [k for k, _, _ in dashboard._ACTION_CHART_SPECS]
    assert len(spec_keys) == len(watchdog.ACTION_GROUP_NAMES) == 10
    assert set(spec_keys) == set(watchdog.ACTION_GROUP_NAMES)

    run_dir = tmp_path / "runs" / "action_full10"
    run_dir.mkdir(parents=True)
    full_fracs = {
        "play_mag": 0.274,
        "activate_choose": 0.210,
        "buy": 0.106,
        "hero_other": 0.102,
        "move": 0.063,
        "end_turn": 0.048,
        "refresh": 0.124,
        "freeze": 0.043,
        "sell": 0.019,
        "upgrade": 0.011,
    }
    rows = [
        {
            "iteration": 1,
            "wall_time_s": 1700000010.0,
            "elapsed_s": 10.0,
            "world_size": 4,
            "avg_placement": 3.5,
            "top4_rate": 0.65,
            "top1_rate": 0.15,
            "action_fracs": {**full_fracs, "hero_other": 1.5, "sell": -0.2},  # out-of-range skipped as None
        },
        {
            "iteration": 2,
            "wall_time_s": 1700000030.0,
            "elapsed_s": 30.0,
            "world_size": 4,
            "avg_placement": 3.3,
            "top4_rate": 0.70,
            "top1_rate": 0.18,
            "action_fracs": full_fracs,
        },
    ]
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    _, doc, _ = write_dashboard(run_dir)
    assert 'data-chart="action-breakdown"' in doc
    for _, label, _ in dashboard._ACTION_CHART_SPECS:
        assert f"{label}: <b>" in doc
    assert "Choose/Act: <b>21.0%</b>" in doc
    assert "Hero/Gift: <b>10.2%</b>" in doc
    assert "Play/Mag: <b>27.4%</b>" in doc
    assert "150.0%" not in doc
    assert "-20.0%" not in doc
    # Verify skipped point rendered as single <circle> (not 2-point <polyline>) for hero_other (#e2e8f0)
    span = receiver._find_action_breakdown_card_span(doc)
    assert span is not None
    action_card = doc[span[0] : span[1]]
    assert 'stroke="#e2e8f0"' not in action_card
    assert 'fill="#e2e8f0"' in action_card


def test_receiver_upgrades_legacy_8_series_action_breakdown_card_live(tmp_path):
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_action10"
    data_dir.mkdir()
    run_name = "stage2c_legacy_8act"

    full_fracs = {
        "play_mag": 0.274,
        "activate_choose": 0.210,
        "buy": 0.106,
        "hero_other": 0.102,
        "move": 0.063,
        "end_turn": 0.048,
        "refresh": 0.124,
        "freeze": 0.043,
        "sell": 0.019,
        "upgrade": 0.011,
    }
    rows = [
        {"iteration": 1, "wall_time_s": 1700000010.0, "action_fracs": full_fracs},
        {"iteration": 50, "wall_time_s": 1700001000.0, "action_fracs": full_fracs},
    ]
    (data_dir / f"{run_name}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (data_dir / f"{run_name}.json").write_text(
        json.dumps({"run_name": run_name, "status": "running", "iteration": 50}), encoding="utf-8"
    )
    legacy_8_html = (
        "<!doctype html><html><head><title>Legacy8</title></head><body>"
        '<section class="grid">'
        '<div class="card"><div class="card-hd"><span class="card-title-row"><h3>Tavern Action Breakdown (%)</h3></span>'
        '<div class="legend"><span class="leg">Play/Mag: <b>27.400%</b></span></div></div>'
        '<!-- </div> comment must not confuse parser -->'
        '<div class="chart-hint">8 类操作</div>'
        '<svg><text>iter 1</text><text>iter 50</text></svg></div>'
        '<div class="card"><h3>Sibling Chart</h3><div class="empty">keep me</div></div>'
        "</section></body></html>"
    )
    (data_dir / f"{run_name}.html").write_text(legacy_8_html, encoding="utf-8")

    # 1. Upgrades legacy 8-series card in-place even with HTML comment `<!-- </div> -->` inside, without touching sibling
    upgraded = receiver._upgrade_action_breakdown_in_html(legacy_8_html, data_dir, run_name)
    assert upgraded.count("<h3>Tavern Action Breakdown (%)</h3>") == 1
    assert "Choose/Act: <b>21.0%</b>" in upgraded
    assert "Hero/Gift: <b>10.2%</b>" in upgraded
    assert "<h3>Sibling Chart</h3>" in upgraded
    assert "keep me" in upgraded
    assert "<!-- </div>" not in upgraded

    # 2. Idempotent fast-path: already-upgraded HTML is returned unchanged
    assert receiver._upgrade_action_breakdown_in_html(upgraded, data_dir, run_name) == upgraded

    # 3. Staleness & coverage guards (Codex P1 #1 & P2 #1):
    # 3a. Embedded card has newer iter tick (iter 100) than metrics.jsonl (iter 50) -> keep original
    newer_embedded = legacy_8_html.replace(">iter 50<", ">iter 100<")
    assert receiver._upgrade_action_breakdown_in_html(newer_embedded, data_dir, run_name) == newer_embedded

    # 3b. Partial metrics.jsonl (only iter 50, missing start iter 1) -> must NOT overwrite 1..50 chart
    partial_run = "partial_history_run"
    (data_dir / f"{partial_run}.metrics.jsonl").write_text(
        json.dumps({"iteration": 50, "action_fracs": full_fracs}) + "\n", encoding="utf-8"
    )
    assert receiver._upgrade_action_breakdown_in_html(legacy_8_html, data_dir, partial_run) == legacy_8_html

    # 3c. Metrics missing previously plotted Play/Mag series -> must NOT drop Play/Mag
    missing_series_run = "missing_play_mag"
    (data_dir / f"{missing_series_run}.metrics.jsonl").write_text(
        "\n".join(
            json.dumps({"iteration": it, "action_fracs": {"activate_choose": 0.21}}) for it in (1, 50)
        )
        + "\n",
        encoding="utf-8",
    )
    assert receiver._upgrade_action_breakdown_in_html(legacy_8_html, data_dir, missing_series_run) == legacy_8_html

    # 3d. Plotted SVG card with unreadable iter ticks -> preserve original
    unparseable_ticks = legacy_8_html.replace("iter 1", "t=1").replace("iter 50", "t=50")
    assert receiver._upgrade_action_breakdown_in_html(unparseable_ticks, data_dir, run_name) == unparseable_ticks

    # 3e. Non-chart plain card containing matching h3 without real svg/empty (even inside comment) -> leave untouched
    plain_card = '<div class="card"><h3>Tavern Action Breakdown (%)</h3><!-- <div class="empty"></div> --><p>notes</p></div>'
    assert receiver._upgrade_action_breakdown_in_html(plain_card, data_dir, run_name) == plain_card

    # 4. Run whose metrics lack activate_choose & hero_other stays untouched
    old_run = "no_extra_keys"
    (data_dir / f"{old_run}.metrics.jsonl").write_text(
        json.dumps({"iteration": 50, "action_fracs": {"play_mag": 0.5, "buy": 0.5}}) + "\n",
        encoding="utf-8",
    )
    assert receiver._upgrade_action_breakdown_in_html(legacy_8_html, data_dir, old_run) == legacy_8_html

    # 5. End-to-end HTTP GET /runs/<run>.html serves upgraded 10-series chart
    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up", view_token="vk")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        served = direct.open(f"http://127.0.0.1:{port}/runs/{run_name}.html?key=vk").read().decode("utf-8")
        assert "Choose/Act: <b>21.0%</b>" in served
        assert "Hero/Gift: <b>10.2%</b>" in served
        assert "<h3>Sibling Chart</h3>" in served
    finally:
        srv.shutdown()
        srv.server_close()
