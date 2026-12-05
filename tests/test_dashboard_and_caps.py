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
        assert json.loads((pulled_dir / "rung1_small_v2" / "eval.json").read_text(encoding="utf-8")) == eval_payload
    finally:
        srv.shutdown()
        srv.server_close()
