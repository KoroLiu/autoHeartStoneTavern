"""Comprehensive tests for PPO watchdog, action breakdown, normalized entropy, WeChat push,
periodic eval integration, lab_guard lifecycle reporting, and VPS dead-man's switch."""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl import lab_guard
from autotavern_rl.dashboard import (
    push_dashboard_if_configured,
    read_run_status,
    write_dashboard,
    write_run_status,
)
from autotavern_rl.episode_buffer import RolloutBatch
from autotavern_rl.model import ModelConfig
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training
from autotavern_rl.watchdog import (
    ACTION_GROUP_NAMES,
    PPOWatchdog,
    WatchdogConfig,
    build_dashboard_url,
    compute_action_fracs,
    compute_normalized_entropy,
    count_action_groups,
    send_wechat_notification,
)
from tests.test_ppo_toy_env import _IdentityAdapter, _ToyMaskedPolicy


def _load_receiver_module():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver", Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_action_groups_cover_all_245_indices_without_gaps():
    all_actions = np.arange(245, dtype=np.int64)
    counts = count_action_groups(all_actions)
    assert int(counts.sum()) == 245
    expected = {
        "end_turn": 1,
        "refresh": 1,
        "freeze": 1,
        "upgrade": 1,
        "hero_other": 4,
        "buy": 8,
        "sell": 7,
        "activate_choose": 23,
        "play_mag": 150,
        "move": 49,
    }
    got = dict(zip(ACTION_GROUP_NAMES, [int(c) for c in counts]))
    assert got == expected

    # Spot-check boundary action IDs
    fracs = compute_action_fracs([0, 2, 196, 244])
    assert abs(fracs["end_turn"] - 0.25) < 1e-6
    assert abs(fracs["freeze"] - 0.25) < 1e-6
    assert abs(fracs["move"] - 0.50) < 1e-6
    assert abs(sum(fracs.values()) - 1.0) < 1e-5


def test_normalized_entropy_ignores_k1_and_bounds_to_unit_interval():
    # Batch of 3: K=1 (forced EndTurn -> ignored), K=4 uniform (norm=1.0), K=8 deterministic (norm~0.0)
    masks = torch.zeros((3, 245), dtype=torch.bool)
    masks[0, 0] = True
    masks[1, :4] = True
    masks[2, :8] = True

    logits = torch.full((3, 245), -1e9, dtype=torch.float32)
    logits[0, 0] = 0.0
    logits[1, :4] = 0.0  # uniform over 4 -> H = ln(4) -> norm_H = 1.0
    logits[2, :8] = -20.0
    logits[2, 0] = 20.0  # deterministic over 8 -> H ~ 0.0 -> norm_H ~ 0.0

    ent = torch.distributions.Categorical(logits=logits).entropy()
    ne_sum, ne_cnt = compute_normalized_entropy(ent, masks)
    assert ne_cnt == 2
    assert abs((ne_sum / ne_cnt) - 0.5) < 1e-4

    # All K=1 batch -> count 0, sum 0
    k1_masks = torch.zeros((4, 245), dtype=torch.bool)
    k1_masks[:, 0] = True
    assert compute_normalized_entropy(torch.zeros(4), k1_masks) == (0.0, 0)


def _base_healthy_rec(it: int = 10, **overrides) -> dict:
    rec = {
        "iteration": it,
        "avg_placement": 5.5,
        "top4_rate": 0.25,
        "decisions_per_game": 180.0,
        "decisions_per_sec": 3000.0,
        "explained_variance": 0.25,
        "entropy": 1.8,
        "norm_entropy": 0.55,
        "norm_entropy_samples": 1000,
        "policy_loss": -0.01,
        "value_loss": 0.2,
        "placement_loss": 1.8,
        "approx_kl": 0.01,
        "grad_norm": 0.8,
        "kl_aborted": 0.0,
        "first_mb_ratio_max_err": 1e-5,
        "truncated_game_rate": 0.0,
        "precision": "fp32",
        "nan_detected": 0.0,
        "action_fracs": {
            "end_turn": 0.12,
            "refresh": 0.15,
            "freeze": 0.03,
            "upgrade": 0.05,
            "hero_other": 0.05,
            "buy": 0.20,
            "sell": 0.08,
            "activate_choose": 0.05,
            "play_mag": 0.22,
            "move": 0.05,
        },
    }
    rec.update(overrides)
    return rec


def test_watchdog_red_lines_nan_and_dpg_streak():
    wd = PPOWatchdog(WatchdogConfig(cooldown_s=1800.0))

    # Red line 1: NaN/Inf halts immediately
    rep_nan = wd.evaluate(_base_healthy_rec(it=1, policy_loss=float("nan")), now=1000.0)
    assert rep_nan.should_halt is True
    assert rep_nan.health == "HALTED"
    assert any(a.code == "halt_nan_inf" for a in rep_nan.alerts_to_notify)

    # Red line 2: dec/g > 1500 requires 3 consecutive iterations
    wd2 = PPOWatchdog(WatchdogConfig())
    assert wd2.evaluate(_base_healthy_rec(it=1, decisions_per_game=1600.0), now=100.0).should_halt is False
    assert wd2.evaluate(_base_healthy_rec(it=2, decisions_per_game=1700.0), now=110.0).should_halt is False
    # Resetting below 1500 resets streak
    assert wd2.evaluate(_base_healthy_rec(it=3, decisions_per_game=400.0), now=120.0).should_halt is False
    assert wd2.evaluate(_base_healthy_rec(it=4, decisions_per_game=1600.0), now=130.0).should_halt is False
    assert wd2.evaluate(_base_healthy_rec(it=5, decisions_per_game=1650.0), now=140.0).should_halt is False
    rep3 = wd2.evaluate(_base_healthy_rec(it=6, decisions_per_game=1800.0), now=150.0)
    assert rep3.should_halt is True
    assert rep3.health == "HALTED"
    assert any(a.code == "halt_dpg_loop" for a in rep3.alerts_to_notify)


def test_watchdog_all_yellow_rules_cooldown_and_milestones():
    wd = PPOWatchdog(WatchdogConfig(cooldown_s=600.0))

    # Build 5 healthy iters of FPS history (3000 dec/s) & verify EV < 0 does NOT warn before iter 80
    for i in range(1, 6):
        rep = wd.evaluate(_base_healthy_rec(it=i, explained_variance=-0.4), now=1000.0 + i)
        assert rep.health == "HEALTHY"
        assert rep.alerts == []

    # At iter 80, EV < 0 DOES warn; also test truncated_rate, norm_entropy, fps drop, ratio_err (fp32)
    rep_w = wd.evaluate(
        _base_healthy_rec(
            it=80,
            explained_variance=-0.1,
            norm_entropy=0.08,
            truncated_game_rate=0.05,
            decisions_per_sec=700.0,  # < 30% of 3000
            first_mb_ratio_max_err=0.005,  # > 1e-3 for fp32
        ),
        now=2000.0,
    )
    codes = {a.code for a in rep_w.alerts}
    assert {"warn_neg_ev", "warn_norm_entropy", "warn_truncated", "warn_fps_drop", "warn_ratio_err"} <= codes
    assert rep_w.health == "WARNING"
    assert rep_w.should_halt is False
    assert {a.code for a in rep_w.alerts_to_notify} >= codes

    # Cooldown suppresses WeChat re-notification within 600s, while dashboard still shows active alerts
    rep_cool = wd.evaluate(_base_healthy_rec(it=81, norm_entropy=0.07), now=2100.0)
    assert any(a.code == "warn_norm_entropy" for a in rep_cool.alerts)
    assert not any(a.code == "warn_norm_entropy" for a in rep_cool.alerts_to_notify)

    # After cooldown expires (>= 2600), notification fires again
    rep_after = wd.evaluate(_base_healthy_rec(it=82, norm_entropy=0.07), now=2700.0)
    assert any(a.code == "warn_norm_entropy" for a in rep_after.alerts_to_notify)

    # BF16 ratio tolerance: 0.02 is OK for amp_bf16, 0.08 warns
    assert not any(
        a.code == "warn_ratio_err"
        for a in wd.evaluate(_base_healthy_rec(it=83, precision="amp_bf16", first_mb_ratio_max_err=0.02), now=2800.0).alerts
    )
    assert any(
        a.code == "warn_ratio_err"
        for a in wd.evaluate(_base_healthy_rec(it=84, precision="amp_bf16", first_mb_ratio_max_err=0.08), now=2900.0).alerts
    )

    # 5-iter streaks: Move+Freeze > 55%, EndTurn > 50%, kl_aborted
    wd_streak = PPOWatchdog(WatchdogConfig())
    bad_fracs = dict(_base_healthy_rec()["action_fracs"])
    bad_fracs.update({"move": 0.45, "freeze": 0.15, "end_turn": 0.55})
    for k in range(1, 5):
        r = wd_streak.evaluate(_base_healthy_rec(it=k, action_fracs=bad_fracs, kl_aborted=1.0), now=3000.0 + k)
        assert not any(a.code in ("warn_move_freeze", "warn_end_turn", "warn_kl_abort") for a in r.alerts)
    r5 = wd_streak.evaluate(_base_healthy_rec(it=5, action_fracs=bad_fracs, kl_aborted=1.0), now=3010.0)
    assert {"warn_move_freeze", "warn_end_turn", "warn_kl_abort"} <= {a.code for a in r5.alerts}

    # Milestones (5.0 -> 4.0 -> 3.5) fire once each and persist across state_dict resume
    wd_m = PPOWatchdog(WatchdogConfig())
    r_m1 = wd_m.evaluate(_base_healthy_rec(it=20, avg_placement=4.8), now=4000.0)
    assert [a.code for a in r_m1.alerts_to_notify] == ["milestone_place_5.0"]
    # Reload into a new watchdog (simulating --resume)
    wd_m2 = PPOWatchdog(WatchdogConfig())
    wd_m2.load_state_dict(wd_m.state_dict())
    r_m2 = wd_m2.evaluate(_base_healthy_rec(it=21, avg_placement=3.4), now=4010.0)
    assert {a.code for a in r_m2.alerts_to_notify} == {"milestone_place_4.0", "milestone_place_3.5"}
    # Already reached milestones do not fire again
    r_m3 = wd_m2.evaluate(_base_healthy_rec(it=22, avg_placement=3.1), now=4020.0)
    assert r_m3.alerts_to_notify == []


def test_wechat_push_wxpusher_and_serverchan_mock_http(monkeypatch):
    received: list[tuple[str, dict]] = []

    class MockHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.path, body))
            if self.path == "/wx":
                resp = b'{"code":1000,"msg":"ok"}'
            else:
                resp = b'{"code":0,"message":"ok"}'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("WXPUSHER_API_URL", f"http://127.0.0.1:{port}/wx")
        monkeypatch.setenv("WXPUSHER_APP_TOKEN", "AT_demo_token")
        monkeypatch.setenv("WXPUSHER_UID", "UID_user1, UID_user2")
        monkeypatch.setenv("SERVERCHAN_API_BASE", f"http://127.0.0.1:{port}/sc")
        monkeypatch.setenv("SERVERCHAN_SENDKEY", "SCT_demo_key")
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUBLIC_URL", "http://example-vps.test:8787")
        monkeypatch.setenv("AUTOTAVERN_VIEW_TOKEN", "viewtok")

        dash_url = build_dashboard_url("rung1_small_v2")
        assert dash_url == "http://example-vps.test:8787/runs/rung1_small_v2.html?key=viewtok"

        res = send_wechat_notification("测试标题", "正文内容", dashboard_url=dash_url)
        assert res == {"wxpusher": True, "serverchan": True}
        assert len(received) == 2

        wx_path, wx_body = received[0]
        assert wx_path == "/wx"
        assert wx_body["appToken"] == "AT_demo_token"
        assert wx_body["uids"] == ["UID_user1", "UID_user2"]
        assert wx_body["contentType"] == 3
        assert wx_body["url"] == dash_url

        sc_path, sc_body = received[1]
        assert sc_path == "/sc/SCT_demo_key.send"
        assert sc_body["title"] == "测试标题"
        assert dash_url in sc_body["desp"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_receiver_deadman_switch_only_alerts_stale_running_and_resets_on_recovery(tmp_path, monkeypatch):
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_data"
    data_dir.mkdir()
    now = 1_750_000_000.0

    def _write_meta(name: str, status: str, received_at: float):
        (data_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "run_name": name,
                    "status": status,
                    "health": "HEALTHY",
                    "iteration": 42,
                    "avg_placement": 4.2,
                    "received_at": received_at,
                }
            ),
            encoding="utf-8",
        )

    _write_meta("run_fresh", "running", now - 120.0)
    _write_meta("run_stale", "running", now - 960.0)       # 16 min silent -> MUST alert!
    _write_meta("run_waiting", "waiting_gpu", now - 7200.0) # 2h silent waiting GPU -> MUST NOT alert!
    _write_meta("run_done", "completed", now - 7200.0)      # completed -> MUST NOT alert!
    _write_meta("run_halted", "halted_anomaly", now - 7200.0)
    _write_meta("run_failed", "failed", now - 7200.0)

    sent: list[tuple[str, str, str]] = []

    def _fake_notify(title: str, md: str, *, dashboard_url: str = ""):
        sent.append((title, md, dashboard_url))
        return {"wxpusher": True}

    alerted = receiver.check_deadman_once(
        data_dir,
        now=now,
        timeout_s=900.0,
        notify_fn=_fake_notify,
        public_base_url="http://vps.test:8787",
        view_token="vk",
    )
    assert alerted == ["run_stale"]
    assert len(sent) == 1
    assert "run_stale" in sent[0][0]
    assert sent[0][2] == "http://vps.test:8787/runs/run_stale.html?key=vk"

    # Re-running immediately must NOT re-spam
    alerted2 = receiver.check_deadman_once(data_dir, now=now + 60.0, timeout_s=900.0, notify_fn=_fake_notify)
    assert alerted2 == []
    assert len(sent) == 1

    # Uploading a fresh heartbeat resets deadman_alerted and triggers recovery notice
    recovery_done = threading.Event()
    rec_msgs: list[str] = []

    def _rec_notify(title: str, md: str, *, dashboard_url: str = ""):
        rec_msgs.append(title)
        recovery_done.set()

    srv = receiver.create_server(
        "127.0.0.1",
        0,
        data_dir,
        upload_token="tok",
        view_token="vk",
        public_base_url="http://vps.test:8787",
        notify_fn=_rec_notify,
    )
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"http://127.0.0.1:{port}/upload")
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", "tok")
        ok = push_dashboard_if_configured(
            tmp_path / "run_stale",
            "<html>ok</html>",
            {"run_name": "run_stale", "status": "running", "health": "HEALTHY", "iteration": 43},
        )
        assert ok is True
        assert recovery_done.wait(timeout=3.0)
        assert any("恢复" in m for m in rec_msgs)
        meta_after = json.loads((data_dir / "run_stale.json").read_text(encoding="utf-8"))
        assert meta_after["deadman_alerted"] is False

        # Index page includes lifecycle badges
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        idx = direct.open(f"http://127.0.0.1:{port}/?key=vk").read().decode("utf-8")
        assert "WAITING_GPU" in idx
        assert "HALTED_ANOMALY" in idx
    finally:
        srv.shutdown()
        srv.server_close()


def test_dashboard_renders_health_banner_and_new_charts(tmp_path):
    run_dir = tmp_path / "runs" / "demo_watchdog"
    run_dir.mkdir(parents=True)
    rows = [
        {
            **_base_healthy_rec(it=1),
            "wall_time_s": 1700000000.0,
            "elapsed_s": 10.0,
            "iter_s": 10.0,
            "rollout_s": 7.0,
            "update_s": 3.0,
            "total_decisions": 16384,
            "completed_games": 64.0,
            "top1_rate": 0.05,
            "placement_acc": 0.30,
        },
        {
            **_base_healthy_rec(it=100, avg_placement=3.4, norm_entropy=0.42),
            "wall_time_s": 1700001000.0,
            "elapsed_s": 1000.0,
            "iter_s": 10.0,
            "rollout_s": 7.0,
            "update_s": 3.0,
            "total_decisions": 1638400,
            "completed_games": 64.0,
            "top1_rate": 0.22,
            "placement_acc": 0.62,
            "tb_decision_acc": 0.56,
            "tb_full_acc": 0.61,
            "eval_avg_placement": 3.25,
        },
    ]
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    write_run_status(
        run_dir,
        "running",
        reason="iter 100/1500",
        health="WARNING",
        alerts=[
            {
                "level": "warn",
                "code": "warn_test",
                "title": "测试告警 <tag>",
                "message": "模拟消息",
                "suggestion": "调整超参",
            }
        ],
    )
    _, doc, summary = write_dashboard(run_dir)
    assert summary["health"] == "WARNING"
    assert summary["tb_decision_acc"] == 0.56
    assert summary["eval_avg_placement"] == 3.25
    assert "Normalized Entropy" in doc
    assert "Tavern Action Breakdown" in doc
    assert "TavernBench 30-Task Accuracy" in doc
    assert "测试告警 &lt;tag&gt;" in doc
    assert "建议：调整超参" in doc


def test_ppo_update_step_nan_guard_preserves_weights():
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    adapter = _IdentityAdapter()
    before_weights = [p.detach().clone() for p in model.parameters()]

    n = 64
    feats = np.zeros((n, 8), dtype=np.float32)
    feats[0, 0] = float("nan")  # inject NaN observation -> produces NaN logits
    masks = np.zeros((n, 245), dtype=bool)
    masks[:, :4] = True
    batch = RolloutBatch(
        features=feats,
        cards=np.zeros((n, 1), dtype=np.int32),
        action_mask=masks,
        actions=np.zeros(n, dtype=np.int64),
        old_log_probs=np.full(n, -1.386, dtype=np.float32),
        values=np.zeros(n, dtype=np.float32),
        returns=np.zeros(n, dtype=np.float32),
        advantages=np.ones(n, dtype=np.float32),
        placements=np.zeros(n, dtype=np.int64),
        has_placement=np.ones(n, dtype=bool),
        stats={},
    )
    cfg = TrainConfig(minibatch_size=64, micro_batch_size=64, epochs=1)
    res = ppo_update_step(model, opt, batch, adapter, cfg, torch.device("cpu"))
    assert res["nan_detected"] == 1.0
    assert res["opt_steps"] == 0.0
    for b, p in zip(before_weights, model.parameters()):
        assert torch.equal(b, p.detach()), "Model weights must NOT be corrupted on NaN/Inf!"


def test_run_training_periodic_eval_and_redline_halt_preserves_checkpoint(tmp_path, monkeypatch):
    # Part 1: Periodic eval integration (fast 2-game bot eval + mocked 30-task TavernBench)
    run_dir = tmp_path / "runs" / "eval_smoke"
    model_cfg = ModelConfig.from_yaml("configs/model_small.yaml")
    bench_dir = tmp_path / "fake_bench"
    (bench_dir / "data" / "eval").mkdir(parents=True)
    (bench_dir / "data" / "eval" / "labels.jsonl").write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(
        "autotavern_rl.ppo_train.evaluate_tavernbench",
        lambda *args, **kwargs: {
            "decision_accuracy": 0.52,
            "full_play_accuracy": 0.60,
            "combat_accuracy": 0.85,
        },
    )
    notified: list[str] = []
    monkeypatch.setattr(
        "autotavern_rl.ppo_train.send_wechat_notification",
        lambda title, md, **kw: notified.append(title) or {"wxpusher": True},
    )

    train_cfg = TrainConfig(
        seed=11,
        n_games_per_rank=2,
        threads_per_rank=2,
        target_decisions_per_iter=256,
        total_iterations=1,
        minibatch_size=128,
        micro_batch_size=128,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=1,
        eval_bot_games=2,
        eval_bench_root=str(bench_dir),
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    metrics_path = run_training(model_cfg, train_cfg, run_dir, device_override="cpu")
    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert 0.0 <= rows[0]["norm_entropy"] <= 1.0
    assert abs(sum(rows[0]["action_fracs"].values()) - 1.0) < 1e-4
    assert rows[0]["tb_decision_acc"] == pytest.approx(0.52)
    assert "eval_avg_placement" in rows[0]
    assert read_run_status(run_dir)["status"] == "completed"

    # Part 2: Red-line NaN halt on resumed iter 2 preserves iter 1 checkpoint & writes halted_anomaly
    real_update = ppo_update_step
    def _nan_update(*args, **kwargs):
        out = real_update(*args, **kwargs)
        out["nan_detected"] = 1.0
        out["policy_loss"] = float("nan")
        return out

    monkeypatch.setattr("autotavern_rl.ppo_train.ppo_update_step", _nan_update)
    train_cfg.total_iterations = 3
    train_cfg.eval_every_iters = 0
    run_training(model_cfg, train_cfg, run_dir, resume=True, device_override="cpu")

    status = read_run_status(run_dir)
    assert status["status"] == "halted_anomaly"
    assert status["health"] == "HALTED"
    # Previous safe checkpoint (iter 1) must be preserved; anomalous iter 2 must NOT be saved
    assert (run_dir / "checkpoints" / "ckpt_step_00000001.pt").exists()
    assert not (run_dir / "checkpoints" / "ckpt_step_00000002.pt").exists()
    assert any("熔断" in t for t in notified)


def test_lab_guard_wait_tick_and_status_lifecycle(tmp_path, monkeypatch):
    # Verify wait_for_idle_gpus invokes on_wait_tick on each wait cycle
    ticks: list[tuple[int, int]] = []
    busy = [lab_guard.GpuStatus(0, 8000, {1})]
    idle = [lab_guard.GpuStatus(0, 10, set())]
    seq = iter([busy, idle, idle])
    chosen = lab_guard.wait_for_idle_gpus(
        count=1,
        max_vram_mib=1024,
        poll_interval_s=1.0,
        confirm_polls=2,
        query_fn=lambda: next(seq),
        sleep_fn=lambda _s: None,
        on_wait_tick=lambda free_n, streak: ticks.append((free_n, streak)),
    )
    assert chosen == [0]
    assert ticks == [(0, 0), (1, 1)]

    # Verify launch_guarded_stage preserves halted_anomaly status instead of overwriting with failed/completed
    run_dir = tmp_path / "runs" / "halt_test"
    guard_cfg = tmp_path / "lab_guard.yaml"
    guard_cfg.write_text(
        "threads_per_gpu: 4\nmax_total_cpu_threads: 16\nmax_free_vram_mib: 1024\n"
        "poll_interval_s: 1\nmax_runs_gb: 2.0\nmin_partition_free_gb: 0.001\n",
        encoding="utf-8",
    )
    reported_statuses: list[str] = []
    monkeypatch.setattr(lab_guard, "query_gpus", lambda: [lab_guard.GpuStatus(0, 10, set())])
    monkeypatch.setattr(
        lab_guard,
        "_safe_report_status",
        lambda rd, st, reason="", **kw: reported_statuses.append(st),
    )

    class _FakeProc:
        pid = 12345
        returncode = 2

        def poll(self):
            write_run_status(run_dir, "halted_anomaly", reason="NaN detected", health="HALTED")
            return 2

    monkeypatch.setattr(lab_guard.subprocess, "Popen", lambda *a, **kw: _FakeProc())
    rc = lab_guard.launch_guarded_stage(
        n_gpus=1,
        model_cfg="configs/model_small.yaml",
        train_cfg="configs/ppo_rung1_baseline.yaml",
        run_dir=run_dir,
        guard_cfg_path=guard_cfg,
    )
    assert rc == 2
    assert reported_statuses == ["running"]
    assert read_run_status(run_dir)["status"] == "halted_anomaly"
