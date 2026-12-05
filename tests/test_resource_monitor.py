"""Tests for Stage 2A Task 6: background resource sampling (`resource_monitor.py`)."""

from __future__ import annotations

import json
import time

import pytest

from autotavern_rl import resource_monitor as rm
from autotavern_rl.resource_monitor import ResourceMonitor, parse_nvidia_smi_resources


def _fake_sampler():
    seq = iter(range(10_000))

    def sample() -> dict:
        k = next(seq)
        util = [10.0, 90.0, 40.0][k % 3]
        return {
            "t": time.time(),
            "gpus": [
                {
                    "id": 0,
                    "util": util,
                    "mem_used_mb": 1000.0 + k,
                    "mem_total_mb": 8000.0,
                    "power_w": 50.0,
                    "temp_c": 60.0,
                    "foreign_pids": 1 if k == 1 else 0,
                }
            ],
            "cpu_pct": 100.0,
            "rss_gb": 1.5,
            "disk_free_gb": 42.0 - k * 0.001,
        }

    return sample


def test_monitor_writes_lines_and_summarizes_window(tmp_path):
    out = tmp_path / "resources.jsonl"
    mon = ResourceMonitor(out, interval_s=0.01, sampler=_fake_sampler())
    mon.start()
    time.sleep(0.15)
    summ = mon.window_summary()
    mon.stop()
    assert not mon.is_alive()

    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 3
    assert {"t", "gpus", "cpu_pct", "rss_gb", "disk_free_gb"} <= set(rows[0])
    assert summ["n_samples"] >= 3
    g0 = summ["gpus"][0]
    assert g0["id"] == 0 and g0["util_max"] == 90.0
    assert 10.0 <= g0["util_mean"] <= 90.0
    assert g0["foreign_pids_max"] == 1
    assert summ["disk_free_gb_min"] <= 42.0

    # window resets after each call
    second = mon.window_summary()
    assert second["n_samples"] <= 2


def test_monitor_survives_sampler_errors(tmp_path):
    calls = {"n": 0}

    def bad() -> dict:
        calls["n"] += 1
        raise RuntimeError("boom")

    mon = ResourceMonitor(tmp_path / "r.jsonl", interval_s=0.01, sampler=bad)
    mon.start()
    time.sleep(0.05)
    mon.stop()
    assert calls["n"] >= 2 and not mon.is_alive()
    assert mon.window_summary()["n_samples"] == 0


def test_parse_nvidia_smi_resources_counts_foreign_pids():
    gpu_csv = "0, GPU-aaa, 35, 2000, 8000, 55.5, 61\n1, GPU-bbb, [N/A], 10, 8000, [N/A], 40\n"
    apps_csv = "GPU-aaa, 111, 1500\nGPU-aaa, 222, 300\nGPU-bbb, 333, 5\n"
    gpus = parse_nvidia_smi_resources(gpu_csv, apps_csv, own_pids={111}, gpu_ids=None)
    assert [g["id"] for g in gpus] == [0, 1]
    assert gpus[0] == {
        "id": 0,
        "util": 35.0,
        "mem_used_mb": 2000.0,
        "mem_total_mb": 8000.0,
        "power_w": 55.5,
        "temp_c": 61.0,
        "foreign_pids": 1,
    }
    assert gpus[1]["util"] is None and gpus[1]["power_w"] is None and gpus[1]["foreign_pids"] == 1
    assert [g["id"] for g in parse_nvidia_smi_resources(gpu_csv, apps_csv, own_pids=set(), gpu_ids=[1])] == [1]


def test_default_sampler_without_gpu_tools_reports_empty_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "_query_gpus_nvml", lambda gpu_ids, own_pids: None)

    def _no_smi(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(rm.subprocess, "check_output", _no_smi)
    s = rm.DefaultSampler(disk_path=tmp_path)
    s()
    row = s()
    assert row["gpus"] == []
    assert row["disk_free_gb"] > 0.0
    assert row["cpu_pct"] is None or row["cpu_pct"] >= 0.0


def test_run_training_writes_resources(tmp_path, tiny_model_cfg, monkeypatch):
    from autotavern_rl.ppo_train import TrainConfig, run_training
    from autotavern_rl.stats import SEEDSET_SMOKE

    monkeypatch.setattr(rm, "DefaultSampler", lambda **kw: _fake_sampler())
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=1,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        diag_sample_frac=0.0,
        slim_every_iters=0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        watchdog_enabled=False,
    )
    run_dir = tmp_path / "runs" / "res"
    metrics_path = run_training(tiny_model_cfg, cfg, run_dir, device_override="cpu")
    rec = json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["resources"]["n_samples"] >= 1
    assert rec["resources"]["gpus"][0]["util_max"] in (10.0, 90.0, 40.0)
    assert (run_dir / "resources.jsonl").exists()
