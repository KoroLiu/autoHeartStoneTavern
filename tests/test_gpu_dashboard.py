"""TDD tests for occupied-GPU tracking, dashboard GPU visualization, and standalone VPS receiver routes."""

from __future__ import annotations

import ast
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from autotavern_rl import dashboard, ppo_train, resource_monitor
from autotavern_rl.model import ModelConfig
from autotavern_rl.ppo_train import TrainConfig


def _load_receiver_module():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver_gpu_test",
        Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AnchorNestingChecker(HTMLParser):
    """Checks that no <a> element is ever nested inside another <a> element."""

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


def _make_8gpu_resource_samples(
    *,
    active_ids=(4, 5, 6, 7),
    foreign_ids=(),
    n_samples: int = 6,
    base_t: float = 1796472400.0,
) -> list[dict]:
    samples = []
    for k in range(n_samples):
        gpus = []
        for gid in range(8):
            if gid in active_ids:
                util = 88.0 if k % 2 == 1 else 28.0
                mem_used = 8781.0 + gid * 10.0
                power = 390.0 if k % 2 == 1 else 150.0
                temp = 58.0 + (gid % 4)
                fpids = 1 if gid in foreign_ids else 0
            elif gid in foreign_ids:
                util = 95.0
                mem_used = 24000.0
                power = 410.0
                temp = 72.0
                fpids = 1
            else:
                util = 0.0
                mem_used = 638.0
                power = 18.0
                temp = 29.0
                fpids = 0
            gpus.append(
                {
                    "id": gid,
                    "util": util,
                    "mem_used_mb": mem_used,
                    "mem_total_mb": 49140.0,
                    "power_w": power,
                    "temp_c": temp,
                    "foreign_pids": fpids,
                }
            )
        samples.append(
            {
                "t": base_t + k * 10.0,
                "gpus": gpus,
                "cpu_pct": 115.0,
                "rss_gb": 2.75,
                "disk_free_gb": 234.5,
            }
        )
    return samples


def _make_8gpu_metrics_rows(
    *,
    active_ids=(4, 5, 6, 7),
    foreign_ids=(),
    n_iters: int = 4,
    world_size: int = 4,
) -> list[dict]:
    rows = []
    for it in range(1, n_iters + 1):
        gpus = []
        for gid in range(8):
            if gid in active_ids:
                gpus.append(
                    {
                        "id": gid,
                        "util_mean": 55.0 + it,
                        "util_max": 92.0,
                        "mem_used_mb_mean": 8780.0,
                        "mem_used_mb_max": 8800.0,
                        "mem_total_mb_mean": 49140.0,
                        "mem_total_mb_max": 49140.0,
                        "power_w_mean": 270.0 + it * 2,
                        "power_w_max": 405.0,
                        "temp_c_mean": 52.0,
                        "temp_c_max": 62.0,
                        "foreign_pids_max": 1.0 if gid in foreign_ids else 0.0,
                    }
                )
            elif gid in foreign_ids:
                gpus.append(
                    {
                        "id": gid,
                        "util_mean": 96.0,
                        "util_max": 100.0,
                        "mem_used_mb_mean": 28000.0,
                        "mem_used_mb_max": 28000.0,
                        "mem_total_mb_mean": 49140.0,
                        "mem_total_mb_max": 49140.0,
                        "power_w_mean": 410.0,
                        "power_w_max": 430.0,
                        "temp_c_mean": 74.0,
                        "temp_c_max": 76.0,
                        "foreign_pids_max": 1.0,
                    }
                )
            else:
                gpus.append(
                    {
                        "id": gid,
                        "util_mean": 0.0,
                        "util_max": 0.0,
                        "mem_used_mb_mean": 638.0,
                        "mem_used_mb_max": 638.0,
                        "mem_total_mb_mean": 49140.0,
                        "mem_total_mb_max": 49140.0,
                        "power_w_mean": 18.0,
                        "power_w_max": 20.0,
                        "temp_c_mean": 29.0,
                        "temp_c_max": 29.0,
                        "foreign_pids_max": 0.0,
                    }
                )
        rows.append(
            {
                "iteration": it,
                "wall_time_s": 1796472400.0 + it * 20.0,
                "elapsed_s": it * 20.0,
                "iter_s": 20.0,
                "rollout_s": 13.0,
                "update_s": 7.0,
                "total_decisions": it * 65536,
                "decisions_per_sec": 3276.8,
                "decisions_per_game": 290.0,
                "world_size": world_size,
                "precision": "fp32",
                "mode": "mixed",
                "completed_games": 256.0,
                "avg_placement": 3.6 - it * 0.05,
                "top1_rate": 0.15,
                "top4_rate": 0.65,
                "explained_variance": 0.6,
                "placement_acc": 0.38,
                "entropy": 0.58,
                "norm_entropy": 0.18,
                "approx_kl": 0.002,
                "resources": {
                    "n_samples": 2,
                    "gpus": gpus,
                    "cpu_pct_mean": 112.0,
                    "cpu_pct_max": 120.0,
                    "rss_gb_mean": 2.6,
                    "rss_gb_max": 2.8,
                    "disk_free_gb_min": 234.5,
                },
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. parse_visible_gpu_ids & ppo_train wiring
# ---------------------------------------------------------------------------


def test_parse_visible_gpu_ids_valid_and_invalid(monkeypatch):
    parse_fn = resource_monitor.parse_visible_gpu_ids
    assert parse_fn("4,5,6,7") == [4, 5, 6, 7]
    assert parse_fn(" 2 , 0 , 2 ") == [2, 0]
    # Explicit empty or -1 hides all GPUs in CUDA -> [] (no GPUs), distinct from None (unset/unknown)
    assert parse_fn("") == []
    assert parse_fn("   ") == []
    assert parse_fn("-1") == []
    assert parse_fn("NoDevFiles") == []
    # UUID / MIG / malformed tokens -> unknown mapping (None)
    assert parse_fn("GPU-1234abcd-5678") is None
    assert parse_fn("0,MIG-GPU-1234") is None
    assert parse_fn("0,abc") is None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert parse_fn() == [4, 5, 6, 7]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert parse_fn() == []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert parse_fn() is None


def test_rank_gpu_resolution_and_ddp_aggregation():
    # Pure CPU ranks -> []
    assert resource_monitor.resolve_rank_gpu_id("cpu", None, "4,5,6,7") is None
    assert resource_monitor.aggregate_rank_gpu_ids([None, None]) == []

    # Shared CUDA_VISIBLE_DEVICES="4,5,6,7" across 4 DDP ranks (local_rank 0..3)
    per_rank = [resource_monitor.resolve_rank_gpu_id("cuda", r, "4,5,6,7") for r in range(4)]
    assert per_rank == [4, 5, 6, 7]
    assert resource_monitor.aggregate_rank_gpu_ids(per_rank) == [4, 5, 6, 7]

    # Per-rank isolated CUDA_VISIBLE_DEVICES ("4", "5", "6", "7") each seeing cuda:0
    isolated = [resource_monitor.resolve_rank_gpu_id("cuda", 0, str(g)) for g in (4, 5, 6, 7)]
    assert isolated == [4, 5, 6, 7]
    assert resource_monitor.aggregate_rank_gpu_ids(isolated) == [4, 5, 6, 7]

    # Unset CUDA_VISIBLE_DEVICES -> device index directly
    assert resource_monitor.resolve_rank_gpu_id("cuda", 2, None) == 2

    # UUID mapping unknown -> falls back to None (unfiltered)
    unk = resource_monitor.resolve_rank_gpu_id("cuda", 0, "GPU-1234-abcd")
    assert unk == resource_monitor.UNKNOWN_GPU_ID
    assert resource_monitor.aggregate_rank_gpu_ids([4, unk]) is None


def test_ppo_train_cpu_passes_empty_gpu_ids_to_resource_monitor(tmp_path, monkeypatch):
    captured: dict = {}

    class _StubMonitor:
        def __init__(self, out_path, interval_s=10.0, gpu_ids=None, sampler=None, own_pids=None):
            captured["gpu_ids"] = gpu_ids
            captured["own_pids"] = own_pids

        def start(self):
            pass

        def window_summary(self):
            return {"n_samples": 0, "gpus": []}

        def stop(self, timeout=30.0):
            pass

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setattr(ppo_train, "ResourceMonitor", _StubMonitor)

    run_dir = tmp_path / "runs" / "gpu_id_wire_smoke"
    model_cfg = ModelConfig.from_yaml("configs/model_small.yaml")
    train_cfg = TrainConfig(
        seed=7,
        n_games_per_rank=1,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=1,
        minibatch_size=64,
        micro_batch_size=64,
        epochs=1,
        checkpoint_every_iters=0,
        eval_every_iters=0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    ppo_train.run_training(model_cfg, train_cfg, run_dir, device_override="cpu")
    # CPU training MUST pass [] so host GPUs are never attributed to a CPU run
    assert captured["gpu_ids"] == []


# ---------------------------------------------------------------------------
# 2. select_task_gpu_ids across all 4 priority levels (both dashboard & receiver)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl_name", ["dashboard", "receiver"])
def test_select_task_gpu_ids_all_priorities(impl_name):
    receiver = _load_receiver_module()
    selector = dashboard.select_task_gpu_ids if impl_name == "dashboard" else receiver.select_task_gpu_ids

    samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1))
    metrics = _make_8gpu_metrics_rows(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), world_size=4)

    # Priority 1: explicit_gpu_ids overrides everything (filtered to observed IDs, sorted)
    assert selector(
        metrics,
        samples,
        world_size=4,
        status_reason="已分配 GPU [4, 5, 6, 7]，训练运行中",
        explicit_gpu_ids=[6, 2, 99],
    ) == [2, 6]

    # Priority 2: status_reason GPU list overrides heuristics
    assert selector(
        metrics,
        samples,
        world_size=4,
        status_reason="已分配 GPU [4, 5, 6, 7]，训练运行中",
    ) == [4, 5, 6, 7]
    assert selector(
        metrics,
        samples,
        world_size=2,
        status_reason="collision recovery GPU [2, 3] running",
    ) == [2, 3]

    # Priority 3: already filtered telemetry (observed <= world_size)
    filtered_samples = [
        {**s, "gpus": [g for g in s["gpus"] if g["id"] in (4, 5, 6, 7)]}
        for s in samples
    ]
    assert selector([], filtered_samples, world_size=4, status_reason="") == [4, 5, 6, 7]

    # Priority 4: 8-GPU fallback excludes BOTH idle GPUs (2,3) AND foreign-user busy GPUs (0,1)
    assert selector(metrics, samples, world_size=4, status_reason="") == [4, 5, 6, 7]
    # Also works with metrics-only (no resource_samples)
    assert selector(metrics, [], world_size=4, status_reason="") == [4, 5, 6, 7]
    # Also works with resource_samples-only and world_size=None
    assert selector([], samples, world_size=None, status_reason="") == [4, 5, 6, 7]

    # Empty telemetry
    assert selector([], [], world_size=4, status_reason="") == []

    # P1 #3: Heuristic MUST NOT pad with idle or foreign GPUs when fewer than world_size are active
    partial_samples = _make_8gpu_resource_samples(active_ids=(4, 5), foreign_ids=(0, 1, 2, 3))
    assert selector([], partial_samples, world_size=4, status_reason="") == [4, 5]

    # All-idle GPUs (e.g. CPU job on a GPU host) -> MUST return [] even when observed <= world_size
    all_idle = _make_8gpu_resource_samples(active_ids=(), foreign_ids=())
    assert selector([], all_idle, world_size=4, status_reason="") == []
    assert selector([], all_idle, world_size=None, status_reason="") == []
    two_idle = [{**s, "gpus": s["gpus"][:2]} for s in all_idle]
    assert selector([], two_idle, world_size=4, status_reason="") == []

    # Round 2 #3: observed <= world_size with 1 active + 1 idle -> returns ONLY the active card
    mixed_two = [
        {**s, "gpus": [g for g in s["gpus"] if g["id"] in (2, 4)]}
        for s in _make_8gpu_resource_samples(active_ids=(4,), foreign_ids=())
    ]
    assert selector([], mixed_two, world_size=4, status_reason="") == [4]


# ---------------------------------------------------------------------------
# 3. dashboard.py summary & rendering
# ---------------------------------------------------------------------------


def test_dashboard_renders_only_occupied_gpus_and_summary_metrics(tmp_path):
    run_dir = tmp_path / "runs" / "stage2b_demo"
    run_dir.mkdir(parents=True)
    samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_samples=8)
    metrics = _make_8gpu_metrics_rows(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_iters=4, world_size=4)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8")
    (run_dir / "resources.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    dashboard.write_run_status(run_dir, "running", reason="已分配 GPU [4, 5, 6, 7]，训练运行中")

    _, doc, summary = dashboard.write_dashboard(run_dir)

    assert summary["gpu_ids"] == [4, 5, 6, 7]
    assert summary["gpu_util_mean"] is not None and 40.0 <= summary["gpu_util_mean"] <= 95.0
    assert summary["gpu_util_max"] == pytest.approx(88.0)
    assert summary["gpu_mem_used_gb"] is not None and 8.0 <= summary["gpu_mem_used_gb"] <= 9.5
    assert summary["gpu_mem_total_gb"] is not None and 47.0 <= summary["gpu_mem_total_gb"] <= 49.0
    assert summary["gpu_power_w_mean"] is not None and summary["gpu_power_w_mean"] > 100.0
    assert summary["gpu_temp_c_max"] is not None and summary["gpu_temp_c_max"] >= 58.0

    assert 'id="gpu-monitor-section"' in doc
    for gid in (4, 5, 6, 7):
        assert f'data-gpu-id="{gid}"' in doc
    for idle_or_foreign in (0, 1, 2, 3):
        assert f'data-gpu-id="{idle_or_foreign}"' not in doc
    assert "stage2b_demo.gpu.html" in doc
    # No foreign warning pill element since occupied GPUs 4..7 have foreign_pids == 0
    assert 'class="gpu-pill-warn"' not in doc
    assert "外来进程" not in doc

    # Now simulate a foreign process intruding on occupied GPU 5 -> red warning pill MUST appear
    samples_intruded = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(5,), n_samples=4)
    (run_dir / "resources.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples_intruded) + "\n", encoding="utf-8"
    )
    _, doc_warn, _ = dashboard.write_dashboard(run_dir)
    assert 'class="gpu-pill-warn"' in doc_warn
    assert "外来进程 1" in doc_warn


def test_dashboard_backward_compat_without_resources(tmp_path):
    run_dir = tmp_path / "runs" / "legacy_no_gpu"
    run_dir.mkdir(parents=True)
    rec = {
        "iteration": 1,
        "wall_time_s": 1700000000.0,
        "elapsed_s": 10.0,
        "total_decisions": 1024,
        "decisions_per_sec": 102.4,
        "decisions_per_game": 128.0,
        "world_size": 1,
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
    assert summary["gpu_ids"] == []
    assert summary["gpu_util_mean"] is None
    assert summary["gpu_util_max"] is None
    assert summary["gpu_mem_used_gb"] is None
    assert summary["gpu_mem_total_gb"] is None
    assert summary["gpu_power_w_mean"] is None
    assert summary["gpu_temp_c_max"] is None
    assert 'id="gpu-monitor-section"' not in doc


# ---------------------------------------------------------------------------
# 4. scripts/dashboard_receiver.py standalone purity, .gpu.html, live injection, index
# ---------------------------------------------------------------------------


def test_dashboard_receiver_remains_stdlib_only():
    import sys

    src_path = Path(__file__).resolve().parents[1] / "scripts" / "dashboard_receiver.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in allowed, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod in allowed, f"Non-stdlib from-import: {node.module}"


def test_codex_p1_regressions_receiver_and_dashboard(tmp_path):
    """Regression tests for Codex Round 1 P1 findings #4, #5, #6, #7."""
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_p1"
    data_dir.mkdir()

    # P1 #4: Stale inferred `gpu_ids` in <run>.json MUST NOT override newer `status_reason`
    run_move = "moved_run"
    samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(), n_samples=4)
    (data_dir / f"{run_move}.json").write_text(
        json.dumps(
            {
                "run_name": run_move,
                "status": "running",
                "status_reason": "已分配 GPU [4, 5, 6, 7]，训练运行中",
                "world_size": 4,
                "gpu_ids": [0, 1, 2, 3],  # stale inferred guess, NOT allocated_gpu_ids
                "iteration": 10,
                "received_at": 1796472500.0,
            }
        ),
        encoding="utf-8",
    )
    res_dir = data_dir / "files" / run_move / "resources"
    res_dir.mkdir(parents=True)
    (res_dir / "resources.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    gpu_page = receiver.render_gpu_page_html(data_dir, run_move).decode("utf-8")
    for gid in (4, 5, 6, 7):
        assert f'data-gpu-id="{gid}"' in gpu_page
    for old in (0, 1, 2, 3):
        assert f'data-gpu-id="{old}"' not in gpu_page

    # P1 #5: Malformed JSON fields (Infinity id, null/NaN iteration, null elapsed_s) MUST NOT crash rendering
    run_bad = "bad_fields_run"
    bad_dir = tmp_path / "runs" / run_bad
    bad_dir.mkdir(parents=True)
    bad_metric_line = (
        '{"iteration": null, "wall_time_s": 1700000000.0, "elapsed_s": null, "world_size": 4, '
        '"resources": {"gpus": [{"id": Infinity, "util_mean": 50.0}, '
        '{"id": 4, "util_mean": 60.0, "util_max": 90.0, "mem_used_mb_mean": 8000.0, "mem_used_mb_max": 8000.0, '
        '"mem_total_mb_mean": 49140.0, "power_w_mean": 250.0, "power_w_max": 350.0, "temp_c_mean": 50.0, "temp_c_max": 55.0, "foreign_pids_max": 0.0}]}}'
    )
    bad_metric_line2 = (
        '{"iteration": NaN, "wall_time_s": 1700000020.0, "elapsed_s": 20.0, "world_size": 4, '
        '"resources": {"gpus": [{"id": 4, "util_mean": Infinity, "util_max": 90.0, "mem_used_mb_mean": 8000.0}]}}'
    )
    bad_metric_line3 = '{"iteration": 3, "resources": {"gpus": 1}}'
    (bad_dir / "metrics.jsonl").write_text(
        bad_metric_line + "\n" + bad_metric_line2 + "\n" + bad_metric_line3 + "\n", encoding="utf-8"
    )
    doc_bad, summary_bad = dashboard.render_dashboard_html(bad_dir)
    assert summary_bad["gpu_ids"] == [4]
    assert 'data-gpu-id="4"' in doc_bad

    (data_dir / f"{run_bad}.json").write_text(
        json.dumps({"run_name": run_bad, "iteration": None, "elapsed_s": None, "world_size": 4, "received_at": 1796472510.0}),
        encoding="utf-8",
    )
    (data_dir / f"{run_bad}.metrics.jsonl").write_text(
        bad_metric_line + "\n" + bad_metric_line2 + "\n" + bad_metric_line3 + "\n", encoding="utf-8"
    )
    (data_dir / f"{run_bad}.html").write_text(
        '<!doctype html><html><head></head><body><section class="grid"></section></body></html>',
        encoding="utf-8",
    )
    bad_gpu_page = receiver.render_gpu_page_html(data_dir, run_bad).decode("utf-8")
    assert 'data-gpu-id="4"' in bad_gpu_page
    idx_bad = receiver._render_index(data_dir, "").decode("utf-8")
    assert run_bad in idx_bad

    # P1 #6: Tail loader strictly caps read bytes & returns last N valid records
    big_file = tmp_path / "big_resources.jsonl"
    lines = [json.dumps({"t": 1700000000.0 + i, "gpus": [{"id": 4, "util": float(i % 100)}]}) for i in range(200)]
    big_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tail = receiver._load_jsonl_tail(big_file, max_lines=5, max_read_bytes=1024)
    assert len(tail) == 5
    assert [int(x["t"] - 1700000000.0) for x in tail] == [195, 196, 197, 198, 199]

    # P1 #7: Run legitimately named `trial.gpu` is NOT shadowed at `/runs/trial.gpu.html`,
    # its GPU page works at `/runs/trial.gpu/gpu.html`, and when `trial` coexists its GPU link uses `/runs/trial/gpu.html`
    (data_dir / "trial.gpu.html").write_text("<html><body>TRIAL_GPU_DASHBOARD</body></html>", encoding="utf-8")
    (data_dir / "trial.gpu.json").write_text(
        json.dumps({"run_name": "trial.gpu", "status": "running", "received_at": 1796472520.0}),
        encoding="utf-8",
    )
    assert receiver._gpu_page_href("trial", "?key=vk", data_dir=data_dir) == "/runs/trial/gpu.html?key=vk"
    assert receiver._gpu_page_href(run_move, "?key=vk", data_dir=data_dir) == f"/runs/{run_move}.gpu.html?key=vk"
    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up", view_token="vk")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        dash_trial_gpu = direct.open(f"http://127.0.0.1:{port}/runs/trial.gpu.html?key=vk").read().decode("utf-8")
        assert "TRIAL_GPU_DASHBOARD" in dash_trial_gpu

        gpu_trial_gpu = direct.open(f"http://127.0.0.1:{port}/runs/trial.gpu/gpu.html?key=vk").read().decode("utf-8")
        assert "GPU Monitor" in gpu_trial_gpu and "trial.gpu" in gpu_trial_gpu

        gpu_moved_slash = direct.open(f"http://127.0.0.1:{port}/runs/{run_move}/gpu.html?key=vk").read().decode("utf-8")
        assert 'data-gpu-id="4"' in gpu_moved_slash
    finally:
        srv.shutdown()
        srv.server_close()


def test_receiver_gpu_page_live_injection_and_index(tmp_path):
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_data"
    data_dir.mkdir()

    run_legacy = "stage2b_legacy_live"
    samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_samples=10)
    metrics = _make_8gpu_metrics_rows(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_iters=5, world_size=4)

    # Seed legacy run: metadata (no gpu_ids!), metrics.jsonl, resources.jsonl, and legacy HTML (no gpu-monitor-section)
    (data_dir / f"{run_legacy}.json").write_text(
        json.dumps(
            {
                "run_name": run_legacy,
                "status": "running",
                "status_reason": "已分配 GPU [4, 5, 6, 7]，训练运行中",
                "health": "HEALTHY",
                "iteration": 5,
                "world_size": 4,
                "avg_placement": 3.4,
                "best_placement": 3.3,
                "top4_rate": 0.68,
                "decisions_per_game": 288.0,
                "decisions_per_sec": 3250.0,
                "elapsed_s": 100.0,
                "updated_at_cn": "2026-12-05 20:00:00 CST",
                "received_at": 1796472500.0,
            }
        ),
        encoding="utf-8",
    )
    (data_dir / f"{run_legacy}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8"
    )
    res_dir = data_dir / "files" / run_legacy / "resources"
    res_dir.mkdir(parents=True)
    (res_dir / "resources.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8"
    )
    legacy_html = (
        "<!doctype html><html><head><title>Legacy</title><style>body{background:#0f141e;}</style></head>"
        "<body><div class=\"wrap\"><header><h1>Legacy</h1>"
        "<div class=\"meta\">Updated: now | <a href=\"/\">All Runs</a></div></header>"
        "<section class=\"grid\"><div class=\"card\">Old Chart</div></section>"
        "</div></body></html>"
    )
    (data_dir / f"{run_legacy}.html").write_text(legacy_html, encoding="utf-8")

    # Seed a modern run that ALREADY has id="gpu-monitor-section" -> must NOT be double-injected
    run_modern = "stage2b_modern"
    (data_dir / f"{run_modern}.json").write_text(
        json.dumps(
            {
                "run_name": run_modern,
                "status": "running",
                "health": "HEALTHY",
                "iteration": 2,
                "world_size": 4,
                "gpu_ids": [4, 5, 6, 7],
                "gpu_util_mean": 63.5,
                "received_at": 1796472600.0,
            }
        ),
        encoding="utf-8",
    )
    (data_dir / f"{run_modern}.metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8"
    )
    modern_html = (
        "<!doctype html><html><head><title>Modern</title></head>"
        '<body><section id="gpu-monitor-section">existing</section><section class="grid"></section></body></html>'
    )
    (data_dir / f"{run_modern}.html").write_text(modern_html, encoding="utf-8")

    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up-tok", view_token="vk-123")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        # 1. Auth required on .gpu.html
        with pytest.raises(urllib.error.HTTPError) as exc_auth:
            direct.open(f"http://127.0.0.1:{port}/runs/{run_legacy}.gpu.html")
        assert exc_auth.value.code == 401

        # 2. Invalid run name rejected with 400
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            direct.open(f"http://127.0.0.1:{port}/runs/.hidden.gpu.html?key=vk-123")
        assert exc_bad.value.code == 400

        # 3. Missing run returns 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            direct.open(f"http://127.0.0.1:{port}/runs/nonexistent_run.gpu.html?key=vk-123")
        assert exc_404.value.code == 404

        # 4. Valid dedicated GPU page renders ONLY GPUs 4,5,6,7 + 15s refresh + back links with ?key=
        gpu_doc = direct.open(
            f"http://127.0.0.1:{port}/runs/{run_legacy}.gpu.html?key=vk-123"
        ).read().decode("utf-8")
        assert 'content="15"' in gpu_doc
        assert f"/runs/{run_legacy}.html?key=vk-123" in gpu_doc
        assert "/?key=vk-123" in gpu_doc
        for gid in (4, 5, 6, 7):
            assert f'data-gpu-id="{gid}"' in gpu_doc
        for excluded in (0, 1, 2, 3):
            assert f'data-gpu-id="{excluded}"' not in gpu_doc
        assert "<svg" in gpu_doc
        assert "CPU" in gpu_doc and "RSS" in gpu_doc and "Disk" in gpu_doc

        # 5. Live injection into legacy /runs/<run>.html
        injected_doc = direct.open(
            f"http://127.0.0.1:{port}/runs/{run_legacy}.html?key=vk-123"
        ).read().decode("utf-8")
        assert injected_doc.count('id="gpu-monitor-section"') == 1
        assert injected_doc.index('id="gpu-monitor-section"') < injected_doc.index('<section class="grid">')
        assert f"{run_legacy}.gpu.html" in injected_doc
        for gid in (4, 5, 6, 7):
            assert f'data-gpu-id="{gid}"' in injected_doc
        for excluded in (0, 1, 2, 3):
            assert f'data-gpu-id="{excluded}"' not in injected_doc

        # 6. Modern HTML already having gpu-monitor-section must NOT be double-injected
        modern_served = direct.open(
            f"http://127.0.0.1:{port}/runs/{run_modern}.html?key=vk-123"
        ).read().decode("utf-8")
        assert modern_served.count('id="gpu-monitor-section"') == 1

        # 7. Index page shows GPU count + util, GPU link with ?key=, and has NO nested <a> tags
        idx_doc = direct.open(f"http://127.0.0.1:{port}/?key=vk-123").read().decode("utf-8")
        checker = _AnchorNestingChecker()
        checker.feed(idx_doc)
        assert checker.nested_found is False, "Index HTML must not nest <a> inside <a>"
        assert f"/runs/{run_legacy}.gpu.html?key=vk-123" in idx_doc
        assert f"/runs/{run_modern}.gpu.html?key=vk-123" in idx_doc
        assert "4 GPU" in idx_doc or "4x" in idx_doc
        assert "63.5%" in idx_doc or "64%" in idx_doc

        # 8. Legacy run without GPU telemetry is served untouched (no gpu-monitor-section)
        run_cpu = "cpu_only_run"
        (data_dir / f"{run_cpu}.json").write_text(
            json.dumps({"run_name": run_cpu, "status": "completed", "status_reason": "<script>xss</script>"}),
            encoding="utf-8",
        )
        (data_dir / f"{run_cpu}.html").write_text(legacy_html, encoding="utf-8")
        cpu_served = direct.open(f"http://127.0.0.1:{port}/runs/{run_cpu}.html?key=vk-123").read().decode("utf-8")
        assert 'id="gpu-monitor-section"' not in cpu_served
        cpu_gpu_page = direct.open(
            f"http://127.0.0.1:{port}/runs/{run_cpu}.gpu.html?key=vk-123"
        ).read().decode("utf-8")
        assert "&lt;script&gt;xss&lt;/script&gt;" in cpu_gpu_page
        assert "<script>xss</script>" not in cpu_gpu_page
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 5. Transient foreign-process overlap on own GPU, allocated_gpu_ids persistence,
#    and live in-place refresh of under-reported embedded GPU sections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("impl_name", ["dashboard", "receiver"])
def test_select_task_gpu_ids_keeps_own_gpu_with_transient_foreign_process(impl_name):
    receiver = _load_receiver_module()
    selector = dashboard.select_task_gpu_ids if impl_name == "dashboard" else receiver.select_task_gpu_ids

    # Case A: Pre-filtered 4-GPU telemetry where GPU 7 has transient foreign_pids=1 (clean on other samples)
    base_samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(), n_samples=6)
    filtered_samples = []
    for idx, s in enumerate(base_samples):
        gpus = []
        for g in s["gpus"]:
            if g["id"] not in (4, 5, 6, 7):
                continue
            g2 = dict(g)
            if g2["id"] == 7 and idx in (2, 3):
                g2["foreign_pids"] = 1
                g2["mem_used_mb"] = 12693.0
            gpus.append(g2)
        filtered_samples.append({**s, "gpus": gpus})

    assert selector([], filtered_samples, world_size=4, status_reason="iter 45/800 | place=3.52") == [4, 5, 6, 7]

    # Case A2 (Codex P1 #1): Partial host telemetry with observed <= world_size where GPU 0 is purely
    # foreign on every sample MUST NOT be attributed without confirmed allocation; confirmed explicit_gpu_ids
    # DOES keep an own card even if a labmate stayed on it for every sample.
    partial_two = [
        {
            **s,
            "gpus": [
                {**g, "foreign_pids": 1} if g["id"] == 7 else dict(g)
                for g in s["gpus"]
                if g["id"] in (4, 7)
            ],
        }
        for s in filtered_samples
    ]
    assert selector([], partial_two, world_size=4, status_reason="iter 50/800 | place=3.50") == [4]
    assert selector([], partial_two, world_size=4, status_reason="", explicit_gpu_ids=[4, 7]) == [4, 7]

    # Case B: Unfiltered 8-GPU telemetry. Own GPU 7 had foreign_pids=0 on 4 samples and foreign_pids=1 on 2 samples.
    # Pure foreign GPUs 0 & 1 had foreign_pids=1 on every active sample (plus 1 idle sample with foreign_pids=0,
    # and 1 active sample with missing / NaN / negative foreign_pids -> MUST NOT count as has_own_active, Codex P1 #2).
    unfiltered = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_samples=6)
    for idx, s in enumerate(unfiltered):
        for g in s["gpus"]:
            if g["id"] == 7 and idx in (2, 3):
                g["foreign_pids"] = 1
                g["mem_used_mb"] = 12693.0
            if g["id"] == 0 and idx == 0:
                g["foreign_pids"] = 0
                g["mem_used_mb"] = 512.0
                g["util"] = 0.0
            if g["id"] == 0 and idx == 1:
                g.pop("foreign_pids", None)  # missing foreign_pids on active sample -> unknown, NOT 0
            if g["id"] == 1 and idx == 1:
                g["foreign_pids"] = -1  # negative malformed foreign_pids -> NOT 0
            if g["id"] == 1 and idx == 2:
                g["foreign_pids"] = float("nan")

    assert selector([], unfiltered, world_size=4, status_reason="iter 45/800 | place=3.52") == [4, 5, 6, 7]
    assert selector([], unfiltered, world_size=None, status_reason="") == [4, 5, 6, 7]

    # Case C (Codex P2): Metrics-only foreign_pids_max path with transient overlap on GPU 7 and missing/negative on GPU 0/1
    met_rows = _make_8gpu_metrics_rows(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1), n_iters=4, world_size=4)
    for idx, r in enumerate(met_rows):
        for g in r["resources"]["gpus"]:
            if g["id"] == 7 and idx == 2:
                g["foreign_pids_max"] = 1.0
            if g["id"] == 0 and idx == 1:
                g.pop("foreign_pids_max", None)
            if g["id"] == 1 and idx == 1:
                g["foreign_pids_max"] = -2.0
    assert selector(met_rows, [], world_size=4, status_reason="iter 4/800") == [4, 5, 6, 7]

    # Case D (Codex Round 2 #2): Active card whose ONLY foreign_pids values are negative or NaN MUST NOT pass strict_own
    bad_fp_samples = [
        {
            "t": 1796565000.0,
            "gpus": [
                {"id": 4, "util": 80.0, "mem_used_mb": 8500.0, "foreign_pids": 0},
                {"id": 0, "util": 95.0, "mem_used_mb": 20000.0, "foreign_pids": -1},
                {"id": 1, "util": 95.0, "mem_used_mb": 20000.0, "foreign_pids": float("nan")},
            ],
        }
    ]
    assert selector([], bad_fp_samples, world_size=4, status_reason="") == [4]


def test_write_run_status_persists_allocated_gpu_ids_and_clears_on_wait(tmp_path):
    run_dir = tmp_path / "runs" / "stage2c_alloc_persist"
    run_dir.mkdir(parents=True)

    # 1. lab_guard writes initial GPU allocation
    st1 = dashboard.write_run_status(run_dir, "running", reason="已分配 GPU [4, 5, 6, 7]，训练运行中")
    assert st1["allocated_gpu_ids"] == [4, 5, 6, 7]

    # 2. ppo_train later overwrites status_reason with iter progress -> allocated_gpu_ids MUST persist
    st2 = dashboard.write_run_status(run_dir, "running", reason="iter 45/800 | place=3.52")
    assert st2["allocated_gpu_ids"] == [4, 5, 6, 7]

    # 3. build_summary uses persisted allocated_gpu_ids even with unfiltered 8-GPU telemetry & foreign intrusion on GPU 7
    samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1, 7), n_samples=4)
    metrics = _make_8gpu_metrics_rows(active_ids=(4, 5, 6, 7), foreign_ids=(0, 1, 7), n_iters=2, world_size=4)
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in metrics) + "\n", encoding="utf-8")
    (run_dir / "resources.jsonl").write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    _, doc, summary = dashboard.write_dashboard(run_dir)
    assert summary["allocated_gpu_ids"] == [4, 5, 6, 7]
    assert summary["gpu_ids"] == [4, 5, 6, 7]
    for gid in (4, 5, 6, 7):
        assert f'data-gpu-id="{gid}"' in doc
    assert "外来进程 1" in doc

    # 4. waiting_gpu clears allocated_gpu_ids EVEN IF reason mentions GPU IDs (Codex P1 #3)
    st3 = dashboard.write_run_status(run_dir, "waiting_gpu", reason="释放 GPU [4, 5, 6, 7]，等待空卡")
    assert st3["allocated_gpu_ids"] is None
    _, _, summary_wait = dashboard.write_dashboard(run_dir)
    assert summary_wait["allocated_gpu_ids"] is None

    # 4b. Subsequent running update without GPU list MUST NOT resurrect GPUs from prior waiting_gpu reason (Codex Round 2 #3)
    st3b = dashboard.write_run_status(run_dir, "running", reason="iter 1/100 | place=4.00")
    assert st3b["allocated_gpu_ids"] is None

    # 5. Legacy status.json with stale allocated_gpu_ids=[0, 1] and newer reason=[2, 3] prioritizes reason (Codex P1 #4)
    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "status": "running",
                "reason": "已分配 GPU [2, 3]，训练运行中",
                "allocated_gpu_ids": [0, 1],
                "health": "HEALTHY",
            }
        ),
        encoding="utf-8",
    )
    st4 = dashboard.write_run_status(run_dir, "running", reason="iter 5/100 | place=3.60")
    assert st4["allocated_gpu_ids"] == [2, 3]


def test_receiver_refreshes_under_reported_embedded_gpu_section_and_index(tmp_path):
    receiver = _load_receiver_module()
    data_dir = tmp_path / "vps_refresh"
    data_dir.mkdir()

    run_name = "stage2c_live_4gpu"
    # Pre-filtered 4-GPU resources where GPU 7 had brief foreign_pids=1 earlier, now clean
    base_samples = _make_8gpu_resource_samples(active_ids=(4, 5, 6, 7), foreign_ids=(), n_samples=6)
    samples_4 = []
    for idx, s in enumerate(base_samples):
        gpus = [dict(g) for g in s["gpus"] if g["id"] in (4, 5, 6, 7)]
        if idx == 1:
            for g in gpus:
                if g["id"] == 7:
                    g["foreign_pids"] = 1
        samples_4.append({**s, "gpus": gpus})

    res_dir = data_dir / "files" / run_name / "resources"
    res_dir.mkdir(parents=True)
    (res_dir / "resources.jsonl").write_text(
        "\n".join(json.dumps(s) for s in samples_4) + "\n", encoding="utf-8"
    )

    # Simulate an older node01 push that dropped GPU #7 (3 GPUs in summary & embedded HTML, world_size=4)
    (data_dir / f"{run_name}.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "status": "running",
                "status_reason": "iter 45/800 | place=3.52",
                "health": "HEALTHY",
                "iteration": 45,
                "world_size": 4,
                "gpu_ids": [4, 5, 6],
                "gpu_util_mean": 55.0,
                "received_at": 1796565000.0,
            }
        ),
        encoding="utf-8",
    )
    embedded_3gpu_html = (
        "<!doctype html><html><head><style>.gpu-section{padding:10px;}</style></head><body>"
        '<section id="gpu-monitor-section" class="gpu-section">'
        '<div class="gpu-cards">'
        '<div class="gpu-card" data-gpu-id="4">GPU 4</div>'
        '<div class="gpu-card" data-gpu-id="5">GPU 5</div>'
        '<div class="gpu-card" data-gpu-id="6">GPU 6</div>'
        "</div></section>"
        '<section class="grid"></section></body></html>'
    )
    (data_dir / f"{run_name}.html").write_text(embedded_3gpu_html, encoding="utf-8")

    # 1. Live refresh replaces 3-GPU embedded section in-place with all 4 GPUs (no duplication)
    refreshed = receiver._inject_gpu_into_legacy_html(embedded_3gpu_html, data_dir, run_name, "?key=vk")
    assert refreshed.count('id="gpu-monitor-section"') == 1
    assert "4 GPUs: #4, #5, #6, #7" in refreshed
    for gid in (4, 5, 6, 7):
        assert f'data-gpu-id="{gid}"' in refreshed

    # 2. Index upgrades GPU 3x -> GPU 4x via tail probe when len(gpu_ids) < world_size
    idx_html = receiver._render_index(data_dir, "?key=vk").decode("utf-8")
    assert "GPU <b>4x" in idx_html
    assert "GPU <b>3x" not in idx_html

    # 3. Equal-count GPU swap ([4,5,6] -> [4,5,7]) and shrink ([4,5,6] -> [4,5]) with newer status_reason
    # overriding stale allocated_gpu_ids MUST refresh both embedded HTML and index utilization (Codex P1 #4 & #5)
    run_swap = "swap_gpu_run"
    swap_samples = []
    for k in range(4):
        swap_samples.append(
            {
                "t": 1796565100.0 + k * 10.0,
                "gpus": [
                    {"id": 4, "util": 90.0, "mem_used_mb": 8500.0, "mem_total_mb": 49140.0, "power_w": 300.0, "temp_c": 60.0, "foreign_pids": 0},
                    {"id": 5, "util": 90.0, "mem_used_mb": 8500.0, "mem_total_mb": 49140.0, "power_w": 300.0, "temp_c": 60.0, "foreign_pids": 0},
                    {"id": 6, "util": 10.0, "mem_used_mb": 8500.0, "mem_total_mb": 49140.0, "power_w": 100.0, "temp_c": 45.0, "foreign_pids": 0},
                    {"id": 7, "util": 90.0, "mem_used_mb": 8500.0, "mem_total_mb": 49140.0, "power_w": 300.0, "temp_c": 60.0, "foreign_pids": 0},
                ],
            }
        )
    swap_res_dir = data_dir / "files" / run_swap / "resources"
    swap_res_dir.mkdir(parents=True)
    (swap_res_dir / "resources.jsonl").write_text("\n".join(json.dumps(s) for s in swap_samples) + "\n", encoding="utf-8")
    (data_dir / f"{run_swap}.json").write_text(
        json.dumps(
            {
                "run_name": run_swap,
                "status": "running",
                "status_reason": "已分配 GPU [4, 5, 7]，训练运行中",
                "allocated_gpu_ids": [4, 5, 6],  # stale!
                "world_size": 3,
                "gpu_ids": [4, 5, 6],
                "gpu_util_mean": 12.3,  # stale util for old card set
                "received_at": 1796565200.0,
            }
        ),
        encoding="utf-8",
    )
    swapped_html = receiver._inject_gpu_into_legacy_html(embedded_3gpu_html, data_dir, run_swap, "?key=vk")
    assert 'data-gpu-id="7"' in swapped_html
    assert 'data-gpu-id="6"' not in swapped_html
    idx_swap = receiver._render_index(data_dir, "?key=vk").decode("utf-8")
    assert "GPU <b>3x (90.0%)</b>" in idx_swap
    assert "12.3%" not in idx_swap

    # Shrunk allocation ([4,5,6] -> [4,5])
    (data_dir / f"{run_swap}.json").write_text(
        json.dumps(
            {
                "run_name": run_swap,
                "status": "running",
                "status_reason": "已分配 GPU [4, 5]，训练运行中",
                "world_size": 2,
                "gpu_ids": [4, 5, 6],
                "gpu_util_mean": 12.3,
                "received_at": 1796565210.0,
            }
        ),
        encoding="utf-8",
    )
    shrunk_html = receiver._inject_gpu_into_legacy_html(embedded_3gpu_html, data_dir, run_swap, "?key=vk")
    assert 'data-gpu-id="4"' in shrunk_html and 'data-gpu-id="5"' in shrunk_html
    assert 'data-gpu-id="6"' not in shrunk_html

    # 4. POST /upload preserves allocated_gpu_ids across status_reason overwrite & clears on waiting_gpu
    # EVEN IF the waiting_gpu summary carries stale allocated_gpu_ids or GPU IDs in status_reason (Codex P1 #3)
    srv = receiver.create_server("127.0.0.1", 0, data_dir, upload_token="up-tok", view_token="vk")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post_upload(summary_obj: dict) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/upload",
            data=json.dumps({"run_name": "upload_alloc_test", "html": "<html></html>", "summary": summary_obj}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json", "X-Auth-Token": "up-tok"},
            method="POST",
        )
        with direct.open(req) as resp:
            assert resp.status == 200

    try:
        _post_upload({"status": "running", "status_reason": "已分配 GPU [4, 5, 6, 7]，训练运行中", "world_size": 4})
        m1 = json.loads((data_dir / "upload_alloc_test.json").read_text(encoding="utf-8"))
        assert m1["allocated_gpu_ids"] == [4, 5, 6, 7]

        _post_upload({"status": "running", "status_reason": "iter 10/800 | place=3.55", "world_size": 4})
        m2 = json.loads((data_dir / "upload_alloc_test.json").read_text(encoding="utf-8"))
        assert m2["allocated_gpu_ids"] == [4, 5, 6, 7]

        _post_upload(
            {
                "status": "running",
                "status_reason": "collision recovery GPU [0, 1] running",
                "allocated_gpu_ids": [4, 5, 6, 7],
                "world_size": 2,
            }
        )
        m3 = json.loads((data_dir / "upload_alloc_test.json").read_text(encoding="utf-8"))
        assert m3["allocated_gpu_ids"] == [0, 1]

        _post_upload(
            {
                "status": "waiting_gpu",
                "status_reason": "释放 GPU [0, 1]，等待空卡",
                "allocated_gpu_ids": [0, 1],
                "world_size": 2,
            }
        )
        m4 = json.loads((data_dir / "upload_alloc_test.json").read_text(encoding="utf-8"))
        assert m4["allocated_gpu_ids"] is None
    finally:
        srv.shutdown()
        srv.server_close()
