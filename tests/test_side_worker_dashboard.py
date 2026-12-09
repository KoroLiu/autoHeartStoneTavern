"""TDD tests for side-worker queue telemetry (lab_guard -> dashboard -> dashboard_receiver)."""

from __future__ import annotations

import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from autotavern_rl import dashboard, lab_guard


def _load_receiver_module():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver_worker_test",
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


def _start_receiver(tmp_path: Path, *, upload_token: str = "up-secret", view_token: str = "view-secret"):
    mod = _load_receiver_module()
    srv = mod.create_server("127.0.0.1", 0, tmp_path, upload_token, view_token)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return mod, srv, f"http://127.0.0.1:{port}", upload_token, view_token


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json; charset=utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5.0) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def test_summarize_side_worker_cmd_sanitizes_paths_and_extracts_metadata():
    eval_argv = [
        "/home/secretuser/envs/bin/python",
        "-m",
        "autotavern_rl.eval_suite",
        "--watch",
        "/home/secretuser/runs/stage2b_run1_paper18m/checkpoints",
        "--every-slim",
        "--step-stride",
        "50",
        "--shard-total",
        "4",
        "--shard-index",
        "2",
        "--push-run",
        "stage2b_run1_paper18m",
    ]
    meta = lab_guard.summarize_side_worker_cmd(eval_argv)
    assert meta["kind"] == "eval"
    assert meta["target_run"] == "stage2b_run1_paper18m"
    assert "stride 50" in meta["detail"]
    assert "shard 3/4" in meta["detail"]
    assert "secretuser" not in json.dumps(meta)
    assert "/home/" not in json.dumps(meta)

    train_argv = [
        "/home/secretuser/envs/bin/python",
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=4",
        "-m",
        "autotavern_rl.ppo_train",
        "--model-cfg",
        "/home/secretuser/repo/configs/model_paper.yaml",
        "--train-cfg",
        "/home/secretuser/repo/configs/ppo_stage2b_ctrl_4v4_paper18m.yaml",
        "--run-dir",
        "/home/secretuser/runs/stage2b_ctrl_4v4_paper18m",
    ]
    tmeta = lab_guard.summarize_side_worker_cmd(train_argv)
    assert tmeta["kind"] == "train"
    assert tmeta["target_run"] == "stage2b_ctrl_4v4_paper18m"
    assert "ppo_stage2b_ctrl_4v4_paper18m.yaml" in tmeta["detail"]
    assert "secretuser" not in json.dumps(tmeta)

    # Path traversal in --push-run or --run-dir must be rejected
    bad_meta = lab_guard.summarize_side_worker_cmd(
        ["python", "-m", "autotavern_rl.eval_suite", "--push-run", "../etc/passwd"]
    )
    assert bad_meta["target_run"] is None
    assert "passwd" not in json.dumps(bad_meta)


def test_receiver_upload_worker_auth_validation_and_api(tmp_path: Path):
    _, srv, base, up_tok, view_tok = _start_receiver(tmp_path)
    try:
        # Missing auth -> 401
        code, _ = _http_json(
            f"{base}/upload_worker",
            method="POST",
            payload={"worker_name": "eval_s0", "state": "waiting_gpu", "n_gpus": 1},
        )
        assert code == 401

        # Invalid worker_name / state / n_gpus -> 400
        for bad_payload in (
            {"worker_name": "../escape", "state": "waiting_gpu", "n_gpus": 1},
            {"worker_name": ".hidden", "state": "waiting_gpu", "n_gpus": 1},
            {"worker_name": "eval_s0", "state": "bogus_state", "n_gpus": 1},
            {"worker_name": "eval_s0", "state": "running", "n_gpus": 0},
            {"worker_name": "eval_s0", "state": "running", "n_gpus": 1, "gpus": [-1]},
        ):
            code, _ = _http_json(
                f"{base}/upload_worker",
                method="POST",
                payload=bad_payload,
                headers={"X-Auth-Token": up_tok},
            )
            assert code == 400, f"Expected 400 for {bad_payload}"

        # Valid uploads across states
        for payload in (
            {
                "worker_name": "eval_run1_s2",
                "state": "running",
                "n_gpus": 1,
                "gpus": [5],
                "kind": "eval",
                "target_run": "stage2b_run1_paper18m",
                "detail": "R1/R2/R3 评估 · stride 50 · shard 3/4",
                "launch": 1,
            },
            {
                "worker_name": "ctrl_4v4",
                "state": "waiting_gpu",
                "n_gpus": 4,
                "gpus": [],
                "kind": "train",
                "target_run": "stage2b_ctrl_4v4_paper18m",
                "detail": "训练任务 · ppo_stage2b_ctrl_4v4_paper18m.yaml",
            },
            {
                "worker_name": "eval_run1_s0",
                "state": "completed",
                "n_gpus": 1,
                "gpus": [7],
                "kind": "eval",
                "target_run": "stage2b_run1_paper18m",
                "detail": "R1/R2/R3 评估 · stride 50 · shard 1/4",
                "rc": 0,
            },
        ):
            code, body = _http_json(
                f"{base}/upload_worker",
                method="POST",
                payload=payload,
                headers={"X-Auth-Token": up_tok},
            )
            assert code == 200
            assert json.loads(body)["ok"] is True

        # /api/workers requires view key
        code, _ = _http_json(f"{base}/api/workers")
        assert code == 401

        code, body = _http_json(f"{base}/api/workers?key={view_tok}")
        assert code == 200
        workers = json.loads(body)["workers"]
        names = [w["worker_name"] for w in workers]
        # Active running first, then waiting_gpu, then completed
        assert names == ["eval_run1_s2", "ctrl_4v4", "eval_run1_s0"]
        assert workers[0]["gpus"] == [5]
        assert workers[0]["stale"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_receiver_index_renders_worker_queue_and_inprogress_evals_without_nested_anchors(tmp_path: Path):
    _, srv, base, up_tok, view_tok = _start_receiver(tmp_path)
    try:
        # 1. Seed a completed training run with one running eval summary (even before any worker POST)
        run_name = "stage2b_run1_paper18m"
        (tmp_path / f"{run_name}.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
        (tmp_path / f"{run_name}.json").write_text(
            json.dumps(
                {
                    "run_name": run_name,
                    "status": "completed",
                    "health": "HEALTHY",
                    "iteration": 800,
                    "avg_placement": 3.41,
                    "top4_rate": 0.688,
                    "decisions_per_game": 326.0,
                    "decisions_per_sec": 2484.0,
                    "elapsed_s": 25800.0,
                    "updated_at_cn": "2026-12-06 15:14:47 CST",
                    "received_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        evals_dir = tmp_path / "files" / run_name / "evals"
        evals_dir.mkdir(parents=True, exist_ok=True)
        (evals_dir / "run1_step00000600__summary.json").write_text(
            json.dumps(
                {
                    "name": "run1_step00000600",
                    "status": "running",
                    "pending": ["r1_T2_sample", "r1_T3_sample", "r3"],
                    "completed": ["r1_T0_sample"],
                    "results": {},
                }
            ),
            encoding="utf-8",
        )

        # Homepage should immediately show in-progress eval indicator even before any /upload_worker POST
        code, body = _http_json(f"{base}/?key={view_tok}")
        assert code == 200
        page = body.decode("utf-8")
        assert "step 600" in page
        assert "3" in page
        assert "正在评估" in page

        # 2. Now upload live side workers (including one stale running worker and an XSS attempt in detail)
        _http_json(
            f"{base}/upload_worker",
            method="POST",
            payload={
                "worker_name": "eval_run1_s3",
                "state": "running",
                "n_gpus": 1,
                "gpus": [6],
                "kind": "eval",
                "target_run": run_name,
                "detail": "<script>alert(1)</script> stride 50",
            },
            headers={"X-Auth-Token": up_tok},
        )
        _http_json(
            f"{base}/upload_worker",
            method="POST",
            payload={
                "worker_name": "ctrl_4v4",
                "state": "waiting_gpu",
                "n_gpus": 4,
                "gpus": [],
                "kind": "train",
                "target_run": "stage2b_ctrl_4v4_paper18m",
                "detail": "等待 4 张空闲卡",
            },
            headers={"X-Auth-Token": up_tok},
        )
        # Write a stale worker directly on disk (>600s old)
        stale_file = tmp_path / "workers" / "stale_job.json"
        stale_file.write_text(
            json.dumps(
                {
                    "worker_name": "stale_job",
                    "state": "running",
                    "n_gpus": 1,
                    "gpus": [3],
                    "kind": "task",
                    "detail": "old job",
                    "received_at": time.time() - 900.0,
                    "updated_at_cn": "2026-12-06 14:00:00 CST",
                }
            ),
            encoding="utf-8",
        )

        code, body = _http_json(f"{base}/?key={view_tok}")
        assert code == 200
        page = body.decode("utf-8")
        assert "Node01 副任务队列" in page
        assert "eval_run1_s3" in page
        assert "ctrl_4v4" in page
        assert "WAITING GPU" in page
        assert "STALE" in page
        assert "<script>alert(1)</script>" not in page
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page

        # Verify every .sw-link and .sw-ev-chip href preserves ?key=<view_tok>
        class _LinkCollector(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.links: list[tuple[str, str]] = []

            def handle_starttag(self, tag: str, attrs) -> None:
                if tag.lower() == "a":
                    attr_map = dict(attrs)
                    cls = attr_map.get("class", "")
                    if "sw-link" in cls or "sw-ev-chip" in cls:
                        self.links.append((cls, attr_map.get("href", "")))

        lc = _LinkCollector()
        lc.feed(page)
        assert len(lc.links) >= 2
        for cls, href in lc.links:
            assert f"key={view_tok}" in href, f"Missing view key on {cls}: {href}"

        checker = _AnchorNestingChecker()
        checker.feed(page)
        assert not checker.nested_found
    finally:
        srv.shutdown()
        srv.server_close()


def test_codex_r1_regressions_pruning_surrogates_stale_eval_and_nonblocking_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod, srv, base, up_tok, view_tok = _start_receiver(tmp_path)
    try:
        # P1 #5: lone Unicode surrogate in detail/reason must be rejected with HTTP 400
        bad_raw = b'{"worker_name":"surr_test","state":"running","n_gpus":1,"detail":"bad \\ud800 text"}'
        req = urllib.request.Request(
            f"{base}/upload_worker",
            data=bad_raw,
            headers={"Content-Type": "application/json", "X-Auth-Token": up_tok},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises(urllib.error.HTTPError) as ei:
            opener.open(req, timeout=5.0)
        assert ei.value.code == 400

        # P0 #1: worker directory is strictly bounded by _MAX_WORKER_FILES (prunes terminal/oldest first)
        monkeypatch.setattr(mod, "_MAX_WORKER_FILES", 5)
        for i in range(8):
            st = "completed" if i < 6 else "running"
            code, _ = _http_json(
                f"{base}/upload_worker",
                method="POST",
                payload={"worker_name": f"w_{i:02d}", "state": st, "n_gpus": 1},
                headers={"X-Auth-Token": up_tok},
            )
            assert code == 200
        files_on_disk = list((tmp_path / "workers").glob("*.json"))
        assert len(files_on_disk) <= 5
        code, body = _http_json(f"{base}/api/workers?key={view_tok}")
        names = {w["worker_name"] for w in json.loads(body)["workers"]}
        assert "w_06" in names and "w_07" in names  # active running workers survive pruning

        # P1 #4: stale abandoned running eval (> _EVAL_RUNNING_STALE_S) shows 评估待确认 instead of active 正在评估
        run_name = "stale_eval_run"
        (tmp_path / f"{run_name}.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
        (tmp_path / f"{run_name}.json").write_text(
            json.dumps({"run_name": run_name, "status": "completed", "health": "HEALTHY", "received_at": time.time()}),
            encoding="utf-8",
        )
        ev_dir = tmp_path / "files" / run_name / "evals"
        ev_dir.mkdir(parents=True, exist_ok=True)
        summ_file = ev_dir / "eval_step00000100__summary.json"
        summ_file.write_text(
            json.dumps({"name": "eval_step00000100", "status": "running", "pending": ["r3"], "completed": [], "results": {}}),
            encoding="utf-8",
        )
        old_ts = time.time() - 7200.0
        import os

        os.utime(summ_file, (old_ts, old_ts))
        code, body = _http_json(f"{base}/?key={view_tok}")
        assert code == 200
        page = body.decode("utf-8")
        assert "评估待确认" in page
        assert "已超时待确认" in page
    finally:
        srv.shutdown()
        srv.server_close()

    # P1 #2: malformed AUTOTAVERN_DASHBOARD_PUSH_URL must never crash push or run_side_worker
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", "not-a-valid-url-without-scheme")
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", "tok")
    assert (
        dashboard.push_side_worker_status_if_configured(worker_name="bad_url_job", state="waiting_gpu", n_gpus=1)
        is False
    )

    # P2 #9: non-ASCII Unicode superscript digit must not crash summarize_side_worker_cmd
    meta = lab_guard.summarize_side_worker_cmd(
        ["python", "-m", "autotavern_rl.eval_suite", "--step-stride", "\u00b2", "--shard-total", "\u00b2", "--shard-index", "0"]
    )
    assert meta["kind"] == "eval"

    # P1 #3: slow telemetry uploader must NOT delay collision detection / yield
    block_ev = threading.Event()

    def _slow_push(**_kw):
        block_ev.wait(timeout=3.0)
        return True

    monkeypatch.setattr(lab_guard, "push_side_worker_status_if_configured", _slow_push)

    class _YieldProc:
        pid = 515151

        def __init__(self, *, exit_immediately: bool = False):
            self.signaled = False
            self.exit_immediately = exit_immediately
            self.returncode = 0 if exit_immediately else -15

        def poll(self):
            if self.exit_immediately:
                return 0
            return self.returncode if self.signaled else None

    polls = iter(
        [
            [lab_guard.GpuStatus(index=7, used_mib=0, pids=set())],  # launch 1 idle
            [lab_guard.GpuStatus(index=7, used_mib=2048, pids={515151, 999999})],  # foreign collision!
            [lab_guard.GpuStatus(index=7, used_mib=0, pids=set())],  # launch 2 idle
        ]
    )
    yield_times: list[float] = []
    launch_count = {"n": 0}
    t0 = time.monotonic()

    def _popen(_c, _e):
        launch_count["n"] += 1
        return _YieldProc(exit_immediately=(launch_count["n"] >= 2))

    def _sig(p, _sig_no):
        p.signaled = True
        yield_times.append(time.monotonic() - t0)

    try:
        rc = lab_guard.run_side_worker(
            ["python", "-m", "autotavern_rl.eval_suite"],
            n_gpus=1,
            guard_cfg={"idle_poll_s": 0.01, "idle_confirm_polls": 1, "max_gpus_total": 4},
            query_fn=lambda: next(polls),
            sleep_fn=lambda _s: None,
            popen_fn=_popen,
            signal_fn=_sig,
            owned_pids_fn=lambda _p: {515151},
            group_alive_fn=lambda p: not (p.signaled or p.exit_immediately),
            is_own_pid=lambda _pid: False,
            worker_name="yield_fast_test",
            push_status=True,
            heartbeat_s=0.01,
        )
    finally:
        block_ev.set()
    assert rc == 0
    assert yield_times and yield_times[0] < 0.5, f"Collision yield was delayed by telemetry: {yield_times}"


def test_push_side_worker_status_and_run_side_worker_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, srv, base, up_tok, view_tok = _start_receiver(tmp_path)
    try:
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"{base}/upload")
        monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", up_tok)

        ok = dashboard.push_side_worker_status_if_configured(
            worker_name="eval_run1_s1",
            state="waiting_gpu",
            n_gpus=1,
            gpus=[],
            kind="eval",
            target_run="stage2b_run1_paper18m",
            detail="R1/R2/R3 评估 · stride 50 · shard 2/4",
        )
        assert ok is True

        # Now test run_side_worker with heartbeat/state push end-to-end
        class _DummyProc:
            pid = 424242
            returncode = 0

            def __init__(self):
                self._polls = 0

            def poll(self):
                self._polls += 1
                return None if self._polls < 2 else 0

        gpus = [lab_guard.GpuStatus(index=7, used_mib=0, pids=set())]
        rc = lab_guard.run_side_worker(
            ["python", "-m", "autotavern_rl.eval_suite", "--push-run", "stage2b_run1_paper18m", "--step-stride", "50"],
            n_gpus=1,
            guard_cfg={"idle_poll_s": 0.01, "idle_confirm_polls": 1, "max_gpus_total": 4},
            query_fn=lambda: gpus,
            sleep_fn=lambda _s: None,
            popen_fn=lambda _cmd, _env: _DummyProc(),
            owned_pids_fn=lambda _p: {424242},
            group_alive_fn=lambda _p: False,
            is_own_pid=lambda _pid: False,
            claims=lab_guard.GpuClaims(tmp_path / "claims"),
            worker_name="eval_run1_e2e",
            push_status=True,
        )
        assert rc == 0

        code, body = _http_json(f"{base}/api/workers?key={view_tok}")
        assert code == 200
        by_name = {w["worker_name"]: w for w in json.loads(body)["workers"]}
        assert "eval_run1_e2e" in by_name
        assert by_name["eval_run1_e2e"]["state"] == "completed"
        assert by_name["eval_run1_e2e"]["kind"] == "eval"
        assert by_name["eval_run1_e2e"]["target_run"] == "stage2b_run1_paper18m"
        assert by_name["eval_run1_e2e"]["rc"] == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_planb_side_worker_badges_and_plain_summaries(tmp_path: Path):
    """Verify Plan B side-worker auto-summaries in lab_guard.py and human-friendly badges in dashboard_receiver.py."""
    # 1. lab_guard.summarize_side_worker_cmd distinguishes Plan B quick curve, final full, and R2 backfill
    quick_meta = lab_guard.summarize_side_worker_cmd(
        [
            "/home/secretuser/envs/autoHeartStoneTavern372/bin/python",
            "-m",
            "autotavern_rl.eval_suite",
            "--watch",
            "/home/secretuser/runs/s3_m3b_main_paper18m/checkpoints",
            "--every-slim",
            "--step-stride",
            "200",
            "--shard-total",
            "4",
            "--shard-index",
            "1",
            "--env-preset",
            "37.2",
            "--r1-tiers",
            "T0,T2,T3,T4",
            "--decoding",
            "sample",
            "--r2",
            "network",
            "--push-run",
            "s3_m3b_main_paper18m",
        ]
    )
    assert "37.2 过程快考" in quick_meta["detail"]
    assert "shard 2/4" in quick_meta["detail"]
    assert "Plan B 过程快考" in quick_meta["summary"]
    assert "R2 288题" in quick_meta["summary"]
    assert "secretuser" not in json.dumps(quick_meta)

    final_meta = lab_guard.summarize_side_worker_cmd(
        [
            "/home/secretuser/envs/autoHeartStoneTavern372/bin/python",
            "-m",
            "autotavern_rl.eval_suite",
            "--ckpt",
            "/home/secretuser/runs/s3_m3b_main_paper18m/checkpoints/slim_step_00001300.pt",
            "--name",
            "s3_m3b_main_paper18m_step00001300",
            "--env-preset",
            "37.2",
            "--r1-tiers",
            "T0,T1,T2,T3,T4,T5",
            "--decoding",
            "sample,greedy",
            "--r2",
            "network",
            "--push-run",
            "s3_m3b_main_paper18m",
        ]
    )
    assert "37.2 终局全量" in final_meta["detail"]
    assert "step 1300" in final_meta["detail"]
    assert "Plan B 终局全量外考（step 1300）" in final_meta["summary"]
    assert "secretuser" not in json.dumps(final_meta)

    backfill_meta = lab_guard.summarize_side_worker_cmd(
        [
            "python",
            "-m",
            "autotavern_rl.eval_suite",
            "--watch",
            "/home/secretuser/runs/s3_m3b_main_paper18m/checkpoints",
            "--every-slim",
            "--step-stride",
            "200",
            "--r1-tiers",
            "T0,T2,T3,T4",
            "--decoding",
            "sample",
            "--r2",
            "network",
            "--allow-add-subtasks",
            "--push-run",
            "s3_m3b_main_paper18m",
        ]
    )
    assert "R2 补考" in backfill_meta["detail"]
    assert "跳过已完 R1" in backfill_meta["summary"]

    # 2. dashboard_receiver upgrades historical generic workers (`s3_m3b_curve_0`, `s3_m3b_final`, `s3_m3b_r2_backfill`)
    mod = _load_receiver_module()
    workers = [
        {
            "worker_name": "s3_m3b_curve_0",
            "state": "completed",
            "n_gpus": 1,
            "gpus": [4],
            "kind": "eval",
            "target_run": "s3_m3b_main_paper18m",
            "detail": "R1/R2/R3 评估 · stride 200 · shard 1/4",
            "summary": "给 s3_m3b_main_paper18m 做离线三把尺子外考（第 1/4 路并行分片）：每隔 200 轮考一次，考完自动回传 R1/R2/R3 成绩单。",
            "updated_at_cn": "2026-12-09 12:30:00 CST",
        },
        {
            "worker_name": "s3_m3b_final",
            "state": "completed",
            "n_gpus": 1,
            "gpus": [7],
            "kind": "eval",
            "target_run": "s3_m3b_main_paper18m",
            "detail": "R1/R2/R3 评估",
            "summary": "给 s3_m3b_main_paper18m 做离线三把尺子外考：考完自动回传 R1/R2/R3 成绩单。",
            "updated_at_cn": "2026-12-09 12:45:00 CST",
        },
        {
            "worker_name": "s3_m3b_r2_backfill",
            "state": "running",
            "n_gpus": 1,
            "gpus": [6],
            "kind": "eval",
            "target_run": "s3_m3b_main_paper18m",
            "detail": "R2 补考 · stride 200",
            "updated_at_cn": "2026-12-09 13:00:00 CST",
        },
    ]
    sec = mod._render_side_workers_section(tmp_path, workers, [], "")
    assert "过程快考 · 分片 1/4" in sec
    assert "Plan B 过程快考（第 1/4 路并行分片）" in sec
    assert "终局全量" in sec
    assert "Plan B 终局全量外考" in sec
    assert "R2 补考" in sec
    assert "补跑 288 题 TavernBench" in sec
