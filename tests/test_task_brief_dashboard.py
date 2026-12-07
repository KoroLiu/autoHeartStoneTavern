"""Tests for human-friendly plain-Chinese task guide cards across dashboard and VPS receiver."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from autotavern_rl import dashboard, lab_guard
from autotavern_rl.ppo_train import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_receiver():
    spec = importlib.util.spec_from_file_location(
        "dashboard_receiver_task_brief_test",
        REPO_ROOT / "scripts" / "dashboard_receiver.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AnchorNestingChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.nested = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() == "a":
            if self.depth > 0:
                self.nested = True
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a":
            self.depth = max(0, self.depth - 1)


def _start_receiver(tmp_path: Path):
    mod = _load_receiver()
    srv = mod.create_server("127.0.0.1", 0, tmp_path, "up-tok", "view-tok")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return mod, srv, f"http://127.0.0.1:{port}", "up-tok", "view-tok"


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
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


@pytest.mark.parametrize(
    ("run_name", "expected_tag_substr", "expected_watch_substr"),
    [
        ("stage2c_run1_paper18m", "Stage 2C", "T3.25"),
        ("stage2b_run1_paper18m", "Stage 2B", "L-600"),
        ("stage2b_ctrl_4v4_paper18m", "无 PFSP", "第 100 轮"),
        ("stage2b_ctrl_no_anchor_paper18m", "无 KL 锚点", "25%"),
        ("stage2b_abl_small_base_s42", "基准组", "EV"),
        ("stage2b_abl_small_lam1_s42", "GAE", "λ=1.0"),
        ("stage2b_abl_small_type_ent_s42", "仅动作类型熵", "0.12"),
        ("stage2b_b2_smoke", "冒烟验证", "0 告警"),
        ("paper18m_stage1", "Stage 1", "TavernBench"),
        ("small_factored_v1", "分解动作头", "Dec / Game"),
        ("rung1_small_v2", "扁平动作头 v2", "Move"),
        ("rung1_small_v1", "无上限扁平头", "15,000"),
        ("stage2d_exp1_paper18m", "Stage 2D", "R1"),
        ("stage3_ladder_paper18m", "Stage 3", "R1"),
    ],
)
def test_auto_recognition_covers_legacy_and_future_runs(
    run_name: str, expected_tag_substr: str, expected_watch_substr: str
):
    rcv = _load_receiver()
    b_dash = dashboard.infer_task_brief(run_name)
    b_rcv = rcv._infer_task_brief(run_name)
    for brief in (b_dash, b_rcv):
        assert brief["source"] == "auto"
        assert expected_tag_substr in brief["tag"]
        assert expected_watch_substr in brief["watch"]
        assert len(brief["what"]) >= 12
        assert len(brief["why"]) >= 12


def test_stage2c_yaml_loads_explicit_task_brief_and_renders_top_card(tmp_path: Path):
    cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage2c_run1_paper18m.yaml")
    assert isinstance(cfg.task_brief, dict)
    assert "Stage 2C" in cfg.task_brief["tag"]

    run_dir = tmp_path / "stage2c_new_run"
    run_dir.mkdir(parents=True)
    dashboard.write_run_task_brief(run_dir, cfg.task_brief)
    doc, summary = dashboard.render_dashboard_html(run_dir)
    assert summary["task_brief"]["source"] == "explicit"
    assert 'id="task-brief-section"' in doc
    assert "新任务自带中文摘要" in doc
    assert doc.index('id="task-brief-section"') < doc.index('class="kpis"')


def test_receiver_index_train_eval_gpu_and_explicit_brief_roundtrip(tmp_path: Path):
    _, srv, base, up_tok, view_tok = _start_receiver(tmp_path)
    try:
        # 1. Legacy run uploaded without task_brief and with pre-rendered HTML lacking #task-brief-section
        legacy_html = (
            "<!doctype html><html><head><title>Old</title></head>"
            '<body><div class="wrap"><header><h1>stage2c_run1_paper18m</h1>'
            '<div class="meta">Updated</div></header><section class="kpis"></section></div></body></html>'
        )
        code, _ = _http_req(
            f"{base}/upload",
            method="POST",
            payload={
                "run_name": "stage2c_run1_paper18m",
                "html": legacy_html,
                "summary": {"status": "completed", "iteration": 800, "avg_placement": 4.1, "library_rung": 3.25},
            },
            headers={"X-Auth-Token": up_tok},
        )
        assert code == 200

        # 2. New run with explicit brief containing XSS attempt + unknown field (allowlist must strip & escape)
        new_run_dir = tmp_path / "new_exp_dir" / "stage2d_custom"
        new_run_dir.mkdir(parents=True)
        dashboard.write_run_task_brief(
            new_run_dir,
            {
                "tag": "自定义实验 <script>alert(1)</script>",
                "what": "测试新型中后期升本奖励机制",
                "why": "解决 T3.25 瓶颈与后期 Move 膨胀",
                "watch": "重点看 T3 名次与 Move 占比",
                "evil_extra": "should_be_dropped",
            },
        )
        doc_new, summary_new = dashboard.render_dashboard_html(new_run_dir)
        code, _ = _http_req(
            f"{base}/upload",
            method="POST",
            payload={"run_name": "stage2d_custom", "html": doc_new, "summary": summary_new},
            headers={"X-Auth-Token": up_tok},
        )
        assert code == 200

        # Verify subsequent upload with auto-rendered HTML AND auto summary preserves explicit brief on BOTH index and detail page
        auto_doc = (
            "<!doctype html><html><head><title>Auto</title></head>"
            '<body><div class="wrap"><header><h1>stage2d_custom</h1></header>'
            '<section id="task-brief-section" class="tb-panel" data-source="auto">自动旧文案</section>'
            '<section class="kpis"></section></div></body></html>'
        )
        code, _ = _http_req(
            f"{base}/upload",
            method="POST",
            payload={
                "run_name": "stage2d_custom",
                "html": auto_doc,
                "summary": {"status": "running", "iteration": 5, "task_brief": {"what": "auto", "source": "auto"}},
            },
            headers={"X-Auth-Token": up_tok},
        )
        assert code == 200
        saved_meta = json.loads((tmp_path / "stage2d_custom.json").read_text(encoding="utf-8"))
        assert saved_meta["task_brief"]["what"] == "测试新型中后期升本奖励机制"
        assert "evil_extra" not in saved_meta["task_brief"]

        # 3. Upload legacy side worker (no summary) and new side worker (with explicit summary)
        code, _ = _http_req(
            f"{base}/upload_worker",
            method="POST",
            payload={
                "worker_name": "eval_stage2c_s0",
                "state": "running",
                "n_gpus": 1,
                "gpus": [6],
                "kind": "eval",
                "target_run": "stage2c_run1_paper18m",
                "detail": "R1/R2/R3 评估 · stride 50 · shard 1/4",
            },
            headers={"X-Auth-Token": up_tok},
        )
        assert code == 200
        code, _ = _http_req(
            f"{base}/upload_worker",
            method="POST",
            payload={
                "worker_name": "custom_worker",
                "state": "waiting_gpu",
                "n_gpus": 1,
                "gpus": [],
                "kind": "task",
                "detail": "自定义诊断",
                "summary": "正在分析 <b>Stage 2C</b> 后期走位习惯",
            },
            headers={"X-Auth-Token": up_tok},
        )
        assert code == 200

        # Check homepage HTML
        code, idx_bytes = _http_req(f"{base}/?key={view_tok}")
        assert code == 200
        idx_html = idx_bytes.decode("utf-8")
        assert idx_html.count('class="tb-compact"') == 2
        assert "主线训练 · Stage 2C" in idx_html
        assert "测试新型中后期升本奖励机制" in idx_html
        assert "<script>alert(1)</script>" not in idx_html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in idx_html
        assert "正在给 stage2c_run1_paper18m 跑离线三把尺子外考（第 1/4 路并行分片）" in idx_html
        assert "正在分析 &lt;b&gt;Stage 2C&lt;/b&gt; 后期走位习惯" in idx_html
        checker = _AnchorNestingChecker()
        checker.feed(idx_html)
        assert not checker.nested

        # Check legacy run detail page gets top-of-page task brief injected once
        code, leg_bytes = _http_req(f"{base}/runs/stage2c_run1_paper18m.html?key={view_tok}")
        assert code == 200
        leg_html = leg_bytes.decode("utf-8")
        assert leg_html.count('id="task-brief-section"') == 1
        assert leg_html.index('id="task-brief-section"') < leg_html.index('<section class="kpis">')

        # Check new run detail page is NOT duplicated and refreshed in-place to preserved explicit brief
        code, new_bytes = _http_req(f"{base}/runs/stage2d_custom.html?key={view_tok}")
        assert code == 200
        new_html = new_bytes.decode("utf-8")
        assert new_html.count('id="task-brief-section"') == 1
        assert "测试新型中后期升本奖励机制" in new_html
        assert "自动旧文案" not in new_html

        # Check eval detail page and GPU detail page both have top task brief cards
        code, ev_bytes = _http_req(f"{base}/runs/stage2c_run1_paper18m/evals.html?key={view_tok}")
        assert code == 200
        ev_html = ev_bytes.decode("utf-8")
        assert ev_html.count('id="task-brief-section"') == 1
        assert "评估页任务说明卡" in ev_html
        assert ev_html.index('id="task-brief-section"') < ev_html.index('id="eval-progress-section"')

        code, gpu_bytes = _http_req(f"{base}/runs/stage2c_run1_paper18m/gpu.html?key={view_tok}")
        assert code == 200
        gpu_html = gpu_bytes.decode("utf-8")
        assert gpu_html.count('id="task-brief-section"') == 1
        assert "显卡监控说明卡" in gpu_html
        assert gpu_html.index('id="task-brief-section"') < gpu_html.index('id="gpu-monitor-section"')
    finally:
        srv.shutdown()


def test_lab_guard_side_worker_summary_sanitizes_paths():
    meta = lab_guard.summarize_side_worker_cmd(
        [
            "/home/privateuser/bin/python",
            "scripts/build_stage2c_library.py",
            "--out",
            "/home/privateuser/data/r2c",
        ]
    )
    assert "Stage 2C" in meta["summary"]
    assert "privateuser" not in json.dumps(meta)
    assert "/home/" not in json.dumps(meta)

    custom = lab_guard.summarize_side_worker_cmd(
        ["python", "-m", "autotavern_rl.eval_suite", "--push-run", "stage2c_run1_paper18m"],
        summary="  给 Stage 2C 跑全量三把尺子外考  ",
    )
    assert custom["summary"] == "给 Stage 2C 跑全量三把尺子外考"

    # Explicit summary containing POSIX (arbitrary mount), home-tilde, or Windows paths must be redacted,
    # while keeping normal slash notations like R1/R2/R3 and 2/2/1/3 intact.
    leaky = lab_guard.summarize_side_worker_cmd(
        ["python", "-m", "autotavern_rl.eval_suite", "--push-run", "stage2c_run1_paper18m"],
        summary=r"R1/R2/R3 与 2/2/1/3 排查 /data/alice/runs/model.pt、/home/secretuser/runs/s2c、~/priv/a.log 和 C:\Users\secretuser\logs\out.txt",
    )
    assert "alice" not in leaky["summary"]
    assert "secretuser" not in leaky["summary"]
    assert "/data/" not in leaky["summary"]
    assert "/home/" not in leaky["summary"]
    assert "~/priv" not in leaky["summary"]
    assert "C:\\Users" not in leaky["summary"]
    assert "R1/R2/R3" in leaky["summary"]
    assert "2/2/1/3" in leaky["summary"]
    assert "[path]" in leaky["summary"]


def test_receiver_injection_handles_single_quoted_id_and_body_with_attrs(tmp_path: Path):
    rcv = _load_receiver()
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "stage2c_run1_paper18m.json").write_text(
        json.dumps({"run_name": "stage2c_run1_paper18m", "status": "running", "iteration": 10}),
        encoding="utf-8",
    )
    sq_html = (
        "<!doctype html><html><head></head><body class='dark'>"
        "<section id='task-brief-section'>旧单引号卡片</section><main>ok</main></body></html>"
    )
    out_sq = rcv._inject_task_brief_into_run_html(sq_html, data_dir, "stage2c_run1_paper18m")
    assert out_sq.count("task-brief-section") == 1
    assert "旧单引号卡片" not in out_sq
    assert "Stage 2C" in out_sq

    body_attr_html = '<!doctype html><html><head></head><body class="dark"><main>ok</main></body></html>'
    out_ba = rcv._inject_task_brief_into_run_html(body_attr_html, data_dir, "stage2c_run1_paper18m")
    assert out_ba.startswith("<!doctype html>")
    assert out_ba.index('<body class="dark">') < out_ba.index('id="task-brief-section"')
