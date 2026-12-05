"""TDD tests for Stage 2A Task 15 iteration profiler (`scripts/profile_iter.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "profile_iter.py"

EXPECTED_SEGMENTS = frozenset(
    {
        "env_step",
        "obs_encode",
        "inference",
        "rollout_other",
        "backward",
        "optimizer",
        "ddp_sync",
        "update_other",
    }
)


def _load_profile_module():
    spec = importlib.util.spec_from_file_location("profile_iter", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None, f"Missing script: {SCRIPT_PATH}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tiny_cfgs(tmp_path: Path, **train_overrides) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_cfg = {
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 4,
        "d_ff": 64,
        "dropout": 0.0,
        "text_emb_dim": 16,
        "use_text_emb": False,
        "factored": True,
        "move_cap": 6,
        "no_refreeze": True,
        "cancel_cap": 2,
    }
    train_cfg = {
        "seed": 40000,
        "mode": "bots",
        "n_games_per_rank": 2,
        "threads_per_rank": 1,
        "target_decisions_per_iter": 64,
        "total_iterations": 2,
        "minibatch_size": 32,
        "micro_batch_size": 16,
        "epochs": 1,
        "precision": "fp32",
        "allow_tf32": False,
        "compile": False,
        "diag_sample_frac": 0.0,
        "timing_breakdown": True,
    }
    train_cfg.update(train_overrides)
    m_path = tmp_path / "model_tiny.yaml"
    t_path = tmp_path / "train_tiny.yaml"
    m_path.write_text(yaml.safe_dump(model_cfg), encoding="utf-8")
    t_path.write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    return m_path, t_path


def test_profile_iter_cpu_tiny_produces_summary_and_trace(tmp_path: Path) -> None:
    mod = _load_profile_module()
    m_path, t_path = _write_tiny_cfgs(tmp_path)
    out_dir = tmp_path / "prof_out"

    rc = mod.main(
        [
            "--model-cfg",
            str(m_path),
            "--train-cfg",
            str(t_path),
            "--iters",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary_path = out_dir / "profile_summary.json"
    trace_path = out_dir / "trace.json"
    assert summary_path.is_file()
    assert trace_path.is_file()

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert isinstance(trace, dict) and isinstance(trace.get("traceEvents"), list)
    assert len(trace["traceEvents"]) > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert summary["device"] == "cpu"
    assert summary["world_size"] == 1
    assert summary["iters"] == 1
    assert summary["steady_state_iters"] == [1]
    assert summary["total_s"] > 0.0
    assert summary["decisions_per_sec"] > 0.0
    assert summary["rollout_frac"] + summary["update_frac"] == pytest.approx(1.0, abs=1e-6)

    segs = summary["segments"]
    assert set(segs) == EXPECTED_SEGMENTS
    for name, entry in segs.items():
        assert entry["total_s"] >= 0.0, name
        assert entry["mean_s"] >= 0.0, name
        assert 0.0 <= entry["frac"] <= 1.0, name
    assert sum(entry["frac"] for entry in segs.values()) == pytest.approx(1.0, abs=1e-6)
    assert segs["ddp_sync"]["total_s"] == 0.0

    bn = summary["bottleneck"]
    assert bn["top_segment"] in EXPECTED_SEGMENTS
    assert bn["top_frac"] == pytest.approx(max(v["frac"] for v in segs.values()), abs=1e-9)
    assert bn["phase"] in ("rollout", "update")
    assert 0.0 <= bn["cpu_env_frac"] <= 1.0
    assert 0.0 <= bn["gpu_compute_frac"] <= 1.0
    assert isinstance(bn["summary"], str) and len(bn["summary"]) > 0

    assert len(summary["per_iter"]) == 1
    it0 = summary["per_iter"][0]
    assert it0["iteration"] == 1
    assert set(it0["segments_s"]) == EXPECTED_SEGMENTS
    assert set(it0["segments_frac"]) == EXPECTED_SEGMENTS
    assert sum(it0["segments_frac"].values()) == pytest.approx(1.0, abs=1e-6)

    tp = summary["torch_profiler"]
    assert tp["trace_file"] == "trace.json"
    assert "CPU" in tp["activities"]
    assert isinstance(tp["top_cpu_ops"], list) and len(tp["top_cpu_ops"]) >= 1
    assert {"name", "count", "self_cpu_ms", "cpu_ms"} <= set(tp["top_cpu_ops"][0])

    man = summary["manifest"]
    assert man["kind"] == "profile"
    assert man["sim_version"].startswith("37.0.2")
    assert man["text_emb"]["effective"] == "zero"
    assert socket.gethostname() not in json.dumps(man)


def test_profile_iter_multi_iter_excludes_iter1_warmup_in_steady_state(tmp_path: Path) -> None:
    mod = _load_profile_module()
    m_path, t_path = _write_tiny_cfgs(tmp_path)
    out_dir = tmp_path / "prof_multi"

    rc = mod.main(
        [
            "--model-cfg",
            str(m_path),
            "--train-cfg",
            str(t_path),
            "--iters",
            "2",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "profile_summary.json").read_text(encoding="utf-8"))
    assert summary["iters"] == 2
    assert summary["steady_state_iters"] == [2]
    assert len(summary["per_iter"]) == 2
    assert summary["total_s"] == pytest.approx(summary["per_iter"][1]["iter_s"], rel=1e-5)
    assert summary["all_iters_total_s"] == pytest.approx(
        sum(x["iter_s"] for x in summary["per_iter"]), rel=1e-5
    )
    assert set(summary["all_iters_segments"]) == EXPECTED_SEGMENTS
    assert sum(v["frac"] for v in summary["all_iters_segments"].values()) == pytest.approx(1.0, abs=1e-6)


def test_profile_iter_rejects_bad_iters_and_reserved_stage2b_fields(tmp_path: Path) -> None:
    mod = _load_profile_module()
    m_path, t_path = _write_tiny_cfgs(tmp_path)

    with pytest.raises(SystemExit):
        mod.main(
            [
                "--model-cfg",
                str(m_path),
                "--train-cfg",
                str(t_path),
                "--iters",
                "0",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "bad_iters"),
            ]
        )

    _, t_reserved = _write_tiny_cfgs(tmp_path / "res", kl_anchor={"coef": 0.1})
    with pytest.raises(NotImplementedError):
        mod.main(
            [
                "--model-cfg",
                str(m_path),
                "--train-cfg",
                str(t_reserved),
                "--iters",
                "1",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "reserved_out"),
            ]
        )


def test_profile_iter_cli_subprocess(tmp_path: Path) -> None:
    m_path, t_path = _write_tiny_cfgs(tmp_path)
    out_dir = tmp_path / "sub_out"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model-cfg",
            str(m_path),
            "--train-cfg",
            str(t_path),
            "--iters",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert (out_dir / "profile_summary.json").is_file()
    assert (out_dir / "trace.json").is_file()
