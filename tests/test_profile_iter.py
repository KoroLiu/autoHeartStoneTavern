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
    assert 0.0 <= bn["rollout_env_prep_frac"] <= 1.0
    assert 0.0 <= bn["model_and_update_frac"] <= 1.0
    assert "gpu_compute_frac" not in bn
    assert isinstance(bn["summary"], str) and len(bn["summary"]) > 0
    assert summary["timing_scope"] == "rank_mean"
    assert summary["raw_collected_decisions"] >= summary["aligned_samples"] > 0
    assert summary["collected_decisions_per_sec"] >= summary["aligned_samples_per_sec"] > 0
    assert set(summary["per_rank"]) == {"0"}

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

    import taverngym

    man = summary["manifest"]
    assert man["kind"] == "profile"
    assert man["sim_version"] == taverngym.game_version()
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

    _, t_reserved = _write_tiny_cfgs(
        tmp_path / "res",
        opponent_mix={"learners": 2, "snapshots": 2, "bots": 1, "library": 3},
    )
    with pytest.raises(NotImplementedError, match="Stage 2C"):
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


def test_profile_iter_multi_rank_aggregation_preserves_per_rank_and_averages() -> None:
    mod = _load_profile_module()
    # Rank 0 finished rollout fast (2s) and waited in ddp_sync (3s); rank 1 had slow env_step (5s).
    r0 = [
        {
            "iteration": 1,
            "iter_s": 10.0,
            "rollout_s": 4.0,
            "update_s": 6.0,
            "collected_decisions": 120,
            "aligned_samples_per_rank": 100,
            "completed_games": 4.0,
            "segments_s": {
                "env_step": 2.0,
                "obs_encode": 1.0,
                "inference": 0.5,
                "rollout_other": 0.5,
                "backward": 1.5,
                "optimizer": 0.5,
                "ddp_sync": 3.0,
                "update_other": 1.0,
            },
            "segments_frac": {},
        }
    ]
    r1 = [
        {
            "iteration": 1,
            "iter_s": 10.0,
            "rollout_s": 7.0,
            "update_s": 3.0,
            "collected_decisions": 140,
            "aligned_samples_per_rank": 100,
            "completed_games": 4.0,
            "segments_s": {
                "env_step": 5.0,
                "obs_encode": 1.0,
                "inference": 0.5,
                "rollout_other": 0.5,
                "backward": 1.5,
                "optimizer": 0.5,
                "ddp_sync": 0.0,
                "update_other": 1.0,
            },
            "segments_frac": {},
        }
    ]
    agg = mod._aggregate_across_ranks([r0, r1])
    assert set(agg["per_rank"]) == {"0", "1"}
    # Rank-mean env_step = (2 + 5) / 2 = 3.5s; rank-mean ddp_sync = (3 + 0) / 2 = 1.5s
    assert agg["segments"]["env_step"]["mean_s"] == pytest.approx(3.5)
    assert agg["segments"]["ddp_sync"]["mean_s"] == pytest.approx(1.5)
    assert agg["per_rank"]["0"]["segments"]["ddp_sync"]["mean_s"] == pytest.approx(3.0)
    assert agg["per_rank"]["1"]["segments"]["env_step"]["mean_s"] == pytest.approx(5.0)
    assert agg["raw_collected_decisions"] == 260
    assert agg["aligned_samples"] == 200
    assert agg["collected_decisions_per_sec"] == pytest.approx(26.0)
    assert agg["aligned_samples_per_sec"] == pytest.approx(20.0)


def test_profile_iter_push_run_fails_nonzero_when_upload_unconfigured_or_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_profile_module()
    m_path, t_path = _write_tiny_cfgs(tmp_path)

    # Case 1: unconfigured VPS endpoint -> keeps local files, returns 1
    monkeypatch.setattr(mod.artifact_sync, "is_configured", lambda: False)
    out1 = tmp_path / "push_unconf"
    rc1 = mod.main(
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
            str(out1),
            "--push-run",
            "stage2a_profile",
        ]
    )
    assert rc1 == 1
    assert (out1 / "profile_summary.json").is_file()
    assert (out1 / "trace.json").is_file()

    # Case 2: configured, upload returns False -> keeps local files, returns 1
    monkeypatch.setattr(mod.artifact_sync, "is_configured", lambda: True)
    monkeypatch.setattr(mod.artifact_sync, "upload_file", lambda *a, **kw: False)
    out2 = tmp_path / "push_fail"
    rc2 = mod.main(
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
            str(out2),
            "--push-run",
            "stage2a_profile",
        ]
    )
    assert rc2 == 1
    assert (out2 / "profile_summary.json").is_file()

    # Case 3: configured, upload returns True -> returns 0
    monkeypatch.setattr(mod.artifact_sync, "upload_file", lambda *a, **kw: True)
    out3 = tmp_path / "push_ok"
    rc3 = mod.main(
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
            str(out3),
            "--push-run",
            "stage2a_profile",
        ]
    )
    assert rc3 == 0

