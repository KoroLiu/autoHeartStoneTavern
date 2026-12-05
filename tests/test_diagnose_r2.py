"""TDD tests for Stage 2B Task 1 zero-training R2 dual-readout & E3/N1/N2 diagnostic script."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "diagnose_r2.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("diagnose_r2", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_diagnose_r2_compares_scalar_and_placement_readouts(
    tmp_path: Path, bench_root: Path, tiny_model, tiny_model_cfg
) -> None:
    mod = _load_mod()
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, ckpt)
    out_dir = tmp_path / "r2_diag"

    rc = mod.main(
        [
            "--ckpts",
            f"tiny={ckpt}",
            "--bench-root",
            str(bench_root),
            "--max-per-scenario",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    report_path = out_dir / "r2_dual_readout.json"
    assert report_path.is_file()

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert "tiny" in rep["models"]
    m = rep["models"]["tiny"]
    assert set(m["scalar"]["groups"]) >= {"policy_map", "value_rank", "engine_combat"}
    assert set(m["placement"]["groups"]) >= {"policy_map", "value_rank", "engine_combat"}
    assert "value_rank_delta_placement_minus_scalar" in m
    assert isinstance(m["e3_items"], list) and len(m["e3_items"]) == 1
    assert {"id", "n_candidates", "n_legal", "n_applied", "n_ties", "scores", "correct", "fallback"} <= set(
        m["e3_items"][0]["scalar"]
    )
    pm = m["policy_map_multi_action"]
    assert {"n_tasks", "n_with_duplicate_answers", "argmax_correct", "probsum_correct", "n_disagree"} <= set(pm)
    assert pm["n_tasks"] == 4
    assert pm["n_with_duplicate_answers"] == 0
    assert pm["n_all_illegal"] == 0
    assert pm["argmax_correct"] == m["scalar"]["groups"]["policy_map"]["correct"]
    assert pm["probsum_correct"] == m["scalar"]["groups"]["policy_map"]["correct"]


def test_diagnose_r2_push_run_fails_nonzero_when_unconfigured(
    tmp_path: Path, bench_root: Path, tiny_model, tiny_model_cfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_mod()
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model": tiny_model.state_dict(), "model_cfg": asdict(tiny_model_cfg)}, ckpt)
    out_dir = tmp_path / "r2_diag_push"
    monkeypatch.setattr(mod.artifact_sync, "is_configured", lambda: False)

    rc = mod.main(
        [
            "--ckpts",
            f"tiny={ckpt}",
            "--bench-root",
            str(bench_root),
            "--max-per-scenario",
            "1",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
            "--push-run",
            "stage2b_diag",
        ]
    )
    assert rc == 1
    assert (out_dir / "r2_dual_readout.json").is_file()
