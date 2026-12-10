"""Unit and end-to-end 37.2 smoke tests for `scripts/probe_phase2c_dynamics.py`."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl.action_filter import A_FREEZE, A_MOVE_START, N_BOARD
from autotavern_rl.env_runner import taverngym_supports_37_2
from autotavern_rl.model import EntityTransformerPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_action_loop_tracker_exact_accounting():
    mod = _load_script("probe_phase2c_dynamics", "scripts/probe_phase2c_dynamics.py")
    tr = mod.ActionLoopTracker(n_slots=2)

    # Turn 1 slot 0: Freeze -> Buy(8) -> Refresh(1) [wiped, not immediate] -> Freeze -> Refresh [immediate+wiped] -> EndTurn
    for a in (A_FREEZE, 8, mod.A_REFRESH, A_FREEZE, mod.A_REFRESH, mod.A_END_TURN):
        tr.record(0, 100, a)
    # Turn 2 slot 0: Move(0, 2) -> Move(2, 0) [undo #1] -> Move(1, 2) -> Move(1, 2) [adj undo #2] -> Buy(8) -> Move(1, 2) [NOT undo] -> Freeze -> EndTurn [kept]
    m02 = A_MOVE_START + 0 * N_BOARD + 2
    m20 = A_MOVE_START + 2 * N_BOARD + 0
    m12 = A_MOVE_START + 1 * N_BOARD + 2
    for a in (m02, m20, m12, m12, 8, m12, A_FREEZE, mod.A_END_TURN):
        tr.record(0, 200, a)
    tr.finish_all()

    s = tr.summary(n_games=1)
    assert s["total_accepted_actions"] == 14
    assert s["completed_turns"] == 2
    assert s["freeze_total"] == 3
    assert s["freeze_wiped_by_refresh"] == 2
    assert s["freeze_immediate_refresh"] == 1
    assert s["freeze_kept_to_endturn"] == 1
    assert s["freeze_per_turn_hist"] == {"0": 0, "1": 1, "2": 1, "3+": 0}
    assert s["move_total"] == 5
    assert s["immediate_move_undo"] == 2
    assert s["zero_value_churn_count"] == 4
    assert s["zero_value_churn_frac"] == pytest.approx(4 / 14, abs=1e-5)


def test_stratify_candidates_and_seed_guards():
    mod = _load_script("probe_phase2c_dynamics", "scripts/probe_phase2c_dynamics.py")
    cands = [{"turn": 6, "id": i} for i in range(10)] + [{"turn": 8, "id": 100 + i} for i in range(2)] + [
        {"turn": 10, "id": 200 + i} for i in range(10)
    ]
    sel = mod.stratify_candidates_by_turn(cands, max_states=10, turns=(6, 7, 8, 9, 10), seed=42)
    assert len(sel) == 10
    counts = {t: sum(1 for x in sel if x["turn"] == t) for t in (6, 7, 8, 9, 10)}
    assert counts[8] == 2  # all 2 from scarce turn 8 selected
    assert counts[6] == 4 and counts[10] == 4  # balanced across abundant turns

    # Seed overlap guard must reject frozen exam ranges & source seeds
    with pytest.raises(ValueError, match="reserved frozen exam"):
        mod._validate_probe_seeds(mod.SEEDSET_ACCEPT, 8)
    with pytest.raises(ValueError, match="library source_seed"):
        mod._validate_probe_seeds(5_600_000, 8, forbidden_source_seeds={5_600_003})


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="requires taverngym 37.2 preset")
def test_probe_phase2c_dynamics_end_to_end_smoke(
    tmp_path: Path, tiny_model_cfg, tiny_adapter, static_meta_table
):
    mod = _load_script("probe_phase2c_dynamics", "scripts/probe_phase2c_dynamics.py")
    build_s3 = _load_script("build_stage3_library", "scripts/build_stage3_library.py")

    lib_dir = tmp_path / "lib"
    build_s3.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_610_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_620_000,
        verify_pool_size=16,
        threads=2,
    )
    exam_lib = lib_dir / "s3_exam_37_2.jsonl.gz"
    curves_p = lib_dir / "curves_37_2_bot_relative.json"

    text = np.zeros((static_meta_table.shape[0], tiny_model_cfg.text_emb_dim), dtype=np.float32)
    model = EntityTransformerPolicy(tiny_model_cfg, tiny_adapter.dims, static_meta_table, text)
    ckpt_p = tmp_path / "tiny_slim.pt"
    torch.save({"model": model.state_dict(), "model_cfg": asdict(tiny_model_cfg), "meta": {}}, ckpt_p)

    # Guard: refusing to overwrite input checkpoint
    with pytest.raises(ValueError, match="Refusing to overwrite input"):
        mod.main(
            [
                "--ckpt", f"Tiny={ckpt_p}",
                "--exam-library", str(exam_lib),
                "--curves", str(curves_p),
                "--out", str(ckpt_p),
            ]
        )

    out_path = tmp_path / "probe_out.json"
    rc = mod.main(
        [
            "--ckpt", f"Tiny={ckpt_p}",
            "--exam-library", str(exam_lib),
            "--curves", str(curves_p),
            "--suites", "steep_curve_A,T4_dev",
            "--n-base-games", "4",
            "--n-states", "4",
            "--k-rollouts", "2",
            "--seed-base", "5600000",
            "--chunk", "4",
            "--threads", "2",
            "--device", "cpu",
            "--out", str(out_path),
            "--push-run", "none",
        ]
    )
    assert rc == 0
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(rep["suites"].keys()) == {"steep_curve_A", "T4_dev"}
    for sname in ("steep_curve_A", "T4_dev"):
        ck = rep["suites"][sname]["checkpoints"]["Tiny"]
        assert ck["base_audit"]["n_games"] == 4
        al = ck["base_audit"]["action_loops"]
        assert al["total_accepted_actions"] > 0
        assert "freeze_wiped_by_refresh" in al and "immediate_move_undo" in al
        cf = ck["counterfactual_upgrade"]
        assert cf["k_rollouts"] == 2
        if cf["n_states"] > 0:
            assert cf["overall"]["delta_fp_reward"]["n"] == cf["n_states"]
            assert set(cf["by_p_upgrade"].keys()) == {"p_lt_1e4", "p_1e4_to_1e2", "p_ge_1e2"}
