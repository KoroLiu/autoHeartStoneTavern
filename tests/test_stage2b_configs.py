"""Stage 2B Milestone B3 Task 7: validate Run 1, control, ablation YAMLs and node01 runbook."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from autotavern_rl.ppo_train import TrainConfig, _validate_kl_anchor, _validate_opponent_mix

STAGE2B_CONFIGS = (
    "configs/ppo_stage2b_run1_paper18m.yaml",
    "configs/ppo_stage2b_ctrl_4v4_paper18m.yaml",
    "configs/ppo_stage2b_ctrl_no_anchor_paper18m.yaml",
    "configs/ppo_stage2b_ablation_small_base.yaml",
    "configs/ppo_stage2b_ablation_small_lam1.yaml",
    "configs/ppo_stage2b_ablation_small_type_ent.yaml",
)


@pytest.mark.parametrize("rel_path", STAGE2B_CONFIGS)
def test_stage2b_yaml_loads_cleanly_and_locks_fp32_eager(rel_path: str):
    p = Path(rel_path)
    assert p.is_file(), f"Missing config: {rel_path}"
    cfg = TrainConfig.from_yaml(p)
    cfg.check_reserved()
    _validate_kl_anchor(cfg.kl_anchor)
    _validate_opponent_mix(cfg.opponent_mix)

    # B1 empirical decision: lock fp32_eager and avoid hardcoded init paths in YAML.
    assert cfg.precision == "fp32"
    assert cfg.allow_tf32 is False
    assert cfg.compile is False
    assert cfg.init_from is None
    assert cfg.eval_every_iters == 0
    assert cfg.slim_every_iters == 25
    assert cfg.minibatch_size == 8192
    assert cfg.micro_batch_size == 512
    assert cfg.epochs == 1


def test_stage2b_run1_matches_spec_v2_and_4gpu_budget():
    cfg = TrainConfig.from_yaml("configs/ppo_stage2b_run1_paper18m.yaml")
    assert cfg.n_games_per_rank == 32
    assert cfg.threads_per_rank == 16
    assert cfg.total_iterations == 400
    assert cfg.target_decisions_per_iter == 65536
    assert cfg.max_aligned_decisions_per_iter == 65536
    assert cfg.lr == pytest.approx(7.5e-5)
    assert cfg.lr_warmup_iters == 10
    assert cfg.lr_warmup_start == pytest.approx(1.5e-5)
    assert cfg.gae_lambda == pytest.approx(0.995)
    assert cfg.entropy_mode == "joint"
    assert cfg.entropy_coef == pytest.approx(0.002)
    assert cfg.keep_slim == 16

    assert cfg.kl_anchor is not None
    ka = _validate_kl_anchor(cfg.kl_anchor)
    assert ka["coef"] == pytest.approx(0.03)
    assert ka["hold_iters"] == 25
    assert ka["end_iters"] == 100
    assert ka["ref_ckpt"] is None

    assert cfg.opponent_mix is not None
    mix = _validate_opponent_mix(cfg.opponent_mix)
    assert (mix["learners"], mix["snapshots"], mix["bots"], mix["library"]) == (2, 4, 2, 0)
    assert mix["register_every_iters"] == 50
    assert mix["max_active"] == 12
    assert mix["window_tables"] == 256
    assert mix["prior_tables"] == pytest.approx(16.0)
    assert mix["prior_win_rate"] == pytest.approx(0.5)
    assert mix["pfsp_weight"] == pytest.approx(0.60)
    assert mix["uniform_weight"] == pytest.approx(0.25)
    assert mix["latest_weight"] == pytest.approx(0.15)
    assert mix["max_copies_per_table"] == 2


def test_stage2b_18m_controls_are_single_variable_diffs_from_run1():
    run1 = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_run1_paper18m.yaml"))
    ctrl_4v4 = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_ctrl_4v4_paper18m.yaml"))
    ctrl_no_anchor = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_ctrl_no_anchor_paper18m.yaml"))

    diff_4v4 = {k for k in run1 if run1[k] != ctrl_4v4[k]}
    assert diff_4v4 == {"total_iterations", "opponent_mix"}
    assert ctrl_4v4["total_iterations"] == 100
    assert ctrl_4v4["opponent_mix"] is None
    assert ctrl_4v4["mode"] == "mixed"

    diff_no_anchor = {k for k in run1 if run1[k] != ctrl_no_anchor[k]}
    assert diff_no_anchor == {"total_iterations", "kl_anchor"}
    assert ctrl_no_anchor["total_iterations"] == 100
    assert ctrl_no_anchor["kl_anchor"] is None


def test_stage2b_small_ablations_are_single_variable_diffs():
    base = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_ablation_small_base.yaml"))
    lam1 = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_ablation_small_lam1.yaml"))
    type_ent = asdict(TrainConfig.from_yaml("configs/ppo_stage2b_ablation_small_type_ent.yaml"))

    assert base["total_iterations"] == 200
    assert base["target_decisions_per_iter"] == 32768
    assert base["max_aligned_decisions_per_iter"] == 32768
    assert base["lr"] == pytest.approx(3.0e-4)
    assert base["lr_warmup_iters"] == 0
    assert base["gae_lambda"] == pytest.approx(0.995)
    assert base["entropy_mode"] == "joint"
    assert base["opponent_mix"] is None
    assert base["kl_anchor"] is None

    assert {k for k in base if base[k] != lam1[k]} == {"gae_lambda"}
    assert lam1["gae_lambda"] == pytest.approx(1.0)

    assert {k for k in base if base[k] != type_ent[k]} == {"entropy_mode"}
    assert type_ent["entropy_mode"] == "type_only"


def test_stage2b_runbook_covers_required_sections_and_templates():
    p = Path("docs/runbooks/stage2b-node01.md")
    assert p.is_file(), "Missing docs/runbooks/stage2b-node01.md"
    txt = p.read_text(encoding="utf-8")
    for needle in (
        "$AUTOTAVERN_ROOT",
        "ppo_stage2b_run1_paper18m.yaml",
        "--init-from",
        "scripts/audit_library.py",
        "scripts/run_stage_tmux.sh",
        "scripts/run_side_worker.sh",
        "fp32",
        "AUDIT_RC",
        "--nproc_per_node=4",
        "keep_slim",
    ):
        assert needle in txt, f"Runbook missing expected reference: {needle}"
    # 18M controls must run on 4 GPUs (matching Run 1's 4 GPUs x n_games_per_rank=32 = 128 tables/wave).
    assert "run_side_worker.sh ctrl_4v4 4" in txt
    assert "run_side_worker.sh ctrl_no_anchor 4" in txt
    assert "ppo_stage2b_run1_paper18m_800.yaml" in txt


def test_stage2b_run1_800_resume_config_keeps_learner_fp32_and_enables_fast_snapshots():
    base = TrainConfig.from_yaml("configs/ppo_stage2b_run1_paper18m.yaml")
    ext = TrainConfig.from_yaml("configs/ppo_stage2b_run1_paper18m_800.yaml")
    ext.check_reserved()
    _validate_kl_anchor(ext.kl_anchor)
    mix = _validate_opponent_mix(ext.opponent_mix)

    # Learner precision & PPO hyperparameters stay strictly identical to Run 1
    assert ext.precision == "fp32"
    assert ext.allow_tf32 is False
    assert ext.compile is False
    assert ext.total_iterations == 800
    assert ext.lr == pytest.approx(base.lr)
    assert ext.minibatch_size == base.minibatch_size
    assert ext.max_aligned_decisions_per_iter == base.max_aligned_decisions_per_iter
    assert mix["wave_max_snapshots"] == 2
    assert mix["snapshot_precision"] == "bf16"
    assert (mix["learners"], mix["snapshots"], mix["bots"], mix["library"]) == (2, 4, 2, 0)
