"""TDD tests for Stage 2B Task 5: Masked-245 forward KL anchor with type/target decomposition."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl.checkpoint import CheckpointManager
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.ppo_train import TrainConfig, _kl_anchor_coef, ppo_update_step, run_training
from autotavern_rl.stats import SEEDSET_SMOKE


def test_masked_kl_matches_exact_type_plus_target_decomposition():
    torch.manual_seed(123)
    bsz = 16
    mask = torch.zeros((bsz, 245), dtype=torch.bool)
    # Mix of multi-group legal masks, sparse groups, and single-legal-action edge cases
    for i in range(bsz):
        if i == 0:
            mask[i, 0] = True  # single legal action
        elif i == 1:
            mask[i, 0] = True
            mask[i, 8:12] = True
        else:
            mask[i, 0] = True
            mask[i, 1] = True
            mask[i, 8:14] = True
            mask[i, 16:20] = True
            mask[i, 46:55] = True
            mask[i, 196:205] = True

    ref_raw = torch.randn(bsz, 245)
    cur_raw = torch.randn(bsz, 245, requires_grad=True)
    ref_type = torch.randn(bsz, 14) * 2.0
    cur_type = torch.randn(bsz, 14) * 2.0

    ref_logits = EntityTransformerPolicy._factor_logits(ref_raw, ref_type, mask)
    cur_logits = EntityTransformerPolicy._factor_logits(cur_raw, cur_type, mask)

    kl_total, kl_type, kl_target = EntityTransformerPolicy.masked_kl_divergence(ref_logits, cur_logits, mask)
    assert kl_total.shape == (bsz,) and kl_total.dtype == torch.float32
    assert kl_type.shape == (bsz,) and kl_target.shape == (bsz,)
    assert torch.all(kl_total >= 0.0)
    assert torch.all(kl_type >= 0.0)
    assert torch.all(kl_target >= 0.0)
    assert torch.allclose(kl_total, kl_type + kl_target, atol=1e-5, rtol=1e-5)

    # Identical distributions -> exact zero KL
    kl_zero, kl_z_type, kl_z_tgt = EntityTransformerPolicy.masked_kl_divergence(ref_logits, ref_logits, mask)
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero), atol=1e-6)
    assert torch.allclose(kl_z_type, torch.zeros_like(kl_z_type), atol=1e-6)
    assert torch.allclose(kl_z_tgt, torch.zeros_like(kl_z_tgt), atol=1e-6)

    # Review Focus 1: invariance to arbitrary constant shifts on unnormalized type_logits
    ref_shifted = EntityTransformerPolicy._factor_logits(ref_raw, ref_type + 17.3, mask)
    cur_shifted = EntityTransformerPolicy._factor_logits(cur_raw.detach(), cur_type - 42.1, mask)
    kl_s_tot, kl_s_type, kl_s_tgt = EntityTransformerPolicy.masked_kl_divergence(ref_shifted, cur_shifted, mask)
    assert torch.allclose(kl_s_tot, kl_total.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_s_type, kl_type.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_s_tgt, kl_target.detach(), atol=1e-5, rtol=1e-5)

    # Backward must be strictly finite everywhere (zero -inf - (-inf) NaNs)
    kl_total.mean().backward()
    assert cur_raw.grad is not None and torch.isfinite(cur_raw.grad).all()
    assert torch.all(cur_raw.grad[~mask] == 0.0)


def test_kl_anchor_schedule_hold_and_linear_decay():
    cfg_dict = {"coef": 0.03, "hold_iters": 25, "end_iters": 100}
    assert _kl_anchor_coef(1, cfg_dict) == pytest.approx(0.03, rel=1e-7)
    assert _kl_anchor_coef(25, cfg_dict) == pytest.approx(0.03, rel=1e-7)
    assert _kl_anchor_coef(55, cfg_dict) == pytest.approx(0.03 * (45.0 / 75.0), rel=1e-7)
    assert _kl_anchor_coef(62, cfg_dict) == pytest.approx(0.03 * (38.0 / 75.0), rel=1e-7)
    assert _kl_anchor_coef(100, cfg_dict) == pytest.approx(0.0, abs=1e-9)
    assert _kl_anchor_coef(150, cfg_dict) == pytest.approx(0.0, abs=1e-9)
    assert _kl_anchor_coef(1, None) == pytest.approx(0.0, abs=1e-9)


def test_kl_anchor_pulls_policy_toward_ref_and_logs_metrics(tiny_model, tiny_adapter):
    device = torch.device("cpu")
    runner = EnvRunner(n_games=4, seed=SEEDSET_SMOKE, threads=1)
    batch = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=256,
        device=device,
    )
    assert batch is not None

    # Create a distinctly perturbed reference model
    ref_model = copy.deepcopy(tiny_model).eval()
    with torch.no_grad():
        for p in ref_model.parameters():
            p.add_(0.25 * torch.randn_like(p))

    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        minibatch_size=128,
        micro_batch_size=64,
        epochs=1,
        lr=1e-3,
    )

    # Compare updated weights with beta=0.03 vs beta=0.0 from identical starting copy
    m_with = copy.deepcopy(tiny_model)
    m_without = copy.deepcopy(tiny_model)
    opt_with = torch.optim.AdamW(m_with.parameters(), lr=cfg.lr)
    opt_without = torch.optim.AdamW(m_without.parameters(), lr=cfg.lr)

    # Spy on ref_model forward calls when beta == 0.0 -> must NOT be called
    ref_calls = {"n": 0}
    orig_ref_fwd = ref_model.forward

    def _counting_fwd(*args, **kwargs):
        ref_calls["n"] += 1
        return orig_ref_fwd(*args, **kwargs)

    ref_model.forward = _counting_fwd  # type: ignore[method-assign]

    upd_off = ppo_update_step(
        m_without, opt_without, batch, tiny_adapter, cfg, device,
        iteration=1, ref_model=ref_model, kl_anchor_beta=0.0,
    )
    assert ref_calls["n"] == 0, "ref_model must not be called when kl_anchor_beta == 0.0"
    assert upd_off["kl_anchor_beta"] == pytest.approx(0.0)
    assert upd_off["kl_anchor_total"] == pytest.approx(0.0)

    upd_on = ppo_update_step(
        m_with, opt_with, batch, tiny_adapter, cfg, device,
        iteration=1, ref_model=ref_model, kl_anchor_beta=0.03,
    )
    assert ref_calls["n"] > 0
    assert upd_on["kl_anchor_beta"] == pytest.approx(0.03)
    assert upd_on["kl_anchor_total"] > 0.0
    assert upd_on["kl_anchor_type"] >= 0.0
    assert upd_on["kl_anchor_target"] >= 0.0
    assert upd_on["kl_anchor_type"] + upd_on["kl_anchor_target"] == pytest.approx(
        upd_on["kl_anchor_total"], abs=1e-4, rel=1e-4
    )
    assert upd_on["first_mb_ratio_max_err"] < 1e-4

    # Anchor gradient must produce measurably different updated policy weights
    param_diff = sum(
        float((p1.detach() - p2.detach()).abs().sum().item())
        for p1, p2 in zip(m_with.parameters(), m_without.parameters())
    )
    assert param_diff > 1e-5


def test_kl_anchor_zero_update_parity_on_init_from_same_ckpt(tmp_path: Path, tiny_model_cfg):
    src_dir = tmp_path / "runs" / "src_anchor"
    base_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=256,
        total_iterations=1,
        minibatch_size=128,
        micro_batch_size=64,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    run_training(tiny_model_cfg, base_cfg, src_dir, device_override="cpu")
    src_ckpt = CheckpointManager(src_dir).latest_path()
    assert src_ckpt is not None

    dst_dir = tmp_path / "runs" / "dst_anchor"
    dst_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=256,
        total_iterations=1,
        minibatch_size=128,
        micro_batch_size=64,
        epochs=1,
        lr=1e-4,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        init_from=str(src_ckpt),
        kl_anchor={"coef": 0.03, "hold_iters": 25, "end_iters": 100},
    )
    metrics_path = run_training(tiny_model_cfg, dst_cfg, dst_dir, device_override="cpu")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    rec = rows[0]
    assert rec["kl_anchor_beta"] == pytest.approx(0.03)
    assert rec["first_mb_ratio_max_err"] < 1e-4
    # First microbatch before any optimizer step has identical weights to ref -> kl_anchor_first_mb < 1e-6
    assert rec["kl_anchor_first_mb"] < 1e-6
    assert rec["kl_anchor_total"] >= 0.0
    assert rec["kl_anchor_type"] >= 0.0
    assert rec["kl_anchor_target"] >= 0.0

    # Manifest must not leak local ref_ckpt path
    manifest = json.loads((dst_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert str(src_ckpt.parent) not in json.dumps(manifest)
    assert manifest["extra"]["kl_anchor_ref_sha256"] == manifest["extra"]["init_from_sha256"]


def test_kl_anchor_pre_step_parity_gate_aborts_before_optimizer_step(tiny_model, tiny_adapter):
    device = torch.device("cpu")
    runner = EnvRunner(n_games=4, seed=SEEDSET_SMOKE, threads=1)
    batch = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=256,
        device=device,
    )
    assert batch is not None

    ref_model = copy.deepcopy(tiny_model).eval()
    with torch.no_grad():
        for p in ref_model.parameters():
            p.add_(0.3 * torch.randn_like(p))

    params_before = {k: v.detach().clone() for k, v in tiny_model.named_parameters()}
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
    cfg = TrainConfig(seed=SEEDSET_SMOKE, minibatch_size=128, micro_batch_size=64, epochs=1, lr=1e-3)

    with pytest.raises(RuntimeError, match="Zero-update KL anchor parity check failed"):
        ppo_update_step(
            tiny_model,
            opt,
            batch,
            tiny_adapter,
            cfg,
            device,
            iteration=1,
            ref_model=ref_model,
            kl_anchor_beta=0.03,
            max_first_mb_kl_anchor=1e-6,
        )

    # Pre-step gate must NOT mutate weights
    for k, v in tiny_model.named_parameters():
        assert torch.equal(params_before[k], v.detach()), f"Parameter {k} mutated despite pre-step KL gate abort"


def test_resume_rejects_mismatched_kl_ref_and_skips_after_end_iters(tmp_path: Path, tiny_model_cfg):
    base_cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=128,
        total_iterations=1,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        slim_every_iters=0,
        diag_sample_frac=0.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    src_a = tmp_path / "runs" / "src_a"
    src_b = tmp_path / "runs" / "src_b"
    run_training(tiny_model_cfg, base_cfg, src_a, device_override="cpu")
    run_training(tiny_model_cfg, TrainConfig(**{**base_cfg.__dict__, "seed": SEEDSET_SMOKE + 11}), src_b, device_override="cpu")
    ckpt_a = CheckpointManager(src_a).latest_path()
    ckpt_b = CheckpointManager(src_b).latest_path()
    assert ckpt_a is not None and ckpt_b is not None

    # 1. Start run with ckpt_a as KL ref (end_iters=5) -> iter 1
    dst_dir = tmp_path / "runs" / "dst_kl_resume"
    cfg_1 = TrainConfig(
        **{
            **base_cfg.__dict__,
            "total_iterations": 1,
            "init_from": str(ckpt_a),
            "kl_anchor": {"coef": 0.03, "hold_iters": 1, "end_iters": 5},
        }
    )
    run_training(tiny_model_cfg, cfg_1, dst_dir, device_override="cpu")

    # 2. Attempt resume with a DIFFERENT ref_ckpt (ckpt_b) while KL is still active -> must raise ValueError
    cfg_mismatch = TrainConfig(
        **{
            **base_cfg.__dict__,
            "total_iterations": 2,
            "init_from": str(ckpt_b),
            "kl_anchor": {"coef": 0.03, "hold_iters": 1, "end_iters": 5},
        }
    )
    with pytest.raises(ValueError, match="sha256 mismatch"):
        run_training(tiny_model_cfg, cfg_mismatch, dst_dir, resume=True, device_override="cpu")

    # 3. Run past end_iters=1, delete ckpt_a, and resume iter 2 -> must skip loading ref_model and succeed!
    dst_expired = tmp_path / "runs" / "dst_kl_expired"
    cfg_exp1 = TrainConfig(
        **{
            **base_cfg.__dict__,
            "total_iterations": 1,
            "init_from": str(ckpt_a),
            "kl_anchor": {"coef": 0.03, "hold_iters": 1, "end_iters": 1},
        }
    )
    run_training(tiny_model_cfg, cfg_exp1, dst_expired, device_override="cpu")
    ckpt_a.unlink()  # remove external source file completely
    cfg_exp2 = TrainConfig(
        **{
            **base_cfg.__dict__,
            "total_iterations": 2,
            "init_from": str(ckpt_a),
            "kl_anchor": {"coef": 0.03, "hold_iters": 1, "end_iters": 1},
        }
    )
    metrics_path = run_training(tiny_model_cfg, cfg_exp2, dst_expired, resume=True, device_override="cpu")
    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    assert rows[1]["kl_anchor_beta"] == pytest.approx(0.0)

    # 4. Legacy checkpoint lacking kl_anchor_ref_sha256 AND missing run_manifest.json must fail closed on active KL resume
    legacy_ckpt_path = CheckpointManager(dst_dir).latest_path()
    assert legacy_ckpt_path is not None
    legacy_state = torch.load(legacy_ckpt_path, map_location="cpu", weights_only=False)
    legacy_state.pop("kl_anchor_ref_sha256", None)
    torch.save(legacy_state, legacy_ckpt_path)
    (dst_dir / "run_manifest.json").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="Cannot verify KL anchor reference sha256"):
        run_training(tiny_model_cfg, cfg_mismatch, dst_dir, resume=True, device_override="cpu")
