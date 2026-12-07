"""TDD tests for Stage 2B Task 4: --init-from weight-only loading and linear LR warmup."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl.checkpoint import CheckpointManager
from autotavern_rl.model import ModelConfig
from autotavern_rl.ppo_train import TrainConfig, _scheduled_lr, run_training
from autotavern_rl.stats import SEEDSET_SMOKE


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_tiny_train_cfg(**overrides) -> TrainConfig:
    defaults = dict(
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
    defaults.update(overrides)
    return TrainConfig(**defaults)


def test_lr_warmup_schedule_endpoints():
    cfg = TrainConfig(lr=7.5e-5, lr_warmup_iters=10, lr_warmup_start=1.5e-5)
    assert _scheduled_lr(1, cfg) == pytest.approx(1.5e-5, rel=1e-7)
    assert _scheduled_lr(10, cfg) == pytest.approx(7.5e-5, rel=1e-7)
    assert _scheduled_lr(11, cfg) == pytest.approx(7.5e-5, rel=1e-7)
    # Monotonic midpoint check
    assert _scheduled_lr(1, cfg) < _scheduled_lr(5, cfg) < _scheduled_lr(10, cfg)

    # Default warmup start = 0.2 * lr when lr_warmup_start is None
    cfg_default = TrainConfig(lr=1.0e-4, lr_warmup_iters=5, lr_warmup_start=None)
    assert _scheduled_lr(1, cfg_default) == pytest.approx(2.0e-5, rel=1e-7)
    assert _scheduled_lr(5, cfg_default) == pytest.approx(1.0e-4, rel=1e-7)
    assert _scheduled_lr(6, cfg_default) == pytest.approx(1.0e-4, rel=1e-7)

    # Disabled warmup (lr_warmup_iters == 0) always returns cfg.lr
    cfg_off = TrainConfig(lr=3.0e-4, lr_warmup_iters=0)
    assert _scheduled_lr(1, cfg_off) == pytest.approx(3.0e-4, rel=1e-7)


def test_init_from_loads_weights_resets_optimizer_and_records_manifest(tmp_path, tiny_model_cfg, monkeypatch):
    # 1. Produce a trained source checkpoint at iteration 1
    src_dir = tmp_path / "runs" / "src_run"
    run_training(tiny_model_cfg, _base_tiny_train_cfg(total_iterations=1, lr=1e-3), src_dir, device_override="cpu")
    src_ckpt_path = CheckpointManager(src_dir).latest_path()
    assert src_ckpt_path is not None and src_ckpt_path.exists()
    src_ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
    src_sha = _sha256_file(src_ckpt_path)

    # Spy on ppo_update_step to verify exact initial weights and empty AdamW state BEFORE step 1 updates them
    from autotavern_rl import ppo_train

    orig_update = ppo_train.ppo_update_step
    observed: dict[str, object] = {}

    def _spy_update(model, optimizer, *args, **kwargs):
        if "checked" not in observed:
            raw = model.module if hasattr(model, "module") else model
            observed["checked"] = True
            observed["weights_match"] = all(
                torch.equal(raw.state_dict()[k].cpu(), src_ckpt["model"][k].cpu())
                for k in src_ckpt["model"]
            )
            observed["opt_state_empty"] = len(optimizer.state) == 0
            observed["lr_before_step"] = float(optimizer.param_groups[0]["lr"])
            observed["iteration"] = int(kwargs.get("iteration", -1))
        return orig_update(model, optimizer, *args, **kwargs)

    monkeypatch.setattr(ppo_train, "ppo_update_step", _spy_update)

    # 2. Launch a new run with init_from + lr_warmup_iters=2
    dst_dir = tmp_path / "runs" / "dst_run"
    dst_cfg = _base_tiny_train_cfg(
        total_iterations=2,
        lr=7.5e-5,
        lr_warmup_iters=2,
        lr_warmup_start=1.5e-5,
        init_from=str(src_ckpt_path),
    )
    metrics_path = run_training(tiny_model_cfg, dst_cfg, dst_dir, device_override="cpu")

    assert observed["checked"] is True
    assert observed["weights_match"] is True
    assert observed["opt_state_empty"] is True
    assert observed["iteration"] == 1
    assert observed["lr_before_step"] == pytest.approx(1.5e-5, rel=1e-7)

    # Check manifest records init_from_sha256 & init_from_name, never local directory path
    manifest = json.loads((dst_dir / "run_manifest.json").read_text(encoding="utf-8"))
    manifest_text = json.dumps(manifest)
    assert manifest["extra"]["init_from_sha256"] == src_sha
    assert manifest["extra"]["init_from_name"] == src_ckpt_path.name
    assert str(src_ckpt_path.parent) not in manifest_text
    assert manifest["text_emb"]["effective"] == "zero"
    assert manifest["train_cfg"]["lr_warmup_iters"] == 2
    assert manifest["train_cfg"]["lr_warmup_start"] == pytest.approx(1.5e-5)

    # Check metrics.jsonl records lr for both iterations
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    assert rows[0]["lr"] == pytest.approx(1.5e-5, rel=1e-7)
    assert rows[1]["lr"] == pytest.approx(7.5e-5, rel=1e-7)


def test_resume_takes_precedence_over_init_from_when_ckpt_exists(tmp_path, tiny_model_cfg):
    # Source init checkpoint (distinct seed & weights)
    src_dir = tmp_path / "runs" / "src_init"
    run_training(tiny_model_cfg, _base_tiny_train_cfg(seed=SEEDSET_SMOKE + 7, total_iterations=1), src_dir, device_override="cpu")
    src_ckpt_path = CheckpointManager(src_dir).latest_path()
    assert src_ckpt_path is not None

    # Destination run: iter 1 initialized from src_ckpt_path (large lr so weights diverge clearly from src)
    dst_dir = tmp_path / "runs" / "dst_resume"
    cfg_it1 = _base_tiny_train_cfg(
        total_iterations=1,
        lr=2e-3,
        init_from=str(src_ckpt_path),
    )
    run_training(tiny_model_cfg, cfg_it1, dst_dir, device_override="cpu")
    dst_it1_ckpt = torch.load(CheckpointManager(dst_dir).latest_path(), map_location="cpu", weights_only=False)
    assert dst_it1_ckpt["iteration"] == 1

    # Resume destination run to iter 2 while STILL passing init_from: must continue from iter 1, not reset to src
    cfg_it2 = _base_tiny_train_cfg(
        total_iterations=2,
        lr=2e-3,
        init_from=str(src_ckpt_path),
    )
    metrics_path = run_training(tiny_model_cfg, cfg_it2, dst_dir, resume=True, device_override="cpu")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]

    # Verify resume manifest was created and final checkpoint is iter 2
    assert (dst_dir / "run_manifest_resume_iter000001.json").exists()
    dst_it2_ckpt = torch.load(CheckpointManager(dst_dir).latest_path(), map_location="cpu", weights_only=False)
    assert dst_it2_ckpt["iteration"] == 2
    assert dst_it2_ckpt["total_decisions"] > dst_it1_ckpt["total_decisions"]


def test_init_from_rejects_incompatible_model_cfg(tmp_path, tiny_model_cfg):
    src_dir = tmp_path / "runs" / "src_incompat"
    run_training(tiny_model_cfg, _base_tiny_train_cfg(total_iterations=1), src_dir, device_override="cpu")
    src_ckpt_path = CheckpointManager(src_dir).latest_path()
    assert src_ckpt_path is not None

    other_cfg = ModelConfig(**{**asdict(tiny_model_cfg), "d_model": tiny_model_cfg.d_model * 2})
    dst_cfg = _base_tiny_train_cfg(total_iterations=1, init_from=str(src_ckpt_path))
    with pytest.raises(ValueError, match="model_cfg"):
        run_training(other_cfg, dst_cfg, tmp_path / "runs" / "dst_incompat", device_override="cpu")


def test_init_from_zero_to_nonzero_text_emb_zero_inits_text_proj(tmp_path, tiny_model_cfg):
    # Source checkpoint trained with zero text_emb
    src_dir = tmp_path / "runs" / "src_zero_emb"
    run_training(tiny_model_cfg, _base_tiny_train_cfg(total_iterations=1), src_dir, device_override="cpu")
    src_ckpt_path = CheckpointManager(src_dir).latest_path()
    assert src_ckpt_path is not None

    # Build a synthetic non-zero text_emb cache matching the simulator card table shape
    src_ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)
    emb_shape = tuple(src_ckpt["model"]["card_enc.text_emb"].shape)
    nonzero_emb = np.ones(emb_shape, dtype=np.float32) * 0.25
    nonzero_emb[0] = 0.0  # row 0 is reserved padding card (always zeroed by load_or_build_card_tables)
    emb_cache = tmp_path / "card_text_emb.npy"
    np.save(emb_cache, nonzero_emb)

    from autotavern_rl.card_text_emb import canonical_text_emb_sha256

    model_cfg_text = ModelConfig(**{**asdict(tiny_model_cfg), "use_text_emb": True})
    dst_dir = tmp_path / "runs" / "dst_nonzero_emb"
    dst_cfg = _base_tiny_train_cfg(
        total_iterations=1,
        lr=0.0,
        init_from=str(src_ckpt_path),
        text_emb_sha256=canonical_text_emb_sha256(nonzero_emb),
    )
    run_training(model_cfg_text, dst_cfg, dst_dir, text_emb_cache=emb_cache, device_override="cpu")

    dst_ckpt = torch.load(CheckpointManager(dst_dir).latest_path(), map_location="cpu", weights_only=False)
    # With lr=0.0, text_proj.weight remains strictly zero and non-zero text_emb is preserved
    assert torch.all(dst_ckpt["model"]["card_enc.text_proj.weight"] == 0.0)
    assert np.allclose(dst_ckpt["model"]["card_enc.text_emb"].cpu().numpy(), nonzero_emb)
    manifest = json.loads((dst_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["text_emb"]["effective"] == "real"
