"""TDD tests for Stage 2B Task 3: SEEDSET_FINAL and uniform max_aligned_decisions_per_iter cap."""

from __future__ import annotations

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl import eval_suite, provenance, stats
from autotavern_rl.episode_buffer import RolloutBatch
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step


def test_seedset_final_is_disjoint_and_registered_in_eval_suite() -> None:
    assert stats.SEEDSET_FINAL == 50_000
    assert stats.seed_for(stats.SEEDSET_SMOKE, 9_999) < stats.SEEDSET_FINAL
    assert eval_suite.SEEDSETS["final"] == stats.SEEDSET_FINAL


def _synthetic_two_half_batch(tiny_model, tiny_adapter, n_total: int = 512) -> RolloutBatch:
    """First half takes action 0 (end_turn), second half takes action 1 (refresh) — detects prefix slicing."""
    env = taverngym.BatchEnv(n_games=1, seed=40000, controlled=(0,), threads=1)
    obs = env.observe()
    f0 = np.asarray(obs["features"][0], dtype=np.float32)
    c0 = np.asarray(obs["cards"][0], dtype=np.int32)
    m0 = np.zeros(taverngym.N_ACTIONS, dtype=bool)
    m0[0] = True
    m0[1] = True

    features = np.repeat(f0[None, :], n_total, axis=0)
    cards = np.repeat(c0[None, :], n_total, axis=0)
    masks = np.repeat(m0[None, :], n_total, axis=0)
    actions = np.zeros(n_total, dtype=np.int64)
    actions[n_total // 2 :] = 1

    with torch.no_grad():
        tiny_model.eval()
        enc = tiny_adapter.encode_batch(features, cards, device=torch.device("cpu"))
        logits, vals, _ = tiny_model(enc, torch.from_numpy(masks))
        dist_pi = torch.distributions.Categorical(logits=logits.float())
        old_lp = dist_pi.log_prob(torch.from_numpy(actions)).float().numpy()
        vals_np = vals.float().numpy()

    returns = np.linspace(-1.0, 1.0, n_total, dtype=np.float32)
    advs = returns - vals_np
    placements = np.where(np.arange(n_total) < n_total // 2, 7, 0).astype(np.int64)
    has_pl = np.ones(n_total, dtype=bool)
    return RolloutBatch(
        features=features,
        cards=cards,
        action_mask=masks,
        actions=actions,
        old_log_probs=old_lp,
        values=vals_np,
        returns=returns,
        advantages=advs,
        placements=placements,
        has_placement=has_pl,
        stats={"completed_games": 8.0, "collected_decisions": float(n_total)},
    )


def test_max_aligned_decisions_caps_uniformly_without_prefix_bias(tiny_model, tiny_adapter) -> None:
    batch = _synthetic_two_half_batch(tiny_model, tiny_adapter, n_total=512)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    cfg = TrainConfig(
        seed=123,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        max_aligned_decisions_per_iter=128,
        timing_breakdown=False,
    )
    upd = ppo_update_step(
        model=tiny_model,
        optimizer=opt,
        batch=batch,
        adapter=tiny_adapter,
        cfg=cfg,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        iteration=7,
    )
    assert upd["aligned_samples_per_rank"] == 128.0
    assert upd["first_mb_ratio_max_err"] < 1e-4
    # Uniform sampling must draw substantial samples from BOTH halves (prefix slicing would leave refresh == 0)
    n_end = upd["adv_by_type"]["end_turn"]["n"]
    n_ref = upd["adv_by_type"]["refresh"]["n"]
    assert n_end + n_ref == 128
    assert n_end >= 30 and n_ref >= 30, f"expected uniform draw from both halves, got end_turn={n_end}, refresh={n_ref}"
    assert "max_aligned_decisions_per_iter" in provenance.TRAIN_CFG_ALLOWLIST


def test_max_aligned_decisions_rejects_non_positive(tiny_model, tiny_adapter) -> None:
    batch = _synthetic_two_half_batch(tiny_model, tiny_adapter, n_total=64)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    cfg = TrainConfig(minibatch_size=32, micro_batch_size=16, max_aligned_decisions_per_iter=0)
    with pytest.raises(ValueError, match="max_aligned_decisions_per_iter"):
        ppo_update_step(tiny_model, opt, batch, tiny_adapter, cfg, torch.device("cpu"))


def test_max_aligned_decisions_splits_global_budget_across_ranks(tiny_model, tiny_adapter) -> None:
    """max_aligned_decisions_per_iter is GLOBAL across DDP ranks (same unit as target_decisions_per_iter)."""
    batch = _synthetic_two_half_batch(tiny_model, tiny_adapter, n_total=256)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    cfg = TrainConfig(
        seed=7,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        max_aligned_decisions_per_iter=128,
        timing_breakdown=False,
    )
    upd = ppo_update_step(
        model=tiny_model,
        optimizer=opt,
        batch=batch,
        adapter=tiny_adapter,
        cfg=cfg,
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        iteration=1,
    )
    # Global cap 128 across 2 ranks -> 64 aligned samples per rank (128 total across both ranks)
    assert upd["aligned_samples_per_rank"] == 64.0

