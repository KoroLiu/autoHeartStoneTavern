import numpy as np
import torch
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import (
    collect_complete_episodes,
    compute_episode_gae,
    finalize_episode,
)
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter


def test_gae_exact_gamma1_terminal_reward():
    rewards = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    values = np.array([0.1, 0.2, 0.5], dtype=np.float32)
    adv, ret = compute_episode_gae(rewards, values, bootstrap_value=0.0, gamma=1.0, gae_lambda=0.995)
    d2 = 1.0 - 0.5
    d1 = 0.0 + 0.5 - 0.2
    d0 = 0.0 + 0.2 - 0.1
    a2 = d2
    a1 = d1 + 0.995 * a2
    a0 = d0 + 0.995 * a1
    np.testing.assert_allclose(adv, [a0, a1, a2], atol=1e-5)
    np.testing.assert_allclose(ret, adv + values, atol=1e-5)


def test_truncated_game_sets_has_placement_false_and_valid_labels():
    ep = finalize_episode(
        rewards=np.array([0.0, 0.0], dtype=np.float32),
        values=np.array([0.3, 0.4], dtype=np.float32),
        placement=0,
        bootstrap_value=0.4,
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert ep["has_placement"].tolist() == [False, False]
    assert ep["placements"].min() >= 0
    assert ep["truncated"] is True


def test_collect_complete_episodes_real_taverngym_wave_complete():
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    runner = EnvRunner(n_games=8, seed=123, threads=2)
    batch = collect_complete_episodes(
        runner=runner,
        model=model,
        adapter=adapter,
        target_decisions=800,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=0.995,
        amp_dtype=None,
    )
    assert batch is not None
    assert len(batch.actions) >= 800
    assert batch.stats["completed_games"] >= 8
    assert batch.stats["completed_games"] % 8 == 0  # wave-complete: zero early-elimination bias
    assert "truncated_game_rate" in batch.stats
    assert batch.placements.min() >= 0 and batch.placements.max() <= 7
    assert np.isfinite(batch.advantages).all()
    assert np.isfinite(batch.returns).all()
