import numpy as np
import torch
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.obs_adapter import ObsAdapter


def test_card_tables_zero_row_and_offline_fallback(tmp_path):
    static_meta, text_emb = load_or_build_card_tables(tmp_path / "emb.npy", use_text_emb=False)
    assert static_meta.shape[0] == taverngym.N_CARDS
    assert static_meta.dtype == np.float32
    assert text_emb.shape == (taverngym.N_CARDS, 384)
    assert text_emb.dtype == np.float32
    assert np.all(static_meta[0] == 0.0)
    assert np.all(text_emb[0] == 0.0)
    assert np.isfinite(static_meta).all()
    assert np.any(static_meta[1:] != 0.0)


def test_obs_adapter_static_56_entities_turn1_and_midgame():
    env = taverngym.BatchEnv(n_games=8, seed=7, controlled=(0,), threads=2)
    adapter = ObsAdapter(taverngym.layout())
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])
    assert batch["global_floats"].shape == (8, adapter.dims["global_floats"])
    assert batch["global_cards"].shape == (8, adapter.dims["global_cards"])
    assert batch["entity_floats"].shape == (8, 56, adapter.dims["entity_floats"])
    assert batch["entity_cards"].shape == (8, 56)
    assert batch["entity_type_ids"].shape == (8, 56)
    assert batch["entity_slot_ids"].shape == (8, 56)
    assert batch["opp_board_floats"].shape == (8, 7, 7, adapter.dims["minion_f"])
    assert batch["opp_board_cards"].shape == (8, 7, 7)
    for v in batch.values():
        assert torch.isfinite(v).all()

    # Step forward 20 steps into midgame and verify non-empty cards still map cleanly
    for _ in range(20):
        masks = obs["action_mask"]
        acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in masks]
        env.step(acts)
        obs = env.observe()
    mid = adapter.encode_batch(obs["features"], obs["cards"])
    assert mid["entity_floats"].shape == (8, 56, adapter.dims["entity_floats"])
    assert mid["entity_cards"].max().item() < taverngym.N_CARDS
    assert mid["entity_cards"].min().item() >= 0


def test_obs_adapter_all_zero_input_is_finite():
    adapter = ObsAdapter(taverngym.layout())
    zeros_f = np.zeros((2, taverngym.OBS_FLOATS), dtype=np.float32)
    zeros_c = np.zeros((2, taverngym.OBS_CARDS), dtype=np.int32)
    batch = adapter.encode_batch(zeros_f, zeros_c)
    assert batch["entity_floats"].shape == (2, 56, adapter.dims["entity_floats"])
    for v in batch.values():
        assert torch.isfinite(v).all()
