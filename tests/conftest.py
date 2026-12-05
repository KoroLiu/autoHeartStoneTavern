"""Shared pytest fixtures for Stage 2A unit and integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter


@pytest.fixture(scope="session")
def tiny_adapter() -> ObsAdapter:
    return ObsAdapter(taverngym.layout())


@pytest.fixture(scope="session")
def tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        text_emb_dim=16,
        use_text_emb=False,
        factored=True,
        move_cap=6,
        no_refreeze=True,
        cancel_cap=2,
    )


@pytest.fixture(scope="session")
def static_meta_table() -> np.ndarray:
    static_meta, _ = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=16)
    return static_meta


@pytest.fixture
def tiny_model_zero_text(tiny_model_cfg: ModelConfig, tiny_adapter: ObsAdapter, static_meta_table: np.ndarray):
    text_emb = np.zeros((static_meta_table.shape[0], tiny_model_cfg.text_emb_dim), dtype=np.float32)
    return EntityTransformerPolicy(tiny_model_cfg, tiny_adapter.dims, static_meta_table, text_emb)


@pytest.fixture
def tiny_model_real_text(tiny_model_cfg: ModelConfig, tiny_adapter: ObsAdapter, static_meta_table: np.ndarray):
    rng = np.random.default_rng(12345)
    text_emb = rng.standard_normal((static_meta_table.shape[0], tiny_model_cfg.text_emb_dim)).astype(np.float32)
    text_emb[0] = 0.0
    cfg = ModelConfig(
        d_model=tiny_model_cfg.d_model,
        n_layers=tiny_model_cfg.n_layers,
        n_heads=tiny_model_cfg.n_heads,
        d_ff=tiny_model_cfg.d_ff,
        dropout=tiny_model_cfg.dropout,
        text_emb_dim=tiny_model_cfg.text_emb_dim,
        use_text_emb=True,
        factored=tiny_model_cfg.factored,
        move_cap=tiny_model_cfg.move_cap,
        no_refreeze=tiny_model_cfg.no_refreeze,
        cancel_cap=tiny_model_cfg.cancel_cap,
    )
    return EntityTransformerPolicy(cfg, tiny_adapter.dims, static_meta_table, text_emb)


@pytest.fixture
def zero_state_dict(tiny_model_zero_text: EntityTransformerPolicy) -> dict:
    return {k: v.clone() for k, v in tiny_model_zero_text.state_dict().items()}


@pytest.fixture
def tiny_model(tiny_model_zero_text: EntityTransformerPolicy) -> EntityTransformerPolicy:
    return tiny_model_zero_text


@pytest.fixture(scope="session")
def bench_root() -> Path:
    bench_root_env = os.environ.get("AUTOTAVERN_BENCH_ROOT")
    if not bench_root_env or not Path(bench_root_env).exists():
        pytest.skip("Set AUTOTAVERN_BENCH_ROOT to AutoTavern/tavernbench directory to run TavernBench tests")
    return Path(bench_root_env)
