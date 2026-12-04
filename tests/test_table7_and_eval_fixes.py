"""Tests for Table 7 entropy_coef alignment, 18M Stage 1 config, and eval_bench fixes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import taverngym

from autotavern_rl import eval_bench
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import TrainConfig


def test_table7_entropy_coef_across_default_and_all_configs():
    assert TrainConfig().entropy_coef == pytest.approx(0.002)
    for path in (
        "configs/ppo_rung1_baseline.yaml",
        "configs/ppo_rung1_long.yaml",
        "configs/ppo_stage1_paper18m.yaml",
    ):
        cfg = TrainConfig.from_yaml(path)
        assert cfg.entropy_coef == pytest.approx(0.002), f"{path} should match paper Table 7 entropy_coef=0.002"
        assert cfg.value_coef == pytest.approx(0.5)
        assert cfg.aux_coef == pytest.approx(0.1)


def test_evaluate_vs_bots_includes_action_fracs_and_dec_per_game():
    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, sm, te)
    res = eval_bench.evaluate_vs_bots(model, adapter, n_games=4, seed=42, threads=2, device=torch.device("cpu"))
    assert res["decisions_per_game"] > 0.0
    assert isinstance(res["action_fracs"], dict)
    assert "move" in res["action_fracs"]
    assert abs(sum(res["action_fracs"].values()) - 1.0) < 1e-4


def test_eval_bench_cli_honors_model_use_text_emb_and_compare_stochastic(tmp_path, monkeypatch):
    seen_calls: list[tuple[Path | None, bool, int]] = []
    real_loader = eval_bench.load_or_build_card_tables

    def _spy_loader(cache_path=None, use_text_emb=True, text_emb_dim=384):
        seen_calls.append((cache_path, bool(use_text_emb), int(text_emb_dim)))
        return real_loader(None, use_text_emb=False, text_emb_dim=text_emb_dim)

    monkeypatch.setattr(eval_bench, "load_or_build_card_tables", _spy_loader)

    # Custom lightweight config with use_text_emb=true to verify eval_bench respects it
    cfg_path = tmp_path / "m_txt.yaml"
    cfg_path.write_text(
        "d_model: 64\nn_layers: 1\nn_heads: 4\nd_ff: 128\ndropout: 0.0\ntext_emb_dim: 384\nuse_text_emb: true\n",
        encoding="utf-8",
    )
    cache_p = tmp_path / "card_text.npy"
    out_json = tmp_path / "eval_out.json"

    eval_bench.main(
        [
            "--model-cfg",
            str(cfg_path),
            "--text-emb-cache",
            str(cache_p),
            "--bot-games",
            "2",
            "--threads",
            "1",
            "--device",
            "cpu",
            "--compare-stochastic",
            "--out-json",
            str(out_json),
        ]
    )
    assert seen_calls == [(cache_p, True, 384)]
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "vs_bots" in payload and "vs_bots_stochastic" in payload
    assert "action_fracs" in payload["vs_bots"]
    assert "action_fracs" in payload["vs_bots_stochastic"]
