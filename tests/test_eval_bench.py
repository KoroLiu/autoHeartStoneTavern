import json
import os
from pathlib import Path

import pytest
import torch
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.eval_bench import evaluate_tavernbench, evaluate_vs_bots
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter


def test_evaluate_vs_bots_returns_valid_metrics():
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    metrics = evaluate_vs_bots(model, adapter, n_games=8, seed=99, threads=2, device=torch.device("cpu"))
    assert 1.0 <= metrics["avg_placement"] <= 8.0
    assert 0.0 <= metrics["top1_rate"] <= 1.0
    assert 0.0 <= metrics["top4_rate"] <= 1.0
    assert 0.0 <= metrics["truncated_game_rate"] <= 1.0
    assert metrics["completed_games"] == 8.0


def test_evaluate_tavernbench_on_real_scenarios(tmp_path):
    bench_root_env = os.environ.get("AUTOTAVERN_BENCH_ROOT")
    if not bench_root_env or not Path(bench_root_env).exists():
        pytest.skip("Set AUTOTAVERN_BENCH_ROOT to AutoTavern/tavernbench directory to run TavernBench integration test")
    bench_root = Path(bench_root_env)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(
        ModelConfig.from_yaml("configs/model_small.yaml"),
        adapter.dims,
        static_meta,
        text_emb,
    )
    out = tmp_path / "answers.jsonl"
    metrics = evaluate_tavernbench(
        model=model,
        adapter=adapter,
        bench_root=bench_root,
        split="eval",
        out_answers=out,
        device=torch.device("cpu"),
        max_per_scenario=1,
    )
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 30 state-backed play scenarios * 1 task each = 30 rows
    assert len(rows) == 30
    assert all(r["error"] is None and r["response"] for r in rows)
    assert 0.0 <= metrics["decision_accuracy"] <= 1.0
    assert 0.0 <= metrics["full_play_accuracy"] <= 1.0
    assert metrics["decision_tasks"] == 23.0  # 23 pure-decision scenarios * 1
    assert metrics["combat_tasks"] == 7.0  # 7 combat scenarios (B1-B6, R2) * 1
