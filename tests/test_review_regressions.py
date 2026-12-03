"""TDD regression tests reproducing all Critical & Important whole-branch review findings."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import taverngym

from autotavern_rl import card_text_emb, eval_bench, lab_guard
from autotavern_rl.episode_buffer import RolloutBatch
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step
from tests.test_ppo_toy_env import _IdentityAdapter, _ToyMaskedPolicy


def test_critical1_lab_guard_signals_only_workers_not_torchrun(monkeypatch):
    signaled: list[tuple[int, int]] = []
    monkeypatch.setattr(lab_guard, "_descendant_pids", lambda root: {root, root + 1, root + 2})
    monkeypatch.setattr(os, "kill", lambda pid, sig: signaled.append((pid, sig)))
    fake_proc = type("P", (), {"pid": 5000})()
    lab_guard._signal_process_tree(fake_proc, 10)
    signaled_pids = {p for p, _ in signaled}
    assert 5000 not in signaled_pids, "Must NOT send SIGUSR1 to torchrun root PID"
    assert signaled_pids == {5001, 5002}


def test_critical2_setup_node01_does_not_pass_dash_c_to_torchrun():
    txt = Path("scripts/setup_node01.sh").read_text(encoding="utf-8")
    assert "torch.distributed.run" in txt
    assert "--nproc_per_node=2 -c " not in txt


def test_critical3_and_important7_8_eval_bench_b4_b5_and_macro_average(tmp_path):
    bench_root_env = os.environ.get("AUTOTAVERN_BENCH_ROOT")
    if not bench_root_env or not Path(bench_root_env).exists():
        pytest.skip("Set AUTOTAVERN_BENCH_ROOT to run TavernBench regression tests")
    bench_root = Path(bench_root_env)
    tb_engine, tb_score = eval_bench._load_tavernbench_modules(bench_root)
    import gzip

    labels = {
        json.loads(l)["id"]: json.loads(l)
        for l in open(bench_root / "data/eval/labels.jsonl", encoding="utf-8")
        if l.strip()
    }
    states = {
        json.loads(l)["id"]: json.loads(l)
        for l in gzip.open(bench_root / "data/eval/states.jsonl.gz", "rt", encoding="utf-8")
        if l.strip()
    }
    adapter = ObsAdapter(taverngym.layout())
    sm, te = card_text_emb.load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(ModelConfig.from_yaml("configs/model_small.yaml"), adapter.dims, sm, te)

    # Critical #3: B4-000 must report dmg_taken (~5.8), NOT dmg_dealt (0.0)
    b4_ans = eval_bench._answer_state_task("B4", states["B4-000"], model, adapter, torch.device("cpu"), tb_engine, 256)
    ok_b4, _ = tb_score.score_answer(labels["B4-000"], {"response": json.dumps(b4_ans), "error": None})
    assert ok_b4 == 1, f"B4-000 failed with {b4_ans}, label={labels['B4-000']}"

    # Important #8: B5-000 uses native lethal_loss from combat_preview(details=True)
    b5_ans = eval_bench._answer_state_task("B5", states["B5-000"], model, adapter, torch.device("cpu"), tb_engine, 256)
    ok_b5, _ = tb_score.score_answer(labels["B5-000"], {"response": json.dumps(b5_ans), "error": None})
    assert ok_b5 == 1, f"B5-000 failed with {b5_ans}, label={labels['B5-000']}"

    # Important #7: Macro-average across scenarios matches mean(by_scenario)
    metrics = eval_bench.evaluate_tavernbench(
        model, adapter, bench_root, split="eval", out_answers=tmp_path / "a.jsonl", max_per_scenario=1
    )
    assert "by_scenario" in metrics
    assert len(metrics["by_scenario"]) == 30
    expected_macro = sum(metrics["by_scenario"].values()) / 30.0
    assert abs(metrics["full_play_accuracy"] - expected_macro) < 1e-6


def test_critical4_and_important9_card_tables_fallback_and_full_kinds_races(tmp_path, monkeypatch):
    # Critical #4: missing sentence_transformers must warn and fall back to zero matrix
    import builtins

    real_import = builtins.__import__

    def _block_st(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_st)
    sm, te = card_text_emb.load_or_build_card_tables(tmp_path / "missing.npy", use_text_emb=True)
    assert te.shape == (taverngym.N_CARDS, 384)
    assert np.all(te == 0.0)

    # Important #9: MECHANICAL, ABERRATION, tavern_spell, trinket_lesser, dark_gift all encoded
    cat = json.loads(taverngym.catalog_json())
    by_kind = {c["kind"]: c["cid"] + 1 for c in cat}
    for required_kind in ("tavern_spell", "trinket_lesser", "trinket_greater", "dark_gift", "quest_reward"):
        idx = by_kind[required_kind]
        kind_slice = sm[idx, 7 : 7 + len(card_text_emb._KINDS)]
        assert kind_slice.sum() == 1.0, f"Kind {required_kind} missing one-hot bit"
    mech_idx = next(c["cid"] + 1 for c in cat if "MECHANICAL" in (c.get("races") or []))
    aberr_idx = next(c["cid"] + 1 for c in cat if "ABERRATION" in (c.get("races") or []))
    race_base = 7 + len(card_text_emb._KINDS)
    assert sm[mech_idx, race_base:].sum() >= 1.0
    assert sm[aberr_idx, race_base:].sum() >= 1.0


def test_important5_all_truncated_microbatch_keeps_placement_head_in_autograd():
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    adapter = _IdentityAdapter()
    n = 128
    feats = np.zeros((n, 8), dtype=np.float32)
    masks = np.zeros((n, 245), dtype=bool)
    masks[:, :4] = True
    with torch.no_grad():
        acts, lps, vals = model.act({"x": torch.from_numpy(feats)}, torch.from_numpy(masks))
    batch = RolloutBatch(
        features=feats,
        cards=np.zeros((n, 1), dtype=np.int32),
        action_mask=masks,
        actions=acts.numpy(),
        old_log_probs=lps.numpy(),
        values=vals.numpy(),
        returns=np.zeros(n, dtype=np.float32),
        advantages=np.ones(n, dtype=np.float32),
        placements=np.zeros(n, dtype=np.int64),
        has_placement=np.zeros(n, dtype=bool),  # ALL truncated!
        stats={},
    )
    cfg = TrainConfig(minibatch_size=128, micro_batch_size=128, epochs=1)
    ppo_update_step(model, opt, batch, adapter, cfg, torch.device("cpu"), rank=0, world_size=1)
    for p in model.pl.parameters():
        assert p.grad is not None, "placement_head detached from autograd -> would hang DDP!"


def test_important11_run_stage_tmux_uses_safe_quoting_and_non_login_bash():
    txt = Path("scripts/run_stage_tmux.sh").read_text(encoding="utf-8")
    assert "bash -lc" not in txt
    assert "printf" in txt and "%q" in txt


def test_important12_bare_pytest_collects_ddp_test():
    # Verify pyproject.toml configures pythonpath = ["."] so bare pytest collects tests/test_episode_buffer_ddp.py
    txt = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'pythonpath = ["."]' in txt
