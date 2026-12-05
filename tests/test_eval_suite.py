"""Task 11: evaluation suite (one-shot + watch) with per-subtask resume and SIGTERM handling."""

from __future__ import annotations

import json
import signal
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from autotavern_rl import eval_suite
from autotavern_rl.eval_bench import EvalInterrupted, evaluate_tavernbench
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.opponent_library import collect_entries, save_library


# ---------------------------------------------------------------- R2 per-question resume
def test_r2_resume_skips_finished_items_and_matches_full_run(bench_root, tiny_model, tiny_adapter, tmp_path):
    full = evaluate_tavernbench(tiny_model, tiny_adapter, bench_root, max_per_scenario=1, out_items=tmp_path / "full.jsonl")
    done: list[dict] = []
    stop_after = 7
    with pytest.raises(EvalInterrupted):
        evaluate_tavernbench(
            tiny_model,
            tiny_adapter,
            bench_root,
            max_per_scenario=1,
            on_item=done.append,
            should_stop=lambda: len(done) >= stop_after,
        )
    assert len(done) == stop_after and all("response" in r for r in done)
    import autotavern_rl.eval_bench as eb

    calls = []
    eb_orig = eb._answer_state_task_with_record

    def _spy(sc, row, *a, **k):
        calls.append(row["id"])
        return eb_orig(sc, row, *a, **k)

    eb._answer_state_task_with_record = _spy
    try:
        resumed = evaluate_tavernbench(
            tiny_model, tiny_adapter, bench_root, max_per_scenario=1, resume={r["id"]: r for r in done}
        )
    finally:
        eb._answer_state_task_with_record = eb_orig
    assert not ({r["id"] for r in done} & set(calls))  # finished questions are not re-answered
    for key in ("decision_accuracy", "full_play_accuracy", "micro_full_play_accuracy", "groups", "by_scenario"):
        assert resumed[key] == full[key]


# ---------------------------------------------------------------- full suite
def _tiny_ckpt(path, cfg, tiny_adapter, static_meta_table, seed):
    torch.manual_seed(seed)
    text = np.zeros((static_meta_table.shape[0], cfg.text_emb_dim), dtype=np.float32)
    m = EntityTransformerPolicy(cfg, tiny_adapter.dims, static_meta_table, text)
    torch.save({"model": m.state_dict(), "model_cfg": asdict(cfg), "meta": {}}, path)
    return path


@pytest.fixture(scope="module")
def suite_inputs(tmp_path_factory, tiny_model_cfg, tiny_adapter, static_meta_table):
    d = tmp_path_factory.mktemp("suite_inputs")
    cand = _tiny_ckpt(d / "cand.pt", tiny_model_cfg, tiny_adapter, static_meta_table, 1)
    pool = d / "pool"
    pool.mkdir()
    _tiny_ckpt(pool / "L-575.pt", replace(tiny_model_cfg, d_model=48, d_ff=96), tiny_adapter, static_meta_table, 2)
    lib = d / "exam.jsonl.gz"
    save_library(lib, collect_entries(n_games=3, seed_base=7_300_000, threads=1), {"split": "exam"})
    curves = d / "curves.json"
    curves.write_text(
        json.dumps({"curve_source": "37.2", "curves": {"T1": {str(t): 12.0 * t for t in range(1, 16)}}}), encoding="utf-8"
    )
    return {"cand": cand, "pool": pool, "lib": lib, "curves": curves}


def _argv(inp, out, bench_root, extra=()):
    return [
        "--ckpt", str(inp["cand"]), "--name", "cand", "--out", str(out), "--seedset", "smoke",
        "--r1-tiers", "T0,T1", "--r1-games", "16", "--r1-chunk", "8",
        "--r2", "network", "--r2-max-per-scenario", "1", "--bench-root", str(bench_root),
        "--r3-pool", str(inp["pool"]), "--r3-tables", "4", "--r3-chunk", "2",
        "--decoding", "sample", "--library", str(inp["lib"]), "--curves", str(inp["curves"]),
        "--threads", "2", "--device", "cpu", *extra,
    ]  # fmt: skip


EXPECTED = {
    "manifest.json",
    "summary.json",
    "r1_T0_sample.json",
    "r1_T0_sample_games.jsonl",
    "r1_T1_sample.json",
    "r1_T1_sample_games.jsonl",
    "r2_network.json",
    "r2_network_items.jsonl",
    "r3.json",
    "r3_tables.jsonl",
}


def _files(d):
    return {p.name for p in d.iterdir() if p.is_file()}


def test_suite_smoke_writes_all_outputs(suite_inputs, tmp_path, bench_root):
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == 0
    d = tmp_path / "cand"
    assert _files(d) == EXPECTED
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "complete" and set(summ["completed"]) == {"r1_T0_sample", "r1_T1_sample", "r2_network", "r3"}
    r1 = json.loads((d / "r1_T1_sample.json").read_text(encoding="utf-8"))
    assert r1["n"] == 16 and r1["decoding"] == "sample" and "diag_state" not in r1
    games = [json.loads(x) for x in (d / "r1_T1_sample_games.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [g["k"] for g in games] == list(range(16))
    r3 = json.loads((d / "r3.json").read_text(encoding="utf-8"))
    assert set(r3["ratings"]) == {"cand", "L-575"} and r3["held_out"]["L-575"]["candidate_minus_ref"] is not None
    assert r3["n_tables"] == 4 and r3["decoding"] == "sample"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["extra"]["ckpt_name"] == "cand.pt" and len(man["extra"]["ckpt_sha256"]) == 64
    assert str(tmp_path) not in (d / "summary.json").read_text(encoding="utf-8")


def test_sigterm_after_r1_then_resume(suite_inputs, tmp_path, bench_root, monkeypatch):  # Review Focus 4
    fired = []

    def _hook(key):
        if key == "r1_T1_sample" and not fired:
            fired.append(key)
            signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(eval_suite, "_after_subtask", _hook)
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == eval_suite.EXIT_INTERRUPTED
    d = tmp_path / "cand"
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "interrupted" and summ["completed"] == ["r1_T0_sample", "r1_T1_sample"]
    assert not (d / "r2_network.json").exists()
    mtimes = {n: (d / n).stat().st_mtime_ns for n in ("r1_T0_sample.json", "r1_T1_sample_games.jsonl")}

    monkeypatch.setattr(eval_suite, "_after_subtask", lambda key: None)
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == 0
    assert _files(d) == EXPECTED
    assert {n: (d / n).stat().st_mtime_ns for n in mtimes} == mtimes  # finished subtasks were not re-run


def test_interrupted_chunk_keeps_finished_chunks(suite_inputs, tmp_path, bench_root, monkeypatch):
    calls = {"n": 0}
    real = eval_suite.evaluate_r1

    def _flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise EvalInterrupted("stop")
        return real(*a, **k)

    monkeypatch.setattr(eval_suite, "evaluate_r1", _flaky)
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == eval_suite.EXIT_INTERRUPTED
    parts = tmp_path / "cand" / ".parts" / "r1_T0_sample"
    assert sorted(p.name for p in parts.iterdir()) == ["chunk_0000.json", "chunk_0000_games.jsonl"]
    seen = []
    monkeypatch.setattr(eval_suite, "evaluate_r1", lambda *a, **k: seen.append(k["k_offset"]) or real(*a, **k))
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == 0
    assert seen[0] == 8  # chunk 0 of T0 was reused, not replayed


def test_changed_config_is_refused(suite_inputs, tmp_path, bench_root, monkeypatch):
    monkeypatch.setattr(eval_suite, "_after_subtask", lambda key: signal.raise_signal(signal.SIGTERM))
    eval_suite.main(_argv(suite_inputs, tmp_path, bench_root))
    monkeypatch.setattr(eval_suite, "_after_subtask", lambda key: None)
    argv = _argv(suite_inputs, tmp_path, bench_root)
    argv[argv.index("--r1-games") + 1] = "24"
    with pytest.raises(SystemExit, match="config"):
        eval_suite.main(argv)


def test_watch_evaluates_each_new_slim_checkpoint(suite_inputs, tmp_path, bench_root, tiny_model_cfg, tiny_adapter, static_meta_table):
    ck = tmp_path / "run" / "checkpoints"
    ck.mkdir(parents=True)
    for step in (25, 50):
        _tiny_ckpt(ck / f"slim_step_{step:08d}.pt", tiny_model_cfg, tiny_adapter, static_meta_table, step)
    (ck / "ckpt_step_00000050.pt").write_bytes(b"full checkpoints are not watched")
    argv = [
        "--watch", str(ck), "--every-slim", "--name", "runA", "--out", str(tmp_path / "evals"), "--seedset", "smoke",
        "--r1-tiers", "T0", "--r1-games", "8", "--r2", "", "--decoding", "greedy",
        "--threads", "1", "--device", "cpu", "--max-polls", "1",
    ]  # fmt: skip
    assert eval_suite.main(argv) == 0
    outs = sorted(p.name for p in (tmp_path / "evals").iterdir())
    assert outs == ["runA_step00000025", "runA_step00000050"]
    assert "r1_T0_greedy.json" in _files(tmp_path / "evals" / "runA_step00000050")
