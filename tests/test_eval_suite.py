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
    from autotavern_rl.opponent_library import load_library, relative_ladder_curves, write_relative_curves

    write_relative_curves(curves, relative_ladder_curves(load_library(lib)[0]), [lib])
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
    assert r1["curve_source"] == "sim_bot_relative" == r1["manifest"]["extra"]["curve_source"]
    assert json.loads((d / "r1_T0_sample.json").read_text(encoding="utf-8"))["curve_source"] is None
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


# ---------------------------------------------------------------- Codex R1 fixes
def test_r2_config_binds_bench_content(suite_inputs, tmp_path, bench_root, monkeypatch):  # Codex R1 #2
    import shutil

    copy = tmp_path / "bench"
    shutil.copytree(bench_root / "data" / "eval", copy / "data" / "eval")
    monkeypatch.setattr(eval_suite, "_after_subtask", lambda key: signal.raise_signal(signal.SIGTERM))
    out = tmp_path / "out"
    argv = _argv(suite_inputs, out, copy)
    eval_suite.main(argv)
    with open(copy / "data" / "eval" / "labels.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    monkeypatch.setattr(eval_suite, "_after_subtask", lambda key: None)
    with pytest.raises(SystemExit, match="bench"):
        eval_suite.main(argv)


def test_progress_torn_tail_is_truncated_and_committed_files_are_strict(tmp_path):  # Codex R1 #5
    p = tmp_path / "progress.jsonl"
    p.write_text('{"id": "a"}\n{"id": "b"}\n{"id": "c", "resp', encoding="utf-8")
    recs = eval_suite._load_progress(p)
    assert [r["id"] for r in recs] == ["a", "b"]
    assert p.read_text(encoding="utf-8") == '{"id": "a"}\n{"id": "b"}\n'
    with pytest.raises(ValueError):
        eval_suite._read_jsonl(tmp_path / "bad.jsonl" if (tmp_path / "bad.jsonl").write_text('{"k": 1}\n{"k"', encoding="utf-8") else None)


def test_crash_between_result_and_summary_does_not_rerun_subtask(suite_inputs, tmp_path, bench_root, monkeypatch):  # #6
    real_write = eval_suite._write_json

    class _Crash(BaseException):
        pass

    def _crashy(path, obj):
        if path.name == "summary.json" and "r1_T0_sample" in obj.get("completed", []):
            raise _Crash()
        real_write(path, obj)

    monkeypatch.setattr(eval_suite, "_write_json", _crashy)
    with pytest.raises(_Crash):
        eval_suite.main(_argv(suite_inputs, tmp_path, bench_root))
    monkeypatch.setattr(eval_suite, "_write_json", real_write)
    tiers = []
    real = eval_suite.evaluate_r1
    monkeypatch.setattr(eval_suite, "evaluate_r1", lambda *a, **k: tiers.append(k["tier"]) or real(*a, **k))
    assert eval_suite.main(_argv(suite_inputs, tmp_path, bench_root)) == 0
    assert "T0" not in tiers  # chunks were still there: T0 merged again without replaying games


def test_watch_rechecks_config_of_completed_checkpoints(tmp_path, tiny_model_cfg, tiny_adapter, static_meta_table):  # #7
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    _tiny_ckpt(ck / "slim_step_00000025.pt", tiny_model_cfg, tiny_adapter, static_meta_table, 1)
    argv = [
        "--watch", str(ck), "--every-slim", "--name", "runA", "--out", str(tmp_path / "evals"), "--seedset", "smoke",
        "--r1-tiers", "T0", "--r1-games", "8", "--r2", "", "--decoding", "greedy",
        "--threads", "1", "--device", "cpu", "--max-polls", "1",
    ]  # fmt: skip
    assert eval_suite.main(argv) == 0
    _tiny_ckpt(ck / "slim_step_00000025.pt", tiny_model_cfg, tiny_adapter, static_meta_table, 99)  # same step, new weights
    with pytest.raises(SystemExit, match="config"):
        eval_suite.main(argv)


def test_inputs_are_hashed_from_the_bytes_that_are_used(suite_inputs, tmp_path, bench_root, monkeypatch):  # #8
    lib = tmp_path / "lib.jsonl.gz"
    lib.write_bytes(suite_inputs["lib"].read_bytes())
    inp = {**suite_inputs, "lib": lib}
    real = eval_suite.evaluate_r1
    calls = {"n": 0}

    def _swap_library(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            save_library(lib, collect_entries(n_games=1, seed_base=7_400_000, threads=1), {"split": "exam"})
        return real(*a, **k)

    monkeypatch.setattr(eval_suite, "evaluate_r1", _swap_library)
    argv = _argv(inp, tmp_path / "out", bench_root)
    argv[argv.index("--r1-tiers") + 1] = "T1"
    with pytest.raises(SystemExit, match="changed"):
        eval_suite.main(argv)


def test_r3_name_collisions_are_refused(suite_inputs, tmp_path, bench_root, tiny_model_cfg, tiny_adapter, static_meta_table):  # #9
    argv = _argv(suite_inputs, tmp_path, bench_root)
    argv[argv.index("--name") + 1] = "L-575"  # candidate named like a different pool checkpoint
    with pytest.raises(SystemExit, match="L-575"):
        eval_suite.main(argv)
    other = tmp_path / "other"
    other.mkdir()
    _tiny_ckpt(other / "L-575.pt", tiny_model_cfg, tiny_adapter, static_meta_table, 7)
    argv = _argv(suite_inputs, tmp_path, bench_root)
    argv[argv.index("--r3-pool") + 1] = f"{suite_inputs['pool'] / 'L-575.pt'},{other / 'L-575.pt'}"
    with pytest.raises(SystemExit, match="L-575"):
        eval_suite.main(argv)


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..", ""])
def test_unsafe_names_are_refused(suite_inputs, tmp_path, bench_root, bad):  # #10
    argv = _argv(suite_inputs, tmp_path, bench_root)
    argv[argv.index("--name") + 1] = bad
    with pytest.raises(SystemExit, match="name"):
        eval_suite.main(argv)


# ---------------------------------------------------------------- post-R2 fixes (Codex R2 NOT FIXED items)
def test_inputs_are_snapshotted_per_checkpoint(suite_inputs, tmp_path, bench_root, tiny_model_cfg, tiny_adapter, static_meta_table):
    # Codex R2 #2 / NEW-P0: a watcher must not record start-up digests for inputs replaced later
    import shutil

    pool = tmp_path / "pool"
    shutil.copytree(suite_inputs["pool"], pool)
    bench = tmp_path / "bench"
    shutil.copytree(bench_root / "data" / "eval", bench / "data" / "eval")
    inp = {**suite_inputs, "pool": pool}
    argv = _argv(inp, tmp_path / "out", bench)
    argv[argv.index("--r1-tiers") + 1] = "T0"
    argv[argv.index("--r1-games") + 1] = "8"
    argv[argv.index("--r3-tables") + 1] = "2"
    args = eval_suite.build_parser().parse_args(argv)
    suite = eval_suite._Suite(args, eval_suite._Stop())
    assert suite.run_one(inp["cand"], "first") == 0
    _tiny_ckpt(pool / "L-575.pt", replace(tiny_model_cfg, d_model=48, d_ff=96), tiny_adapter, static_meta_table, 77)
    with open(bench / "data" / "eval" / "labels.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    assert suite.run_one(inp["cand"], "second") == 0
    c1 = json.loads((tmp_path / "out" / "first" / "summary.json").read_text(encoding="utf-8"))["config"]
    c2 = json.loads((tmp_path / "out" / "second" / "summary.json").read_text(encoding="utf-8"))["config"]
    assert c1["r3_pool"]["L-575"] != c2["r3_pool"]["L-575"] and c1["bench_sha256"] != c2["bench_sha256"]


def test_library_swapped_during_last_chunk_is_not_committed(suite_inputs, tmp_path, bench_root, monkeypatch):  # R2 #8
    lib = tmp_path / "lib.jsonl.gz"
    lib.write_bytes(suite_inputs["lib"].read_bytes())
    real = eval_suite.evaluate_r1

    def _swap(*a, **k):
        res = real(*a, **k)
        save_library(lib, collect_entries(n_games=1, seed_base=7_400_000, threads=1), {"split": "exam"})
        return res

    monkeypatch.setattr(eval_suite, "evaluate_r1", _swap)
    argv = _argv({**suite_inputs, "lib": lib}, tmp_path / "out", bench_root)
    argv[argv.index("--r1-tiers") + 1] = "T1"
    argv[argv.index("--r1-games") + 1] = "8"
    with pytest.raises(SystemExit, match="changed"):
        eval_suite.main(argv)
    parts = tmp_path / "out" / "cand" / ".parts" / "r1_T1_sample"
    assert not (parts / "chunk_0000.json").exists() and not (tmp_path / "out" / "cand" / "r1_T1_sample.json").exists()


def test_sha_cache_sees_replacement_with_same_size_and_mtime(tmp_path):  # R2 #7
    import os

    p = tmp_path / "x.pt"
    p.write_bytes(b"a" * 64)
    st = p.stat()
    h1 = eval_suite._sha256(p)
    tmp = tmp_path / "y.pt"
    tmp.write_bytes(b"b" * 64)
    os.replace(tmp, p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert eval_suite._sha256(p) != h1


def test_progress_keeps_records_after_a_bad_middle_line(tmp_path):  # R2 #5
    p = tmp_path / "progress.jsonl"
    p.write_text('{"id": "a"}\ngarbage\n{"id": "b"}\n{"id": "c"', encoding="utf-8")
    assert [r["id"] for r in eval_suite._load_progress(p)] == ["a", "b"]
    assert p.read_text(encoding="utf-8") == '{"id": "a"}\ngarbage\n{"id": "b"}\n'


def test_curves_file_without_curve_source_is_refused(suite_inputs, tmp_path, bench_root):
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"curves": {"T1": {"1": 5.0}}}), encoding="utf-8")
    argv = _argv({**suite_inputs, "curves": bad}, tmp_path / "out", bench_root)
    with pytest.raises(SystemExit, match="curve_source"):
        eval_suite.main(argv)


# ---------------------------------------------------------------- parallel sharded watch (--step-stride, --shard-index/--shard-total)
def test_watch_step_stride_and_sharding_partition_disjoint_complete(
    tmp_path, tiny_model_cfg, tiny_adapter, static_meta_table
):
    ck = tmp_path / "run" / "checkpoints"
    ck.mkdir(parents=True)
    all_steps = [25, 50, 75, 100, 125, 150, 175, 200]
    for step in all_steps:
        _tiny_ckpt(ck / f"slim_step_{step:08d}.pt", tiny_model_cfg, tiny_adapter, static_meta_table, step)

    # Pure partitioning helper: stride=50 -> stable step-based assignment, disjoint complete union
    s0 = [s for s, _, _ in eval_suite.select_watch_checkpoints(ck, step_stride=50, shard_index=0, shard_total=2)]
    s1 = [s for s, _, _ in eval_suite.select_watch_checkpoints(ck, step_stride=50, shard_index=1, shard_total=2)]
    assert s0 == [50, 150] and s1 == [100, 200]

    # Codex R1 P1 #1: Shard ownership MUST remain invariant if earlier checkpoints are pruned or added!
    s25_full = [
        [s for s, _, _ in eval_suite.select_watch_checkpoints(ck, step_stride=25, shard_index=idx, shard_total=4)]
        for idx in range(4)
    ]
    assert s25_full == [[25, 125], [50, 150], [75, 175], [100, 200]]

    # Stride=0 across 4 shards is also disjoint complete union of all 8 steps
    shard_steps_s0 = [
        [s for s, _, _ in eval_suite.select_watch_checkpoints(ck, step_stride=0, shard_index=idx, shard_total=4)]
        for idx in range(4)
    ]
    flat = [s for grp in shard_steps_s0 for s in grp]
    assert len(flat) == len(all_steps) and sorted(flat) == all_steps

    # Simulate pruning step 25: remaining checkpoints MUST keep the EXACT same shard owner (both stride=25 and stride=0)
    pruned_ck = tmp_path / "run_pruned" / "checkpoints"
    pruned_ck.mkdir(parents=True)
    for step in all_steps[1:]:  # 25 pruned
        _tiny_ckpt(pruned_ck / f"slim_step_{step:08d}.pt", tiny_model_cfg, tiny_adapter, static_meta_table, step)
    for stride, before in ((25, s25_full), (0, shard_steps_s0)):
        after = [
            [s for s, _, _ in eval_suite.select_watch_checkpoints(pruned_ck, step_stride=stride, shard_index=idx, shard_total=4)]
            for idx in range(4)
        ]
        assert after == [[s for s in grp if s != 25] for grp in before]

    # End-to-end watch with --step-stride 50 and 2 shards evaluates only assigned checkpoints
    out_dir = tmp_path / "evals"
    base_argv = [
        "--watch", str(ck), "--every-slim", "--name", "runS", "--out", str(out_dir), "--seedset", "smoke",
        "--r1-tiers", "T0", "--r1-games", "4", "--r1-chunk", "4", "--r2", "", "--decoding", "greedy",
        "--threads", "1", "--device", "cpu", "--max-polls", "1", "--step-stride", "50", "--shard-total", "2",
    ]
    assert eval_suite.main([*base_argv, "--shard-index", "0"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == ["runS_step00000050", "runS_step00000150"]

    assert eval_suite.main([*base_argv, "--shard-index", "1"]) == 0
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "runS_step00000050",
        "runS_step00000100",
        "runS_step00000150",
        "runS_step00000200",
    ]

    # Single-worker re-run with defaults (shard-total=1) skips already-complete checkpoints without config mismatch
    single_argv = [
        "--watch", str(ck), "--every-slim", "--name", "runS", "--out", str(out_dir), "--seedset", "smoke",
        "--r1-tiers", "T0", "--r1-games", "4", "--r1-chunk", "4", "--r2", "", "--decoding", "greedy",
        "--threads", "1", "--device", "cpu", "--max-polls", "1", "--step-stride", "50",
    ]
    mtimes = {
        p.name: (p / "summary.json").stat().st_mtime_ns
        for p in out_dir.iterdir()
    }
    assert eval_suite.main(single_argv) == 0
    assert {p.name: (p / "summary.json").stat().st_mtime_ns for p in out_dir.iterdir()} == mtimes


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--step-stride", "-1"],
        ["--shard-total", "0"],
        ["--shard-total", "-2"],
        ["--shard-total", "4", "--shard-index", "-1"],
        ["--shard-total", "4", "--shard-index", "4"],
        ["--shard-total", "1", "--shard-index", "1"],
    ],
)
def test_watch_invalid_stride_or_shard_args_rejected(tmp_path, extra_args):
    ck = tmp_path / "ckpts"
    ck.mkdir()
    argv = [
        "--watch", str(ck), "--every-slim", "--name", "runBad", "--out", str(tmp_path / "out"),
        "--seedset", "smoke", "--r1-tiers", "T0", "--r1-games", "4", "--r2", "", "--decoding", "greedy",
        "--max-polls", "1", *extra_args,
    ]
    with pytest.raises(SystemExit, match="step-stride|shard"):
        eval_suite.main(argv)


def test_allow_add_subtasks_backfills_r2_without_rerunning_r1_and_blocks_non_additive_changes(
    suite_inputs, tmp_path, bench_root
):
    out_dir = tmp_path / "backfill_out"
    base_quick = [
        "--ckpt", str(suite_inputs["cand"]), "--name", "cand_step00000200", "--out", str(out_dir),
        "--seedset", "smoke", "--r1-tiers", "T0", "--r1-games", "4", "--r1-chunk", "4",
        "--r2", "", "--r2-max-per-scenario", "1", "--bench-root", str(bench_root),
        "--decoding", "sample", "--threads", "1", "--device", "cpu",
    ]
    assert eval_suite.main(base_quick) == 0
    d = out_dir / "cand_step00000200"
    r1_file = d / "r1_T0_sample.json"
    r1_mtime_before = r1_file.stat().st_mtime_ns
    assert not (d / "r2_network.json").exists()

    # 1. Default mode (without --allow-add-subtasks) MUST still reject adding --r2 network
    with_r2 = [
        "--ckpt", str(suite_inputs["cand"]), "--name", "cand_step00000200", "--out", str(out_dir),
        "--seedset", "smoke", "--r1-tiers", "T0", "--r1-games", "4", "--r1-chunk", "4",
        "--r2", "network", "--r2-max-per-scenario", "1", "--bench-root", str(bench_root),
        "--decoding", "sample", "--threads", "1", "--device", "cpu",
    ]
    with pytest.raises(SystemExit, match="different config"):
        eval_suite.main(with_r2)

    # 2. With --allow-add-subtasks, adding --r2 network skips already-completed R1 and runs only R2
    assert eval_suite.main([*with_r2, "--allow-add-subtasks"]) == 0
    assert r1_file.stat().st_mtime_ns == r1_mtime_before
    assert (d / "r2_network.json").exists()
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    assert summ["status"] == "complete"
    assert set(summ["completed"]) == {"r1_T0_sample", "r2_network"}
    assert summ["config"]["r2"] == ["network"]

    # 3. Non-additive changes (e.g. changing r1_games or dropping r2) MUST still be rejected even with --allow-add-subtasks
    bad_games = [
        "--ckpt", str(suite_inputs["cand"]), "--name", "cand_step00000200", "--out", str(out_dir),
        "--seedset", "smoke", "--r1-tiers", "T0", "--r1-games", "8", "--r1-chunk", "4",
        "--r2", "network", "--r2-max-per-scenario", "1", "--bench-root", str(bench_root),
        "--decoding", "sample", "--threads", "1", "--device", "cpu", "--allow-add-subtasks",
    ]
    with pytest.raises(SystemExit, match="r1_games"):
        eval_suite.main(bad_games)

    drop_r2 = [
        "--ckpt", str(suite_inputs["cand"]), "--name", "cand_step00000200", "--out", str(out_dir),
        "--seedset", "smoke", "--r1-tiers", "T0", "--r1-games", "4", "--r1-chunk", "4",
        "--r2", "", "--r2-max-per-scenario", "1", "--bench-root", str(bench_root),
        "--decoding", "sample", "--threads", "1", "--device", "cpu", "--allow-add-subtasks",
    ]
    with pytest.raises(SystemExit, match="r2|bench_sha256"):
        eval_suite.main(drop_r2)
