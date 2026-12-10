"""Stage 3 Phase 2B unit & integration tests:
1. Multi-knot T1-multiplier curves (`multiplier_knots`) & unscaled policy-snapshot mix (`source: snapshot`).
2. Pre-training realized board-stats audit, snapshot SHA-256 resume guard, and CLI scripts.
3. Double-buffered observation packing in `FixedStepRolloutCollector` (zero-alloc reuse + non-aliasing + exact parity).
4. Gate 1 / Gate 2 YAML configs and `eval_gate_breakout.py` end-to-end smoke test.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from autotavern_rl.env_runner import EnvRunner, taverngym_supports_37_2
from autotavern_rl.episode_buffer import FixedStepRolloutCollector
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.opponent_library import (
    DEFAULT_37_2_LADDER_RATIOS,
    group_by_turn,
    load_library,
    load_tier_curves,
    relative_ladder_curves,
)
from autotavern_rl.ppo_train import TrainConfig, _validate_rust_library, run_training
from autotavern_rl.rust_library import (
    MAX_STAGE3_MULTIPLIER,
    build_multiplier_knots_curve,
    compile_rust_library_spec,
    extrapolate_curve_turns,
    format_rust_rung_mix,
    normalize_rust_rung_mix,
    rust_rung_mix_equal,
    verify_rust_library_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_5tier_curves() -> dict[str, dict[int, float]]:
    fake_entries = [
        {
            "turn": t,
            "board": [],
            "hand": [],
            "tier": 1,
            "source_seed": 1,
            "source_seat": 1,
            "board_stats": int(round(10.0 * (1.25 ** (t - 1)))),
        }
        for t in range(1, 16)
    ]
    lad = relative_ladder_curves(fake_entries, ratios=DEFAULT_37_2_LADDER_RATIOS, max_turn=15, env_preset="37.2")
    return lad["curves"]


# ---------------------------------------------------------------- 1. multiplier_knots & snapshot mix validation
def test_multiplier_knots_and_snapshot_normalization_and_curve_math():
    raw_mix = [
        {"knots": {1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5}, "weight": 0.50},
        {"knots": [[1, 1.5], [6, 1.5], [8, 2.25], [10, 4.75], [15, 10.5]], "weight": 0.25},
        {"source": "snapshot", "weight": 0.25},
    ]
    norm = normalize_rust_rung_mix(raw_mix, max_rung=5.0)
    assert [m["kind"] for m in norm] == ["multiplier_knots", "multiplier_knots", "snapshot"]
    assert sum(m["weight"] for m in norm) == pytest.approx(1.0)
    # Round-trip normalization (including JSON string turn keys & [1, 9] float tolerance)
    norm2 = normalize_rust_rung_mix(norm, max_rung=5.0)
    assert rust_rung_mix_equal(norm, norm2)
    fmt = format_rust_rung_mix(norm)
    assert fmt is not None and "knots(T1:1.0x" in fmt and "snapshot:0.250000" in fmt

    # Exact multiplier_knots curve interpolation & late extrapolation
    curves = _fake_5tier_curves()
    t1_ext = extrapolate_curve_turns(curves["T1"], target_max_turn=20)
    kc = build_multiplier_knots_curve(
        curves,
        knots={1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5},
        target_max_turn=20,
    )
    assert kc[1] == pytest.approx(t1_ext[1] * 1.0)
    assert kc[6] == pytest.approx(t1_ext[6] * 1.0)
    assert kc[7] == pytest.approx(t1_ext[7] * 1.375)  # midpoint between 1.0 and 1.75
    assert kc[9] == pytest.approx(t1_ext[9] * 3.5)    # midpoint between 1.75 and 5.25
    assert kc[10] == pytest.approx(t1_ext[10] * 5.25)
    assert kc[12] == pytest.approx(t1_ext[12] * (5.25 + 2.0 / 5.0 * (11.5 - 5.25)))
    assert kc[15] == pytest.approx(t1_ext[15] * 11.5)
    for t in range(16, 21):
        assert kc[t] == pytest.approx(t1_ext[t] * 11.5)

    # Validation guards
    with pytest.raises(ValueError, match="exceeds.*late"):
        _validate_rust_library(
            {"late": 12, "rung_mix": [{"knots": {1: 1.0, 15: 10.0}, "weight": 1.0}]},
            controlled=(0,),
        )
    with pytest.raises(ValueError, match="exceeds target_max_turn/late"):
        build_multiplier_knots_curve(curves, knots={1: 1.0, 22: 5.0}, target_max_turn=20)
    with pytest.raises(ValueError, match=str(MAX_STAGE3_MULTIPLIER)):
        normalize_rust_rung_mix([{"knots": {1: 1.0, 15: MAX_STAGE3_MULTIPLIER + 1.0}, "weight": 1.0}])
    with pytest.raises(ValueError, match="duplicate snapshot"):
        normalize_rust_rung_mix([{"source": "snapshot", "weight": 0.5}, {"kind": "snapshot", "weight": 0.5}])
    with pytest.raises(ValueError, match="cannot mix keys"):
        normalize_rust_rung_mix([{"rung": 2.0, "knots": {1: 1.0}, "weight": 1.0}])
    # P2 #3: tiny positive multiplier that rounds to 0.0 must be rejected
    with pytest.raises(ValueError, match="1e-6"):
        normalize_rust_rung_mix([{"knots": {1: 1e-8}, "weight": 1.0}])


# ---------------------------------------------------------------- 2. Double-buffered observation pack reuse
def test_fixed_step_double_buffered_obs_pack_non_aliasing_and_exact_parity(tiny_model, tiny_adapter):
    # Default reuse_obs_buffers=False keeps b1, b2, b3 completely independent
    runner_safe = EnvRunner(n_games=2, seed=303, threads=1, controlled=(0,))
    col_safe = FixedStepRolloutCollector(runner_safe, controlled=(0,))
    s1 = col_safe.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=4, device=torch.device("cpu"))
    s1_f = s1.features.copy()
    s2 = col_safe.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=4, device=torch.device("cpu"))
    s3 = col_safe.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=4, device=torch.device("cpu"))
    assert s1 is not None and s2 is not None and s3 is not None
    assert not np.shares_memory(s1.features, s3.features)
    assert np.array_equal(s1.features, s1_f)

    # Explicit reuse_obs_buffers=True (used by ppo_train) double-buffers & reuses slot 0 on call 3
    runner = EnvRunner(n_games=2, seed=303, threads=1, controlled=(0,))
    col = FixedStepRolloutCollector(runner, controlled=(0,), reuse_obs_buffers=True)

    b1 = col.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=8, device=torch.device("cpu"))
    assert b1 is not None
    b1_f_copy = b1.features.copy()
    b1_c_copy = b1.cards.copy()
    b1_m_copy = b1.action_mask.copy()

    b2 = col.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=8, device=torch.device("cpu"))
    assert b2 is not None
    # Double buffer guarantees b1 and b2 do NOT share memory and b1 is untouched by collecting b2
    assert not np.shares_memory(b1.features, b2.features)
    assert not np.shares_memory(b1.cards, b2.cards)
    assert not np.shares_memory(b1.action_mask, b2.action_mask)
    assert np.array_equal(b1.features, b1_f_copy)
    assert np.array_equal(b1.cards, b1_c_copy)
    assert np.array_equal(b1.action_mask, b1_m_copy)

    # 3rd collect reuses slot 0 pre-allocated buffer (zero new large allocation!)
    buf0_before = col._pack_bufs[0]
    assert buf0_before is not None
    b3 = col.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=8, device=torch.device("cpu"))
    assert b3 is not None
    assert col._pack_bufs[0] is buf0_before
    assert np.shares_memory(b3.features, buf0_before[0])
    assert np.shares_memory(b3.cards, buf0_before[1])
    assert np.shares_memory(b3.action_mask, buf0_before[2])

    # Exact bit-for-bit parity against plain np.concatenate on synthetic chunks
    f_chunks = [np.arange(12, dtype=np.float32).reshape(3, 4), np.arange(20, 28, dtype=np.float32).reshape(2, 4)]
    c_chunks = [np.arange(6, dtype=np.int32).reshape(3, 2), np.arange(10, 14, dtype=np.int32).reshape(2, 2)]
    m_chunks = [np.ones((3, 5), dtype=bool), np.zeros((2, 5), dtype=bool)]
    pf, pc, pm = col._pack_obs_into_buffer(f_chunks, c_chunks, m_chunks, capacity_hint=10)
    assert np.array_equal(pf, np.concatenate(f_chunks, axis=0))
    assert np.array_equal(pc, np.concatenate(c_chunks, axis=0))
    assert np.array_equal(pm, np.concatenate(m_chunks, axis=0))


# ---------------------------------------------------------------- 3. Live 37.2 snapshot collector, train/resume, & gate eval
@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_phase2b_snapshot_collector_train_resume_and_gate_breakout_eval(
    tmp_path: Path, tiny_model_cfg, tiny_adapter, static_meta_table
):
    build_lib = _load_script("build_stage3_lib_p2b_test", "scripts/build_stage3_library.py")
    collect_snap = _load_script("collect_policy_lib_p2b_test", "scripts/collect_policy_library.py")
    eval_gate = _load_script("eval_gate_breakout_p2b_test", "scripts/eval_gate_breakout.py")

    lib_dir = tmp_path / "lib"
    build_lib.build_stage3_library(
        out_dir=lib_dir,
        train_bot_games=2,
        train_bot_seed_base=9_120_000,
        exam_bot_games=2,
        exam_bot_seed_base=9_620_000,
        verify_pool_size=16,
        threads=2,
    )
    train_lib = lib_dir / "s3_train_37_2.jsonl.gz"
    exam_lib = lib_dir / "s3_exam_37_2.jsonl.gz"
    curves_p = lib_dir / "curves_37_2_bot_relative.json"

    # Save a tiny 37.2 policy checkpoint to collect snapshots from
    text = np.zeros((static_meta_table.shape[0], tiny_model_cfg.text_emb_dim), dtype=np.float32)
    m = EntityTransformerPolicy(tiny_model_cfg, tiny_adapter.dims, static_meta_table, text)
    ckpt_p = tmp_path / "armB_tiny.pt"
    torch.save({"model": m.state_dict(), "model_cfg": asdict(tiny_model_cfg), "meta": {}}, ckpt_p)

    snap_train = tmp_path / "armB_snap_train.jsonl.gz"
    snap_dev = tmp_path / "armB_snap_dev.jsonl.gz"
    res = collect_snap.build_policy_snapshot_library(
        ckpt_paths=[ckpt_p],
        out_path=snap_train,
        n_games=2,
        seed_base=8_100_000,
        dev_out_path=snap_dev,
        dev_games=2,
        dev_seed_base=8_200_000,
        max_turn=10,
        threads=2,
        device="cpu",
        preset="37.2",
    )
    assert res["train_entries"] > 0 and res["dev_entries"] > 0
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        collect_snap.build_policy_snapshot_library(
            ckpt_paths=[ckpt_p], out_path=snap_train, n_games=1, seed_base=8_100_000, device="cpu", preset="37.2"
        )

    # Compile & verify exact Gate 1 mix (50% Curve A + 25% Curve B + 25% snapshot)
    tr_entries, _ = load_library(train_lib)
    sn_entries, _ = load_library(snap_train)
    curves, _ = load_tier_curves(curves_p)
    gate1_mix = [
        {"knots": {1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5}, "weight": 0.50},
        {"knots": {1: 1.5, 6: 1.5, 8: 2.25, 10: 4.75, 15: 10.5}, "weight": 0.25},
        {"source": "snapshot", "weight": 0.25},
    ]
    spec, cstats = compile_rust_library_spec(
        group_by_turn(tr_entries),
        curves,
        seats=[1, 2, 3, 4, 5, 6, 7],
        rung_mix=gate1_mix,
        pool_size_per_round=24,
        late=20,
        extras=True,
        snapshot_entries_by_turn=group_by_turn(sn_entries),
    )
    assert cstats["snapshot_n"] > 0 and cstats["scale_n"] > 0
    assert "10" in cstats["realized_board_stats"] and "15" in cstats["realized_board_stats"]
    one_bits = struct.unpack("<Q", struct.pack("<d", 1.0))[0]
    for pool in spec["pools"]:
        assert pool["cum_bits"][-1] == one_bits
    vrep = verify_rust_library_spec(spec, preset="37.2", controlled=(0,), check_steps=4, fail_on_dropped=True)
    assert vrep["lib_errors"] == 0 and vrep["dropped_trinkets"] == 0 and vrep["dropped_secrets"] == 0

    # Train 1 iter + resume + snapshot SHA-256 tamper rejection
    tcfg = TrainConfig(
        seed=342,
        mode="bots",
        n_games_per_rank=4,
        threads_per_rank=2,
        total_iterations=1,
        minibatch_size=32,
        micro_batch_size=16,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        dashboard_every_iters=0,
        slim_every_iters=0,
        watchdog_enabled=False,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        env_preset="37.2",
        rollout_mode="fixed_step",
        rollout_steps=8,
        rust_library={
            "seats": [1, 2, 3, 4, 5, 6, 7],
            "rung_mix": gate1_mix,
            "max_rung": 5.0,
            "pool_size_per_round": 24,
            "late": 20,
            "extras": True,
        },
        placement_reward={"scheme": "first_place_mild", "start_decisions": 0, "end_decisions": 0, "standardize": True},
    )
    # P1 #7 & #2 guards on collect_policy_library
    with pytest.raises(ValueError, match="distinct files"):
        collect_snap.build_policy_snapshot_library(
            ckpt_paths=[ckpt_p],
            out_path=tmp_path / "same.jsonl.gz",
            dev_out_path=tmp_path / "same.jsonl.gz",
            dev_games=1,
            n_games=1,
            seed_base=8_100_000,
            device="cpu",
            preset="37.2",
        )
    with pytest.raises(ValueError, match="reserved SEEDSET_ACCEPT"):
        collect_snap.build_policy_snapshot_library(
            ckpt_paths=[ckpt_p],
            out_path=tmp_path / "bad_seed.jsonl.gz",
            n_games=1,
            seed_base=30_000,
            device="cpu",
            preset="37.2",
        )
    # P1 #8: duplicate basenames disambiguated without losing SHA keys
    dup_keys = collect_snap._canonical_ckpt_keys([tmp_path / "run_a" / "slim.pt", tmp_path / "run_b" / "slim.pt"])
    assert len(set(dup_keys)) == 2 and dup_keys == ["run_a/slim.pt", "run_b/slim.pt"]

    # Missing snapshot_library_path fails fast
    with pytest.raises(ValueError, match="snapshot-library"):
        run_training(tiny_model_cfg, tcfg, tmp_path / "fail_no_snap", device_override="cpu", library_path=train_lib, curves_path=curves_p)
    # P1 #3: passing main bot library as --snapshot-library fails fast
    with pytest.raises(ValueError, match="distinct from"):
        run_training(
            tiny_model_cfg,
            tcfg,
            tmp_path / "fail_bot_as_snap",
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
            snapshot_library_path=train_lib,
        )
    # Even a copy of a non-policy_snapshot library is rejected
    bot_copy = tmp_path / "bot_copy.jsonl.gz"
    bot_copy.write_bytes(train_lib.read_bytes())
    with pytest.raises(ValueError, match="identical SHA-256"):
        run_training(
            tiny_model_cfg,
            tcfg,
            tmp_path / "fail_bot_copy_as_snap",
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
            snapshot_library_path=bot_copy,
        )

    run_dir = tmp_path / "run_p2b"
    run_training(
        tiny_model_cfg,
        tcfg,
        run_dir,
        device_override="cpu",
        library_path=train_lib,
        curves_path=curves_p,
        snapshot_library_path=snap_train,
    )
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["extra"]["snapshot_library_name"] == snap_train.name
    assert len(man["extra"]["snapshot_library_sha256"]) == 64

    # Matching resume succeeds
    good_res = TrainConfig(**{**asdict(tcfg), "total_iterations": 2})
    run_training(
        tiny_model_cfg,
        good_res,
        run_dir,
        resume=True,
        device_override="cpu",
        library_path=train_lib,
        curves_path=curves_p,
        snapshot_library_path=snap_train,
    )
    # Swapping snapshot library across --resume fails fast (snapshot_library_sha256 changed in fingerprint)
    snap_alt = tmp_path / "armB_snap_alt.jsonl.gz"
    collect_snap.build_policy_snapshot_library(
        ckpt_paths=[ckpt_p], out_path=snap_alt, n_games=1, seed_base=8_300_000, max_turn=5, threads=1, device="cpu", preset="37.2"
    )
    bad_res = TrainConfig(**{**asdict(tcfg), "total_iterations": 3})
    with pytest.raises(ValueError, match="snapshot_library_sha256"):
        run_training(
            tiny_model_cfg,
            bad_res,
            run_dir,
            resume=True,
            device_override="cpu",
            library_path=train_lib,
            curves_path=curves_p,
            snapshot_library_path=snap_alt,
        )

    # P0 #1: --out colliding with an input checkpoint/library must fail BEFORE touching it
    orig_ckpt_bytes = ckpt_p.read_bytes()
    with pytest.raises(ValueError, match="Refusing to overwrite input"):
        eval_gate.main(
            [
                "--ckpt", f"base={ckpt_p}",
                "--exam-library", str(exam_lib),
                "--curves", str(curves_p),
                "--out", str(ckpt_p),
            ]
        )
    assert ckpt_p.read_bytes() == orig_ckpt_bytes

    # P1 #8: duplicate --ckpt labels rejected
    with pytest.raises(ValueError, match="Duplicate --ckpt label"):
        eval_gate.main(
            [
                "--ckpt", f"same={ckpt_p}",
                "--ckpt", f"same={ckpt_p}",
                "--exam-library", str(exam_lib),
                "--curves", str(curves_p),
                "--out", str(tmp_path / "dup_lbl.json"),
            ]
        )

    # P1 #2: train split rejected for --exam-library & --snapshot-eval-library, reserved seed rejected
    with pytest.raises(ValueError, match="split='exam'"):
        eval_gate.main(
            [
                "--ckpt", f"base={ckpt_p}",
                "--exam-library", str(train_lib),
                "--curves", str(curves_p),
                "--out", str(tmp_path / "bad_ex.json"),
            ]
        )
    with pytest.raises(ValueError, match="split='exam'"):
        eval_gate.main(
            [
                "--ckpt", f"base={ckpt_p}",
                "--exam-library", str(exam_lib),
                "--curves", str(curves_p),
                "--snapshot-eval-library", str(snap_train),
                "--out", str(tmp_path / "bad_snap.json"),
            ]
        )
    with pytest.raises(ValueError, match="reserved frozen exam range SEEDSET_ACCEPT"):
        eval_gate.main(
            [
                "--ckpt", f"base={ckpt_p}",
                "--exam-library", str(exam_lib),
                "--curves", str(curves_p),
                "--seed-base", "30000",
                "--n-games", "2",
                "--out", str(tmp_path / "bad_seed.json"),
            ]
        )

    # P1 #4: verified high-tier shop minion classifier (positive & negative catalog ground truth)
    import taverngym as _tg

    hi_cids = eval_gate._non_timewarp_high_tier_cids(min_tier=4, max_tier=6)
    cat_by_id = {c["id"]: c for c in json.loads(_tg.catalog_json())}
    assert cat_by_id["BG20_104"]["cid"] in hi_cids      # Bonker (T4 in_pool shop minion)
    assert cat_by_id["BG20_104_G"]["cid"] in hi_cids    # Golden Bonker (golden of in_pool T4 minion)
    assert cat_by_id["BG22_402"]["cid"] in hi_cids      # Mantid Queen (T6 in_pool shop minion)
    assert cat_by_id["BG34_Giant_006"]["cid"] not in hi_cids  # Timewarped Molten Rock (T5 Timewarp)
    assert cat_by_id["BG21_HERO_030t"]["cid"] not in hi_cids  # Token (T1, not in_pool)
    assert cat_by_id["BG20_100"]["cid"] not in hi_cids  # T1 shop minion
    assert all(
        c["cid"] not in hi_cids
        for c in cat_by_id.values()
        if int(c.get("tier") or 0) >= 7 or c.get("kind") != "minion"
    )

    # P1 #1: chunk-size invariance under decoding="sample" (chunk=1 vs chunk=2 bit-identical!)
    ex_entries, _ = load_library(exam_lib)
    steep_spec, _ = compile_rust_library_spec(
        group_by_turn(ex_entries),
        curves,
        seats=[1, 2, 3, 4, 5, 6, 7],
        rung_mix=[{"knots": eval_gate.DEFAULT_STEEP_KNOTS, "weight": 1.0}],
        pool_size_per_round=16,
        late=20,
        extras=True,
        compile_seed=777_001,
    )
    r_c1 = eval_gate.evaluate_checkpoint_on_spec(
        ckpt_p, steep_spec, n_games=2, seed_base=5_500_000, chunk_size=1, decoding="sample", threads=1, device="cpu"
    )
    r_c2 = eval_gate.evaluate_checkpoint_on_spec(
        ckpt_p, steep_spec, n_games=2, seed_base=5_500_000, chunk_size=2, decoding="sample", threads=2, device="cpu"
    )
    assert r_c1["placements"] == r_c2["placements"]
    assert r_c1["turns"] == r_c2["turns"]
    assert r_c1["upgrade_legal_count"] == r_c2["upgrade_legal_count"]
    assert r_c1["upgrade_chosen_count"] == r_c2["upgrade_chosen_count"]
    assert r_c1["upgrade_prob_quantiles"] == r_c2["upgrade_prob_quantiles"]

    # Gate breakout eval smoke test (steep_curve_A + snapshot_dev)
    eval_out = tmp_path / "gate_eval.json"
    rc = eval_gate.main(
        [
            "--ckpt", f"base={ckpt_p}",
            "--ckpt", f"cand={ckpt_p}",
            "--exam-library", str(exam_lib),
            "--curves", str(curves_p),
            "--snapshot-eval-library", str(snap_dev),
            "--n-games", "2",
            "--chunk", "2",
            "--decoding", "sample",
            "--threads", "2",
            "--device", "cpu",
            "--out", str(eval_out),
        ]
    )
    assert rc == 0
    rep = json.loads(eval_out.read_text(encoding="utf-8"))
    assert set(rep["suites"].keys()) == {"steep_curve_A", "snapshot_dev"}
    for sdoc in rep["suites"].values():
        assert "base" in sdoc["results"] and "cand" in sdoc["results"]
        assert "cand_minus_base" in sdoc["paired_placement_diffs"]
        assert "n_tier4_shop_active" in sdoc["results"]["cand"]
        assert "upgrade_prob_quantiles" in sdoc["results"]["cand"]


# ---------------------------------------------------------------- 4. Phase 2B YAML configs validation
def test_stage3_phase2b_yaml_configs_valid_and_clean():
    for name, expected_iters, expected_knots_w, expected_snap_w, expected_const_w in (
        ("ppo_stage3_phase2b_gate1.yaml", 100, 0.75, 0.25, 0.0),
        ("ppo_stage3_phase2b_gate2_pressure.yaml", 100, 0.50, 0.25, 0.25),
        ("ppo_stage3_phase2b_main_paper18m.yaml", 1400, 0.75, 0.25, 0.0),
    ):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / name)
        cfg.check_reserved()
        assert cfg.env_preset == "37.2"
        assert cfg.rollout_mode == "fixed_step"
        assert cfg.total_iterations == expected_iters
        assert cfg.allow_tf32 is True
        assert cfg.entropy_coef == pytest.approx(0.002)
        assert cfg.placement_reward["scheme"] == "first_place_mild"
        assert cfg.placement_reward["start_decisions"] == 0
        assert cfg.placement_reward["end_decisions"] == 0

        rlib = _validate_rust_library(cfg.rust_library, controlled=(0,))
        assert rlib is not None
        rm = rlib["rung_mix"]
        assert sum(x["weight"] for x in rm if x["kind"] == "multiplier_knots") == pytest.approx(expected_knots_w)
        assert sum(x["weight"] for x in rm if x["kind"] == "snapshot") == pytest.approx(expected_snap_w)
        assert sum(x["weight"] for x in rm if x["kind"] == "const") == pytest.approx(expected_const_w)

        assert isinstance(cfg.task_brief, dict)
        for key in ("tag", "what", "why", "watch"):
            val = cfg.task_brief[key]
            assert len(val) >= 6
            assert "~" not in val
            assert ":\\" not in val and "/home/" not in val

    main_cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage3_phase2b_main_paper18m.yaml")
    assert main_cfg.lr_decay_start_iter == 800
    assert main_cfg.lr_min == pytest.approx(3.0e-5)
    assert main_cfg.slim_every_iters == 200
    assert main_cfg.keep_slim == 10

    # Phase 2C Route A paired 350-iter A/B + 800-iter --resume extension configs
    for ab_name, ext_name, expected_n_knots in (
        ("ppo_stage3_phase2c_ab350_ctrl.yaml", "ppo_stage3_phase2c_ext800_ctrl.yaml", 2),
        ("ppo_stage3_phase2c_ab350_tempo.yaml", "ppo_stage3_phase2c_ext800_tempo.yaml", 3),
    ):
        ab = TrainConfig.from_yaml(REPO_ROOT / "configs" / ab_name)
        ext = TrainConfig.from_yaml(REPO_ROOT / "configs" / ext_name)
        for c, iters in ((ab, 350), (ext, 800)):
            c.check_reserved()
            assert c.env_preset == "37.2"
            assert c.rollout_mode == "fixed_step"
            assert c.total_iterations == iters
            assert c.seed == 642
            assert c.lr == pytest.approx(6.0e-5)
            assert c.target_kl == pytest.approx(0.015)
            assert c.kl_abort_mult == pytest.approx(2.0)
            assert c.minibatch_size == 32768
            assert c.epochs == 1
            assert c.entropy_coef == pytest.approx(0.002)
            assert isinstance(c.task_brief, dict)
            for key in ("tag", "what", "why", "watch"):
                val = c.task_brief[key]
                assert len(val) >= 6 and "~" not in val and ":\\" not in val and "/home/" not in val
        r_ab = _validate_rust_library(ab.rust_library, controlled=(0,))
        r_ext = _validate_rust_library(ext.rust_library, controlled=(0,))
        assert r_ab is not None and r_ext is not None
        assert rust_rung_mix_equal(r_ab["rung_mix"], r_ext["rung_mix"])
        assert sum(1 for x in r_ab["rung_mix"] if x["kind"] == "multiplier_knots") == expected_n_knots
        assert sum(x["weight"] for x in r_ab["rung_mix"] if x["kind"] == "multiplier_knots") == pytest.approx(0.75)
        assert sum(x["weight"] for x in r_ab["rung_mix"] if x["kind"] == "snapshot") == pytest.approx(0.25)
        assert ab.placement_reward == ext.placement_reward
        assert ext.lr_decay_start_iter == 500
        assert ext.lr_min == pytest.approx(2.5e-5)


def test_eval_gate_breakout_auto_vps_push_resolution(tmp_path: Path):
    eval_gate = _load_script("eval_gate_push_test", "scripts/eval_gate_breakout.py")
    p_under_runs = tmp_path / "runs" / "s3_phase2b_gate2" / "gate2_breakout_eval.json"
    p_nested = tmp_path / "runs" / "s3_phase2b_gate2" / "diagnose" / "gate2_breakout_eval.json"
    p_other = tmp_path / "scratch" / "gate2_breakout_eval.json"

    assert eval_gate._resolve_push_run("auto", p_under_runs) == "s3_phase2b_gate2"
    assert eval_gate._resolve_push_run("auto", p_nested) == "s3_phase2b_gate2"
    assert eval_gate._resolve_push_run("auto", p_other) is None
    assert eval_gate._resolve_push_run("none", p_under_runs) is None
    assert eval_gate._resolve_push_run("", p_under_runs) is None
    assert eval_gate._resolve_push_run("explicit_run", p_other) == "explicit_run"


def test_stage3_phase2d_early_bridge_configs_and_curve_math():
    """Verify Phase 2D 100-iter gate & 1300-iter overnight --resume configs + exact A/T4 midpoint bridge math."""
    for gate_name, ext_name, expected_n_knots in (
        ("ppo_stage3_phase2d_gate100_ctrl.yaml", "ppo_stage3_phase2d_ext1300_ctrl.yaml", 2),
        ("ppo_stage3_phase2d_gate100_bridge.yaml", "ppo_stage3_phase2d_ext1300_bridge.yaml", 3),
    ):
        g = TrainConfig.from_yaml(REPO_ROOT / "configs" / gate_name)
        e = TrainConfig.from_yaml(REPO_ROOT / "configs" / ext_name)
        for c, iters in ((g, 100), (e, 1300)):
            c.check_reserved()
            assert c.env_preset == "37.2"
            assert c.rollout_mode == "fixed_step"
            assert c.total_iterations == iters
            assert c.seed == 742
            assert c.lr == pytest.approx(1.0e-4)
            assert c.lr_warmup_iters == 10
            assert c.lr_warmup_start == pytest.approx(3.0e-5)
            assert c.target_kl == pytest.approx(0.015)
            assert c.kl_abort_mult == pytest.approx(2.0)
            assert c.minibatch_size == 32768
            assert c.epochs == 1
            assert c.entropy_coef == pytest.approx(0.002)
            assert isinstance(c.task_brief, dict)
            for key in ("tag", "what", "why", "watch"):
                val = c.task_brief[key]
                assert len(val) >= 6 and "~" not in val and ":\\" not in val and "/home/" not in val
        rg = _validate_rust_library(g.rust_library, controlled=(0,))
        re = _validate_rust_library(e.rust_library, controlled=(0,))
        assert rg is not None and re is not None
        assert rust_rung_mix_equal(rg["rung_mix"], re["rung_mix"])
        assert sum(1 for x in rg["rung_mix"] if x["kind"] == "multiplier_knots") == expected_n_knots
        assert sum(x["weight"] for x in rg["rung_mix"] if x["kind"] == "multiplier_knots") == pytest.approx(0.75)
        assert sum(x["weight"] for x in rg["rung_mix"] if x["kind"] == "snapshot") == pytest.approx(0.25)
        assert g.placement_reward == e.placement_reward
        assert e.lr_decay_start_iter == 800
        assert e.lr_min == pytest.approx(3.0e-5)

    # Exact single-variable parity between gate100_ctrl and gate100_bridge (only rung_mix & task_brief differ)
    c_ctrl = asdict(TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage3_phase2d_gate100_ctrl.yaml"))
    c_br = asdict(TrainConfig.from_yaml(REPO_ROOT / "configs" / "ppo_stage3_phase2d_gate100_bridge.yaml"))
    for k in set(c_ctrl) | set(c_br):
        if k in ("rust_library", "task_brief"):
            continue
        assert c_ctrl[k] == c_br[k], f"Phase 2D ctrl vs bridge mismatch on key={k}"

    # Verify exact midpoint bridge math: A + 0.5 * max(0, T4 - A) on T1..T8, zero late dilution on T10..T20
    curves = _fake_5tier_curves()
    curve_a = build_multiplier_knots_curve(
        curves, knots={1: 1.0, 6: 1.0, 8: 1.75, 10: 5.25, 15: 11.5}, target_max_turn=20
    )
    bridge = build_multiplier_knots_curve(
        curves, knots={1: 2.1875, 6: 2.1875, 8: 2.5625, 10: 5.25, 15: 11.5}, target_max_turn=20
    )
    t4_ext = extrapolate_curve_turns(curves["T4"], target_max_turn=20)
    for t in (1, 2, 4, 6, 8):
        assert bridge[t] == pytest.approx(0.5 * (curve_a[t] + t4_ext[t]), rel=1e-5)
    for t in range(10, 21):
        assert bridge[t] == pytest.approx(curve_a[t], rel=1e-6)

