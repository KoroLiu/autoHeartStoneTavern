"""S3-M1b tests: FixedStepRolloutCollector, ActionFilter.reset_slots, env_preset, and Stage 3 benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import taverngym
import torch

from autotavern_rl.action_filter import ActionFilter
from autotavern_rl.env_runner import DEFAULT_PATCH_37_2_PRESET, EnvRunner, taverngym_supports_37_2
from autotavern_rl.episode_buffer import FixedStepRolloutCollector, compute_episode_gae
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training
from autotavern_rl.rust_library import build_rust_library_spec, extract_lib_entry_from_player


def test_action_filter_reset_slots_clears_only_target_slots():
    af = ActionFilter(n_slots=4, move_cap=2, no_refreeze=True, cancel_cap=1, no_immediate_move_undo=True)
    idx_all = np.arange(4, dtype=np.int64)
    feats = np.zeros((4, taverngym.OBS_FLOATS), dtype=np.float32)
    feats[:, 0] = 0.05  # turn 1
    masks = np.ones((4, 245), dtype=bool)
    af.apply(feats, masks, idx_all)
    # Record a move on all 4 slots (Move 0 -> 1 = 196 + 1)
    af.record(idx_all, np.full(4, 197, dtype=np.int64))
    assert np.all(af.moves == 1)
    assert np.all(af.last_move_from == 0)

    af.reset_slots([1, 3])
    assert af.moves.tolist() == [1, 0, 1, 0]
    assert af.cancels.tolist() == [0, 0, 0, 0]
    assert af.last_move_from.tolist() == [0, -1, 0, -1]
    assert af.turn[1] == -1.0 and af.turn[3] == -1.0
    assert af.turn[0] == pytest.approx(0.05)


def test_fixed_step_collector_zero_copy_on_policy_ratio_and_bootstrap(tiny_model, tiny_adapter):
    preset = DEFAULT_PATCH_37_2_PRESET if taverngym_supports_37_2() else None
    runner = EnvRunner(n_games=8, seed=101, threads=2, controlled=(0,), preset=preset)
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    device = torch.device("cpu")

    # Iteration 1: short horizon (20 steps) guarantees mostly horizon-truncated segments with exact V(s_{T+1}) bootstrap
    batch1 = collector.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=20,
        device=device,
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert batch1 is not None
    assert batch1.stats["rollout_mode"] == "fixed_step"
    assert batch1.stats["horizon_truncated_segments"] > 0
    assert batch1.stats["truncated_bootstrap_successor"] > 0
    assert len(batch1.actions) == 8 * 20  # single controlled seat is ready every step
    assert np.isfinite(batch1.returns).all()
    assert np.isfinite(batch1.advantages).all()

    # Zero-copy safety + filtered-mask parity invariant: first-minibatch ratio error MUST be < 1e-4
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-4)
    tcfg = TrainConfig(minibatch_size=64, micro_batch_size=32, epochs=1)
    upd = ppo_update_step(tiny_model, opt, batch1, tiny_adapter, tcfg, device, rank=0, world_size=1)
    assert upd["first_mb_ratio_max_err"] < 1e-4

    # Iteration 2 on the same persistent env advances smoothly and completes full games
    batch2 = collector.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=80,
        device=device,
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert batch2 is not None
    assert batch2.stats["completed_games"] > 0
    assert batch2.stats["truncated_game_rate"] == 0.0
    assert batch2.has_placement.any(), "Completed episodes must have valid placement labels"
    assert (~batch2.has_placement).any(), "Horizon-truncated segments must have has_placement=False"


def test_fixed_step_exact_gae_bootstrap_matches_manual_formula(tiny_model, tiny_adapter):
    """Verify a single-game horizon cutoff computes returns using exact successor V(s_{T+1})."""
    runner = EnvRunner(n_games=1, seed=77, threads=1, controlled=(0,))
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    batch = collector.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=5,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert batch is not None
    assert len(batch.actions) == 5
    assert not batch.has_placement.any()

    # Evaluate V(s_{T+1}) directly on the persistent env's current observation
    obs_next = collector._env.observe()
    b_t = tiny_adapter.encode_batch(obs_next["features"], obs_next["cards"])
    m_t = torch.from_numpy(obs_next["action_mask"])
    tiny_model.eval()
    with torch.no_grad():
        _, v_next_t, _ = tiny_model(b_t, m_t)
    v_next = float(v_next_t.item())

    manual_adv, manual_ret = compute_episode_gae(
        rewards=np.zeros(5, dtype=np.float32),
        values=batch.values,
        bootstrap_value=v_next,
        gamma=1.0,
        gae_lambda=0.995,
    )
    assert np.allclose(batch.advantages, manual_adv, atol=1e-5)
    assert np.allclose(batch.returns, manual_ret, atol=1e-5)


def test_fixed_step_fuse_resets_stuck_game_cleanly(tiny_model, tiny_adapter):
    """Inject an all-zero action_mask on game 0 step 1 and verify fuse truncates + resets only game 0."""
    runner = EnvRunner(n_games=2, seed=202, threads=1, controlled=(0,))
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    collector._ensure_env(tiny_model)
    real_observe = collector._observe
    call_count = {"n": 0}

    def _faulty_observe():
        o = real_observe()
        call_count["n"] += 1
        if call_count["n"] == 2:
            out = {k: v.copy() for k, v in o.items()}
            out["action_mask"][0, :] = False
            return out
        return o

    collector._observe = _faulty_observe  # type: ignore[method-assign]
    # Snapshot healthy game 1 before fuse triggers on game 0
    g1_before = json.loads(collector._env.save(1))["game"]["seed"]
    batch = collector.collect(
        model=tiny_model,
        adapter=tiny_adapter,
        rollout_steps=6,
        device=torch.device("cpu"),
    )
    assert batch is not None
    assert batch.stats["wave_fuse_triggered"] == 1.0
    assert collector._reset_counter == 1
    assert np.isfinite(batch.returns).all()
    # Verify healthy peer game 1 was NOT reset when game 0 tripped the fuse
    assert json.loads(collector._env.save(1))["game"]["seed"] == g1_before


def test_fixed_step_validates_seats_and_enforces_max_episode_steps(tiny_model, tiny_adapter):
    runner_multi = EnvRunner(n_games=2, seed=1, threads=1, controlled=(0, 1))
    with pytest.raises(ValueError, match="distinct controlled seats"):
        FixedStepRolloutCollector(runner_multi, controlled=())
    with pytest.raises(ValueError, match="distinct controlled seats"):
        FixedStepRolloutCollector(runner_multi, controlled=(0, 0))
    with pytest.raises(ValueError, match="distinct controlled seats"):
        FixedStepRolloutCollector(runner_multi, controlled=(8,))

    # Multi-seat mixed / selfplay fixed_step configs are now supported (S3-M3a warmup)
    TrainConfig(rollout_mode="fixed_step", mode="selfplay").check_reserved()
    TrainConfig(rollout_mode="fixed_step", mode="mixed").check_reserved()

    # Cross-iteration max_episode_steps fuse must trigger on persistent game without finishing
    runner = EnvRunner(n_games=2, seed=88, threads=1, controlled=(0,))
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    b1 = collector.collect(
        model=tiny_model, adapter=tiny_adapter, rollout_steps=5, device=torch.device("cpu"), max_episode_steps=8
    )
    assert b1 is not None and b1.stats["wave_fuse_triggered"] == 0.0
    b2 = collector.collect(
        model=tiny_model, adapter=tiny_adapter, rollout_steps=5, device=torch.device("cpu"), max_episode_steps=8
    )
    assert b2 is not None and b2.stats["wave_fuse_triggered"] >= 1.0
    assert collector._reset_counter >= 1


@pytest.mark.skipif(not taverngym_supports_37_2(), reason="Requires taverngym-37.2 engine")
def test_fixed_step_collector_with_rust_native_library_spec(tiny_model, tiny_adapter):
    # Capture real 37.2 turn-1 board and feed via Rust LibrarySpec into FixedStepRolloutCollector
    seed_env = taverngym.BatchEnv(
        n_games=2, seed=99, controlled=(0,), config={"preset": DEFAULT_PATCH_37_2_PRESET}, threads=1
    )
    entries_by_turn: dict[int, list[dict]] = {}
    for _ in range(40):
        obs = seed_env.observe()
        st = json.loads(seed_env.save(0))["game"]
        if st.get("phase") == "Recruit" and int(st["turn"]) >= 1:
            for p in st["players"]:
                if p.get("alive") and p.get("board"):
                    entries_by_turn.setdefault(int(st["turn"]), []).append(extract_lib_entry_from_player(p))
                    break
        acts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in obs["action_mask"]]
        seed_env.step(acts)
        if len(entries_by_turn) >= 2:
            break
    spec = build_rust_library_spec(seats=[1, 2, 3], entries_by_round=entries_by_turn, run_seed=7, extras=True)
    runner = EnvRunner(
        n_games=4,
        seed=303,
        threads=2,
        controlled=(0,),
        preset=DEFAULT_PATCH_37_2_PRESET,
        library=spec,
    )
    collector = FixedStepRolloutCollector(runner, controlled=(0,))
    batch = collector.collect(model=tiny_model, adapter=tiny_adapter, rollout_steps=40, device=torch.device("cpu"))
    assert batch is not None
    assert batch.stats["rust_lib_errors"] == 0.0
    assert len(batch.actions) == 160


def test_ppo_train_fixed_step_mode_and_validation(tmp_path: Path, tiny_model_cfg):
    # Invalid rollout_mode or mixing with Stage 2 opponent_mix must fail fast
    bad_mode = TrainConfig(rollout_mode="bogus")
    with pytest.raises(ValueError, match="rollout_mode"):
        bad_mode.check_reserved()

    bad_mix = TrainConfig(rollout_mode="fixed_step", opponent_mix={"learner_seats": [0, 1]})
    with pytest.raises(ValueError, match="opponent_mix"):
        bad_mix.check_reserved()

    preset = DEFAULT_PATCH_37_2_PRESET if taverngym_supports_37_2() else None
    tcfg = TrainConfig(
        n_games_per_rank=4,
        threads_per_rank=2,
        total_iterations=2,
        minibatch_size=64,
        micro_batch_size=32,
        checkpoint_every_iters=2,
        eval_every_iters=0,
        dashboard_every_iters=0,
        slim_every_iters=0,
        watchdog_enabled=False,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        env_preset=preset,
        rollout_mode="fixed_step",
        rollout_steps=20,
    )
    run_dir = tmp_path / "run_fixed_step"
    metrics_path = run_training(tiny_model_cfg, tcfg, run_dir, device_override="cpu")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["train_cfg"]["rollout_mode"] == "fixed_step"
    assert manifest["train_cfg"]["rollout_steps"] == 20
    assert manifest["train_cfg"]["env_preset"] == preset


def test_bench_stage3_throughput_cli_cpu_smoke(tmp_path: Path):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import bench_stage3_throughput as b3

    # Patch in a tiny fast cell so CPU smoke completes in ~2s
    tiny_cell = b3.BenchCell(
        name="tiny_smoke",
        rollout_mode="fixed_step",
        n_games_per_rank=4,
        rollout_steps=16,
        target_decisions_per_rank=64,
        minibatch_size=32,
        micro_batch_size=32,
        precision="fp32",
        allow_tf32=False,
    )
    b3.DEFAULT_CELLS["tiny_smoke"] = tiny_cell
    try:
        out_dir = tmp_path / "bench_out"
        rc = b3.main(
            [
                "--model-cfg",
                "configs/model_small.yaml",
                "--cells",
                "tiny_smoke",
                "--iters",
                "2",
                "--warmup",
                "1",
                "--threads-per-rank",
                "2",
                "--preset",
                DEFAULT_PATCH_37_2_PRESET if taverngym_supports_37_2() else "none",
                "--device",
                "cpu",
                "--out",
                str(out_dir),
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "bench_summary.json").read_text(encoding="utf-8"))
        assert len(summary["results"]) == 1
        r = summary["results"][0]
        assert r["gate_passed"] is True
        assert r["steady_decisions_per_sec"] > 0
        assert r["speedup_vs_legacy"] is None

        # Verify gate rejects NaN metrics, zero updates, and BF16 rounding stall
        bad_nan = {**r, "mean_kl_vs_fp32": float("nan")}
        ok_nan, _ = b3.evaluate_gate(bad_nan)
        assert ok_nan is False

        bad_zero = {**r, "master_changed": 0}
        ok_zero, _ = b3.evaluate_gate(bad_zero)
        assert ok_zero is False

        bad_bf16 = {**r, "precision": "amp_bf16", "allow_tf32": True, "bf16_to_master_ratio": 0.1}
        ok_bf16, _ = b3.evaluate_gate(bad_bf16)
        assert ok_bf16 is False
    finally:
        b3.DEFAULT_CELLS.pop("tiny_smoke", None)
