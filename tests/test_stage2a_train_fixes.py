"""TDD tests for Stage 2A Task 5: training core fixes & telemetry wiring."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from autotavern_rl.action_filter import ActionFilter
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import RolloutBatch, collect_complete_episodes
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step, run_training
from autotavern_rl.stats import SEEDSET_SMOKE
from autotavern_rl.watchdog import ACTION_GROUP_NAMES
from tests.test_ppo_toy_env import _IdentityAdapter, _ToyMaskedPolicy, _collect_toy_batch


def _snapshot_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters()}


def _params_equal(before: dict[str, torch.Tensor], model: torch.nn.Module) -> bool:
    for k, v in model.named_parameters():
        if not torch.equal(before[k], v.detach()):
            return False
    return True


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_kl_breaker_checks_before_optimizer_step():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    adapter = _IdentityAdapter()
    batch = _collect_toy_batch(model, rng, n_episodes=64)

    # Shift old_log_probs strongly so first minibatch KL >> kl_abort_mult * target_kl
    huge_kl_batch = replace(
        batch,
        old_log_probs=(batch.old_log_probs - 4.0).astype(np.float32),
    )
    cfg = TrainConfig(
        minibatch_size=128,
        micro_batch_size=64,
        epochs=1,
        target_kl=0.05,
        kl_abort_mult=3.0,
    )
    params_before = _snapshot_params(model)
    out = ppo_update_step(model, opt, huge_kl_batch, adapter, cfg, torch.device("cpu"))

    assert out["kl_aborted"] == 1.0
    assert out["opt_steps"] == 0.0
    assert out["kl_pre_step_max"] > cfg.kl_abort_mult * cfg.target_kl
    assert _params_equal(params_before, model), "Pre-step KL breaker must NOT apply optimizer.step()"


def _make_rank_batch(model: _ToyMaskedPolicy, n: int, rank: int) -> RolloutBatch:
    rng = np.random.default_rng(100 + rank)
    feats = rng.normal(loc=float(rank) * 2.0, scale=1.0, size=(n, 8)).astype(np.float32)
    masks = np.zeros((n, 245), dtype=bool)
    masks[:, :4] = True
    masks[:, 8:12] = True
    with torch.no_grad():
        acts, lps, vals = model.act({"x": torch.from_numpy(feats)}, torch.from_numpy(masks))
    # Distinct return scale per rank so local value_loss differs sharply between rank 0 and rank 1
    scale = 1.0 if rank == 0 else 6.0
    advs = rng.normal(loc=0.0, scale=scale, size=(n,)).astype(np.float32)
    rets = (vals.numpy() + advs * scale).astype(np.float32)
    pls = rng.integers(0, 8, size=(n,), dtype=np.int64)
    return RolloutBatch(
        features=feats,
        cards=np.zeros((n, 1), dtype=np.int32),
        action_mask=masks,
        actions=acts.numpy(),
        old_log_probs=lps.numpy(),
        values=vals.numpy(),
        returns=rets,
        advantages=advs,
        placements=pls,
        has_placement=np.ones(n, dtype=bool),
        stats={},
    )


def _ddp_rank_metrics_worker(rank: int, world_size: int, port: int, out_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(42)
        base = _ToyMaskedPolicy()
        ddp_model = DDP(base)
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        adapter = _IdentityAdapter()
        batch = _make_rank_batch(base, n=512, rank=rank)
        cfg = TrainConfig(minibatch_size=512, micro_batch_size=128, epochs=1)
        rec = ppo_update_step(
            model=ddp_model,
            optimizer=opt,
            batch=batch,
            adapter=adapter,
            cfg=cfg,
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            iteration=1,
        )
        out_queue.put((rank, rec))
    finally:
        dist.destroy_process_group()


def test_update_metrics_are_rank_averaged_and_per_rank_kept():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_ddp_rank_metrics_worker, args=(2, port, q), nprocs=2, join=True)
    res = dict([q.get(timeout=15), q.get(timeout=15)])
    rec = res[0]
    assert "per_rank" in rec and set(rec["per_rank"]) == {"0", "1"}
    assert rec["per_rank"]["0"]["value_loss"] != pytest.approx(rec["per_rank"]["1"]["value_loss"])

    avg_keys = (
        "policy_loss",
        "value_loss",
        "placement_loss",
        "placement_acc",
        "entropy",
        "type_entropy",
        "target_entropy",
        "clip_frac",
    )
    for k in avg_keys:
        expected = float(np.mean([rec["per_rank"]["0"][k], rec["per_rank"]["1"][k]]))
        assert rec[k] == pytest.approx(expected, rel=1e-6, abs=1e-6), f"Mismatch for {k}"
        assert res[1][k] == pytest.approx(expected, rel=1e-6, abs=1e-6)

    assert "kl_pre_step_max" in rec and "kl_post_update" in rec
    assert rec["kl_post_update"] >= 0.0
    assert set(rec["adv_by_type"]) == set(ACTION_GROUP_NAMES)
    assert set(rec["cond_entropy_by_type"]) == set(ACTION_GROUP_NAMES)
    for k in ("t_backward", "t_optimizer", "t_ddp_sync"):
        assert k in rec and k in rec["per_rank"]["0"] and k in rec["per_rank"]["1"]


def test_first_minibatch_ratio_invariant_still_holds():
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    adapter = _IdentityAdapter()
    batch = _collect_toy_batch(model, rng, n_episodes=64)
    cfg = TrainConfig(minibatch_size=128, micro_batch_size=64, epochs=1)
    out = ppo_update_step(model, opt, batch, adapter, cfg, torch.device("cpu"))
    assert out["first_mb_ratio_max_err"] < 1e-4
    assert out["kl_post_update"] >= 0.0
    assert out["kl_pre_step_max"] >= 0.0
    assert set(out["adv_by_type"]) == set(ACTION_GROUP_NAMES)
    assert set(out["cond_entropy_by_type"]) == set(ACTION_GROUP_NAMES)


class _ExactSuccessorEnv:
    """1-slot env whose observation carries step index in features[0] and never terminates."""

    def __init__(self, *, zero_mask_on_step: int | None = None) -> None:
        self.n_slots = 1
        self.tick = 0
        self.zero_mask_on_step = zero_mask_on_step

    def observe(self) -> dict[str, np.ndarray]:
        feats = np.zeros((1, 8), dtype=np.float32)
        feats[0, 0] = float(self.tick)
        cards = np.zeros((1, 1), dtype=np.int32)
        masks = np.zeros((1, 245), dtype=bool)
        if self.zero_mask_on_step is None or self.tick < self.zero_mask_on_step:
            masks[0, :4] = True
        ready = np.array([True], dtype=bool)
        return {"features": feats, "cards": cards, "action_mask": masks, "ready": ready}

    def step(self, actions: np.ndarray):
        self.tick += 1
        return (
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=bool),
            {"placement": np.zeros(1, dtype=np.int64), "rejected": np.zeros(1, dtype=bool)},
        )


class _ExactSuccessorRunner:
    def __init__(self, *, zero_mask_on_step: int | None = None) -> None:
        self._waves = 0
        self.zero_mask_on_step = zero_mask_on_step

    def state_dict(self) -> dict[str, int]:
        return {"wave_counter": self._waves}

    def make_wave_env(self):
        self._waves += 1
        return _ExactSuccessorEnv(zero_mask_on_step=self.zero_mask_on_step)


class _ValueProbeModel(torch.nn.Module):
    """Returns exact known V(s) = 0.1 + 0.3 * tick so successor bootstrap is mathematically verifiable."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.act_calls = 0
        self.forward_calls = 0

    def forward(self, batch, action_mask):
        self.forward_calls += 1
        x = batch["x"]
        bsz = x.shape[0]
        logits = torch.zeros((bsz, 245), dtype=torch.float32, device=x.device)
        logits = logits.masked_fill(~action_mask.bool(), -1e9)
        vals = 0.1 + 0.3 * x[:, 0]
        pl = torch.zeros((bsz, 8), dtype=torch.float32, device=x.device)
        return logits, vals.float(), pl

    def act(self, batch, action_mask, deterministic=False):
        self.act_calls += 1
        logits, vals, _ = self.forward(batch, action_mask)
        dist_pi = torch.distributions.Categorical(logits=logits)
        act = logits.argmax(dim=-1) if deterministic else dist_pi.sample()
        return act, dist_pi.log_prob(act).float(), vals


def test_truncation_bootstraps_from_successor_value():
    probe = _ValueProbeModel()
    adapter = _IdentityAdapter()
    # max_wave_steps=2 -> takes actions at tick=0 (V=0.1) and tick=1 (V=0.4), then truncates at tick=2 (V=0.7)
    b = collect_complete_episodes(
        runner=_ExactSuccessorRunner(),
        model=probe,
        adapter=adapter,
        target_decisions=1,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=0.995,
        max_wave_steps=2,
    )
    assert b is not None
    assert b.stats["truncated_bootstrap_source"] == "successor"
    assert b.stats["truncated_bootstrap_zero"] == 0.0
    assert probe.forward_calls > probe.act_calls, "Expected a successor V evaluation after the last action"
    # Last action was at tick=1 (V=0.4), successor obs is tick=2 (V=0.7), reward=0.0:
    # adv[-1] MUST equal 0.0 + 1.0 * 0.7 - 0.4 = 0.3 (old values[-1] bug would give 0.0!)
    assert b.advantages[-1] == pytest.approx(0.3, abs=1e-5)
    assert b.returns[-1] == pytest.approx(0.7, abs=1e-5)

    # All-zero mask fallback: tick=0 (V=0.1) acts, then tick=1 has all-zero mask -> bootstrap=0.0
    probe2 = _ValueProbeModel()
    b_zero = collect_complete_episodes(
        runner=_ExactSuccessorRunner(zero_mask_on_step=1),
        model=probe2,
        adapter=adapter,
        target_decisions=1,
        device=torch.device("cpu"),
        gamma=1.0,
        gae_lambda=0.995,
        max_wave_steps=10,
    )
    assert b_zero is not None
    assert b_zero.stats["truncated_bootstrap_zero"] == 1.0
    assert b_zero.stats["truncated_bootstrap_source"] == "zero"
    assert b_zero.advantages[-1] == pytest.approx(-0.1, abs=1e-5)


def test_value_calibration_by_steps_to_end(tiny_model, tiny_adapter):
    runner = EnvRunner(n_games=4, seed=SEEDSET_SMOKE, threads=1)
    b = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=512,
        device=torch.device("cpu"),
        calib=True,
    )
    assert b is not None
    cal = b.stats["value_calib"]
    assert set(cal) == {"0-24", "25-49", "50-99", "100-199", "200+"}
    for bucket in cal.values():
        assert {"v_mean", "lambda_ret_mean", "mc_ret_mean", "n"} <= set(bucket)
    assert sum(bucket["n"] for bucket in cal.values()) > 0


def test_rollout_stats_include_rejections_timing_and_diag(tiny_model, tiny_adapter):
    runner = EnvRunner(n_games=4, seed=SEEDSET_SMOKE, threads=1)
    b = collect_complete_episodes(
        runner=runner,
        model=tiny_model,
        adapter=tiny_adapter,
        target_decisions=512,
        device=torch.device("cpu"),
        diag_sample_frac=1.0,
        diag_rng_seed=123,
    )
    assert b is not None
    assert {"rejected_actions", "rejected_rate", "filter_cap_hits", "timing", "diag"} <= set(b.stats)
    assert {"env_step", "obs_encode", "inference", "rollout_other"} <= set(b.stats["timing"])
    assert all(v >= 0.0 for v in b.stats["timing"].values())
    assert len(b.stats["diag"]) >= 1
    first_turn = next(iter(b.stats["diag"].values()))
    assert "board_stats" in first_turn and "tier" in first_turn


def test_action_filter_counts_cap_hits():
    af = ActionFilter(n_slots=2, move_cap=1, no_refreeze=True, cancel_cap=1)
    feats = np.zeros((2, 32), dtype=np.float32)
    feats[0, 0] = 1.0  # turn 1
    feats[1, 0] = 1.0
    feats[1, 15] = 1.0  # frozen
    mask = np.zeros((2, 245), dtype=bool)
    mask[:, 0] = True
    mask[1, 2] = True  # freeze legal on frozen row -> will be filtered out
    mask[0, 196] = True
    out1 = af.apply(feats, mask, np.array([0, 1]))
    assert not out1[1, 2]
    assert af.cap_hits == 1
    # Record 1 move on slot 0 -> next apply should block move on slot 0 (+1) and freeze on slot 1 (+1)
    af.record(np.array([0]), np.array([196]))
    out2 = af.apply(feats, mask, np.array([0, 1]))
    assert not out2[0, 196]
    assert af.cap_hits == 3


@pytest.mark.parametrize(
    "field_name,field_value",
    [
        ("opponent_mix", {"bots": 0.5, "snapshots": 0.5}),
        ("kl_anchor", {"coef": 0.1}),
        ("init_from", "some_ckpt.pt"),
    ],
)
def test_reserved_stage2b_fields_raise(tmp_path, tiny_model_cfg, field_name, field_value):
    cfg = TrainConfig(**{field_name: field_value})
    with pytest.raises(NotImplementedError, match="Stage 2B"):
        run_training(
            model_cfg=tiny_model_cfg,
            train_cfg=cfg,
            run_dir=tmp_path / "runs" / "reserved",
            device_override="cpu",
        )


def test_run_training_writes_stage2a_metrics_and_manifest(tmp_path, tiny_model_cfg):
    run_dir = tmp_path / "runs" / "s2a_smoke"
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=4,
        threads_per_rank=1,
        target_decisions_per_iter=256,
        total_iterations=1,
        minibatch_size=128,
        micro_batch_size=64,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        diag_sample_frac=1.0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )
    metrics_path = run_training(tiny_model_cfg, cfg, run_dir, device_override="cpu")
    manifest_path = run_dir / "run_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["kind"] == "train"
    assert manifest["sim_version"].startswith("37.0.2")
    assert manifest["text_emb"]["effective"] == "zero"
    assert socket.gethostname() not in json.dumps(manifest)

    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    rec = rows[0]
    required_keys = {
        "per_rank",
        "kl_pre_step_max",
        "kl_post_update",
        "rejected_actions",
        "rejected_rate",
        "filter_cap_hits",
        "t_env_step",
        "t_obs_encode",
        "t_inference",
        "t_rollout_other",
        "t_backward",
        "t_optimizer",
        "t_ddp_sync",
        "adv_by_type",
        "cond_entropy_by_type",
        "diag_turns",
        "truncated_bootstrap_source",
        "truncated_bootstrap_zero",
    }
    assert required_keys <= set(rec)
    assert set(rec["per_rank"]) == {"0"}
    assert "t_env_step" in rec["per_rank"]["0"]
    assert "t_backward" in rec["per_rank"]["0"]


def _ddp_run_training_worker(rank: int, world_size: int, port: int, run_dir: str, model_cfg) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": str(world_size),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
        }
    )
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=256,
        total_iterations=1,
        minibatch_size=128,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        diag_sample_frac=1.0,
        slim_every_iters=0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        watchdog_enabled=False,
    )
    run_training(model_cfg, cfg, Path(run_dir), device_override="cpu")


def test_ddp_run_training_gathers_rollout_telemetry_per_rank(tmp_path, tiny_model_cfg):
    run_dir = tmp_path / "runs" / "ddp_s2a"
    mp.spawn(
        _ddp_run_training_worker,
        args=(2, _free_port(), str(run_dir), tiny_model_cfg),
        nprocs=2,
        join=True,
    )
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    rec = rows[0]
    assert set(rec["per_rank"]) == {"0", "1"}
    for r in ("0", "1"):
        assert {"t_env_step", "t_obs_encode", "t_inference", "t_rollout_other", "t_backward", "value_loss"} <= set(
            rec["per_rank"][r]
        )
    assert rec["t_env_step"] == pytest.approx(rec["per_rank"]["0"]["t_env_step"])
    # diag gathered from both ranks: turn-1 sample count covers both ranks' sampled slots (2 per rank)
    assert rec["diag_turns"]["1"]["n"] >= 4
    assert 0.0 <= rec["rejected_rate"] <= 1.0


def test_value_calib_aggregated_every_10_iters():
    from autotavern_rl.ppo_train import _aggregate_rollout_telemetry

    raw = np.zeros((5, 4))
    raw[0] = [2, 1.0, -1.0, -2.0]
    batch = RolloutBatch(
        *(np.zeros((1, 1)) for _ in range(10)),
        stats={"timing": {}, "value_calib_raw": raw.reshape(-1).tolist(), "diag_state": {}},
    )
    roll_vec = torch.zeros(12, dtype=torch.float64)
    cfg = TrainConfig(diag_sample_frac=0.0)
    upd: dict = {"per_rank": {"0": {}}}
    out10 = _aggregate_rollout_telemetry(batch, upd, roll_vec, 10, cfg, torch.device("cpu"), 1)
    assert out10["value_calib"]["0-24"] == {"v_mean": 0.5, "lambda_ret_mean": -0.5, "mc_ret_mean": -1.0, "n": 2}
    assert out10["value_calib"]["200+"]["n"] == 0
    assert out10["truncated_bootstrap_source"] == "none"
    assert "value_calib" not in _aggregate_rollout_telemetry(batch, upd, roll_vec, 7, cfg, torch.device("cpu"), 1)
    assert "diag_turns" not in out10


def test_first_minibatch_kl_abort_is_logged_not_treated_as_stop(tmp_path, tiny_model_cfg, monkeypatch):
    import autotavern_rl.ppo_train as pt

    real = pt.ppo_update_step

    def _aborting_update(*args, **kwargs):
        out = real(*args, **kwargs)
        out.update(opt_steps=0.0, kl_aborted=1.0, stopped_early=0.0)
        return out

    monkeypatch.setattr(pt, "ppo_update_step", _aborting_update)
    cfg = TrainConfig(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=2,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        diag_sample_frac=0.0,
        slim_every_iters=0,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        watchdog_enabled=False,
    )
    metrics_path = run_training(tiny_model_cfg, cfg, tmp_path / "runs" / "klabort", device_override="cpu")
    rows = [json.loads(l) for l in metrics_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["iteration"] for r in rows] == [1, 2]
    assert all(r["kl_aborted"] == 1.0 for r in rows)


class _FakeSaveEnv:
    """Minimal env exposing slot()/save() for _DiagTracker unit tests."""

    def __init__(self) -> None:
        self.gold = 5
        self.turn = 1

    def slot(self, i: int):
        return (0, 0)

    def save(self, game: int) -> str:
        p = {"tier": 1, "gold": self.gold, "health": 30, "armor": 0, "alive": True, "board": []}
        return json.dumps({"game": {"turn": self.turn, "players": [p]}})


def test_diag_tracker_records_sell_utilisation_and_unspent_gold():
    # Codex M2 R1 P1: Sell opportunity / taken must reach TurnStatsAccumulator.
    from autotavern_rl.diagnose import TurnStatsAccumulator
    from autotavern_rl.episode_buffer import _DiagTracker

    env = _FakeSaveEnv()
    acc = TurnStatsAccumulator()
    tr = _DiagTracker(env, np.array([0]), acc)
    sell_mask = np.zeros(245, dtype=bool)
    sell_mask[[0, 16]] = True
    no_sell = np.zeros(245, dtype=bool)
    no_sell[0] = True

    feats = np.zeros(32, dtype=np.float32)
    feats[0] = 1.0
    tr.before_act(0, feats)  # turn 1: sell legal and taken, then EndTurn with 3 gold left
    tr.before_step(0, 16, sell_mask)
    tr.after_step(0, 16, True)
    env.gold = 3
    tr.before_act(0, feats)
    tr.before_step(0, 0, sell_mask)
    tr.after_step(0, 0, True)

    env.turn, env.gold = 2, 6
    feats[0] = 2.0
    tr.before_act(0, feats)  # turn 2: sell legal, rejected sell, then EndTurn
    tr.before_step(0, 17, sell_mask)
    tr.after_step(0, 17, False)
    tr.before_act(0, feats)
    tr.before_step(0, 0, no_sell)
    tr.after_step(0, 0, True)
    tr.finish_all()

    s = acc.summary()
    assert (s[1]["sell_opportunities"], s[1]["sell_taken"]) == (1, 1)
    assert (s[2]["sell_opportunities"], s[2]["sell_taken"]) == (1, 0)
    assert s[1]["unspent_gold_at_end"]["mean"] == 3.0 and s[1]["actions_this_turn"]["mean"] == 2.0
    assert s[2]["actions_this_turn"]["mean"] == 1.0


def test_stop_signal_skips_post_update_kl_and_single_process_has_no_ddp_sync_time():
    import math

    torch.manual_seed(3)
    model = _ToyMaskedPolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = _collect_toy_batch(model, np.random.default_rng(3), n_episodes=64)
    cfg = TrainConfig(minibatch_size=64, micro_batch_size=32, epochs=1)

    calls = {"n": 0}
    real_forward = model.forward

    def counting_forward(*a, **k):
        calls["n"] += 1
        return real_forward(*a, **k)

    model.forward = counting_forward
    out = ppo_update_step(model, opt, batch, _IdentityAdapter(), cfg, torch.device("cpu"), stop_flag_fn=lambda: True)
    assert out["stopped_early"] == 1.0 and out["opt_steps"] == 0.0
    assert math.isnan(out["kl_post_update"]) and calls["n"] == 0  # Codex M2 R1 P1: no full forward on stop

    out2 = ppo_update_step(model, opt, batch, _IdentityAdapter(), cfg, torch.device("cpu"))
    assert out2["t_ddp_sync"] == 0.0  # Codex M2 R1 P1: local compute is not counted as DDP sync
    assert out2["kl_post_update"] >= 0.0
