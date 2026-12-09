"""Tests for Factored Action Head, reversible ActionFilter, and 4v4 mixed mode."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import taverngym

from autotavern_rl.action_filter import A_CANCEL, A_FREEZE, A_MOVE_START, F_FROZEN, F_TURN, ActionFilter, filter_mask
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import TrainConfig, _resolve_controlled_seats, ppo_update_step


def _tiny_cfg(factored: bool = True) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        use_text_emb=False,
        factored=factored,
        move_cap=6,
        no_refreeze=True,
        cancel_cap=2,
    )


def test_factored_head_eliminates_move_domination_on_full_board():
    torch.manual_seed(0)
    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    env = taverngym.BatchEnv(n_games=4, seed=7, controlled=(0,), threads=1)
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])

    # Full 7-minion board mask: 42 legal Move actions + EndTurn/Refresh/Freeze/Upgrade + 5 Buys + 7 Sells
    mask = torch.zeros((4, 245), dtype=torch.bool)
    mask[:, 0:4] = True  # EndTurn, Refresh, Freeze, Upgrade
    mask[:, 8:13] = True  # 5 Buy slots
    mask[:, 16:23] = True  # 7 Sell slots
    for f in range(7):
        for t in range(7):
            if f != t:
                mask[:, A_MOVE_START + f * 7 + t] = True

    flat_model = EntityTransformerPolicy(_tiny_cfg(factored=False), adapter.dims, sm, te).eval()
    factored_model = EntityTransformerPolicy(_tiny_cfg(factored=True), adapter.dims, sm, te).eval()

    with torch.no_grad():
        flat_probs = torch.softmax(flat_model(batch, mask)[0], dim=-1)
        fact_probs = torch.softmax(factored_model(batch, mask)[0], dim=-1)

    flat_move_mass = float(flat_probs[:, A_MOVE_START:].sum(dim=-1).mean().item())
    fact_move_mass = float(fact_probs[:, A_MOVE_START:].sum(dim=-1).mean().item())
    assert flat_move_mass > 0.55, f"Expected flat head Move domination > 0.55, got {flat_move_mass:.3f}"
    # 7 legal action groups -> Move should sit near 1/7 (~0.143)
    assert fact_move_mass < 0.25, f"Expected factored head Move mass < 0.25, got {fact_move_mass:.3f}"


def test_factored_head_exact_group_identity_and_ddp_safe_finite_gradients():
    torch.manual_seed(123)
    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(_tiny_cfg(factored=True), adapter.dims, sm, te)
    model.train()

    env = taverngym.BatchEnv(n_games=4, seed=11, controlled=(0,), threads=1)
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"])
    mask = torch.zeros((4, 245), dtype=torch.bool)
    # Row 0: only Choose(0..2) legal (13 groups have 0 legal actions)
    mask[0, 30:33] = True
    # Row 1: single legal action EndTurn(0)
    mask[1, 0] = True
    # Row 2: Move + Buy + EndTurn
    mask[2, 0] = True
    mask[2, 8:11] = True
    mask[2, 196:205] = True
    # Row 3: Play + Magnetize + HeroPower
    mask[3, 4:6] = True
    mask[3, 46:50] = True
    mask[3, 126:130] = True

    # Verify exact factorization identity: sum_{a in group k} P(a) == P(type=k | legal types)
    raw_logits = torch.randn(4, 245)
    type_logits = torch.randn(4, len(EntityTransformerPolicy.ACTION_GROUPS))
    factored = EntityTransformerPolicy._factor_logits(raw_logits, type_logits, mask)
    probs = torch.softmax(factored, dim=-1)
    assert torch.all(probs[~mask] == 0.0)
    legal_types = torch.stack([mask[:, s:e].any(dim=-1) for s, e in EntityTransformerPolicy.ACTION_GROUPS], dim=-1)
    expected_type_probs = torch.softmax(type_logits.masked_fill(~legal_types, -1e9), dim=-1)
    actual_type_probs = torch.stack([probs[:, s:e].sum(dim=-1) for s, e in EntityTransformerPolicy.ACTION_GROUPS], dim=-1)
    assert torch.allclose(actual_type_probs, expected_type_probs, atol=1e-5)

    # Verify forward + backward through full model produces non-None, finite grads on EVERY trainable parameter
    actions = torch.tensor([31, 0, 198, 47], dtype=torch.int64)
    log_p, ent, val, pl_logits = model.evaluate_actions(batch, mask, actions)
    loss = -log_p.mean() - 0.002 * ent.mean() + 0.5 * (val**2).mean() + 0.1 * (pl_logits**2).mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name} (would break DDP)"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_action_filter_rules_turn_reset_and_non_empty_fallback():
    obs_floats = taverngym.OBS_FLOATS
    feats = np.zeros((3, obs_floats), dtype=np.float32)
    feats[:, F_TURN] = 1.0 / 20.0
    # Populate shop slot 0 as present so slots represent a non-empty shop for Freeze tests
    from autotavern_rl.action_filter import _shop_present_layout

    shop_layout = _shop_present_layout()
    if shop_layout is not None:
        feats[:, shop_layout[1][0]] = 1.0
    feats[0, F_FROZEN] = 1.0  # slot 0 already frozen
    feats[1, F_FROZEN] = 0.0  # slot 1 not frozen
    feats[2, F_FROZEN] = 1.0  # slot 2 frozen, and Freeze is the ONLY legal action (fallback test)

    mask = np.zeros((3, 245), dtype=bool)
    mask[0, [0, A_FREEZE, A_CANCEL, A_MOVE_START, A_MOVE_START + 1]] = True
    mask[1, [0, A_FREEZE, A_CANCEL, A_MOVE_START]] = True
    mask[2, [A_FREEZE]] = True  # only Freeze is legal

    af = ActionFilter(n_slots=3, move_cap=2, no_refreeze=True, cancel_cap=1)
    idx = np.array([0, 1, 2], dtype=np.int64)

    # Initial step: slot 0 Freeze masked, slot 1 Freeze kept, slot 2 falls back so mask stays non-empty
    m1 = af.apply(feats, mask, idx)
    assert not m1[0, A_FREEZE] and m1[0, 0] and m1[0, A_MOVE_START]
    assert m1[1, A_FREEZE]
    assert m1[2, A_FREEZE]  # non-empty safety fallback

    # Record 2 Moves on slot 0 and 1 Cancel on slot 1
    af.record(np.array([0, 1]), np.array([A_MOVE_START, A_CANCEL]))
    af.record(np.array([0]), np.array([A_MOVE_START + 1]))
    m2 = af.apply(feats, mask, idx)
    assert not m2[0, A_MOVE_START:].any()  # move_cap=2 hit
    assert not m2[1, A_CANCEL]  # cancel_cap=1 hit
    assert m2[1, A_MOVE_START]  # slot 1 moves still < 2

    # Advance turn on slot 0 -> Move counter resets
    feats_next = feats.copy()
    feats_next[0, F_TURN] = 2.0 / 20.0
    m3 = af.apply(feats_next, mask, idx)
    assert m3[0, A_MOVE_START]  # reset on new turn
    assert not m3[1, A_CANCEL]  # slot 1 still on turn 1

    # Direct filter_mask 1D fallback sanity check
    only_move = np.zeros(245, dtype=bool)
    only_move[A_MOVE_START] = True
    res_1d = filter_mask(feats[0], only_move, moves_this_turn=10, move_cap=6)
    assert bool(res_1d[A_MOVE_START])


def test_mixed_4v4_rollout_and_ppo_ratio_unity():
    assert _resolve_controlled_seats("bots", None) == (0,)
    assert _resolve_controlled_seats("mixed", None) == (0, 1, 2, 3)
    assert _resolve_controlled_seats("selfplay", None) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert _resolve_controlled_seats("mixed", [0, 2]) == (0, 2)
    with pytest.raises(ValueError, match="Unsupported mode"):
        _resolve_controlled_seats("invalid_mode", None)

    verify_cfg = TrainConfig.from_yaml("configs/ppo_mixed_small_verify.yaml")
    assert verify_cfg.mode == "mixed"
    assert verify_cfg.entropy_coef == pytest.approx(0.002)

    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(_tiny_cfg(factored=True), adapter.dims, sm, te)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    runner = EnvRunner(n_games=2, seed=99, threads=2, controlled=(0, 1, 2, 3))
    batch = collect_complete_episodes(
        runner=runner,
        model=model,
        adapter=adapter,
        target_decisions=128,
        device=torch.device("cpu"),
    )
    assert batch is not None
    assert batch.stats["completed_games"] >= 8.0  # 2 games * 4 controlled seats

    cfg = TrainConfig(
        mode="mixed",
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        entropy_coef=0.002,
    )
    upd = ppo_update_step(model, opt, batch, adapter, cfg, device=torch.device("cpu"))
    assert upd["nan_detected"] == 0.0
    assert upd["first_mb_ratio_max_err"] < 1e-4


def test_p0_1_uniform_trimming_preserves_late_finishing_winners():
    """Verify PPO sample alignment does NOT drop late-finishing 1st-place episodes at tail."""
    from autotavern_rl.episode_buffer import RolloutBatch

    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(_tiny_cfg(factored=True), adapter.dims, sm, te)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    n_total = 256
    # First 128 samples = early-eliminated 8th place (label 7), last 128 = late-finishing 1st place (label 0)
    feats = np.zeros((n_total, taverngym.OBS_FLOATS), dtype=np.float32)
    feats[:128, 0] = 0.0  # tag early losers in global float[0]
    feats[128:, 0] = 1.0  # tag late winners in global float[0]
    cards = np.zeros((n_total, taverngym.OBS_CARDS), dtype=np.int32)
    masks = np.zeros((n_total, 245), dtype=bool)
    masks[:, [0, 8, 9]] = True
    actions = np.zeros(n_total, dtype=np.int64)
    old_lp = np.full(n_total, -1.0, dtype=np.float32)
    vals = np.zeros(n_total, dtype=np.float32)
    rets = np.concatenate([np.full(128, -1.0, dtype=np.float32), np.full(128, 1.0, dtype=np.float32)])
    advs = rets.copy()
    pls = np.concatenate([np.full(128, 7, dtype=np.int64), np.full(128, 0, dtype=np.int64)])
    has_pl = np.ones(n_total, dtype=bool)

    batch = RolloutBatch(
        features=feats,
        cards=cards,
        action_mask=masks,
        actions=actions,
        old_log_probs=old_lp,
        values=vals,
        returns=rets,
        advantages=advs,
        placements=pls,
        has_placement=has_pl,
        stats={"completed_games": 2.0},
    )

    seen_ids_it1: list[np.ndarray] = []
    seen_ids_it2: list[np.ndarray] = []
    orig_forward = model.forward
    # Encode row id in global float[1] to verify different iterations draw different subsets
    feats[:, 1] = np.arange(n_total, dtype=np.float32)

    active_bucket = seen_ids_it1

    def _spy_forward(b, m):
        active_bucket.append(b["global_floats"][:, 1].detach().cpu().numpy().astype(np.int64))
        return orig_forward(b, m)

    model.forward = _spy_forward  # type: ignore[method-assign]
    # minibatch_size=192 forces aligned_len=192 < n_total=256 (25% trimmed)
    cfg = TrainConfig(minibatch_size=192, micro_batch_size=64, epochs=1, entropy_mode="type_only")
    upd = ppo_update_step(model, opt, batch, adapter, cfg, device=torch.device("cpu"), iteration=1)
    assert upd["aligned_samples_per_rank"] == 192.0
    assert "type_entropy" in upd and "target_entropy" in upd
    kept_ids_1 = np.concatenate(seen_ids_it1)
    kept_winners = float((kept_ids_1 >= 128).mean())
    assert 0.38 <= kept_winners <= 0.62, f"Expected ~50% winners after uniform trim, got {kept_winners:.3f}"

    active_bucket = seen_ids_it2
    ppo_update_step(model, opt, batch, adapter, cfg, device=torch.device("cpu"), iteration=2)
    kept_ids_2 = np.concatenate(seen_ids_it2)
    assert set(kept_ids_1.tolist()) != set(kept_ids_2.tolist()), "Different iterations must not drop identical rows"


def test_p0_2_evaluate_vs_bots_fuses_exit_on_zero_mask_and_rejected(monkeypatch):
    """Verify evaluate_vs_bots never hangs on all-zero mask or consecutive rejected actions."""
    from autotavern_rl import eval_bench

    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    model = EntityTransformerPolicy(_tiny_cfg(factored=True), adapter.dims, sm, te)

    class _FakeBadEnv:
        def __init__(self, mode: str) -> None:
            self.n_slots = 2
            self.mode = mode
            self.step_calls = 0

        def observe(self):
            mask = np.zeros((2, 245), dtype=bool)
            if self.mode == "zero_mask":
                mask[0, :] = False  # slot 0 pathological empty mask
                mask[1, 0] = True
            else:
                mask[:, 0] = True
            return {
                "ready": np.array([True, True], dtype=bool),
                "features": np.zeros((2, taverngym.OBS_FLOATS), dtype=np.float32),
                "cards": np.zeros((2, taverngym.OBS_CARDS), dtype=np.int32),
                "action_mask": mask,
            }

        def step(self, _acts):
            self.step_calls += 1
            if self.mode == "zero_mask":
                return (
                    np.zeros(2, dtype=np.float32),
                    np.array([False, True], dtype=bool),
                    {"placement": np.array([0, 3], dtype=np.int64), "rejected": np.array([False, False])},
                )
            return (
                np.zeros(2, dtype=np.float32),
                np.array([False, False], dtype=bool),
                {"placement": np.array([0, 0], dtype=np.int64), "rejected": np.array([True, True])},
            )

    for mode, expected_steps in (("zero_mask", 1), ("rejected", 3)):
        holder: dict[str, _FakeBadEnv] = {}

        def _make_env(self, _m=mode):
            e = _FakeBadEnv(_m)
            holder["env"] = e
            return e

        monkeypatch.setattr(eval_bench.EnvRunner, "make_wave_env", _make_env)
        res = eval_bench.evaluate_vs_bots(
            model,
            adapter,
            n_games=2,
            threads=1,
            device=torch.device("cpu"),
            max_consecutive_rejected=3,
            max_wave_steps=50,
        )
        assert res["fuse_triggered"] >= 1.0
        assert res["truncated_game_rate"] > 0.0
        assert holder["env"].step_calls == expected_steps, (
            f"Expected {mode} fuse to trip at step {expected_steps}, got {holder['env'].step_calls}"
        )


def test_p1_hierarchical_greedy_entropy_decomposition_and_flat_ckpt_compat(tmp_path):
    """Verify hierarchical argmax beats joint argmax split-mass trap, entropy decomposes exactly, and flat ckpts load."""
    from autotavern_rl import eval_bench

    # Construct logits where Buy (5 slots) totals P=0.60 (0.12 each) while EndTurn (1 slot) has P=0.20
    mask = torch.zeros((1, 245), dtype=torch.bool)
    mask[0, 0] = True  # EndTurn
    mask[0, 8:13] = True  # 5 Buy slots
    mask[0, 1] = True  # Refresh (P=0.20)
    probs = torch.zeros((1, 245), dtype=torch.float32)
    probs[0, 0] = 0.20
    probs[0, 1] = 0.20
    probs[0, 8:13] = 0.12  # sum = 0.60 > 0.20
    logits = torch.where(mask, probs.clamp_min(1e-12).log(), torch.full_like(probs, -1e9))

    assert int(logits.argmax(dim=-1).item()) in (0, 1)  # joint argmax picks EndTurn/Refresh (0.20 > 0.12)
    hier_a = int(EntityTransformerPolicy.hierarchical_argmax(logits, mask).item())
    assert 8 <= hier_a < 13, f"Expected hierarchical argmax to pick Buy (8..12), got {hier_a}"

    # Verify exact entropy decomposition: H(type) + sum_g P(g) H(target | g) == H(joint)
    joint_ent = torch.distributions.Categorical(logits=logits).entropy()
    type_ent, cond_ent = EntityTransformerPolicy.decompose_entropy(logits, mask)
    assert torch.allclose(type_ent + cond_ent, joint_ent, atol=1e-5)
    assert float(cond_ent.item()) > 0.5  # Buy has 5 equal targets -> 0.60 * ln(5) ~= 0.966

    # Verify legacy flat checkpoint compatibility AND exact n_heads restoration through _resolve_model_cfg_for_ckpt
    adapter = ObsAdapter(taverngym.layout())
    sm, te = load_or_build_card_tables(None, use_text_emb=False)
    flat_cfg = _tiny_cfg(factored=False)  # d_model=64, n_heads=4
    flat_model = EntityTransformerPolicy(flat_cfg, adapter.dims, sm, te).eval()
    legacy_ckpt = {
        "model": flat_model.state_dict(),
        "model_cfg": {
            "d_model": 64,
            "n_layers": 1,
            "n_heads": 4,
            "d_ff": 128,
            "dropout": 0.0,
            "text_emb_dim": 384,
            "use_text_emb": False,
        },
    }
    # Even when YAML has mismatched n_heads=8 and flat/factored differences, saved n_heads=4 must win
    mismatched_yaml_cfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=8, d_ff=128, use_text_emb=False, factored=False, move_cap=0, no_refreeze=False, cancel_cap=0
    )
    resolved = eval_bench._resolve_model_cfg_for_ckpt(mismatched_yaml_cfg, legacy_ckpt)
    assert resolved.factored is False and resolved.n_heads == 4
    assert resolved.move_cap == 0 and resolved.no_refreeze is False and resolved.cancel_cap == 0
    reloaded = EntityTransformerPolicy(resolved, adapter.dims, sm, te).eval()
    reloaded.load_state_dict(legacy_ckpt["model"])

    env = taverngym.BatchEnv(n_games=2, seed=5, controlled=(0,), threads=1)
    obs = env.observe()
    b_t = adapter.encode_batch(obs["features"], obs["cards"])
    m_t = torch.from_numpy(obs["action_mask"])
    with torch.no_grad():
        assert torch.allclose(flat_model(b_t, m_t)[0], reloaded(b_t, m_t)[0], atol=1e-5)
