"""Synchronous on-policy wave-complete episode collector and exact GAE calculator."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.obs_adapter import ObsAdapter


@dataclass
class RolloutBatch:
    features: np.ndarray  # float32 [N, OBS_FLOATS]
    cards: np.ndarray  # int32 [N, OBS_CARDS]
    action_mask: np.ndarray  # bool [N, 245]
    actions: np.ndarray  # int64 [N]
    old_log_probs: np.ndarray  # float32 [N]
    values: np.ndarray  # float32 [N]
    returns: np.ndarray  # float32 [N]
    advantages: np.ndarray  # float32 [N]
    placements: np.ndarray  # int64 [N] in 0..7 (valid only where has_placement is True)
    has_placement: np.ndarray  # bool [N]
    stats: dict[str, float]


def compute_episode_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    bootstrap_value: float = 0.0,
    gamma: float = 1.0,
    gae_lambda: float = 0.995,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation backward over a single complete episode."""
    r = np.asarray(rewards, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    t_len = len(r)
    adv = np.zeros(t_len, dtype=np.float32)
    last_gae = 0.0
    next_val = float(bootstrap_value)
    for t in range(t_len - 1, -1, -1):
        delta = float(r[t]) + gamma * next_val - float(v[t])
        last_gae = delta + gamma * gae_lambda * last_gae
        adv[t] = last_gae
        next_val = float(v[t])
    returns = adv + v
    return adv, returns


def finalize_episode(
    rewards: np.ndarray,
    values: np.ndarray,
    placement: int,
    bootstrap_value: float = 0.0,
    gamma: float = 1.0,
    gae_lambda: float = 0.995,
) -> dict[str, object]:
    """Finalize one episode, handling normal completion (1..8) and engine truncation (placement==0)."""
    t_len = len(rewards)
    truncated = int(placement) == 0
    boot = float(bootstrap_value) if truncated else 0.0
    adv, ret = compute_episode_gae(
        rewards=rewards,
        values=values,
        bootstrap_value=boot,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    if truncated:
        placements = np.zeros(t_len, dtype=np.int64)
        has_placement = np.zeros(t_len, dtype=bool)
    else:
        placements = np.full(t_len, int(placement) - 1, dtype=np.int64)
        has_placement = np.ones(t_len, dtype=bool)

    return {
        "advantages": adv,
        "returns": ret,
        "placements": placements,
        "has_placement": has_placement,
        "truncated": truncated,
    }


def _amp_context(device: torch.device, amp_dtype: torch.dtype | None):
    if amp_dtype is not None and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


@torch.no_grad()
def collect_complete_episodes(
    runner: EnvRunner,
    model: torch.nn.Module,
    adapter: ObsAdapter,
    target_decisions: int,
    device: torch.device,
    gamma: float = 1.0,
    gae_lambda: float = 0.995,
    amp_dtype: torch.dtype | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RolloutBatch | None:
    """Collect wave-complete, strictly on-policy episodes until `target_decisions` is reached.

    Every wave starts fresh games and finishes all `n_slots` episodes before starting another wave,
    eliminating both cross-iteration off-policy staleness and early-elimination survivorship bias.
    """
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    all_features: list[np.ndarray] = []
    all_cards: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_log_probs: list[np.ndarray] = []
    all_values: list[np.ndarray] = []
    all_returns: list[np.ndarray] = []
    all_advs: list[np.ndarray] = []
    all_placements: list[np.ndarray] = []
    all_has_placement: list[np.ndarray] = []

    collected_decisions = 0
    completed_games = 0
    truncated_games = 0
    placement_sum = 0.0
    valid_placement_games = 0
    top1_count = 0
    top4_count = 0

    try:
        while collected_decisions < target_decisions:
            if should_stop is not None and should_stop():
                return None

            env = runner.make_wave_env()
            n_slots = env.n_slots
            slot_done = np.zeros(n_slots, dtype=bool)
            slot_buf: list[dict[str, list]] = [
                {
                    "features": [],
                    "cards": [],
                    "mask": [],
                    "action": [],
                    "log_prob": [],
                    "value": [],
                    "reward": [],
                }
                for _ in range(n_slots)
            ]

            obs = env.observe()
            while not slot_done.all():
                if should_stop is not None and should_stop():
                    return None

                ready = obs["ready"]
                active_idx = np.flatnonzero(ready & ~slot_done)
                actions_arr = np.zeros(n_slots, dtype=np.int64)

                # Dummy legal action for already-completed slots waiting for wave tail
                tail_idx = np.flatnonzero(ready & slot_done)
                if len(tail_idx) > 0:
                    actions_arr[tail_idx] = obs["action_mask"][tail_idx].argmax(axis=1)

                step_meta: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]] = {}
                if len(active_idx) > 0:
                    f_act = obs["features"][active_idx]
                    c_act = obs["cards"][active_idx]
                    m_act = obs["action_mask"][active_idx]
                    batch_t = adapter.encode_batch(f_act, c_act, device=device)
                    mask_t = torch.from_numpy(m_act).to(device, non_blocking=True)

                    with _amp_context(device, amp_dtype):
                        act_t, lp_t, val_t = raw_model.act(batch_t, mask_t, deterministic=False)

                    act_np = act_t.cpu().numpy()
                    lp_np = lp_t.cpu().numpy()
                    val_np = val_t.cpu().numpy()
                    actions_arr[active_idx] = act_np

                    for k, slot_i in enumerate(active_idx):
                        step_meta[int(slot_i)] = (
                            f_act[k],
                            c_act[k],
                            m_act[k],
                            int(act_np[k]),
                            float(lp_np[k]),
                            float(val_np[k]),
                        )

                rewards, dones, info = env.step(actions_arr)
                placements = info["placement"]

                for slot_i, (fi, ci, mi, ai, lpi, vi) in step_meta.items():
                    sb = slot_buf[slot_i]
                    sb["features"].append(fi)
                    sb["cards"].append(ci)
                    sb["mask"].append(mi)
                    sb["action"].append(ai)
                    sb["log_prob"].append(lpi)
                    sb["value"].append(vi)
                    sb["reward"].append(float(rewards[slot_i]))

                # Handle episodes that finished on this step (even if eliminated during combat without acting on last tick)
                newly_done = np.flatnonzero(dones & ~slot_done)
                for slot_i in newly_done:
                    slot_done[slot_i] = True
                    sb = slot_buf[int(slot_i)]
                    if len(sb["action"]) == 0:
                        continue
                    # If terminal reward arrived on a combat tick where this slot did not act, attach it to its last action
                    if int(slot_i) not in step_meta and float(rewards[slot_i]) != 0.0:
                        sb["reward"][-1] += float(rewards[slot_i])

                    pl = int(placements[slot_i])
                    r_arr = np.asarray(sb["reward"], dtype=np.float32)
                    v_arr = np.asarray(sb["value"], dtype=np.float32)
                    fin = finalize_episode(
                        rewards=r_arr,
                        values=v_arr,
                        placement=pl,
                        bootstrap_value=float(v_arr[-1]),
                        gamma=gamma,
                        gae_lambda=gae_lambda,
                    )

                    all_features.append(np.stack(sb["features"], axis=0))
                    all_cards.append(np.stack(sb["cards"], axis=0))
                    all_masks.append(np.stack(sb["mask"], axis=0))
                    all_actions.append(np.asarray(sb["action"], dtype=np.int64))
                    all_log_probs.append(np.asarray(sb["log_prob"], dtype=np.float32))
                    all_values.append(v_arr)
                    all_returns.append(fin["returns"])
                    all_advs.append(fin["advantages"])
                    all_placements.append(fin["placements"])
                    all_has_placement.append(fin["has_placement"])

                    collected_decisions += len(sb["action"])
                    completed_games += 1
                    if fin["truncated"]:
                        truncated_games += 1
                    else:
                        valid_placement_games += 1
                        placement_sum += float(pl)
                        if pl == 1:
                            top1_count += 1
                        if pl <= 4:
                            top4_count += 1

                obs = env.observe()
    finally:
        if was_training:
            raw_model.train()

    stats = {
        "completed_games": float(completed_games),
        "truncated_game_rate": float(truncated_games) / max(1, completed_games),
        "avg_placement": placement_sum / max(1, valid_placement_games) if valid_placement_games > 0 else 4.5,
        "top1_rate": float(top1_count) / max(1, valid_placement_games),
        "top4_rate": float(top4_count) / max(1, valid_placement_games),
        "collected_decisions": float(collected_decisions),
    }

    return RolloutBatch(
        features=np.concatenate(all_features, axis=0),
        cards=np.concatenate(all_cards, axis=0),
        action_mask=np.concatenate(all_masks, axis=0),
        actions=np.concatenate(all_actions, axis=0),
        old_log_probs=np.concatenate(all_log_probs, axis=0),
        values=np.concatenate(all_values, axis=0),
        returns=np.concatenate(all_returns, axis=0),
        advantages=np.concatenate(all_advs, axis=0),
        placements=np.concatenate(all_placements, axis=0),
        has_placement=np.concatenate(all_has_placement, axis=0),
        stats=stats,
    )
