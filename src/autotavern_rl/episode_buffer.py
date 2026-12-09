"""Synchronous on-policy wave-complete episode collector and exact GAE calculator."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from autotavern_rl.action_filter import A_MOVE_START, F_TURN, ActionFilter
from autotavern_rl.diagnose import TurnStatsAccumulator, move_undo_count, turn_snapshot
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.placement_reward import PlacementRewardSchedule
from autotavern_rl.rust_library import parse_lib_info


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
    stats: dict[str, Any]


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


# --- Stage 2A telemetry helpers -------------------------------------------------------------

# "Steps to episode end" buckets for the credit-assignment calibration probe (spec §5.2).
CALIB_BUCKETS: tuple[str, ...] = ("0-24", "25-49", "50-99", "100-199", "200+")
_CALIB_EDGES = np.array([25, 50, 100, 200], dtype=np.int64)
# Sell(board 0..6) action ids (crates/taverngym actions.rs; matches watchdog ACTION_GROUPS "sell")
A_SELL_START: int = 16
A_SELL_END: int = 23


def _calib_bucket_index(steps_to_end: np.ndarray) -> np.ndarray:
    return np.searchsorted(_CALIB_EDGES, np.asarray(steps_to_end, dtype=np.int64), side="right")


def discounted_returns(rewards: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Actual Monte-Carlo return-to-go G_t = sum_k gamma^k r_{t+k} for one complete episode."""
    r = np.asarray(rewards, dtype=np.float64)
    out = np.zeros(len(r), dtype=np.float64)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = float(r[t]) + gamma * acc
        out[t] = acc
    return out


def summarize_value_calib(raw: np.ndarray) -> dict[str, dict[str, Any]]:
    """Turn a `[5, 4]` array of (n, sum V, sum lambda-return, sum MC return) into per-bucket means."""
    arr = np.asarray(raw, dtype=np.float64).reshape(len(CALIB_BUCKETS), 4)
    out: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(CALIB_BUCKETS):
        n = float(arr[i, 0])
        if n > 0:
            out[name] = {
                "v_mean": float(arr[i, 1] / n),
                "lambda_ret_mean": float(arr[i, 2] / n),
                "mc_ret_mean": float(arr[i, 3] / n),
                "n": int(n),
            }
        else:
            out[name] = {"v_mean": None, "lambda_ret_mean": None, "mc_ret_mean": None, "n": 0}
    return out


def truncated_bootstrap_label(n_successor: float, n_zero: float, n_last_value: float) -> str:
    """Human-readable provenance of truncated-episode bootstrap values for one iteration."""
    used = [
        name
        for name, n in (("successor", n_successor), ("zero", n_zero), ("last_value", n_last_value))
        if n > 0
    ]
    if not used:
        return "none"
    return used[0] if len(used) == 1 else "mixed"


class _DiagTracker:
    """Per-turn economy/board snapshots for a sampled subset of training slots (spec §5.2 "对局").

    A snapshot is taken via `env.save(game)` whenever a sampled slot starts acting in a new turn
    (`features[F_TURN]` changes). When the turn ends (next turn observed, or episode end) the
    snapshot is added to the accumulator together with accepted actions this turn, Move undo count,
    unspent gold read just before an accepted EndTurn, and Sell utilisation (opportunity = a Sell was
    legal in the filtered mask at any decision this turn; sold = the engine accepted a Sell this turn).
    """

    def __init__(self, env: Any, slots: np.ndarray, acc: TurnStatsAccumulator) -> None:
        self.env = env
        self.acc = acc
        self.state: dict[int, dict[str, Any]] = {int(s): self._fresh() for s in slots}

    @staticmethod
    def _fresh() -> dict[str, Any]:
        return {
            "turn": None,
            "snap": None,
            "actions": 0,
            "moves": [],
            "unspent": None,
            "pending_gold": None,
            "sell_opp": False,
            "sold": False,
        }

    def _snapshot(self, slot: int) -> dict[str, Any]:
        game_i, seat = self.env.slot(slot)
        return turn_snapshot(self.env.save(int(game_i)), int(seat))

    def _flush(self, slot: int) -> None:
        st = self.state[slot]
        if st["snap"] is not None:
            self.acc.add(
                st["snap"],
                unspent_gold_at_end=st["unspent"],
                actions_this_turn=int(st["actions"]),
                move_undo=move_undo_count(st["moves"]),
                sell_opportunity=bool(st["sell_opp"]),
                sold=bool(st["sold"]),
            )

    def before_act(self, slot: int, features_row: np.ndarray) -> None:
        st = self.state.get(slot)
        if st is None:
            return
        turn = float(features_row[F_TURN])
        if st["turn"] is None or turn != st["turn"]:
            self._flush(slot)
            fresh = self._fresh()
            fresh["turn"] = turn
            fresh["snap"] = self._snapshot(slot)
            self.state[slot] = fresh

    def before_step(self, slot: int, action: int, filtered_mask_row: np.ndarray | None = None) -> None:
        st = self.state.get(slot)
        if st is None:
            return
        if filtered_mask_row is not None and bool(np.asarray(filtered_mask_row)[A_SELL_START:A_SELL_END].any()):
            st["sell_opp"] = True
        st["pending_gold"] = self._snapshot(slot)["gold"] if int(action) == 0 else None

    def after_step(self, slot: int, action: int, accepted: bool) -> None:
        st = self.state.get(slot)
        if st is None or not accepted:
            return
        a = int(action)
        st["actions"] += 1
        if a >= A_MOVE_START:
            frm, to = divmod(a - A_MOVE_START, 7)
            st["moves"].append((frm, to))
        if A_SELL_START <= a < A_SELL_END:
            st["sold"] = True
        if a == 0 and st["pending_gold"] is not None:
            st["unspent"] = int(st["pending_gold"])

    def finish(self, slot: int) -> None:
        if slot in self.state:
            self._flush(slot)
            del self.state[slot]

    def finish_all(self) -> None:
        for slot in list(self.state):
            self.finish(slot)


def _diag_slots(n_slots: int, frac: float, seed: int, candidate_slots: np.ndarray | None = None) -> np.ndarray:
    if frac <= 0.0 or n_slots <= 0:
        return np.zeros(0, dtype=np.int64)
    pool = np.arange(n_slots, dtype=np.int64) if candidate_slots is None else np.asarray(candidate_slots, dtype=np.int64)
    if len(pool) == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(len(pool), max(1, int(round(frac * len(pool)))))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(pool, size=k, replace=False)).astype(np.int64)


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
    max_wave_steps: int = 4000,
    max_consecutive_rejected: int = 10,
    diag_sample_frac: float = 0.0,
    diag_rng_seed: int = 0,
    calib: bool = False,
    opponent_mixer: Any | None = None,
    library_factory: Callable[[int, int], Any] | None = None,
    reward_schedule: PlacementRewardSchedule | None = None,
    total_decisions: int = 0,
) -> RolloutBatch | None:
    """Collect wave-complete, strictly on-policy episodes until `target_decisions` is reached.

    Every wave starts fresh games and finishes all `n_slots` episodes before starting another wave,
    eliminating both cross-iteration off-policy staleness and early-elimination survivorship bias.

    Safety fuses prevent a single pathological simulator state (e.g., an all-zero legal mask,
    repeatedly rejected actions, or an ultra-long stalled wave) from hanging multi-GPU DDP ranks:
    affected slots are force-finalized as truncated episodes (`placement=0`) with a warning log.
    Fuse-truncated episodes bootstrap from V(successor state) — the observation *after* the slot's
    last action — or 0.0 when no legal successor observation exists (all-zero mask).

    Telemetry (`RolloutBatch.stats`): `rejected_actions`/`rejected_rate`, `filter_cap_hits`,
    `timing` (seconds: `env_step` = step+observe, `obs_encode`, `inference`, `rollout_other`),
    `diag` (per-turn summary of `diag_sample_frac` sampled slots, seeded by
    `diag_rng_seed + wave_idx`), and with `calib=True` the `value_calib` probe.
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
    completed_tables = 0
    truncated_games = 0
    placement_sum = 0.0
    valid_placement_games = 0
    top1_count = 0
    top4_count = 0
    wave_fuse_triggered = 0
    total_rejected_actions = 0
    total_cap_hits = 0
    filter_hits_totals = {"freeze": 0, "cancel": 0, "move_cap": 0, "move_undo": 0, "empty_fallback": 0}
    boot_counts = {"successor": 0, "zero": 0, "last_value": 0}
    calib_raw = np.zeros((len(CALIB_BUCKETS), 4), dtype=np.float64)
    diag_acc = TurnStatsAccumulator()
    opponent_exposure: dict[str, int] = {}
    table_outcomes: list[dict[str, Any]] = []
    t_env = 0.0
    t_encode = 0.0
    t_infer = 0.0
    t_snapshot_infer = 0.0
    t_lib_inject = 0.0
    lib_inject_calls = 0
    lib_inject_fail = 0
    lib_scale_n = 0
    lib_scale_in_half_to_two = 0
    t_start = time.perf_counter()

    def _finalize_slot(sb: dict[str, list], placement: int, bootstrap_value: float | None = None) -> None:
        nonlocal collected_decisions, completed_games, truncated_games
        nonlocal placement_sum, valid_placement_games, top1_count, top4_count
        if len(sb["action"]) == 0:
            completed_games += 1
            if int(placement) == 0:
                truncated_games += 1
            return
        r_arr = np.asarray(sb["reward"], dtype=np.float32)
        v_arr = np.asarray(sb["value"], dtype=np.float32)
        if int(placement) == 0:
            if bootstrap_value is None:
                # Simulator-guard truncation (engine placement 0): no successor observation exists
                # for a done slot, so keep the legacy last-value bootstrap (counted separately).
                boot = float(v_arr[-1])
                boot_counts["last_value"] += 1
            else:
                boot = float(bootstrap_value)
        else:
            boot = 0.0
        fin = finalize_episode(
            rewards=r_arr,
            values=v_arr,
            placement=placement,
            bootstrap_value=boot,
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

        if calib and not fin["truncated"]:
            t_len = len(r_arr)
            b_idx = _calib_bucket_index(np.arange(t_len - 1, -1, -1))
            mc = discounted_returns(r_arr, gamma=gamma)
            np.add.at(calib_raw[:, 0], b_idx, 1.0)
            np.add.at(calib_raw[:, 1], b_idx, v_arr.astype(np.float64))
            np.add.at(calib_raw[:, 2], b_idx, np.asarray(fin["returns"], dtype=np.float64))
            np.add.at(calib_raw[:, 3], b_idx, mc)

        collected_decisions += len(sb["action"])
        completed_games += 1
        if fin["truncated"]:
            truncated_games += 1
        else:
            valid_placement_games += 1
            placement_sum += float(placement)
            if placement == 1:
                top1_count += 1
            if placement <= 4:
                top4_count += 1

    def _successor_values(cur_obs: dict[str, np.ndarray], slots: np.ndarray) -> dict[int, float | None]:
        """V(s') on the current observation for `slots`; None where the successor mask is all-zero."""
        nonlocal t_encode, t_infer
        slots = np.asarray(slots, dtype=np.int64)
        out: dict[int, float | None] = {int(s): None for s in slots}
        if len(slots) == 0:
            return out
        m_rows = np.asarray(cur_obs["action_mask"][slots], dtype=bool)
        legal = m_rows.any(axis=1)
        ok = slots[legal]
        if len(ok) == 0:
            return out
        t0 = time.perf_counter()
        batch_t = adapter.encode_batch(cur_obs["features"][ok], cur_obs["cards"][ok], device=device)
        mask_t = torch.from_numpy(m_rows[legal]).to(device, non_blocking=True)
        t1 = time.perf_counter()
        with _amp_context(device, amp_dtype):
            _, v_t, _ = raw_model(batch_t, mask_t)
        v_np = v_t.float().cpu().numpy()
        t_encode += t1 - t0
        t_infer += time.perf_counter() - t1
        for s, v in zip(ok, v_np):
            out[int(s)] = float(v)
        return out

    def _finalize_fuse(sb: dict[str, list], v_succ: float | None) -> None:
        if len(sb["action"]) > 0:
            boot_counts["successor" if v_succ is not None else "zero"] += 1
        _finalize_slot(sb, placement=0, bootstrap_value=0.0 if v_succ is None else v_succ)

    try:
        while collected_decisions < target_decisions:
            if should_stop is not None and should_stop():
                return None

            wave_idx = runner.state_dict().get("wave_counter", 0)
            plan = None
            if opponent_mixer is not None:
                plan = opponent_mixer.plan_wave(runner.n_games, wave_idx)
                t0 = time.perf_counter()
                env = runner.make_wave_env(controlled=plan.controlled)
                t_env += time.perf_counter() - t0
            else:
                t0 = time.perf_counter()
                env = runner.make_wave_env()
                t_env += time.perf_counter() - t0
            n_slots = env.n_slots
            is_learner = (
                plan.is_learner_slot
                if plan is not None
                else np.ones(n_slots, dtype=bool)
            )
            is_library = (
                plan.is_library_slot
                if (plan is not None and plan.is_library_slot is not None)
                else np.zeros(n_slots, dtype=bool)
            )
            has_library = bool(is_library.any())
            lib_ctls: list[Any] | None = None
            last_inj_f: np.ndarray | None = None
            if has_library:
                if library_factory is None or plan is None or not plan.game_library_seats:
                    raise ValueError("WaveSeatPlan has library seats, but library_factory / game_library_seats is missing")
                lib_ctls = [library_factory(int(wave_idx), g) for g in range(plan.n_games)]
                last_inj_f = np.full(plan.n_games, -1.0, dtype=np.float32)
            learner_slots = np.flatnonzero(is_learner)
            action_filter = ActionFilter.from_model(n_slots, raw_model)

            snap_by_sha: dict[str, np.ndarray] = {}
            snap_filters: dict[str, ActionFilter] = {}
            snap_models: dict[str, Any] = {}
            snap_ckpt_by_sha: dict[str, str] = {}
            snap_amp_dtype = (
                opponent_mixer.resolve_snapshot_amp_dtype(amp_dtype)
                if opponent_mixer is not None and hasattr(opponent_mixer, "resolve_snapshot_amp_dtype")
                else amp_dtype
            )
            if plan is not None:
                sha_lists: dict[str, list[int]] = {}
                for s_idx_i, (opp_name, opp_sha) in enumerate(zip(plan.slot_opp_name, plan.slot_opp_sha)):
                    if opp_sha is not None and opp_name is not None:
                        sha_lists.setdefault(opp_sha, []).append(s_idx_i)
                        if opp_sha not in snap_ckpt_by_sha:
                            snap_ckpt_by_sha[opp_sha] = opponent_mixer.pool.get_entry(opp_name)["ckpt_path"]
                for sha, s_list in sha_lists.items():
                    snap_by_sha[sha] = np.asarray(s_list, dtype=np.int64)
                    snap_m = opponent_mixer.get_model(sha, snap_ckpt_by_sha[sha])
                    snap_models[sha] = snap_m
                    snap_filters[sha] = ActionFilter.from_model(n_slots, snap_m)

            slot_done = np.zeros(n_slots, dtype=bool)
            slot_placement = np.zeros(n_slots, dtype=np.int64)
            slot_truncated = np.zeros(n_slots, dtype=bool)
            consec_rejected = np.zeros(n_slots, dtype=np.int64)
            wave_steps = 0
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
            diag: _DiagTracker | None = None
            if diag_sample_frac > 0.0 and hasattr(env, "slot") and hasattr(env, "save"):
                d_slots = _diag_slots(
                    n_slots,
                    float(diag_sample_frac),
                    int(diag_rng_seed) + int(wave_idx),
                    candidate_slots=learner_slots,
                )
                if len(d_slots) > 0:
                    diag = _DiagTracker(env, d_slots, diag_acc)

            t0 = time.perf_counter()
            obs = env.observe()
            t_env += time.perf_counter() - t0
            try:
                while not slot_done.all():
                    if should_stop is not None and should_stop():
                        return None

                    wave_steps += 1
                    if max_wave_steps > 0 and wave_steps > max_wave_steps:
                        stuck_slots = np.flatnonzero(~slot_done)
                        print(
                            f"[episode_buffer] WARNING: Wave {wave_idx} exceeded max_wave_steps={max_wave_steps}; "
                            f"force-truncating {len(stuck_slots)} stuck slot(s): {stuck_slots.tolist()}",
                            flush=True,
                        )
                        wave_fuse_triggered += len(stuck_slots)
                        stuck_learners = stuck_slots[is_learner[stuck_slots]]
                        # `obs` is the observation after each slot's last action -> successor state
                        v_succ = _successor_values(obs, stuck_learners)
                        for s_i in stuck_slots:
                            slot_done[s_i] = True
                            slot_truncated[s_i] = True
                            if is_learner[s_i]:
                                if diag is not None:
                                    diag.finish(int(s_i))
                                _finalize_fuse(slot_buf[int(s_i)], v_succ[int(s_i)])
                        break

                    # Stage 2C: inject calibrated library seats at the start of each Recruit turn per game
                    if lib_ctls is not None and last_inj_f is not None and plan is not None and plan.game_library_seats is not None:
                        injected_games: list[int] = []
                        ready_now = obs["ready"]
                        feats_now = obs["features"]
                        for g_i in range(plan.n_games):
                            g0 = g_i * plan.n_ctrl
                            g1 = g0 + plan.n_ctrl
                            if bool(slot_done[g0:g1].all()):
                                continue
                            g_slots = np.arange(g0, g1, dtype=np.int64)
                            g_ready = g_slots[ready_now[g_slots] & ~slot_done[g_slots]]
                            if g_ready.size == 0:
                                continue
                            g_lrn = g_ready[is_learner[g_ready]]
                            probe_s = int(g_lrn[0]) if g_lrn.size > 0 else int(g_ready[0])
                            f_val = float(feats_now[probe_s, F_TURN])
                            if f_val == last_inj_f[g_i]:
                                continue
                            last_inj_f[g_i] = f_val
                            t_i0 = time.perf_counter()
                            inj_info = lib_ctls[g_i].on_turn_start(env, g_i, plan.game_library_seats[g_i], turn=-1)
                            t_lib_inject += time.perf_counter() - t_i0
                            if inj_info.get("injected"):
                                injected_games.append(g_i)
                        if injected_games:
                            t0 = time.perf_counter()
                            obs = env.observe()
                            t_env += time.perf_counter() - t0
                            reverted = False
                            for g_i in injected_games:
                                g0 = g_i * plan.n_ctrl
                                g1 = g0 + plan.n_ctrl
                                g_slots = np.arange(g0, g1, dtype=np.int64)
                                g_ready = g_slots[obs["ready"][g_slots] & ~slot_done[g_slots]]
                                if g_ready.size > 0 and not bool(obs["action_mask"][g_ready].any(axis=1).all()):
                                    lib_ctls[g_i].revert(env, g_i)
                                    reverted = True
                            if reverted:
                                t0 = time.perf_counter()
                                obs = env.observe()
                                t_env += time.perf_counter() - t0

                    ready = obs["ready"]
                    active_idx = np.flatnonzero(ready & ~slot_done)
                    actions_arr = np.zeros(n_slots, dtype=np.int64)

                    # Dummy legal action for already-completed slots waiting for wave tail
                    tail_idx = np.flatnonzero(ready & slot_done)
                    if len(tail_idx) > 0:
                        actions_arr[tail_idx] = obs["action_mask"][tail_idx].argmax(axis=1)

                    # Guard 1: detect impossible all-zero legal mask on any active slot before sampling
                    if len(active_idx) > 0:
                        m_raw = obs["action_mask"][active_idx]
                        has_legal = m_raw.any(axis=1)
                        if not bool(has_legal.all()):
                            bad_slots = active_idx[~has_legal]
                            print(
                                f"[episode_buffer] WARNING: Wave {wave_idx} step {wave_steps} hit all-zero "
                                f"action_mask on slot(s) {bad_slots.tolist()}; force-truncating.",
                                flush=True,
                            )
                            wave_fuse_triggered += len(bad_slots)
                            for s_i in bad_slots:
                                slot_done[s_i] = True
                                slot_truncated[s_i] = True
                                if is_learner[s_i]:
                                    if diag is not None:
                                        diag.finish(int(s_i))
                                    # Successor observation has no legal action -> bootstrap 0.0
                                    _finalize_fuse(slot_buf[int(s_i)], None)
                            active_idx = active_idx[has_legal]
                            if slot_done.all():
                                break

                    # Stage 2C: library seats end turn / resolve pending choices, with per-game stall fuse
                    if lib_ctls is not None and plan is not None and len(active_idx) > 0:
                        lib_active = active_idx[is_library[active_idx]]
                        stalled_games: set[int] = set()
                        ticked_games: set[int] = set()
                        for s_i in lib_active:
                            si = int(s_i)
                            g_i = si // plan.n_ctrl
                            if g_i in stalled_games:
                                continue
                            actions_arr[si] = lib_ctls[g_i].act(obs["action_mask"][si])
                            if g_i not in ticked_games:
                                ticked_games.add(g_i)
                                if lib_ctls[g_i].tick(float(obs["features"][si, F_TURN])):
                                    stalled_games.add(g_i)
                        if stalled_games:
                            stall_slots_list: list[int] = []
                            for g_i in sorted(stalled_games):
                                g0 = g_i * plan.n_ctrl
                                g1 = g0 + plan.n_ctrl
                                for s_i in range(g0, g1):
                                    if not slot_done[s_i]:
                                        stall_slots_list.append(s_i)
                            if stall_slots_list:
                                stall_arr = np.asarray(stall_slots_list, dtype=np.int64)
                                print(
                                    f"[episode_buffer] WARNING: Wave {wave_idx} library stall fuse triggered "
                                    f"on game(s) {sorted(stalled_games)}; force-truncating {len(stall_arr)} slot(s).",
                                    flush=True,
                                )
                                wave_fuse_triggered += len(stall_arr)
                                stall_learners = stall_arr[is_learner[stall_arr]]
                                v_succ = _successor_values(obs, stall_learners)
                                for s_i in stall_arr:
                                    slot_done[s_i] = True
                                    slot_truncated[s_i] = True
                                    if is_learner[s_i]:
                                        if diag is not None:
                                            diag.finish(int(s_i))
                                        _finalize_fuse(slot_buf[int(s_i)], v_succ[int(s_i)])
                                active_idx = active_idx[~slot_done[active_idx]]
                                if slot_done.all():
                                    break

                    learner_active = active_idx[is_learner[active_idx]] if len(active_idx) > 0 else active_idx
                    step_meta: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]] = {}
                    if len(learner_active) > 0:
                        f_act = obs["features"][learner_active]
                        c_act = obs["cards"][learner_active]
                        if diag is not None:
                            for k, slot_i in enumerate(learner_active):
                                diag.before_act(int(slot_i), f_act[k])
                        m_act = action_filter.apply(f_act, obs["action_mask"][learner_active], learner_active)
                        t0 = time.perf_counter()
                        batch_t = adapter.encode_batch(f_act, c_act, device=device)
                        mask_t = torch.from_numpy(m_act).to(device, non_blocking=True)
                        t1 = time.perf_counter()

                        with _amp_context(device, amp_dtype):
                            act_t, lp_t, val_t = raw_model.act(batch_t, mask_t, deterministic=False)

                        act_np = act_t.cpu().numpy()
                        lp_np = lp_t.cpu().numpy()
                        val_np = val_t.cpu().numpy()
                        t_encode += t1 - t0
                        t_infer += time.perf_counter() - t1
                        actions_arr[learner_active] = act_np

                        for k, slot_i in enumerate(learner_active):
                            step_meta[int(slot_i)] = (
                                f_act[k],
                                c_act[k],
                                m_act[k],
                                int(act_np[k]),
                                float(lp_np[k]),
                                float(val_np[k]),
                            )
                            if diag is not None:
                                diag.before_step(int(slot_i), int(act_np[k]), m_act[k])

                    # Frozen snapshot seats: batched by weight sha256, identical ActionFilter, NEVER in RolloutBatch.
                    # Single encode + single H2D + deferred single D2H sync avoids per-snapshot CUDA stalls.
                    snap_moved: list[tuple[str, np.ndarray]] = []
                    if snap_by_sha and len(active_idx) > 0:
                        snap_groups: list[tuple[str, np.ndarray, np.ndarray]] = []
                        for sha, sha_slots in snap_by_sha.items():
                            s_idx = sha_slots[ready[sha_slots] & ~slot_done[sha_slots]]
                            if s_idx.size == 0:
                                continue
                            f_s = obs["features"][s_idx]
                            m_s = snap_filters[sha].apply(f_s, obs["action_mask"][s_idx], s_idx)
                            snap_groups.append((sha, s_idx, m_s))
                            snap_moved.append((sha, s_idx))
                        if snap_groups:
                            t_s0 = time.perf_counter()
                            if len(snap_groups) == 1:
                                sha0, s_idx0, m_s0 = snap_groups[0]
                                b_s = adapter.encode_batch(
                                    obs["features"][s_idx0], obs["cards"][s_idx0], device=device
                                )
                                mt_s = torch.from_numpy(m_s0).to(device, non_blocking=True)
                                with _amp_context(device, snap_amp_dtype):
                                    a_s, _, _ = snap_models[sha0].act(b_s, mt_s, deterministic=False)
                                actions_arr[s_idx0] = a_s.cpu().numpy()
                            else:
                                all_s_idx = np.concatenate([g[1] for g in snap_groups], axis=0)
                                all_m_s = np.concatenate([g[2] for g in snap_groups], axis=0)
                                b_all = adapter.encode_batch(
                                    obs["features"][all_s_idx], obs["cards"][all_s_idx], device=device
                                )
                                mt_all = torch.from_numpy(all_m_s).to(device, non_blocking=True)
                                acts_gpu: list[torch.Tensor] = []
                                offset = 0
                                with _amp_context(device, snap_amp_dtype):
                                    for sha, s_idx, _ in snap_groups:
                                        end = offset + int(s_idx.size)
                                        b_sub = {k: v[offset:end] for k, v in b_all.items()}
                                        mt_sub = mt_all[offset:end]
                                        offset = end
                                        a_s, _, _ = snap_models[sha].act(b_sub, mt_sub, deterministic=False)
                                        acts_gpu.append(a_s)
                                actions_arr[all_s_idx] = torch.cat(acts_gpu, dim=0).cpu().numpy()
                            t_snapshot_infer += time.perf_counter() - t_s0

                    t0 = time.perf_counter()
                    rewards, dones, info = env.step(actions_arr)
                    t_env += time.perf_counter() - t0
                    placements = info["placement"]
                    rejected = info.get("rejected")
                    rejected_np = (
                        np.asarray(rejected, dtype=bool) if rejected is not None else np.zeros(n_slots, dtype=bool)
                    )

                    # Record Move/Cancel quotas ONLY for actions accepted by the engine (learner + snapshots)
                    if len(learner_active) > 0:
                        accepted = ~rejected_np[learner_active]
                        if bool(accepted.any()):
                            action_filter.record(learner_active[accepted], actions_arr[learner_active[accepted]])
                        total_rejected_actions += int((~accepted).sum())
                        if diag is not None:
                            for slot_i, acc_i in zip(learner_active, accepted):
                                diag.after_step(int(slot_i), int(actions_arr[slot_i]), bool(acc_i))
                    for sha, s_idx in snap_moved:
                        s_acc = ~rejected_np[s_idx]
                        if bool(s_acc.any()):
                            snap_filters[sha].record(s_idx[s_acc], actions_arr[s_idx[s_acc]])

                    # ONLY learner steps enter slot_buf -> RolloutBatch (Review Focus 3)
                    for slot_i, (fi, ci, mi, ai, lpi, vi) in step_meta.items():
                        sb = slot_buf[slot_i]
                        sb["features"].append(fi)
                        sb["cards"].append(ci)
                        sb["mask"].append(mi)
                        sb["action"].append(ai)
                        sb["log_prob"].append(lpi)
                        sb["value"].append(vi)
                        sb["reward"].append(float(rewards[slot_i]))

                    # Handle episodes that finished on this step (even if eliminated during combat
                    # without acting on last tick)
                    newly_done = np.flatnonzero(dones & ~slot_done)
                    for slot_i in newly_done:
                        slot_done[slot_i] = True
                        pl_val = int(placements[slot_i])
                        slot_placement[slot_i] = pl_val
                        if pl_val == 0:
                            slot_truncated[slot_i] = True
                        if not is_learner[slot_i]:
                            continue
                        if diag is not None:
                            diag.finish(int(slot_i))
                        sb = slot_buf[int(slot_i)]
                        if len(sb["action"]) == 0:
                            continue
                        # If terminal reward arrived on a combat tick where this slot did not act,
                        # attach it to its last action
                        if int(slot_i) not in step_meta and float(rewards[slot_i]) != 0.0:
                            sb["reward"][-1] += float(rewards[slot_i])
                        if reward_schedule is not None and 1 <= pl_val <= 8:
                            sb["reward"][-1] += reward_schedule.delta_for_placement(pl_val, total_decisions)
                        _finalize_slot(sb, pl_val)

                    # Guard 2: detect consecutive rejected actions on active, still-unfinished slots
                    # (applies to BOTH learner and snapshot slots).
                    rejected_fuse_learners: list[int] = []
                    if rejected is not None and max_consecutive_rejected > 0:
                        for slot_i in active_idx:
                            s_int = int(slot_i)
                            if slot_done[s_int]:
                                continue
                            if bool(rejected_np[s_int]):
                                consec_rejected[s_int] += 1
                                if consec_rejected[s_int] >= max_consecutive_rejected:
                                    print(
                                        f"[episode_buffer] WARNING: Wave {wave_idx} slot {s_int} had "
                                        f"{consec_rejected[s_int]} consecutive rejected actions; force-truncating.",
                                        flush=True,
                                    )
                                    wave_fuse_triggered += 1
                                    slot_done[s_int] = True
                                    slot_truncated[s_int] = True
                                    if is_learner[s_int]:
                                        rejected_fuse_learners.append(s_int)
                            else:
                                consec_rejected[s_int] = 0

                    if (not slot_done.all()) or rejected_fuse_learners:
                        t0 = time.perf_counter()
                        obs = env.observe()
                        t_env += time.perf_counter() - t0
                    if rejected_fuse_learners:
                        v_succ = _successor_values(obs, np.asarray(rejected_fuse_learners, dtype=np.int64))
                        for s_i in rejected_fuse_learners:
                            if diag is not None:
                                diag.finish(s_i)
                            _finalize_fuse(slot_buf[s_i], v_succ[s_i])
            finally:
                total_cap_hits += int(getattr(action_filter, "cap_hits", 0))
                f_stats = action_filter.filter_stats() if hasattr(action_filter, "filter_stats") else {}
                for fk in filter_hits_totals:
                    filter_hits_totals[fk] += int(f_stats.get(fk, 0))
                if diag is not None:
                    diag.finish_all()
                if lib_ctls is not None:
                    for ctl in lib_ctls:
                        lib_inject_calls += int(getattr(ctl, "inject_calls", 0))
                        lib_inject_fail += int(getattr(ctl, "inject_fail", 0))
                        lib_scale_n += int(getattr(ctl, "scale_n", 0))
                        lib_scale_in_half_to_two += int(getattr(ctl, "scale_in_half_to_two", 0))
                if plan is not None:
                    completed_tables += plan.n_games
                    for g in range(plan.n_games):
                        base = g * plan.n_ctrl
                        g_slots = range(base, base + plan.n_ctrl)
                        l_places: list[int] = []
                        opp_places: dict[str, list[int]] = {}
                        any_trunc = False
                        for s_i in g_slots:
                            if slot_truncated[s_i]:
                                any_trunc = True
                            if is_learner[s_i]:
                                if slot_placement[s_i] > 0:
                                    l_places.append(int(slot_placement[s_i]))
                            elif not is_library[s_i]:
                                opp_name = plan.slot_opp_name[s_i]
                                if opp_name is not None:
                                    opponent_exposure[opp_name] = opponent_exposure.get(opp_name, 0) + 1
                                    if slot_placement[s_i] > 0:
                                        opp_places.setdefault(opp_name, []).append(int(slot_placement[s_i]))
                        if not any_trunc and l_places and (opp_places or has_library):
                            table_outcomes.append(
                                {"learner_placements": l_places, "opp_placements": opp_places}
                            )
                else:
                    completed_tables += int(getattr(runner, "n_games", n_slots))
    finally:
        if was_training:
            raw_model.train()

    t_total = time.perf_counter() - t_start
    t_diag0 = time.perf_counter()
    diag_summary = diag_acc.summary()
    diag_state = diag_acc.state_dict()
    val_calib = summarize_value_calib(calib_raw) if calib else None
    t_diag_summary = time.perf_counter() - t_diag0

    timing = {
        "env_step": float(t_env),
        "obs_encode": float(t_encode),
        "inference": float(t_infer),
        "snapshot_infer": float(t_snapshot_infer),
        "library_inject": float(t_lib_inject),
        "rollout_other": float(max(0.0, t_total - t_env - t_encode - t_infer - t_snapshot_infer - t_lib_inject)),
        "diag_summary": float(t_diag_summary),
        "batch_pack": 0.0,
        "batch_pack_obs": 0.0,
        "batch_pack_1d": 0.0,
    }

    stats: dict[str, Any] = {
        "completed_games": float(completed_games),
        "completed_tables": float(completed_tables),
        "valid_placement_games": float(valid_placement_games),
        "truncated_games": float(truncated_games),
        "placement_sum": float(placement_sum),
        "top1_count": float(top1_count),
        "top4_count": float(top4_count),
        "truncated_game_rate": float(truncated_games) / max(1, completed_games),
        "avg_placement": placement_sum / max(1, valid_placement_games) if valid_placement_games > 0 else 4.5,
        "top1_rate": float(top1_count) / max(1, valid_placement_games),
        "top4_rate": float(top4_count) / max(1, valid_placement_games),
        "collected_decisions": float(collected_decisions),
        "wave_fuse_triggered": float(wave_fuse_triggered),
        "rejected_actions": float(total_rejected_actions),
        "rejected_rate": float(total_rejected_actions) / max(1, collected_decisions),
        "filter_cap_hits": float(total_cap_hits),
        "filter_hits": {k: int(v) for k, v in filter_hits_totals.items()},
        "truncated_bootstrap_successor": float(boot_counts["successor"]),
        "truncated_bootstrap_zero": float(boot_counts["zero"]),
        "truncated_bootstrap_last_value": float(boot_counts["last_value"]),
        "truncated_bootstrap_source": truncated_bootstrap_label(
            boot_counts["successor"], boot_counts["zero"], boot_counts["last_value"]
        ),
        "snapshot_infer_s": float(t_snapshot_infer),
        "library_inject_s": float(t_lib_inject),
        "library_inject_calls": float(lib_inject_calls),
        "library_inject_fail": float(lib_inject_fail),
        "library_scale_n": float(lib_scale_n),
        "library_scale_in_half_to_two": float(lib_scale_in_half_to_two),
        "opponent_exposure": dict(opponent_exposure),
        "table_outcomes": table_outcomes,
        "timing": timing,
        "diag": diag_summary,
        "diag_state": diag_state,
    }
    if calib:
        stats["value_calib"] = val_calib
        stats["value_calib_raw"] = calib_raw.reshape(-1).tolist()

    t_pack0 = time.perf_counter()
    obs_features = np.concatenate(all_features, axis=0)
    obs_cards = np.concatenate(all_cards, axis=0)
    obs_masks = np.concatenate(all_masks, axis=0)
    t_pack_obs = time.perf_counter() - t_pack0
    t_pack1 = time.perf_counter()
    batch = RolloutBatch(
        features=obs_features,
        cards=obs_cards,
        action_mask=obs_masks,
        actions=np.concatenate(all_actions, axis=0),
        old_log_probs=np.concatenate(all_log_probs, axis=0),
        values=np.concatenate(all_values, axis=0),
        returns=np.concatenate(all_returns, axis=0),
        advantages=np.concatenate(all_advs, axis=0),
        placements=np.concatenate(all_placements, axis=0),
        has_placement=np.concatenate(all_has_placement, axis=0),
        stats=stats,
    )
    t_pack_1d = time.perf_counter() - t_pack1
    timing["batch_pack_obs"] = float(t_pack_obs)
    timing["batch_pack_1d"] = float(t_pack_1d)
    timing["batch_pack"] = float(time.perf_counter() - t_pack0)
    return batch


class FixedStepRolloutCollector:
    """Persistent fixed-horizon on-policy collector (Stage 3 / Paper Table 7 style).

    Maintains a single persistent `taverngym.BatchEnv` with `n_games` concurrent games
    (e.g. 256-512 games/GPU), advancing exactly `rollout_steps` synchronous steps per iteration
    using zero-copy `observe_into()` when available. Finished episodes auto-reset inside Rust;
    in-flight episodes at the horizon boundary are finalized immediately with exact GAE bootstrap
    `V(s_{T+1})` so zero stale trajectories carry across policy updates.
    """

    def __init__(
        self,
        runner: EnvRunner,
        *,
        controlled: tuple[int, ...] | None = None,
        library: dict[str, Any] | None = None,
        reuse_obs_buffers: bool = False,
    ) -> None:
        """Initialize persistent fixed-step rollout collector.

        Args:
            reuse_obs_buffers: When `True`, pack `(features, cards, action_mask)` into a
                double-buffered pair of reusable NumPy arrays (`np.concatenate(..., out=...)`)
                to eliminate per-iteration ~750 MB Linux kernel mmap/page-fault stalls during
                synchronous PPO loops. Lifetime contract when `True`: the batch returned by
                call `t` remains valid through call `t+1` and its observation buffers are
                overwritten on call `t+2`. Keep `False` (default) when retaining multiple
                batches simultaneously.
        """
        self.runner = runner
        self._controlled = tuple(int(c) for c in (runner.controlled if controlled is None else controlled))
        if (
            len(self._controlled) == 0
            or len(self._controlled) > 8
            or any(c < 0 or c >= 8 for c in self._controlled)
            or len(set(self._controlled)) != len(self._controlled)
        ):
            raise ValueError(
                f"FixedStepRolloutCollector requires 1..8 distinct controlled seats in 0..7 "
                f"(got controlled={self._controlled})."
            )
        self._library = dict(library) if library is not None else runner.library
        self._reuse_obs_buffers: bool = bool(reuse_obs_buffers)
        self._env: Any | None = None
        self._use_observe_into: bool = False
        self._obs_buf: dict[str, np.ndarray] | None = None
        self._action_filter: ActionFilter | None = None
        self._consec_rejected: np.ndarray | None = None
        self._game_steps: np.ndarray | None = None
        self._slot_alive: np.ndarray | None = None
        self._ep_indices: np.ndarray | None = None
        self._reset_counter: int = 0
        self._iter_counter: int = 0
        # Double-buffered observation pack arrays (used only when reuse_obs_buffers=True)
        self._pack_bufs: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None, None]
        self._pack_slot: int = 0

    def _pack_obs_into_buffer(
        self,
        all_features: list[np.ndarray],
        all_cards: list[np.ndarray],
        all_masks: list[np.ndarray],
        *,
        capacity_hint: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._reuse_obs_buffers:
            return (
                np.concatenate(all_features, axis=0),
                np.concatenate(all_cards, axis=0),
                np.concatenate(all_masks, axis=0),
            )
        total_n = sum(int(a.shape[0]) for a in all_features)
        f_tail = all_features[0].shape[1:]
        c_tail = all_cards[0].shape[1:]
        m_tail = all_masks[0].shape[1:]
        f_dt = all_features[0].dtype
        c_dt = all_cards[0].dtype
        m_dt = all_masks[0].dtype

        slot = self._pack_slot
        self._pack_slot ^= 1
        cur = self._pack_bufs[slot]
        needs_alloc = (
            cur is None
            or cur[0].shape[0] < total_n
            or cur[0].shape[1:] != f_tail
            or cur[1].shape[1:] != c_tail
            or cur[2].shape[1:] != m_tail
            or cur[0].dtype != f_dt
            or cur[1].dtype != c_dt
            or cur[2].dtype != m_dt
        )
        if needs_alloc:
            cap = max(total_n, int(capacity_hint))
            cur = (
                np.empty((cap, *f_tail), dtype=f_dt),
                np.empty((cap, *c_tail), dtype=c_dt),
                np.empty((cap, *m_tail), dtype=m_dt),
            )
            self._pack_bufs[slot] = cur

        bf, bc, bm = cur
        obs_features = bf[:total_n]
        obs_cards = bc[:total_n]
        obs_masks = bm[:total_n]
        np.concatenate(all_features, axis=0, out=obs_features)
        np.concatenate(all_cards, axis=0, out=obs_cards)
        np.concatenate(all_masks, axis=0, out=obs_masks)
        return obs_features, obs_cards, obs_masks

    def _ensure_env(self, raw_model: torch.nn.Module) -> Any:
        if self._env is None:
            self._env = self.runner.make_wave_env(controlled=self._controlled, library=self._library)
            self._use_observe_into = hasattr(self._env, "observe_into")
            self._obs_buf = None
            n_slots = int(self._env.n_slots)
            self._action_filter = ActionFilter.from_model(n_slots, raw_model)
            self._consec_rejected = np.zeros(n_slots, dtype=np.int64)
            self._game_steps = np.zeros(n_slots, dtype=np.int64)
        n_slots = int(self._env.n_slots)
        n_ctrl = len(self._controlled)
        n_games = int(getattr(self._env, "n_games", n_slots // max(1, n_ctrl)))
        if self._slot_alive is None:
            self._slot_alive = np.ones(n_slots, dtype=bool)
        if self._ep_indices is None:
            self._ep_indices = np.asarray(
                [int(self._env.episode_index(g)) if hasattr(self._env, "episode_index") else 0 for g in range(n_games)],
                dtype=np.int64,
            )
        return self._env

    def _observe(self) -> dict[str, np.ndarray]:
        assert self._env is not None
        if self._use_observe_into:
            self._obs_buf = self._env.observe_into(self._obs_buf)
            return self._obs_buf
        return self._env.observe()

    def _reset_game(self, game_i: int) -> None:
        """Replace a single stuck/fused game inside the persistent BatchEnv without disturbing peers."""
        import taverngym

        assert self._env is not None
        self._reset_counter += 1
        old_index = int(self._env.episode_index(int(game_i))) if hasattr(self._env, "episode_index") else 0
        reseed = int(self.runner.base_seed) + 7_000_003 + self._reset_counter * 104_729 + int(game_i)
        kwargs: dict[str, Any] = {
            "n_games": 1,
            "seed": reseed,
            "controlled": self._controlled,
            "config": self.runner.config,
            "threads": 1,
        }
        if self._library is not None:
            kwargs["library"] = self._library
        fresh = taverngym.BatchEnv(**kwargs)
        raw_saved = fresh.save(0)
        if self._library is not None:
            st = json.loads(raw_saved)
            # Advance Episode.index past prior episodes so Rust LibrarySpec::game_seed(gi, index)
            # never replays index-0 opponent draws after a fuse reset.
            st["index"] = (old_index + 1 + self._reset_counter * 1009) & 0xFFFFFFFFFFFFFFFF
            st["lib_turn"] = []
            raw_saved = json.dumps(st)
        self._env.load(int(game_i), raw_saved)

        n_ctrl = len(self._controlled)
        g_slots = np.arange(int(game_i) * n_ctrl, (int(game_i) + 1) * n_ctrl, dtype=np.int64)
        if self._action_filter is not None:
            self._action_filter.reset_slots(g_slots)
        if self._consec_rejected is not None:
            self._consec_rejected[g_slots] = 0
        if self._game_steps is not None:
            self._game_steps[g_slots] = 0
        if self._slot_alive is not None:
            self._slot_alive[g_slots] = True
        if self._ep_indices is not None and int(game_i) < len(self._ep_indices):
            if hasattr(self._env, "episode_index"):
                self._ep_indices[int(game_i)] = int(self._env.episode_index(int(game_i)))

    @torch.no_grad()
    def collect(
        self,
        model: torch.nn.Module,
        adapter: ObsAdapter,
        rollout_steps: int,
        device: torch.device,
        gamma: float = 1.0,
        gae_lambda: float = 0.995,
        amp_dtype: torch.dtype | None = None,
        should_stop: Callable[[], bool] | None = None,
        max_episode_steps: int = 4000,
        max_consecutive_rejected: int = 10,
        diag_sample_frac: float = 0.0,
        diag_rng_seed: int = 0,
        calib: bool = False,
        reward_schedule: PlacementRewardSchedule | None = None,
        total_decisions: int = 0,
    ) -> RolloutBatch | None:
        if rollout_steps <= 0:
            raise ValueError(f"rollout_steps must be positive, got {rollout_steps}")

        raw_model = model.module if hasattr(model, "module") else model
        was_training = raw_model.training
        raw_model.eval()

        t_start = time.perf_counter()
        t0_init = time.perf_counter()
        env = self._ensure_env(raw_model)
        t_env = time.perf_counter() - t0_init

        assert (
            self._action_filter is not None
            and self._consec_rejected is not None
            and self._game_steps is not None
            and self._slot_alive is not None
            and self._ep_indices is not None
        )
        action_filter = self._action_filter
        consec_rejected = self._consec_rejected
        game_steps = self._game_steps
        slot_alive = self._slot_alive
        ep_indices = self._ep_indices
        n_slots = int(env.n_slots)
        n_ctrl = len(self._controlled)
        self._iter_counter += 1

        cap_hits_before = int(getattr(action_filter, "cap_hits", 0))
        f_stats_before = action_filter.filter_stats() if hasattr(action_filter, "filter_stats") else {}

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

        def _empty_sb() -> dict[str, list]:
            return {
                "features": [],
                "cards": [],
                "mask": [],
                "action": [],
                "log_prob": [],
                "value": [],
                "reward": [],
            }

        slot_buf: list[dict[str, list]] = [_empty_sb() for _ in range(n_slots)]

        collected_decisions = 0
        completed_games = 0
        valid_placement_games = 0
        truncated_games = 0
        horizon_truncated_segments = 0
        placement_sum = 0.0
        top1_count = 0
        top4_count = 0
        wave_fuse_triggered = 0
        total_rejected_actions = 0
        cross_horizon_terminal_slots = 0
        boot_counts = {"successor": 0, "zero": 0, "last_value": 0}
        calib_raw = np.zeros((len(CALIB_BUCKETS), 4), dtype=np.float64)
        diag_acc = TurnStatsAccumulator()
        diag: _DiagTracker | None = None
        if diag_sample_frac > 0.0:
            d_slots = _diag_slots(n_slots, diag_sample_frac, diag_rng_seed + self._iter_counter)
            if len(d_slots) > 0:
                diag = _DiagTracker(env, d_slots, diag_acc)

        t_encode = 0.0
        t_infer = 0.0

        def _emit_segment(
            sb: dict[str, list],
            placement: int,
            *,
            bootstrap_value: float | None = None,
            is_horizon_cutoff: bool = False,
        ) -> None:
            nonlocal collected_decisions, completed_games, valid_placement_games, truncated_games
            nonlocal horizon_truncated_segments, placement_sum, top1_count, top4_count

            if len(sb["action"]) == 0:
                if not is_horizon_cutoff:
                    completed_games += 1
                    if int(placement) == 0:
                        truncated_games += 1
                    else:
                        valid_placement_games += 1
                        placement_sum += float(placement)
                        if placement == 1:
                            top1_count += 1
                        if placement <= 4:
                            top4_count += 1
                return

            r_arr = np.asarray(sb["reward"], dtype=np.float32)
            v_arr = np.asarray(sb["value"], dtype=np.float32)
            if int(placement) == 0:
                if bootstrap_value is None:
                    boot = float(v_arr[-1])
                    boot_counts["last_value"] += 1
                else:
                    boot = float(bootstrap_value)
            else:
                boot = 0.0

            fin = finalize_episode(
                rewards=r_arr,
                values=v_arr,
                placement=placement,
                bootstrap_value=boot,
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

            if calib and not fin["truncated"] and not is_horizon_cutoff:
                t_len = len(r_arr)
                b_idx = _calib_bucket_index(np.arange(t_len - 1, -1, -1))
                mc = discounted_returns(r_arr, gamma=gamma)
                np.add.at(calib_raw[:, 0], b_idx, 1.0)
                np.add.at(calib_raw[:, 1], b_idx, v_arr.astype(np.float64))
                np.add.at(calib_raw[:, 2], b_idx, np.asarray(fin["returns"], dtype=np.float64))
                np.add.at(calib_raw[:, 3], b_idx, mc)

            collected_decisions += len(sb["action"])
            if is_horizon_cutoff:
                horizon_truncated_segments += 1
            else:
                completed_games += 1
                if fin["truncated"]:
                    truncated_games += 1
                else:
                    valid_placement_games += 1
                    placement_sum += float(placement)
                    if placement == 1:
                        top1_count += 1
                    if placement <= 4:
                        top4_count += 1

        def _successor_values_ready(cur_obs: dict[str, np.ndarray], slots: np.ndarray) -> dict[int, float | None]:
            """Compute V(s') only for slots that are ready and have a non-empty legal mask."""
            nonlocal t_encode, t_infer
            slots_arr = np.asarray(slots, dtype=np.int64)
            out: dict[int, float | None] = {int(s): None for s in slots_arr}
            if slots_arr.size == 0:
                return out
            ready_s = np.asarray(cur_obs["ready"][slots_arr], dtype=bool)
            m_rows = np.asarray(cur_obs["action_mask"][slots_arr], dtype=bool)
            valid = ready_s & m_rows.any(axis=1)
            ok = slots_arr[valid]
            if ok.size == 0:
                return out
            t0 = time.perf_counter()
            batch_t = adapter.encode_batch(cur_obs["features"][ok], cur_obs["cards"][ok], device=device)
            mask_t = torch.from_numpy(m_rows[valid]).to(device, non_blocking=True)
            t1 = time.perf_counter()
            with _amp_context(device, amp_dtype):
                _, v_t, _ = raw_model(batch_t, mask_t)
            v_np = v_t.float().cpu().numpy()
            t_encode += t1 - t0
            t_infer += time.perf_counter() - t1
            for s_i, v_i in zip(ok, v_np):
                out[int(s_i)] = float(v_i)
            return out

        stopped = False
        try:
            t0 = time.perf_counter()
            obs = self._observe()
            t_env += time.perf_counter() - t0

            for step_i in range(int(rollout_steps)):
                if should_stop is not None and should_stop():
                    stopped = True
                    break

                ready = np.asarray(obs["ready"], dtype=bool)
                active_idx = np.flatnonzero(ready)
                if active_idx.size > 0:
                    slot_alive[active_idx] = True

                # Fuse 1: all-zero legal mask on any ready slot -> force-truncate affected game(s) & reset
                if active_idx.size > 0:
                    m_raw = np.asarray(obs["action_mask"][active_idx], dtype=bool)
                    has_legal = m_raw.any(axis=1)
                    if not bool(has_legal.all()):
                        bad_slots = active_idx[~has_legal]
                        bad_games = sorted({int(s) // n_ctrl for s in bad_slots})
                        print(
                            f"[episode_buffer] WARNING: fixed_step iter {self._iter_counter} step {step_i} "
                            f"hit all-zero action_mask on slot(s) {bad_slots.tolist()}; resetting game(s) {bad_games}.",
                            flush=True,
                        )
                        for g_i in bad_games:
                            wave_fuse_triggered += 1
                            for si in range(g_i * n_ctrl, (g_i + 1) * n_ctrl):
                                if diag is not None:
                                    diag.finish(si)
                                if len(slot_buf[si]["action"]) > 0:
                                    boot_counts["zero"] += 1
                                    _emit_segment(slot_buf[si], placement=0, bootstrap_value=0.0)
                                    slot_buf[si] = _empty_sb()
                                elif bool(slot_alive[si]):
                                    _emit_segment(slot_buf[si], placement=0, bootstrap_value=0.0)
                            self._reset_game(g_i)
                        t0 = time.perf_counter()
                        obs = self._observe()
                        t_env += time.perf_counter() - t0
                        ready = np.asarray(obs["ready"], dtype=bool)
                        active_idx = np.flatnonzero(ready)
                        if active_idx.size > 0:
                            slot_alive[active_idx] = True
                            m_raw2 = np.asarray(obs["action_mask"][active_idx], dtype=bool)
                            if not bool(m_raw2.any(axis=1).all()):
                                still_bad = active_idx[~m_raw2.any(axis=1)].tolist()
                                raise RuntimeError(
                                    f"FixedStepRolloutCollector: slot(s) {still_bad} still have all-zero "
                                    f"action_mask immediately after _reset_game()"
                                )

                actions_arr = np.zeros(n_slots, dtype=np.int64)
                step_meta: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int, float, float]] = {}

                if active_idx.size > 0:
                    # Fancy indexing returns fresh copies detached from reusable observe_into buffers
                    f_act = obs["features"][active_idx]
                    c_act = obs["cards"][active_idx]
                    if diag is not None:
                        for k, slot_i in enumerate(active_idx):
                            diag.before_act(int(slot_i), f_act[k])
                    m_act = action_filter.apply(f_act, obs["action_mask"][active_idx], active_idx)

                    t0 = time.perf_counter()
                    batch_t = adapter.encode_batch(f_act, c_act, device=device)
                    mask_t = torch.from_numpy(m_act).to(device, non_blocking=True)
                    t1 = time.perf_counter()
                    with _amp_context(device, amp_dtype):
                        act_t, lp_t, val_t = raw_model.act(batch_t, mask_t, deterministic=False)
                    act_np = act_t.cpu().numpy()
                    lp_np = lp_t.cpu().numpy()
                    val_np = val_t.cpu().numpy()
                    t_encode += t1 - t0
                    t_infer += time.perf_counter() - t1

                    actions_arr[active_idx] = act_np
                    for k, slot_i in enumerate(active_idx):
                        si = int(slot_i)
                        step_meta[si] = (
                            f_act[k],
                            c_act[k],
                            m_act[k],
                            int(act_np[k]),
                            float(lp_np[k]),
                            float(val_np[k]),
                        )
                        if diag is not None:
                            diag.before_step(si, int(act_np[k]), m_act[k])

                t0 = time.perf_counter()
                rewards, dones, info = env.step(actions_arr)
                t_env += time.perf_counter() - t0

                placements = info["placement"]
                rejected = info.get("rejected")
                rejected_np = (
                    np.asarray(rejected, dtype=bool) if rejected is not None else np.zeros(n_slots, dtype=bool)
                )

                accepted_slots: set[int] = set()
                if active_idx.size > 0:
                    accepted_mask = ~rejected_np[active_idx]
                    if bool(accepted_mask.any()):
                        acc_idx = active_idx[accepted_mask]
                        action_filter.record(acc_idx, actions_arr[acc_idx])
                        for slot_i in acc_idx:
                            si = int(slot_i)
                            accepted_slots.add(si)
                            consec_rejected[si] = 0
                            fi, ci, mi, ai, lpi, vi = step_meta[si]
                            sb = slot_buf[si]
                            sb["features"].append(fi)
                            sb["cards"].append(ci)
                            sb["mask"].append(mi)
                            sb["action"].append(ai)
                            sb["log_prob"].append(lpi)
                            sb["value"].append(vi)
                            sb["reward"].append(float(rewards[si]))
                    # Count every env.step() tick on active games (including rejected actions) so alternating
                    # accept/reject cannot evade max_episode_steps.
                    game_steps[active_idx] += 1
                    total_rejected_actions += int((~accepted_mask).sum())
                    if diag is not None:
                        for slot_i, acc_i in zip(active_idx, accepted_mask):
                            diag.after_step(int(slot_i), int(actions_arr[slot_i]), bool(acc_i))

                # Finalize episodes that finished on this step (including combat eliminations where slot did not act)
                dones_np = np.asarray(dones, dtype=bool)
                done_slots = np.flatnonzero(dones_np)
                if done_slots.size > 0:
                    for slot_i in done_slots:
                        si = int(slot_i)
                        slot_alive[si] = False
                        pl_val = int(placements[si])
                        if diag is not None:
                            diag.finish(si)
                        sb = slot_buf[si]
                        if len(sb["action"]) == 0:
                            cross_horizon_terminal_slots += 1
                        if si not in accepted_slots and len(sb["action"]) > 0 and float(rewards[si]) != 0.0:
                            sb["reward"][-1] += float(rewards[si])
                        if reward_schedule is not None and len(sb["action"]) > 0 and 1 <= pl_val <= 8:
                            sb["reward"][-1] += reward_schedule.delta_for_placement(pl_val, total_decisions)
                        _emit_segment(sb, placement=pl_val)
                        slot_buf[si] = _empty_sb()
                        consec_rejected[si] = 0
                        game_steps[si] = 0
                    action_filter.reset_slots(done_slots)
                    # Detect Rust game-level auto-reset so all seats in that game become alive in the new episode
                    has_ep_idx = hasattr(env, "episode_index")
                    for g_i in sorted({int(s) // n_ctrl for s in done_slots}):
                        g_slots = np.arange(g_i * n_ctrl, (g_i + 1) * n_ctrl, dtype=np.int64)
                        if has_ep_idx and g_i < len(ep_indices):
                            new_ep = int(env.episode_index(g_i))
                            if new_ep != int(ep_indices[g_i]):
                                ep_indices[g_i] = new_ep
                                slot_alive[g_slots] = True
                                consec_rejected[g_slots] = 0
                                game_steps[g_slots] = 0
                                action_filter.reset_slots(g_slots)
                        elif n_ctrl == 1 or not bool(slot_alive[g_slots].any()):
                            slot_alive[g_slots] = True
                            consec_rejected[g_slots] = 0
                            game_steps[g_slots] = 0
                            action_filter.reset_slots(g_slots)

                # Fuse 2 (consecutive rejected) & Fuse 3 (per-game max_episode_steps across iterations)
                fused_games: set[int] = set()
                if rejected is not None and max_consecutive_rejected > 0 and active_idx.size > 0:
                    for slot_i in active_idx:
                        si = int(slot_i)
                        if dones_np[si]:
                            continue
                        if bool(rejected_np[si]):
                            consec_rejected[si] += 1
                            if consec_rejected[si] >= max_consecutive_rejected:
                                fused_games.add(si // n_ctrl)
                        else:
                            consec_rejected[si] = 0
                if max_episode_steps > 0:
                    over_step = np.flatnonzero((game_steps >= int(max_episode_steps)) & ~dones_np)
                    for si in over_step:
                        fused_games.add(int(si) // n_ctrl)

                t0 = time.perf_counter()
                obs = self._observe()
                t_env += time.perf_counter() - t0

                if fused_games:
                    fused_sorted = sorted(fused_games)
                    fused_slots_arr = np.asarray(
                        [
                            si
                            for g_i in fused_sorted
                            for si in range(g_i * n_ctrl, (g_i + 1) * n_ctrl)
                            if len(slot_buf[si]["action"]) > 0
                        ],
                        dtype=np.int64,
                    )
                    v_succ_fuse = _successor_values_ready(obs, fused_slots_arr)
                    print(
                        f"[episode_buffer] WARNING: fixed_step iter {self._iter_counter} step {step_i} "
                        f"fuse triggered (rejected/max_episode_steps) on game(s) {fused_sorted}; resetting.",
                        flush=True,
                    )
                    for g_i in fused_sorted:
                        wave_fuse_triggered += 1
                        for si in range(g_i * n_ctrl, (g_i + 1) * n_ctrl):
                            if diag is not None:
                                diag.finish(si)
                            sb = slot_buf[si]
                            if len(sb["action"]) > 0:
                                vs = v_succ_fuse.get(si)
                                boot_counts["successor" if vs is not None else "zero"] += 1
                                _emit_segment(sb, placement=0, bootstrap_value=0.0 if vs is None else vs)
                                slot_buf[si] = _empty_sb()
                            elif bool(slot_alive[si]):
                                _emit_segment(sb, placement=0, bootstrap_value=0.0)
                        self._reset_game(g_i)
                    t0 = time.perf_counter()
                    obs = self._observe()
                    t_env += time.perf_counter() - t0

            if stopped and collected_decisions == 0 and not any(len(sb["action"]) > 0 for sb in slot_buf):
                return None

            # Horizon boundary: finalize every in-flight segment with exact V(s_{T+1}) bootstrap
            inflight_slots = np.asarray(
                [s_i for s_i in range(n_slots) if len(slot_buf[s_i]["action"]) > 0],
                dtype=np.int64,
            )
            if inflight_slots.size > 0:
                v_succ = _successor_values_ready(obs, inflight_slots)
                for s_i in inflight_slots:
                    si = int(s_i)
                    vs = v_succ[si]
                    if vs is not None:
                        boot_counts["successor"] += 1
                    _emit_segment(slot_buf[si], placement=0, bootstrap_value=vs, is_horizon_cutoff=True)
                    slot_buf[si] = _empty_sb()
        finally:
            if diag is not None:
                diag.finish_all()
            if was_training:
                raw_model.train()

        if len(all_actions) == 0:
            return None

        t_total = time.perf_counter() - t_start
        cap_hits_delta = int(getattr(action_filter, "cap_hits", 0)) - cap_hits_before
        f_stats_after = action_filter.filter_stats() if hasattr(action_filter, "filter_stats") else {}
        filter_hits_delta = {
            k: int(f_stats_after.get(k, 0)) - int(f_stats_before.get(k, 0))
            for k in ("freeze", "cancel", "move_cap", "move_undo", "empty_fallback")
        }

        lib_errors = int(env.lib_errors()) if (self._library is not None and hasattr(env, "lib_errors")) else 0
        lib_fallbacks = lib_dropped_trinkets = lib_dropped_secrets = 0
        if self._library is not None and hasattr(env, "lib_info"):
            lib_fallbacks, lib_dropped_trinkets, lib_dropped_secrets = parse_lib_info(env.lib_info())
        t_diag0 = time.perf_counter()
        diag_summary = diag_acc.summary()
        diag_state = diag_acc.state_dict()
        val_calib = summarize_value_calib(calib_raw) if calib else None
        t_diag_summary = time.perf_counter() - t_diag0

        timing = {
            "env_step": float(t_env),
            "obs_encode": float(t_encode),
            "inference": float(t_infer),
            "snapshot_infer": 0.0,
            "library_inject": 0.0,
            "rollout_other": float(max(0.0, t_total - t_env - t_encode - t_infer)),
            "diag_summary": float(t_diag_summary),
            "batch_pack": 0.0,
            "batch_pack_obs": 0.0,
            "batch_pack_1d": 0.0,
        }
        stats: dict[str, Any] = {
            "rollout_mode": "fixed_step",
            "rollout_steps": int(rollout_steps),
            "completed_games": float(completed_games),
            "completed_tables": float(completed_games) / max(1.0, float(n_ctrl)),
            "valid_placement_games": float(valid_placement_games),
            "truncated_games": float(truncated_games),
            "horizon_truncated_segments": float(horizon_truncated_segments),
            "cross_horizon_terminal_slots": float(cross_horizon_terminal_slots),
            "placement_sum": float(placement_sum),
            "top1_count": float(top1_count),
            "top4_count": float(top4_count),
            "truncated_game_rate": float(truncated_games) / max(1, completed_games),
            "avg_placement": placement_sum / max(1, valid_placement_games) if valid_placement_games > 0 else 4.5,
            "top1_rate": float(top1_count) / max(1, valid_placement_games),
            "top4_rate": float(top4_count) / max(1, valid_placement_games),
            "collected_decisions": float(collected_decisions),
            "wave_fuse_triggered": float(wave_fuse_triggered),
            "rejected_actions": float(total_rejected_actions),
            "rejected_rate": float(total_rejected_actions) / max(1, collected_decisions),
            "filter_cap_hits": float(cap_hits_delta),
            "filter_hits": filter_hits_delta,
            "truncated_bootstrap_successor": float(boot_counts["successor"]),
            "truncated_bootstrap_zero": float(boot_counts["zero"]),
            "truncated_bootstrap_last_value": float(boot_counts["last_value"]),
            "truncated_bootstrap_source": truncated_bootstrap_label(
                boot_counts["successor"], boot_counts["zero"], boot_counts["last_value"]
            ),
            "rust_lib_errors": float(lib_errors),
            "rust_lib_fallbacks": float(lib_fallbacks),
            "rust_lib_dropped_trinkets": float(lib_dropped_trinkets),
            "rust_lib_dropped_secrets": float(lib_dropped_secrets),
            "reward_alpha": (
                float(reward_schedule.alpha_at(total_decisions)) if reward_schedule is not None else 0.0
            ),
            "reward_scheme": reward_schedule.scheme if reward_schedule is not None else "linear",
            "snapshot_infer_s": 0.0,
            "library_inject_s": 0.0,
            "library_inject_calls": 0.0,
            "library_inject_fail": 0.0,
            "library_scale_n": 0.0,
            "library_scale_in_half_to_two": 0.0,
            "opponent_exposure": {},
            "table_outcomes": [],
            "timing": timing,
            "diag": diag_summary,
            "diag_state": diag_state,
        }
        if calib:
            stats["value_calib"] = val_calib
            stats["value_calib_raw"] = calib_raw.reshape(-1).tolist()

        t_pack0 = time.perf_counter()
        obs_features, obs_cards, obs_masks = self._pack_obs_into_buffer(
            all_features,
            all_cards,
            all_masks,
            capacity_hint=int(rollout_steps) * int(n_slots),
        )
        t_pack_obs = time.perf_counter() - t_pack0
        t_pack1 = time.perf_counter()
        batch = RolloutBatch(
            features=obs_features,
            cards=obs_cards,
            action_mask=obs_masks,
            actions=np.concatenate(all_actions, axis=0),
            old_log_probs=np.concatenate(all_log_probs, axis=0),
            values=np.concatenate(all_values, axis=0),
            returns=np.concatenate(all_returns, axis=0),
            advantages=np.concatenate(all_advs, axis=0),
            placements=np.concatenate(all_placements, axis=0),
            has_placement=np.concatenate(all_has_placement, axis=0),
            stats=stats,
        )
        t_pack_1d = time.perf_counter() - t_pack1
        timing["batch_pack_obs"] = float(t_pack_obs)
        timing["batch_pack_1d"] = float(t_pack_1d)
        timing["batch_pack"] = float(time.perf_counter() - t_pack0)
        return batch
