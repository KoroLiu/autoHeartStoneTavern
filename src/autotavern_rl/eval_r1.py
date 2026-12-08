"""R1 tiered exam: one learner vs 7 engine bots (T0) or 7 curve-scaled library seats (T1-T4).

Game `k` of a seed set always starts from `seed_for(seedset, k)` and seats the learner at
`k % 8`, so two checkpoints evaluated on the same seed set are paired game by game (and the
same `k` starts from the same lobby on every tier). Every result names its decoding mode.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import taverngym
import torch

from autotavern_rl.action_filter import A_MOVE_START, F_TURN, ActionFilter
from autotavern_rl.diagnose import TurnStatsAccumulator, move_undo_count, turn_snapshot
from autotavern_rl.env_runner import assert_env_preset_supported, build_env_config, taverngym_capabilities
from autotavern_rl.eval_bench import EvalInterrupted  # noqa: F401  (re-exported for callers)
from autotavern_rl.model import EntityTransformerPolicy
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.opponent_library import LibrarySeatController, group_by_turn, load_library
from autotavern_rl.provenance import build_manifest
from autotavern_rl.rust_library import compile_rust_library_spec, derive_rank_run_seed, parse_lib_info
from autotavern_rl.stats import binom_ci, mean_ci, paired_diff_ci, seed_for

TIERS = ("T0", "T1", "T2", "T3", "T4", "T5")
DEFAULT_TIERS = ("T0", "T1", "T2", "T3", "T4")
_TIER_TO_RUNG: dict[str, float] = {"T1": 1.0, "T2": 2.0, "T3": 3.0, "T4": 4.0, "T5": 5.0}
DECODINGS = ("sample", "greedy")
LIBRARY_BACKENDS = ("auto", "rust", "python")
N_SEATS = 8
A_SELL_START = 16
A_SELL_END = 23
LIBRARY_SIGMA = 0.25
GREEDY_MAX_ACTIONS_PER_TURN = 60  # same per-turn cap `evaluate_vs_bots` applies to greedy play
_FUSE_KEYS = ("zero_mask", "rejected", "max_wave_steps", "library_stall", "sim_guard", "forced_end_turns")


def _seeded_env(
    seeds: Sequence[int],
    controlled: Sequence[int],
    threads: int,
    config: dict | None,
    *,
    library: Mapping[str, Any] | None = None,
    game_ks: Sequence[int] | None = None,
) -> Any:
    """BatchEnv whose game `i` starts exactly like game 0 of `BatchEnv(1, seed=seeds[i])`.

    BatchEnv hashes per-game seeds from its base seed, so a non-contiguous list of seed-set
    seeds (and one env per learner seat for T0 / Rust-library R1) needs each game loaded from
    its own 1-game env. When `library` and `game_ks` are provided, `Episode.index` is set to
    `(k - i * 1_000_003) mod 2^64` so Rust `LibrarySpec::game_seed(i, index)` depends solely on
    `k`, preserving exact bit-for-bit invariance across chunk sizes and `k_offset`.
    """
    ctrl = tuple(int(c) for c in controlled)
    env_kwargs: dict[str, Any] = {
        "n_games": len(seeds),
        "seed": int(seeds[0]),
        "controlled": ctrl,
        "config": config,
        "threads": int(threads),
    }
    if library is not None:
        env_kwargs["library"] = dict(library)
    env = taverngym.BatchEnv(**env_kwargs)
    for i, s in enumerate(seeds):
        g1_kwargs: dict[str, Any] = {
            "n_games": 1,
            "seed": int(s),
            "controlled": ctrl,
            "config": config,
            "threads": 1,
        }
        if library is not None:
            g1_kwargs["library"] = dict(library)
        raw = taverngym.BatchEnv(**g1_kwargs).save(0)
        if library is not None and game_ks is not None:
            st = json.loads(raw)
            st["index"] = (int(game_ks[i]) - int(i) * 1_000_003) & 0xFFFFFFFFFFFFFFFF
            st["lib_turn"] = []
            raw = json.dumps(st)
        env.load(i, raw)
    return env


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class _GameLoop:
    """Plays every game of one env until each learner seat finishes, with the three rollout fuses
    (all-zero learner mask, consecutive rejected learner actions, `max_wave_steps`) plus the
    library-seat stall fuse (Review Focus 1)."""

    def __init__(
        self,
        env: Any,
        model: EntityTransformerPolicy,
        adapter: ObsAdapter,
        learner_slot: np.ndarray,
        learner_seat: np.ndarray,
        controllers: list[LibrarySeatController] | None,
        deterministic: bool,
        device: torch.device,
        diag: TurnStatsAccumulator,
        fuse: dict[str, int],
        timing: dict[str, float],
        max_wave_steps: int,
        max_consecutive_rejected: int,
        should_stop: Callable[[], bool] | None = None,
        no_immediate_move_undo_override: bool | None = None,
    ) -> None:
        self.should_stop = should_stop
        self.no_immediate_move_undo_override = no_immediate_move_undo_override
        self.env, self.model, self.adapter = env, model, adapter
        self.learner_slot = np.asarray(learner_slot, dtype=np.int64)
        self.learner_seat = np.asarray(learner_seat, dtype=np.int64)
        self.controllers = controllers
        self.deterministic = deterministic
        self.device = device
        self.diag, self.fuse, self.timing = diag, fuse, timing
        self.max_wave_steps = int(max_wave_steps)
        self.max_consecutive_rejected = int(max_consecutive_rejected)
        n_games = len(self.learner_slot)
        self.k_ctrl = len(env.controlled)
        self.placement = np.zeros(n_games, dtype=np.int64)
        self.truncated = np.zeros(n_games, dtype=bool)
        self.done = np.zeros(n_games, dtype=bool)
        self.learner_decisions = 0
        self.filter_hits: dict[str, int] = {
            "total": 0,
            "freeze": 0,
            "cancel": 0,
            "move_cap": 0,
            "move_undo": 0,
            "empty_fallback": 0,
        }

    def _truncate(self, g: int, reason: str) -> None:
        if not self.done[g]:
            self.done[g] = True
            self.truncated[g] = True
            self.fuse[reason] += 1

    def _inject(self, obs: dict, last_inj_f: np.ndarray) -> dict:
        env, ctls = self.env, self.controllers
        injected: list[int] = []
        for g in np.flatnonzero(~self.done):
            f = float(obs["features"][self.learner_slot[g], F_TURN])
            if f == last_inj_f[g]:
                continue
            last_inj_f[g] = f
            seats = [s for s in range(N_SEATS) if s != int(self.learner_seat[g])]
            t0 = time.perf_counter()
            info = ctls[g].on_turn_start(env, int(g), seats, turn=-1)
            if info["injected"]:
                self.timing["inject_s"] += time.perf_counter() - t0
                self.timing["inject_calls"] += 1
                injected.append(int(g))
        if not injected:
            return obs
        obs = env.observe()
        reverted = False
        for g in injected:
            slots = np.arange(g * self.k_ctrl, (g + 1) * self.k_ctrl)
            ready = slots[obs["ready"][slots]]
            if ready.size and not bool(obs["action_mask"][ready].any(axis=1).all()):
                ctls[g].revert(env, g)  # injection left a ready seat with no legal action: undo it
                reverted = True
        return env.observe() if reverted else obs

    def run(self) -> None:
        env, model = self.env, self.model
        n_slots = env.n_slots
        action_filter = ActionFilter.from_model(
            n_slots,
            model,
            no_immediate_move_undo_override=self.no_immediate_move_undo_override,
        )
        consec_rej = np.zeros(n_slots, dtype=np.int64)
        turn_actions = np.zeros(n_slots, dtype=np.int64)
        turn_moves: list[list[tuple[int, int]]] = [[] for _ in range(n_slots)]
        turn_sell_opp = np.zeros(n_slots, dtype=bool)
        turn_sold = np.zeros(n_slots, dtype=bool)
        pending_end: list[tuple[dict[str, Any], int] | None] = [None] * n_slots
        last_turn_f = np.full(n_slots, -1.0, dtype=np.float32)
        last_inj_f = np.full(len(self.learner_slot), -1.0, dtype=np.float32)
        slot_to_game = {int(s): g for g, s in enumerate(self.learner_slot)}
        wave_steps = 0
        obs = env.observe()
        while not self.done.all():
            if self.should_stop is not None and self.should_stop():
                raise EvalInterrupted("stop requested")
            wave_steps += 1
            if self.max_wave_steps > 0 and wave_steps > self.max_wave_steps:
                for g in np.flatnonzero(~self.done):
                    self._truncate(int(g), "max_wave_steps")
                break
            if self.controllers is not None:
                obs = self._inject(obs, last_inj_f)

            mask = obs["action_mask"]
            ready = obs["ready"]
            acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)  # finished games / bots

            if self.controllers is not None:
                for g in np.flatnonzero(~self.done):
                    lslot = int(self.learner_slot[g])
                    tkey = float(obs["features"][lslot, F_TURN])
                    for s in range(g * self.k_ctrl, (g + 1) * self.k_ctrl):
                        if s == lslot or not ready[s]:
                            continue
                        acts[s] = self.controllers[g].act(mask[s])
                        if self.controllers[g].tick(tkey):
                            self._truncate(int(g), "library_stall")
                            break

            games = np.flatnonzero(~self.done)
            active = self.learner_slot[games]
            active = active[ready[active]]
            if active.size:
                has_legal = mask[active].any(axis=1)
                for s in active[~has_legal]:
                    self._truncate(slot_to_game[int(s)], "zero_mask")
                active = active[has_legal]
            if active.size:
                feats = obs["features"][active]
                m_act = action_filter.apply(feats, mask[active], active)
                batch = self.adapter.encode_batch(feats, obs["cards"][active], device=self.device)
                a_t, _, _ = model.act(
                    batch, torch.from_numpy(m_act).to(self.device), deterministic=self.deterministic, greedy_mode="joint"
                )
                a_np = a_t.cpu().numpy().astype(np.int64)
                for j, s in enumerate(active):
                    si = int(s)
                    if feats[j, F_TURN] != last_turn_f[si]:
                        last_turn_f[si] = feats[j, F_TURN]
                        turn_actions[si] = 0
                        turn_moves[si].clear()
                        turn_sell_opp[si] = False
                        turn_sold[si] = False
                        pending_end[si] = None
                    if bool(m_act[j, A_SELL_START:A_SELL_END].any()):
                        turn_sell_opp[si] = True
                    a = int(a_np[j])
                    if (
                        self.deterministic
                        and a != 0
                        and turn_actions[si] + 1 >= GREEDY_MAX_ACTIONS_PER_TURN
                        and m_act[j, 0]
                    ):
                        a = 0
                        self.fuse["forced_end_turns"] += 1
                    if a == 0:
                        g = slot_to_game[si]
                        snap = turn_snapshot(env.save(g), int(self.learner_seat[g]))
                        pending_end[si] = (snap, int(turn_actions[si]))
                    else:
                        pending_end[si] = None
                    a_np[j] = a
                acts[active] = a_np

            t0 = time.perf_counter()
            _, dones, info = env.step(acts)
            self.timing["env_step_s"] += time.perf_counter() - t0
            rejected = np.asarray(info["rejected"], dtype=bool)
            if active.size:
                ok = active[~rejected[active]]
                if ok.size:
                    action_filter.record(ok, acts[ok])
                    self.learner_decisions += int(ok.size)
                    for s in ok:
                        si = int(s)
                        a = int(acts[si])
                        if a == 0:
                            staged = pending_end[si]
                            if staged is not None:
                                snap, n_acts = staged
                                self.diag.add(
                                    snap,
                                    unspent_gold_at_end=snap["gold"],
                                    actions_this_turn=n_acts,
                                    move_undo=move_undo_count(turn_moves[si]),
                                    sell_opportunity=bool(turn_sell_opp[si]),
                                    sold=bool(turn_sold[si]),
                                )
                            turn_actions[si] = 0
                            turn_moves[si].clear()
                            turn_sell_opp[si] = False
                            turn_sold[si] = False
                            pending_end[si] = None
                        else:
                            turn_actions[si] += 1
                            if a >= A_MOVE_START:
                                turn_moves[si].append(divmod(a - A_MOVE_START, 7))
                            if A_SELL_START <= a < A_SELL_END:
                                turn_sold[si] = True
            for g in np.flatnonzero(~self.done):
                s = int(self.learner_slot[g])
                if dones[s]:
                    self.done[g] = True
                    pl = int(info["placement"][s])
                    if pl == 0:
                        self.truncated[g] = True
                        self.fuse["sim_guard"] += 1
                    else:
                        self.placement[g] = pl
            if self.max_consecutive_rejected > 0 and active.size:
                for s in active:
                    g = slot_to_game[int(s)]
                    if self.done[g]:
                        continue
                    consec_rej[s] = consec_rej[s] + 1 if rejected[s] else 0
                    if consec_rej[s] >= self.max_consecutive_rejected:
                        self._truncate(g, "rejected")
            if not self.done.all():
                obs = env.observe()
        self.filter_hits = action_filter.filter_stats()


@torch.no_grad()
def evaluate_r1(
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    *,
    tier: str,
    library_path: Path | None,
    curves: Mapping[str, Mapping[int, float]] | None,
    n_games: int = 512,
    seedset: int,
    decoding: str = "sample",
    device: torch.device = torch.device("cpu"),
    threads: int = 8,
    out_games: Path | None = None,
    curve_source: str | None = None,
    max_wave_steps: int = 6000,
    max_consecutive_rejected: int = 10,
    k_offset: int = 0,
    should_stop: Callable[[], bool] | None = None,
    condition: str | None = None,
    no_immediate_move_undo_override: bool | None = None,
    env_preset: str | None = None,
    library_backend: str = "auto",
    rust_pool_size: int = 256,
    rust_late: int = 20,
    rust_extras: bool = True,
) -> dict[str, Any]:
    """R1 exam on one tier, games k = k_offset .. k_offset + n_games - 1 (chunks merge exactly by k).

    T0: learner + 7 engine bots. T1-T5: 7 curve-scaled library seats injected from the EXAM library
    (sigma 0.25), via either Rust-native `LibrarySpec` (`library_backend='rust'`, default for preset='37.2')
    or legacy Python `LibrarySeatController` (`library_backend='python'`).
    """
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    if decoding not in DECODINGS:
        raise ValueError(f"decoding must be one of {DECODINGS}, got {decoding!r}")
    if library_backend not in LIBRARY_BACKENDS:
        raise ValueError(f"library_backend must be one of {LIBRARY_BACKENDS}, got {library_backend!r}")
    eff_preset = assert_env_preset_supported(env_preset)
    caps = taverngym_capabilities()
    if tier == "T0":
        eff_backend = "bots"
    elif library_backend == "auto":
        eff_backend = "rust" if (eff_preset == "37.2" and caps["has_library_spec"]) else "python"
    else:
        eff_backend = library_backend
        if eff_backend == "rust" and not caps["has_library_spec"]:
            raise RuntimeError("library_backend='rust' requires a taverngym build with LibrarySpec support")

    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    library_info = None
    entries_by_turn = None
    if tier != "T0":
        if library_path is None or curves is None or tier not in curves:
            raise ValueError(f"tier {tier} needs an exam library and a curve for {tier}")
        if not curve_source:
            raise ValueError("library tiers need curve_source (where the target curve came from) for the report")
        entries, lib_meta = load_library(Path(library_path))
        if lib_meta.get("split") != "exam":
            raise ValueError(f"R1 must use the exam library split, got split={lib_meta.get('split')!r}")
        if eff_preset == "37.2" and lib_meta.get("env_preset") != "37.2":
            raise ValueError(
                f"R1 with env_preset='37.2' requires an exam library collected with env_preset='37.2', "
                f"got {lib_meta.get('env_preset')!r}"
            )
        entries_by_turn = group_by_turn(entries)
        library_info = {
            k: lib_meta.get(k)
            for k in ("library", "split", "n_entries", "sim_version", "sim_source_hash", "env_preset", "source")
        }

    config = build_env_config(preset=eff_preset)
    kk = list(range(int(k_offset), int(k_offset) + int(n_games)))
    seeds = [seed_for(seedset, k) for k in kk]
    seats = np.array([k % N_SEATS for k in kk], dtype=np.int64)
    diag = TurnStatsAccumulator()
    fuse = {k: 0 for k in _FUSE_KEYS}
    timing = {"env_step_s": 0.0, "inject_s": 0.0, "inject_calls": 0}
    placement = np.zeros(int(n_games), dtype=np.int64)
    truncated = np.zeros(int(n_games), dtype=bool)
    inject_fail = 0
    rust_lib_errors = 0
    rust_dropped_trinkets = 0
    rust_dropped_secrets = 0
    scale_n = scale_in = 0
    learner_decisions = 0
    filter_hits: dict[str, int] = {
        "total": 0,
        "freeze": 0,
        "cancel": 0,
        "move_cap": 0,
        "move_undo": 0,
        "empty_fallback": 0,
    }
    deterministic = decoding == "greedy"
    t_start = time.perf_counter()

    # Pre-compile base Rust LibrarySpec entries once per tier (reused across seat groups with only `seats` swapped)
    rust_base_spec: dict[str, Any] | None = None
    if eff_backend == "rust" and entries_by_turn is not None and curves is not None:
        tier_rung = _TIER_TO_RUNG[tier]
        tier_num = int(round(tier_rung))
        rust_base_spec, rust_cstats = compile_rust_library_spec(
            entries_by_turn,
            curves,
            seats=[1, 2, 3, 4, 5, 6, 7],
            rung_mix=[(tier_rung, 1.0)],
            sigma=LIBRARY_SIGMA,
            pool_size_per_round=int(rust_pool_size),
            run_seed=derive_rank_run_seed(int(seedset), tier_num, tag=f"r1_{tier}"),
            late=int(rust_late),
            extras=bool(rust_extras),
            compile_seed=derive_rank_run_seed(int(seedset), tier_num, tag=f"r1_compile_{tier}"),
        )
        scale_n = int(rust_cstats["scale_n"])
        scale_in = int(rust_cstats["scale_in_half_to_two"])

    devices = [device.index or 0] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seeds[0])
            if tier == "T0" or eff_backend == "rust":
                groups = [(np.flatnonzero(seats == s), (int(s),)) for s in range(N_SEATS)]
            else:
                groups = [(np.arange(int(n_games)), tuple(range(N_SEATS)))]
            for ks, controlled in groups:
                if ks.size == 0:
                    continue
                group_lib = None
                if rust_base_spec is not None:
                    seat_i = int(controlled[0])
                    group_lib = {**rust_base_spec, "seats": [j for j in range(N_SEATS) if j != seat_i]}
                env = _seeded_env(
                    [seeds[k] for k in ks],
                    controlled,
                    threads,
                    config,
                    library=group_lib,
                    game_ks=[kk[k] for k in ks] if group_lib is not None else None,
                )
                k_ctrl = len(controlled)
                learner_slot = np.array(
                    [i * k_ctrl + (0 if k_ctrl == 1 else int(seats[k])) for i, k in enumerate(ks)], dtype=np.int64
                )
                ctls = None
                if eff_backend == "python" and entries_by_turn is not None and curves is not None:
                    ctls = [
                        LibrarySeatController(entries_by_turn, curves[tier], sigma=LIBRARY_SIGMA, seed=seeds[k]) for k in ks
                    ]
                loop = _GameLoop(
                    env, raw_model, adapter, learner_slot, seats[ks], ctls, deterministic, device,
                    diag, fuse, timing, max_wave_steps, max_consecutive_rejected, should_stop,
                    no_immediate_move_undo_override=no_immediate_move_undo_override,
                )
                loop.run()
                placement[ks] = loop.placement
                truncated[ks] = loop.truncated
                learner_decisions += int(loop.learner_decisions)
                for fk, fv in loop.filter_hits.items():
                    filter_hits[fk] = filter_hits.get(fk, 0) + int(fv)
                if ctls is not None:
                    inject_fail += sum(c.inject_fail for c in ctls)
                    for c in ctls:
                        scale_n += c.scale_n
                        scale_in += c.scale_in_half_to_two
                if group_lib is not None:
                    errs = int(env.lib_errors())
                    rust_lib_errors += errs
                    inject_fail += errs
                    _, dt, ds = parse_lib_info(env.lib_info())
                    rust_dropped_trinkets = max(rust_dropped_trinkets, dt)
                    rust_dropped_secrets = max(rust_dropped_secrets, ds)
    finally:
        if was_training:
            raw_model.train()

    wall = time.perf_counter() - t_start
    rows = [
        {
            "k": kk[i],
            "seed": seeds[i],
            "seat": int(seats[i]),
            "tier": tier,
            "decoding": decoding,
            "condition": condition,  # opponent identity (e.g. library/curves digests); compare_r1 checks it
            "placement": int(placement[i]),
            "truncated": bool(truncated[i]),
        }
        for i in range(int(n_games))
    ]
    if out_games is not None:
        _write_jsonl_atomic(Path(out_games), rows)
    eff_no_move_undo = ActionFilter.from_model(
        1,
        raw_model,
        no_immediate_move_undo_override=no_immediate_move_undo_override,
    ).no_immediate_move_undo
    head = {
        "tier": tier,
        "decoding": decoding,
        "env_preset": eff_preset,
        "library_backend": eff_backend,
        "curve_source": curve_source if tier != "T0" else None,
        "no_immediate_move_undo": bool(eff_no_move_undo),
        "seedset": int(seedset),
        "library": library_info,
        "library_sigma": LIBRARY_SIGMA if tier != "T0" else None,
        "rust_lib_errors": int(rust_lib_errors),
        "rust_dropped_trinkets": int(rust_dropped_trinkets),
        "rust_dropped_secrets": int(rust_dropped_secrets),
        "manifest": build_manifest(
            kind="eval_r1",
            model_cfg=getattr(raw_model, "cfg", None),
            train_cfg=None,
            model=raw_model,
            seedset=seedset,
            n_gpus=1 if device.type == "cuda" else 0,
            extra={
                "tier": tier,
                "decoding": decoding,
                "env_preset": eff_preset,
                "library_backend": eff_backend,
                "n_games": int(n_games),
                "curve_source": curve_source if tier != "T0" else None,
                "no_immediate_move_undo": bool(eff_no_move_undo),
                "no_immediate_move_undo_override": no_immediate_move_undo_override,
            },
        ),
    }
    timing_out = {
        "scale_n": scale_n,
        "scale_in": scale_in,
        "wall_s": wall,
        "env_step_s": timing["env_step_s"],
        "inject_s": timing["inject_s"],
        "inject_calls": int(timing["inject_calls"]),
        "learner_decisions": int(learner_decisions),
    }
    return _summarize(head, rows, inject_fail, fuse, timing_out, diag, filter_hits=filter_hits)


def _summarize(
    head: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    inject_fail: int,
    fuse: Mapping[str, int],
    timing: Mapping[str, float],
    diag: TurnStatsAccumulator,
    *,
    filter_hits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    pl = np.array([r["placement"] for r in rows if not r["truncated"]], dtype=np.float64)
    n_ok = int(pl.size)

    def _rate(hit: int) -> dict[str, Any]:
        lo, hi = binom_ci(hit, n_ok)
        return {"rate": hit / n_ok if n_ok else None, "lo": lo, "hi": hi, "k": hit, "n": n_ok}

    n = len(rows)
    manifest = dict(head["manifest"])
    manifest["extra"] = {**manifest.get("extra", {}), "n_games": n}
    dec_raw = timing.get("learner_decisions")
    dec_total = int(dec_raw) if dec_raw is not None else None
    out: dict[str, Any] = {
        **head,
        "n": n,
        "avg_placement": mean_ci(pl) if n_ok else {"mean": None, "lo": None, "hi": None, "n": 0, "n_clusters": 0},
        "top1": _rate(int((pl == 1).sum())),
        "top4": _rate(int((pl <= 4).sum())),
        "truncated": int(sum(bool(r["truncated"]) for r in rows)),
        "inject_fail": int(inject_fail),
        "fuse": dict(fuse),
        "diag": {str(t): v for t, v in diag.summary().items()},
        "diag_state": diag.state_dict(),
        "scale": {
            "n": int(timing.get("scale_n", 0)),
            "frac_in_0.5_2": (float(timing["scale_in"]) / int(timing["scale_n"])) if int(timing["scale_n"]) else None,
        },
        "timing": {
            **dict(timing),
            "sec_per_game": float(timing["wall_s"]) / max(1, n),
            "inject_ms_mean": 1000.0 * float(timing["inject_s"]) / max(1, int(timing["inject_calls"])),
        },
        "manifest": manifest,
    }
    if dec_total is not None and dec_total > 0:
        out["decisions_per_game"] = float(dec_total) / max(1, n)
    if filter_hits is not None:
        out["filter_hits"] = {str(k): int(v) for k, v in filter_hits.items()}
    return out


def _effective_no_move_undo(part: Mapping[str, Any]) -> bool:
    if "no_immediate_move_undo" in part and part["no_immediate_move_undo"] is not None:
        return bool(part["no_immediate_move_undo"])
    manifest = part.get("manifest") if isinstance(part.get("manifest"), Mapping) else {}
    extra = manifest.get("extra") if isinstance(manifest.get("extra"), Mapping) else {}
    if "no_immediate_move_undo" in extra and extra["no_immediate_move_undo"] is not None:
        return bool(extra["no_immediate_move_undo"])
    if extra.get("no_immediate_move_undo_override") is not None:
        return bool(extra["no_immediate_move_undo_override"])
    mcfg = manifest.get("model_cfg") if isinstance(manifest.get("model_cfg"), Mapping) else {}
    return bool(mcfg.get("no_immediate_move_undo", False))


def merge_r1(parts: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine chunk results of one tier/decoding (rows = all chunks' game rows, any order)."""
    if not parts:
        raise ValueError("no parts to merge")
    diag = TurnStatsAccumulator()
    fuse = {k: 0 for k in _FUSE_KEYS}
    has_all_decisions = all(
        isinstance(p.get("timing"), Mapping) and p["timing"].get("learner_decisions") is not None for p in parts
    )
    has_all_filter_hits = all(isinstance(p.get("filter_hits"), Mapping) for p in parts)
    timing: dict[str, Any] = {
        "scale_n": 0,
        "scale_in": 0,
        "wall_s": 0.0,
        "env_step_s": 0.0,
        "inject_s": 0.0,
        "inject_calls": 0,
    }
    if has_all_decisions:
        timing["learner_decisions"] = 0
    filter_hits: dict[str, int] | None = {} if has_all_filter_hits else None
    if len({p.get("curve_source") for p in parts}) != 1:
        raise ValueError("chunks were scored against different curve_source values")
    if len({p.get("env_preset") for p in parts}) != 1:
        raise ValueError("chunks were scored against different env_preset values")
    if len({p.get("library_backend") for p in parts}) != 1:
        raise ValueError("chunks were scored against different library_backend values")
    if len({_effective_no_move_undo(p) for p in parts}) != 1:
        raise ValueError("chunks were scored with different effective no_immediate_move_undo settings")
    is_rust = parts[0].get("library_backend") == "rust"
    for p in parts:
        if any(k not in p["timing"] for k in ("scale_n", "scale_in")):
            raise ValueError("chunk was written by an older eval_r1 (no scale counts); delete its .parts and rerun")
        diag.merge_state(p["diag_state"])
        for k in fuse:
            fuse[k] += int(p["fuse"].get(k, 0))
        for k in timing:
            if is_rust and k in ("scale_n", "scale_in"):
                continue
            timing[k] += p["timing"][k]
        if filter_hits is not None:
            for fk, fv in p["filter_hits"].items():
                filter_hits[str(fk)] = filter_hits.get(str(fk), 0) + int(fv)
    if is_rust:
        # Rust R1 compiles one shared deterministic pool per tier; keep compiled-pool counts constant across chunks.
        timing["scale_n"] = int(parts[0]["timing"]["scale_n"])
        timing["scale_in"] = int(parts[0]["timing"]["scale_in"])
    head = {
        k: parts[0].get(k)
        for k in (
            "tier",
            "decoding",
            "env_preset",
            "library_backend",
            "curve_source",
            "seedset",
            "library",
            "library_sigma",
            "manifest",
        )
    }
    head["no_immediate_move_undo"] = _effective_no_move_undo(parts[0])
    head["rust_lib_errors"] = sum(int(p.get("rust_lib_errors", 0)) for p in parts)
    head["rust_dropped_trinkets"] = max(int(p.get("rust_dropped_trinkets", 0)) for p in parts)
    head["rust_dropped_secrets"] = max(int(p.get("rust_dropped_secrets", 0)) for p in parts)
    rows = sorted(rows, key=lambda r: int(r["k"]))
    ks = [int(r["k"]) for r in rows]
    if len(set(ks)) != len(ks):
        raise ValueError("duplicate game k across chunks")
    return _summarize(head, rows, sum(int(p["inject_fail"]) for p in parts), fuse, timing, diag, filter_hits=filter_hits)


def _read_games(path: Path) -> dict[int, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[int(r["k"])] = r
    return out


def compare_r1(games_a: Path, games_b: Path) -> dict[str, Any]:
    """Paired placement difference A - B over games both finished (negative = A placed better)."""
    a, b = _read_games(games_a), _read_games(games_b)
    ks = sorted(set(a) & set(b))
    cond = {}
    for field in ("tier", "decoding", "condition"):
        if any(field not in r for r in (*a.values(), *b.values())):
            raise ValueError(f"games file rows lack {field!r}; cannot prove both sides ran the same exam")
        va = {r.get(field) for r in a.values()}
        vb = {r.get(field) for r in b.values()}
        if len(va) != 1 or va != vb:
            raise ValueError(f"games files differ in {field} ({sorted(map(str, va))} vs {sorted(map(str, vb))})")
        cond[field] = va.pop()
    for k in ks:
        if a[k]["seed"] != b[k]["seed"] or a[k]["seat"] != b[k]["seat"]:
            raise ValueError(f"game k={k} is not paired (seed/seat differ); use the same seed set")
    both = [k for k in ks if not a[k]["truncated"] and not b[k]["truncated"]]
    if not both:
        raise ValueError("no paired finished games")
    res = paired_diff_ci(
        np.array([a[k]["placement"] for k in both], dtype=np.float64),
        np.array([b[k]["placement"] for k in both], dtype=np.float64),
    )
    res["dropped"] = len(set(a) | set(b)) - len(both)
    res.update(cond)
    return res
