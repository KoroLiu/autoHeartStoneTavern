"""R3 arena: checkpoints of different versions (and architectures) share 8-seat tables; OpenSkill
Plackett-Luce turns the table placements into ratings (mu, sigma, mu - 3 sigma)."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import taverngym
import torch

from autotavern_rl.action_filter import F_TURN, ActionFilter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import assert_env_preset_supported, build_env_config
from autotavern_rl.eval_bench import _resolve_model_cfg_for_ckpt
from autotavern_rl.eval_r1 import (
    GREEDY_MAX_ACTIONS_PER_TURN,
    N_SEATS,
    EvalInterrupted,
    _seeded_env,
    _write_jsonl_atomic,
)
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.provenance import text_emb_report
from autotavern_rl.stats import mean_ci, seed_for

# Spec §5.1 R3: held-out references never enter a training snapshot pool; R3 acceptance compares
# against them (L-575), the full leaderboard is reference only.
HELD_OUT = ("S-200", "L-575", "rung1_v2-875")

# Authoritative file SHA-256 digests of the frozen HELD_OUT R3 reference checkpoints
# (verified in results/stage2a_baselines/*/manifest.json).
HELD_OUT_SHA256: frozenset[str] = frozenset(
    {
        "c3ea4c3b53c0d2a2fb51206f6631db9a93a9ce7642f8de85b788b9e4d1d6bf55",  # S-200
        "20bd9038c41523b1c6a6d802cc8c0403ecd30fba3dbd3068ce627caa1686e60b",  # L-575
        "787847ebaecba1645151e3aa9212072e54473ffe6b061ac049a40742bdbd2026",  # rung1_v2-875
    }
)


def assert_not_held_out(names: Iterable[str]) -> None:
    """For Stage 2B opponent-pool loading: refuse any held-out R3 reference."""
    bad = sorted(set(names) & set(HELD_OUT))
    if bad:
        raise ValueError(f"held-out R3 references must not enter a training pool: {bad}")


def load_policy(ckpt: Path, device: torch.device) -> tuple[EntityTransformerPolicy, ObsAdapter, dict]:
    """Build a model from the checkpoint's OWN `model_cfg` (Review Focus 5) and load its weights.

    The text-embedding table is a persistent buffer, so `load_state_dict` installs the table the
    checkpoint actually trained with; `info["text_emb"]` reports it.
    """
    state = torch.load(Path(ckpt), map_location=device, weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("model_cfg"), dict):
        raise ValueError(f"checkpoint {Path(ckpt).name} has no model_cfg; R3 never falls back to a shared YAML")
    cfg = _resolve_model_cfg_for_ckpt(ModelConfig(), state)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, zero_text = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=cfg.text_emb_dim)
    model = EntityTransformerPolicy(cfg, adapter.dims, static_meta, zero_text).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    info = {"ckpt_name": Path(ckpt).name, "model_cfg": asdict(cfg), "text_emb": text_emb_report(model)}
    return model, adapter, info


def _lineup(names: Sequence[str], k: int, seed: int) -> list[str]:
    """8 names for table k: a random 8-subset when there are >= 8 versions, otherwise a balanced
    fill (each version on 8 // n or 8 // n + 1 seats); then rotated by k so seats cycle."""
    rng = np.random.default_rng(int(seed))
    if len(names) >= N_SEATS:
        base = [names[i] for i in rng.choice(len(names), size=N_SEATS, replace=False)]
    else:
        order = [names[i] for i in rng.permutation(len(names))]
        base = [order[j % len(order)] for j in range(N_SEATS)]
    return [base[(s + k) % N_SEATS] for s in range(N_SEATS)]


@torch.no_grad()
def play_tables(
    policies: Mapping[str, EntityTransformerPolicy],
    n_tables: int,
    seedset: int,
    decoding: str = "sample",
    device: torch.device = torch.device("cpu"),
    threads: int = 8,
    out_tables: Path | None = None,
    max_wave_steps: int = 8000,
    max_consecutive_rejected: int = 10,
    k_offset: int = 0,
    should_stop: Callable[[], bool] | None = None,
    env_preset: str | None = None,
) -> list[dict]:
    """Tables k = k_offset .. k_offset + n_tables - 1. All 8 seats controlled, each by its own version's model; batched inference per version.

    Fuses (a table is truncated, never hangs): all-zero mask on a ready unfinished seat,
    `max_consecutive_rejected` rejected actions on one seat, `max_wave_steps`.
    """
    eff_preset = assert_env_preset_supported(env_preset)
    if decoding not in ("sample", "greedy"):
        raise ValueError(f"decoding must be 'sample' or 'greedy', got {decoding!r}")
    names = sorted(policies)
    if not names:
        raise ValueError("no policies")
    deterministic = decoding == "greedy"
    adapter = ObsAdapter(taverngym.layout())
    kk = list(range(int(k_offset), int(k_offset) + int(n_tables)))
    seeds = [seed_for(seedset, k) for k in kk]
    lineups = [_lineup(names, k, seed) for k, seed in zip(kk, seeds)]
    env = _seeded_env(seeds, tuple(range(N_SEATS)), threads, build_env_config(preset=eff_preset))
    n_slots = env.n_slots
    slot_name = np.array([lineups[s // N_SEATS][s % N_SEATS] for s in range(n_slots)], dtype=object)
    by_name = {n: np.flatnonzero(slot_name == n) for n in names}
    filters = {n: ActionFilter.from_model(n_slots, policies[n]) for n in names}
    for m in policies.values():
        m.eval()

    placement = np.zeros(n_slots, dtype=np.int64)
    slot_done = np.zeros(n_slots, dtype=bool)
    table_trunc = np.zeros(int(n_tables), dtype=bool)
    reason: dict[int, str] = {}
    consec = np.zeros(n_slots, dtype=np.int64)
    turn_actions = np.zeros(n_slots, dtype=np.int64)
    last_f = np.full(n_slots, -1.0, dtype=np.float32)

    def _truncate(t: int, why: str) -> None:
        if not table_trunc[t]:
            table_trunc[t] = True
            reason[t] = why
            slot_done[t * N_SEATS : (t + 1) * N_SEATS] = True

    devices = [device.index or 0] if device.type == "cuda" else []
    t_start = time.perf_counter()
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seeds[0])
        obs = env.observe()
        steps = 0
        while not slot_done.all():
            if should_stop is not None and should_stop():
                raise EvalInterrupted("stop requested")
            steps += 1
            if max_wave_steps > 0 and steps > max_wave_steps:
                for t in range(int(n_tables)):
                    if not slot_done[t * N_SEATS : (t + 1) * N_SEATS].all():
                        _truncate(t, "max_wave_steps")
                break
            mask, ready = obs["action_mask"], obs["ready"]
            acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)
            live = np.flatnonzero(ready & ~slot_done)
            for s in live[~mask[live].any(axis=1)]:
                _truncate(int(s) // N_SEATS, "zero_mask")
            moved: list[tuple[str, np.ndarray]] = []
            for n in names:
                idx = by_name[n]
                idx = idx[ready[idx] & ~slot_done[idx]]
                if idx.size == 0:
                    continue
                feats = obs["features"][idx]
                m_act = filters[n].apply(feats, mask[idx], idx)
                batch = adapter.encode_batch(feats, obs["cards"][idx], device=device)
                a_t, _, _ = policies[n].act(
                    batch, torch.from_numpy(m_act).to(device), deterministic=deterministic, greedy_mode="joint"
                )
                a_np = a_t.cpu().numpy().astype(np.int64)
                for j, s in enumerate(idx):
                    if feats[j, F_TURN] != last_f[s]:
                        last_f[s] = feats[j, F_TURN]
                        turn_actions[s] = 0
                    if deterministic and a_np[j] != 0 and turn_actions[s] + 1 >= GREEDY_MAX_ACTIONS_PER_TURN and m_act[j, 0]:
                        a_np[j] = 0
                    turn_actions[s] = 0 if a_np[j] == 0 else turn_actions[s] + 1
                acts[idx] = a_np
                moved.append((n, idx))
            _, dones, info = env.step(acts)
            rejected = np.asarray(info["rejected"], dtype=bool)
            for n, idx in moved:
                ok = idx[~rejected[idx]]
                if ok.size:
                    filters[n].record(ok, acts[ok])
            newly = np.flatnonzero(dones & ~slot_done)
            for s in newly:
                slot_done[s] = True
                placement[s] = int(info["placement"][s])
                if placement[s] == 0:
                    _truncate(int(s) // N_SEATS, "sim_guard")
            if max_consecutive_rejected > 0:
                for _, idx in moved:
                    for s in idx:
                        if slot_done[s]:
                            continue
                        consec[s] = consec[s] + 1 if rejected[s] else 0
                        if consec[s] >= max_consecutive_rejected:
                            _truncate(int(s) // N_SEATS, "rejected")
            if not slot_done.all():
                obs = env.observe()

    wall = time.perf_counter() - t_start
    tables = []
    for t in range(int(n_tables)):
        seats = {str(s): lineups[t][s] for s in range(N_SEATS)}
        trunc = bool(table_trunc[t])
        tables.append(
            {
                "k": kk[t],
                "seed": seeds[t],
                "decoding": decoding,
                "seats": seats,
                "dup": len(set(lineups[t])) < N_SEATS,
                "placements": {} if trunc else {str(s): int(placement[t * N_SEATS + s]) for s in range(N_SEATS)},
                "truncated": trunc,
                "truncate_reason": reason.get(t),
                "sec_per_table": wall / max(1, int(n_tables)),
            }
        )
    if out_tables is not None:
        _write_jsonl_atomic(Path(out_tables), tables)
    return tables


def rate(tables: Sequence[Mapping[str, Any]], prior: Mapping[str, Mapping[str, float]] | None = None) -> dict[str, dict]:
    """OpenSkill Plackett-Luce ratings from table placements, in table order (k).

    Every seat is its own team. A version holding several seats at one table gets its mu deltas
    summed and its precision gains (1/sigma^2) added, i.e. the seats count as separate observations.
    `avg_placement` is clustered by table (stats rule: several learners at one table).
    """
    from openskill.models import PlackettLuce

    model = PlackettLuce()
    ratings: dict[str, Any] = {}
    games: dict[str, int] = defaultdict(int)
    places: dict[str, list[int]] = defaultdict(list)
    clusters: dict[str, list[int]] = defaultdict(list)

    def _get(name: str):
        if name not in ratings:
            p = (prior or {}).get(name)
            ratings[name] = model.rating(mu=p["mu"], sigma=p["sigma"]) if p else model.rating()
        return ratings[name]

    for t in sorted(tables, key=lambda x: int(x["k"])):
        if t.get("truncated") or not t.get("placements"):
            continue
        seats = sorted(t["seats"], key=int)
        names = [t["seats"][s] for s in seats]
        ranks = [int(t["placements"][s]) for s in seats]
        before = {n: (_get(n).mu, _get(n).sigma) for n in set(names)}
        teams = [[model.rating(mu=before[n][0], sigma=before[n][1])] for n in names]
        new = model.rate(teams, ranks=ranks)
        d_mu: dict[str, float] = defaultdict(float)
        d_prec: dict[str, float] = defaultdict(float)
        for n, team in zip(names, new):
            mu0, s0 = before[n]
            d_mu[n] += team[0].mu - mu0
            d_prec[n] += 1.0 / team[0].sigma**2 - 1.0 / s0**2
        for n in set(names):
            mu0, s0 = before[n]
            ratings[n] = model.rating(mu=mu0 + d_mu[n], sigma=(1.0 / s0**2 + d_prec[n]) ** -0.5)
        for n, r in zip(names, ranks):
            games[n] += 1
            places[n].append(r)
            clusters[n].append(int(t["k"]))

    out = {}
    for n, r in ratings.items():
        out[n] = {
            "mu": float(r.mu),
            "sigma": float(r.sigma),
            "conservative": float(r.mu - 3.0 * r.sigma),
            "n_games": int(games[n]),
            "avg_placement": mean_ci(np.array(places[n], dtype=np.float64), cluster=np.array(clusters[n])),
        }
    return out
