"""Adapter for `taverngym-37.2` Rust-native `BatchEnv` opponent libraries (`LibrarySpec`).

Matches `crates/taverngym/src/batch.rs::LibrarySpec`, `LibEntry`, `LibPool`, and `LibHero`:
- Uncontrolled seats in `LibrarySpec.seats` receive a sampled `LibEntry` at the start of every
  recruit turn inside Rust worker threads (zero Python `save/load` JSON round-trip).
- Injected minions have `pool_copies = 0` and `pool_parts = []` so they never leak into the shared pool.
- `cum_bits` stores IEEE-754 little-endian f64 bit patterns as uint64 for exact cross-language draws.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import taverngym

from autotavern_rl.env_runner import assert_env_preset_supported, build_env_config

_ONE_F64_BITS: int = struct.unpack("<Q", struct.pack("<d", 1.0))[0]

# Mapping from PlayerStats fields in `crates/taverngym/src/state.rs` to `batch.rs::set_buffs` keys.
_BUFF_STAT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("spell", "spell_atk", "spell_hp"),
    ("gem", "gem_atk", "gem_hp"),
    ("shop", "tavern_atk", "tavern_hp"),
    ("undead", "undead_atk", "undead_hp"),
    ("volumizer", "volumizer_atk", "volumizer_hp"),
)


@lru_cache(maxsize=1)
def _cid_to_card_id_str() -> dict[int, str]:
    """Map dense integer `CardId` (as serialized in `Game`/`BatchEnv.save()`) to string card IDs."""
    catalog = json.loads(taverngym.catalog_json())
    return {int(entry["cid"]): str(entry["id"]) for entry in catalog if "cid" in entry and "id" in entry}


def cumulative_weight_bits(weights: Sequence[float]) -> list[int]:
    """Normalize positive weights into IEEE-754 f64 cumulative bit patterns (`Vec<u64>`)."""
    if not weights:
        raise ValueError("weights must be non-empty")
    vals: list[float] = []
    for w in weights:
        fw = float(w)
        if not math.isfinite(fw) or fw <= 0.0:
            raise ValueError(f"weight must be positive and finite, got {w!r}")
        vals.append(fw)
    total = sum(vals)
    acc = 0.0
    bits: list[int] = []
    for i, fw in enumerate(vals):
        acc += fw
        if i == len(vals) - 1:
            bits.append(_ONE_F64_BITS)
        else:
            frac = min(max(acc / total, 0.0), 1.0)
            bits.append(struct.unpack("<Q", struct.pack("<d", frac))[0])
    return bits


def _resolve_card_ids(raw_ids: Sequence[Any], cid_map: Mapping[int, str]) -> list[str]:
    out: list[str] = []
    for item in raw_ids:
        if isinstance(item, str):
            if item:
                out.append(item)
        elif isinstance(item, int):
            card_str = cid_map.get(item)
            if card_str:
                out.append(card_str)
    return out


def extract_lib_entry_from_player(
    player: Mapping[str, Any],
    *,
    include_extras: bool = True,
    zero_pool_copies: bool = True,
) -> dict[str, Any]:
    """Convert a serialized `Player` dict (from `BatchEnv.save()` / `Game.state_json()`) into a `LibEntry`."""
    board = copy.deepcopy(list(player.get("board") or ()))
    if zero_pool_copies:
        for minion in board:
            if isinstance(minion, dict):
                minion["pool_copies"] = 0
                if "pool_parts" in minion:
                    minion["pool_parts"] = []

    tier_val = player.get("tier")
    entry: dict[str, Any] = {
        "tier": int(tier_val) if tier_val is not None else None,
        "board": board,
    }
    if not include_extras:
        return entry

    cid_map = _cid_to_card_id_str()
    trinkets = _resolve_card_ids(player.get("trinkets") or (), cid_map)
    secrets = _resolve_card_ids(player.get("secrets") or (), cid_map)
    stats = player.get("stats") or {}
    buffs: list[list[Any]] = []
    if isinstance(stats, Mapping):
        for kind, atk_key, hp_key in _BUFF_STAT_FIELDS:
            atk = int(stats.get(atk_key, 0) or 0)
            hp = int(stats.get(hp_key, 0) or 0)
            if atk != 0 or hp != 0:
                buffs.append([kind, atk, hp])

    entry["trinkets"] = trinkets
    entry["secrets"] = secrets
    entry["buffs"] = buffs
    return entry


def build_rust_library_spec(
    seats: Sequence[int],
    entries_by_round: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    run_seed: int = 0,
    late: int | None = None,
    extras: bool = False,
    weights_by_round: Mapping[int, Sequence[float]] | None = None,
    hero_entries: Mapping[str, Mapping[int, Sequence[Mapping[str, Any]]]] | None = None,
    hero_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-serializable `LibrarySpec` dict for `taverngym.BatchEnv(..., library=...)`.

    Args:
        seats: Uncontrolled seat indices (each in `0..7`, unique, disjoint from `controlled`).
        entries_by_round: Mapping `round_number -> sequence of LibEntry dicts`.
        run_seed: Deterministic u64 seed for per-game/per-turn entry draws.
        late: Clamp round key for turns greater than `late` (defaults to max round in `entries_by_round`).
        extras: If True, Rust applies each entry's `trinkets`, `secrets`, and `buffs`.
        weights_by_round: Optional positive weights per round (defaults to uniform).
        hero_entries: Optional fixed-hero mode `{hero_card_id: {round: [LibEntry, ...]}}`.
        hero_weights: Optional positive draw weights per hero in `hero_entries` (defaults to uniform).
    """
    seat_list = [int(s) for s in seats]
    if not seat_list or len(set(seat_list)) != len(seat_list):
        raise ValueError(f"seats must be non-empty and unique, got {seat_list}")
    if any(s < 0 or s >= 8 for s in seat_list):
        raise ValueError(f"seat indices must be in 0..7, got {seat_list}")
    if not entries_by_round:
        raise ValueError("entries_by_round must be non-empty")

    entries: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = []

    sorted_rounds = sorted(int(r) for r in entries_by_round)
    if any(r <= 0 for r in sorted_rounds):
        raise ValueError(f"round keys must be positive, got {sorted_rounds}")

    for r in sorted_rounds:
        round_entries = list(entries_by_round[r])
        if not round_entries:
            raise ValueError(f"round {r} has empty entry list")
        start_idx = len(entries)
        for e in round_entries:
            entries.append(copy.deepcopy(dict(e)))
        idxs = list(range(start_idx, len(entries)))
        if weights_by_round is not None and r in weights_by_round:
            w = list(weights_by_round[r])
            if len(w) != len(idxs):
                raise ValueError(f"round {r}: weights length {len(w)} != entries length {len(idxs)}")
        else:
            w = [1.0] * len(idxs)
        pools.append({"round": r, "entries": idxs, "cum_bits": cumulative_weight_bits(w)})

    late_round = int(late) if late is not None else sorted_rounds[-1]
    if late_round <= 0:
        raise ValueError(f"late must be positive, got {late_round}")

    heroes_list: list[dict[str, Any]] = []
    hero_cum_bits: list[int] = []
    if hero_entries:
        hero_ids = list(hero_entries.keys())
        hw_vals: list[float] = []
        for hid in hero_ids:
            by_r = hero_entries[hid]
            if not by_r:
                raise ValueError(f"hero {hid!r} has empty round mapping")
            h_pools: list[dict[str, Any]] = []
            for r in sorted(int(k) for k in by_r):
                r_entries = list(by_r[r])
                if not r_entries:
                    raise ValueError(f"hero {hid!r} round {r} has empty entries")
                start_idx = len(entries)
                for e in r_entries:
                    entries.append(copy.deepcopy(dict(e)))
                idxs = list(range(start_idx, len(entries)))
                h_pools.append(
                    {
                        "round": r,
                        "entries": idxs,
                        "cum_bits": cumulative_weight_bits([1.0] * len(idxs)),
                    }
                )
            heroes_list.append({"hero": str(hid), "pools": h_pools})
            hw_vals.append(float(hero_weights[hid]) if hero_weights and hid in hero_weights else 1.0)
        hero_cum_bits = cumulative_weight_bits(hw_vals)

    return {
        "seats": seat_list,
        "run_seed": int(run_seed) & ((1 << 64) - 1),
        "late": late_round,
        "entries": entries,
        "pools": pools,
        "extras": bool(extras),
        "heroes": heroes_list,
        "hero_cum_bits": hero_cum_bits,
    }


def derive_rank_run_seed(base_seed: int, rank: int, *, tag: str = "train") -> int:
    """Derive a deterministic, rank-decorrelated u64 `run_seed` for Rust `LibrarySpec`."""
    digest = hashlib.blake2b(f"{tag}:{int(base_seed)}:{int(rank)}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def extrapolate_curve_turns(
    curve: Mapping[int, float],
    *,
    target_max_turn: int = 20,
    growth_window: int = 3,
    min_growth: float = 1.05,
    max_growth: float = 1.35,
    default_growth: float = 1.20,
) -> dict[int, float]:
    """Extend a per-turn strength curve (e.g. turns 1..15) out to `target_max_turn` via clamped geometric growth."""
    if not curve:
        raise ValueError("curve must be non-empty")
    out = {int(t): float(v) for t, v in sorted(curve.items())}
    max_t = max(out)
    target_t = int(target_max_turn)
    if target_t <= max_t:
        return out

    # Estimate geometric growth per turn over the last `growth_window` intervals (e.g. T12->T15)
    t_lo = max(min(out), max_t - max(1, int(growth_window)))
    v_lo = out.get(t_lo, 0.0)
    v_hi = out.get(max_t, 0.0)
    span = max_t - t_lo
    if span > 0 and v_lo > 0.0 and v_hi > 0.0:
        raw_g = (v_hi / v_lo) ** (1.0 / float(span))
        growth = float(min(max(raw_g, float(min_growth)), float(max_growth)))
    else:
        growth = float(default_growth)

    cur = float(v_hi)
    for t in range(max_t + 1, target_t + 1):
        cur *= growth
        out[t] = float(cur)
    return out


def compile_rust_library_spec(
    entries_by_turn: Mapping[int, Sequence[Mapping[str, Any]]],
    curves: Mapping[str, Mapping[int, float]],
    *,
    seats: Sequence[int],
    rung_mix: Sequence[tuple[float, float]],
    sigma: float = 0.25,
    pool_size_per_round: int = 256,
    k_nearest: int = 8,
    run_seed: int = 0,
    late: int = 20,
    extras: bool = True,
    compile_seed: int = 0,
    max_rung: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pre-materialize a multi-rung (or single-tier) scaled Rust `LibrarySpec` with extrapolated late rounds.

    Rust `LibrarySpec` samples pre-built `LibEntry` records per `(round, seat)` with zero runtime Python
    round-trips and no dynamic stat scaling. This compiler pre-samples `pool_size_per_round` scaled entries
    for every round `1..late` using log-normal `target * exp(N(0, sigma))` + `k_nearest` matching, encoding
    exact `rung_mix` probabilities into `weights_by_round` (`cum_bits`).
    """
    from autotavern_rl.opponent_library import LibraryTurnIndex, interpolate_tier_curve, scale_entry

    if not rung_mix:
        raise ValueError("rung_mix must be non-empty")
    if int(pool_size_per_round) < 1:
        raise ValueError(f"pool_size_per_round must be >= 1, got {pool_size_per_round}")
    if int(late) < 1:
        raise ValueError(f"late must be >= 1, got {late}")
    if float(sigma) < 0.0 or not math.isfinite(float(sigma)):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")

    norm_mix: list[tuple[float, float]] = []
    w_sum = 0.0
    for r_raw, p_raw in rung_mix:
        rf, pf = float(r_raw), float(p_raw)
        if max_rung is not None and rf > float(max_rung) + 1e-9:
            raise ValueError(f"rung {rf} exceeds max_rung={max_rung}")
        if pf <= 0.0 or not math.isfinite(pf):
            raise ValueError(f"rung weight must be positive and finite, got {p_raw!r}")
        norm_mix.append((rf, pf))
        w_sum += pf
    norm_mix = [(r, p / w_sum) for r, p in norm_mix]

    index = LibraryTurnIndex(entries_by_turn)  # type: ignore[arg-type]
    sorted_keys = index.sorted_keys

    # Precompute interpolated + extrapolated curves for every rung in `norm_mix`
    rung_curves: list[tuple[float, float, dict[int, float]]] = []
    for rf, pf in norm_mix:
        base_c = interpolate_tier_curve(curves, rf)
        ext_c = extrapolate_curve_turns(base_c, target_max_turn=int(late))
        rung_curves.append((rf, pf, ext_c))

    # Allocate exact entry counts per rung per round (every active rung gets >= 1 entry);
    # per-entry weight = prob_i / count_i so total draw probability of rung_i equals prob_i exactly.
    n_rungs = len(rung_curves)
    pool_m = max(int(pool_size_per_round), n_rungs)
    raw_counts = [max(1, int(round(pf * pool_m))) for _, pf, _ in rung_curves]
    while sum(raw_counts) > pool_m:
        # Trim from the largest bucket > 1
        idx_max = max((i for i, c in enumerate(raw_counts) if c > 1), key=lambda i: raw_counts[i])
        raw_counts[idx_max] -= 1
    while sum(raw_counts) < pool_m:
        idx_best = max(range(n_rungs), key=lambda i: rung_curves[i][1] * pool_m - raw_counts[i])
        raw_counts[idx_best] += 1

    entries_by_round: dict[int, list[dict[str, Any]]] = {}
    weights_by_round: dict[int, list[float]] = {}
    scale_n = 0
    scale_in_band = 0
    rng = np.random.default_rng(int(compile_seed) & ((1 << 64) - 1))

    for r_turn in range(1, int(late) + 1):
        below = [t for t in sorted_keys if t <= r_turn]
        src_turn = max(below) if below else min(sorted_keys)
        round_entries: list[dict[str, Any]] = []
        round_weights: list[float] = []
        for (rf, pf, ext_c), cnt in zip(rung_curves, raw_counts):
            target_v = float(ext_c[r_turn])
            entry_w = float(pf) / float(cnt)
            for _ in range(cnt):
                goal = target_v * (math.exp(float(rng.normal(0.0, float(sigma)))) if float(sigma) > 0.0 else 1.0)
                lg = math.log(max(goal, 1e-6))
                nonempty, chosen_idx = index.pick_k_nearest_indices(src_turn, lg, int(k_nearest))
                picked = nonempty[int(chosen_idx[int(rng.integers(0, len(chosen_idx)))])]
                scaled, scale = scale_entry(picked, goal, 0.0, rng)
                lib_entry = extract_lib_entry_from_player(
                    scaled,
                    include_extras=bool(extras),
                    zero_pool_copies=True,
                )
                round_entries.append(lib_entry)
                round_weights.append(entry_w)
                scale_n += 1
                if 0.5 <= float(scale) <= 2.0:
                    scale_in_band += 1
        entries_by_round[r_turn] = round_entries
        weights_by_round[r_turn] = round_weights

    spec = build_rust_library_spec(
        seats=seats,
        entries_by_round=entries_by_round,
        run_seed=int(run_seed),
        late=int(late),
        extras=bool(extras),
        weights_by_round=weights_by_round,
    )
    stats = {
        "n_rounds": int(late),
        "pool_size_per_round": int(pool_m),
        "total_entries": len(spec["entries"]),
        "scale_n": int(scale_n),
        "scale_in_half_to_two": int(scale_in_band),
        "frac_scale_in_0p5_to_2p0": float(scale_in_band / scale_n) if scale_n > 0 else 0.0,
        "rung_mix": [(round(r, 6), round(p, 6)) for r, p in norm_mix],
        "extras": bool(extras),
    }
    return spec, stats


def parse_lib_info(raw: Any) -> tuple[int, int, int]:
    """Normalize `BatchEnv.lib_info()` (dict or 3-tuple) into `(fallbacks, dropped_trinkets, dropped_secrets)`."""
    if isinstance(raw, Mapping):
        return (
            int(raw.get("fallbacks", 0)),
            int(raw.get("dropped_trinkets", 0)),
            int(raw.get("dropped_secrets", 0)),
        )
    fb, dt, ds = raw
    return int(fb), int(dt), int(ds)


def verify_rust_library_spec(
    spec: Mapping[str, Any],
    *,
    preset: str | None = "37.2",
    controlled: Sequence[int] | None = None,
    check_steps: int = 8,
    fail_on_dropped: bool = True,
) -> dict[str, int]:
    """Instantiate a tiny `BatchEnv` with `spec`, step `check_steps`, and enforce zero lib errors/drops."""
    eff_preset = assert_env_preset_supported(preset)
    lib_seats = {int(s) for s in spec.get("seats") or ()}
    if controlled is None:
        free_seats = [s for s in range(8) if s not in lib_seats]
        if not free_seats:
            raise ValueError("LibrarySpec occupies all 8 seats; cannot select a controlled seat for verification")
        ctrl = (free_seats[0],)
    else:
        ctrl = tuple(int(s) for s in controlled)
    env = taverngym.BatchEnv(
        n_games=2,
        seed=12_345,
        controlled=ctrl,
        config=build_env_config(preset=eff_preset),
        threads=1,
        library=dict(spec),
    )
    for _ in range(max(1, int(check_steps))):
        obs = env.observe()
        mask = obs["action_mask"]
        acts = np.where(mask[:, 0], 0, mask.argmax(axis=1)).astype(np.int64)
        env.step(acts)

    lib_errors = int(env.lib_errors())
    fallbacks, dropped_trinkets, dropped_secrets = parse_lib_info(env.lib_info())
    report = {
        "lib_errors": lib_errors,
        "lib_fallbacks": fallbacks,
        "dropped_trinkets": dropped_trinkets,
        "dropped_secrets": dropped_secrets,
    }
    if lib_errors > 0:
        raise RuntimeError(f"Rust LibrarySpec verification failed: lib_errors={lib_errors}")
    if fail_on_dropped and (report["dropped_trinkets"] > 0 or report["dropped_secrets"] > 0):
        raise RuntimeError(
            f"Rust LibrarySpec verification failed with dropped extras: "
            f"trinkets={report['dropped_trinkets']}, secrets={report['dropped_secrets']}"
        )
    return report
