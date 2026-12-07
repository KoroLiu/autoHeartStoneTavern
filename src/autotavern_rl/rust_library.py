"""Adapter for `taverngym-37.2` Rust-native `BatchEnv` opponent libraries (`LibrarySpec`).

Matches `crates/taverngym/src/batch.rs::LibrarySpec`, `LibEntry`, `LibPool`, and `LibHero`:
- Uncontrolled seats in `LibrarySpec.seats` receive a sampled `LibEntry` at the start of every
  recruit turn inside Rust worker threads (zero Python `save/load` JSON round-trip).
- Injected minions have `pool_copies = 0` and `pool_parts = []` so they never leak into the shared pool.
- `cum_bits` stores IEEE-754 little-endian f64 bit patterns as uint64 for exact cross-language draws.
"""

from __future__ import annotations

import copy
import json
import math
import struct
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import taverngym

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
