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
MAX_STAGE3_TRAIN_RUNG: float = 5.0
MAX_STAGE3_MULTIPLIER: float = 25.0
_CONST_MIX_KEYS: frozenset[str] = frozenset({"kind", "rung", "weight"})
_PIECEWISE_MIX_KEYS: frozenset[str] = frozenset(
    {"kind", "early_rung", "late_rung", "ramp_start_turn", "ramp_end_turn", "weight"}
)
_KNOTS_MIX_KEYS: frozenset[str] = frozenset({"kind", "knots", "weight"})
_SNAPSHOT_MIX_KEYS: frozenset[str] = frozenset({"kind", "source", "weight"})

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


def _require_rung_float(field: str, val: Any, max_r: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{field} must be a finite number, got {val!r}")
    fval = float(val)
    if not (1.0 <= fval <= max_r):
        raise ValueError(f"{field} must lie in [1.0, {max_r}], got {fval}")
    return round(fval, 6)


def _require_turn_int(field: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{field} must be an integer >= 1, got {val!r}")
    return int(val)


def _parse_multiplier_knots(field: str, raw_knots: Any) -> list[list[Any]]:
    """Validate and canonicalize turn->multiplier knots into sorted `[[turn_int, mult_float], ...]`."""
    pairs: list[tuple[int, float]] = []
    if isinstance(raw_knots, Mapping):
        raw_items = list(raw_knots.items())
    elif isinstance(raw_knots, (list, tuple)) and len(raw_knots) > 0:
        raw_items = []
        for j, entry in enumerate(raw_knots):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"{field}[{j}] must be a [turn, multiplier] pair, got {entry!r}")
            raw_items.append((entry[0], entry[1]))
    else:
        raise ValueError(f"{field} must be a non-empty mapping or list of [turn, multiplier] pairs")

    if not raw_items:
        raise ValueError(f"{field} must be non-empty")

    seen_turns: set[int] = set()
    for t_raw, m_raw in raw_items:
        if isinstance(t_raw, str) and t_raw.strip().isdigit():
            t_int = int(t_raw.strip())
        elif isinstance(t_raw, int) and not isinstance(t_raw, bool):
            t_int = int(t_raw)
        else:
            raise ValueError(f"{field} turn key must be an integer >= 1, got {t_raw!r}")
        if t_int < 1:
            raise ValueError(f"{field} turn key must be >= 1, got {t_int}")
        if t_int in seen_turns:
            raise ValueError(f"{field} contains duplicate turn {t_int}")
        seen_turns.add(t_int)

        if isinstance(m_raw, bool) or not isinstance(m_raw, (int, float)) or not math.isfinite(float(m_raw)):
            raise ValueError(f"{field}[T{t_int}] multiplier must be a finite number, got {m_raw!r}")
        m_val = float(m_raw)
        m_rounded = round(m_val, 6)
        if not (0.0 < m_val <= MAX_STAGE3_MULTIPLIER) or m_rounded <= 0.0:
            raise ValueError(
                f"{field}[T{t_int}] multiplier must lie in [1e-6, {MAX_STAGE3_MULTIPLIER}], got {m_val}"
            )
        pairs.append((t_int, m_rounded))

    pairs.sort(key=lambda x: x[0])
    return [[t, m] for t, m in pairs]


def _require_positive_weight(field: str, w_raw: Any) -> float:
    if isinstance(w_raw, bool) or not isinstance(w_raw, (int, float)) or not math.isfinite(float(w_raw)):
        raise ValueError(f"{field} must be a finite number, got {w_raw!r}")
    w_val = float(w_raw)
    if w_val <= 0.0:
        raise ValueError(f"{field} must be > 0, got {w_val}")
    return w_val


def normalize_rust_rung_mix(
    raw: Any,
    *,
    max_rung: float = MAX_STAGE3_TRAIN_RUNG,
) -> list[dict[str, Any]]:
    """Validate and normalize a Stage 3 Rust `rung_mix` containing constant, piecewise-ramped,
    multi-knot T1-multiplier, and/or unscaled policy-snapshot components.

    Supported item forms:
      - Constant: `{"rung": 2.5, "weight": 0.5}` (or legacy `(2.5, 0.5)` tuple/list)
      - Piecewise: `{"early_rung": 2.0, "late_rung": 4.25, "ramp_start_turn": 8, "ramp_end_turn": 13, "weight": 0.5}`
      - Multiplier knots (relative to T1 bot median): `{"knots": {1: 1.0, 6: 1.0, 10: 5.25, 15: 11.5}, "weight": 0.5}`
      - Unscaled snapshot library draw: `{"source": "snapshot", "weight": 0.25}` (or `{"kind": "snapshot", "weight": 0.25}`)

    Returns a canonically sorted list of dicts with normalized `"weight"` summing to 1.0.
    """
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError("rust_library.rung_mix must be a non-empty list of curve entries")
    max_r = float(max_rung)
    if not math.isfinite(max_r) or max_r < 1.0 or max_r > MAX_STAGE3_TRAIN_RUNG + 1e-9:
        raise ValueError(f"max_rung must be finite in [1.0, {MAX_STAGE3_TRAIN_RUNG}], got {max_rung!r}")

    parsed: list[tuple[tuple[Any, ...], dict[str, Any], float]] = []
    seen: set[tuple[Any, ...]] = set()
    for idx, item in enumerate(raw):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            r_val = _require_rung_float(f"rust_library.rung_mix[{idx}][0]", item[0], max_r)
            w_val = _require_positive_weight(f"rust_library.rung_mix[{idx}][1] weight", item[1])
            key: tuple[Any, ...] = (0, r_val)
            if key in seen:
                raise ValueError(f"rust_library.rung_mix contains duplicate constant rung {r_val}")
            seen.add(key)
            parsed.append((key, {"kind": "const", "rung": r_val}, w_val))
            continue

        if not isinstance(item, Mapping):
            raise TypeError(f"rust_library.rung_mix[{idx}] must be a mapping or (rung, weight) pair, got {type(item).__name__}")
        keys = set(item.keys())
        has_const = "rung" in keys
        has_pw = bool(keys & {"early_rung", "late_rung", "ramp_start_turn", "ramp_end_turn"})
        has_knots = "knots" in keys
        has_snap = "source" in keys
        n_families = int(has_const) + int(has_pw) + int(has_knots) + int(has_snap)
        if n_families > 1:
            raise ValueError(f"rust_library.rung_mix[{idx}] cannot mix keys from multiple curve kinds")

        kind_raw = item.get("kind")
        if has_const or kind_raw == "const":
            if kind_raw is not None and kind_raw != "const":
                raise ValueError(f"rust_library.rung_mix[{idx}].kind must be 'const', got {kind_raw!r}")
            extra = sorted(keys - _CONST_MIX_KEYS)
            if extra:
                raise ValueError(f"rust_library.rung_mix[{idx}] has unknown keys: {extra}")
            if "rung" not in item or "weight" not in item:
                raise ValueError(f"rust_library.rung_mix[{idx}] must define both 'rung' and 'weight'")
            r_val = _require_rung_float(f"rust_library.rung_mix[{idx}].rung", item["rung"], max_r)
            w_val = _require_positive_weight(f"rust_library.rung_mix[{idx}].weight", item["weight"])
            key = (0, r_val)
            if key in seen:
                raise ValueError(f"rust_library.rung_mix contains duplicate constant rung {r_val}")
            seen.add(key)
            parsed.append((key, {"kind": "const", "rung": r_val}, w_val))
        elif has_pw or kind_raw == "piecewise":
            if kind_raw is not None and kind_raw != "piecewise":
                raise ValueError(f"rust_library.rung_mix[{idx}].kind must be 'piecewise', got {kind_raw!r}")
            extra = sorted(keys - _PIECEWISE_MIX_KEYS)
            if extra:
                raise ValueError(f"rust_library.rung_mix[{idx}] has unknown keys: {extra}")
            req = ("early_rung", "late_rung", "ramp_start_turn", "ramp_end_turn", "weight")
            missing = [k for k in req if k not in item]
            if missing:
                raise ValueError(f"rust_library.rung_mix[{idx}] missing required piecewise keys: {missing}")
            er = _require_rung_float(f"rust_library.rung_mix[{idx}].early_rung", item["early_rung"], max_r)
            lr = _require_rung_float(f"rust_library.rung_mix[{idx}].late_rung", item["late_rung"], max_r)
            if er == lr:
                raise ValueError(
                    f"rust_library.rung_mix[{idx}] requires early_rung != late_rung "
                    f"(got {er}; use 'rung' for a constant curve)"
                )
            rs = _require_turn_int(f"rust_library.rung_mix[{idx}].ramp_start_turn", item["ramp_start_turn"])
            re = _require_turn_int(f"rust_library.rung_mix[{idx}].ramp_end_turn", item["ramp_end_turn"])
            if rs >= re:
                raise ValueError(
                    f"rust_library.rung_mix[{idx}] requires ramp_start_turn < ramp_end_turn, got {rs} >= {re}"
                )
            w_val = _require_positive_weight(f"rust_library.rung_mix[{idx}].weight", item["weight"])
            key = (1, er, lr, rs, re)
            if key in seen:
                raise ValueError(
                    f"rust_library.rung_mix contains duplicate piecewise entry {er}->{lr}@T{rs}-{re}"
                )
            seen.add(key)
            parsed.append(
                (
                    key,
                    {
                        "kind": "piecewise",
                        "early_rung": er,
                        "late_rung": lr,
                        "ramp_start_turn": rs,
                        "ramp_end_turn": re,
                    },
                    w_val,
                )
            )
        elif has_knots or kind_raw == "multiplier_knots":
            if kind_raw is not None and kind_raw != "multiplier_knots":
                raise ValueError(f"rust_library.rung_mix[{idx}].kind must be 'multiplier_knots', got {kind_raw!r}")
            extra = sorted(keys - _KNOTS_MIX_KEYS)
            if extra:
                raise ValueError(f"rust_library.rung_mix[{idx}] has unknown keys: {extra}")
            if "knots" not in item or "weight" not in item:
                raise ValueError(f"rust_library.rung_mix[{idx}] must define both 'knots' and 'weight'")
            knots = _parse_multiplier_knots(f"rust_library.rung_mix[{idx}].knots", item["knots"])
            w_val = _require_positive_weight(f"rust_library.rung_mix[{idx}].weight", item["weight"])
            key = (2, tuple((t, m) for t, m in knots))
            if key in seen:
                raise ValueError(f"rust_library.rung_mix contains duplicate multiplier_knots entry {knots}")
            seen.add(key)
            parsed.append((key, {"kind": "multiplier_knots", "knots": knots}, w_val))
        elif has_snap or kind_raw == "snapshot":
            if kind_raw is not None and kind_raw != "snapshot":
                raise ValueError(f"rust_library.rung_mix[{idx}].kind must be 'snapshot', got {kind_raw!r}")
            extra = sorted(keys - _SNAPSHOT_MIX_KEYS)
            if extra:
                raise ValueError(f"rust_library.rung_mix[{idx}] has unknown keys: {extra}")
            if has_snap and item.get("source") != "snapshot":
                raise ValueError(f"rust_library.rung_mix[{idx}].source must be 'snapshot', got {item.get('source')!r}")
            if "weight" not in item:
                raise ValueError(f"rust_library.rung_mix[{idx}] must define 'weight'")
            w_val = _require_positive_weight(f"rust_library.rung_mix[{idx}].weight", item["weight"])
            key = (3,)
            if key in seen:
                raise ValueError("rust_library.rung_mix contains duplicate snapshot entry")
            seen.add(key)
            parsed.append((key, {"kind": "snapshot"}, w_val))
        else:
            raise ValueError(
                f"rust_library.rung_mix[{idx}] must define 'rung', piecewise keys, 'knots', or source='snapshot'"
            )

    parsed.sort(key=lambda row: row[0])
    max_w = max(w for _, _, w in parsed)
    scaled = [(spec, w / max_w) for _, spec, w in parsed]
    total_w = sum(w for _, w in scaled)
    return [{**spec, "weight": float(w / total_w)} for spec, w in scaled]


def format_rust_rung_mix(mix: Sequence[Mapping[str, Any]] | None) -> str | None:
    """Canonical string representation of a normalized Rust `rung_mix` (identical to `format_rung_mix` for pure const)."""
    from autotavern_rl.opponent_library import format_rung_key

    if not mix:
        return None
    parts: list[str] = []
    for item in mix:
        kind = item.get("kind", "const")
        w = float(item["weight"])
        if kind == "piecewise":
            er = format_rung_key(float(item["early_rung"]))
            lr = format_rung_key(float(item["late_rung"]))
            rs = int(item["ramp_start_turn"])
            re = int(item["ramp_end_turn"])
            parts.append(f"{er}->{lr}@T{rs}-{re}:{w:.6f}")
        elif kind == "multiplier_knots":
            k_str = ",".join(f"T{int(t)}:{format_rung_key(float(m))}x" for t, m in item["knots"])
            parts.append(f"knots({k_str}):{w:.6f}")
        elif kind == "snapshot":
            parts.append(f"snapshot:{w:.6f}")
        else:
            parts.append(f"{format_rung_key(float(item['rung']))}:{w:.6f}")
    return ",".join(parts)


def rust_rung_mix_equal(
    a: Sequence[Mapping[str, Any]] | None,
    b: Sequence[Mapping[str, Any]] | None,
) -> bool:
    """Equality check between two normalized Rust rung mixes (exact curve params, tight tol on normalized weights)."""
    if a is None or b is None:
        return a is None and b is None
    if len(a) != len(b):
        return False

    def _shape(item: Mapping[str, Any]) -> tuple[Any, ...]:
        kind = item.get("kind", "const")
        if kind == "piecewise":
            return (
                "piecewise",
                float(item["early_rung"]),
                float(item["late_rung"]),
                int(item["ramp_start_turn"]),
                int(item["ramp_end_turn"]),
            )
        if kind == "multiplier_knots":
            return ("multiplier_knots", tuple((int(t), float(m)) for t, m in item["knots"]))
        if kind == "snapshot":
            return ("snapshot",)
        return ("const", float(item["rung"]))

    for xa, xb in zip(a, b):
        if _shape(xa) != _shape(xb):
            return False
        if not math.isclose(float(xa["weight"]), float(xb["weight"]), rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True


def build_multiplier_knots_curve(
    curves: Mapping[str, Mapping[int, float]],
    *,
    knots: Sequence[Sequence[Any]] | Mapping[int | str, float],
    target_max_turn: int = 20,
) -> dict[int, float]:
    """Build a per-turn strength curve defined by `(turn, multiplier)` knots relative to the `T1` bot curve.

    Multipliers are linearly interpolated between consecutive knots, flat-held before the first knot
    and after the last knot, and applied onto `extrapolate_curve_turns(curves['T1'], target_max_turn)`.
    """
    if "T1" not in curves or not curves["T1"]:
        raise ValueError("curves must contain non-empty 'T1' base curve")
    target_t = int(target_max_turn)
    if target_t < 1:
        raise ValueError(f"target_max_turn must be >= 1, got {target_max_turn}")
    norm_knots = _parse_multiplier_knots("knots", knots)
    max_kt = int(norm_knots[-1][0])
    if max_kt > target_t:
        raise ValueError(
            f"multiplier_knots max turn={max_kt} exceeds target_max_turn/late={target_t}; "
            "final knot multiplier would never be reached within compiled rounds"
        )

    t1_ext = extrapolate_curve_turns(curves["T1"], target_max_turn=target_t)
    out: dict[int, float] = {}
    for t in sorted(t1_ext.keys()):
        if t <= norm_knots[0][0]:
            mult = float(norm_knots[0][1])
        elif t >= norm_knots[-1][0]:
            mult = float(norm_knots[-1][1])
        else:
            mult = float(norm_knots[-1][1])
            for i in range(len(norm_knots) - 1):
                t0, m0 = int(norm_knots[i][0]), float(norm_knots[i][1])
                t1, m1 = int(norm_knots[i + 1][0]), float(norm_knots[i + 1][1])
                if t0 <= t <= t1:
                    frac = float(t - t0) / float(t1 - t0)
                    mult = m0 + frac * (m1 - m0)
                    break
        out[int(t)] = float(t1_ext[t]) * mult
    return out


def build_piecewise_rung_curve(
    curves: Mapping[str, Mapping[int, float]],
    *,
    early_rung: float,
    late_rung: float,
    ramp_start_turn: int,
    ramp_end_turn: int,
    target_max_turn: int = 20,
) -> dict[int, float]:
    """Build a per-turn strength curve that stays at `early_rung` through `ramp_start_turn`,
    ramps linearly in rung space to `late_rung` by `ramp_end_turn`, and follows `late_rung`'s
    extrapolated growth for later turns (avoiding ramp-window overshoot during late extrapolation).
    """
    from autotavern_rl.opponent_library import interpolate_tier_curve

    rs = _require_turn_int("ramp_start_turn", ramp_start_turn)
    re = _require_turn_int("ramp_end_turn", ramp_end_turn)
    if rs >= re:
        raise ValueError(f"ramp_start_turn must be < ramp_end_turn, got {rs} >= {re}")
    target_t = int(target_max_turn)
    if target_t < 1:
        raise ValueError(f"target_max_turn must be >= 1, got {target_max_turn}")
    if re > target_t:
        raise ValueError(
            f"piecewise ramp_end_turn={re} exceeds target_max_turn/late={target_t}; "
            "late_rung would never be reached within compiled rounds"
        )

    # Compute exact endpoint extrapolated curves (matching constant-rung extrapolation order even on uneven slopes)
    early_ext = extrapolate_curve_turns(
        interpolate_tier_curve(curves, float(early_rung)), target_max_turn=target_t
    )
    late_ext = extrapolate_curve_turns(
        interpolate_tier_curve(curves, float(late_rung)), target_max_turn=target_t
    )
    ext_tiers: dict[str, dict[int, float]] = {
        tier: extrapolate_curve_turns(t_curve, target_max_turn=target_t)
        for tier, t_curve in curves.items()
    }

    turns = sorted(early_ext.keys())
    out: dict[int, float] = {}
    span = float(re - rs)
    lo_r = min(float(early_rung), float(late_rung))
    hi_r = max(float(early_rung), float(late_rung))
    for t in turns:
        if t <= rs:
            out[int(t)] = float(early_ext[t])
        elif t >= re:
            out[int(t)] = float(late_ext[t])
        else:
            frac = float(t - rs) / span
            r_t = float(early_rung) + frac * (float(late_rung) - float(early_rung))
            r_t = min(max(r_t, lo_r), hi_r)
            out[int(t)] = float(interpolate_tier_curve(ext_tiers, r_t)[t])
    return out


def compile_rust_library_spec(
    entries_by_turn: Mapping[int, Sequence[Mapping[str, Any]]],
    curves: Mapping[str, Mapping[int, float]],
    *,
    seats: Sequence[int],
    rung_mix: Sequence[tuple[float, float] | Mapping[str, Any]],
    sigma: float = 0.25,
    pool_size_per_round: int = 256,
    k_nearest: int = 8,
    run_seed: int = 0,
    late: int = 20,
    extras: bool = True,
    compile_seed: int = 0,
    max_rung: float | None = None,
    snapshot_entries_by_turn: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pre-materialize a multi-component scaled/snapshot Rust `LibrarySpec` with extrapolated late rounds.

    Rust `LibrarySpec` samples pre-built `LibEntry` records per `(round, seat)` with zero runtime Python
    round-trips and no dynamic stat scaling. This compiler pre-samples `pool_size_per_round` entries
    for every round `1..late` using log-normal `target * exp(N(0, sigma))` + `k_nearest` matching for
    curve-scaled components and direct unscaled (`1.0x`) sampling for `"snapshot"` components, encoding
    exact `rung_mix` probabilities into `weights_by_round` (`cum_bits`).
    """
    from autotavern_rl.opponent_library import (
        SCALE_MAX,
        SCALE_MIN,
        LibraryTurnIndex,
        _board_stats,
        interpolate_tier_curve,
        scale_entry,
    )

    if not rung_mix:
        raise ValueError("rung_mix must be non-empty")
    if int(pool_size_per_round) < 1:
        raise ValueError(f"pool_size_per_round must be >= 1, got {pool_size_per_round}")
    if int(late) < 1:
        raise ValueError(f"late must be >= 1, got {late}")
    if float(sigma) < 0.0 or not math.isfinite(float(sigma)):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")

    eff_max_rung = float(max_rung) if max_rung is not None else MAX_STAGE3_TRAIN_RUNG
    norm_mix = normalize_rust_rung_mix(rung_mix, max_rung=eff_max_rung)

    needs_snapshot = any(item["kind"] == "snapshot" for item in norm_mix)
    snap_pools: dict[int, list[Mapping[str, Any]]] = {}
    snap_keys: list[int] = []
    if needs_snapshot:
        if not snapshot_entries_by_turn:
            raise ValueError(
                "rust_library.rung_mix includes a 'snapshot' entry, but snapshot_entries_by_turn is empty/None"
            )
        for t, pool in snapshot_entries_by_turn.items():
            if not pool:
                continue
            nonempty = [e for e in pool if int(e.get("board_stats") or _board_stats(e.get("board") or ())) > 0]
            snap_pools[int(t)] = list(nonempty or pool)
        snap_keys = sorted(snap_pools.keys())
        if not snap_keys:
            raise ValueError("snapshot_entries_by_turn has no non-empty turns")

    needs_scaled = any(item["kind"] != "snapshot" for item in norm_mix)
    index: LibraryTurnIndex | None = LibraryTurnIndex(entries_by_turn) if needs_scaled else None  # type: ignore[arg-type]
    sorted_keys = index.sorted_keys if index is not None else []

    # Precompute interpolated + extrapolated curves for every curve-scaled entry in `norm_mix`
    rung_curves: list[tuple[dict[str, Any], float, dict[int, float] | None]] = []
    for item in norm_mix:
        pf = float(item["weight"])
        kind = item["kind"]
        if kind == "snapshot":
            rung_curves.append((item, pf, None))
        elif kind == "piecewise":
            ext_c = build_piecewise_rung_curve(
                curves,
                early_rung=float(item["early_rung"]),
                late_rung=float(item["late_rung"]),
                ramp_start_turn=int(item["ramp_start_turn"]),
                ramp_end_turn=int(item["ramp_end_turn"]),
                target_max_turn=int(late),
            )
            rung_curves.append((item, pf, ext_c))
        elif kind == "multiplier_knots":
            ext_c = build_multiplier_knots_curve(
                curves,
                knots=item["knots"],
                target_max_turn=int(late),
            )
            rung_curves.append((item, pf, ext_c))
        else:
            base_c = interpolate_tier_curve(curves, float(item["rung"]))
            ext_c = extrapolate_curve_turns(base_c, target_max_turn=int(late))
            rung_curves.append((item, pf, ext_c))

    # Allocate exact entry counts per component per round (every active entry gets >= 1 entry);
    # per-entry weight = prob_i / count_i so total draw probability of entry_i equals prob_i exactly.
    n_rungs = len(rung_curves)
    pool_m = max(int(pool_size_per_round), n_rungs)
    raw_counts = [max(1, int(round(pf * pool_m))) for _, pf, _ in rung_curves]
    while sum(raw_counts) > pool_m:
        idx_max = max((i for i, c in enumerate(raw_counts) if c > 1), key=lambda i: raw_counts[i])
        raw_counts[idx_max] -= 1
    while sum(raw_counts) < pool_m:
        idx_best = max(range(n_rungs), key=lambda i: rung_curves[i][1] * pool_m - raw_counts[i])
        raw_counts[idx_best] += 1

    entries_by_round: dict[int, list[dict[str, Any]]] = {}
    weights_by_round: dict[int, list[float]] = {}
    scale_n = 0
    scale_in_band = 0
    scale_clipped = 0
    snapshot_n = 0
    audit_turns = (6, 10, 12, 15)
    realized_stats_by_turn: dict[int, list[tuple[float, float]]] = {t: [] for t in audit_turns}
    rng = np.random.default_rng(int(compile_seed) & ((1 << 64) - 1))

    for r_turn in range(1, int(late) + 1):
        src_turn = 1
        if sorted_keys:
            below = [t for t in sorted_keys if t <= r_turn]
            src_turn = max(below) if below else min(sorted_keys)
        snap_src_turn = 1
        if snap_keys:
            s_below = [t for t in snap_keys if t <= r_turn]
            snap_src_turn = max(s_below) if s_below else min(snap_keys)

        round_entries: list[dict[str, Any]] = []
        round_weights: list[float] = []
        for (item, pf, ext_c), cnt in zip(rung_curves, raw_counts):
            entry_w = float(pf) / float(cnt)
            if item["kind"] == "snapshot":
                s_pool = snap_pools[snap_src_turn]
                for _ in range(cnt):
                    picked = s_pool[int(rng.integers(0, len(s_pool)))]
                    lib_entry = extract_lib_entry_from_player(
                        picked,
                        include_extras=bool(extras),
                        zero_pool_copies=True,
                    )
                    round_entries.append(lib_entry)
                    round_weights.append(entry_w)
                    snapshot_n += 1
                    if r_turn in realized_stats_by_turn:
                        realized_stats_by_turn[r_turn].append((float(_board_stats(lib_entry["board"])), entry_w))
                continue

            assert index is not None and ext_c is not None
            target_v = float(ext_c[r_turn])
            for _ in range(cnt):
                goal = target_v * (math.exp(float(rng.normal(0.0, float(sigma)))) if float(sigma) > 0.0 else 1.0)
                lg = math.log(max(goal, 1e-6))
                nonempty, chosen_idx = index.pick_k_nearest_indices(src_turn, lg, int(k_nearest))
                picked = nonempty[int(chosen_idx[int(rng.integers(0, len(chosen_idx)))])]
                picked_bs = int(picked.get("board_stats") or _board_stats(picked.get("board") or ()))
                raw_scale = 1.0 if picked_bs <= 0 else float(goal / float(picked_bs))
                scaled, scale = scale_entry(picked, goal, 0.0, rng)
                lib_entry = extract_lib_entry_from_player(
                    scaled,
                    include_extras=bool(extras),
                    zero_pool_copies=True,
                )
                round_entries.append(lib_entry)
                round_weights.append(entry_w)
                scale_n += 1
                f_scale = float(scale)
                if 0.5 <= f_scale <= 2.0:
                    scale_in_band += 1
                if picked_bs > 0 and (raw_scale > float(SCALE_MAX) or raw_scale < float(SCALE_MIN)):
                    scale_clipped += 1
                if r_turn in realized_stats_by_turn:
                    realized_stats_by_turn[r_turn].append((float(_board_stats(lib_entry["board"])), entry_w))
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
    realized_summary: dict[str, dict[str, float]] = {}
    for t in audit_turns:
        vw = realized_stats_by_turn[t]
        if vw:
            vals = np.asarray([x[0] for x in vw], dtype=np.float64)
            wts = np.asarray([x[1] for x in vw], dtype=np.float64)
            order = np.argsort(vals, kind="mergesort")
            s_vals = vals[order]
            s_wts = wts[order]
            cdf = np.cumsum(s_wts)
            cdf = cdf / float(cdf[-1])
            p50 = float(s_vals[min(int(np.searchsorted(cdf, 0.50, side="left")), len(s_vals) - 1)])
            p90 = float(s_vals[min(int(np.searchsorted(cdf, 0.90, side="left")), len(s_vals) - 1)])
            realized_summary[str(t)] = {
                "n": float(len(vw)),
                "p50": round(p50, 1),
                "p90": round(p90, 1),
            }
    all_const = all(item["kind"] == "const" for item in norm_mix)
    stats = {
        "n_rounds": int(late),
        "pool_size_per_round": int(pool_m),
        "total_entries": len(spec["entries"]),
        "scale_n": int(scale_n),
        "snapshot_n": int(snapshot_n),
        "scale_in_half_to_two": int(scale_in_band),
        "frac_scale_in_0p5_to_2p0": float(scale_in_band / scale_n) if scale_n > 0 else 0.0,
        "scale_clipped": int(scale_clipped),
        "frac_scale_clipped": float(scale_clipped / scale_n) if scale_n > 0 else 0.0,
        "realized_board_stats": realized_summary,
        "rung_mix": (
            [(round(float(item["rung"]), 6), round(float(item["weight"]), 6)) for item in norm_mix]
            if all_const
            else [{**item, "weight": round(float(item["weight"]), 6)} for item in norm_mix]
        ),
        "rung_mix_formatted": format_rust_rung_mix(norm_mix),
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
