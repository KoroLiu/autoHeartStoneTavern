"""PFSP historical snapshot opponent pool and multi-role seat mixer for Stage 2B."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from autotavern_rl.arena import HELD_OUT, HELD_OUT_SHA256, assert_not_held_out, load_policy
from autotavern_rl.checkpoint import _sha256_file
from autotavern_rl.model import EntityTransformerPolicy

N_SEATS = 8


@dataclass
class _PoolEntry:
    name: str
    ckpt_path: str
    sha256: str
    step: int
    protected: bool
    registered_order: int
    outcomes: deque[float]
    total_tables: int = 0
    total_seats: int = 0


class OpponentPool:
    """PFSP historical snapshot pool with sliding-window win rates, eviction protection, and HELD_OUT isolation.

    Sampling mixture:
        P(j) = pfsp_weight * ((1 - p_j)^2 / Z) + uniform_weight * (1 / K) + latest_weight * 1[j == latest]
    where `p_j` is the smoothed learner win rate against version `j` over the last `window_tables` tables:
        p_j = (sum(outcomes_j) + prior_tables * prior_win_rate) / (len(outcomes_j) + prior_tables)
    """

    def __init__(
        self,
        *,
        max_active: int = 12,
        window_tables: int = 256,
        prior_tables: float = 16.0,
        prior_win_rate: float = 0.5,
        pfsp_weight: float = 0.60,
        uniform_weight: float = 0.25,
        latest_weight: float = 0.15,
        max_copies_per_table: int = 2,
        blocked_sha256: Iterable[str] = (),
    ) -> None:
        if int(max_active) < 1:
            raise ValueError(f"max_active must be >= 1, got {max_active}")
        if int(window_tables) < 1:
            raise ValueError(f"window_tables must be >= 1, got {window_tables}")
        if float(prior_tables) < 0.0:
            raise ValueError(f"prior_tables must be >= 0, got {prior_tables}")
        if not (0.0 <= float(prior_win_rate) <= 1.0):
            raise ValueError(f"prior_win_rate must be in [0, 1], got {prior_win_rate}")
        if int(max_copies_per_table) < 1:
            raise ValueError(f"max_copies_per_table must be >= 1, got {max_copies_per_table}")
        w_sum = float(pfsp_weight) + float(uniform_weight) + float(latest_weight)
        if min(float(pfsp_weight), float(uniform_weight), float(latest_weight)) < 0.0 or w_sum <= 0.0:
            raise ValueError("Sampling weights must be non-negative with positive sum")

        self.max_active = int(max_active)
        self.window_tables = int(window_tables)
        self.prior_tables = float(prior_tables)
        self.prior_win_rate = float(prior_win_rate)
        self.pfsp_weight = float(pfsp_weight) / w_sum
        self.uniform_weight = float(uniform_weight) / w_sum
        self.latest_weight = float(latest_weight) / w_sum
        self.max_copies_per_table = int(max_copies_per_table)
        self._blocked_sha256: set[str] = set(HELD_OUT_SHA256) | {
            str(h).strip().lower() for h in blocked_sha256 if str(h).strip()
        }
        self._entries: dict[str, _PoolEntry] = {}
        self._next_order: int = 0
        self._last_evicted: list[dict[str, Any]] = []

    @property
    def blocked_sha256(self) -> frozenset[str]:
        return frozenset(self._blocked_sha256)

    def assert_allowed_file(self, name: str, path: Path | str) -> str:
        """Validate a checkpoint file against HELD_OUT names/stems and blocked SHA-256 digests; return sha256."""
        p = Path(path)
        assert_not_held_out([name, p.stem])
        if p.name in HELD_OUT:
            raise ValueError(f"held-out R3 references must not enter a training pool: {[p.name]}")
        if not p.is_file():
            raise FileNotFoundError(f"Snapshot checkpoint not found: {p}")
        sha = _sha256_file(p).lower()
        if sha in self._blocked_sha256:
            raise ValueError(
                f"Snapshot {name!r} ({p.name}) matches blocked/held-out sha256 {sha[:12]}"
            )
        return sha

    def _ordered_entries(self) -> list[_PoolEntry]:
        return sorted(self._entries.values(), key=lambda e: (e.step, e.registered_order))

    def active_names(self) -> list[str]:
        return [e.name for e in self._ordered_entries()]

    def get_entry(self, name: str) -> dict[str, Any]:
        e = self._entries[name]
        return {
            "name": e.name,
            "ckpt_path": e.ckpt_path,
            "sha256": e.sha256,
            "step": e.step,
            "protected": e.protected,
        }

    def pop_evicted(self) -> list[dict[str, Any]]:
        out = list(self._last_evicted)
        self._last_evicted.clear()
        return out

    def win_rate(self, name: str) -> float:
        e = self._entries[name]
        n = float(len(e.outcomes))
        denom = n + self.prior_tables
        if denom <= 0.0:
            return self.prior_win_rate
        return float((sum(e.outcomes) + self.prior_tables * self.prior_win_rate) / denom)

    def win_rates(self) -> dict[str, float]:
        return {e.name: self.win_rate(e.name) for e in self._ordered_entries()}

    def exposure_counts(self) -> dict[str, int]:
        return {e.name: int(e.total_seats) for e in self._ordered_entries()}

    def register(
        self,
        name: str,
        ckpt_path: Path | str,
        *,
        step: int,
        protected: bool = False,
        stored_path: str | None = None,
    ) -> str:
        """Register a snapshot into the active pool; reject HELD_OUT names/stems and blocked sha256.

        `stored_path` optionally overrides the path serialized in the pool entry (e.g. a filename
        relative to `checkpoints/pool/`) while `ckpt_path` is the actual file hashed & validated.
        """
        path = Path(ckpt_path)
        sha = self.assert_allowed_file(name, path)
        entry_path = str(stored_path) if stored_path is not None else str(path)

        if name in self._entries:
            existing = self._entries[name]
            existing.ckpt_path = entry_path
            existing.sha256 = sha
            existing.step = int(step)
            existing.protected = bool(existing.protected or protected)
            return sha

        self._entries[name] = _PoolEntry(
            name=str(name),
            ckpt_path=entry_path,
            sha256=sha,
            step=int(step),
            protected=bool(protected),
            registered_order=self._next_order,
            outcomes=deque(maxlen=self.window_tables),
        )
        self._next_order += 1

        while len(self._entries) > self.max_active:
            self._evict_one()
        return sha

    def _evict_one(self) -> None:
        ordered = self._ordered_entries()
        protected_names: set[str] = {e.name for e in ordered if e.protected}
        # Always protect latest 3 versions
        for e in ordered[-3:]:
            protected_names.add(e.name)
        # Protect up to 2 nemeses (lowest smoothed learner win rate among versions with >= 1 table)
        played = [e for e in ordered if e.name not in protected_names and len(e.outcomes) > 0]
        played.sort(key=lambda e: (self.win_rate(e.name), -e.total_tables, -e.step))
        for e in played[:2]:
            protected_names.add(e.name)

        candidates = [e for e in ordered if e.name not in protected_names]
        if not candidates:
            # Fallback only when max_active is smaller than protection count
            candidates = [e for e in ordered if not e.protected]
        if not candidates:
            candidates = list(ordered)

        # Partition steps into 4 time buckets and evict the oldest candidate from the most crowded bucket
        steps = [e.step for e in ordered]
        lo, hi = min(steps), max(steps)
        n_buckets = 4
        span = max(1, hi - lo + 1)

        def _bucket(step: int) -> int:
            return min(n_buckets - 1, int(((step - lo) * n_buckets) // span))

        bucket_counts = [0] * n_buckets
        for e in ordered:
            bucket_counts[_bucket(e.step)] += 1

        # Pick candidate in most crowded bucket; tie-break by oldest (step, registered_order)
        victim = min(
            candidates,
            key=lambda e: (-bucket_counts[_bucket(e.step)], e.step, e.registered_order),
        )
        removed = self._entries.pop(victim.name)
        self._last_evicted.append(
            {"name": removed.name, "ckpt_path": removed.ckpt_path, "sha256": removed.sha256, "step": removed.step}
        )

    def sampling_probs(self) -> dict[str, float]:
        ordered = self._ordered_entries()
        k = len(ordered)
        if k == 0:
            return {}
        wrs = np.array([self.win_rate(e.name) for e in ordered], dtype=np.float64)
        raw_pfsp = (1.0 - wrs) ** 2
        pfsp_sum = float(raw_pfsp.sum())
        q_pfsp = (raw_pfsp / pfsp_sum) if pfsp_sum > 0.0 else np.full(k, 1.0 / k, dtype=np.float64)
        q_unif = np.full(k, 1.0 / k, dtype=np.float64)
        q_latest = np.zeros(k, dtype=np.float64)
        q_latest[-1] = 1.0
        probs = self.pfsp_weight * q_pfsp + self.uniform_weight * q_unif + self.latest_weight * q_latest
        probs = probs / float(probs.sum())
        return {e.name: float(p) for e, p in zip(ordered, probs)}

    def sample_wave_subset(self, max_snapshots: int, rng: np.random.Generator) -> list[str]:
        """Sample up to `max_snapshots` active opponent names with distinct sha256 using PFSP weights.

        Drawing distinct-sha snapshots without replacement weighted by `sampling_probs()` bounds the
        number of frozen Transformer models executed per rollout wave while preserving PFSP priority.
        """
        ordered = self._ordered_entries()
        if not ordered:
            raise ValueError("OpponentPool is empty; register at least one snapshot before sampling")
        cap = int(max_snapshots)
        if cap <= 0:
            return [e.name for e in ordered]
        prob_map = self.sampling_probs()
        base_probs = np.array([prob_map[e.name] for e in ordered], dtype=np.float64)

        chosen: list[str] = []
        used_shas: set[str] = set()
        for _ in range(cap):
            eligible = np.array([e.sha256 not in used_shas for e in ordered], dtype=bool)
            if not bool(eligible.any()):
                break
            p = np.where(eligible, base_probs, 0.0)
            p_sum = float(p.sum())
            if p_sum <= 0.0:
                p = eligible.astype(np.float64)
                p = p / float(p.sum())
            else:
                p = p / p_sum
            idx = int(rng.choice(len(ordered), p=p))
            pick = ordered[idx]
            chosen.append(pick.name)
            used_shas.add(pick.sha256)
        return chosen

    def sample_seats(
        self,
        n_seats: int,
        rng: np.random.Generator,
        *,
        allowed_names: Sequence[str] | None = None,
    ) -> list[str]:
        """Sample `n_seats` opponent names respecting `max_copies_per_table` per sha256 when possible."""
        if int(n_seats) <= 0:
            return []
        ordered = self._ordered_entries()
        if allowed_names is not None:
            allowed_set = set(allowed_names)
            ordered = [e for e in ordered if e.name in allowed_set]
        if not ordered:
            raise ValueError("OpponentPool is empty; register at least one snapshot before sampling")
        prob_map = self.sampling_probs()
        base_probs = np.array([prob_map[e.name] for e in ordered], dtype=np.float64)

        chosen: list[str] = []
        sha_counts: dict[str, int] = {}
        cap = self.max_copies_per_table

        for _ in range(int(n_seats)):
            eligible = np.array([sha_counts.get(e.sha256, 0) < cap for e in ordered], dtype=bool)
            while not bool(eligible.any()):
                cap += 1
                eligible = np.array([sha_counts.get(e.sha256, 0) < cap for e in ordered], dtype=bool)
            p = np.where(eligible, base_probs, 0.0)
            p_sum = float(p.sum())
            if p_sum <= 0.0:
                p = eligible.astype(np.float64)
                p = p / float(p.sum())
            else:
                p = p / p_sum
            idx = int(rng.choice(len(ordered), p=p))
            pick = ordered[idx]
            chosen.append(pick.name)
            sha_counts[pick.sha256] = sha_counts.get(pick.sha256, 0) + 1
        return chosen

    def record_table(
        self,
        learner_placements: Sequence[int],
        opp_placements: Mapping[str, Sequence[int]],
    ) -> None:
        """Update sliding-window win rates from one completed table (weight 1 per version per table; tie=0.5)."""
        valid_l = [int(p) for p in learner_placements if int(p) > 0]
        if not valid_l:
            return
        for opp_name, o_list in opp_placements.items():
            entry = self._entries.get(str(opp_name))
            if entry is None:
                continue
            valid_o = [int(p) for p in o_list if int(p) > 0]
            if not valid_o:
                continue
            wins = 0.0
            pairs = 0
            for lp in valid_l:
                for op in valid_o:
                    if lp < op:
                        wins += 1.0
                    elif lp == op:
                        wins += 0.5
                    pairs += 1
            if pairs > 0:
                entry.outcomes.append(float(wins / pairs))
                entry.total_tables += 1
                entry.total_seats += len(valid_o)

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_active": self.max_active,
            "window_tables": self.window_tables,
            "prior_tables": self.prior_tables,
            "prior_win_rate": self.prior_win_rate,
            "pfsp_weight": self.pfsp_weight,
            "uniform_weight": self.uniform_weight,
            "latest_weight": self.latest_weight,
            "max_copies_per_table": self.max_copies_per_table,
            "blocked_sha256": sorted(self._blocked_sha256),
            "next_order": self._next_order,
            "entries": [
                {
                    "name": e.name,
                    "ckpt_path": e.ckpt_path,
                    "sha256": e.sha256,
                    "step": e.step,
                    "protected": e.protected,
                    "registered_order": e.registered_order,
                    "outcomes": list(e.outcomes),
                    "total_tables": e.total_tables,
                    "total_seats": e.total_seats,
                }
                for e in self._ordered_entries()
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.max_active = int(state["max_active"])
        self.window_tables = int(state["window_tables"])
        self.prior_tables = float(state["prior_tables"])
        self.prior_win_rate = float(state["prior_win_rate"])
        self.pfsp_weight = float(state["pfsp_weight"])
        self.uniform_weight = float(state["uniform_weight"])
        self.latest_weight = float(state["latest_weight"])
        self.max_copies_per_table = int(state["max_copies_per_table"])
        # Preserve current & authoritative HELD_OUT blocked digests alongside restored ones
        merged_blocked = (
            set(self._blocked_sha256)
            | set(HELD_OUT_SHA256)
            | {str(h).strip().lower() for h in state.get("blocked_sha256", ()) if str(h).strip()}
        )
        new_entries: dict[str, _PoolEntry] = {}
        for raw in state.get("entries", ()):
            e_name = str(raw["name"])
            e_path = str(raw["ckpt_path"])
            e_sha = str(raw["sha256"]).strip().lower()
            assert_not_held_out([e_name, Path(e_path).stem])
            if Path(e_path).name in HELD_OUT:
                raise ValueError(f"held-out R3 references must not enter a training pool: {[Path(e_path).name]}")
            if e_sha in merged_blocked:
                raise ValueError(
                    f"Restored pool entry {e_name!r} matches blocked/held-out sha256 {e_sha[:12]}"
                )
            new_entries[e_name] = _PoolEntry(
                name=e_name,
                ckpt_path=e_path,
                sha256=e_sha,
                step=int(raw["step"]),
                protected=bool(raw["protected"]),
                registered_order=int(raw["registered_order"]),
                outcomes=deque((float(x) for x in raw.get("outcomes", ())), maxlen=self.window_tables),
                total_tables=int(raw.get("total_tables", 0)),
                total_seats=int(raw.get("total_seats", 0)),
            )
        self._blocked_sha256 = merged_blocked
        self._next_order = int(state["next_order"])
        self._entries = new_entries
        self._last_evicted.clear()


@dataclass
class WaveSeatPlan:
    controlled: tuple[int, ...]
    n_games: int
    n_ctrl: int
    is_learner_slot: np.ndarray  # bool [n_slots]
    slot_opp_name: list[str | None]  # len n_slots
    slot_opp_sha: list[str | None]  # len n_slots
    is_library_slot: np.ndarray | None = None  # bool [n_slots] (Stage 2C)
    game_library_seats: list[tuple[int, ...]] | None = None  # len n_games: physical seat indices 0..7


class OpponentSeatMixer:
    """Plans rotated multi-role waves (learners + frozen snapshots + library + engine bots) and caches snapshot weights by sha256."""

    VALID_SNAPSHOT_PRECISIONS: tuple[str, ...] = ("match", "fp32", "bf16")

    def __init__(
        self,
        *,
        pool: OpponentPool,
        n_learners: int,
        n_snapshots: int,
        n_bots: int,
        device: torch.device,
        seed: int = 0,
        pool_dir: Path | str | None = None,
        wave_max_snapshots: int = 0,
        snapshot_precision: str = "match",
        n_library: int = 0,
    ) -> None:
        if int(n_learners) < 1 or int(n_snapshots) < 0 or int(n_bots) < 0 or int(n_library) < 0:
            raise ValueError(
                f"Invalid seat counts: learners={n_learners}, snapshots={n_snapshots}, "
                f"bots={n_bots}, library={n_library}"
            )
        if int(n_learners) + int(n_snapshots) + int(n_bots) + int(n_library) != N_SEATS:
            raise ValueError(
                f"learners ({n_learners}) + snapshots ({n_snapshots}) + bots ({n_bots}) + library ({n_library}) "
                f"must equal {N_SEATS}"
            )
        if isinstance(wave_max_snapshots, bool) or not isinstance(wave_max_snapshots, int) or wave_max_snapshots < 0:
            raise ValueError(f"wave_max_snapshots must be an int >= 0, got {wave_max_snapshots!r}")
        wms = int(wave_max_snapshots)
        if wms > 0 and int(n_snapshots) > 0:
            min_needed = math.ceil(int(n_snapshots) / max(1, int(pool.max_copies_per_table)))
            if wms < min_needed:
                raise ValueError(
                    f"wave_max_snapshots ({wms}) must be >= ceil(n_snapshots / max_copies_per_table) = {min_needed}"
                )
        sprec = str(snapshot_precision).strip().lower()
        if sprec not in self.VALID_SNAPSHOT_PRECISIONS:
            raise ValueError(
                f"Unsupported snapshot_precision {snapshot_precision!r}; expected one of {self.VALID_SNAPSHOT_PRECISIONS}"
            )
        self.pool = pool
        self.n_learners = int(n_learners)
        self.n_snapshots = int(n_snapshots)
        self.n_bots = int(n_bots)
        self.n_library = int(n_library)
        self.device = device
        self.seed = int(seed)
        self.pool_dir = Path(pool_dir) if pool_dir is not None else None
        self.wave_max_snapshots = wms
        self.snapshot_precision = sprec
        self._models_by_sha: dict[str, EntityTransformerPolicy] = {}

    def resolve_snapshot_amp_dtype(self, learner_amp_dtype: torch.dtype | None) -> torch.dtype | None:
        """Resolve autocast dtype for frozen opponent snapshot inference only (never affects learner)."""
        if self.snapshot_precision == "match":
            return learner_amp_dtype
        if self.snapshot_precision == "fp32":
            return None
        if self.snapshot_precision == "bf16":
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return None
        raise ValueError(f"Unsupported snapshot_precision {self.snapshot_precision!r}")

    def resolve_path(self, ckpt_path: str | Path) -> Path:
        p = Path(ckpt_path)
        if not p.is_absolute() and self.pool_dir is not None:
            return self.pool_dir / p
        return p

    def sync_cache(self) -> None:
        """Drop cached snapshot models whose sha256 is no longer active in the pool."""
        active_shas = {self.pool.get_entry(n)["sha256"] for n in self.pool.active_names()}
        for sha in list(self._models_by_sha):
            if sha not in active_shas:
                del self._models_by_sha[sha]

    def get_model(self, sha256: str, ckpt_path: str | Path) -> EntityTransformerPolicy:
        expected_sha = str(sha256).strip().lower()
        if expected_sha in self.pool.blocked_sha256:
            raise ValueError(f"Refusing to load blocked/held-out snapshot sha256 {expected_sha[:12]}")
        model = self._models_by_sha.get(expected_sha)
        if model is None:
            resolved = self.resolve_path(ckpt_path)
            actual_sha = self.pool.assert_allowed_file(resolved.stem, resolved)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Snapshot integrity check failed for {resolved.name}: "
                    f"expected sha256={expected_sha[:12]}, actual={actual_sha[:12]}"
                )
            loaded, _, _ = load_policy(resolved, self.device)
            loaded.eval()
            for p in loaded.parameters():
                p.requires_grad_(False)
            self._models_by_sha[expected_sha] = loaded
            model = loaded
        return model

    def plan_wave(self, n_games: int, wave_idx: int) -> WaveSeatPlan:
        """Rotate 8-seat role assignment by `wave_idx % 8`, sample PFSP snapshot seats, and assign library seats."""
        offset = int(wave_idx) % N_SEATS
        rotated = [(s + offset) % N_SEATS for s in range(N_SEATS)]
        learner_set = set(rotated[: self.n_learners])
        snap_set = set(rotated[self.n_learners : self.n_learners + self.n_snapshots])
        lib_set = set(
            rotated[self.n_learners + self.n_snapshots : self.n_learners + self.n_snapshots + self.n_library]
        )
        controlled = tuple(sorted(learner_set | snap_set | lib_set))
        n_ctrl = len(controlled)
        n_slots = int(n_games) * n_ctrl

        is_learner = np.zeros(n_slots, dtype=bool)
        is_library = np.zeros(n_slots, dtype=bool)
        slot_opp_name: list[str | None] = [None] * n_slots
        slot_opp_sha: list[str | None] = [None] * n_slots

        rng = np.random.default_rng(self.seed + int(wave_idx) * 9973 + 17)
        snap_ctrl_positions = [i for i, seat in enumerate(controlled) if seat in snap_set]
        learner_ctrl_positions = [i for i, seat in enumerate(controlled) if seat in learner_set]
        lib_ctrl_positions = [i for i, seat in enumerate(controlled) if seat in lib_set]
        lib_seats_sorted = tuple(sorted(lib_set))
        wave_allowed = (
            self.pool.sample_wave_subset(self.wave_max_snapshots, rng)
            if (self.n_snapshots > 0 and self.wave_max_snapshots > 0)
            else None
        )

        for g in range(int(n_games)):
            base = g * n_ctrl
            for pos in learner_ctrl_positions:
                is_learner[base + pos] = True
            for pos in lib_ctrl_positions:
                is_library[base + pos] = True
            if self.n_snapshots > 0:
                picks = self.pool.sample_seats(self.n_snapshots, rng, allowed_names=wave_allowed)
                for pos, name in zip(snap_ctrl_positions, picks):
                    entry = self.pool.get_entry(name)
                    slot_opp_name[base + pos] = name
                    slot_opp_sha[base + pos] = entry["sha256"]
                    # Ensure model is loaded into cache
                    self.get_model(entry["sha256"], entry["ckpt_path"])

        return WaveSeatPlan(
            controlled=controlled,
            n_games=int(n_games),
            n_ctrl=n_ctrl,
            is_learner_slot=is_learner,
            slot_opp_name=slot_opp_name,
            slot_opp_sha=slot_opp_sha,
            is_library_slot=is_library,
            game_library_seats=[lib_seats_sorted for _ in range(int(n_games))] if self.n_library > 0 else None,
        )
