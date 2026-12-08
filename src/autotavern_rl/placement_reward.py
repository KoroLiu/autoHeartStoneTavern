"""Terminal placement reward curves and decision-indexed annealing for Stage 3 (first-place goal).

Why Python-side delta shaping instead of modifying Rust `taverngym`:
  - `taverngym` emits linear terminal placement reward `1 - 2*(place - 1)/7` in `[-1, +1]`
    (`mean = 0.0`, `std = sqrt(3/7) ~= 0.654654`).
  - `ppo_train.py` normalizes advantages globally across DDP ranks, so matching the linear
    table's zero mean and standard deviation preserves value-head target scale and `value_coef`
    balance while shifting relative placement incentives toward 1st/2nd-place scaling.
  - Because shaping is applied as `delta = shaped(place; alpha) - linear(place)` on terminal
    steps (`1 <= place <= 8`), the 8-class auxiliary placement head (`aux_coef = 0.1`) remains
    100% reward-independent and provides an unbiased consistency check `sum_k p_k * r'_k` vs `V(s)`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# Exact Rust `placement_reward(place, 8)` = 1.0 - 2.0 * (place - 1) / 7.0
LINEAR_PLACEMENT_REWARDS: tuple[float, ...] = tuple(1.0 - 2.0 * float(p - 1) / 7.0 for p in range(1, 9))
LINEAR_REWARD_STD: float = float(np.std(np.asarray(LINEAR_PLACEMENT_REWARDS, dtype=np.float64)))

# Raw unnormalized templates (strictly decreasing 1st -> 8th) before exact mean=0, std=sqrt(3/7) scaling:
# - `first_place_mild`: ~2.3:1 4th->1st vs 4th->7th upside ratio (default Stage 3 recommendation)
# - `first_place_aggressive`: ~4.0:1 upside ratio (higher variance, optional ablation)
_RAW_PRESETS: dict[str, tuple[float, ...]] = {
    "linear": LINEAR_PLACEMENT_REWARDS,
    "first_place_mild": (1.32, 0.61, 0.22, -0.04, -0.23, -0.43, -0.62, -0.82),
    "first_place_aggressive": (1.40, 0.55, 0.05, -0.15, -0.30, -0.42, -0.53, -0.60),
}

VALID_REWARD_SCHEMES: frozenset[str] = frozenset({*_RAW_PRESETS.keys(), "custom"})
_REWARD_CFG_KEYS: frozenset[str] = frozenset(
    {"scheme", "start_decisions", "end_decisions", "custom_rewards", "standardize"}
)


def linear_placement_reward(placement: int) -> float:
    """Return Rust engine's linear terminal reward for `placement` in `1..8` (0.0 if truncated/0)."""
    pl = int(placement)
    if pl < 1 or pl > 8:
        return 0.0
    return float(LINEAR_PLACEMENT_REWARDS[pl - 1])


def standardize_placement_rewards(raw: Sequence[float], *, target_std: float = LINEAR_REWARD_STD) -> tuple[float, ...]:
    """Validate an 8-element strictly decreasing reward table and center/scale to mean=0, std=target_std."""
    if len(raw) != 8:
        raise ValueError(f"Placement reward table must have exactly 8 entries (1st..8th), got {len(raw)}")
    vals: list[float] = []
    for i, x in enumerate(raw):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ValueError(f"Placement reward[{i}] must be a finite number, got {x!r}")
        vals.append(float(x))
    for i in range(7):
        if vals[i] <= vals[i + 1]:
            raise ValueError(
                f"Placement reward table must be strictly decreasing (1st > 2nd > ... > 8th), "
                f"got index {i}={vals[i]} <= index {i + 1}={vals[i + 1]}"
            )
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr - float(arr.mean())
    std = float(arr.std())
    if std <= 1e-12:
        raise ValueError("Placement reward table has degenerate zero standard deviation")
    arr = arr * (float(target_std) / std)
    return tuple(float(v) for v in arr)


PRESET_PLACEMENT_REWARDS: dict[str, tuple[float, ...]] = {
    name: (LINEAR_PLACEMENT_REWARDS if name == "linear" else standardize_placement_rewards(raw))
    for name, raw in _RAW_PRESETS.items()
}


@dataclass(frozen=True)
class PlacementRewardSchedule:
    """Decision-indexed terminal placement reward schedule: `r(p; alpha) = (1 - alpha) * linear + alpha * target`.

    `alpha` is a pure function of `total_decisions`, making checkpoint `--resume` strictly deterministic
    without extra mutable state.
    """

    scheme: str = "linear"
    start_decisions: int = 0
    end_decisions: int = 0
    target_table: tuple[float, ...] = LINEAR_PLACEMENT_REWARDS
    standardize: bool = True

    def alpha_at(self, total_decisions: int) -> float:
        """Compute interpolation weight `alpha in [0.0, 1.0]` at `total_decisions`."""
        if self.scheme == "linear":
            return 0.0
        d = max(0, int(total_decisions))
        start = int(self.start_decisions)
        end = int(self.end_decisions)
        if end <= start:
            return 1.0 if d >= start else 0.0
        if d <= start:
            return 0.0
        if d >= end:
            return 1.0
        return float(d - start) / float(end - start)

    def table_at(self, total_decisions: int) -> tuple[float, ...]:
        """Return the 8-element placement reward table active at `total_decisions`."""
        alpha = self.alpha_at(total_decisions)
        if alpha <= 0.0:
            return LINEAR_PLACEMENT_REWARDS
        if alpha >= 1.0:
            return self.target_table
        return tuple(
            float((1.0 - alpha) * lin + alpha * tgt)
            for lin, tgt in zip(LINEAR_PLACEMENT_REWARDS, self.target_table)
        )

    def reward_for_placement(self, placement: int, total_decisions: int) -> float:
        pl = int(placement)
        if pl < 1 or pl > 8:
            return 0.0
        return float(self.table_at(total_decisions)[pl - 1])

    def delta_for_placement(self, placement: int, total_decisions: int) -> float:
        """Return `shaped(pl; alpha) - linear(pl)` (`0.0` when `placement == 0` / truncated)."""
        pl = int(placement)
        if pl < 1 or pl > 8:
            return 0.0
        alpha = self.alpha_at(total_decisions)
        if alpha <= 0.0:
            return 0.0
        lin = LINEAR_PLACEMENT_REWARDS[pl - 1]
        tgt = self.target_table[pl - 1]
        return float(alpha * (tgt - lin))

    def manifest_fields(self) -> dict[str, Any]:
        return {
            "reward_scheme": self.scheme,
            "reward_start_decisions": int(self.start_decisions),
            "reward_end_decisions": int(self.end_decisions),
            "reward_standardize": bool(self.standardize),
            "reward_target_table": [round(float(x), 6) for x in self.target_table],
        }

    def resume_fingerprint(self) -> dict[str, Any]:
        """Canonical identity checked on `--resume` so reward targets never change mid-run."""
        if self.scheme == "linear":
            return {
                "scheme": "linear",
                "start_decisions": 0,
                "end_decisions": 0,
                "standardize": True,
                "target_table": [round(float(x), 6) for x in LINEAR_PLACEMENT_REWARDS],
            }
        return {
            "scheme": self.scheme,
            "start_decisions": int(self.start_decisions),
            "end_decisions": int(self.end_decisions),
            "standardize": bool(self.standardize),
            "target_table": [round(float(x), 6) for x in self.target_table],
        }


def validate_placement_reward_cfg(raw: Mapping[str, Any] | None) -> PlacementRewardSchedule | None:
    """Parse and validate `TrainConfig.placement_reward` into an immutable `PlacementRewardSchedule`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError(f"placement_reward must be a mapping or None, got {type(raw).__name__}")
    unknown = sorted(set(raw.keys()) - _REWARD_CFG_KEYS)
    if unknown:
        raise ValueError(f"Unknown placement_reward keys: {unknown}")

    scheme = str(raw.get("scheme", "linear")).strip()
    if scheme not in VALID_REWARD_SCHEMES:
        raise ValueError(f"Unsupported placement_reward.scheme={scheme!r}; expected one of {sorted(VALID_REWARD_SCHEMES)}")

    start_raw = raw.get("start_decisions", 0)
    end_raw = raw.get("end_decisions", start_raw)
    if isinstance(start_raw, bool) or not isinstance(start_raw, int) or start_raw < 0:
        raise ValueError(f"placement_reward.start_decisions must be a non-negative int, got {start_raw!r}")
    if isinstance(end_raw, bool) or not isinstance(end_raw, int) or end_raw < start_raw:
        raise ValueError(
            f"placement_reward.end_decisions ({end_raw!r}) must be an int >= start_decisions ({start_raw})"
        )

    standardize = bool(raw.get("standardize", True))
    custom_raw = raw.get("custom_rewards")
    if scheme == "custom":
        if not isinstance(custom_raw, Sequence) or isinstance(custom_raw, (str, bytes)):
            raise ValueError("placement_reward.scheme='custom' requires 'custom_rewards' (8-float sequence)")
        if standardize:
            target = standardize_placement_rewards(custom_raw)
        else:
            if len(custom_raw) != 8:
                raise ValueError(f"custom_rewards must have 8 entries, got {len(custom_raw)}")
            vals = [float(x) for x in custom_raw]
            if any(not math.isfinite(v) for v in vals):
                raise ValueError("custom_rewards must contain only finite floats")
            for i in range(7):
                if vals[i] <= vals[i + 1]:
                    raise ValueError("custom_rewards must be strictly decreasing (1st > ... > 8th)")
            target = tuple(vals)
    else:
        if custom_raw is not None:
            raise ValueError(f"custom_rewards is only allowed when scheme='custom' (got scheme={scheme!r})")
        if not standardize and scheme != "linear":
            raise ValueError(
                f"Built-in preset scheme={scheme!r} is always standardized; "
                "use scheme='custom' with standardize=false for unstandardized custom rewards"
            )
        target = PRESET_PLACEMENT_REWARDS[scheme]

    return PlacementRewardSchedule(
        scheme=scheme,
        start_decisions=int(start_raw),
        end_decisions=int(end_raw),
        target_table=target,
        standardize=standardize,
    )
