"""BatchEnv wrapper with deterministic wave seeding, turn action caps, and multi-seat hook."""

from __future__ import annotations

from typing import Sequence

import taverngym

# Realistic Hearthstone Battlegrounds per-turn action budget (capped at 60 like built-in bots).
# Prevents zero-cost Move/Freeze infinite-action reward hacking when RulesConfig.turn_action_caps is empty.
DEFAULT_TURN_ACTION_CAPS: tuple[int, ...] = (15, 20, 25, 30, 35, 45, 50, 55, 60)


def build_env_config(
    turn_action_caps: Sequence[int] | None = DEFAULT_TURN_ACTION_CAPS,
    extra: dict | None = None,
) -> dict | None:
    """Build a TavernGym RulesConfig override dict with safe turn_action_caps."""
    cfg: dict = dict(extra) if extra is not None else {}
    if turn_action_caps is not None and "turn_action_caps" not in cfg:
        caps = [int(c) for c in turn_action_caps]
        if caps:
            cfg["turn_action_caps"] = caps
    return cfg or None


class EnvRunner:
    """Manages fresh synchronous TavernGym `BatchEnv` waves with deterministic per-wave seeding."""

    def __init__(
        self,
        n_games: int,
        seed: int = 0,
        threads: int = 4,
        controlled: Sequence[int] = (0,),
        config: dict | None = None,
        turn_action_caps: Sequence[int] | None = DEFAULT_TURN_ACTION_CAPS,
    ) -> None:
        if n_games <= 0:
            raise ValueError(f"n_games must be positive, got {n_games}")
        self.n_games = int(n_games)
        self.base_seed = int(seed)
        self.threads = int(threads)
        self.controlled = tuple(int(c) for c in controlled)
        self.config = build_env_config(turn_action_caps=turn_action_caps, extra=config)
        self._wave_counter = 0

    def state_dict(self) -> dict:
        return {"wave_counter": self._wave_counter}

    def load_state_dict(self, state: dict) -> None:
        self._wave_counter = int(state["wave_counter"])

    def make_wave_env(self, controlled: Sequence[int] | None = None) -> taverngym.BatchEnv:
        """Create a fresh BatchEnv wave so zero unfinished episodes carry across policy versions."""
        wave_seed = self.base_seed + self._wave_counter * 1_000_003
        self._wave_counter += 1
        seats = self.controlled if controlled is None else tuple(int(c) for c in controlled)
        return taverngym.BatchEnv(
            n_games=self.n_games,
            seed=wave_seed,
            controlled=seats,
            config=self.config,
            threads=self.threads,
        )
