"""BatchEnv wrapper with deterministic wave seeding and clean multi-seat extension hook."""

from __future__ import annotations

from typing import Sequence

import taverngym


class EnvRunner:
    """Manages fresh synchronous TavernGym `BatchEnv` waves with deterministic per-wave seeding."""

    def __init__(
        self,
        n_games: int,
        seed: int = 0,
        threads: int = 4,
        controlled: Sequence[int] = (0,),
        config: dict | None = None,
    ) -> None:
        if n_games <= 0:
            raise ValueError(f"n_games must be positive, got {n_games}")
        self.n_games = int(n_games)
        self.base_seed = int(seed)
        self.threads = int(threads)
        self.controlled = tuple(int(c) for c in controlled)
        self.config = dict(config) if config is not None else None
        self._wave_counter = 0

    def state_dict(self) -> dict:
        return {"wave_counter": self._wave_counter}

    def load_state_dict(self, state: dict) -> None:
        self._wave_counter = int(state["wave_counter"])

    def make_wave_env(self) -> taverngym.BatchEnv:
        """Create a fresh BatchEnv wave so zero unfinished episodes carry across policy versions."""
        wave_seed = self.base_seed + self._wave_counter * 1_000_003
        self._wave_counter += 1
        return taverngym.BatchEnv(
            n_games=self.n_games,
            seed=wave_seed,
            controlled=self.controlled,
            config=self.config,
            threads=self.threads,
        )
