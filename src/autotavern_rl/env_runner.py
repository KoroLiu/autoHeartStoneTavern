"""BatchEnv wrapper with deterministic wave seeding, turn action caps, 37.2 presets, and multi-seat hook."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import taverngym

# Realistic Hearthstone Battlegrounds per-turn action budget (capped at 60 like built-in bots).
# Prevents zero-cost Move/Freeze infinite-action reward hacking when RulesConfig.turn_action_caps is empty.
DEFAULT_TURN_ACTION_CAPS: tuple[int, ...] = (15, 20, 25, 30, 35, 45, 50, 55, 60)
DEFAULT_PATCH_37_2_PRESET: str = "37.2"


def build_env_config(
    turn_action_caps: Sequence[int] | None = DEFAULT_TURN_ACTION_CAPS,
    extra: Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
) -> dict[str, Any] | None:
    """Build a TavernGym RulesConfig override dict with safe turn_action_caps and optional patch preset."""
    cfg: dict[str, Any] = dict(extra) if extra is not None else {}
    if preset is not None and "preset" not in cfg:
        cfg["preset"] = str(preset)
    if turn_action_caps is not None and "turn_action_caps" not in cfg:
        caps = [int(c) for c in turn_action_caps]
        if caps:
            cfg["turn_action_caps"] = caps
    return cfg or None


def _probe_preset_37_2() -> bool:
    """Probe at runtime whether the installed `taverngym` accepts `config={"preset": "37.2"}`."""
    try:
        taverngym.BatchEnv(
            n_games=1,
            seed=0,
            controlled=(0,),
            config={"preset": DEFAULT_PATCH_37_2_PRESET},
            threads=1,
        )
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def taverngym_capabilities() -> dict[str, Any]:
    """Inspect runtime capabilities of the loaded `taverngym` extension.

    Note: `PrentendYan/taverngym-37.2` keeps legacy `game_version()` / `server_rules_version()`
    strings unchanged, so capability detection relies on runtime feature probes + `source_hash`.
    """
    init_params = inspect.signature(taverngym.BatchEnv.__init__).parameters
    build_info = taverngym.build_info() if hasattr(taverngym, "build_info") else {}
    return {
        "n_actions": int(taverngym.N_ACTIONS),
        "obs_floats": int(taverngym.OBS_FLOATS),
        "obs_cards": int(taverngym.OBS_CARDS),
        "n_cards": int(taverngym.N_CARDS),
        "game_version": str(taverngym.game_version()) if hasattr(taverngym, "game_version") else "unknown",
        "server_rules_version": (
            str(taverngym.server_rules_version()) if hasattr(taverngym, "server_rules_version") else "unknown"
        ),
        "source_hash": build_info.get("source_hash") if isinstance(build_info, dict) else None,
        "has_observe_into": bool(hasattr(taverngym.BatchEnv, "observe_into")),
        "has_library_spec": bool("library" in init_params and hasattr(taverngym.BatchEnv, "lib_errors")),
        "supports_preset_37_2": _probe_preset_37_2(),
    }


def taverngym_supports_37_2() -> bool:
    """Return True iff the installed `taverngym` supports Patch 37.2 preset rules."""
    return bool(taverngym_capabilities()["supports_preset_37_2"])


def assert_env_preset_supported(preset: str | None) -> str | None:
    """Validate an optional `env_preset` string and verify engine capability at startup."""
    if preset is None:
        return None
    p = str(preset).strip()
    if not p:
        return None
    if p == DEFAULT_PATCH_37_2_PRESET and not taverngym_supports_37_2():
        caps = taverngym_capabilities()
        raise RuntimeError(
            f"Requested env_preset={p!r}, but the loaded taverngym build "
            f"(n_cards={caps['n_cards']}, source_hash={caps['source_hash']}) does not support preset '37.2'. "
            "Switch to the 37.2 conda environment (`autoHeartStoneTavern372`)."
        )
    return p


class EnvRunner:
    """Manages fresh synchronous TavernGym `BatchEnv` waves with deterministic per-wave seeding."""

    def __init__(
        self,
        n_games: int,
        seed: int = 0,
        threads: int = 4,
        controlled: Sequence[int] = (0,),
        config: Mapping[str, Any] | None = None,
        turn_action_caps: Sequence[int] | None = DEFAULT_TURN_ACTION_CAPS,
        *,
        preset: str | None = None,
        library: Mapping[str, Any] | None = None,
    ) -> None:
        if n_games <= 0:
            raise ValueError(f"n_games must be positive, got {n_games}")
        self.n_games = int(n_games)
        self.base_seed = int(seed)
        self.threads = int(threads)
        self.controlled = tuple(int(c) for c in controlled)
        self.config = build_env_config(turn_action_caps=turn_action_caps, extra=config, preset=preset)
        self.library = dict(library) if library is not None else None
        self._wave_counter = 0

    def state_dict(self) -> dict[str, int]:
        return {"wave_counter": self._wave_counter}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._wave_counter = int(state["wave_counter"])

    def make_wave_env(
        self,
        controlled: Sequence[int] | None = None,
        *,
        library: Mapping[str, Any] | None = None,
    ) -> taverngym.BatchEnv:
        """Create a fresh BatchEnv wave so zero unfinished episodes carry across policy versions."""
        wave_seed = self.base_seed + self._wave_counter * 1_000_003
        self._wave_counter += 1
        seats = self.controlled if controlled is None else tuple(int(c) for c in controlled)
        lib = self.library if library is None else dict(library)
        kwargs: dict[str, Any] = {
            "n_games": self.n_games,
            "seed": wave_seed,
            "controlled": seats,
            "config": self.config,
            "threads": self.threads,
        }
        if lib is not None:
            kwargs["library"] = lib
        return taverngym.BatchEnv(**kwargs)
