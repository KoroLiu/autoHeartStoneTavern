"""Per-turn action mask filters that block zero-cost reversible no-op loops.

In TavernGym, three reversible action families cost 0 gold and do not advance the game:
  - Move(from, to): swapping two minions back and forth repeats the same state indefinitely.
  - Freeze: toggling Freeze on an already-frozen Tavern repeats indefinitely.
  - Play(targeted) -> Cancel: playing and cancelling a targeted Battlecry/HeroPower repeats indefinitely.

This module narrows the legal mask identically during training rollouts and deterministic/stochastic
evaluation so PPO trains on the exact action distribution used at inference time.
"""

from __future__ import annotations

import numpy as np
import torch

# Verified against crates/taverngym/src/obs.rs (observe_view global float offsets)
F_TURN: int = 0
F_FROZEN: int = 15

# Verified against crates/taverngym/src/actions.rs (flat 245-action layout)
A_FREEZE: int = 2
A_CANCEL: int = 7
A_MOVE_START: int = 196


def filter_mask(
    features: np.ndarray,
    mask: np.ndarray,
    moves_this_turn: np.ndarray | int,
    move_cap: int = 6,
    no_refreeze: bool = True,
    cancels_this_turn: np.ndarray | int = 0,
    cancel_cap: int = 2,
) -> np.ndarray:
    """Narrow `[B, 245]` boolean action mask to block reversible no-op loops.

    Guarantees that any row with at least one legal action in `mask` keeps at least one
    legal action in the returned mask (falls back to the original row if filtering empties it).
    """
    out = np.array(mask, dtype=bool, copy=True)
    if out.ndim == 1:
        out = out[None, :]
        feats = np.asarray(features, dtype=np.float32)[None, :]
        squeeze = True
    else:
        feats = np.asarray(features, dtype=np.float32)
        squeeze = False

    bsz = out.shape[0]
    if no_refreeze:
        frozen_rows = feats[:, F_FROZEN] > 0.5
        out[frozen_rows, A_FREEZE] = False

    if move_cap > 0:
        moves_arr = np.broadcast_to(np.asarray(moves_this_turn, dtype=np.int64), (bsz,))
        out[moves_arr >= int(move_cap), A_MOVE_START:] = False

    if cancel_cap > 0:
        cancels_arr = np.broadcast_to(np.asarray(cancels_this_turn, dtype=np.int64), (bsz,))
        out[cancels_arr >= int(cancel_cap), A_CANCEL] = False

    # Safety fallback: never turn a valid mask into an all-False row
    orig = mask[None, :] if squeeze else mask
    empty = ~out.any(axis=1)
    if bool(empty.any()):
        out[empty] = orig[empty]

    return out[0] if squeeze else out


def _count_family_removals(orig: np.ndarray, out: np.ndarray) -> int:
    """Count (row, family) pairs where filtering removed a legal Freeze, Cancel, or Move action."""
    if orig.ndim == 1:
        orig = orig[None, :]
        out = out[None, :]
    removed = orig & ~out
    hits = int(removed[:, A_FREEZE].sum()) + int(removed[:, A_CANCEL].sum())
    hits += int(removed[:, A_MOVE_START:].any(axis=1).sum())
    return hits


class ActionFilter:
    """Per-slot turn tracker for reversible action caps in batched rollouts/evaluation."""

    def __init__(
        self,
        n_slots: int,
        move_cap: int = 6,
        no_refreeze: bool = True,
        cancel_cap: int = 2,
    ) -> None:
        self.n_slots = int(n_slots)
        self.move_cap = int(move_cap)
        self.no_refreeze = bool(no_refreeze)
        self.cancel_cap = int(cancel_cap)
        self.turn = np.full(self.n_slots, -1.0, dtype=np.float32)
        self.moves = np.zeros(self.n_slots, dtype=np.int64)
        self.cancels = np.zeros(self.n_slots, dtype=np.int64)
        # Telemetry: number of (row, action-family) pairs where a cap/no-refreeze rule removed
        # at least one otherwise-legal action from the mask (Stage 2A `filter_cap_hits`).
        self.cap_hits = 0

    @classmethod
    def from_model(cls, n_slots: int, model: torch.nn.Module) -> "ActionFilter":
        """Build an ActionFilter matching `model.cfg` (or disabled defaults if absent)."""
        raw_model = model.module if hasattr(model, "module") else model
        cfg = getattr(raw_model, "cfg", None)
        return cls(
            n_slots=n_slots,
            move_cap=int(getattr(cfg, "move_cap", 0)) if cfg is not None else 0,
            no_refreeze=bool(getattr(cfg, "no_refreeze", False)) if cfg is not None else False,
            cancel_cap=int(getattr(cfg, "cancel_cap", 0)) if cfg is not None else 0,
        )

    @property
    def active(self) -> bool:
        return bool(self.move_cap > 0 or self.no_refreeze or self.cancel_cap > 0)

    def apply(self, features: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Apply filter to rows corresponding to slot indices `idx`."""
        if not self.active or len(idx) == 0:
            return mask
        turns = np.asarray(features[:, F_TURN], dtype=np.float32)
        new_turn = turns != self.turn[idx]
        if bool(new_turn.any()):
            reset_slots = idx[new_turn]
            self.moves[reset_slots] = 0
            self.cancels[reset_slots] = 0
            self.turn[reset_slots] = turns[new_turn]
        out = filter_mask(
            features=features,
            mask=mask,
            moves_this_turn=self.moves[idx],
            move_cap=self.move_cap,
            no_refreeze=self.no_refreeze,
            cancels_this_turn=self.cancels[idx],
            cancel_cap=self.cancel_cap,
        )
        self.cap_hits += _count_family_removals(np.asarray(mask, dtype=bool), out)
        return out

    def record(self, idx: np.ndarray, actions: np.ndarray) -> None:
        """Update per-slot Move and Cancel counters after actions are chosen."""
        if not self.active or len(idx) == 0:
            return
        a = np.asarray(actions, dtype=np.int64)
        self.moves[idx] += (a >= A_MOVE_START).astype(np.int64)
        self.cancels[idx] += (a == A_CANCEL).astype(np.int64)
