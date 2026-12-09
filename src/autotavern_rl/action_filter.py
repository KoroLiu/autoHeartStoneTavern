"""Per-turn action mask filters that block zero-cost reversible no-op loops.

In TavernGym, three reversible action families cost 0 gold and do not advance the game:
  - Move(from, to): swapping two minions back and forth repeats the same state indefinitely.
  - Freeze: toggling Freeze on an already-frozen Tavern repeats indefinitely.
  - Play(targeted) -> Cancel: playing and cancelling a targeted Battlecry/HeroPower repeats indefinitely.

This module narrows the legal mask identically during training rollouts and deterministic/stochastic
evaluation so PPO trains on the exact action distribution used at inference time.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

# Verified against crates/taverngym/src/obs.rs (observe_view global float offsets)
F_TURN: int = 0
F_FROZEN: int = 15

# Verified against crates/taverngym/src/actions.rs (flat 245-action layout)
A_FREEZE: int = 2
A_CANCEL: int = 7
A_MOVE_START: int = 196
N_BOARD: int = 7


@lru_cache(maxsize=1)
def _shop_present_layout() -> tuple[int, tuple[int, ...]] | None:
    """Return `(obs_floats, shop_present_indices)` derived dynamically from `taverngym.layout()`.

    Each shop slot's first float is its presence indicator (`1.0` when occupied, `0.0` when empty),
    matching `ObsAdapter` (`_f_hand_end + k * ITEM_F`). Returns `None` if `taverngym.layout()` is
    unavailable or missing required keys.
    """
    try:
        import taverngym

        cfg = dict(taverngym.layout())
        obs_floats = int(cfg["OBS_FLOATS"])
        f_shop_start = (
            int(cfg["GLOBAL_F"])
            + int(cfg["N_QUESTS"]) * int(cfg["QUEST_F"])
            + int(cfg["PENDING_KINDS"])
            + int(cfg["N_BOARD"]) * int(cfg["MINION_F"])
            + int(cfg["N_HAND"]) * int(cfg["ITEM_F"])
        )
        n_shop = int(cfg["N_SHOP"])
        item_f = int(cfg["ITEM_F"])
        if n_shop <= 0 or item_f <= 0:
            return None
        indices = tuple(f_shop_start + k * item_f for k in range(n_shop))
        if indices[-1] >= obs_floats:
            return None
        return obs_floats, indices
    except Exception:
        return None


def _filter_mask_with_stats(
    features: np.ndarray,
    mask: np.ndarray,
    moves_this_turn: np.ndarray | int,
    move_cap: int = 6,
    no_refreeze: bool = True,
    cancels_this_turn: np.ndarray | int = 0,
    cancel_cap: int = 2,
    no_immediate_move_undo: bool = False,
    last_move_from: np.ndarray | int = -1,
    last_move_to: np.ndarray | int = -1,
) -> tuple[np.ndarray, dict[str, int]]:
    """Narrow `[B, 245]` boolean action mask to block reversible no-op loops, returning per-family hit counts.

    In TavernGym (`crates/taverngym/src/recruit.rs::move_minion`), `Move(from, to)` executes:
        `let m = b.remove(from); b.insert(to, m);`
    With zero intervening non-Move actions on the same turn:
      - `Move(to, from)` always restores the exact pre-Move board permutation.
      - When `|from - to| == 1` (adjacent swap), `Move(from, to)` is identical to `Move(to, from)`
        and also restores the exact pre-Move board permutation.
      - No other `Move(u, v)` restores the prior board permutation.
    """
    out = np.array(mask, dtype=bool, copy=True)
    if out.ndim == 1:
        out = out[None, :]
        feats = np.asarray(features, dtype=np.float32)[None, :]
        squeeze = True
    else:
        feats = np.asarray(features, dtype=np.float32)
        squeeze = False

    orig = np.asarray(mask, dtype=bool)
    orig_2d = orig[None, :] if squeeze else orig
    bsz = out.shape[0]

    freeze_mask = np.zeros(bsz, dtype=bool)
    cancel_mask = np.zeros(bsz, dtype=bool)
    move_cap_mask = np.zeros(bsz, dtype=bool)
    move_undo_mask = np.zeros(bsz, dtype=bool)

    if no_refreeze:
        frozen_rows = feats[:, F_FROZEN] > 0.5
        shop_layout = _shop_present_layout()
        if shop_layout is not None and feats.shape[1] == shop_layout[0]:
            empty_shop = ~(feats[:, shop_layout[1]] > 0.5).any(axis=1)
            block_freeze = frozen_rows | empty_shop
        else:
            block_freeze = frozen_rows
        freeze_mask = block_freeze & out[:, A_FREEZE]
        out[block_freeze, A_FREEZE] = False

    if move_cap > 0:
        moves_arr = np.broadcast_to(np.asarray(moves_this_turn, dtype=np.int64), (bsz,))
        capped = moves_arr >= int(move_cap)
        move_cap_mask = capped & out[:, A_MOVE_START:].any(axis=1)
        out[capped, A_MOVE_START:] = False

    if no_immediate_move_undo:
        lf = np.broadcast_to(np.asarray(last_move_from, dtype=np.int64), (bsz,))
        lt = np.broadcast_to(np.asarray(last_move_to, dtype=np.int64), (bsz,))
        valid_last = (lf >= 0) & (lf < N_BOARD) & (lt >= 0) & (lt < N_BOARD) & (lf != lt)
        if bool(valid_last.any()):
            rows_idx = np.flatnonzero(valid_last)
            for ri in rows_idx:
                f_i = int(lf[ri])
                t_i = int(lt[ri])
                hit = False
                inv_act = A_MOVE_START + t_i * N_BOARD + f_i
                if out[ri, inv_act]:
                    out[ri, inv_act] = False
                    hit = True
                if abs(f_i - t_i) == 1:
                    same_act = A_MOVE_START + f_i * N_BOARD + t_i
                    if out[ri, same_act]:
                        out[ri, same_act] = False
                        hit = True
                if hit:
                    move_undo_mask[ri] = True

    if cancel_cap > 0:
        cancels_arr = np.broadcast_to(np.asarray(cancels_this_turn, dtype=np.int64), (bsz,))
        c_capped = cancels_arr >= int(cancel_cap)
        cancel_mask = c_capped & out[:, A_CANCEL]
        out[c_capped, A_CANCEL] = False

    # Safety fallback: never turn a valid mask into an all-False row
    empty = ~out.any(axis=1) & orig_2d.any(axis=1)
    empty_fallback = int(empty.sum())
    if empty_fallback > 0:
        out[empty] = orig_2d[empty]
        # Rows restored to orig had no net removals
        freeze_mask[empty] = False
        cancel_mask[empty] = False
        move_cap_mask[empty] = False
        move_undo_mask[empty] = False

    stats = {
        "freeze": int(freeze_mask.sum()),
        "cancel": int(cancel_mask.sum()),
        "move_cap": int(move_cap_mask.sum()),
        "move_undo": int(move_undo_mask.sum()),
        "empty_fallback": empty_fallback,
    }
    return (out[0] if squeeze else out), stats


def filter_mask(
    features: np.ndarray,
    mask: np.ndarray,
    moves_this_turn: np.ndarray | int,
    move_cap: int = 6,
    no_refreeze: bool = True,
    cancels_this_turn: np.ndarray | int = 0,
    cancel_cap: int = 2,
    no_immediate_move_undo: bool = False,
    last_move_from: np.ndarray | int = -1,
    last_move_to: np.ndarray | int = -1,
) -> np.ndarray:
    """Narrow `[B, 245]` boolean action mask to block reversible no-op loops.

    Guarantees that any row with at least one legal action in `mask` keeps at least one
    legal action in the returned mask (falls back to the original row if filtering empties it).
    """
    out, _ = _filter_mask_with_stats(
        features=features,
        mask=mask,
        moves_this_turn=moves_this_turn,
        move_cap=move_cap,
        no_refreeze=no_refreeze,
        cancels_this_turn=cancels_this_turn,
        cancel_cap=cancel_cap,
        no_immediate_move_undo=no_immediate_move_undo,
        last_move_from=last_move_from,
        last_move_to=last_move_to,
    )
    return out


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
        no_immediate_move_undo: bool = False,
    ) -> None:
        self.n_slots = int(n_slots)
        self.move_cap = int(move_cap)
        self.no_refreeze = bool(no_refreeze)
        self.cancel_cap = int(cancel_cap)
        self.no_immediate_move_undo = bool(no_immediate_move_undo)
        self.turn = np.full(self.n_slots, -1.0, dtype=np.float32)
        self.moves = np.zeros(self.n_slots, dtype=np.int64)
        self.cancels = np.zeros(self.n_slots, dtype=np.int64)
        self.last_move_from = np.full(self.n_slots, -1, dtype=np.int64)
        self.last_move_to = np.full(self.n_slots, -1, dtype=np.int64)
        # Telemetry: number of (row, action-family) pairs where a cap/no-refreeze/no-undo rule removed
        # at least one otherwise-legal action from the mask (Stage 2A `filter_cap_hits`), plus per-family counts.
        self.cap_hits = 0
        self.freeze_hits = 0
        self.cancel_hits = 0
        self.move_cap_hits = 0
        self.move_undo_hits = 0
        self.empty_fallback_hits = 0

    @classmethod
    def from_model(
        cls,
        n_slots: int,
        model: torch.nn.Module,
        *,
        no_immediate_move_undo_override: bool | None = None,
    ) -> "ActionFilter":
        """Build an ActionFilter matching `model.cfg` (or disabled defaults if absent)."""
        raw_model = model.module if hasattr(model, "module") else model
        cfg = getattr(raw_model, "cfg", None)
        no_undo = (
            bool(no_immediate_move_undo_override)
            if no_immediate_move_undo_override is not None
            else (bool(getattr(cfg, "no_immediate_move_undo", False)) if cfg is not None else False)
        )
        return cls(
            n_slots=n_slots,
            move_cap=int(getattr(cfg, "move_cap", 0)) if cfg is not None else 0,
            no_refreeze=bool(getattr(cfg, "no_refreeze", False)) if cfg is not None else False,
            cancel_cap=int(getattr(cfg, "cancel_cap", 0)) if cfg is not None else 0,
            no_immediate_move_undo=no_undo,
        )

    @property
    def active(self) -> bool:
        return bool(self.move_cap > 0 or self.no_refreeze or self.cancel_cap > 0 or self.no_immediate_move_undo)

    def filter_stats(self) -> dict[str, int]:
        return {
            "total": int(self.cap_hits),
            "freeze": int(self.freeze_hits),
            "cancel": int(self.cancel_hits),
            "move_cap": int(self.move_cap_hits),
            "move_undo": int(self.move_undo_hits),
            "empty_fallback": int(self.empty_fallback_hits),
        }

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
            self.last_move_from[reset_slots] = -1
            self.last_move_to[reset_slots] = -1
            self.turn[reset_slots] = turns[new_turn]
        out, st = _filter_mask_with_stats(
            features=features,
            mask=mask,
            moves_this_turn=self.moves[idx],
            move_cap=self.move_cap,
            no_refreeze=self.no_refreeze,
            cancels_this_turn=self.cancels[idx],
            cancel_cap=self.cancel_cap,
            no_immediate_move_undo=self.no_immediate_move_undo,
            last_move_from=self.last_move_from[idx],
            last_move_to=self.last_move_to[idx],
        )
        self.cap_hits += _count_family_removals(np.asarray(mask, dtype=bool), out)
        self.freeze_hits += st["freeze"]
        self.cancel_hits += st["cancel"]
        self.move_cap_hits += st["move_cap"]
        self.move_undo_hits += st["move_undo"]
        self.empty_fallback_hits += st["empty_fallback"]
        return out

    def record(self, idx: np.ndarray, actions: np.ndarray) -> None:
        """Update per-slot Move/Cancel counters and immediate last-Move state after accepted actions."""
        if not self.active or len(idx) == 0:
            return
        a = np.asarray(actions, dtype=np.int64)
        is_move = a >= A_MOVE_START
        self.moves[idx] += is_move.astype(np.int64)
        self.cancels[idx] += (a == A_CANCEL).astype(np.int64)
        if self.no_immediate_move_undo:
            non_move_slots = idx[~is_move]
            if non_move_slots.size:
                self.last_move_from[non_move_slots] = -1
                self.last_move_to[non_move_slots] = -1
            if bool(is_move.any()):
                move_slots = idx[is_move]
                rel = a[is_move] - A_MOVE_START
                self.last_move_from[move_slots] = rel // N_BOARD
                self.last_move_to[move_slots] = rel % N_BOARD

    def reset_slots(self, slots: np.ndarray | list[int] | tuple[int, ...]) -> None:
        """Reset per-turn counters and turn tracker for slots starting a fresh episode."""
        idx = np.asarray(slots, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return
        self.turn[idx] = -1.0
        self.moves[idx] = 0
        self.cancels[idx] = 0
        self.last_move_from[idx] = -1
        self.last_move_to[idx] = -1
