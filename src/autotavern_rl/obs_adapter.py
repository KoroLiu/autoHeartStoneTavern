"""Dynamic observation slicer converting TavernGym flat vectors into 1 Global + 56 Entity tensors."""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import torch


class ObsAdapter:
    """Slices flat TavernGym observations dynamically from `taverngym.layout()`.

    Token layout (56 entity tokens + 1 global token = 57 tokens):
      - Entity 0..6:   own board (type 0, slots 0..6)
      - Entity 7..16:  hand (type 1, slots 0..9)
      - Entity 17..24: shop (type 2, slots 0..7)
      - Entity 25..40: pending choices (type 3, slots 0..15)
      - Entity 41..47: opponents (type 4, slots 0..6) + opp_board_floats/cards [B, 7, 7, ...]
      - Entity 48..55: owned trinkets (type 5, slots 0..7)
    """

    N_TRINKETS = 8
    N_ENTITIES = 56

    def __init__(self, layout: Mapping[str, int] | Iterable[tuple[str, int]]) -> None:
        cfg = dict(layout)
        self.minion_f = cfg["MINION_F"]
        self.item_f = cfg["ITEM_F"]
        self.global_f = cfg["GLOBAL_F"]
        self.n_quests = cfg["N_QUESTS"]
        self.quest_f = cfg["QUEST_F"]
        self.n_secrets = cfg["N_SECRETS"]
        self.opp_f = cfg["OPP_F"]
        self.n_opp = cfg["N_OPP"]
        self.pending_kinds = cfg["PENDING_KINDS"]
        self.n_shop = cfg["N_SHOP"]
        self.n_board = cfg["N_BOARD"]
        self.n_hand = cfg["N_HAND"]
        self.n_choice = cfg["N_CHOICE"]
        self.n_powers = cfg["N_POWERS"]
        self.obs_floats = cfg["OBS_FLOATS"]
        self.obs_cards = cfg["OBS_CARDS"]

        # Float block offsets matching crates/taverngym/src/obs.rs
        self._f_global_end = self.global_f + self.n_quests * self.quest_f + self.pending_kinds
        self._f_board_end = self._f_global_end + self.n_board * self.minion_f
        self._f_hand_end = self._f_board_end + self.n_hand * self.item_f
        self._f_shop_end = self._f_hand_end + self.n_shop * self.item_f
        self._f_choice_end = self._f_shop_end + self.n_choice * self.item_f
        self._f_opp_end = self._f_choice_end + self.n_opp * self.opp_f
        self._f_opp_board_end = self._f_opp_end + self.n_opp * self.n_board * self.minion_f

        if self._f_opp_board_end != self.obs_floats:
            raise ValueError(
                f"Float layout mismatch: computed {self._f_opp_board_end} != OBS_FLOATS {self.obs_floats}"
            )

        # Card block offsets matching crates/taverngym/src/obs.rs:
        # hero(1) + powers(N_POWERS) + deity(1) + pending_source(1) + 3*N_QUESTS + N_SECRETS
        self._c_global_end = 1 + self.n_powers + 2 + 3 * self.n_quests + self.n_secrets
        self._c_board_end = self._c_global_end + self.n_board
        self._c_hand_end = self._c_board_end + self.n_hand
        self._c_shop_end = self._c_hand_end + self.n_shop
        self._c_choice_end = self._c_shop_end + self.n_choice
        self._c_trinkets_end = self._c_choice_end + self.N_TRINKETS
        self._c_opp_end = self._c_trinkets_end + self.n_opp
        self._c_opp_board_end = self._c_opp_end + self.n_opp * self.n_board

        if self._c_opp_board_end != self.obs_cards:
            raise ValueError(
                f"Card layout mismatch: computed {self._c_opp_board_end} != OBS_CARDS {self.obs_cards}"
            )

        n_entities = (
            self.n_board
            + self.n_hand
            + self.n_shop
            + self.n_choice
            + self.n_opp
            + self.N_TRINKETS
        )
        if n_entities != self.N_ENTITIES:
            raise ValueError(f"Expected 56 entity tokens, got {n_entities}")

        self.entity_float_dim = max(self.minion_f, self.item_f, self.opp_f)

        # Static entity type/slot metadata arrays [56]
        types: list[int] = []
        slots: list[int] = []
        for t_id, count in (
            (0, self.n_board),
            (1, self.n_hand),
            (2, self.n_shop),
            (3, self.n_choice),
            (4, self.n_opp),
            (5, self.N_TRINKETS),
        ):
            types.extend([t_id] * count)
            slots.extend(range(count))
        self._entity_type_ids_np = np.asarray(types, dtype=np.int64)
        self._entity_slot_ids_np = np.asarray(slots, dtype=np.int64)

        self.dims = {
            "global_floats": self._f_global_end,
            "global_cards": self._c_global_end,
            "entity_floats": self.entity_float_dim,
            "minion_f": self.minion_f,
            "n_entities": self.N_ENTITIES,
            "n_board": self.n_board,
            "n_hand": self.n_hand,
            "n_shop": self.n_shop,
            "n_choice": self.n_choice,
            "n_opp": self.n_opp,
            "n_trinkets": self.N_TRINKETS,
        }

    def encode_batch(
        self,
        features: np.ndarray,
        cards: np.ndarray,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Slice `[B, OBS_FLOATS]` and `[B, OBS_CARDS]` into fixed-shape model input tensors."""
        f = np.asarray(features, dtype=np.float32)
        c = np.asarray(cards, dtype=np.int64)
        if f.ndim == 1:
            f = f[None, :]
            c = c[None, :]
        bsz = f.shape[0]
        if f.shape[1] != self.obs_floats or c.shape[1] != self.obs_cards:
            raise ValueError(
                f"Unexpected obs shape features={f.shape}, cards={c.shape}; "
                f"expected (*, {self.obs_floats}) and (*, {self.obs_cards})"
            )

        global_floats = f[:, : self._f_global_end]
        board_f = f[:, self._f_global_end : self._f_board_end].reshape(bsz, self.n_board, self.minion_f)
        hand_f = f[:, self._f_board_end : self._f_hand_end].reshape(bsz, self.n_hand, self.item_f)
        shop_f = f[:, self._f_hand_end : self._f_shop_end].reshape(bsz, self.n_shop, self.item_f)
        choice_f = f[:, self._f_shop_end : self._f_choice_end].reshape(bsz, self.n_choice, self.item_f)
        opp_f = f[:, self._f_choice_end : self._f_opp_end].reshape(bsz, self.n_opp, self.opp_f)
        opp_board_f = f[:, self._f_opp_end : self._f_opp_board_end].reshape(
            bsz, self.n_opp, self.n_board, self.minion_f
        )

        entity_floats = np.zeros((bsz, self.N_ENTITIES, self.entity_float_dim), dtype=np.float32)
        p = 0
        entity_floats[:, p : p + self.n_board, : self.minion_f] = board_f
        p += self.n_board
        entity_floats[:, p : p + self.n_hand, : self.item_f] = hand_f
        p += self.n_hand
        entity_floats[:, p : p + self.n_shop, : self.item_f] = shop_f
        p += self.n_shop
        entity_floats[:, p : p + self.n_choice, : self.item_f] = choice_f
        p += self.n_choice
        entity_floats[:, p : p + self.n_opp, : self.opp_f] = opp_f
        # Trinket entities carry card identity + presence flag in float[0]
        trinket_cards = c[:, self._c_choice_end : self._c_trinkets_end]
        p += self.n_opp
        entity_floats[:, p : p + self.N_TRINKETS, 0] = (trinket_cards > 0).astype(np.float32)

        global_cards = c[:, : self._c_global_end]
        board_c = c[:, self._c_global_end : self._c_board_end]
        hand_c = c[:, self._c_board_end : self._c_hand_end]
        shop_c = c[:, self._c_hand_end : self._c_shop_end]
        choice_c = c[:, self._c_shop_end : self._c_choice_end]
        opp_c = c[:, self._c_trinkets_end : self._c_opp_end]
        opp_board_c = c[:, self._c_opp_end : self._c_opp_board_end].reshape(bsz, self.n_opp, self.n_board)

        entity_cards = np.concatenate(
            [board_c, hand_c, shop_c, choice_c, opp_c, trinket_cards], axis=1
        )
        entity_type_ids = np.broadcast_to(self._entity_type_ids_np, (bsz, self.N_ENTITIES)).copy()
        entity_slot_ids = np.broadcast_to(self._entity_slot_ids_np, (bsz, self.N_ENTITIES)).copy()

        out = {
            "global_floats": torch.from_numpy(np.ascontiguousarray(global_floats)),
            "global_cards": torch.from_numpy(np.ascontiguousarray(global_cards)),
            "entity_floats": torch.from_numpy(entity_floats),
            "entity_cards": torch.from_numpy(np.ascontiguousarray(entity_cards)),
            "entity_type_ids": torch.from_numpy(entity_type_ids),
            "entity_slot_ids": torch.from_numpy(entity_slot_ids),
            "opp_board_floats": torch.from_numpy(np.ascontiguousarray(opp_board_f)),
            "opp_board_cards": torch.from_numpy(np.ascontiguousarray(opp_board_c)),
        }
        if device is not None:
            out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
        return out
