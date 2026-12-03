"""Offline card static-feature and rule-text embedding table builders for TavernGym."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import taverngym

_KINDS = (
    "dark_gift",
    "hero",
    "hero_power",
    "minion",
    "quest",
    "quest_reward",
    "spell",
    "tavern_spell",
    "trinket_greater",
    "trinket_lesser",
    "other",
)
_RACES = (
    "aberration",
    "all",
    "beast",
    "demon",
    "dragon",
    "elemental",
    "mechanical",
    "murloc",
    "naga",
    "pirate",
    "quilboar",
    "undead",
)


def build_static_card_meta() -> np.ndarray:
    """Build deterministic float32[N_CARDS, D_static] static metadata table (row 0 = empty)."""
    catalog = json.loads(taverngym.catalog_json())
    n_cards = int(taverngym.N_CARDS)
    kind_to_idx = {k: i for i, k in enumerate(_KINDS)}
    race_to_idx = {r: i for i, r in enumerate(_RACES)}
    # 7 numeric/flag scalars + len(_KINDS) + len(_RACES)
    dim = 7 + len(_KINDS) + len(_RACES)
    table = np.zeros((n_cards, dim), dtype=np.float32)

    for entry in catalog:
        cid = int(entry["cid"])
        idx = cid + 1
        if not (1 <= idx < n_cards):
            continue
        row = table[idx]
        row[0] = 1.0  # present
        row[1] = float(entry.get("tier") or 0) / 6.0
        row[2] = float(entry.get("cost") or 0) / 10.0
        row[3] = float(entry.get("atk") or 0) / 10.0
        row[4] = float(entry.get("hp") or 0) / 10.0
        row[5] = 1.0 if entry.get("in_pool") else 0.0
        row[6] = 1.0 if entry.get("normal_id") and entry.get("normal_id") != entry.get("id") else 0.0

        kind = str(entry.get("kind") or "other").lower()
        k_idx = kind_to_idx.get(kind, kind_to_idx["other"])
        row[7 + k_idx] = 1.0

        base_race = 7 + len(_KINDS)
        for r in entry.get("races") or ():
            r_idx = race_to_idx.get(str(r).lower())
            if r_idx is not None:
                row[base_race + r_idx] = 1.0

    return table


def load_or_build_card_tables(
    cache_path: Path | str | None,
    use_text_emb: bool = False,
    model_name: str = "BAAI/bge-small-en-v1.5",
    text_emb_dim: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (static_meta[N_CARDS, D_static], text_emb[N_CARDS, text_emb_dim]), row 0 all-zeros."""
    static_meta = build_static_card_meta()
    n_cards = int(taverngym.N_CARDS)

    if not use_text_emb:
        return static_meta, np.zeros((n_cards, text_emb_dim), dtype=np.float32)

    path = Path(cache_path) if cache_path is not None else None
    if path is not None and path.exists():
        loaded = np.load(path)
        if loaded.shape[0] == n_cards and loaded.dtype == np.float32:
            loaded = loaded.copy()
            loaded[0] = 0.0
            return static_meta, loaded

    # Encode card rule texts offline via sentence-transformers (graceful zero-matrix fallback)
    try:
        from sentence_transformers import SentenceTransformer

        catalog = json.loads(taverngym.catalog_json())
        texts = [""] * n_cards
        for entry in catalog:
            idx = int(entry["cid"]) + 1
            if 1 <= idx < n_cards:
                name = entry.get("name") or ""
                kind = entry.get("kind") or ""
                text = entry.get("text") or ""
                texts[idx] = f"{name} ({kind}): {text}".strip()

        encoder = SentenceTransformer(model_name)
        encoded = encoder.encode(texts[1:], batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
        emb = np.zeros((n_cards, encoded.shape[1]), dtype=np.float32)
        emb[1:] = encoded.astype(np.float32)

        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
            try:
                np.save(tmp, emb)
                os.replace(tmp, path)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        return static_meta, emb
    except Exception as exc:
        warnings.warn(
            f"Falling back to zero card text embeddings (use_text_emb=True failed: {exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return static_meta, np.zeros((n_cards, text_emb_dim), dtype=np.float32)
