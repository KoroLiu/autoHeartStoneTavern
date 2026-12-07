"""Offline card static-feature and rule-text embedding table builders for TavernGym."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import taverngym

DEFAULT_TEXT_EMB_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_MIN_NONZERO_COVERAGE = 0.90
TEXT_FORMAT_VERSION = "v2_rich_rule_text"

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


def _norm_ws(text: str) -> str:
    return " ".join(str(text).split())


def format_card_rule_text(entry: Mapping[str, Any]) -> str:
    """Format a catalog card entry into a rich, deterministic English rule description.

    Includes name, golden marker, card kind, tavern tier, races, base stats/cost, and full
    printed rule text (including Patch 37.2 keywords/mechanics such as `Resilient` and `Mission`).
    """
    name = _norm_ws(entry.get("name") or entry.get("id") or "Unknown")
    is_golden = bool(entry.get("normal_id") and entry.get("normal_id") != entry.get("id"))
    title = f"{name} (Golden)" if is_golden else name

    parts: list[str] = [title]
    kind = _norm_ws(entry.get("kind") or "other").lower()
    parts.append(kind)

    tier = entry.get("tier")
    if tier is not None and int(tier) > 0:
        parts.append(f"Tier {int(tier)}")

    races = [_norm_ws(r).title() for r in (entry.get("races") or ()) if _norm_ws(r)]
    if races:
        parts.append("/".join(races))

    if kind == "minion":
        atk = entry.get("atk")
        hp = entry.get("hp")
        if atk is not None and hp is not None:
            parts.append(f"{int(atk)}/{int(hp)}")
    else:
        cost = entry.get("cost")
        if cost is not None and int(cost) > 0:
            parts.append(f"Cost {int(cost)}")

    rule_text = _norm_ws(entry.get("text") or "")
    if rule_text:
        parts.append(rule_text)

    return " | ".join(parts)


def build_card_rule_texts(catalog: list[dict[str, Any]] | None = None) -> list[str]:
    """Return length-`N_CARDS` list of formatted card descriptions (index 0 = empty string)."""
    cat = catalog if catalog is not None else json.loads(taverngym.catalog_json())
    n_cards = int(taverngym.N_CARDS)
    texts = [""] * n_cards
    for entry in cat:
        idx = int(entry["cid"]) + 1
        if 1 <= idx < n_cards:
            texts[idx] = format_card_rule_text(entry)
    return texts


def canonical_text_emb_sha256(emb: np.ndarray) -> str:
    """Deterministic SHA-256 over canonical little-endian float32 contiguous array bytes."""
    arr = np.ascontiguousarray(emb, dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def current_catalog_sha256() -> str:
    """SHA-256 over the active `taverngym.catalog_json()` string."""
    return hashlib.sha256(str(taverngym.catalog_json()).encode("utf-8")).hexdigest()


def validate_text_emb_table(
    emb: np.ndarray,
    *,
    n_cards: int,
    text_emb_dim: int,
    min_nonzero_coverage: float = DEFAULT_MIN_NONZERO_COVERAGE,
    require_nonzero: bool = False,
    expected_sha256: str | None = None,
    source_desc: str = "card_text_emb",
) -> dict[str, Any]:
    """Validate shape, dtype, finiteness, padding row, non-zero coverage, and optional SHA-256."""
    if not isinstance(emb, np.ndarray) or emb.ndim != 2:
        raise ValueError(
            f"{source_desc}: expected 2D numpy array, got {type(emb).__name__} ndim={getattr(emb, 'ndim', None)}"
        )
    if emb.shape != (int(n_cards), int(text_emb_dim)):
        raise ValueError(
            f"{source_desc}: shape mismatch {emb.shape} != expected ({int(n_cards)}, {int(text_emb_dim)})"
        )
    if emb.dtype != np.float32:
        raise ValueError(f"{source_desc}: dtype mismatch {emb.dtype} != float32")
    if not bool(np.isfinite(emb).all()):
        raise ValueError(f"{source_desc}: contains NaN or Inf values")
    if n_cards > 0 and not bool(np.all(emb[0] == 0.0)):
        raise ValueError(f"{source_desc}: row 0 (empty-slot padding) must be all zeros")

    total_cards = max(int(n_cards) - 1, 0)
    card_rows = emb[1:] if n_cards > 1 else emb[:0]
    row_norms = np.linalg.norm(card_rows, axis=1) if total_cards > 0 else np.zeros((0,), dtype=np.float32)
    nonzero_rows = int(np.count_nonzero(row_norms > 0.0))
    coverage = float(nonzero_rows / total_cards) if total_cards > 0 else 0.0
    if not (0.0 <= float(min_nonzero_coverage) <= 1.0):
        raise ValueError(f"min_nonzero_coverage must be in [0, 1], got {min_nonzero_coverage}")
    if require_nonzero and total_cards > 0 and nonzero_rows == 0:
        raise ValueError(
            f"{source_desc}: table has 0/{total_cards} non-zero card rows (coverage 0.0000); "
            f"refusing all-zero embeddings in strict mode"
        )
    if coverage < float(min_nonzero_coverage):
        raise ValueError(
            f"{source_desc}: non-zero card coverage {coverage:.4f} ({nonzero_rows}/{total_cards}) "
            f"< required {float(min_nonzero_coverage):.4f}; refusing silent zero-embedding fallback"
        )

    digest = canonical_text_emb_sha256(emb)
    if expected_sha256 is not None:
        want = str(expected_sha256).strip().lower()
        if want and digest != want:
            raise ValueError(f"{source_desc}: SHA-256 mismatch {digest} != expected {want}")

    mean_norm = float(row_norms[row_norms > 0.0].mean()) if nonzero_rows > 0 else 0.0
    return {
        "rows": int(n_cards),
        "total_cards": total_cards,
        "dim": int(text_emb_dim),
        "nonzero_rows": nonzero_rows,
        "coverage": coverage,
        "mean_l2_norm": mean_norm,
        "sha256": digest,
    }


def _validate_sibling_manifest(path: Path, actual_sha256: str, *, expected_sha256: str | None = None) -> None:
    """In strict mode, require either a complete matching `.manifest.json` or an explicit `expected_sha256`."""
    m_path = path.with_suffix(".manifest.json")
    if not m_path.exists():
        if expected_sha256 is not None and str(expected_sha256).strip():
            return
        raise ValueError(
            f"Missing provenance manifest '{m_path}' for '{path}' in strict mode "
            f"(provide a valid sibling .manifest.json from build_card_text_emb.py or set expected_sha256)"
        )
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Unreadable text-emb manifest '{m_path}': {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Text-emb manifest '{m_path}' must be a JSON object")

    m_sha = str(manifest.get("sha256") or "").strip().lower()
    if not m_sha:
        raise ValueError(f"Manifest '{m_path}' is missing required field 'sha256'")
    if m_sha != actual_sha256:
        raise ValueError(f"Manifest sha256 mismatch for '{path}': manifest={m_sha} != actual={actual_sha256}")

    m_cat = str(manifest.get("sim_catalog_sha256") or "").strip().lower()
    if not m_cat:
        raise ValueError(f"Manifest '{m_path}' is missing required field 'sim_catalog_sha256'")
    cur_cat = current_catalog_sha256()
    if m_cat != cur_cat:
        raise ValueError(
            f"Catalog mismatch for '{path}': built for sim_catalog_sha256={m_cat}, "
            f"active simulator catalog is {cur_cat}"
        )

    m_fmt = str(manifest.get("text_format_version") or "").strip()
    if not m_fmt:
        raise ValueError(f"Manifest '{m_path}' is missing required field 'text_format_version'")
    if m_fmt != TEXT_FORMAT_VERSION:
        raise ValueError(
            f"Text format version mismatch for '{path}': manifest={m_fmt!r} != expected {TEXT_FORMAT_VERSION!r}"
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


def _atomic_save_npy(path: Path, arr: np.ndarray) -> str:
    """Atomically write `.npy` and return SHA-256 of the exact saved file bytes (from tmp before replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    try:
        np.save(tmp, arr)
        file_sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp, path)
        return file_sha
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _encode_card_rule_texts(
    texts: list[str],
    *,
    model_name: str = DEFAULT_TEXT_EMB_MODEL,
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """Encode only non-empty card rows (1..N-1), leaving missing/empty rows strictly zero."""
    from sentence_transformers import SentenceTransformer

    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    encoder = SentenceTransformer(model_name, **kwargs)

    nonempty_idx = [i for i in range(1, len(texts)) if texts[i].strip()]
    if not nonempty_idx:
        dim = int(encoder.get_sentence_embedding_dimension() or 384)
        return np.zeros((len(texts), dim), dtype=np.float32)

    nonempty_texts = [texts[i] for i in nonempty_idx]
    encoded = encoder.encode(
        nonempty_texts,
        batch_size=int(batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    emb = np.zeros((len(texts), int(encoded.shape[1])), dtype=np.float32)
    emb[nonempty_idx] = np.asarray(encoded, dtype=np.float32)
    return emb


def build_and_save_card_text_emb(
    out_path: Path | str,
    *,
    model_name: str = DEFAULT_TEXT_EMB_MODEL,
    text_emb_dim: int = 384,
    batch_size: int = 256,
    device: str | None = None,
    min_nonzero_coverage: float = DEFAULT_MIN_NONZERO_COVERAGE,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Encode all catalog cards offline, validate coverage/finiteness, and save `.npy` + manifest."""
    target = Path(out_path)
    raw_catalog = taverngym.catalog_json()
    catalog = json.loads(raw_catalog)
    n_cards = int(taverngym.N_CARDS)
    texts = build_card_rule_texts(catalog)
    emb = _encode_card_rule_texts(texts, model_name=model_name, batch_size=batch_size, device=device)
    report = validate_text_emb_table(
        emb,
        n_cards=n_cards,
        text_emb_dim=text_emb_dim,
        min_nonzero_coverage=min_nonzero_coverage,
        require_nonzero=True,
        source_desc=target.name,
    )
    file_sha256 = _atomic_save_npy(target, emb)

    build_info = taverngym.build_info() if hasattr(taverngym, "build_info") else {}
    manifest: dict[str, Any] = {
        "model_name": str(model_name),
        "text_format_version": TEXT_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "game_version": str(taverngym.game_version()) if hasattr(taverngym, "game_version") else "unknown",
        "sim_source_hash": build_info.get("source_hash") if isinstance(build_info, dict) else None,
        "sim_catalog_sha256": hashlib.sha256(str(raw_catalog).encode("utf-8")).hexdigest(),
        "file_name": target.name,
        "file_bytes": int(target.stat().st_size),
        "file_sha256": file_sha256,
        **report,
    }
    if write_manifest:
        m_path = target.with_suffix(".manifest.json")
        tmp_m = m_path.with_name(f".{m_path.name}.{os.getpid()}.tmp")
        try:
            tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp_m, m_path)
        except BaseException:
            tmp_m.unlink(missing_ok=True)
            raise
    return manifest


def load_or_build_card_tables(
    cache_path: Path | str | None,
    use_text_emb: bool = False,
    model_name: str = DEFAULT_TEXT_EMB_MODEL,
    text_emb_dim: int = 384,
    *,
    strict: bool = False,
    min_nonzero_coverage: float = DEFAULT_MIN_NONZERO_COVERAGE,
    expected_sha256: str | None = None,
    allow_build: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (static_meta[N_CARDS, D_static], text_emb[N_CARDS, text_emb_dim]), row 0 all-zeros.

    When `use_text_emb=True` and `strict=True`, any missing/corrupted/low-coverage embedding table,
    catalog/manifest mismatch, or failed encode raises immediately instead of silently falling back.
    """
    static_meta = build_static_card_meta()
    n_cards = int(taverngym.N_CARDS)

    if not use_text_emb:
        return static_meta, np.zeros((n_cards, text_emb_dim), dtype=np.float32)

    path = Path(cache_path) if cache_path is not None else None
    if path is not None and path.exists():
        try:
            loaded = np.array(np.load(path), copy=True)
            if not strict and loaded.ndim == 2 and loaded.shape[0] > 0:
                loaded[0] = 0.0
            report = validate_text_emb_table(
                loaded,
                n_cards=n_cards,
                text_emb_dim=text_emb_dim,
                min_nonzero_coverage=min_nonzero_coverage if strict else 0.0,
                require_nonzero=strict,
                expected_sha256=expected_sha256,
                source_desc=str(path),
            )
            if strict:
                _validate_sibling_manifest(path, report["sha256"], expected_sha256=expected_sha256)
            return static_meta, loaded
        except Exception as exc:
            if strict:
                raise ValueError(f"Invalid card text embedding cache '{path}': {exc}") from exc
            warnings.warn(
                f"Ignoring invalid card text embedding cache '{path}' ({exc}); attempting rebuild",
                RuntimeWarning,
                stacklevel=2,
            )

    if not allow_build:
        msg = (
            f"Card text embedding cache not found at '{path}' and allow_build=False"
            if path is not None
            else "Card text embedding cache_path is None and allow_build=False"
        )
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(f"Falling back to zero card text embeddings ({msg})", RuntimeWarning, stacklevel=2)
        return static_meta, np.zeros((n_cards, text_emb_dim), dtype=np.float32)

    try:
        texts = build_card_rule_texts()
        emb = _encode_card_rule_texts(texts, model_name=model_name)
        validate_text_emb_table(
            emb,
            n_cards=n_cards,
            text_emb_dim=text_emb_dim,
            min_nonzero_coverage=min_nonzero_coverage,
            require_nonzero=strict,
            expected_sha256=expected_sha256,
            source_desc=f"encoded:{model_name}",
        )
        if path is not None:
            _atomic_save_npy(path, emb)
        return static_meta, emb
    except Exception as exc:
        if strict:
            raise RuntimeError(
                f"Failed to load or build valid card text embeddings (use_text_emb=True, strict=True, "
                f"cache_path={path!r}): {exc}. Refusing to fall back to all-zero embeddings."
            ) from exc
        warnings.warn(
            f"Falling back to zero card text embeddings (use_text_emb=True failed: {exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return static_meta, np.zeros((n_cards, text_emb_dim), dtype=np.float32)
