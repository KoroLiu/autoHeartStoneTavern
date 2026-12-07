"""Build and audit offline card rule-text embedding table (`card_text_emb_37_2.npy`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import taverngym

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autotavern_rl.card_text_emb import (  # noqa: E402
    DEFAULT_MIN_NONZERO_COVERAGE,
    DEFAULT_TEXT_EMB_MODEL,
    build_and_save_card_text_emb,
    build_card_rule_texts,
)


def semantic_sanity_report(emb_path: Path, probe_queries: tuple[str, ...] = ("Resilient", "Mission:", "Deathrattle:", "Battlecry:")) -> list[dict]:
    """Run nearest-neighbor cosine similarity probes on real cards from the active catalog."""
    catalog = json.loads(taverngym.catalog_json())
    texts = build_card_rule_texts(catalog)
    emb = np.load(emb_path)
    # Only consider real card rows (1..N_CARDS-1)
    card_emb = emb[1:]
    norms = np.linalg.norm(card_emb, axis=1, keepdims=True)
    unit = np.divide(card_emb, np.maximum(norms, 1e-12))

    by_cid = {int(c["cid"]): c for c in catalog}
    results: list[dict] = []
    for kw in probe_queries:
        anchor = next(
            (c for c in catalog if kw in (c.get("text") or "") and not (c.get("normal_id") and c["normal_id"] != c["id"])),
            None,
        )
        if anchor is None:
            continue
        cid = int(anchor["cid"])
        sims = unit @ unit[cid]
        order = np.argsort(-sims)
        neighbors: list[dict] = []
        for other_cid in order:
            oi = int(other_cid)
            if oi == cid:
                continue
            oc = by_cid.get(oi)
            if oc is None:
                continue
            neighbors.append(
                {
                    "id": oc.get("id"),
                    "name": oc.get("name"),
                    "sim": round(float(sims[oi]), 4),
                    "desc": texts[oi + 1][:100],
                }
            )
            if len(neighbors) >= 4:
                break
        results.append(
            {
                "query_keyword": kw,
                "anchor_id": anchor.get("id"),
                "anchor_desc": texts[cid + 1][:120],
                "top_neighbors": neighbors,
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build offline card rule-text embeddings for TavernGym")
    ap.add_argument("--out", required=True, help="Output .npy path (sibling .manifest.json is written automatically)")
    ap.add_argument("--model", default=DEFAULT_TEXT_EMB_MODEL, help="SentenceTransformer model name")
    ap.add_argument("--dim", type=int, default=384, help="Expected embedding dimension")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default=None, help="Optional torch device override (e.g. cuda or cpu)")
    ap.add_argument("--min-coverage", type=float, default=DEFAULT_MIN_NONZERO_COVERAGE)
    ap.add_argument("--no-semantic-check", action="store_true")
    args = ap.parse_args(argv)

    manifest = build_and_save_card_text_emb(
        args.out,
        model_name=args.model,
        text_emb_dim=args.dim,
        batch_size=args.batch_size,
        device=args.device,
        min_nonzero_coverage=args.min_coverage,
    )
    out: dict = {"manifest": manifest}
    if not args.no_semantic_check:
        out["semantic_probes"] = semantic_sanity_report(Path(args.out))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
