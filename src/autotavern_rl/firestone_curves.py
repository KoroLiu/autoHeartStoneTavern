"""R1 target curves: per-tier, per-turn warband strength from an archived Firestone snapshot.

Only `last-patch` (37.2) has `warbandStats` for every MMR bracket, so every artifact is tagged
`curve_source = "37.2"` (spec §5.1 R1). The archive and the curves computed from it are
non-redistributable: they live under `$AUTOTAVERN_LOCAL_DATA_ROOT`, never in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autotavern_rl.provenance import write_manifest

CURVE_SOURCE = "37.2"
TIER_TO_MMR: dict[str, int] = {"T1": 100, "T2": 25, "T3": 10, "T4": 1}


def _tier_file(archive_dir: Path, period: str, mmr: int) -> Path:
    return Path(archive_dir) / "stats" / period / f"hero-stats_mmr-{mmr}.json"


def _weighted_turn_means(hero_stats: list[Mapping[str, Any]]) -> dict[int, float]:
    """Average each turn's `averageStats` over heroes, weighted by the hero's `dataPoints`."""
    num: dict[int, float] = {}
    den: dict[int, float] = {}
    for h in hero_stats:
        w = float(h.get("dataPoints") or 0)
        if w <= 0:
            continue
        for p in h.get("warbandStats") or []:
            v = p.get("averageStats")
            if v is None or not math.isfinite(float(v)) or float(v) <= 0:
                continue  # a missing / non-positive point is treated as missing, not as zero strength
            t = int(p["turn"])
            num[t] = num.get(t, 0.0) + w * float(v)
            den[t] = den.get(t, 0.0) + w
    return {t: num[t] / den[t] for t in num}


def _fill_log_linear(known: Mapping[int, float], max_turn: int) -> dict[int, float]:
    """Turns 1..max_turn; gaps are interpolated linearly in log space, ends held flat."""
    if not known:
        raise ValueError("no usable warbandStats points")
    turns = sorted(known)
    out: dict[int, float] = {}
    for t in range(1, max_turn + 1):
        if t in known:
            out[t] = float(known[t])
            continue
        lo = max((x for x in turns if x < t), default=None)
        hi = min((x for x in turns if x > t), default=None)
        if lo is None:
            out[t] = float(known[hi])
        elif hi is None:
            out[t] = float(known[lo])
        else:
            frac = (t - lo) / (hi - lo)
            out[t] = math.exp((1 - frac) * math.log(known[lo]) + frac * math.log(known[hi]))
    return out


def load_tier_curves(archive_dir: Path, period: str = "last-patch", max_turn: int = 15) -> dict[str, dict[int, float]]:
    """`{"T1".."T4": {turn: target_board_stats}}` from `stats/<period>/hero-stats_mmr-<m>.json`."""
    curves: dict[str, dict[int, float]] = {}
    for tier, mmr in TIER_TO_MMR.items():
        path = _tier_file(archive_dir, period, mmr)
        if not path.is_file():
            raise FileNotFoundError(f"missing Firestone tier file for {tier}: stats/{period}/{path.name}")
        obj = json.loads(path.read_text(encoding="utf-8"))
        curves[tier] = _fill_log_linear(_weighted_turn_means(obj.get("heroStats") or []), max_turn)
    return curves


def archive_sha256(archive_dir: Path, period: str = "last-patch") -> str:
    """Hash of the exact tier files the curves were computed from (names + bytes)."""
    h = hashlib.sha256()
    for tier, mmr in TIER_TO_MMR.items():
        path = _tier_file(archive_dir, period, mmr)
        h.update(f"{tier}:{path.name}:".encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def write_curves(out: Path, curves: Mapping[str, Mapping[int, float]], meta: Mapping[str, Any]) -> None:
    payload = {
        "curve_source": CURVE_SOURCE,
        "period": meta.get("period"),
        "fetched_at": meta.get("fetched_at"),
        "archive_sha256": meta.get("archive_sha256"),
        "tier_to_mmr": dict(TIER_TO_MMR),
        "curves": {tier: {str(t): float(v) for t, v in sorted(c.items())} for tier, c in curves.items()},
    }
    write_manifest(out, payload)


def load_curves(path: Path) -> tuple[dict[str, dict[int, float]], dict[str, Any]]:
    """Inverse of `write_curves`: `(curves with int turns, meta without the curves)`."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    curves = {tier: {int(t): float(v) for t, v in c.items()} for tier, c in obj["curves"].items()}
    meta = {k: v for k, v in obj.items() if k != "curves"}
    return curves, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute R1 T1-T4 per-turn target curves from a Firestone archive")
    ap.add_argument("--archive", required=True, help="<LOCAL_DATA_ROOT>/firestone/<date> directory")
    ap.add_argument("--out", required=True, help="Output curves JSON (keep it out of Git)")
    ap.add_argument("--period", default="last-patch")
    ap.add_argument("--max-turn", type=int, default=15)
    args = ap.parse_args(argv)

    archive = Path(args.archive)
    curves = load_tier_curves(archive, period=args.period, max_turn=args.max_turn)
    manifest = archive / "MANIFEST.json"
    fetched_at = None
    if manifest.is_file():
        fetched_at = json.loads(manifest.read_text(encoding="utf-8")).get("fetched_at")
    write_curves(
        Path(args.out),
        curves,
        {"period": args.period, "fetched_at": fetched_at, "archive_sha256": archive_sha256(archive, args.period)},
    )
    for tier, c in curves.items():
        print(f"{tier}: " + " ".join(f"{t}:{v:.0f}" for t, v in sorted(c.items())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
