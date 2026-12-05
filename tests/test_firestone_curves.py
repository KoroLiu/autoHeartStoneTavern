"""Task 7: per-tier per-turn target curves from a (hand-made, synthetic) Firestone archive."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from autotavern_rl.firestone_curves import (
    CURVE_SOURCE,
    TIER_TO_MMR,
    load_curves,
    load_tier_curves,
    main,
    write_curves,
)

FIXTURE = Path(__file__).parent / "fixtures" / "firestone_mini"


def test_tier_to_mmr_mapping():
    assert TIER_TO_MMR == {"T1": 100, "T2": 25, "T3": 10, "T4": 1}


def test_hero_weighted_average_by_datapoints():
    curves = load_tier_curves(FIXTURE)
    # hero A dataPoints=1 stats 10, hero B dataPoints=3 stats 30 -> (10 + 90) / 4 = 25
    assert curves["T1"][5] == pytest.approx(25.0)
    assert curves["T2"][5] == pytest.approx(25.0 * 1.5)
    assert set(curves) == {"T1", "T2", "T3", "T4"}
    assert sorted(curves["T1"]) == list(range(1, 16))


def test_missing_turn_interpolated_in_log_space():
    c = load_tier_curves(FIXTURE)["T1"]
    lo, hi = c[5], c[7]
    assert lo < c[6] < hi
    assert c[6] == pytest.approx(math.exp(0.5 * (math.log(lo) + math.log(hi))))


def test_max_turn_truncates():
    assert sorted(load_tier_curves(FIXTURE, max_turn=8)["T3"]) == list(range(1, 9))


def test_missing_tier_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tier_curves(tmp_path)


def test_write_and_load_curves_round_trip(tmp_path):
    curves = load_tier_curves(FIXTURE)
    out = tmp_path / "curves_37.2.json"
    write_curves(out, curves, {"period": "last-patch", "fetched_at": "x", "archive_sha256": "abc"})
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["curve_source"] == CURVE_SOURCE == "37.2"
    assert obj["period"] == "last-patch" and obj["archive_sha256"] == "abc"
    back, meta = load_curves(out)
    assert back == curves and meta["curve_source"] == "37.2"


def test_cli_writes_curves_with_archive_hash(tmp_path):
    out = tmp_path / "c.json"
    main(["--archive", str(FIXTURE), "--out", str(out)])
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["curve_source"] == "37.2" and len(obj["archive_sha256"]) == 64
    assert obj["fetched_at"] == "2026-12-05T00:00:00Z"
    # no local absolute paths leak into the artifact
    assert str(FIXTURE) not in out.read_text(encoding="utf-8")
    assert obj["curves"]["T4"]["5"] == pytest.approx(75.0)
