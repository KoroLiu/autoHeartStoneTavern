"""Stage 2B Milestone B3 Task 8: read-only 2C library pre-audit (hidden counters, isolation, diversity)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from autotavern_rl.opponent_library import (
    collect_entries,
    relative_ladder_curves,
    save_library,
    split_train_exam,
    write_relative_curves,
)


def _load_audit_module():
    path = Path("scripts/audit_library.py")
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location("audit_library", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def mini_library_dir(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("r1v0_mini")
    entries = collect_entries(n_games=6, seed_base=7_000_000, threads=1, max_turn=6)
    train, exam = split_train_exam(entries, exam_frac=0.35)
    assert train and exam, "mini fixture needs non-empty train and exam splits"
    train_p = root / "r1v0_train.jsonl.gz"
    exam_p = root / "r1v0_exam.jsonl.gz"
    curves_p = root / "curves_sim_bot_relative.json"
    common = {"library": "R1-v0", "source": "engine_bots", "max_turn": 6}
    save_library(train_p, train, {**common, "split": "train"})
    save_library(exam_p, exam, {**common, "split": "exam"})
    ladder = relative_ladder_curves(train + exam, max_turn=6)
    write_relative_curves(curves_p, ladder, [train_p, exam_p])
    return {"root": root, "train": train_p, "exam": exam_p, "curves": curves_p}


def test_effective_unique_count_formula_exact():
    mod = _load_audit_module()
    assert mod.effective_unique_count([100]) == pytest.approx(1.0)
    assert mod.effective_unique_count([50, 50]) == pytest.approx(2.0)
    assert mod.effective_unique_count([10] * 8) == pytest.approx(8.0)
    assert mod.effective_unique_count([]) == pytest.approx(0.0)


def test_audit_library_main_outputs_required_sections_and_is_read_only(mini_library_dir, tmp_path):
    mod = _load_audit_module()
    train_p = mini_library_dir["train"]
    exam_p = mini_library_dir["exam"]
    curves_p = mini_library_dir["curves"]
    out_p = tmp_path / "audit.json"

    before_digests = {p.name: _sha256(p) for p in (train_p, exam_p, curves_p)}

    rc = mod.main(
        [
            "--library", str(exam_p),
            "--train-library", str(train_p),
            "--exam-library", str(exam_p),
            "--curves", str(curves_p),
            "--out", str(out_p),
            "--sample-draws", "100",
            "--audit-turn", "3",
            "--max-turn", "6",
        ]
    )
    assert rc == 0
    assert out_p.is_file()

    # Strictly read-only: frozen R1-v0 files are never modified.
    after_digests = {p.name: _sha256(p) for p in (train_p, exam_p, curves_p)}
    assert after_digests == before_digests

    report = json.loads(out_p.read_text(encoding="utf-8"))
    assert report["split_overlap_seeds"] == 0
    assert report["source_seed_isolation"]["checked"] is True
    assert report["source_seed_isolation"]["overlap_count"] == 0

    hidden = report["hidden_player_fields"]
    assert hidden["copied_fields"] == ["board", "hand", "tier"]
    assert hidden["injected"] is True
    assert "stats" in hidden["uncopied_top_level_keys"]
    assert "counters" in hidden["uncopied_top_level_keys"]
    assert len(hidden["uncopied_top_level_keys"]) >= 10
    # Sentinel probe confirms uncopied aura/gem counters retain stale host state after injection.
    probe = hidden["sentinel_counters_round_trip"]
    assert probe["gem_atk"]["status"] == "retained_host_state"
    assert probe["undead_atk"]["status"] == "retained_host_state"

    eff = report["effective_unique_entries"]
    assert set(eff.keys()) == {"T1", "T2", "T3", "T4"}
    for tier in ("T1", "T2", "T3", "T4"):
        assert set(eff[tier].keys()) == {str(t) for t in range(1, 7)}
        for t in range(1, 7):
            val = eff[tier][str(t)]
            assert val >= 1.0
            cell = report["diversity"][tier][str(t)]
            assert cell["sampled_unique_entries"] >= 1
            assert cell["sampled_unique_seeds"] >= 1
            assert cell["effective_unique_entries"] == pytest.approx(val)
            assert 0.0 < cell["top8_entry_share"] <= 1.0 + 1e-9

    # Privacy/hygiene: report stores basenames + sha256, never absolute local paths.
    raw_txt = out_p.read_text(encoding="utf-8")
    assert str(mini_library_dir["root"]) not in raw_txt


def test_audit_library_detects_source_seed_overlap_and_returns_nonzero(mini_library_dir, tmp_path):
    mod = _load_audit_module()
    exam_p = mini_library_dir["exam"]
    curves_p = mini_library_dir["curves"]
    out_p = tmp_path / "audit_overlap.json"

    rc = mod.main(
        [
            "--library", str(exam_p),
            "--train-library", str(exam_p),
            "--exam-library", str(exam_p),
            "--curves", str(curves_p),
            "--out", str(out_p),
            "--sample-draws", "20",
            "--audit-turn", "2",
            "--max-turn", "6",
        ]
    )
    assert rc != 0
    report = json.loads(out_p.read_text(encoding="utf-8"))
    assert report["split_overlap_seeds"] > 0
    assert report["source_seed_isolation"]["overlap_count"] == report["split_overlap_seeds"]
