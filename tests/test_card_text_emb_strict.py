"""S3-M1a tests: rich 37.2 card rule-text formatting and strict non-zero text_emb startup gate."""

from __future__ import annotations

import builtins
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import taverngym

from autotavern_rl import card_text_emb
from autotavern_rl.card_text_emb import (
    build_card_rule_texts,
    canonical_text_emb_sha256,
    load_or_build_card_tables,
    validate_text_emb_table,
)
from autotavern_rl.model import ModelConfig
from autotavern_rl.ppo_train import TrainConfig, run_training


def _make_valid_emb(n_cards: int, dim: int = 16, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n_cards, dim)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)
    emb[0] = 0.0
    return emb.astype(np.float32)


def test_build_card_rule_texts_full_coverage_and_golden_distinction():
    catalog = json.loads(taverngym.catalog_json())
    texts = build_card_rule_texts(catalog)
    assert len(texts) == int(taverngym.N_CARDS)
    assert texts[0] == ""
    non_empty = sum(1 for t in texts[1:] if t.strip())
    assert non_empty == len(catalog), "Every catalog card must produce a non-empty rule description"

    # Verify golden vs normal cards are explicitly distinguished in the prompt text
    golden_sample = next(
        (c for c in catalog if c.get("normal_id") and c["normal_id"] != c["id"]),
        None,
    )
    assert golden_sample is not None
    assert "(Golden)" in texts[int(golden_sample["cid"]) + 1]


def test_validate_text_emb_table_rejects_bad_tables():
    n_cards = int(taverngym.N_CARDS)
    valid = _make_valid_emb(n_cards, dim=16)
    report = validate_text_emb_table(valid, n_cards=n_cards, text_emb_dim=16, min_nonzero_coverage=0.90)
    assert report["coverage"] == pytest.approx(1.0)
    assert report["nonzero_rows"] == n_cards - 1
    assert report["mean_l2_norm"] == pytest.approx(1.0, abs=1e-4)

    # Wrong shape / dim
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_text_emb_table(valid[:, :8], n_cards=n_cards, text_emb_dim=16)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_text_emb_table(valid[:-5], n_cards=n_cards, text_emb_dim=16)

    # Non-zero padding row 0
    bad_row0 = valid.copy()
    bad_row0[0, 0] = 1.0
    with pytest.raises(ValueError, match="row 0"):
        validate_text_emb_table(bad_row0, n_cards=n_cards, text_emb_dim=16)

    # NaN / Inf
    bad_nan = valid.copy()
    bad_nan[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_text_emb_table(bad_nan, n_cards=n_cards, text_emb_dim=16)

    # Coverage below 90%
    low_cov = valid.copy()
    low_cov[1 : 1 + (n_cards // 2)] = 0.0
    with pytest.raises(ValueError, match="coverage"):
        validate_text_emb_table(low_cov, n_cards=n_cards, text_emb_dim=16, min_nonzero_coverage=0.90)

    # SHA-256 mismatch
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_text_emb_table(valid, n_cards=n_cards, text_emb_dim=16, expected_sha256="0" * 64)

    # Exact SHA-256 passes
    sha = canonical_text_emb_sha256(valid)
    ok = validate_text_emb_table(valid, n_cards=n_cards, text_emb_dim=16, expected_sha256=sha)
    assert ok["sha256"] == sha


def test_load_or_build_strict_refuses_silent_zero_fallback(tmp_path: Path, monkeypatch):
    n_cards = int(taverngym.N_CARDS)

    # 1) All-zero .npy on disk must fail immediately in strict mode
    zero_path = tmp_path / "zeros.npy"
    np.save(zero_path, np.zeros((n_cards, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="coverage"):
        load_or_build_card_tables(zero_path, use_text_emb=True, text_emb_dim=16, strict=True)

    # 2) Missing file + blocked sentence_transformers must raise RuntimeError in strict mode
    real_import = builtins.__import__

    def _block_st(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("blocked for strict test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_st)
    with pytest.raises(RuntimeError, match="Refusing to fall back"):
        load_or_build_card_tables(tmp_path / "missing.npy", use_text_emb=True, text_emb_dim=16, strict=True)

    # 3) allow_build=False + missing file raises FileNotFoundError in strict mode
    with pytest.raises(FileNotFoundError):
        load_or_build_card_tables(
            tmp_path / "missing.npy", use_text_emb=True, text_emb_dim=16, strict=True, allow_build=False
        )


def test_ppo_train_strict_text_emb_gate_blocks_zero_and_allows_valid(tmp_path: Path, tiny_model_cfg):
    n_cards = int(taverngym.N_CARDS)
    dim = tiny_model_cfg.text_emb_dim
    model_cfg_text = ModelConfig(**{**asdict(tiny_model_cfg), "use_text_emb": True})

    base_train = TrainConfig(
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=1,
        minibatch_size=32,
        micro_batch_size=32,
        checkpoint_every_iters=1,
        eval_every_iters=0,
        dashboard_every_iters=0,
        slim_every_iters=0,
        watchdog_enabled=False,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
    )

    # Zero cache must abort training startup immediately
    zero_cache = tmp_path / "zero_emb.npy"
    np.save(zero_cache, np.zeros((n_cards, dim), dtype=np.float32))
    with pytest.raises(ValueError, match="coverage"):
        run_training(model_cfg_text, base_train, tmp_path / "run_zero", text_emb_cache=zero_cache, device_override="cpu")

    # Valid cache with matching SHA-256 passes startup gate and records effective="real"
    valid_emb = _make_valid_emb(n_cards, dim=dim)
    valid_cache = tmp_path / "valid_emb.npy"
    np.save(valid_cache, valid_emb)
    sha = canonical_text_emb_sha256(valid_emb)

    train_with_sha = TrainConfig(**{**asdict(base_train), "text_emb_sha256": sha})
    run_dir = tmp_path / "run_valid"
    run_training(model_cfg_text, train_with_sha, run_dir, text_emb_cache=valid_cache, device_override="cpu")
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["text_emb"]["effective"] == "real"
    assert manifest["text_emb"]["sha256"] == sha
    assert manifest["train_cfg"]["strict_text_emb"] is True
    assert manifest["train_cfg"]["text_emb_sha256"] == sha

    # Mismatched SHA-256 must abort startup immediately
    train_bad_sha = TrainConfig(**{**asdict(base_train), "text_emb_sha256": "f" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_training(model_cfg_text, train_bad_sha, tmp_path / "run_bad_sha", text_emb_cache=valid_cache, device_override="cpu")


def test_build_and_save_card_text_emb_offline_mocked(tmp_path: Path, monkeypatch):
    n_cards = int(taverngym.N_CARDS)
    fake_emb = _make_valid_emb(n_cards, dim=384, seed=42)

    monkeypatch.setattr(card_text_emb, "_encode_card_rule_texts", lambda texts, **kw: fake_emb)
    out_npy = tmp_path / "card_text_emb_37_2.npy"
    manifest = card_text_emb.build_and_save_card_text_emb(out_npy, text_emb_dim=384)

    assert out_npy.exists()
    manifest_path = tmp_path / "card_text_emb_37_2.manifest.json"
    assert manifest_path.exists()
    assert manifest["rows"] == n_cards
    assert manifest["nonzero_rows"] == n_cards - 1
    assert manifest["coverage"] == pytest.approx(1.0)
    assert manifest["sha256"] == canonical_text_emb_sha256(fake_emb)


def test_codex_review_regressions_row0_zero_threshold_manifest_and_empty_text(tmp_path: Path):
    n_cards = int(taverngym.N_CARDS)
    valid = _make_valid_emb(n_cards, dim=16, seed=99)

    # P1 #3: min_nonzero_coverage=0 must STILL reject all-zero table in strict mode
    zero_path = tmp_path / "all_zero.npy"
    np.save(zero_path, np.zeros((n_cards, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="all-zero"):
        load_or_build_card_tables(
            zero_path, use_text_emb=True, text_emb_dim=16, strict=True, min_nonzero_coverage=0.0
        )

    # P2 #1: corrupted NaN in row 0 must NOT be masked before strict validation/SHA check
    bad_row0 = valid.copy()
    bad_row0[0, 0] = np.nan
    bad_row0_path = tmp_path / "bad_row0.npy"
    np.save(bad_row0_path, bad_row0)
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_or_build_card_tables(bad_row0_path, use_text_emb=True, text_emb_dim=16, strict=True)

    # P1 #1: bare .npy without manifest or expected_sha256, or empty {} manifest, must fail in strict mode
    valid_path = tmp_path / "with_manifest.npy"
    np.save(valid_path, valid)
    sha = canonical_text_emb_sha256(valid)
    with pytest.raises(ValueError, match="Missing provenance manifest"):
        load_or_build_card_tables(valid_path, use_text_emb=True, text_emb_dim=16, strict=True)

    manifest_path = valid_path.with_suffix(".manifest.json")
    manifest_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required field"):
        load_or_build_card_tables(valid_path, use_text_emb=True, text_emb_dim=16, strict=True)

    manifest_path.write_text(
        json.dumps(
            {
                "sha256": sha,
                "sim_catalog_sha256": "deadbeef" * 8,
                "text_format_version": card_text_emb.TEXT_FORMAT_VERSION,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Catalog mismatch"):
        load_or_build_card_tables(valid_path, use_text_emb=True, text_emb_dim=16, strict=True)

    # Matching catalog + format passes strict mode
    manifest_path.write_text(
        json.dumps(
            {
                "sha256": sha,
                "sim_catalog_sha256": card_text_emb.current_catalog_sha256(),
                "text_format_version": card_text_emb.TEXT_FORMAT_VERSION,
            }
        ),
        encoding="utf-8",
    )
    _, loaded = load_or_build_card_tables(valid_path, use_text_emb=True, text_emb_dim=16, strict=True)
    assert np.array_equal(loaded, valid)


def test_encode_card_rule_texts_keeps_missing_rows_zero(monkeypatch):
    import sys
    import types

    class _FakeST:
        def __init__(self, model_name: str, **kwargs):
            self.model_name = model_name

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 8), dtype=np.float32)

    fake_mod = types.ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = _FakeST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    emb = card_text_emb._encode_card_rule_texts(["", "Card A", "", "Card C"])
    assert emb.shape == (4, 8)
    assert np.all(emb[0] == 0.0)
    assert np.all(emb[1] == 1.0)
    assert np.all(emb[2] == 0.0)
    assert np.all(emb[3] == 1.0)
