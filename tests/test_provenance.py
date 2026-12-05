"""Unit tests for Stage 2A provenance manifest and effective text-emb reporting."""

from __future__ import annotations

import json
import socket

from autotavern_rl.provenance import build_manifest, text_emb_report, write_manifest


def test_text_emb_report_detects_zero_table(tiny_model_zero_text):
    r = text_emb_report(tiny_model_zero_text)
    assert r["effective"] == "zero"
    assert r["nonzero_rows"] == 0
    assert r["coverage"] == 0.0
    assert r["rows"] == int(tiny_model_zero_text.card_enc.text_emb.shape[0])
    assert len(r["sha256"]) == 64


def test_text_emb_report_detects_real_table(tiny_model_real_text):
    r = text_emb_report(tiny_model_real_text)
    assert r["effective"] == "real"
    assert r["nonzero_rows"] == r["rows"] - 1
    assert 0.99 < r["coverage"] < 1.0
    assert len(r["sha256"]) == 64


def test_text_emb_report_after_load_state_dict_reflects_checkpoint(tiny_model_real_text, zero_state_dict):
    # Review Focus 2: loading a Stage 1 zero-table checkpoint silently overwrites text_emb buffer.
    assert text_emb_report(tiny_model_real_text)["effective"] == "real"
    tiny_model_real_text.load_state_dict(zero_state_dict)
    r = text_emb_report(tiny_model_real_text)
    assert r["effective"] == "zero"
    assert r["nonzero_rows"] == 0
    assert r["coverage"] == 0.0


def test_manifest_has_sim_version_and_no_raw_hostname(tiny_model_zero_text):
    m = build_manifest(
        kind="eval",
        model_cfg={"d_model": 32},
        train_cfg=None,
        model=tiny_model_zero_text,
        seedset=30_000,
        n_gpus=1,
        extra={"label": "smoke"},
    )
    assert m["kind"] == "eval"
    assert m["sim_version"].startswith("37.0.2")
    assert m["sim_source_hash"] is not None and len(m["sim_source_hash"]) >= 8
    assert len(m["hostname_hash"]) == 12
    assert socket.gethostname() not in json.dumps(m)
    assert m["text_emb"]["effective"] == "zero"
    assert m["seedset"] == 30_000
    assert m["n_gpus"] == 1
    assert m["extra"] == {"label": "smoke"}
    assert "git_commit" in m and "git_dirty" in m and "created_at" in m


def test_write_manifest_is_atomic_and_valid_json(tmp_path, tiny_model_zero_text):
    out = tmp_path / "nested" / "manifest.json"
    m = build_manifest(
        kind="train",
        model_cfg={},
        train_cfg={"lr": 1e-4},
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=2,
    )
    write_manifest(out, m)
    assert out.exists()
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == m
    # No leftover temporary files
    assert list(out.parent.iterdir()) == [out]
