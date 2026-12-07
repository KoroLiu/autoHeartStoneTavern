"""Unit tests for Stage 2A provenance manifest and effective text-emb reporting."""

from __future__ import annotations

import json
import socket

from autotavern_rl import provenance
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
    import taverngym

    assert m["kind"] == "eval"
    assert m["sim_version"] == taverngym.game_version()
    assert m["sim_source_hash"] is not None and len(m["sim_source_hash"]) >= 8
    assert len(m["hostname_hash"]) == 12
    assert socket.gethostname() not in json.dumps(m)
    assert m["text_emb"]["effective"] == "zero"
    assert m["seedset"] == 30_000
    assert m["n_gpus"] == 1
    assert m["extra"] == {"label": "smoke"}
    assert "git_commit" in m and "git_dirty" in m and "created_at" in m


def test_manifest_allowlist_drops_paths_urls_tokens_and_unknown_fields(tiny_model_zero_text):
    raw_host = socket.gethostname()
    m = build_manifest(
        kind="train",
        model_cfg={"d_model": 32, "n_layers": 1, "ckpt_path": "/srv/runs/private/ckpt.pt"},
        train_cfg={
            "lr": 1e-4,
            "eval_bench_root": "/srv/tavernbench",
            "vps_token": "secret-token-xyz",
            "accessToken": "camel-token-999",
            "Authorization": "opaque-auth-hdr",
            "endpoint": "https://example.org/eval?access_token=opaque",
            "hostname": raw_host,
        },
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=2,
        extra={
            "label": "smoke",
            "mode": "network",
            "api_token": "audit-marker",
            "local_dir": "/srv/runs/private",
            "remote_url": "https://user:pass@example.org/repo",
        },
    )
    dumped = json.dumps(m)
    for forbidden in (
        "secret-token-xyz",
        "camel-token-999",
        "opaque-auth-hdr",
        "audit-marker",
        "/srv/",
        "https://",
        "eval_bench_root",
        "vps_token",
        "accessToken",
        "Authorization",
        "api_token",
        raw_host,
    ):
        assert forbidden not in dumped
    assert m["model_cfg"] == {"d_model": 32, "n_layers": 1}
    assert m["train_cfg"] == {"lr": 1e-4}
    assert m["extra"] == {"label": "smoke", "mode": "network"}
    assert len(m["hostname_hash"]) == 12


def test_git_info_returns_unknown_when_no_package_git_repo(monkeypatch, tiny_model_zero_text):
    monkeypatch.setattr(provenance, "_default_repo_dir", lambda: None)
    m = build_manifest(
        kind="eval",
        model_cfg={},
        train_cfg=None,
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=0,
    )
    assert m["git_commit"] == "unknown"
    assert m["git_dirty"] is None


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
