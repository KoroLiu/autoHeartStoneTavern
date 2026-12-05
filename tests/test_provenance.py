"""Unit tests for Stage 2A provenance manifest and effective text-emb reporting."""

from __future__ import annotations

import json
import socket
from pathlib import Path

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


def test_manifest_sanitizes_nested_secrets_paths_and_hostname(tiny_model_zero_text):
    raw_host = socket.gethostname()
    posix_home = "/" + "home" + "/example/private/runs"
    posix_srv = "/srv/runs/private"
    posix_other = "/var/log/other"
    win_drive = "X:" + "\\example\\data"
    pat_val = "github_" + "pat_11ABCDEF123456"
    m = build_manifest(
        kind="train",
        model_cfg={"d_model": 32, "text_model": "BAAI/bge-small-en-v1.5"},
        train_cfg={
            "lr": 1e-4,
            "vps_token": "secret-token-xyz",
            "accessToken": "camel-token-999",
            "Authorization": "opaque-auth-hdr",
            "nested": {
                "api_key": "audit-key-123",
                "local_dir": posix_home,
                "srv_dir": posix_srv,
                "embedded_single_seg": "cache=/private",
                "rel_path_with_host": Path("runs") / raw_host / "out",
                "host_note": f"running on {raw_host}",
                "remote_url": "https://opaque-url-tok@example.org/repo.git",
                "eval_endpoint": "https://example.org/eval?access_token=opaque-qtok&X-Amz-Signature=amzsig123&sig=s123&mode=fast#access_to%6Ben=fragtok",
                "ip_v4_endpoint": "https://" + ".".join(("192", "0", "2", "10")) + "/eval",
                "ip_v6_endpoint": "https://[2001:db8::1]/eval",
                "file_uri_posix": "file:///srv/secret/run",
                "file_uri_win": "file:///X:/secret/run",
                "gh_pat": pat_val,
                posix_srv: "first-val",
                posix_other: "second-val",
            },
        },
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=2,
        extra={"api_token": "audit-marker", "win_path": win_drive, "https_ok": "https://example.org/docs"},
    )
    dumped = json.dumps(m)
    ipv4_str = ".".join(("192", "0", "2", "10"))
    for forbidden in (
        "secret-token-xyz",
        "camel-token-999",
        "opaque-auth-hdr",
        "audit-key-123",
        "audit-marker",
        "opaque-url-tok",
        "opaque-qtok",
        "amzsig123",
        "s123",
        "fragtok",
        ipv4_str,
        "2001:db8::1",
        "file:///srv/secret/run",
        "file:///X:/secret/run",
        pat_val,
        "example/private",
        "/srv/runs/private",
        "/var/log/other",
        "/private",
        "example\\\\data",
        raw_host,
    ):
        assert forbidden not in dumped
    assert m["sim_version"].startswith("37.0.2")
    assert m["model_cfg"]["text_model"] == "BAAI/bge-small-en-v1.5"
    assert m["extra"]["https_ok"] == "https://example.org/docs"
    assert m["train_cfg"]["vps_token"] == "[REDACTED]"
    assert m["train_cfg"]["accessToken"] == "[REDACTED]"
    assert m["train_cfg"]["Authorization"] == "[REDACTED]"
    assert m["train_cfg"]["nested"]["api_key"] == "[REDACTED]"
    assert m["train_cfg"]["nested"]["local_dir"] == "<REDACTED_PATH>"
    assert m["train_cfg"]["nested"]["srv_dir"] == "<REDACTED_PATH>"
    assert m["train_cfg"]["nested"]["embedded_single_seg"] == "<REDACTED_PATH>"
    assert "<REDACTED_HOST>" in m["train_cfg"]["nested"]["rel_path_with_host"]
    assert m["train_cfg"]["nested"]["remote_url"] == "[REDACTED]"
    assert "mode=fast" in m["train_cfg"]["nested"]["eval_endpoint"]
    assert "REDACTED" in m["train_cfg"]["nested"]["eval_endpoint"]
    assert m["train_cfg"]["nested"]["ip_v4_endpoint"] == "https://<REDACTED_IP>/eval"
    assert m["train_cfg"]["nested"]["ip_v6_endpoint"] == "https://[<REDACTED_IP>]/eval"
    assert m["train_cfg"]["nested"]["file_uri_posix"] == "<REDACTED_PATH>"
    assert m["train_cfg"]["nested"]["file_uri_win"] == "<REDACTED_PATH>"
    assert m["train_cfg"]["nested"]["gh_pat"] == "[REDACTED]"
    # Both colliding path keys must survive with disambiguated keys
    assert m["train_cfg"]["nested"]["<REDACTED_PATH>"] == "first-val"
    assert m["train_cfg"]["nested"]["<REDACTED_PATH>#2"] == "second-val"
    assert m["extra"]["api_token"] == "[REDACTED]"
    assert m["extra"]["win_path"] == "<REDACTED_PATH>"
    assert len(m["hostname_hash"]) == 12


def test_manifest_hostname_redaction_is_case_insensitive_and_handles_short_names(monkeypatch, tiny_model_zero_text):
    monkeypatch.setattr(socket, "gethostname", lambda: "TrainNode")
    m = build_manifest(
        kind="eval",
        model_cfg={},
        train_cfg=None,
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=0,
        extra={"path": "runs/trainnode/out"},
    )
    assert "trainnode" not in json.dumps(m).lower()
    assert m["extra"]["path"] == "runs/<REDACTED_HOST>/out"

    monkeypatch.setattr(socket, "gethostname", lambda: "g1")
    m_short = build_manifest(
        kind="eval",
        model_cfg={},
        train_cfg=None,
        model=tiny_model_zero_text,
        seedset=40_000,
        n_gpus=0,
        extra={"path": "runs/G1/out", "keep": "stage1"},
    )
    assert m_short["extra"]["path"] == "runs/<REDACTED_HOST>/out"
    assert m_short["extra"]["keep"] == "stage1"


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
