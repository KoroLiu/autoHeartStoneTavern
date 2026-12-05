"""Stage 2A Task 13: chunked, resumable, sha256-verified artifact upload to the VPS receiver and incremental pull."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from autotavern_rl import artifact_sync

_REPO = Path(__file__).resolve().parents[1]
_TOKEN = "up-secret"
_VIEW = "view-secret"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    """Local receiver thread; yields (base_url, data_dir, module, alerts)."""
    for k in ("AUTOTAVERN_DASHBOARD_PUSH_URL", "AUTOTAVERN_DASHBOARD_TOKEN", "AUTOTAVERN_SYNC_ENV_FILE"):
        monkeypatch.delenv(k, raising=False)
    mod = _load_script("dashboard_receiver")
    data_dir = tmp_path / "vps"
    alerts: list[str] = []
    state = {"free": 100 << 30}

    def _usage(_path):
        return (state["free"] * 2, state["free"], state["free"])  # (total, used, free)

    srv = mod.create_server(
        "127.0.0.1",
        0,
        data_dir,
        _TOKEN,
        _VIEW,
        notify_fn=lambda title, md, **kw: alerts.append(title),
        disk_usage_fn=_usage,
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield base, data_dir, mod, alerts, state
    finally:
        srv.shutdown()
        srv.server_close()


def _rand_file(path: Path, n: int, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    blk = hashlib.sha256(str(seed).encode()).digest()
    out = bytearray()
    i = 0
    while len(out) < n:
        out += hashlib.sha256(blk + i.to_bytes(8, "little")).digest()
        i += 1
    path.write_bytes(bytes(out[:n]))
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _direct():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_72mb_chunked_upload_roundtrip_sha256(tmp_path, receiver):
    base, data_dir, _, _, _ = receiver
    src = _rand_file(tmp_path / "ckpts" / "slim_step_00000025.pt", 72_000_000)
    ok = artifact_sync.upload_file(src, "runA", "ckpt", base_url=base, token=_TOKEN)
    assert ok is True
    stored = data_dir / "files" / "runA" / "ckpt" / src.name
    assert stored.exists() and _sha(stored) == _sha(src)
    assert not list(stored.parent.glob(".*.part"))  # .part renamed away

    # Listing + download through the view-token API
    listing = json.loads(_direct().open(f"{base}/api/files?run=runA&key={_VIEW}").read())
    entry = {(f["category"], f["name"]): f for f in listing["files"]}[("ckpt", src.name)]
    assert entry["size"] == 72_000_000 and entry["sha256"] == _sha(src)
    with pytest.raises(urllib.error.HTTPError) as ei:
        _direct().open(f"{base}/api/files?run=runA")
    assert ei.value.code == 401
    got = _direct().open(f"{base}/files/runA/ckpt/{src.name}?key={_VIEW}").read()
    assert hashlib.sha256(got).hexdigest() == _sha(src)


def test_interrupted_upload_resumes_only_remaining_chunks(tmp_path, receiver, monkeypatch):
    base, data_dir, _, _, _ = receiver
    src = _rand_file(tmp_path / "slim_step_00000050.pt", 72_000_000, seed=1)
    n_chunks = -(-72_000_000 // (8 << 20))
    assert n_chunks == 9

    real_send = artifact_sync._send_chunk
    calls = {"n": 0}

    def _failing_send(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 4:
            raise ConnectionError("network dropped after chunk 3")
        return real_send(*a, **kw)

    monkeypatch.setattr(artifact_sync, "_send_chunk", _failing_send)
    assert artifact_sync.upload_file(src, "runB", "ckpt", base_url=base, token=_TOKEN) is False
    part = data_dir / "files" / "runB" / "ckpt" / f".{src.name}.part"
    assert part.stat().st_size == 3 * (8 << 20)

    calls["n"] = 0
    monkeypatch.setattr(artifact_sync, "_send_chunk", lambda *a, **kw: (calls.__setitem__("n", calls["n"] + 1), real_send(*a, **kw))[1])
    assert artifact_sync.upload_file(src, "runB", "ckpt", base_url=base, token=_TOKEN) is True
    assert calls["n"] == n_chunks - 3  # only the remaining chunks were re-sent
    assert _sha(data_dir / "files" / "runB" / "ckpt" / src.name) == _sha(src)

    # Uploading the identical file again sends zero chunks (already committed with the same sha256)
    calls["n"] = 0
    assert artifact_sync.upload_file(src, "runB", "ckpt", base_url=base, token=_TOKEN) is True
    assert calls["n"] == 0


def _post(base: str, path: str, body: bytes, token: str = _TOKEN) -> int:
    req = urllib.request.Request(f"{base}{path}", data=body, method="POST", headers={"X-Auth-Token": token})
    try:
        with _direct().open(req) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_tampered_chunk_rejected_and_old_file_kept(tmp_path, receiver):
    base, data_dir, _, _, _ = receiver
    v1 = _rand_file(tmp_path / "v1" / "slim_step_00000075.pt", 3_000_000, seed=2)
    assert artifact_sync.upload_file(v1, "runC", "ckpt", base_url=base, token=_TOKEN, chunk_bytes=1 << 20)
    stored = data_dir / "files" / "runC" / "ckpt" / v1.name
    assert _sha(stored) == _sha(v1)

    # A new version of the same file whose chunk is corrupted in transit:
    v2 = _rand_file(tmp_path / "v2" / v1.name, 2_000_000, seed=3)
    data = v2.read_bytes()
    full = hashlib.sha256(data).hexdigest()
    q = f"run=runC&category=ckpt&name={v1.name}&total={len(data)}&sha256={full}"
    good = data[: 1 << 20]
    bad = bytes([good[0] ^ 0xFF]) + good[1:]
    # (a) chunk sha256 says `good`, body is `bad` -> chunk rejected outright
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(good).hexdigest()}", bad) == 400
    # (b) a self-consistent but wrong chunk is accepted, then the whole-file sha256 check rejects the commit
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(bad).hexdigest()}", bad) == 200
    rest = data[1 << 20 :]
    assert _post(base, f"/upload_chunk?{q}&offset={1 << 20}&chunk_sha256={hashlib.sha256(rest).hexdigest()}", rest) == 200
    assert _post(base, f"/upload_commit?run=runC&category=ckpt&name={v1.name}&sha256={full}", b"") == 422
    assert _sha(stored) == _sha(v1)  # old file kept intact
    assert not (stored.parent / f".{v1.name}.part").exists()  # bad partial discarded, next attempt restarts

    # Wrong token / non-contiguous offset are refused
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(good).hexdigest()}", good, token="nope") == 401
    assert _post(base, f"/upload_chunk?{q}&offset={1 << 20}&chunk_sha256={hashlib.sha256(rest).hexdigest()}", rest) == 409


@pytest.mark.parametrize(
    "run,category,name",
    [
        ("runD", "ckpt", "../x"),
        ("runD", "ckpt", ".."),
        ("runD", "ckpt", ".hidden"),
        ("runD", "ckpt", "a/b"),
        ("runD", "ckpt", "a%2Fb"),
        ("..", "ckpt", "x.pt"),
        ("runD", "secrets", "x.pt"),
        ("runD", "ckpt", ""),
    ],
)
def test_bad_paths_are_rejected(tmp_path, receiver, run, category, name):
    base, data_dir, _, _, _ = receiver
    body = b"hello"
    h = hashlib.sha256(body).hexdigest()
    q = (
        f"run={urllib.parse.quote(run, safe='')}&category={category}&name={urllib.parse.quote(name, safe='')}"
        f"&total=5&sha256={h}&offset=0&chunk_sha256={h}"
    )
    assert _post(base, f"/upload_chunk?{q}", body) == 400
    assert not (tmp_path / "x").exists() and not (data_dir / "x").exists()
    with pytest.raises(urllib.error.HTTPError) as ei:
        _direct().open(f"{base}/files/{run}/{category}/{name}?key={_VIEW}")
    assert ei.value.code in (400, 404)


def test_client_refuses_bad_names_without_network(tmp_path):
    f = tmp_path / "ok.pt"
    f.write_bytes(b"x")
    assert artifact_sync.upload_file(f, "../evil", "ckpt", base_url="http://127.0.0.1:9", token="t") is False
    assert artifact_sync.upload_file(f, "run", "nope", base_url="http://127.0.0.1:9", token="t") is False


def test_low_disk_returns_507_and_alerts(tmp_path, receiver):
    base, data_dir, _, alerts, state = receiver
    state["free"] = 4 << 30  # below the 5 GiB floor
    src = _rand_file(tmp_path / "slim_step_00000100.pt", 1000, seed=4)
    data = src.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    q = f"run=runE&category=ckpt&name={src.name}&total={len(data)}&sha256={h}&offset=0&chunk_sha256={h}"
    assert _post(base, f"/upload_chunk?{q}", data) == 507
    assert _post(base, f"/upload_chunk?{q}", data) == 507
    assert len(alerts) == 1 and "VPS" in alerts[0]  # alert is rate-limited, not spammed per chunk
    assert artifact_sync.upload_file(src, "runE", "ckpt", base_url=base, token=_TOKEN) is False
    assert not (data_dir / "files" / "runE" / "ckpt" / src.name).exists()


def test_upload_dir_and_unconfigured_is_noop(tmp_path, receiver, monkeypatch):
    base, data_dir, _, _, _ = receiver
    d = tmp_path / "diagnose"
    for i in range(3):
        _rand_file(d / f"turns_{i}.jsonl", 1000 + i, seed=10 + i)
    (d / "sub").mkdir()
    res = artifact_sync.upload_dir(d, "runF", "diagnose", base_url=base, token=_TOKEN)
    assert res == {f"turns_{i}.jsonl": True for i in range(3)}
    assert sorted(p.name for p in (data_dir / "files" / "runF" / "diagnose").iterdir() if not p.name.startswith(".")) == [
        f"turns_{i}.jsonl" for i in range(3)
    ]
    # No base URL configured anywhere -> returns False without raising
    monkeypatch.setenv("AUTOTAVERN_SYNC_ENV_FILE", str(tmp_path / "missing.env"))
    assert artifact_sync.upload_file(d / "turns_0.jsonl", "runF", "diagnose") is False


def test_upload_uses_env_push_url_and_growing_file_prefix(tmp_path, receiver, monkeypatch):
    base, data_dir, _, _, _ = receiver
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"{base}/upload")
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", _TOKEN)
    f = tmp_path / "resources.jsonl"
    f.write_text('{"a": 1}\n', encoding="utf-8")
    assert artifact_sync.upload_file(f, "runG", "resources") is True
    with open(f, "a", encoding="utf-8") as fh:
        fh.write('{"a": 2}\n')
    assert artifact_sync.upload_file(f, "runG", "resources") is True  # changed content replaces old copy
    assert (data_dir / "files" / "runG" / "resources" / "resources.jsonl").read_bytes() == f.read_bytes()


def test_pull_incremental_by_sha256(tmp_path, receiver):
    base, data_dir, _, _, _ = receiver
    run_dir = tmp_path / "runs" / "runH"
    ck = _rand_file(run_dir / "checkpoints" / "slim_step_00000025.pt", 2_500_000, seed=20)
    res = _rand_file(run_dir / "resources.jsonl", 5000, seed=21)
    assert artifact_sync.upload_file(ck, "runH", "ckpt", base_url=base, token=_TOKEN)
    assert artifact_sync.upload_file(res, "runH", "resources", base_url=base, token=_TOKEN)

    pull = _load_script("pull_vps_data")
    out = tmp_path / "local_runs"
    argv = ["--base-url", base, "--view-key", _VIEW, "--run", "runH", "--what", "ckpt,resources", "--out-dir", str(out)]
    stats1 = pull.main(argv)
    local_ck = out / "runH" / "ckpt" / ck.name
    assert _sha(local_ck) == _sha(ck)
    assert _sha(out / "runH" / "resources" / "resources.jsonl") == _sha(res)
    assert stats1 == {"downloaded": 2, "skipped": 0, "failed": 0}

    stats2 = pull.main(argv)  # unchanged on VPS -> nothing re-downloaded
    assert stats2 == {"downloaded": 0, "skipped": 2, "failed": 0}

    local_ck.write_bytes(b"corrupted locally")  # local sha mismatch -> re-download
    stats3 = pull.main(argv)
    assert stats3["downloaded"] == 1 and _sha(local_ck) == _sha(ck)

    with pytest.raises(SystemExit):
        pull.main(["--base-url", base, "--run", "runH", "--what", "ckpt,bogus", "--out-dir", str(out)])


def test_pull_what_metrics_falls_back_to_legacy_endpoint(tmp_path, receiver, monkeypatch):
    base, data_dir, mod, _, _ = receiver
    # Legacy dashboard push stores <run>.metrics.jsonl at the data-dir root
    (data_dir / "runI.metrics.jsonl").write_bytes(b'{"iteration": 1}\n')
    pull = _load_script("pull_vps_data")
    out = tmp_path / "local_runs"
    stats = pull.main(["--base-url", base, "--view-key", _VIEW, "--run", "runI", "--what", "metrics", "--out-dir", str(out)])
    assert (out / "runI" / "metrics" / "metrics.jsonl").read_bytes() == b'{"iteration": 1}\n'
    assert stats["downloaded"] == 1


def test_cli_uploads_files_and_reports_failure(tmp_path, receiver, monkeypatch, capsys):
    base, data_dir, _, _, _ = receiver
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"{base}/upload")
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", _TOKEN)
    a = _rand_file(tmp_path / "ckpt_step_00000200.pt", 4000, seed=30)
    b = _rand_file(tmp_path / "slim_step_00000225.pt", 3000, seed=31)
    assert artifact_sync.main(["--run", "runJ", "--category", "ckpt", str(a), str(b)]) == 0
    out = capsys.readouterr().out
    assert _sha(a) in out and _sha(b) in out
    assert artifact_sync.main(["--run", "runJ", "--category", "ckpt", str(tmp_path / "missing.pt")]) == 1


# --- Training hookup (rank 0): slim upload -> mark_uploaded -> prune_slim; run files on dashboard refresh ---


def _tiny_train_cfg(**over):
    from autotavern_rl.ppo_train import TrainConfig
    from autotavern_rl.stats import SEEDSET_SMOKE

    base = dict(
        seed=SEEDSET_SMOKE,
        n_games_per_rank=2,
        threads_per_rank=1,
        target_decisions_per_iter=64,
        total_iterations=3,
        minibatch_size=64,
        micro_batch_size=32,
        epochs=1,
        checkpoint_every_iters=10,
        eval_every_iters=0,
        diag_sample_frac=0.0,
        slim_every_iters=1,
        keep_slim=1,
        dashboard_every_iters=1,
        max_runs_gb=2.0,
        min_partition_free_gb=0.001,
        watchdog_enabled=False,
    )
    base.update(over)
    return TrainConfig(**base)


def test_run_training_uploads_slims_marks_and_prunes(tmp_path, receiver, monkeypatch, tiny_model_cfg):
    from autotavern_rl.checkpoint import CheckpointManager
    from autotavern_rl.ppo_train import run_training

    base, data_dir, _, _, _ = receiver
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"{base}/upload")
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", _TOKEN)
    run_dir = tmp_path / "runs" / "syncrun"
    run_training(tiny_model_cfg, _tiny_train_cfg(), run_dir, device_override="cpu")

    remote = data_dir / "files" / "syncrun"
    remote_slims = sorted(p.name for p in (remote / "ckpt").iterdir() if not p.name.startswith("."))
    assert remote_slims == [f"slim_step_{s:08d}.pt" for s in (1, 2, 3)]
    # Every slim was verified on the VPS before its local copy could be pruned; keep_slim=1 keeps the newest.
    local = sorted(p.name for p in (run_dir / "checkpoints").glob("slim_step_*.pt"))
    assert local == ["slim_step_00000003.pt"]
    mgr = CheckpointManager(run_dir, max_runs_gb=2.0, min_free_gb=0.001)
    assert mgr.is_uploaded(run_dir / "checkpoints" / "slim_step_00000003.pt")
    assert _sha(remote / "ckpt" / "slim_step_00000003.pt") == _sha(run_dir / "checkpoints" / "slim_step_00000003.pt")
    # Run files mirrored incrementally on dashboard refresh
    assert (remote / "manifest" / "run_manifest.json").read_bytes() == (run_dir / "run_manifest.json").read_bytes()
    assert (remote / "metrics" / "metrics.jsonl").exists()


def test_run_training_survives_unreachable_vps_and_keeps_slims(tmp_path, monkeypatch, tiny_model_cfg):
    from autotavern_rl.ppo_train import run_training

    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", "http://127.0.0.1:9/upload")  # nothing listens
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", _TOKEN)
    run_dir = tmp_path / "runs" / "offline"
    metrics_path = run_training(tiny_model_cfg, _tiny_train_cfg(), run_dir, device_override="cpu")
    assert len(metrics_path.read_text(encoding="utf-8").splitlines()) == 3
    local = sorted(p.name for p in (run_dir / "checkpoints").glob("slim_step_*.pt"))
    assert local == [f"slim_step_{s:08d}.pt" for s in (1, 2, 3)]  # nothing uploaded -> nothing pruned
    assert not (run_dir / "checkpoints" / ".uploaded").exists()


def test_background_sync_dedupes_queued_jobs_and_drains():
    gate = threading.Event()
    ran: list[str] = []
    bg = artifact_sync.BackgroundSync()
    try:
        assert bg.submit("a", lambda: (gate.wait(5), ran.append("a1")))
        assert bg.drain(0.2) is False  # job blocked
        assert bg.submit("b", lambda: ran.append("b1"))
        assert bg.submit("b", lambda: ran.append("b2")) is False  # same key still queued
        assert bg.submit("a", lambda: ran.append("a2"))  # "a" is running, not queued -> accepted
        bg.submit("c", lambda: 1 / 0)  # a failing job must not kill the worker
        gate.set()
        assert bg.drain(5.0) is True
        assert ran == ["a1", "b1", "a2"]
    finally:
        bg.close()
