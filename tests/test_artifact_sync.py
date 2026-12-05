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
    # Mutable category (a growing log): a new version may replace the old one, but only if it verifies.
    v1 = _rand_file(tmp_path / "v1" / "resources.jsonl", 3_000_000, seed=2)
    assert artifact_sync.upload_file(v1, "runC", "resources", base_url=base, token=_TOKEN, chunk_bytes=1 << 20)
    stored = data_dir / "files" / "runC" / "resources" / v1.name
    assert _sha(stored) == _sha(v1)

    v2 = _rand_file(tmp_path / "v2" / v1.name, 2_000_000, seed=3)
    data = v2.read_bytes()
    full = hashlib.sha256(data).hexdigest()
    q = f"run=runC&category=resources&name={v1.name}&total={len(data)}&sha256={full}"
    good = data[: 1 << 20]
    bad = bytes([good[0] ^ 0xFF]) + good[1:]
    # (a) chunk sha256 says `good`, body is `bad` -> chunk rejected outright
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(good).hexdigest()}", bad) == 400
    # (b) a self-consistent but wrong chunk is accepted, then the whole-file sha256 check rejects the commit
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(bad).hexdigest()}", bad) == 200
    rest = data[1 << 20 :]
    assert _post(base, f"/upload_chunk?{q}&offset={1 << 20}&chunk_sha256={hashlib.sha256(rest).hexdigest()}", rest) == 200
    assert _post(base, f"/upload_commit?run=runC&category=resources&name={v1.name}&sha256={full}", b"") == 422
    assert _sha(stored) == _sha(v1)  # old file kept intact
    assert not (stored.parent / f".{v1.name}.part").exists()  # bad partial discarded, next attempt restarts

    # Wrong token / non-contiguous offset are refused
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(good).hexdigest()}", good, token="nope") == 401
    assert _post(base, f"/upload_chunk?{q}&offset={1 << 20}&chunk_sha256={hashlib.sha256(rest).hexdigest()}", rest) == 409


def test_ckpt_is_immutable_and_new_bytes_get_versioned_name(tmp_path, receiver):
    # Codex M3 R1 #3: a replayed slim (same name, different weights) must never overwrite the VPS copy.
    base, data_dir, _, _, _ = receiver
    v1 = _rand_file(tmp_path / "a" / "slim_step_00000075.pt", 300_000, seed=40)
    v2 = _rand_file(tmp_path / "b" / "slim_step_00000075.pt", 300_000, seed=41)
    assert artifact_sync.upload_file_digest(v1, "runK", "ckpt", base_url=base, token=_TOKEN) == _sha(v1)
    assert artifact_sync.upload_file_digest(v2, "runK", "ckpt", base_url=base, token=_TOKEN) == _sha(v2)
    d = data_dir / "files" / "runK" / "ckpt"
    assert _sha(d / "slim_step_00000075.pt") == _sha(v1)
    alt = d / artifact_sync.versioned_name("slim_step_00000075.pt", _sha(v2))
    assert alt.name == f"slim_step_00000075.{_sha(v2)[:12]}.pt" and _sha(alt) == _sha(v2)
    # Raw protocol: a different version of a committed ckpt is refused at every step
    h2 = _sha(v2)
    q = f"run=runK&category=ckpt&name=slim_step_00000075.pt&total=300000&sha256={h2}"
    body = v2.read_bytes()[:1000]
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={hashlib.sha256(body).hexdigest()}", body) == 409


def test_committed_check_uses_on_disk_size_not_just_metadata(tmp_path, receiver):
    # Codex M3 R1 #1: metadata alone must not vouch for a file whose bytes changed (crash / truncation).
    base, data_dir, _, _, _ = receiver
    f = _rand_file(tmp_path / "slim_step_00000100.pt", 500_000, seed=42)
    assert artifact_sync.upload_file(f, "runL", "ckpt", base_url=base, token=_TOKEN)
    stored = data_dir / "files" / "runL" / "ckpt" / f.name
    stored.write_bytes(stored.read_bytes()[:1000])  # truncated on the VPS
    listing = json.loads(_direct().open(f"{base}/api/files?run=runL&key={_VIEW}").read())["files"]
    assert listing == []  # not advertised as committed
    assert artifact_sync.upload_file(f, "runL", "ckpt", base_url=base, token=_TOKEN)  # re-uploaded, not "already there"
    assert _sha(stored) == _sha(f)


def test_client_rejects_200_replies_that_do_not_follow_the_protocol(tmp_path):
    # Codex M3 R1 #2: e.g. a proxy login page answering 200 must never count as a verified upload.
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _Liar(BaseHTTPRequestHandler):
        def _ok(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            body = b"<html>please log in</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _ok

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Liar)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        f = _rand_file(tmp_path / "slim_step_00000001.pt", 2000, seed=43)
        assert artifact_sync.upload_file_digest(f, "runM", "ckpt", base_url=f"http://127.0.0.1:{srv.server_address[1]}", token="t") is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_file_api_requires_a_view_key(tmp_path, monkeypatch):
    # Codex M3 R1 #8: without AUTOTAVERN_VIEW_TOKEN the checkpoint listing/download must stay closed.
    mod = _load_script("dashboard_receiver")
    srv = mod.create_server("127.0.0.1", 0, tmp_path / "vps", _TOKEN, "")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        for path in ("/api/files", "/files/runA/ckpt/x.pt"):
            with pytest.raises(urllib.error.HTTPError) as ei:
                _direct().open(base + path)
            assert ei.value.code == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_concurrent_chunks_cannot_jointly_breach_the_disk_floor(tmp_path, monkeypatch):
    # Codex M3 R1 #9: two simultaneous chunks must not both pass a free-space check meant for one.
    import time as _time

    mod = _load_script("dashboard_receiver")
    floor = 5 << 30

    def _usage(_p):
        _time.sleep(0.3)  # widen the check window
        free = floor + (3 << 19)  # room for one 1 MiB chunk, not two
        return (free * 2, free, free)

    srv = mod.create_server("127.0.0.1", 0, tmp_path / "vps", _TOKEN, _VIEW, disk_usage_fn=_usage,
                            notify_fn=lambda *a, **k: None)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    codes: list[int] = []

    def _one(i):
        body = bytes([i]) * (1 << 20)
        h = hashlib.sha256(body).hexdigest()
        q = f"run=runN&category=resources&name=f{i}.bin&total={len(body)}&sha256={h}&offset=0&chunk_sha256={h}"
        codes.append(_post(base, f"/upload_chunk?{q}", body))

    try:
        ts = [threading.Thread(target=_one, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
        assert sorted(codes) == [200, 507]
    finally:
        srv.shutdown()
        srv.server_close()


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


def test_growing_log_resumes_its_cut_off_prefix_before_newer_versions(tmp_path, receiver, monkeypatch):
    # Codex M3 R1 #7: on a flaky link a growing metrics.jsonl must still reach a committed copy.
    base, data_dir, _, _, _ = receiver
    run_dir = tmp_path / "runs" / "runP"
    m = _rand_file(run_dir / "metrics.jsonl", 3 * 4096, seed=50)
    real_send = artifact_sync._send_chunk
    calls = {"n": 0, "fail_at": 2}

    def _send(*a, **kw):
        calls["n"] += 1
        if calls["n"] == calls["fail_at"]:
            raise ConnectionError("drop")
        return real_send(*a, **kw)

    monkeypatch.setattr(artifact_sync, "_send_chunk", _send)
    cache: dict = {}
    kw = dict(base_url=base, token=_TOKEN, chunk_bytes=4096)
    assert artifact_sync.sync_run_files(run_dir, "runP", cache, **kw) == {"metrics/metrics.jsonl": False}
    first_prefix = m.read_bytes()
    with open(m, "ab") as fh:
        fh.write(b"x" * 4096)  # the log grows while the link is down
    calls.update(n=0, fail_at=-1)
    assert artifact_sync.sync_run_files(run_dir, "runP", cache, **kw) == {"metrics/metrics.jsonl": True}
    # 2 chunks finish the old 3-chunk prefix (1 was already on the VPS), then 4 chunks for the new version
    assert calls["n"] == 2 + 4
    assert (data_dir / "files" / "runP" / "metrics" / "metrics.jsonl").read_bytes() == m.read_bytes()
    assert len(first_prefix) == 3 * 4096


def test_closed_background_sync_drops_queued_jobs_and_slim_sync_stops(tmp_path):
    # Codex M3 R1 #6: after close(), queued work must not run and a running job must not mark/prune.
    gate, started = threading.Event(), threading.Event()
    ran: list[str] = []
    bg = artifact_sync.BackgroundSync()
    bg.submit("a", lambda: (started.set(), gate.wait(5), ran.append("a")))
    bg.submit("b", lambda: ran.append("b"))
    assert started.wait(5)
    bg.close()
    gate.set()
    assert bg.submit("c", lambda: ran.append("c")) is False
    bg._thread.join(5)
    assert ran == ["a"]

    class _Mgr:
        marked: list = []
        pruned = False

        def slim_paths(self):
            return [tmp_path / "slim_step_00000001.pt"]

        def is_uploaded(self, p):
            return False

        def mark_uploaded(self, p, d):
            self.marked.append(p)

        def prune_slim(self, keep):
            self.pruned = True

    mgr = _Mgr()
    assert artifact_sync.sync_slim_checkpoints(mgr, "runQ", 1, should_stop=lambda: True) == []
    assert mgr.marked == [] and mgr.pruned is False


def test_pull_counts_unreadable_listing_as_failure_and_keeps_local_files(tmp_path, receiver):
    # Codex M3 R1 #16: a listing error must not look like "nothing to pull" nor trigger a legacy overwrite.
    base, data_dir, _, _, _ = receiver
    (data_dir / "runR.metrics.jsonl").write_bytes(b"old legacy\n")
    out = tmp_path / "local_runs"
    local = out / "runR" / "metrics" / "metrics.jsonl"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"newer local copy\n")
    pull = _load_script("pull_vps_data")
    stats = pull.main(["--base-url", base, "--view-key", "WRONG", "--run", "runR", "--what", "metrics", "--out-dir", str(out)])
    assert stats["failed"] == 1 and stats["downloaded"] == 0
    assert local.read_bytes() == b"newer local copy\n"


def test_run_training_retries_leftover_slims_even_when_saving_hits_quota(tmp_path, receiver, monkeypatch, tiny_model_cfg):
    # Codex M3 R1 #4: slims left unuploaded by an earlier launch are retried at startup / on DiskGuardError.
    import torch

    from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError
    from autotavern_rl.ppo_train import run_training

    base, data_dir, _, _, _ = receiver
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_PUSH_URL", f"{base}/upload")
    monkeypatch.setenv("AUTOTAVERN_DASHBOARD_TOKEN", _TOKEN)
    run_dir = tmp_path / "runs" / "leftover"
    mgr = CheckpointManager(run_dir, max_runs_gb=2.0, min_free_gb=0.001)
    old = mgr.save_slim(7, {"w": torch.ones(3)}, {}, {"iteration": 7})

    def _full(*a, **k):
        raise DiskGuardError("runs/ quota full")

    monkeypatch.setattr(CheckpointManager, "save_slim", _full)
    run_training(tiny_model_cfg, _tiny_train_cfg(total_iterations=2), run_dir, device_override="cpu")
    assert _sha(data_dir / "files" / "leftover" / "ckpt" / old.name) == _sha(old)
    assert CheckpointManager(run_dir, max_runs_gb=2.0, min_free_gb=0.001).is_uploaded(old)


def test_run_training_survives_sync_setup_errors(tmp_path, monkeypatch, tiny_model_cfg):
    # Codex M3 R1 #5: an exception while resolving the upload endpoint must not crash rank 0.
    from autotavern_rl.ppo_train import run_training

    def _boom():
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad .env.vps.local")

    monkeypatch.setattr(artifact_sync, "is_configured", _boom)
    metrics = run_training(tiny_model_cfg, _tiny_train_cfg(total_iterations=1), tmp_path / "runs" / "boom", device_override="cpu")
    assert len(metrics.read_text(encoding="utf-8").splitlines()) == 1


def test_same_size_corruption_on_vps_is_never_confirmed_and_gets_repaired(tmp_path, receiver):
    # Codex M3 R2 #1: status / idempotent commit re-hash the bytes before vouching for them.
    base, data_dir, _, _, _ = receiver
    f = _rand_file(tmp_path / "slim_step_00000125.pt", 400_000, seed=60)
    assert artifact_sync.upload_file(f, "runS", "ckpt", base_url=base, token=_TOKEN)
    stored = data_dir / "files" / "runS" / "ckpt" / f.name
    raw = bytearray(stored.read_bytes())
    raw[1234] ^= 0xFF  # same size, different bytes
    stored.write_bytes(bytes(raw))
    assert artifact_sync.upload_file_digest(f, "runS", "ckpt", base_url=base, token=_TOKEN) == _sha(f)
    assert _sha(stored) == _sha(f)  # repaired under the same name, not confirmed as-is


def test_duplicate_upload_of_committed_bytes_never_stages_a_replacement(tmp_path, receiver):
    # Codex M3 R2 #3: a second client sending the same committed ckpt must not write a .part / re-commit.
    base, data_dir, _, _, _ = receiver
    f = _rand_file(tmp_path / "slim_step_00000150.pt", 300_000, seed=61)
    assert artifact_sync.upload_file(f, "runT", "ckpt", base_url=base, token=_TOKEN)
    d = data_dir / "files" / "runT" / "ckpt"
    meta_before = (d / f".{f.name}.meta.json").read_bytes()
    data = f.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    q = f"run=runT&category=ckpt&name={f.name}&total={len(data)}&sha256={h}"
    assert _post(base, f"/upload_chunk?{q}&offset=0&chunk_sha256={h}", data) == 200
    assert not (d / f".{f.name}.part").exists()
    assert _post(base, f"/upload_commit?run=runT&category=ckpt&name={f.name}&sha256={h}", b"") == 200
    assert (d / f".{f.name}.meta.json").read_bytes() == meta_before and _sha(d / f.name) == h


def test_close_waits_for_an_in_flight_mark_and_blocks_later_prune(tmp_path, monkeypatch):
    # Codex M3 R2 #6: once close() returns, the old job can no longer mark or prune local checkpoints.
    import time as _time

    in_mark, events = threading.Event(), []
    bg = artifact_sync.BackgroundSync()

    class _Mgr:
        def slim_paths(self):
            return [tmp_path / "slim_step_00000001.pt", tmp_path / "slim_step_00000002.pt"]

        def is_uploaded(self, p):
            return False

        def mark_uploaded(self, p, d):
            in_mark.set()
            _time.sleep(0.3)
            events.append(("mark", p.name))

        def prune_slim(self, keep):
            events.append(("prune", keep))

    monkeypatch.setattr(artifact_sync, "upload_file_digest", lambda *a, **k: "a" * 64)
    mgr = _Mgr()
    bg.submit("slim", lambda: artifact_sync.sync_slim_checkpoints(
        mgr, "runU", 1, should_stop=bg.cancelled.is_set, mutation_lock=bg.mutation_lock))
    assert in_mark.wait(5)
    bg.close()
    n_at_close = len(events)
    bg._thread.join(5)
    assert n_at_close == 1 and events == [("mark", "slim_step_00000001.pt")]  # no 2nd mark, no prune


def test_pull_all_counts_unreadable_file_listing(tmp_path, receiver, monkeypatch):
    # Codex M3 R2 #16: `--all` must not treat a failed /api/files read as "no artifact-only runs".
    base, data_dir, _, _, _ = receiver
    pull = _load_script("pull_vps_data")
    monkeypatch.setattr(pull, "list_vps_files", lambda *a, **k: None)
    stats = pull.main(["--base-url", base, "--view-key", _VIEW, "--all", "--what", "ckpt", "--out-dir", str(tmp_path / "o")])
    assert stats["failed"] >= 1


def test_remote_name_stores_under_prefixed_name_and_is_validated(tmp_path, receiver):
    base, data_dir, _, _, _ = receiver
    src = tmp_path / "r1_T1_sample.json"
    src.write_text('{"x": 1}', encoding="utf-8")
    ok = artifact_sync.upload_file(src, "runA", "evals", base_url=base, token=_TOKEN, remote_name="L-575__r1_T1_sample.json")
    assert ok is True
    assert (data_dir / "files" / "runA" / "evals" / "L-575__r1_T1_sample.json").read_bytes() == src.read_bytes()
    assert not (data_dir / "files" / "runA" / "evals" / src.name).exists()
    assert artifact_sync.upload_file(src, "runA", "evals", base_url=base, token=_TOKEN, remote_name="../x.json") is False
